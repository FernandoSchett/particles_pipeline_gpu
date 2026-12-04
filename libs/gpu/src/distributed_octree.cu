/**
 * @file distributed_octree.cu
 * @brief Build a replicated global GPU octree from distributed Morton keys.
 * @details build_global_distributed_octree_gpu() executes this sequence:
 * 1. Sort local particle keys with Thrust and initialize one root cornerstone interval.
 * 2. Partition-aware mode: count owned leaves and only the shared intervals.
 * 3. Reduce shared counts and exchange split IDs (dense mode reduces all counts).
 * 4. Mark the same overloaded leaves for subdivision on every GPU.
 * 5. Thrust exclusive_scan() and rebalance_cornerstone_kernel(): allocate positions and write new boundaries.
 *    Repeat steps 2 through 5 until no leaf can split under the occupancy and depth limits.
 * 6. generate_nodes_kernel(): map cornerstone boundaries directly to nodes; sort with Thrust.
 * 7. Thrust lower_bound() and connectivity_kernel(): build level boundaries and child links.
 * 8. copy_vector_to_raw(): store the final arrays in the output tree.
 *
 * After construction, write_global_distributed_octree_gpu() can export the tree,
 * and free_distributed_octree_gpu() releases its device storage.
 */
#include "distributed_octree.hcu"
#include "cornerstone_nodes.hpp"
#include "partition_refinement.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <vector>

#include <thrust/binary_search.h>
#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>
#include <thrust/remove.h>
#include <thrust/fill.h>
#include <thrust/scan.h>
#include <thrust/sort.h>

namespace
{
constexpr int block_size = 256;

/**
 * @brief Calculate a nonzero CUDA grid size for a work count.
 * @return At least one block, with block_size threads per block.
 *
 * @param count Number of work items.
 */
int grid_size(int count)
{
    return std::max(1, (count + block_size - 1) / block_size);
}

/**
 * @brief Report a CUDA error and convert its status to an integer.
 * @return Zero on success, otherwise the CUDA error code.
 *
 * @param status CUDA runtime result.
 * @param operation Description printed on failure.
 */
int check_cuda(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess)
        return 0;

    std::fprintf(stderr, "CUDA error during %s: %s\n",
                 operation, cudaGetErrorString(status));
    return static_cast<int>(status);
}

/**
 * @brief Find the first particle whose Morton key is at least the requested key.
 * @return Matching index, or count if all keys are smaller.
 *
 * @param particles Sorted device particle array.
 * @param count Number of particles.
 * @param key Search threshold.
 */
__device__ int lower_bound_particle_key(const t_particle *particles,
                                        int count,
                                        unsigned long long key)
{
    int first = 0;
    int length = count;
    while (length > 0)
    {
        const int half = length >> 1;
        const int middle = first + half;
        if (static_cast<unsigned long long>(particles[middle].key) < key)
        {
            first = middle + 1;
            length -= half + 1;
        }
        else
        {
            length = half;
        }
    }
    return first;
}

/**
 * @brief Count local particles in each half-open cornerstone leaf interval.
 *
 * @param particles Device particles sorted by Morton key.
 * @param particle_count Number of local particles.
 * @param cornerstone Device array of leaf_count + 1 ordered boundaries.
 * @param leaf_count Number of leaf intervals.
 * @param counts Output device array of leaf_count local counts.
 */
__global__ void cornerstone_histogram_kernel(const t_particle *particles,
                                              int particle_count,
                                              const unsigned long long *cornerstone,
                                              int leaf_count,
                                              unsigned long long *counts)
{
    for (int leaf = blockIdx.x * blockDim.x + threadIdx.x;
         leaf < leaf_count;
         leaf += blockDim.x * gridDim.x)
    {
        const int first = lower_bound_particle_key(particles, particle_count,
                                                   cornerstone[leaf]);
        const int last = lower_bound_particle_key(particles, particle_count,
                                                  cornerstone[leaf + 1]);
        counts[leaf] = static_cast<unsigned long long>(last - first);
    }
}

/**
 * @brief Mark overloaded leaves for subdivision into eight children.
 * @details A leaf splits only if its count exceeds ncrit and its key interval has width greater than one.
 *
 * @param cornerstone Device array of leaf_count + 1 boundaries.
 * @param global_counts Device array of global particle counts per leaf.
 * @param leaf_count Number of leaves.
 * @param ncrit Maximum desired particle count per leaf.
 * @param decisions Output device array: 8 for subdivision, 1 to retain a leaf.
 */
__global__ void rebalance_decision_kernel(const unsigned long long *cornerstone,
                                          const unsigned long long *global_counts,
                                          int leaf_count,
                                          unsigned long long ncrit,
                                          int *decisions)
{
    for (int leaf = blockIdx.x * blockDim.x + threadIdx.x;
         leaf < leaf_count;
         leaf += blockDim.x * gridDim.x)
    {
        const unsigned long long range = cornerstone[leaf + 1] - cornerstone[leaf];
        decisions[leaf] = global_counts[leaf] > ncrit && range > 1 ? 8 : 1;
    }
}

/**
 * @brief Write retained leaf starts and new child boundaries.
 * @note The caller must append the final domain endpoint.
 *
 * @param old_cornerstone Device array of old_leaf_count + 1 boundaries.
 * @param decisions Device output multiplicities, either 1 or 8.
 * @param offsets Device exclusive prefix sum of decisions.
 * @param old_leaf_count Number of input leaves.
 * @param new_cornerstone Output device boundary array sized for the new leaves plus one.
 */
__global__ void rebalance_cornerstone_kernel(const unsigned long long *old_cornerstone,
                                             const int *decisions,
                                             const int *offsets,
                                             int old_leaf_count,
                                             unsigned long long *new_cornerstone)
{
    for (int leaf = blockIdx.x * blockDim.x + threadIdx.x;
         leaf < old_leaf_count;
         leaf += blockDim.x * gridDim.x)
    {
        const int output = offsets[leaf];
        if (decisions[leaf] == 1)
        {
            new_cornerstone[output] = old_cornerstone[leaf];
            continue;
        }

        const unsigned long long child_range =
            (old_cornerstone[leaf + 1] - old_cornerstone[leaf]) / 8;
        for (int child = 0; child < 8; ++child)
            new_cornerstone[output + child] =
                old_cornerstone[leaf] + static_cast<unsigned long long>(child) * child_range;
    }
}

/**
 * @brief Generate leaves and internal nodes using the Cornerstone analytical mapping.
 * @param cornerstone Device array of leaf_count + 1 boundaries.
 * @param leaf_count Number of leaves.
 * @param nodes Output array of leaf_count + (leaf_count - 1)/7 node keys.
 * @param max_depth Morton precision used by the cornerstone intervals.
 */
__global__ void generate_nodes_kernel(const unsigned long long *cornerstone,
                                      int leaf_count,
                                      unsigned long long *nodes, int max_depth)
{
    for (int leaf = blockIdx.x * blockDim.x + threadIdx.x;
         leaf < leaf_count;
         leaf += blockDim.x * gridDim.x)
        cornerstone::write_nodes(cornerstone, leaf, leaf_count, max_depth, nodes);
}

/**
 * @brief Find a node key in a sorted half-open index range.
 * @return First index whose key is at least key, or last.
 *
 * @param keys Sorted device node keys.
 * @param first First index to search.
 * @param last Exclusive upper index.
 * @param key Search threshold.
 */
__device__ int lower_bound_node_key(const unsigned long long *keys,
                                    int first,
                                    int last,
                                    unsigned long long key)
{
    int length = last - first;
    while (length > 0)
    {
        const int half = length >> 1;
        const int middle = first + half;
        if (keys[middle] < key)
        {
            first = middle + 1;
            length -= half + 1;
        }
        else
        {
            length = half;
        }
    }
    return first;
}

/**
 * @brief Locate the first child of each internal octree node.
 *
 * @param node_keys Sorted device node keys with leading level markers.
 * @param node_count Number of nodes.
 * @param level_offsets Device array of max_depth + 2 level boundaries.
 * @param child_offsets Output device array of absolute first-child indices; zero denotes a leaf.
 */
__global__ void connectivity_kernel(const unsigned long long *node_keys,
                                    int node_count,
                                    const int *level_offsets,
                                    int *child_offsets, int max_depth)
{
    for (int node = blockIdx.x * blockDim.x + threadIdx.x;
         node < node_count;
         node += blockDim.x * gridDim.x)
    {
        const unsigned long long key = node_keys[node];
        const int level = (63 - __clzll(key)) / 3;
        if (level >= max_depth)
        {
            child_offsets[node] = 0;
            continue;
        }

        const int first = level_offsets[level + 1];
        const int last = level_offsets[level + 2];
        const unsigned long long first_child_key = key << 3;
        const int child = lower_bound_node_key(node_keys, first, last, first_child_key);
        child_offsets[node] = child < last && node_keys[child] == first_child_key ? child : 0;
    }
}

/**
 * @brief Allocate device storage and enqueue a copy from a Thrust device vector.
 * @return Zero on successful enqueue, otherwise a CUDA error code.
 * @note The caller must free the allocation, including after a failed copy.
 *
 * @param source Device vector to copy.
 * @param destination Output pointer to a new device allocation owned by the caller.
 * @param stream CUDA stream for allocation and copying.
 */
int copy_vector_to_raw(const thrust::device_vector<unsigned long long> &source,
                       unsigned long long **destination,
                       cudaStream_t stream)
{
    const std::size_t bytes = source.size() * sizeof(unsigned long long);
    int status = check_cuda(cudaMallocAsync(reinterpret_cast<void **>(destination), bytes, stream),
                            "octree allocation");
    if (status != 0)
        return status;
    return check_cuda(cudaMemcpyAsync(*destination,
                                      thrust::raw_pointer_cast(source.data()),
                                      bytes, cudaMemcpyDeviceToDevice, stream),
                      "octree copy");
}

/**
 * @brief Allocate device storage and enqueue a copy from a Thrust device vector.
 * @return Zero on successful enqueue, otherwise a CUDA error code.
 * @note The caller must free the allocation, including after a failed copy.
 *
 * @param source Device vector to copy.
 * @param destination Output pointer to a new device allocation owned by the caller.
 * @param stream CUDA stream for allocation and copying.
 */
int copy_vector_to_raw(const thrust::device_vector<int> &source,
                       int **destination,
                       cudaStream_t stream)
{
    const std::size_t bytes = source.size() * sizeof(int);
    int status = check_cuda(cudaMallocAsync(reinterpret_cast<void **>(destination), bytes, stream),
                            "octree allocation");
    if (status != 0)
        return status;
    return check_cuda(cudaMemcpyAsync(*destination,
                                      thrust::raw_pointer_cast(source.data()),
                                      bytes, cudaMemcpyDeviceToDevice, stream),
                      "octree copy");
}

/** @brief Locate partition endpoints in the current replicated cornerstone array. */
__global__ void partition_cuts_kernel(const unsigned long long *keys, int leaves,
                                     const unsigned long long *partitions, int ranks,
                                     int *cuts, int *crossing)
{
    for (int r = blockIdx.x * blockDim.x + threadIdx.x; r <= ranks; r += blockDim.x * gridDim.x)
    {
        const int cut = lower_bound_node_key(keys, 0, leaves + 1, partitions[r]);
        cuts[r] = cut;
        crossing[r] = keys[cut] == partitions[r] ? -1 : cut - 1;
    }
}

/** @brief Emit split IDs only for leaves fully owned by this rank. */
__global__ void owned_splits_kernel(const t_particle *particles, int count,
                                    const unsigned long long *keys, int first, int size,
                                    unsigned long long begin, unsigned long long end,
                                    unsigned long long ncrit, int *splits)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x)
    {
        const int leaf = first + i;
        splits[i] = -1;
        if (keys[leaf] < begin || keys[leaf + 1] > end || keys[leaf + 1] - keys[leaf] <= 1) continue;
        const int a = lower_bound_particle_key(particles, count, keys[leaf]);
        const int b = lower_bound_particle_key(particles, count, keys[leaf + 1]);
        if (static_cast<unsigned long long>(b - a) > ncrit) splits[i] = leaf;
    }
}

/** @brief Count only leaves crossed by at least one partition boundary. */
__global__ void shared_counts_kernel(const t_particle *particles, int count,
                                     const unsigned long long *keys, const int *shared,
                                     int size, unsigned long long *counts)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x)
    {
        const int leaf = shared[i];
        counts[i] = lower_bound_particle_key(particles, count, keys[leaf + 1])
                  - lower_bound_particle_key(particles, count, keys[leaf]);
    }
}

__global__ void mark_splits_kernel(const int *splits, int size, int *decisions)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x)
        decisions[splits[i]] = 8;
}

/**
 * @brief Reduce shared occupancies and replicate sparse refinement decisions.
 * @details Only R <= P-1 counts are reduced; split IDs still need global dissemination.
 * @param shared_count Number of distinct leaves crossing partition boundaries.
 * @param communication_seconds MPI time only, populated when metrics are enabled.
 */
int partition_decisions(const t_particle *particles, int particle_count,
                        const thrust::device_vector<unsigned long long>& keys,
                        const std::vector<unsigned long long>& partitions,
                        const thrust::device_vector<unsigned long long>& device_partitions,
                        int rank, int ncrit, MPI_Comm comm, cudaStream_t stream,
                        thrust::device_vector<int>& decisions, int& shared_count,
                        double& communication_seconds)
{
    const int ranks = static_cast<int>(partitions.size()) - 1;
    const int leaves = static_cast<int>(keys.size()) - 1;
    const auto policy = thrust::cuda::par.on(stream);
    thrust::device_vector<int> device_cuts(ranks + 1), device_crossing(ranks + 1);
    partition_cuts_kernel<<<grid_size(ranks + 1), block_size, 0, stream>>>(
        thrust::raw_pointer_cast(keys.data()), leaves,
        thrust::raw_pointer_cast(device_partitions.data()), ranks,
        thrust::raw_pointer_cast(device_cuts.data()), thrust::raw_pointer_cast(device_crossing.data()));
    std::vector<int> cuts(ranks + 1), crossing(ranks + 1);
    int status = check_cuda(cudaMemcpyAsync(cuts.data(), thrust::raw_pointer_cast(device_cuts.data()),
                                            cuts.size() * sizeof(int), cudaMemcpyDeviceToHost, stream), "partition cuts");
    if (status) return status;
    status = check_cuda(cudaMemcpyAsync(crossing.data(), thrust::raw_pointer_cast(device_crossing.data()),
                                        crossing.size() * sizeof(int), cudaMemcpyDeviceToHost, stream), "partition crossings");
    if (status) return status;
    status = check_cuda(cudaStreamSynchronize(stream), "partition cuts synchronization");
    if (status) return status;
    const auto shared = partition_refinement::shared_leaves(crossing);
    shared_count = static_cast<int>(shared.size());

    const int first = crossing[rank] >= 0 ? crossing[rank] : cuts[rank];
    const int size = partitions[rank] == partitions[rank + 1] ? 0 : cuts[rank + 1] - first;
    thrust::device_vector<int> local_splits(size);
    owned_splits_kernel<<<grid_size(size), block_size, 0, stream>>>(
        particles, particle_count, thrust::raw_pointer_cast(keys.data()), first, size,
        partitions[rank], partitions[rank + 1], ncrit, thrust::raw_pointer_cast(local_splits.data()));
    auto local_end = thrust::remove(policy, local_splits.begin(), local_splits.end(), -1);
    std::vector<int> host_splits(local_end - local_splits.begin());
    if (!host_splits.empty())
    {
        status = check_cuda(cudaMemcpyAsync(host_splits.data(), thrust::raw_pointer_cast(local_splits.data()),
                                            host_splits.size() * sizeof(int), cudaMemcpyDeviceToHost, stream), "owned splits");
        if (status) return status;
    }
    status = check_cuda(cudaStreamSynchronize(stream), "owned splits synchronization");
    if (status) return status;

    if (shared_count)
    {
        thrust::device_vector<int> device_shared(shared);
        thrust::device_vector<unsigned long long> device_counts(shared_count);
        shared_counts_kernel<<<grid_size(shared_count), block_size, 0, stream>>>(
            particles, particle_count, thrust::raw_pointer_cast(keys.data()),
            thrust::raw_pointer_cast(device_shared.data()), shared_count, thrust::raw_pointer_cast(device_counts.data()));
        std::vector<unsigned long long> counts(shared_count);
        status = check_cuda(cudaMemcpyAsync(counts.data(), thrust::raw_pointer_cast(device_counts.data()),
                                            counts.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream), "shared counts");
        if (status) return status;
        status = check_cuda(cudaStreamSynchronize(stream), "shared counts synchronization");
        if (status) return status;
#ifdef P_SFC_COLLECT_METRICS
        const double start = MPI_Wtime();
#endif
        const int mpi_status = MPI_Allreduce(MPI_IN_PLACE, counts.data(), shared_count,
                                             MPI_UNSIGNED_LONG_LONG, MPI_SUM, comm);
#ifdef P_SFC_COLLECT_METRICS
        communication_seconds += MPI_Wtime() - start;
#endif
        if (mpi_status != MPI_SUCCESS) return 2;
        // Integer boundaries cannot cross a width-one cell: shared leaves can split.
        if (rank == 0)
            for (int i = 0; i < shared_count; ++i)
                if (counts[i] > static_cast<unsigned long long>(ncrit)) host_splits.push_back(shared[i]);
    }
    std::vector<int> global_splits;
    status = partition_refinement::exchange_splits(host_splits, global_splits, comm, &communication_seconds);
    if (status) return status;
    thrust::device_vector<int> device_splits(global_splits);
    thrust::fill(policy, decisions.begin(), decisions.end(), 1);
    mark_splits_kernel<<<grid_size(static_cast<int>(global_splits.size())), block_size, 0, stream>>>(
        thrust::raw_pointer_cast(device_splits.data()), static_cast<int>(global_splits.size()),
        thrust::raw_pointer_cast(decisions.data()));
    status = check_cuda(cudaGetLastError(), "partition decisions launch");
    if (status) return status;
    return check_cuda(cudaStreamSynchronize(stream), "partition decisions synchronization");
}

/**
 * @brief Append the object representation of a value to a host byte buffer.
 * @tparam T Scalar type stored in the binary file.
 * @note Serialization uses native byte order.
 *
 * @param buffer Host output buffer to extend.
 * @param value Value whose bytes are appended.
 */
template <typename T>
void append_binary(std::vector<unsigned char> &buffer, const T &value)
{
    const std::size_t offset = buffer.size();
    buffer.resize(offset + sizeof(T));
    std::memcpy(buffer.data() + offset, &value, sizeof(T));
}
}

/**
 * @brief Enqueue release of the octree device arrays and reset its metadata.
 *
 * @param tree Tree to clear.
 * @param stream CUDA stream used for asynchronous deallocation.
 */
void free_distributed_octree_gpu(DistributedGpuOctree &tree,
                                 cudaStream_t stream)
{
    if (tree.d_cornerstone)
        cudaFreeAsync(tree.d_cornerstone, stream);
    if (tree.d_node_keys)
        cudaFreeAsync(tree.d_node_keys, stream);
    if (tree.d_child_offsets)
        cudaFreeAsync(tree.d_child_offsets, stream);
    if (tree.d_level_offsets)
        cudaFreeAsync(tree.d_level_offsets, stream);

    tree = {};
}

/**
 * @brief Construct the same global octree topology on every participating GPU.
 * @details Particle ownership remains distributed, while the full topology is replicated.
 * Partition-aware mode reduces only shared occupancies and exchanges split IDs.
 * Dense mode reduces all leaf occupancies. Both keep topology replicated and only split leaves.
 * @return Zero on success; nonzero for invalid input, MPI failure, size overflow, or a CUDA error.
 * @pre All ranks participate with the same ncrit, max_depth and partition_aware mode.
 * @note Thrust operations may also throw exceptions.
 *
 * @param tree Output tree; previous device arrays are released when replaced.
 * @param d_particles Local device particles, sorted in place.
 * @param local_particle_count Number of local particles.
 * @param ncrit Maximum desired global leaf occupancy, except at max_depth.
 * @param max_depth Morton precision and maximum subdivision depth (1..20).
 * @param stream CUDA stream for tree operations.
 * @param communicator MPI communicator whose ranks collectively build the tree.
 * @param partition_aware Use disjoint rank-ordered Morton ownership; false retains dense refinement.
 */
int build_global_distributed_octree_gpu(DistributedGpuOctree &tree,
                                        t_particle *d_particles,
                                        int local_particle_count,
                                        int ncrit,
                                        cudaStream_t stream,
                                        MPI_Comm communicator, int max_depth, bool partition_aware)
{
    static_assert(3 * MORTON_MAX_DEPTH < 63, "Morton key depth exceeds 64 bits");
    if (local_particle_count < 0 || (local_particle_count > 0 && d_particles == nullptr) || ncrit < 1 || max_depth < 1 || max_depth > MORTON_MAX_DEPTH)
        return 1;

    const auto policy = thrust::cuda::par.on(stream);

    if (local_particle_count > 1)
    {
        thrust::sort(policy, d_particles, d_particles + local_particle_count, key_less{});
        int status = check_cuda(cudaStreamSynchronize(stream), "particle key sort");
        if (status != 0)
            return status;
    }

#ifdef P_SFC_COLLECT_METRICS
    TreeMetrics metrics;
    metrics.refinement_method = partition_aware ? "partition" : "dense";
#endif
    const unsigned long long key_space_end = 1ull << (3 * max_depth);
    int rank = 0, ranks = 1;
    MPI_Comm_rank(communicator, &rank);
    MPI_Comm_size(communicator, &ranks);
    std::vector<unsigned long long> partitions;
    thrust::device_vector<unsigned long long> device_partitions;
    if (partition_aware)
    {
        unsigned long long extrema[2] = {key_space_end, key_space_end};
        if (local_particle_count)
        {
            t_particle first, last;
            int status = check_cuda(cudaMemcpyAsync(&first, d_particles, sizeof(t_particle),
                                                    cudaMemcpyDeviceToHost, stream), "partition first particle");
            if (status) return status;
            status = check_cuda(cudaMemcpyAsync(&last, d_particles + local_particle_count - 1, sizeof(t_particle),
                                                cudaMemcpyDeviceToHost, stream), "partition last particle");
            if (status) return status;
            status = check_cuda(cudaStreamSynchronize(stream), "partition extrema synchronization");
            if (status) return status;
            extrema[0] = first.key;
            extrema[1] = last.key;
        }
        std::vector<unsigned long long> ranges(2 * ranks);
#ifdef P_SFC_COLLECT_METRICS
        const double start = MPI_Wtime();
#endif
        const int status = MPI_Allgather(extrema, 2, MPI_UNSIGNED_LONG_LONG, ranges.data(),
                                         2, MPI_UNSIGNED_LONG_LONG, communicator);
#ifdef P_SFC_COLLECT_METRICS
        metrics.mpi_seconds += MPI_Wtime() - start;
#endif
        if (status != MPI_SUCCESS) return 2;
        if (!partition_refinement::make_boundaries(ranges, key_space_end, partitions))
        {
            if (rank == 0) std::fprintf(stderr, "Partition-aware refinement requires disjoint, rank-ordered Morton ranges.\n");
            return 1;
        }
        device_partitions = partitions;
    }
    thrust::device_vector<unsigned long long> cornerstone(2);
    cornerstone[0] = 0;
    cornerstone[1] = key_space_end;

    for (int iteration = 0; iteration <= max_depth; ++iteration)
    {
        const int leaf_count = static_cast<int>(cornerstone.size()) - 1;
        thrust::device_vector<int> decisions(leaf_count);
        int status = 0, shared_count = -1;
        double communication_seconds = 0;
        if (partition_aware)
        {
            status = partition_decisions(d_particles, local_particle_count, cornerstone,
                partitions, device_partitions, rank, ncrit, communicator, stream,
                decisions, shared_count, communication_seconds);
            if (status) return status;
        }
        else
        {
            thrust::device_vector<unsigned long long> local_counts(leaf_count);
            cornerstone_histogram_kernel<<<grid_size(leaf_count), block_size, 0, stream>>>(
                d_particles, local_particle_count,
                thrust::raw_pointer_cast(cornerstone.data()), leaf_count,
                thrust::raw_pointer_cast(local_counts.data()));

            status = check_cuda(cudaGetLastError(), "cornerstone histogram launch");
            if (status != 0)
                return status;

            std::vector<unsigned long long> host_local_counts(leaf_count);
            std::vector<unsigned long long> host_global_counts(leaf_count);
            status = check_cuda(cudaMemcpyAsync(host_local_counts.data(),
                                                thrust::raw_pointer_cast(local_counts.data()),
                                                static_cast<std::size_t>(leaf_count) * sizeof(unsigned long long),
                                                cudaMemcpyDeviceToHost, stream),
                                "cornerstone histogram copy");
            if (status != 0)
                return status;
            status = check_cuda(cudaStreamSynchronize(stream), "cornerstone histogram synchronization");
            if (status != 0)
                return status;

#ifdef P_SFC_COLLECT_METRICS
            const double communication_start = MPI_Wtime();
#endif
            const int mpi_status = MPI_Allreduce(host_local_counts.data(), host_global_counts.data(),
                                                 leaf_count, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                                                 communicator);
#ifdef P_SFC_COLLECT_METRICS
            communication_seconds = MPI_Wtime() - communication_start;
#endif
            if (mpi_status != MPI_SUCCESS)
                return 2;

            thrust::device_vector<unsigned long long> global_counts(host_global_counts);
            rebalance_decision_kernel<<<grid_size(leaf_count), block_size, 0, stream>>>(
                thrust::raw_pointer_cast(cornerstone.data()),
                thrust::raw_pointer_cast(global_counts.data()), leaf_count,
                static_cast<unsigned long long>(ncrit),
                thrust::raw_pointer_cast(decisions.data()));
            status = check_cuda(cudaGetLastError(), "cornerstone rebalance decision launch");
            if (status != 0)
                return status;

        }

        const int split_count = static_cast<int>(thrust::count(policy,
                                                                decisions.begin(), decisions.end(), 8));
#ifdef P_SFC_COLLECT_METRICS
        metrics.iterations.push_back({iteration, static_cast<long long>(cornerstone.size()),
                                      static_cast<unsigned long long>(leaf_count),
                                      static_cast<unsigned long long>(split_count), communication_seconds, shared_count});
        metrics.refinements += split_count > 0;
        metrics.mpi_seconds += communication_seconds;
#endif
        if (split_count == 0)
            break;

        thrust::device_vector<int> offsets(leaf_count);
        thrust::exclusive_scan(policy, decisions.begin(), decisions.end(), offsets.begin());
        const int new_leaf_count = thrust::reduce(policy, decisions.begin(), decisions.end(), 0);
        thrust::device_vector<unsigned long long> updated_cornerstone(
            static_cast<std::size_t>(new_leaf_count) + 1);

        rebalance_cornerstone_kernel<<<grid_size(leaf_count), block_size, 0, stream>>>(
            thrust::raw_pointer_cast(cornerstone.data()),
            thrust::raw_pointer_cast(decisions.data()),
            thrust::raw_pointer_cast(offsets.data()), leaf_count,
            thrust::raw_pointer_cast(updated_cornerstone.data()));
        status = check_cuda(cudaGetLastError(), "cornerstone rebalance launch");
        if (status != 0)
            return status;
        status = check_cuda(cudaMemcpyAsync(
                                thrust::raw_pointer_cast(updated_cornerstone.data()) + new_leaf_count,
                                &key_space_end, sizeof(key_space_end), cudaMemcpyHostToDevice, stream),
                            "cornerstone endpoint copy");
        if (status != 0)
            return status;

        cornerstone.swap(updated_cornerstone);
    }

    const int leaf_count = static_cast<int>(cornerstone.size()) - 1;
    const int internal_count = (leaf_count - 1) / 7;
    if (leaf_count > INT_MAX - internal_count)
        return 3;
    const int node_count = leaf_count + internal_count;
    thrust::device_vector<unsigned long long> node_keys(node_count);
    generate_nodes_kernel<<<grid_size(leaf_count), block_size, 0, stream>>>(
        thrust::raw_pointer_cast(cornerstone.data()), leaf_count,
        thrust::raw_pointer_cast(node_keys.data()), max_depth);
    int status = check_cuda(cudaGetLastError(), "node key generation launch");
    if (status != 0)
        return status;

    thrust::sort(policy, node_keys.begin(), node_keys.end());

    std::vector<unsigned long long> level_markers(max_depth + 1);
    for (int level = 0; level <= max_depth; ++level)
        level_markers[level] = 1ull << (3 * level);
    thrust::device_vector<unsigned long long> device_level_markers(level_markers);
    thrust::device_vector<int> level_offsets(max_depth + 2);
    thrust::lower_bound(policy,
                        node_keys.begin(), node_keys.end(),
                        device_level_markers.begin(), device_level_markers.end(),
                        level_offsets.begin());
    level_offsets[max_depth + 1] = node_count;

    thrust::device_vector<int> child_offsets(node_count, 0);
    connectivity_kernel<<<grid_size(node_count), block_size, 0, stream>>>(
        thrust::raw_pointer_cast(node_keys.data()), node_count,
        thrust::raw_pointer_cast(level_offsets.data()),
        thrust::raw_pointer_cast(child_offsets.data()), max_depth);
    status = check_cuda(cudaGetLastError(), "octree connectivity launch");
    if (status != 0)
        return status;
    status = check_cuda(cudaStreamSynchronize(stream), "global octree construction");
    if (status != 0)
        return status;

    free_distributed_octree_gpu(tree, stream);
    status = copy_vector_to_raw(cornerstone, &tree.d_cornerstone, stream);
    if (status == 0)
        status = copy_vector_to_raw(node_keys, &tree.d_node_keys, stream);
    if (status == 0)
        status = copy_vector_to_raw(child_offsets, &tree.d_child_offsets, stream);
    if (status == 0)
        status = copy_vector_to_raw(level_offsets, &tree.d_level_offsets, stream);
    if (status != 0)
    {
        free_distributed_octree_gpu(tree, stream);
        return status;
    }

    tree.leaf_count = leaf_count;
    tree.node_count = node_count;
    tree.max_depth = max_depth;
    tree.ncrit = ncrit;
#ifdef P_SFC_COLLECT_METRICS
    metrics.nodes = node_count;
    metrics.leaves = leaf_count;
    int metrics_rank = 0;
    MPI_Comm_rank(communicator, &metrics_rank);
    if (metrics_rank == 0) {
        metrics.logical_nodes = node_count;
        metrics.logical_leaves = leaf_count;
    }
    metrics.memory_bytes = (static_cast<unsigned long long>(leaf_count) + 1) * sizeof(unsigned long long)
        + static_cast<unsigned long long>(node_count) * (sizeof(unsigned long long) + sizeof(int))
        + (max_depth + 2) * sizeof(int);
    tree.metrics = std::move(metrics);
#endif
    status = check_cuda(cudaStreamSynchronize(stream), "global octree final copy");
    if (status != 0)
        return status;

    return 0;
}

namespace
{
/**
 * @brief Compare a device array exactly against rank zero using bounded host buffers.
 * @param device Local device array.
 * @param count Number of elements, identical across ranks.
 * @param datatype MPI datatype matching T.
 * @param stream Stream on which the tree was built.
 * @param communicator Ranks holding the replicated topology.
 * @return Zero for identical arrays; nonzero for copy errors or a mismatch.
 */
template <typename T>
int compare_replica_array(const T *device, std::size_t count, MPI_Datatype datatype,
                          cudaStream_t stream, MPI_Comm communicator)
{
    constexpr std::size_t chunk_size = 65536;
    for (std::size_t offset = 0; offset < count; offset += chunk_size)
    {
        const int length = static_cast<int>(std::min(chunk_size, count - offset));
        std::vector<T> local(length), reference(length);
        int failed = cudaMemcpyAsync(local.data(), device + offset, length * sizeof(T),
                                     cudaMemcpyDeviceToHost, stream) != cudaSuccess;
        failed |= cudaStreamSynchronize(stream) != cudaSuccess;
        MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, communicator);
        if (failed)
            return 1;
        reference = local;
        MPI_Bcast(reference.data(), length, datatype, 0, communicator);
        failed = local != reference;
        MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, communicator);
        if (failed)
            return 1;
    }
    return 0;
}

/** @brief Check all replicated arrays during opt-in correctness runs. */
int check_tree_replicas(const DistributedGpuOctree &tree, cudaStream_t stream,
                        MPI_Comm communicator)
{
    int dimensions[4] = {tree.leaf_count, tree.node_count, tree.max_depth, tree.ncrit};
    int lower[4], upper[4];
    MPI_Allreduce(dimensions, lower, 4, MPI_INT, MPI_MIN, communicator);
    MPI_Allreduce(dimensions, upper, 4, MPI_INT, MPI_MAX, communicator);
    if (!std::equal(lower, lower + 4, upper))
        return 1;
    if (compare_replica_array(tree.d_cornerstone, static_cast<std::size_t>(tree.leaf_count) + 1,
                              MPI_UNSIGNED_LONG_LONG, stream, communicator) ||
        compare_replica_array(tree.d_node_keys, tree.node_count,
                              MPI_UNSIGNED_LONG_LONG, stream, communicator) ||
        compare_replica_array(tree.d_child_offsets, tree.node_count,
                              MPI_INT, stream, communicator) ||
        compare_replica_array(tree.d_level_offsets, tree.max_depth + 2,
                              MPI_INT, stream, communicator))
        return 1;
    return 0;
}
}

/**
 * @brief Write global leaf counts and replicated topology to a version-2 .gtree file.
 * @return Zero on success; nonzero for invalid input, MPI, CUDA, or file errors.
 * @pre All ranks participate. Histograms are reduced through host memory.
 *
 * @param tree Built tree with the same topology on every rank.
 * @param d_particles Local device particles sorted by Morton key.
 * @param local_particle_count Number of local particles.
 * @param filename Output path opened by rank zero.
 * @param stream CUDA stream for histogram calculation and copies.
 * @param communicator MPI communicator for reductions and write-status broadcast.
 */
int write_global_distributed_octree_gpu(const DistributedGpuOctree &tree,
                                         const t_particle *d_particles,
                                         int local_particle_count,
                                         const char *filename,
                                         cudaStream_t stream,
                                         MPI_Comm communicator)
{
    constexpr char magic[8] = {'P', 'S', 'F', 'C', 'G', 'T', 'R', 'E'};
    constexpr std::uint32_t version = 2;

    int invalid = !filename || tree.leaf_count < 1 || tree.node_count < 1 ||
        !tree.d_cornerstone || !tree.d_node_keys || !tree.d_child_offsets ||
        !tree.d_level_offsets || local_particle_count < 0 ||
        (local_particle_count > 0 && !d_particles);
    MPI_Allreduce(MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, communicator);
    if (invalid)
        return 1;

    const char *verify = std::getenv("P_SFC_VERIFY_REPLICAS");
    int verify_replicas = verify && std::strcmp(verify, "1") == 0;
    MPI_Allreduce(MPI_IN_PLACE, &verify_replicas, 1, MPI_INT, MPI_MAX, communicator);
    if (verify_replicas && check_tree_replicas(tree, stream, communicator) != 0)
    {
        std::fprintf(stderr, "GPU octree replicas differ or could not be read.\n");
        return 4;
    }

    int rank = 0;
    int rank_count = 1;
    MPI_Comm_rank(communicator, &rank);
    MPI_Comm_size(communicator, &rank_count);

    thrust::device_vector<unsigned long long> local_counts(tree.leaf_count);
    cornerstone_histogram_kernel<<<grid_size(tree.leaf_count), block_size, 0, stream>>>(
        d_particles, local_particle_count, tree.d_cornerstone, tree.leaf_count,
        thrust::raw_pointer_cast(local_counts.data()));
    int status = check_cuda(cudaGetLastError(), "global tree dump histogram launch");
    if (status != 0)
        return status;

    std::vector<unsigned long long> host_local_counts(tree.leaf_count);
    std::vector<unsigned long long> global_counts(tree.leaf_count);
    status = check_cuda(cudaMemcpyAsync(
                            host_local_counts.data(),
                            thrust::raw_pointer_cast(local_counts.data()),
                            static_cast<std::size_t>(tree.leaf_count) * sizeof(unsigned long long),
                            cudaMemcpyDeviceToHost, stream),
                        "global tree dump histogram copy");
    if (status != 0)
        return status;
    status = check_cuda(cudaStreamSynchronize(stream), "global tree dump synchronization");
    if (status != 0)
        return status;

    if (MPI_Allreduce(host_local_counts.data(), global_counts.data(), tree.leaf_count,
                      MPI_UNSIGNED_LONG_LONG, MPI_SUM, communicator) != MPI_SUCCESS)
        return 2;

    unsigned long long local_total = static_cast<unsigned long long>(local_particle_count);
    unsigned long long global_total = 0;
    if (MPI_Allreduce(&local_total, &global_total, 1, MPI_UNSIGNED_LONG_LONG,
                      MPI_SUM, communicator) != MPI_SUCCESS)
        return 2;

    int write_status = 0;
    if (rank == 0)
    {
        std::vector<unsigned long long> cornerstone(
            static_cast<std::size_t>(tree.leaf_count) + 1);
        std::vector<unsigned long long> node_keys(tree.node_count);
        std::vector<int> child_offsets(tree.node_count);
        std::vector<int> level_offsets(static_cast<std::size_t>(tree.max_depth) + 2);

        status = check_cuda(cudaMemcpyAsync(
                                cornerstone.data(), tree.d_cornerstone,
                                cornerstone.size() * sizeof(unsigned long long),
                                cudaMemcpyDeviceToHost, stream),
                            "global tree dump cornerstone copy");
        if (status == 0)
            status = check_cuda(cudaMemcpyAsync(
                                    node_keys.data(), tree.d_node_keys,
                                    node_keys.size() * sizeof(unsigned long long),
                                    cudaMemcpyDeviceToHost, stream),
                                "global tree dump node key copy");
        if (status == 0)
            status = check_cuda(cudaMemcpyAsync(
                                    child_offsets.data(), tree.d_child_offsets,
                                    child_offsets.size() * sizeof(int),
                                    cudaMemcpyDeviceToHost, stream),
                                "global tree dump child offset copy");
        if (status == 0)
            status = check_cuda(cudaMemcpyAsync(
                                    level_offsets.data(), tree.d_level_offsets,
                                    level_offsets.size() * sizeof(int),
                                    cudaMemcpyDeviceToHost, stream),
                                "global tree dump level offset copy");
        if (status == 0)
            status = check_cuda(cudaStreamSynchronize(stream), "global tree dump copies");
        if (status != 0)
        {
            write_status = status;
        }
        else
        {
            std::vector<unsigned char> output;
            output.reserve(48 + cornerstone.size() * sizeof(unsigned long long) +
                           global_counts.size() * sizeof(unsigned long long) +
                           node_keys.size() * sizeof(unsigned long long) +
                           child_offsets.size() * sizeof(int) +
                           level_offsets.size() * sizeof(int));
            output.insert(output.end(), magic, magic + sizeof(magic));
            append_binary(output, version);
            append_binary(output, static_cast<std::uint32_t>(tree.max_depth));
            append_binary(output, static_cast<std::uint32_t>(tree.ncrit));
            append_binary(output, static_cast<std::uint32_t>(rank_count));
            append_binary(output, static_cast<std::uint64_t>(global_total));
            append_binary(output, static_cast<std::uint64_t>(tree.leaf_count));
            append_binary(output, static_cast<std::uint64_t>(tree.node_count));
            for (const auto value : cornerstone)
                append_binary(output, static_cast<std::uint64_t>(value));
            for (const auto value : global_counts)
                append_binary(output, static_cast<std::uint64_t>(value));
            for (const auto value : node_keys)
                append_binary(output, static_cast<std::uint64_t>(value));
            for (const auto value : child_offsets)
                append_binary(output, static_cast<std::int32_t>(value));
            for (const auto value : level_offsets)
                append_binary(output, static_cast<std::int32_t>(value));

            FILE *file = std::fopen(filename, "wb");
            if (!file || std::fwrite(output.data(), 1, output.size(), file) != output.size())
                write_status = 3;
            if (file && std::fclose(file) != 0)
                write_status = 3;
        }
    }

    MPI_Bcast(&write_status, 1, MPI_INT, 0, communicator);
    MPI_Barrier(communicator);
    return write_status;
}
