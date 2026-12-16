#include "distributed_octree.hcu"
#include "particles_gpu.hcu"
#include "utils.hpp"
#include "partition_refinement_reference.hpp"
#include <iostream>
using namespace refinement_test;
void cuda_check(cudaError_t code) { require(code == cudaSuccess, cudaGetErrorString(code)); }
template<class T> std::vector<T> host(const T *data, std::size_t n) {
    std::vector<T> result(n);
    cuda_check(cudaMemcpy(result.data(), data, n * sizeof(T), cudaMemcpyDeviceToHost));
    return result;
}
int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    try {
        int devices = 0;
        cuda_check(cudaGetDeviceCount(&devices));
        require(devices > 0, "No CUDA GPU");
        MPI_Comm node;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
        int local_rank;
        MPI_Comm_rank(node, &local_rank);
        MPI_Comm_free(&node);
        cuda_check(cudaSetDevice(local_rank % devices));
        cudaStream_t stream;
        cuda_check(cudaStreamCreate(&stream));
        // Validate the native GPU torus generator against the corrected Morton domain.
        for (int power : {0, 3, 8}) {
            ExecConfig cfg{};
            cfg.dist_type = DIST_TORUS;
            cfg.box_length = std::pow(10.0, power);
            cfg.major_r = static_cast<int>(0.4 * cfg.box_length);
            cfg.minor_r = static_cast<int>(0.2 * cfg.box_length);
            t_particle *generated = nullptr;
            cuda_check(cudaMalloc(&generated, 1024 * sizeof(t_particle)));
            torus_distribution_kernel<<<4, 256, 0, stream>>>(generated, 1024,
                cfg.major_r, cfg.minor_r, cfg.box_length, 67 + rank);
            cuda_check(cudaStreamSynchronize(stream));
            setup_generated_morton_domain(cfg);
            for (const auto &particle : host(generated, 1024))
                for (int axis = 0; axis < 3; ++axis)
                    require(particle.coord[axis] >= cfg.box_origin[axis] &&
                            particle.coord[axis] - cfg.box_origin[axis] < cfg.box_length,
                            "Native GPU torus exceeds Morton domain");
            cuda_check(cudaFree(generated));
        }
        for (int depth : {1, 3, 20}) for (int ncrit : {1, 4, 64})
        for (bool last_rank_only : {false, true}) for (auto keys : cases(depth)) {
            std::sort(keys.begin(), keys.end());
            const auto local = last_rank_only
                ? (rank == ranks - 1 ? keys : std::vector<Key>{}) : local_keys(keys, rank, ranks);
            std::vector<t_particle> particles(local.size());
            for (std::size_t i = 0; i < local.size(); ++i) particles[i].key = local[i];
            t_particle *device = nullptr;
            if (!particles.empty()) {
                cuda_check(cudaMalloc(&device, particles.size() * sizeof(t_particle)));
                cuda_check(cudaMemcpy(device, particles.data(), particles.size() * sizeof(t_particle), cudaMemcpyHostToDevice));
            }
            DistributedGpuOctree dense, partition;
            require(build_global_distributed_octree_gpu(dense, device, local.size(), ncrit,
                        stream, MPI_COMM_WORLD, depth, false) == 0, "Dense build failed");
            require(build_global_distributed_octree_gpu(partition, device, local.size(), ncrit,
                        stream, MPI_COMM_WORLD, depth, true) == 0, "Partition build failed");
            require(dense.leaf_count == partition.leaf_count && dense.node_count == partition.node_count, "Tree sizes differ");
            require(host(dense.d_cornerstone, dense.leaf_count+1) == host(partition.d_cornerstone, partition.leaf_count+1), "Cornerstones differ");
            require(host(dense.d_node_keys, dense.node_count) == host(partition.d_node_keys, partition.node_count), "Node keys differ");
            require(host(dense.d_child_offsets, dense.node_count) == host(partition.d_child_offsets, partition.node_count), "Connectivity differs");
            require(host(dense.d_level_offsets, depth+2) == host(partition.d_level_offsets, depth+2), "Levels differ");
            std::vector<Key> expected;
            reference_leaves(keys, 0, 1ull << (3 * depth), ncrit, expected);
            expected.push_back(1ull << (3 * depth));
            require(host(partition.d_cornerstone, partition.leaf_count+1) == expected, "Recursive reference differs");
            require(partition.d_cornerstone == thrust::raw_pointer_cast(partition.cornerstone_storage.data()) &&
                    partition.d_node_keys == thrust::raw_pointer_cast(partition.node_key_storage.data()) &&
                    partition.d_child_offsets == thrust::raw_pointer_cast(partition.child_storage.data()) &&
                    partition.d_level_offsets == thrust::raw_pointer_cast(partition.level_storage.data()),
                    "Tree views must alias the owned vectors");
            free_distributed_octree_gpu(dense, stream);
            free_distributed_octree_gpu(partition, stream);
            require(!partition.d_cornerstone && !partition.d_node_keys && !partition.d_child_offsets &&
                    !partition.d_level_offsets && partition.cornerstone_storage.capacity() == 0 &&
                    partition.node_key_storage.capacity() == 0 && partition.child_storage.capacity() == 0 &&
                    partition.level_storage.capacity() == 0, "Tree storage not released");
            free_distributed_octree_gpu(partition, stream);
            cuda_check(cudaStreamSynchronize(stream));
            if (device) cuda_check(cudaFree(device));
        }
        cuda_check(cudaStreamDestroy(stream));
        if (rank == 0) std::cout << "GPU dense/partition topology and reference: PASS\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
}
