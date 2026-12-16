// Validation only: both production pipelines run on copies of one host input.
#include "particles_cpu.hpp"
#include "particles_gpu.hcu"
#include "distributed_octree.hcu"
#include "utils.hpp"
#include "prefix_histogram.hpp"
#include <thrust/iterator/transform_iterator.h>
#include <fstream>
#include <iomanip>
#include <tuple>
#include <numeric>
#include <stdexcept>

namespace {
void require(bool ok, const char *message)
{
    if (!ok) throw std::runtime_error(message);
}
void cuda_check(cudaError_t status)
{
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template<class T> std::vector<T> host_copy(const T *device, std::size_t count)
{
    std::vector<T> values(count);
    if (count) cuda_check(cudaMemcpy(values.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost));
    return values;
}
struct ParticleOrder {
    __host__ __device__ bool operator()(const t_particle &a, const t_particle &b) const { return a.key < b.key; }
};
struct ParticleKey {
    __host__ __device__ unsigned long long operator()(const t_particle &p) const { return p.key; }
};
void same_particles(std::vector<t_particle> cpu, std::vector<t_particle> gpu)
{
    require(cpu.size() == gpu.size(), "CPU/GPU local particle counts differ.");
    auto canonical = [](const t_particle &p) {
        return std::make_tuple(p.key, p.coord[0], p.coord[1], p.coord[2]);
    };
    auto less = [&](const t_particle &a, const t_particle &b) { return canonical(a) < canonical(b); };
    std::sort(cpu.begin(), cpu.end(), less);
    std::sort(gpu.begin(), gpu.end(), less);
    for (std::size_t i = 0; i < cpu.size(); ++i)
        require(canonical(cpu[i]) == canonical(gpu[i]), "CPU/GPU particles or keys differ on this rank.");
}
// Export the actual post-redistribution owner, independent of particle metadata.
void write_ownership(const ExecConfig &cfg, std::size_t before,
                     const std::vector<t_particle> &particles)
{
    const std::string base = std::string(cfg.output_dir) + "/rank" + std::to_string(cfg.rank);
    std::ofstream counts(base + "_counts.csv");
    counts << "rank,before,after\n" << cfg.rank << ',' << before << ',' << particles.size() << '\n';
    counts.close();
    require(bool(counts), "Cannot write rank counts.");
    std::ofstream points(base + "_points.csv");
    points << "x,y,z\n" << std::setprecision(17);
    for (const auto &p : particles)
        points << p.coord[0] << ',' << p.coord[1] << ',' << p.coord[2] << '\n';
    points.close();
    require(bool(points), "Cannot write redistributed GPU coordinates.");
}
void write_histogram(const std::string &path, const std::vector<unsigned long long> &prefix,
                     const std::vector<unsigned long long> &tree)
{
    std::ofstream out(path);
    out << "prefix,cpu_prefix_count,gpu_tree_count\n";
    for (std::size_t i = 0; i < prefix.size(); ++i)
        out << i << ',' << prefix[i] << ',' << tree[i] << '\n';
    out.close();
    require(bool(out), "Cannot write histogram CSV.");
}
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    register_MPI_Particle(&MPI_particle);
    ExecConfig cfg{};
    MPI_Comm_rank(MPI_COMM_WORLD, &cfg.rank);
    MPI_Comm_size(MPI_COMM_WORLD, &cfg.nprocs);
    try {
        parse_execution_args(argc, argv, cfg);
        setup_output_directory(cfg);
        setup_particles_box_length(cfg);
        int level = 1;
        if (const char *value = std::getenv("VALIDATION_DEPTH")) {
            char *end = nullptr;
            const long parsed = std::strtol(value, &end, 10);
            require(end != value && *end == 0 && parsed >= 0 && parsed <= 6,
                    "VALIDATION_DEPTH must be 0..6.");
            level = static_cast<int>(parsed);
        }
        require(level <= cfg.max_depth, "VALIDATION_DEPTH exceeds maxdepth.");
        int devices = 0;
        cuda_check(cudaGetDeviceCount(&devices));
        require(devices > 0, "No CUDA device available.");
        MPI_Comm local;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, cfg.rank, MPI_INFO_NULL, &local);
        int local_rank = 0;
        MPI_Comm_rank(local, &local_rank);
        cuda_check(cudaSetDevice(local_rank % devices));
        MPI_Comm_free(&local);
        cudaStream_t stream;
        cuda_check(cudaStreamCreate(&stream));

        // Generate/read once on host, then copy the same initial particles to GPU.
        t_particle *cpu = nullptr;
        int status = 0;
        switch (cfg.dist_type) {
        case DIST_PEPC: status = pepc_distribution_cpu(&cpu, cfg, MPI_COMM_WORLD); break;
        case DIST_TRIANGLE: status = triangle_distribution(&cpu, cfg.length_per_rank, cfg.box_length, cfg.seed + cfg.rank); break;
        case DIST_TORUS: status = torus_distribution(&cpu, cfg.length_per_rank, cfg.major_r, cfg.minor_r, cfg.box_length, cfg.seed + cfg.rank); break;
        default: status = box_distribution(&cpu, cfg.length_per_rank, cfg.box_length, cfg.seed + cfg.rank); break;
        }
        require(status == 0, "Host input generation failed.");
        setup_generated_morton_domain(cfg);
        for (int i = 0; i < cfg.length_per_rank; ++i)
            for (int axis = 0; axis < 3; ++axis)
                require(cpu[i].coord[axis] >= cfg.box_origin[axis] &&
                        cpu[i].coord[axis] - cfg.box_origin[axis] < cfg.box_length,
                        "Generated particle lies outside the Morton domain.");
        int cpu_count = cfg.length_per_rank, gpu_count = cpu_count, capacity = cpu_count;
        t_particle *gpu = nullptr;
        cuda_check(cudaMalloc(&gpu, std::max<std::size_t>(1, gpu_count) * sizeof(t_particle)));
        if (gpu_count) cuda_check(cudaMemcpy(gpu, cpu, gpu_count * sizeof(t_particle), cudaMemcpyHostToDevice));
        require(generate_particles_keys(cpu, cpu_count, cfg.box_length,
                cfg.box_origin[0], cfg.box_origin[1], cfg.box_origin[2], cfg.max_depth) == 0,
                "CPU key generation failed.");
        const int grid = std::max(1, std::min(4096, static_cast<int>((static_cast<long long>(gpu_count) + 255) / 256)));
        generate_keys_kernel<<<grid, 256, 0, stream>>>(gpu, gpu_count, cfg.box_length,
                cfg.box_origin[0], cfg.box_origin[1], cfg.box_origin[2], cfg.max_depth);
        cuda_check(cudaGetLastError());
        cuda_check(cudaStreamSynchronize(stream));
        std::vector<t_particle> initial;
        if (cpu_count) initial.assign(cpu, cpu + cpu_count);
        same_particles(initial, host_copy(gpu, gpu_count));

        std::vector<unsigned long long> cpu_splitters, gpu_splitters;
        discover_splitters_cpu(cpu, cpu_count, cpu_splitters);
        discover_splitters_gpu(gpu, gpu_count, stream, gpu_splitters);
        require(cpu_splitters == gpu_splitters, "CPU/GPU splitters differ.");
        if (cfg.nprocs > 1) {
            require(redistribute_by_splitters_cpu(&cpu, &cpu_count, cpu_splitters) == 0,
                    "CPU redistribution failed.");
            redistribute_by_splitters_gpu(&gpu, &gpu_count, &capacity, gpu_splitters, stream);
        }
        sort_particles_by_key_cpu(cpu, cpu_count);
        const auto policy = thrust::cuda::par.on(stream);
        auto device_particles = thrust::device_pointer_cast(gpu);
        thrust::sort(policy, device_particles, device_particles + gpu_count,
                     ParticleOrder{});
        cuda_check(cudaStreamSynchronize(stream));
        std::vector<t_particle> sorted_cpu;
        if (cpu_count) sorted_cpu.assign(cpu, cpu + cpu_count);
        const auto sorted_gpu = host_copy(gpu, gpu_count);
        require(std::is_sorted(sorted_cpu.begin(), sorted_cpu.end(), ParticleOrder{}) &&
                std::is_sorted(sorted_gpu.begin(), sorted_gpu.end(), ParticleOrder{}),
                "Particle keys are not sorted after redistribution.");
        same_particles(sorted_cpu, sorted_gpu);
        require(validate_mpi_key_boundaries(cpu, cpu_count, MPI_COMM_WORLD) == 0,
                "CPU MPI key boundaries invalid.");
        unsigned long long local_count = cpu_count, total_count = 0;
        MPI_Allreduce(&local_count, &total_count, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        require(total_count == static_cast<unsigned long long>(cfg.total_particles), "Particle total changed.");

        // Prefix histogram is computed before tree construction, solely from host keys.
        const int bins = 1 << (3 * level);
        std::vector<unsigned long long> prefix(bins, 0);
        for (const auto &p : sorted_cpu) ++prefix[static_cast<unsigned long long>(p.key) >> (3 * (cfg.max_depth - level))];

        DistributedGpuOctree tree;
        require(build_global_distributed_octree_gpu(tree, gpu, gpu_count, cfg.ncrit,
                stream, MPI_COMM_WORLD, cfg.max_depth) == 0, "GPU tree build failed.");
        cuda_check(cudaStreamSynchronize(stream));
        auto cornerstone = host_copy(tree.d_cornerstone, tree.leaf_count + 1);
        auto keys = host_copy(tree.d_node_keys, tree.node_count);
        auto children = host_copy(tree.d_child_offsets, tree.node_count);
        auto levels = host_copy(tree.d_level_offsets, cfg.max_depth + 2);
        require(levels.front() == 0 && levels.back() == tree.node_count,
                "Invalid level offset endpoints.");
        for (int d = 0; d <= cfg.max_depth; ++d) {
            require(levels[d] >= 0 && levels[d] <= levels[d + 1] && levels[d + 1] <= tree.node_count,
                    "Invalid level offset range.");
            for (long long i = levels[d]; i < levels[d + 1]; ++i)
                require(keys[i] >= (1ull << (3 * d)) && keys[i] < (2ull << (3 * d)),
                        "Node outside its recorded level.");
        }
        // Populate leaf occupancies on GPU using actual cornerstone intervals.
        // The tree stores connectivity, not particle counts, so these accompany it.
        thrust::device_vector<int> offsets(tree.leaf_count + 1);
        auto particle_keys = thrust::make_transform_iterator(device_particles, ParticleKey{});
        auto boundaries = thrust::device_pointer_cast(tree.d_cornerstone);
        thrust::lower_bound(policy, particle_keys, particle_keys + gpu_count,
                            boundaries, boundaries + tree.leaf_count + 1, offsets.begin());
        cuda_check(cudaStreamSynchronize(stream));
        auto positions = host_copy(thrust::raw_pointer_cast(offsets.data()), offsets.size());
        std::vector<unsigned long long> counts(tree.leaf_count);
        for (long long i = 0; i < tree.leaf_count; ++i) counts[i] = positions[i + 1] - positions[i];
        const auto actual = tree_prefix_histogram(keys, children, cornerstone, counts, cfg.max_depth, level);
        const std::string stem = std::string(cfg.output_dir) + "/prefix_n" + std::to_string(cfg.nprocs)
            + "_ncrit" + std::to_string(cfg.ncrit) + "_maxdepth" + std::to_string(cfg.max_depth)
            + "_level" + std::to_string(level);
        write_histogram(stem + "_rank" + std::to_string(cfg.rank) + ".csv", prefix, actual);
        require(prefix == actual, "CPU prefix and GPU tree histogram differ on this rank.");
        std::vector<unsigned long long> global_prefix(bins), global_tree(bins);
        MPI_Reduce(prefix.data(), global_prefix.data(), bins, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(actual.data(), global_tree.data(), bins, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        if (cfg.rank == 0) {
            write_histogram(stem + "_global.csv", global_prefix, global_tree);
            require(global_prefix == global_tree, "Global histograms differ.");
            std::printf("CPU/GPU same-input redistribution and tree traversal: PASS (ranks=%d, level=%d, particles=%llu)\n",
                        cfg.nprocs, level, total_count);
        }
        if (std::getenv("P_SFC_EXPORT_OWNERSHIP"))
            write_ownership(cfg, initial.size(), sorted_gpu);
        free_distributed_octree_gpu(tree, stream);
        cuda_check(cudaFree(gpu));
        cuda_check(cudaStreamDestroy(stream));
        std::free(cpu);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "rank %d validation FAIL: %s\n", cfg.rank, error.what());
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Type_free(&MPI_particle);
    MPI_Finalize();
    return 0;
}
