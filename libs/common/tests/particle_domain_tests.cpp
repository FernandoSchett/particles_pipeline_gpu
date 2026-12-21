#include "particle_domain.hpp"
#include "utils.hpp"
#include "file_handling.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    ExecConfig cfg{};
    int failures = 0;
    auto check = [&](bool valid) { failures += !valid; };

    int ranks;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    exec_times times{double(rank), double(ranks - rank), 2.0 * rank,
                     3.0 * (ranks - rank), 4.0 * rank, 100.0 + rank};
    reduce_execution_times(times, MPI_COMM_WORLD);
    if (rank == 0) {
        check(times.alloc_time == ranks - 1 && times.gen_time == ranks);
        check(times.splitters_time == 2 * (ranks - 1) && times.dist_time == 3 * ranks);
        check(times.tree_time == 4 * (ranks - 1) && times.total_time == 100 + ranks - 1);
    }
    // Analytic extrema of the original torus: preserve geometry, expand Morton domain.
    for (int power : {0, 3, 8}) {
        cfg.dist_type = DIST_TORUS;
        cfg.box_length = std::pow(10.0, power);
        cfg.major_r = static_cast<int>(0.4 * cfg.box_length);
        cfg.minor_r = static_cast<int>(0.2 * cfg.box_length);
        for (double &origin : cfg.box_origin) origin = 0;
        const double center = cfg.box_length / 2;
        setup_generated_morton_domain(cfg);
        for (int theta = 0; theta < 24; ++theta)
            for (int phi = 0; phi < 24; ++phi) {
                const double t = theta * std::acos(-1.0) / 12, f = phi * std::acos(-1.0) / 12;
                const double xyz[] = {center + (cfg.major_r + cfg.minor_r * std::cos(f)) * std::cos(t),
                                      center + (cfg.major_r + cfg.minor_r * std::cos(f)) * std::sin(t),
                                      center + cfg.minor_r * std::sin(f)};
                for (int axis = 0; axis < 3; ++axis)
                    check(xyz[axis] >= cfg.box_origin[axis] && xyz[axis] - cfg.box_origin[axis] < cfg.box_length);
            }
    }

    // Rank zero owns both extrema; every other rank is empty.
    t_particle sample[2]{};
    sample[0].coord[0] = -10; sample[0].coord[1] = 5; sample[0].coord[2] = -2;
    sample[1].coord[0] = 20; sample[1].coord[1] = 7; sample[1].coord[2] = 3;
    check(fit_particle_domain(sample, rank == 0 ? 2 : 0, cfg, MPI_COMM_WORLD) == 0);
    check(cfg.box_origin[0] == -10 && cfg.box_origin[1] == 5 && cfg.box_origin[2] == -2);
    check(cfg.box_length > 30 && cfg.box_length < 31);
    check(sample[0].coord[0] == -10 && sample[1].coord[0] == 20);

    check(fit_particle_domain(sample, 0, cfg, MPI_COMM_WORLD) == 0);
    check(cfg.box_length == 1 && cfg.box_origin[0] == 0);
    check(fit_particle_domain(sample, 1, cfg, MPI_COMM_WORLD) == 0);
    check(cfg.box_length == 1 && cfg.box_origin[0] == -10);

    sample[0].coord[0] = std::numeric_limits<double>::quiet_NaN();
    check(fit_particle_domain(sample, rank == 0 ? 1 : 0, cfg, MPI_COMM_WORLD) != 0);

    if (argc > 1)
    {
        t_pepc_particle *input = nullptr;
        t_particle *particles = nullptr;
        int64_t total = 0, count = 0;
        if (parallel_read_pepc_particles(MPI_COMM_WORLD, &input, argv[1], &total, &count) != 0)
            MPI_Abort(MPI_COMM_WORLD, 1);
        pepc_to_simple_particle_array(rank, &input, &particles, count);
        check(total == 10000);
        check(count == total / ranks + (rank < total % ranks));
        // Compare each rank's entire slice against the original restart.
        const int64_t first = rank * (total / ranks) + std::min<int64_t>(rank, total % ranks);
        std::ifstream reference(argv[1], std::ios::binary);
        reference.seekg(128 + first * 216);
        for (int64_t i = 0; i < count; ++i)
        {
            char bytes[216];
            check(reference.read(bytes, sizeof(bytes)) &&
                  std::memcmp(bytes, input + i, sizeof(bytes)) == 0);
        }
        check(fit_particle_domain(particles, count, cfg, MPI_COMM_WORLD) == 0);
        check(std::abs(cfg.box_origin[0] - (-22490.512274739398)) < 1e-8);
        check(std::abs(cfg.box_length - 45081.157732007385) < 1e-8);
        for (int64_t i = 0; i < count; ++i)
            for (int axis = 0; axis < 3; ++axis)
            {
                const double offset = particles[i].coord[axis] - cfg.box_origin[axis];
                check(offset >= 0 && offset < cfg.box_length);
                check(particles[i].coord[axis] == input[i].x[axis]);
            }
        std::free(input);
        std::free(particles);
    }
    int total_failures = 0;
    MPI_Allreduce(&failures, &total_failures, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0)
        std::printf("Particle domain checks: %s\n", total_failures ? "FAIL" : "PASS");
    MPI_Finalize();
    return total_failures ? 1 : 0;
}
