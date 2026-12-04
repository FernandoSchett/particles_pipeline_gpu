#ifndef P_SFC_UTILS_HPP
#define P_SFC_UTILS_HPP

#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <limits>
#include <cmath>
#include <vector>
#include <array>
#include <mpi.h>

#include "particle_types.hpp"

/**
 * @brief Parse shared positional arguments: distribution power seed mode algorithm input ncrit maxdepth.
 * @param argc Number of command-line arguments.
 * @param argv Positional arguments; use "-" for the default input file.
 * @param cfg Execution configuration; rank must be initialized before parsing.
 * @details ncrit defaults to 1; maxdepth defaults to 15 and accepts 1..20.
 * Invalid options abort MPI before particle allocation or CUDA initialization.
 */
void parse_execution_args(int argc, char **argv, ExecConfig &cfg);

void print_particles(t_particle *particle_array, int size, int rank);

void print_pepc_particles(t_pepc_particle *particle_array, int size, int rank);

void setup_particles_box_length(ExecConfig &cfg);

/** @brief Fit the Morton cube to the analytic torus bounds after coordinate generation. */
void setup_generated_morton_domain(ExecConfig &cfg);

/** @brief Collect component-wise maximum elapsed times on rank zero, outside timed regions. */
void reduce_execution_times(exec_times &times, MPI_Comm comm);

/** @brief Execution provenance derived from compilation, not from environment labels. */
const char *execution_mode();

/** @brief Create the output directory collectively; P_SFC_OUTPUT_DIR overrides the default. */
void setup_output_directory(ExecConfig &cfg);

void log_results(const ExecConfig &cfg, const exec_times &times, const char *results_path);

static inline bool key_less(const t_particle &a, const t_particle &b);

static inline long long count_leq(const t_particle *particles, int n, unsigned long long val);

struct particle_less
{
    inline bool operator()(const t_particle &a, const t_particle &b) const;
};
struct particle_rightshift
{
    inline unsigned long long operator()(const t_particle &p, unsigned offset) const;
};

#endif
