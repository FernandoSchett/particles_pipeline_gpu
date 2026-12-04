#ifndef P_SFC_TREE_METRICS_HPP
#define P_SFC_TREE_METRICS_HPP
#ifdef P_SFC_COLLECT_METRICS
#include <vector>
#include "particle_types.hpp"

struct RefinementMetrics
{
    int level = 0;
    long long cornerstones = -1; // CPU has no cornerstone array.
    unsigned long long cells = 0;
    unsigned long long splits = 0;
    double mpi_seconds = 0;
    int shared_cells = -1; // GPU partition crossings; -1 for dense/CPU.
};

struct TreeMetrics
{
    std::vector<RefinementMetrics> iterations;
    const char *refinement_method = "cpu";
    unsigned long long nodes = 0, leaves = 0;
    unsigned long long logical_nodes = 0, logical_leaves = 0;
    unsigned long long memory_bytes = 0;
    int refinements = 0;
    double mpi_seconds = 0;
};

// Called after tree_end: CSV I/O and metric reductions are not in T_tree.
void write_tree_metrics(const ExecConfig &cfg, const TreeMetrics &metrics, double tree_seconds);
#endif
#endif
