#include "tree_metrics.hpp"
#ifdef P_SFC_COLLECT_METRICS
#include <mpi.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <string>
#include <stdexcept>

void write_tree_metrics(const ExecConfig &cfg, const TreeMetrics &metrics, double tree_seconds)
{
    // These extra reductions and file writes occur strictly after tree_end.
    unsigned long long run_id = 0;
    if (cfg.rank == 0)
        run_id = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    MPI_Bcast(&run_id, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    unsigned long long local[3] = {metrics.logical_nodes, metrics.logical_leaves, metrics.memory_bytes};
    unsigned long long global[3] = {};
    double times[2] = {tree_seconds, metrics.mpi_seconds}, global_times[2] = {};
    int global_refinements = 0;
    MPI_Reduce(local, global, 3, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(times, global_times, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&metrics.refinements, &global_refinements, 1, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);
    try {
        const std::string filename = std::string(cfg.output_dir) + "/tree_metrics_" + cfg.device
            + "_rank" + std::to_string(cfg.rank) + ".csv";
        const bool header = !std::filesystem::exists(filename) || std::filesystem::file_size(filename) == 0;
        std::ofstream out(filename, std::ios::app);
        if (header)
            out << "run_id,device,mode,power,seed,ncrit,maxdepth,nprocs,rank,scope,phase,iteration,cornerstones,cells,subdivisions,mpi_seconds,M,L,K,tree_memory_bytes,T_tree\n";
        out << std::setprecision(17);
        auto prefix = [&](const char *scope, const char *phase) {
            out << run_id << ',' << cfg.device << ',' << (cfg.exp_type == WEAK_SCALING ? "weak" : "strong")
                << ',' << cfg.power << ',' << cfg.seed << ',' << cfg.ncrit << ',' << cfg.max_depth
                << ',' << cfg.nprocs << ',' << cfg.rank << ',' << scope << ',' << phase << ',';
        };
        for (const auto &iteration : metrics.iterations) {
            prefix("rank", "refinement");
            out << iteration.level << ',';
            if (iteration.cornerstones >= 0) out << iteration.cornerstones;
            out << ',' << iteration.cells << ',' << iteration.splits << ',' << iteration.mpi_seconds
                << ",,,,,\n";
        }
        prefix("rank", "summary");
        out << ",,,," << metrics.mpi_seconds << ',' << metrics.nodes << ',' << metrics.leaves << ','
            << metrics.refinements << ',' << metrics.memory_bytes << ',' << tree_seconds << '\n';
        if (cfg.rank == 0) {
            prefix("global", "summary");
            out << ",,,," << global_times[1] << ',' << global[0] << ',' << global[1] << ','
                << global_refinements << ',' << global[2] << ',' << global_times[0] << '\n';
        }
        out.close();
        if (!out) throw std::runtime_error("Could not write " + filename);
        if (std::string(cfg.device) == "gpu") {
            const std::string refinement_file = std::string(cfg.output_dir)
                + "/tree_refinement_gpu_rank" + std::to_string(cfg.rank) + ".csv";
            const bool new_file = !std::filesystem::exists(refinement_file)
                || std::filesystem::file_size(refinement_file) == 0;
            std::ofstream refinement(refinement_file, std::ios::app);
            if (new_file)
                refinement << "run_id,method,nprocs,rank,iteration,leaves,shared_leaves,reduced_counts,split_ids,mpi_seconds\n";
            refinement << std::setprecision(17);
            for (const auto &iteration : metrics.iterations) {
                refinement << run_id << ',' << metrics.refinement_method << ',' << cfg.nprocs << ','
                    << cfg.rank << ',' << iteration.level << ',' << iteration.cells << ',';
                if (iteration.shared_cells >= 0) refinement << iteration.shared_cells;
                refinement << ',' << (iteration.shared_cells >= 0
                    ? static_cast<unsigned long long>(iteration.shared_cells) : iteration.cells)
                    << ',' << (iteration.shared_cells >= 0 ? iteration.splits : 0)
                    << ',' << iteration.mpi_seconds << '\n';
            }
            refinement.close();
            if (!refinement) throw std::runtime_error("Could not write " + refinement_file);
        }
    } catch (const std::exception &error) {
        std::fprintf(stderr, "Tree metrics: %s\n", error.what());
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#endif
