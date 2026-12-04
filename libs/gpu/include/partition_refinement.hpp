#ifndef P_SFC_PARTITION_REFINEMENT_HPP
#define P_SFC_PARTITION_REFINEMENT_HPP

#include <algorithm>
#include <climits>
#include <vector>
#include <mpi.h>

namespace partition_refinement
{
using Key = unsigned long long;

// Ranges contain {minimum, maximum}; end denotes an empty rank. Equal keys
// must stay together. Empty ranks receive repeated boundaries (zero width).
inline bool make_boundaries(const std::vector<Key>& ranges, Key end,
                            std::vector<Key>& boundaries)
{
    const int ranks = static_cast<int>(ranges.size() / 2);
    Key previous = 0;
    bool have_previous = false;
    for (int r = 0; r < ranks; ++r)
    {
        const Key first = ranges[2*r], last = ranges[2*r+1];
        if (first == end) continue;
        if (first > last || last >= end || (have_previous && first <= previous)) return false;
        previous = last;
        have_previous = true;
    }
    boundaries.assign(ranks + 1, end);
    for (int r = ranks - 1; r > 0; --r)
        boundaries[r] = ranges[2*r] == end ? boundaries[r+1] : ranges[2*r];
    boundaries[0] = 0;
    return true;
}

// Only strict interior crossings are shared. Aligned/repeated boundaries do
// not introduce extra leaves; several boundaries can cross the same leaf.
inline std::vector<int> shared_leaves(const std::vector<int>& crossing)
{
    std::vector<int> shared;
    for (int leaf : crossing) if (leaf >= 0) shared.push_back(leaf);
    std::sort(shared.begin(), shared.end());
    shared.erase(std::unique(shared.begin(), shared.end()), shared.end());
    return shared;
}

// Replicate sparse split IDs, not a dense occupancy histogram. Each owned leaf
// is emitted by its owner; rank zero emits the globally decided shared leaves.
inline int exchange_splits(const std::vector<int>& local, std::vector<int>& global,
                           MPI_Comm comm, double *mpi_seconds = nullptr)
{
    int ranks;
    MPI_Comm_size(comm, &ranks);
    if (ranks == 1) { global = local; return 0; }
    int size = static_cast<int>(local.size());
    std::vector<int> sizes(ranks), offsets(ranks);
#ifdef P_SFC_COLLECT_METRICS
    double start = MPI_Wtime();
#endif
    int status = MPI_Allgather(&size, 1, MPI_INT, sizes.data(), 1, MPI_INT, comm);
#ifdef P_SFC_COLLECT_METRICS
    if (mpi_seconds) *mpi_seconds += MPI_Wtime() - start;
#endif
    if (status != MPI_SUCCESS) return 2;
    long long total = 0;
    for (int r = 0; r < ranks; ++r)
    {
        offsets[r] = static_cast<int>(total);
        total += sizes[r];
        if (total > INT_MAX) return 3;
    }
    global.resize(static_cast<std::size_t>(total));
#ifdef P_SFC_COLLECT_METRICS
    start = MPI_Wtime();
#endif
    status = MPI_Allgatherv(local.data(), size, MPI_INT, global.data(), sizes.data(),
                            offsets.data(), MPI_INT, comm);
#ifdef P_SFC_COLLECT_METRICS
    if (mpi_seconds) *mpi_seconds += MPI_Wtime() - start;
#endif
    return status == MPI_SUCCESS ? 0 : 2;
}
} // namespace partition_refinement
#endif
