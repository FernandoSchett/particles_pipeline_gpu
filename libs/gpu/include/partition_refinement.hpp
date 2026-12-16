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
inline std::vector<long long> shared_leaves(const std::vector<long long>& crossing)
{
    std::vector<long long> shared;
    for (long long leaf : crossing) if (leaf >= 0) shared.push_back(leaf);
    std::sort(shared.begin(), shared.end());
    shared.erase(std::unique(shared.begin(), shared.end()), shared.end());
    return shared;
}

// Replicate sparse split IDs, not a dense occupancy histogram. Each owned leaf
// is emitted by its owner; rank zero emits the globally decided shared leaves.
inline int exchange_splits(const std::vector<long long>& local, std::vector<long long>& global,
                           MPI_Comm comm, double *mpi_seconds = nullptr, int window = INT_MAX)
{
    if (window <= 0) return 3;
    int ranks;
    MPI_Comm_size(comm, &ranks);
    if (ranks == 1) { global = local; return 0; }
    long long size = local.size();
    std::vector<long long> sizes(ranks), offsets(ranks);
#ifdef P_SFC_COLLECT_METRICS
    double start = MPI_Wtime();
#endif
    int status = MPI_Allgather(&size, 1, MPI_LONG_LONG_INT, sizes.data(), 1, MPI_LONG_LONG_INT, comm);
#ifdef P_SFC_COLLECT_METRICS
    if (mpi_seconds) *mpi_seconds += MPI_Wtime() - start;
#endif
    if (status != MPI_SUCCESS) return 2;
    long long total = 0;
    for (int r = 0; r < ranks; ++r)
    {
        offsets[r] = total;
        total += sizes[r];
    }
    global.resize(static_cast<std::size_t>(total));
#ifdef P_SFC_COLLECT_METRICS
    start = MPI_Wtime();
#endif
    // MPI-3 counts and displacements are relative to each receive window.
    int rank;
    MPI_Comm_rank(comm, &rank);
    std::vector<int> counts(ranks), displacements(ranks);
    for (long long base = 0; base < total; base += window)
    {
        const auto end = std::min(total, base + window);
        for (int r = 0; r < ranks; ++r)
        {
            const auto begin = std::max(base, offsets[r]);
            const auto stop = std::min(end, offsets[r] + sizes[r]);
            counts[r] = static_cast<int>(std::max(0LL, stop - begin));
            displacements[r] = counts[r] ? static_cast<int>(begin - base) : 0;
        }
        const auto *send = counts[rank] ? local.data() + std::max(0LL, base - offsets[rank]) : nullptr;
        status = MPI_Allgatherv(send, counts[rank], MPI_LONG_LONG_INT, global.data() + base,
                                counts.data(), displacements.data(), MPI_LONG_LONG_INT, comm);
        if (status != MPI_SUCCESS) return 2;
    }
#ifdef P_SFC_COLLECT_METRICS
    if (mpi_seconds) *mpi_seconds += MPI_Wtime() - start;
#endif
    return status == MPI_SUCCESS ? 0 : 2;
}
} // namespace partition_refinement
#endif
