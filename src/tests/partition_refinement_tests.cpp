#include "../../libs/gpu/include/partition_refinement.hpp"
#include "partition_refinement_reference.hpp"
#include <iostream>
using namespace refinement_test;
int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    try {
        std::vector<long long> ids, gathered, reference;
        for (int r = 0; r < ranks; ++r)
            for (int j = 0; j <= r; ++j) {
                const auto id = 3200000000LL + r * 100LL + j;
                reference.push_back(id);
                if (r == rank) ids.push_back(id);
            }
        require(partition_refinement::exchange_splits(ids, gathered, MPI_COMM_WORLD, nullptr, 2) == 0
                && gathered == reference, "Large split IDs or MPI windows corrupted");
        std::vector<Key> bounds;
        require(!partition_refinement::make_boundaries({1, 4, 4, 7}, 8, bounds), "Split equal keys accepted");
        require(!partition_refinement::make_boundaries({5, 7, 1, 2}, 8, bounds), "Unordered ranks accepted");
        for (int depth : {1, 3, 20}) for (int ncrit : {1, 4, 64})
        for (bool last_rank_only : {false, true}) for (auto keys : cases(depth)) {
            std::sort(keys.begin(), keys.end());
            const Key end = 1ull << (3 * depth);
            const auto local = last_rank_only
                ? (rank == ranks - 1 ? keys : std::vector<Key>{}) : local_keys(keys, rank, ranks);
            Key extrema[2] = {local.empty() ? end : local.front(), local.empty() ? end : local.back()};
            std::vector<Key> ranges(2 * ranks);
            MPI_Allgather(extrema, 2, MPI_UNSIGNED_LONG_LONG, ranges.data(), 2, MPI_UNSIGNED_LONG_LONG, MPI_COMM_WORLD);
            require(partition_refinement::make_boundaries(ranges, end, bounds), "Invalid partition boundaries");
            std::vector<Key> leaves{0, end};
            for (;;) {
                const int size = static_cast<int>(leaves.size()) - 1;
                std::vector<long long> crossing;
                for (Key boundary : bounds) {
                    auto it = std::lower_bound(leaves.begin(), leaves.end(), boundary);
                    crossing.push_back(*it == boundary ? -1 : static_cast<int>(it - leaves.begin()) - 1);
                }
                const auto shared = partition_refinement::shared_leaves(crossing);
                require(shared.size() <= static_cast<std::size_t>(ranks - 1), "R exceeds P-1");
                std::vector<Key> dense(size), global(size), counts(shared.size());
                std::vector<long long> local_splits;
                for (int i = 0; i < size; ++i) {
                    dense[i] = count(local, leaves[i], leaves[i+1]);
                    if (leaves[i] >= bounds[rank] && leaves[i+1] <= bounds[rank+1]
                        && leaves[i+1] - leaves[i] > 1 && dense[i] > static_cast<unsigned>(ncrit))
                        local_splits.push_back(i);
                }
                MPI_Allreduce(dense.data(), global.data(), size, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
                for (std::size_t i = 0; i < shared.size(); ++i) counts[i] = dense[shared[i]];
                if (!shared.empty()) MPI_Allreduce(MPI_IN_PLACE, counts.data(), static_cast<int>(counts.size()),
                                                   MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
                if (rank == 0) for (std::size_t i = 0; i < shared.size(); ++i)
                    if (counts[i] > static_cast<unsigned>(ncrit)) local_splits.push_back(shared[i]);
                std::vector<long long> splits, expected;
                require(partition_refinement::exchange_splits(local_splits, splits, MPI_COMM_WORLD) == 0, "Exchange failed");
                std::sort(splits.begin(), splits.end());
                for (int i = 0; i < size; ++i)
                    if (leaves[i+1] - leaves[i] > 1 && global[i] > static_cast<unsigned>(ncrit)) expected.push_back(i);
                require(splits == expected, "Sparse/dense decisions differ or duplicate split IDs");
                if (splits.empty()) break;
                std::vector<Key> updated;
                for (int i = 0; i < size; ++i) {
                    const int children = std::binary_search(splits.begin(), splits.end(), i) ? 8 : 1;
                    for (int c = 0; c < children; ++c)
                        updated.push_back(leaves[i] + c * ((leaves[i+1] - leaves[i]) / children));
                }
                updated.push_back(end);
                leaves.swap(updated);
            }
            std::vector<Key> expected;
            reference_leaves(keys, 0, end, ncrit, expected);
            expected.push_back(end);
            require(leaves == expected, "Cornerstone differs from recursive reference");
        }
        if (rank == 0) std::cout << "Partition refinement MPI: PASS (" << ranks << " ranks)\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
}
