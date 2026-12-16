#ifndef P_SFC_CORNERSTONE_NODES_HPP
#define P_SFC_CORNERSTONE_NODES_HPP

namespace cornerstone
{
/**
 * @brief Write one leaf and, when present, its adjacent-boundary internal node.
 * @details Implements the analytical mapping in Keller et al. (2023), Section 5,
 * equation (10), with the additive weight convention used by the authors'
 * reference implementation (binaryKeyWeight/createUnsortedLayoutCpu):
 * https://github.com/sekelle/cornerstone-octree/blob/master/include/cstone/tree/octree.hpp
 * Leaves occupy the suffix; internal nodes occupy unique slots
 * in the prefix. Input must be a complete octree partition (including empty cells).
 * @param boundaries Ordered Morton boundaries, including the domain endpoint.
 * @param leaf Leaf index to process.
 * @param leaf_count Number of leaf intervals.
 * @param max_depth Number of octal digits in a Morton key (1..20).
 * @param nodes Output array of leaf_count + (leaf_count - 1)/7 entries.
 */
#ifdef __CUDACC__
__host__ __device__
#endif
inline void write_nodes(const unsigned long long *boundaries, long long leaf,
                        long long leaf_count, int max_depth, unsigned long long *nodes)
{
    const auto key = boundaries[leaf];
    const auto next = boundaries[leaf + 1];
#ifdef __CUDA_ARCH__
    const int range_bits = __ffsll(next - key) - 1;
#else
    const int range_bits = __builtin_ctzll(next - key);
#endif
    const int leaf_level = max_depth - range_bits / 3;
    const long long internal_count = (leaf_count - 1) / 7;
    nodes[internal_count + leaf] = (1ull << (3 * leaf_level)) | (key >> range_bits);

    // The final boundary is an endpoint, not a leaf start.
    if (leaf + 1 == leaf_count)
        return;
#ifdef __CUDA_ARCH__
    const int common_bits = __clzll(key ^ next) - (64 - 3 * max_depth);
#else
    const int common_bits = __builtin_clzll(key ^ next) - (64 - 3 * max_depth);
#endif
    if (common_bits % 3 != 0)
        return;

    const int level = common_bits / 3;
    const int weights[8] = {0, -1, -2, -3, 3, 2, 1, 0};
    int delta = 0;
    for (int digit = 1; digit <= level + 1; ++digit)
        delta += weights[(key >> (3 * (max_depth - digit))) & 7];
    // With these weights the reference implementation uses +delta, not -delta.
    const long long index = (leaf + delta) / 7;
    nodes[index] = (1ull << (3 * level)) | (key >> (3 * (max_depth - level)));
}
} // namespace cornerstone

#endif
