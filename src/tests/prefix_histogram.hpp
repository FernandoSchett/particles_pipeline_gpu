#ifndef P_SFC_PREFIX_HISTOGRAM_HPP
#define P_SFC_PREFIX_HISTOGRAM_HPP

#include <algorithm>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <vector>

// Host traversal of the actual exported connectivity; no particle keys are used.
template<class Index>
inline std::vector<unsigned long long> tree_prefix_histogram(
    const std::vector<unsigned long long> &keys, const std::vector<Index> &children,
    const std::vector<unsigned long long> &cornerstone,
    const std::vector<unsigned long long> &leaf_counts, int max_depth, int level)
{
    if (max_depth < 1 || max_depth > 20 || level < 0 || level > max_depth || level > 6 || keys.empty() ||
        keys.size() != children.size() || cornerstone.size() != leaf_counts.size() + 1 ||
        keys[0] != 1 || cornerstone.front() != 0 ||
        cornerstone.back() != (1ull << (3 * max_depth)))
        throw std::runtime_error("Invalid histogram dimensions (validation level must be 0..6).");
    std::vector<unsigned long long> histogram(1ull << (3 * level), 0);
    std::vector<bool> visited(keys.size(), false), used_leaf(leaf_counts.size(), false);
    std::function<void(long long, int, unsigned long long)> visit =
        [&](long long index, int depth, unsigned long long path) {
        if (index < 0 || index >= static_cast<long long>(keys.size()) || visited[index] ||
            depth > max_depth || keys[index] != ((1ull << (3 * depth)) | path))
            throw std::runtime_error("Invalid tree connectivity or node key.");
        visited[index] = true;
        const long long first = children[index];
        if (first != 0)
        {
            if (first < 0 || first > static_cast<long long>(keys.size()) - 8 || depth == max_depth)
                throw std::runtime_error("Invalid child offset.");
            for (int octant = 0; octant < 8; ++octant)
                visit(first + octant, depth + 1, path * 8 + octant);
            return;
        }
        const int shift = 3 * (max_depth - depth);
        const auto begin = path << shift, end = (path + 1) << shift;
        const auto it = std::lower_bound(cornerstone.begin(), cornerstone.end(), begin);
        const auto leaf = static_cast<std::size_t>(it - cornerstone.begin());
        if (leaf >= leaf_counts.size() || *it != begin || cornerstone[leaf + 1] != end || used_leaf[leaf])
            throw std::runtime_error("Tree leaf does not match a unique cornerstone interval.");
        used_leaf[leaf] = true;
        if (depth < level)
        {
            if (leaf_counts[leaf])
                throw std::runtime_error("Occupied leaf above validation level: choose a shallower level or smaller ncrit.");
            return; // An empty leaf contributes zero to every finer bin.
        }
        histogram[path >> (3 * (depth - level))] += leaf_counts[leaf];
    };
    visit(0, 0, 0);
    if (std::find(visited.begin(), visited.end(), false) != visited.end() ||
        std::find(used_leaf.begin(), used_leaf.end(), false) != used_leaf.end())
        throw std::runtime_error("Unreachable nodes or cornerstone leaves.");
    return histogram;
}
#endif
