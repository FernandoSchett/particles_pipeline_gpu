#include "../../libs/gpu/include/cornerstone_nodes.hpp"
#include <algorithm>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

using Key = unsigned long long;

// Independent reference: walk each leaf's ancestors, then form their union.
void check(const std::vector<Key>& boundaries, int depth)
{
    const int leaves = static_cast<int>(boundaries.size()) - 1;
    std::vector<Key> actual(leaves + (leaves - 1) / 7, 0);
    std::set<Key> expected;
    for (int i = 0; i < leaves; ++i)
    {
        cornerstone::write_nodes(boundaries.data(), i, leaves, depth, actual.data());
        Key width = 1ull << (3 * depth);
        for (int level = 0; ; ++level, width /= 8)
        {
            expected.insert((1ull << (3 * level)) | (boundaries[i] / width));
            if (width == boundaries[i + 1] - boundaries[i]) break;
        }
    }
    std::sort(actual.begin(), actual.end());
    if (actual != std::vector<Key>(expected.begin(), expected.end()))
    {
        std::cerr << "depth=" << depth << " leaves=" << leaves << "\n";
        for (auto k : boundaries) std::cerr << k << ",";
        std::cerr << "\nactual: ";
        for (auto k : actual) std::cerr << k << ",";
        std::cerr << "\nexpected: ";
        for (auto k : expected) std::cerr << k << ",";
        throw std::runtime_error("Analytical nodes differ from ancestor reference");
    }
}

void split(std::vector<Key>& boundaries, int leaf)
{
    const Key begin = boundaries[leaf], step = (boundaries[leaf + 1] - begin) / 8;
    std::vector<Key> children;
    for (int i = 1; i < 8; ++i) children.push_back(begin + i * step);
    boundaries.insert(boundaries.begin() + leaf + 1, children.begin(), children.end());
}

int main()
{
    std::mt19937 rng(67);
    for (int depth : {1, 2, 3, 15, 20})
    {
        const Key end = 1ull << (3 * depth);
        std::vector<Key> boundaries{0, end};
        check(boundaries, depth); // Root-only: empty domain or occupancy below ncrit.
        for (int round = 0; round < 300; ++round)
        {
            std::vector<int> eligible;
            for (int i = 0; i + 1 < static_cast<int>(boundaries.size()); ++i)
                if (boundaries[i + 1] - boundaries[i] > 1) eligible.push_back(i);
            if (eligible.empty()) break;
            split(boundaries, eligible[rng() % eligible.size()]);
            check(boundaries, depth);
        }
        // Concentration at either domain boundary reaches maximum depth.
        for (bool right : {false, true})
        {
            boundaries = {0, end};
            for (int level = 0; level < depth; ++level)
            {
                split(boundaries, right ? static_cast<int>(boundaries.size()) - 2 : 0);
                check(boundaries, depth);
            }
        }
    }
    std::cout << "Cornerstone analytical mapping: PASS\n";
}
