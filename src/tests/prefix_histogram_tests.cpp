#include "prefix_histogram.hpp"
#include <iostream>

int main()
{
    // Root + eight level-one leaves, first/last octants have repeated particles.
    std::vector<unsigned long long> keys{1,8,9,10,11,12,13,14,15};
    std::vector<int> children{1,0,0,0,0,0,0,0,0};
    std::vector<unsigned long long> bounds{0,8,16,24,32,40,48,56,64};
    std::vector<unsigned long long> counts{129,0,0,0,0,0,0,17};
    auto check = [](bool ok) { if (!ok) throw std::runtime_error("test assertion failed"); };
    auto rejects = [&](auto test) {
        bool failed = false;
        try { test(); } catch (const std::runtime_error &) { failed = true; }
        check(failed);
    };
    check(tree_prefix_histogram(keys, children, bounds, counts, 2, 1) == counts);
    check(tree_prefix_histogram(keys, children, bounds, counts, 2, 0) == std::vector<unsigned long long>{146});
    check(tree_prefix_histogram(keys, children, bounds, std::vector<unsigned long long>(8), 2, 2)
          == std::vector<unsigned long long>(64)); // empty rank
    rejects([&]{ tree_prefix_histogram(keys, children, bounds, counts, 2, 2); }); // cannot invent finer bins
    auto wrong = children;
    wrong[0] = 2;
    rejects([&]{ tree_prefix_histogram(keys, wrong, bounds, counts, 2, 1); });
    wrong = children; wrong[1] = 1;
    rejects([&]{ tree_prefix_histogram(keys, wrong, bounds, counts, 2, 1); });
    auto wrong_keys = keys; wrong_keys[2] = 10;
    rejects([&]{ tree_prefix_histogram(wrong_keys, children, bounds, counts, 2, 1); });
    auto wrong_bounds = bounds; wrong_bounds[1] = 9;
    rejects([&]{ tree_prefix_histogram(keys, children, wrong_bounds, counts, 2, 1); });
    auto changed = counts; --changed[0]; ++changed[7]; // same total but wrong histogram
    check(tree_prefix_histogram(keys, children, bounds, changed, 2, 1) != counts);
    // Unequal adaptive depths: refine first octant only and aggregate descendants.
    children[1] = 9;
    for (int i = 0; i < 8; ++i) keys.push_back(64 + i);
    children.resize(17, 0);
    bounds = {0,1,2,3,4,5,6,7,8,16,24,32,40,48,56,64};
    counts = {3,0,2,0,0,0,0,4,0,0,0,0,0,0,17};
    check(tree_prefix_histogram(keys, children, bounds, counts, 2, 1)
          == std::vector<unsigned long long>({9,0,0,0,0,0,0,17}));
    std::cout << "Prefix traversal, adaptive depths, empty ranks and corruption checks: PASS\n";
}
