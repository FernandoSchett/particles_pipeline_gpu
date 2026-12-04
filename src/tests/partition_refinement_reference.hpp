#ifndef P_SFC_PARTITION_REFINEMENT_REFERENCE_HPP
#define P_SFC_PARTITION_REFINEMENT_REFERENCE_HPP
#include <algorithm>
#include <stdexcept>
#include <vector>
namespace refinement_test {
using Key = unsigned long long;
inline void require(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }
inline std::vector<std::vector<Key>> cases(int depth)
{
    const Key end = 1ull << (3 * depth);
    std::vector<Key> distributed;
    for (int i = 0; i < 97; ++i) distributed.push_back((end - 1) / 96 * i);
    std::vector<Key> concentrated(40, end / 2);
    concentrated.insert(concentrated.end(), {end / 2 + 1, end / 2 + 2, end - 1});
    return {{}, {0}, std::vector<Key>(40, end - 1), concentrated,
            {0, 0, 1, end / 8, end / 2 - 1, end / 2, end - 2, end - 1}, distributed};
}
inline std::vector<Key> local_keys(std::vector<Key> keys, int rank, int ranks)
{
    std::sort(keys.begin(), keys.end());
    if (keys.empty()) return {};
    auto cut = [&](int r) {
        if (r == 0) return keys.begin();
        if (r == ranks) return keys.end();
        return std::upper_bound(keys.begin(), keys.end(), keys[(keys.size() * r - 1) / ranks]);
    };
    return {cut(rank), cut(rank + 1)};
}
inline unsigned long long count(const std::vector<Key>& keys, Key begin, Key end)
{
    return std::lower_bound(keys.begin(), keys.end(), end)
         - std::lower_bound(keys.begin(), keys.end(), begin);
}
inline void reference_leaves(const std::vector<Key>& keys, Key begin, Key end,
                             int ncrit, std::vector<Key>& leaves)
{
    if (end - begin == 1 || count(keys, begin, end) <= static_cast<unsigned>(ncrit))
        leaves.push_back(begin);
    else
        for (int i = 0; i < 8; ++i)
            reference_leaves(keys, begin + i * ((end - begin) / 8),
                              begin + (i + 1) * ((end - begin) / 8), ncrit, leaves);
}
} // namespace refinement_test
#endif
