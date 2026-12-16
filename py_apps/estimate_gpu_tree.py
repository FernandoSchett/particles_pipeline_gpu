"""Estimate replicated GPU tree storage in decimal GB for the default scaling matrix.

Poisson occupancy model. For the torus, integrate local density over the disk
using midpoint quadrature, ignoring partial cells at the surface. Model the largest initial rank, balanced redistribution and partition-aware
refinement. Allow one extra array for sorting. Excludes additional Thrust
workspace, allocator overhead, MPI buffers and CUDA context. Not an upper bound.
"""
import math


def split_probability(mean, ncrit):
    if mean > 700:
        return 1.0
    term = math.exp(-mean)
    cumulative = term
    for k in range(1, ncrit + 1):
        term *= mean / k
        cumulative += term
    return max(0.0, 1 - cumulative)


def storage(particles, dist, ncrit, ranks, depth=15):
    internal = 0.0
    workspace = 0
    for level in range(depth):
        old = 1 + 7 * internal
        side = 2**level
        cells = side**3
        if dist == 'box':
            internal += cells * split_probability(particles / cells, ncrit)
        elif dist == 'triangle':
            # Diagonal cells are half full. The remaining occupied cells are full.
            diagonal = side**2
            internal += diagonal * split_probability(particles / cells, ncrit)
            internal += (cells - diagonal) / 2 * split_probability(2 * particles / cells, ncrit)
        elif dist == 'torus':
            # R=2r, Morton cube side=6r. The generator samples disk area and angle uniformly.
            for i in range(256):
                x = (i + 0.5) / 128 - 1
                weight = 2 * math.sqrt(1 - x*x) / (128 * math.pi)
                volume = 2 * math.pi**2 * (2 + x) / 216
                internal += weight * cells * volume * split_probability(particles / (cells * volume), ncrit)
        else:
            raise ValueError(dist)
        new = 1 + 7 * internal
        # Old boundaries, decisions, scan offsets and new boundaries coexist.
        # Split exchange instead holds local and global split IDs.
        workspace = max(workspace, 20 * old + 8 * new + 16,
                        12 * old + 8 * (old / ranks + (new - old) / 7))
    leaves = 1 + 7 * internal
    nodes = 1 + 8 * internal
    tree = 8 * (leaves + 1 + 2 * nodes + depth + 2)
    quotient, remainder = divmod(particles, ranks * (ranks + 1) // 2)
    capacity = 40 * (ranks * quotient + remainder)
    balanced = 40 * particles / ranks
    peak = max(2 * capacity, capacity + balanced, capacity + max(tree, workspace))
    return tree / 1e9, peak / 1e9


def estimate(particles, dist, ncrit, depth=15):
    return storage(particles, dist, ncrit, 1, depth)[0]


if __name__ == '__main__':
    print('mode ranks particles box_GB triangle_GB torus_GB max_estimated_peak_GB')
    for mode, base in [('strong', 10**8), ('weak', 10**8), ('weak', 10**7)]:
        for ranks in (4, 8, 16, 32, 64):
            total = base if mode == 'strong' else base * ranks
            sizes = [storage(total, dist, 1, ranks) for dist in ('box', 'triangle', 'torus')]
            print(mode, ranks, total, *(f'{s:.2f}' for s, _ in sizes),
                  f'{max(peak for _, peak in sizes):.2f}')
