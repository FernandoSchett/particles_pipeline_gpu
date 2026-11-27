#!/usr/bin/env python3
"""Plot the CPU-prefix and GPU-tree histograms emitted by the joint MPI test."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(path):
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    prefix = [int(row['prefix']) for row in rows]
    cpu = [int(row['cpu_prefix_count']) for row in rows]
    gpu = [int(row['gpu_tree_count']) for row in rows]
    difference = [g - c for c, g in zip(cpu, gpu)]
    figure, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].step(prefix, cpu, where='mid', label='Host particle prefixes', linewidth=2)
    axes[0].step(prefix, gpu, where='mid', label='GPU tree traversal', linestyle='--')
    axes[0].set_ylabel('Particle count')
    axes[0].legend()
    axes[0].set_title(path.stem + (' — PASS' if not any(difference) else ' — FAIL'))
    axes[1].plot(prefix, difference)
    axes[1].axhline(0, color='black', linewidth=.5)
    axes[1].set_xlabel('Morton prefix (decimal)')
    axes[1].set_ylabel('GPU − CPU')
    figure.tight_layout()
    figure.savefig(path.with_suffix('.png'), dpi=160)
    plt.close(figure)
    print(path.with_suffix('.png'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('histograms', type=Path, nargs='+')
    for filename in parser.parse_args().histograms:
        plot(filename)
