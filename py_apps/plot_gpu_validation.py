"""Plot small, same-input CPU/GPU validation runs after the allocation ends."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_prefix_histograms import plot as plot_prefix

GEOMETRIES = {'box': 'Cube', 'triangle': 'Triangular prism', 'torus': 'Torus'}


def load_geometry(folder, ranks, particles):
    counts = np.zeros((ranks, 2), dtype=np.int64)
    clouds = []
    for rank in range(ranks):
        with (folder / f'rank{rank}_counts.csv').open() as stream:
            row, = csv.DictReader(stream)
        if int(row['rank']) != rank:
            raise ValueError(f'{folder}: wrong owner for rank {rank}')
        counts[rank] = int(row['before']), int(row['after'])
        with (folder / f'rank{rank}_points.csv').open() as stream:
            points = np.array([[float(r[k]) for k in 'xyz'] for r in csv.DictReader(stream)]).reshape(-1, 3)
        if len(points) != counts[rank, 1] or not np.isfinite(points).all():
            raise ValueError(f'{folder}: invalid coordinates or count for rank {rank}')
        clouds.append(points)
    if (counts < 0).any() or not (counts.sum(axis=0) == particles).all():
        raise ValueError(f'{folder}: particle conservation failed')
    global_path, = folder.glob(f'prefix_n{ranks}_*_global.csv')
    stem = global_path.name.removesuffix('_global.csv')
    paths = [folder / f'{stem}_rank{i}.csv' for i in range(ranks)] + [global_path]
    local_sum = None
    for path, expected in zip(paths, [*counts[:, 1], particles]):
        hist = np.loadtxt(path, delimiter=',', skiprows=1, dtype=np.int64, ndmin=2)
        if (hist.shape[1] != 3 or not np.array_equal(hist[:, 0], np.arange(len(hist)))
                or (hist[:, 1] < 0).any() or hist[:, 1].sum() != expected
                or not np.array_equal(hist[:, 1], hist[:, 2])):
            raise ValueError(f'{path}: inconsistent prefix histogram')
        if local_sum is None:
            local_sum = np.zeros(len(hist), dtype=np.int64)
        if len(hist) != len(local_sum):
            raise ValueError(f'{path}: different prefix depths')
        if path == global_path:
            if not np.array_equal(hist[:, 1], local_sum):
                raise ValueError(f'{path}: global bins differ from sum of ranks')
        else:
            local_sum += hist[:, 1]
    return counts, clouds, paths


def save(fig, path):
    for extension in ('.png', '.pdf'):
        fig.savefig(path.with_suffix(extension), dpi=220, bbox_inches='tight')
    plt.close(fig)


def generate(root, ranks, particles):
    data = {dist: load_geometry(root / dist, ranks, particles) for dist in GEOMETRIES}
    ids = np.arange(ranks)
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.5), sharex=True, sharey=True, layout='constrained')
    with (root / 'load_balance.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['geometry', 'gpu_rank', 'before', 'after', 'ideal'])
        for ax, (dist, (counts, _, _)) in zip(axes, data.items()):
            writer.writerows((dist, rank, *counts[rank], particles / ranks) for rank in ids)
            ax.bar(ids - .2, counts[:, 0], .4, color='#a6b6c9', label='Before')
            ax.bar(ids + .2, counts[:, 1], .4, color='#00796b', label='After')
            ax.axhline(particles / ranks, color='#a53c12', ls='--', lw=1.4, label='Ideal')
            ax.set_title(GEOMETRIES[dist], loc='left', weight='bold', fontsize=11)
            ax.set_ylabel('Particles')
            ax.spines[['right', 'top']].set_visible(False)
    axes[0].legend(ncol=3, frameon=False, loc='upper left')
    axes[-1].set_xticks(ids)
    axes[-1].set_xlabel('GPU ID (global MPI rank)')
    fig.suptitle(f'Load balancing  ·  {particles:,} particles per geometry', weight='bold')
    save(fig, root / 'load_balance')

    colors = plt.get_cmap('tab10' if ranks <= 10 else 'turbo', max(ranks, 10))
    for dist, (_, clouds, paths) in data.items():
        fig = plt.figure(figsize=(7.4, 6.2))
        ax = fig.add_subplot(projection='3d', proj_type='ortho')
        for rank, points in enumerate(clouds):
            ax.scatter(*points.T, color=colors(rank), label=str(rank), s=4, alpha=.72,
                       linewidths=0, depthshade=False, rasterized=True)
        extent = np.ptp(np.concatenate(clouds), axis=0)
        ax.set_box_aspect(np.maximum(extent, 1e-9))
        ax.view_init(elev=24, azim=-55)
        ax.set(xlabel='x', ylabel='y', zlabel='z')
        ax.locator_params(nbins=5)
        ax.legend(title='GPU ID\n(MPI rank)', loc='center left', bbox_to_anchor=(1.02, .5),
                  frameon=False, markerscale=3)
        ax.set_title(f'{GEOMETRIES[dist]}  ·  {particles:,} particles after redistribution', weight='bold')
        save(fig, root / f'ownership_{dist}')
        for path in paths:
            plot_prefix(path)
    print(f'Validation plots and counts: {root}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--ranks', type=int, required=True)
    parser.add_argument('--particles', type=int, required=True)
    args = parser.parse_args()
    generate(args.directory, args.ranks, args.particles)
