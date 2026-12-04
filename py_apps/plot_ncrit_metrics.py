#!/usr/bin/env python3
"""Plot global tree metrics versus ncrit for one metric-collection run."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
import statistics
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS = {
    'M': ('Global logical nodes M', 1),
    'L': ('Global logical leaves L', 1),
    'K': ('K: CPU levels / GPU refinement rounds', 1),
    'tree_memory_bytes': ('Final tree storage (GiB; CPU estimate)', 2**30),
    'mpi_seconds': ('Construction MPI time (s; max across ranks)', 1),
}


def load_samples(directory):
    """Use global summaries once, never sum replicated GPU or remote CPU nodes."""
    marker = directory / 'campaign_mode.txt'
    if not marker.exists() or marker.read_text().strip() != 'profiling':
        raise ValueError('Expected a profiling campaign with campaign_mode.txt provenance.')
    samples = defaultdict(list)
    seen = set()
    files = sorted(directory.glob('*/*/ncrit*/tree_metrics_*_rank0.csv'))
    if not files:
        raise ValueError(f'No metrics found in {directory}. Pass one run directory (run_XXXXXX).')
    for path in files:
        distribution = path.parent.parent.name.split('_pp', 1)[0]
        if distribution not in ('box', 'triangle', 'torus'):
            raise ValueError(f'Unknown distribution folder: {path.parent.parent}')
        with path.open(newline='') as stream:
            reader = csv.DictReader(stream)
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f'{path}:{reader.line_num}: malformed CSV row')
                if row['scope'] != 'global' or row['phase'] != 'summary':
                    continue
                device, mode = row['device'], row['mode']
                power, seed, depth, ranks, ncrit = (int(row[k]) for k in
                    ('power', 'seed', 'maxdepth', 'nprocs', 'ncrit'))
                if device not in ('cpu', 'gpu') or mode not in ('strong', 'weak'):
                    raise ValueError(f'{path}: invalid device/mode')
                if ranks < 1 or ncrit < 1 or int(row['rank']) != 0:
                    raise ValueError(f'{path}: invalid global summary')
                config = (distribution, mode, power, seed, depth, ranks)
                identity = (config, device, ncrit, row['run_id'])
                if identity in seen:
                    raise ValueError(f'{path}: duplicate global summary for run {row["run_id"]}')
                seen.add(identity)
                values = {name: float(row[name]) for name in METRICS}
                if any(not math.isfinite(v) or v < 0 for v in values.values()):
                    raise ValueError(f'{path}: nonfinite or negative metric')
                samples[config, device, ncrit].append(values)
    if not samples:
        raise ValueError('No global summary rows found.')
    return samples


def summarize(samples):
    summary = {}
    for key, runs in sorted(samples.items()):
        summary[key] = {
            metric: (statistics.mean(r[metric] for r in runs),
                     statistics.stdev(r[metric] for r in runs) if len(runs) > 1 else None)
            for metric in METRICS
        }
    return summary


def generate(directory, output):
    samples = load_samples(directory)
    summary = summarize(samples)
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'ncrit_summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['distribution', 'mode', 'power', 'seed', 'maxdepth', 'nprocs',
                         'device', 'ncrit', 'repetitions', 'metric', 'mean', 'sample_std'])
        for (config, device, ncrit), metrics in summary.items():
            for metric, (mean, std) in metrics.items():
                writer.writerow([*config, device, ncrit, len(samples[config, device, ncrit]),
                                 metric, mean, '' if std is None else std])
    configs = sorted({key[0] for key in samples})
    for config in configs:
        distribution, mode, power, seed, depth, ranks = config
        figure, axes = plt.subplots(2, 3, figsize=(16, 9))
        ticks = sorted({n for c, _, n in samples if c == config})
        for axis, (metric, (label, divisor)) in zip(axes.flat, METRICS.items()):
            for device, marker in [('cpu', 'o'), ('gpu', 's')]:
                ns = sorted(n for c, d, n in samples if c == config and d == device)
                if not ns:
                    continue
                values = [summary[config, device, n][metric] for n in ns]
                axis.errorbar(ns, [m / divisor for m, _ in values],
                              yerr=[(s or 0) / divisor for _, s in values],
                              marker=marker, capsize=3, label=device.upper())
            axis.set_xscale('log', base=2)
            axis.set_xticks(ticks, [str(n) for n in ticks])
            axis.set_xlabel('ncrit')
            axis.set_ylabel(label)
            axis.grid(alpha=.25)
            axis.legend()
        for unused in list(axes.flat)[len(METRICS):]:
            unused.set_visible(False)
        figure.suptitle(f'{distribution} | {mode} | ranks={ranks} | power={power} | seed={seed} | maxdepth={depth}\n'
                        'Profiling statistics only — instrumented MPI time is not a benchmark time')
        figure.tight_layout(rect=(0, 0, 1, .94))
        target = output / f'{distribution}_{mode}_pp{power}_seed{seed}_depth{depth}_np{ranks}.png'
        figure.savefig(target, dpi=160)
        plt.close(figure)
        print(target)
    print(f'{len(configs)} figures; summary: {output / "ncrit_summary.csv"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    try:
        generate(args.run_directory, args.output_dir or args.run_directory / 'plots')
    except (OSError, ValueError, KeyError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
