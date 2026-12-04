#!/usr/bin/env python3
"""Stage-by-stage strong/weak scaling plots for one benchmark run."""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction
import math
import os
from pathlib import Path
import re
import statistics
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STAGES = {
    'gen_time': 'Morton keys',
    'splitters_time': 'Sort + splitters',
    'dist_time': 'MPI redistribution',
    'balance_time': 'Load balancing (sum of phase maxima)',
    'tree_time': 'Tree construction',
    'total_time': 'Total measured pipeline',
}
COMPONENTS = ('gen_time', 'splitters_time', 'dist_time', 'tree_time')
MPI_STAGES = ('dist_time', 'balance_time')
COLORS = {'cpu': 'tab:blue', 'gpu': 'tab:orange'}


def load_runs(directory):
    """Keep distributions, seeds, depths, ncrit values and devices separate."""
    marker = directory / 'campaign_mode.txt'
    if marker.exists() and marker.read_text().strip() != 'benchmark':
        raise ValueError('Performance plots require a benchmark campaign, never profiling.')
    files = sorted(directory.glob('results_*.csv'))
    if not files:
        files = sorted(directory.glob('*/*/ncrit*/results_*.csv'))
    if not files:
        raise ValueError(f'No timing CSVs found in {directory}; pass one run directory.')
    groups = defaultdict(lambda: defaultdict(list))
    for path in files:
        match = re.fullmatch(r'(box|triangle|torus)_pp(\d+)_seed(-?\d+)_depth(\d+)',
                             path.parent.parent.name)
        ncrit_match = re.fullmatch(r'ncrit(\d+)', path.parent.name)
        if match and ncrit_match:
            distribution, folder_power, folder_seed, depth = match.groups()
            depth, ncrit = int(depth), int(ncrit_match[1])
        elif path.parent == directory:
            distribution, depth, ncrit = 'unknown', None, None
        else:
            raise ValueError(f'Cannot determine benchmark configuration from {path}')
        with path.open(newline='') as stream:
            for line, row in enumerate(csv.DictReader(stream), 2):
                try:
                    if None in row or None in row.values():
                        raise ValueError('malformed CSV row')
                    if row.get('execution_mode') != 'benchmark' or row.get('timing_scope') != 'rank_max':
                        raise ValueError('Requires uninstrumented benchmark rows with rank_max timing; legacy/profiling data rejected')
                    device, mode = row['device'], row['mode']
                    power, seed, ranks, particles = (int(row[k]) for k in
                        ('power', 'seed', 'num_procs', 'total_particles'))
                    if device not in COLORS or mode not in ('strong', 'weak'):
                        raise ValueError('invalid device/mode')
                    if path.name != f'results_{mode}.csv' or ranks < 1 or particles < 1:
                        raise ValueError('invalid rank/particle count or filename/mode mismatch')
                    if match and (power != int(folder_power) or seed != int(folder_seed)
                                  or path.parents[2].name != device):
                        raise ValueError('CSV configuration disagrees with directory')
                    times = {stage: float(row[stage]) for stage in (*COMPONENTS, 'total_time')}
                    if any(not math.isfinite(t) or t < 0 for t in times.values()) or times['total_time'] <= 0:
                        raise ValueError('invalid elapsed time')
                    # Sum per repetition: this preserves covariance between phases.
                    times['balance_time'] = times['splitters_time'] + times['dist_time']
                    config = (distribution, mode, power, seed, depth, ncrit)
                    groups[config][device, ranks].append((particles, times))
                except (KeyError, ValueError) as error:
                    raise ValueError(f'{path}:{line}: {error}') from error
    if not groups:
        raise ValueError('Timing files contain no samples.')
    for config, runs in groups.items():
        mode = config[1]
        workloads = {Fraction(n, p if mode == 'weak' else 1)
                     for (_, p), samples in runs.items() for n, _ in samples}
        if len(workloads) != 1:
            expected = 'N/p constant' if mode == 'weak' else 'N constant'
            raise ValueError(f'{config}: invalid {mode} workload; expected {expected}.')
    return groups


def summarize(runs, mode):
    result = {}
    for (device, ranks), samples in sorted(runs.items()):
        for stage in STAGES:
            values = [times[stage] for _, times in samples]
            result[device, ranks, stage] = dict(
                samples=len(values), particles=samples[0][0], mean=statistics.mean(values),
                std=statistics.stdev(values) if len(values) > 1 else None,
                baseline=None, speedup=None, efficiency=None, ideal_time=None)
    for device in sorted({d for d, _ in runs}):
        for stage in STAGES:
            eligible = sorted(p for d, p in runs if d == device and
                              (p >= 2 or stage not in MPI_STAGES))
            if not eligible:
                continue
            baseline = eligible[0]
            reference = result[device, baseline, stage]['mean']
            if reference <= 0:  # No meaningful ratio can be derived from a zero timer.
                continue
            for ranks in eligible:
                item = result[device, ranks, stage]
                item['baseline'] = baseline
                factor = ranks / baseline
                item['ideal_time'] = reference / factor if mode == 'strong' else reference
                if item['mean'] > 0:
                    ratio = reference / item['mean']
                    item['speedup'] = ratio if mode == 'strong' else None
                    item['efficiency'] = 100 * ratio / factor if mode == 'strong' else 100 * ratio
    return result


def plot_config(config, runs, summary, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    distribution, mode, power, seed, depth, ncrit = config
    devices = sorted({d for d, _ in runs})
    title = f'{distribution} | {mode} | power={power} | seed={seed} | maxdepth={depth} | ncrit={ncrit}'
    ticks = sorted({p for _, p in runs})
    xlabel = 'MPI ranks (CPU: 1 thread/rank; GPU: 1 GPU/rank)'
    for kind in ('times', 'scaling'):
        figure, axes = plt.subplots(2, 3, figsize=(17, 9))
        for axis, (stage, label) in zip(axes.flat, STAGES.items()):
            if kind == 'times':
                positive = all(summary[d, p, stage]['mean'] >
                               (summary[d, p, stage]['std'] or 0) for d, p in runs)
                if positive:
                    axis.set_yscale('log')
                else:
                    axis.set_yscale('symlog', linthresh=1e-6)
            for device in devices:
                ps = sorted(p for d, p in runs if d == device)
                if kind == 'times':
                    items = [summary[device, p, stage] for p in ps]
                    axis.errorbar(ps, [i['mean'] for i in items],
                                  yerr=[i['std'] or 0 for i in items], marker='o', capsize=3,
                                  color=COLORS[device], label=device.upper())
                    valid = [(p, i['ideal_time']) for p, i in zip(ps, items) if i['ideal_time'] is not None]
                    if valid:
                        axis.plot(*zip(*valid), '--', color=COLORS[device], alpha=.6,
                                  label=f'{device.upper()} ideal')
                else:
                    field = 'speedup' if mode == 'strong' else 'efficiency'
                    ps = [p for p in ps if summary[device, p, stage][field] is not None]
                    if not ps:
                        continue
                    baseline = summary[device, ps[0], stage]['baseline']
                    axis.plot(ps, [summary[device, p, stage][field] for p in ps], 'o-',
                              color=COLORS[device], label=f'{device.upper()} (p0={baseline})')
                    if mode == 'strong':
                        axis.plot(ps, [p / baseline for p in ps], '--', color=COLORS[device], alpha=.6)
            if kind == 'scaling' and mode == 'weak':
                axis.axhline(100, color='black', linestyle='--', label='Ideal')
            axis.set_title(label)
            axis.set_xscale('log', base=2)
            axis.set_xticks(ticks, [str(p) for p in ticks])
            axis.set_xlabel(xlabel, fontsize=8)
            axis.set_ylabel('Time (s; log above 1 µs)' if kind == 'times' else
                            ('Speedup T(p0)/T(p)' if mode == 'strong' else 'Weak efficiency (%)'))
            axis.grid(alpha=.25)
            handles, _ = axis.get_legend_handles_labels()
            if handles:
                axis.legend(fontsize=8)
            else:
                axis.text(.5, .5, 'No valid baseline', transform=axis.transAxes, ha='center')
        caption = ('Mean ± sample std; dashed: ideal time; one sample: no error bar' if kind == 'times' else
                   'Ratios of mean times; dashed: ideal; redistribution/load balancing baseline starts at p ≥ 2')
        figure.suptitle(title + '\n' + caption)
        figure.tight_layout(rect=(0, 0, 1, .93))
        figure.savefig(output / f'{kind}.png', dpi=150)
        plt.close(figure)

    # Phase maxima can belong to different ranks; their sum is not the total wall time.
    figure, axes = plt.subplots(1, len(devices), figsize=(8 * len(devices), 5), squeeze=False)
    for axis, device in zip(axes.flat, devices):
        ps = sorted(p for d, p in runs if d == device)
        bottom = [0.] * len(ps)
        for stage, label in ((s, STAGES[s]) for s in COMPONENTS):
            heights = []
            for p in ps:
                measured = sum(summary[device, p, s]['mean'] for s in COMPONENTS)
                value = summary[device, p, stage]['mean']
                heights.append(100 * value / measured if measured else 0)
            axis.bar(range(len(ps)), heights, bottom=bottom, label=label)
            bottom = [a + b for a, b in zip(bottom, heights)]
        axis.set_xticks(range(len(ps)), [str(p) for p in ps])
        axis.set_ylim(0, 100)
        axis.set_xlabel(xlabel, fontsize=8)
        axis.set_ylabel('Share of summed phase maxima (%)')
        axis.set_title(device.upper())
        axis.legend(fontsize=8)
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0, 1, .92))
    figure.savefig(output / 'stage_share.png', dpi=150)
    plt.close(figure)


def generate(directory, output):
    groups = load_runs(directory)
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'scaling_summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['distribution', 'mode', 'power', 'seed', 'maxdepth', 'ncrit', 'device',
                         'ranks', 'stage', 'samples', 'particles', 'mean_s', 'sample_std_s',
                         'baseline_ranks', 'speedup', 'efficiency_percent', 'ideal_time_s'])
        for config, runs in sorted(groups.items()):
            summary = summarize(runs, config[1])
            distribution, mode, power, seed, depth, ncrit = config
            folder = output / f'{distribution}_pp{power}_seed{seed}_depth{depth}_ncrit{ncrit}' / mode
            folder.mkdir(parents=True, exist_ok=True)
            for (device, ranks, stage), item in summary.items():
                writer.writerow([*config, device, ranks, stage, *item.values()])
            plot_config(config, runs, summary, folder)
            print(folder)
    print(f'{len(groups)} configurations; 3 figures each; summary: {output / "scaling_summary.csv"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', type=Path, nargs='?')
    parser.add_argument('--csv-dir', type=Path, help='Alias for run_directory (legacy CLI)')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.run_directory and args.csv_dir:
        parser.error('Use run_directory or --csv-dir, not both.')
    directory = args.run_directory or args.csv_dir or Path(os.environ.get(
        'SCALE_OUTPUT_DIR', os.environ.get('P_SFC_OUTPUT_DIR', PROJECT_ROOT / 'results/debug')))
    try:
        generate(directory, args.output_dir or directory / 'plots')
    except (OSError, ValueError, KeyError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
