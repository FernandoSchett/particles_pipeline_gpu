"""Build publication figures from one parallel run_all_scale.sh benchmark."""
import argparse
import csv
from itertools import product
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator

from gen_results import load_runs, summarize

GEOMETRIES = {'box': 'Cube', 'triangle': 'Triangular prism', 'torus': 'Torus'}
DEVICES = {'cpu': ('CPU · 1 thread/rank', '#1665a8', 'o'),
           'gpu': ('GPU · 1 GPU/rank', '#c14e0b', 's')}
FIGURES = {'balance_time': 'Load balancing', 'tree_time': 'Tree construction',
           'total_time': 'Total measured time', 'efficiency': 'Parallel efficiency · total time'}
STYLES = [('#1866a5', 'o'), ('#be500d', 's'), ('#007967', '^')]


def read_case(job, device, dist, mode, ranks, power, args):
    config = (dist, mode, power, args.seed, args.depth, args.ncrit)
    groups = load_runs(job)
    if set(groups) != {config} or set(groups[config]) != {(device, ranks)}:
        raise ValueError('CSV does not match requested configuration')
    samples = groups[config][device, ranks]
    path, = job.glob('**/ncrit*/results_*.csv')
    with path.open(newline='') as stream:
        repetitions = sorted(int(row['repetition']) for row in csv.DictReader(stream))
    if repetitions != list(range(1, args.repeats + 1)):
        raise ValueError(f'expected repetitions 1..{args.repeats}, found {repetitions}')
    expected = 10**power * (ranks if mode == 'weak' else 1)
    if any(n != expected for n, _ in samples):
        raise ValueError(f'expected {expected} particles')
    if any(t[k] <= 0 for _, t in samples for k in ('balance_time', 'tree_time')):
        raise ValueError('nonpositive time for load balancing or tree construction')
    return samples


def collect(args):
    root = args.directory
    if (root / 'campaign_mode.txt').read_text().strip() != 'benchmark':
        raise ValueError('Use a scaling benchmark directory. Profiling timings are excluded.')
    states = {}
    with (root / 'status.tsv').open() as stream:
        next(stream)
        for line in stream:
            state, name, job_id, details = line.rstrip('\n').split('\t', 3)
            if name in states:
                raise ValueError(f'Duplicate job status: {name}')
            states[name] = (state, job_id, details)
    summaries, audit = {}, []
    for mode, dist in product(args.powers, GEOMETRIES):
        runs = {}
        for device, sizes in args.ranks.items():
            for p in sizes:
                name = f'{device}_{dist}_{mode}_ncrit{args.ncrit}_np{p}'
                state, job_id, reason = states.get(name, ('MISSING', '', 'No final job status'))
                if state == 'COMPLETED':
                    try:
                        runs[device, p] = read_case(root / 'jobs' / name, device, dist,
                                                    mode, p, args.powers[mode], args)
                    except (ValueError, OSError, KeyError, TypeError) as error:
                        state, reason = 'INVALID', str(error)
                audit.append((name, job_id, state, reason))
        summary = summarize(runs, mode)
        for (device, p, stage), item in summary.items():
            # Missing baselines must never silently change the efficiency reference.
            if item['baseline'] != min(args.ranks[device]):
                item['efficiency'] = None
                item['baseline'] = None
        summaries[mode, dist] = summary
    return summaries, audit


def ratio(summary, p):
    cpu = summary.get(('cpu', p, 'total_time'))
    gpu = summary.get(('gpu', p, 'total_time'))
    if cpu and gpu and cpu['particles'] == gpu['particles']:
        return cpu['mean'] / gpu['mean']
    return None


def save(fig, folder, name, title, note, handles, partial):
    fig.suptitle(title, fontsize=15, weight='bold', y=.985)
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), frameon=False,
               bbox_to_anchor=(.5, .93))
    fig.supxlabel('MPI ranks', y=.076, fontsize=10, weight='bold')
    fig.text(.5, .025, ('INCOMPLETE CAMPAIGN  ·  ' if partial else '') + note,
             ha='center', fontsize=8, color='#973d12' if partial else '#3b5264')
    for suffix in ('pdf', 'png'):
        fig.savefig(folder / f'{name}.{suffix}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def format_axis(ax, ranks):
    ax.set_xscale('log', base=2)
    ax.set_xticks(ranks, labels=ranks)
    ax.set_xlim(min(ranks) / 1.25, max(ranks) * 1.25)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(axis='y', color='#dce5eb', linewidth=.75)
    ax.spines[:].set_visible(False)
    ax.tick_params(which='both', length=0, labelsize=9)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))
    ax.yaxis.set_minor_locator(NullLocator())


def plot(args, summaries, folder, partial):
    ticks = sorted(set().union(*args.ranks.values()))
    handles = [Line2D([], [], color=c, marker=m, label=label) for label, c, m in DEVICES.values()]
    common = f'ncrit = {args.ncrit}   ·   depth limit = {args.depth}   ·   seed = {args.seed}'
    modes = {'strong': f'Strong · 10$^{{{args.powers["strong"]}}}$ total',
             'weak': f'Weak · 10$^{{{args.powers["weak"]}}}$ per rank'}
    for stage, title in FIGURES.items():
        efficiency = stage == 'efficiency'
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharey='row')
        fig.subplots_adjust(left=.095, right=.98, bottom=.16, top=.79, hspace=.39, wspace=.11)
        for i, mode in enumerate(modes):
            for j, (dist, label) in enumerate(GEOMETRIES.items()):
                ax = axes[i, j]
                summary = summaries[mode, dist]
                if not i:
                    ax.set_title(label, fontsize=11, weight='bold')
                if not j:
                    ax.set_ylabel(modes[mode] + ('\nEfficiency (%)' if efficiency else '\nTime (s)'))
                if efficiency:
                    ax.axhline(100, color='#65727b', ls='--', lw=1)
                for device, (_, color, marker) in DEVICES.items():
                    ps = args.ranks[device]
                    values = [summary.get((device, p, 'total_time' if efficiency else stage), {}) for p in ps]
                    field = 'efficiency' if efficiency else 'mean'
                    y = [v.get(field) if v.get(field) is not None else math.nan for v in values]
                    errors = None if efficiency else [v.get('std') or 0 for v in values]
                    ax.errorbar(ps, y, yerr=errors, color=color, marker=marker, ms=4.5, lw=1.7, capsize=3)
                if not ax.lines or not any(math.isfinite(y) for line in ax.lines[int(efficiency):]
                                           for y in line.get_ydata()):
                    ax.text(.5, .5, 'No valid data', transform=ax.transAxes, ha='center')
            if efficiency:
                axes[i, 0].set_ylim(bottom=0)
            else:
                points = [v for dist in GEOMETRIES for (_, _, k), v in summaries[mode, dist].items() if k == stage]
                if points and all(v['mean'] > (v['std'] or 0) for v in points):
                    axes[i, 0].set_yscale('log', base=2)
                else:
                    axes[i, 0].set_ylim(bottom=0)
            for ax in axes[i]:
                format_axis(ax, ticks)
        note = (f'Baseline: CPU {min(args.ranks["cpu"])}, GPU {min(args.ranks["gpu"])} ranks · dashed line: ideal'
                if efficiency else f'Mean ± sample SD · {args.repeats} runs' if args.repeats > 1 else 'Single run')
        if stage == 'balance_time':
            note += ' · sum of phase maxima'
        save(fig, folder, stage, title, f'{note}   ·   {common}', handles, partial)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    fig.subplots_adjust(left=.09, right=.98, bottom=.19, top=.73, wspace=.2)
    shared = sorted(set(args.ranks['cpu']) & set(args.ranks['gpu']))
    for ax, mode in zip(axes, modes):
        ax.set_title(modes[mode], fontsize=11, weight='bold')
        ax.axhline(1, ls='--', color='#65727b', lw=1)
        for dist, (color, marker) in zip(GEOMETRIES, STYLES):
            values = [ratio(summaries[mode, dist], p) or math.nan for p in shared]
            ax.plot(shared, values, marker=marker, color=color, label=GEOMETRIES[dist], lw=1.8, ms=5)
        if not any(math.isfinite(y) for line in ax.lines[1:] for y in line.get_ydata()):
            ax.text(.5, .65, 'No matched pairs', transform=ax.transAxes, ha='center')
        ax.set_ylim(bottom=0)
        format_axis(ax, shared or ticks)
    axes[0].set_ylabel('CPU time / GPU time (×)')
    save(fig, folder, 'cpu_gpu_speedup', 'Total time ratio at equal MPI rank counts',
         f'Ratio of means · 1 CPU thread or 1 GPU per rank · dashed line: parity   ·   {common}',
         axes[0].get_legend_handles_labels()[0], partial)


def generate(args):
    summaries, audit = collect(args)
    folder = args.output_dir or args.directory / 'plots' / f'paper_ncrit{args.ncrit}'
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'coverage.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['configuration', 'job_id', 'state', 'details'])
        writer.writerows(audit)
    missing = sum(row[2] != 'COMPLETED' for row in audit)
    print(f'{len(audit)-missing}/{len(audit)} valid configurations. See {folder}/coverage.csv')
    if missing == len(audit) or (missing and not args.allow_partial):
        raise ValueError('Incomplete campaign. Inspect coverage.csv before using --allow-partial.')
    if missing:
        folder = folder / 'partial'
        folder.mkdir(exist_ok=True)
    with (folder / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['mode', 'geometry', 'ranks', 'particles', 'device', 'stage', 'samples',
                         'mean_s', 'sample_std_s', 'baseline_ranks', 'efficiency_percent', 'cpu_gpu_total_ratio'])
        for (mode, dist), summary in summaries.items():
            for (device, p, stage), v in sorted(summary.items()):
                writer.writerow([mode, dist, p, v['particles'], device, stage, v['samples'], v['mean'],
                                 v['std'], v['baseline'], v['efficiency'], ratio(summary, p) if stage == 'total_time' else None])
    plot(args, summaries, folder, bool(missing))
    print(f'Figures and comparison.csv: {folder}')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--cpu-ranks', nargs='+', type=int, default=[4, 8, 16, 32, 64, 128, 256])
    parser.add_argument('--gpu-ranks', nargs='+', type=int, default=[4, 8, 16, 32, 64])
    for name, default in [('strong-power', 8), ('weak-power', 7), ('seed', 67), ('depth', 15),
                          ('ncrit', 1), ('repeats', 5)]:
        parser.add_argument('--' + name, type=int, default=default)
    args = parser.parse_args(argv)
    args.ranks = {'cpu': sorted(args.cpu_ranks), 'gpu': sorted(args.gpu_ranks)}
    args.powers = {'strong': args.strong_power, 'weak': args.weak_power}
    if any(min(ps) < 1 or len(set(ps)) != len(ps) for ps in args.ranks.values()) or args.repeats < 1:
        parser.error('Rank lists must be positive and unique. Repeats must be positive.')
    return args


if __name__ == '__main__':
    try:
        generate(parse_args())
    except (OSError, ValueError, KeyError, csv.Error) as error:
        sys.exit(f'FAIL: {error}')
