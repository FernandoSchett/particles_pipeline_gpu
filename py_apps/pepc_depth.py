"""Count global internal nodes by depth from a single PEPC dataset run."""
import argparse
import csv
from pathlib import Path
import struct
import sys


def snapshot(path):
    """Check the exact single-file layout accepted by parallel_read_pepc_particles."""
    if not path.is_file():
        raise ValueError(f'Expected a regular restart file: {path}')
    with path.open('rb') as stream:
        header = stream.read(128)
    if len(header) != 128:
        raise ValueError(f'{path}: incomplete header')
    n, = struct.unpack_from('<q', header)
    if n <= 0 or path.stat().st_size != 128 + n * 216:
        raise ValueError(f'{path}: unexpected restart layout (128-byte header, 216-byte records)')
    return n


def resolve(path):
    if not path.is_dir():
        return path.resolve(), snapshot(path)
    candidates = []
    for file in sorted(path.rglob('*')):
        if file.is_file() and file.stat().st_size >= 344:
            try:
                candidates.append((file.resolve(), snapshot(file)))
            except ValueError:
                continue
    if len(candidates) != 1:
        for file, n in candidates:
            print(f'{n:,} particles: {file}', file=sys.stderr)
        raise ValueError(f'{len(candidates)} compatible files in {path}. Specify one complete restart file.')
    return candidates[0]


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def from_metrics(folder):
    rows = read_csv(folder / 'tree_metrics_gpu_rank0.csv')
    timing, = read_csv(folder / 'results_strong.csv')
    if (timing['device'], timing['mode'], timing['execution_mode']) != ('gpu', 'strong', 'profiling'):
        raise ValueError('Expected one GPU profiling run')
    summary, = [r for r in rows if r['scope'] == 'global' and r['phase'] == 'summary']
    depth, ncrit = int(summary['maxdepth']), int(summary['ncrit'])
    ranks, n = int(summary['nprocs']), int(timing['total_particles'])
    fields = ('run_id', 'device', 'mode', 'power', 'seed', 'ncrit', 'maxdepth', 'nprocs', 'rank')
    if (not 1 <= depth <= 20 or ncrit < 1 or n < 1 or ranks < 1 or summary['rank'] != '0'
            or ranks != int(timing['num_procs'])
            or any(summary[k] != timing[k] for k in ('device', 'mode', 'power', 'seed'))
            or any(r[k] != summary[k] for r in rows for k in fields)):
        raise ValueError('Inconsistent run metadata')
    # Starting with the root and splitting only overfull cells means that
    # round d splits exactly the internal nodes of depth d. Retained leaves
    # never become overfull later because the particle set does not change.
    rounds = [r for r in rows if r['scope'] == 'rank' and r['phase'] == 'refinement']
    counts = [0] * depth
    leaves, width = 1, 1
    for d, r in enumerate(rounds):
        parents = int(r['subdivisions'])
        if (d > depth or int(r['iteration']) != d or int(r['cells']) != leaves
                or int(r['cornerstones']) != leaves + 1 or not 0 <= parents <= width
                or (parents == 0) != (d == len(rounds) - 1) or (d == depth and parents)):
            raise ValueError(f'Invalid refinement at level {d}')
        if parents:
            counts[d] = parents
        width = 8 * parents
        leaves += 7 * parents
    if (not rounds or int(summary['L']) != leaves or int(summary['M']) != 1 + 8 * sum(counts)
            or int(summary['K']) != len(rounds) - 1 or counts[0] != int(n > ncrit)):
        raise ValueError('Inconsistent global tree size or missing convergence round')
    return counts, n, ranks, ncrit


def from_dump(path):
    from verify_global_tree_file import validate, node_level
    tree = validate(path)
    counts = [0] * tree['max_depth']
    for key, child in zip(tree['node_keys'], tree['child_offsets']):
        if child:
            counts[node_level(key)] += 1
    return counts, tree['particles'], tree['rank_count'], tree['ncrit']


def reference_counts(path):
    rows = read_csv(path)
    counts = [int(row['internal_nodes']) for row in rows]
    if (not counts or counts[0] != 1 or any(int(row['depth']) != d for d, row in enumerate(rows))
            or any(b < 0 or b > 8 * a for a, b in zip(counts, counts[1:]))):
        raise ValueError('Expected contiguous PEPC depths starting at root 0 and valid internal node counts')
    return counts


def render(out, counts, n, ranks, ncrit, reference=None, label='GPU octree'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator
    out.mkdir(parents=True, exist_ok=True)
    curves = [(label, counts, '#116897')]
    if reference:
        curves.append(('PEPC CPU', reference_counts(reference), '#ca641c'))
    with (out / 'depth_counts.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['depth', 'internal_nodes', 'nodes_including_leaves', 'leaves'])
        for d, parents in enumerate(counts + [0]):
            nodes = 1 if d == 0 else 8 * counts[d-1]
            writer.writerow([d, parents, nodes, nodes - parents])
    levels = max(len(values) for _, values, _ in curves)
    fig, ax = plt.subplots(figsize=(8, max(4, .32 * levels + 1.8)))
    # Log axes cannot start at zero. Start bars at 0.5 so a single root remains visible.
    for i, (name, values, color) in enumerate(curves):
        offset = (i - .5) * .4 if reference else 0
        points = [(d + offset, value) for d, value in enumerate(values) if value]
        ax.barh([d for d, _ in points], [v - .5 for _, v in points], left=.5,
                height=.36 if reference else .68, color=color, label=name)
    ax.set_xscale('log')
    ax.set_xlim(.5, max(2, max(max(v) for _, v, _ in curves) * 1.5))
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=15))
    ax.set_yticks(range(levels))
    ax.set_ylim(levels - .5, -.5)
    ax.set_axisbelow(True)
    ax.grid(axis='x', which='both', alpha=.22)
    ax.set_xlabel('Global internal node count (log scale)')
    ax.set_ylabel('Tree depth')
    ax.set_title('Internal nodes by subdivision depth', fontweight='bold', pad=12)
    ax.legend(loc='upper right', frameon=False)
    placement = f'{ranks} ranks' if ranks > 1 else '1 rank'
    fig.text(.5, .02, f'{n:,} particles   ·   {label}: {placement}   ·   ncrit = {ncrit}   ·   depth limit = {len(counts)}',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .045, 1, 1))
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'tree_depth.{ext}', dpi=300)
    plt.close(fig)
    print(f'{out}: {sum(counts):,} internal nodes, {n:,} particles')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--inspect', type=Path, help='Check a restart file or locate a unique candidate')
    source.add_argument('--metrics', type=Path, help='Isolated single-run GPU profiling directory')
    source.add_argument('--gtree', type=Path, help='Small verified test dump')
    parser.add_argument('--reference', type=Path, help='Original PEPC CPU counts: depth,internal_nodes')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--expected-particles', type=int)
    args = parser.parse_args()
    if args.inspect:
        file, n = resolve(args.inspect)
        print(f'{n}\t{file}')
        return
    result = from_metrics(args.metrics) if args.metrics else from_dump(args.gtree)
    if args.expected_particles is not None and result[1] != args.expected_particles:
        raise ValueError('Restart header and reported particle count differ')
    out = args.output or (args.metrics or args.gtree.with_suffix('')) / 'depth'
    render(out, *result, reference=args.reference)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        sys.exit(f'ERROR: {error}')
