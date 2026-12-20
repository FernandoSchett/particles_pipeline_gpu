"""Synthetic benchmark campaign with separate Slurm job directories."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_paper_scaling import GEOMETRIES, collect, generate, parse_args, ratio


def fixture(root):
    args = parse_args([str(root)])
    (root / 'campaign_mode.txt').write_text('benchmark\n')
    with (root / 'status.tsv').open('w') as status:
        status.write('state\tconfiguration\tjob_id\tdetails\n')
        for mode, power in args.powers.items():
            for i, dist in enumerate(GEOMETRIES):
                for device, ranks in args.ranks.items():
                    for p in ranks:
                        name = f'{device}_{dist}_{mode}_ncrit1_np{p}'
                        status.write(f'COMPLETED\t{name}\t123\t\n')
                        folder = root / 'jobs' / name / device / f'{dist}_pp{power}_seed67_depth15/ncrit1'
                        folder.mkdir(parents=True)
                        strong = mode == 'strong'
                        n = 10**power * (1 if strong else p)
                        time = (8 if device == 'cpu' else 1) * (4/p if strong else 1) * (1+i*.15)
                        with (folder / f'results_{mode}.csv').open('w', newline='') as stream:
                            writer = csv.writer(stream)
                            writer.writerow('device mode power seed num_procs total_particles gen_time splitters_time dist_time tree_time total_time execution_mode timing_scope repetition'.split())
                            for rep in range(1, 6):
                                t = time * (1 + .03 * (rep - 3))
                                writer.writerow([device, mode, power, 67, p, n, .1*t, .2*t, .3*t, .4*t, t,
                                                 'benchmark', 'rank_max', rep])
    return args


class PaperScaling(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = fixture(self.root)

    def test_complete(self):
        groups, audit = collect(self.args)
        self.assertEqual(len(audit), 72)
        self.assertTrue(all(s == 'COMPLETED' for _, _, s, _ in audit))
        for summary in groups.values():
            self.assertAlmostEqual(ratio(summary, 64), 8)
            self.assertIsNone(ratio(summary, 128))
            self.assertAlmostEqual(summary['cpu', 256, 'total_time']['efficiency'], 100)
            self.assertAlmostEqual(summary['gpu', 4, 'balance_time']['mean'], summary['gpu', 4, 'total_time']['mean']/2)

    def test_failures(self):
        status = self.root / 'status.tsv'
        status.write_text(status.read_text().replace('COMPLETED\tgpu_box_weak_ncrit1_np64', 'FAILED\tgpu_box_weak_ncrit1_np64'))
        path, = self.root.glob('jobs/cpu_box_strong_ncrit1_np4/**/results_strong.csv')
        rows = path.read_text().splitlines(True)
        path.write_text(''.join(rows[:-1] + [rows[-2]]))
        groups, audit = collect(self.args)
        self.assertEqual(sum(s != 'COMPLETED' for _, _, s, _ in audit), 2)
        self.assertIsNone(ratio(groups['weak', 'box'], 64))
        self.assertIsNone(groups['strong', 'box']['cpu', 8, 'total_time']['efficiency'])
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            generate(self.args)
        self.assertTrue((self.root / 'plots/paper_ncrit1/coverage.csv').exists())

    def test_profiling_rejected(self):
        (self.root / 'campaign_mode.txt').write_text('profiling')
        with self.assertRaisesRegex(ValueError, 'Profiling'):
            collect(self.args)
