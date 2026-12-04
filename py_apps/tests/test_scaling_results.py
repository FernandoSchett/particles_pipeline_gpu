"""Checks for scaling normalization and benchmark CSV grouping."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gen_results import load_runs, summarize


def sample(n, t):
    return n, dict(gen_time=t, splitters_time=t, dist_time=t,
                   balance_time=2*t, tree_time=t, total_time=5*t)


class ScalingTests(unittest.TestCase):
    def test_strong_and_independent_baselines(self):
        runs = {('cpu', 1): [sample(100, 8)], ('cpu', 2): [sample(100, 4)],
                ('cpu', 4): [sample(100, 2)], ('gpu', 2): [sample(100, 1)],
                ('gpu', 4): [sample(100, .5)]}
        result = summarize(runs, 'strong')
        self.assertEqual(result['cpu', 4, 'total_time']['speedup'], 4)
        self.assertEqual(result['gpu', 4, 'total_time']['speedup'], 2)
        self.assertEqual(result['cpu', 4, 'total_time']['efficiency'], 100)
        self.assertIsNone(result['cpu', 1, 'dist_time']['baseline'])
        self.assertEqual(result['cpu', 4, 'dist_time']['baseline'], 2)
        self.assertEqual(result['cpu', 4, 'dist_time']['speedup'], 2)

    def test_weak_efficiency_and_zero_timer(self):
        runs = {('gpu', 1): [sample(100, 2)], ('gpu', 4): [sample(400, 2)]}
        result = summarize(runs, 'weak')
        self.assertEqual(result['gpu', 4, 'total_time']['efficiency'], 100)
        self.assertIsNone(result['gpu', 4, 'total_time']['speedup'])
        runs['gpu', 1][0][1]['gen_time'] = 0
        self.assertIsNone(summarize(runs, 'weak')['gpu', 4, 'gen_time']['efficiency'])

    def test_csv_groups_workloads_and_paired_balance(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / 'cpu/box_pp8_seed67_depth15/ncrit1/results_strong.csv'
            path.parent.mkdir(parents=True)
            fields = ['device', 'mode', 'power', 'seed', 'num_procs', 'total_particles',
                      'gen_time', 'splitters_time', 'dist_time', 'tree_time', 'total_time', 'execution_mode', 'timing_scope']
            def write(mode, count):
                with path.open('w', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(fields)
                    writer.writerows([
                        ['cpu', mode, 8, 67, 2, 100, 1, 2, 4, 1, 9, 'benchmark', 'rank_max'],
                        ['cpu', mode, 8, 67, 2, 100, 1, 4, 2, 1, 9, 'benchmark', 'rank_max'],
                        ['cpu', mode, 8, 67, 4, count, 1, 1, 2, 1, 6, 'benchmark', 'rank_max']])
            write('strong', 100)
            groups = load_runs(root)
            config = ('box', 'strong', 8, 67, 15, 1)
            result = summarize(groups[config], 'strong')
            self.assertEqual(result['cpu', 2, 'balance_time']['std'], 0)
            self.assertEqual(result['cpu', 2, 'balance_time']['mean'], 6)
            # Independent rank maxima may sum to more than the measured total.
            content = path.read_text()
            path.write_text(content.replace(',9,benchmark', ',7,benchmark'))
            self.assertEqual(len(load_runs(root)), 1)
            path.write_text(content.replace('benchmark', 'profiling'))
            with self.assertRaisesRegex(ValueError, 'uninstrumented'):
                load_runs(root)
            path.write_text(content.replace('rank_max', 'rank_zero'))
            with self.assertRaisesRegex(ValueError, 'rank_max'):
                load_runs(root)
            write('strong', 200)
            with self.assertRaisesRegex(ValueError, 'N constant'):
                load_runs(root)
            path.unlink()
            path = path.with_name('results_weak.csv')
            write('weak', 200)
            self.assertEqual(len(load_runs(root)), 1)
            write('weak', 100)
            with self.assertRaisesRegex(ValueError, 'N/p constant'):
                load_runs(root)
            write('weak', 200)
            nested = root / 'jobs/cpu_box_weak_np4' / path.relative_to(root)
            nested.parent.mkdir(parents=True)
            path.rename(nested)
            self.assertEqual(len(load_runs(root)), 1)



if __name__ == '__main__':
    unittest.main()
