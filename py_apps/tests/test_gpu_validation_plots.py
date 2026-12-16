"""Synthetic fixtures for offline plots, independent of CUDA and Slurm."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_gpu_validation import GEOMETRIES, generate, load_geometry


class ValidationPlots(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for dist in GEOMETRIES:
            folder = self.root / dist
            folder.mkdir()
            for rank in range(2):
                (folder / f'rank{rank}_counts.csv').write_text(
                    f'rank,before,after\n{rank},{1 + rank * 2},2\n')
                (folder / f'rank{rank}_points.csv').write_text(
                    f'x,y,z\n{rank},0,1\n{rank},1,0\n')
            for suffix, row in [('rank0', '0,2,2\n1,0,0'), ('rank1', '0,0,0\n1,2,2'),
                                ('global', '0,2,2\n1,2,2')]:
                (folder / f'prefix_n2_test_{suffix}.csv').write_text(
                    'prefix,cpu_prefix_count,gpu_tree_count\n' + row + '\n')

    def test_all_outputs(self):
        generate(self.root, 2, 4)
        for ext in ('png', 'pdf'):
            self.assertEqual(len(list(self.root.glob(f'*.{ext}'))), 4)
        self.assertEqual(len(list(self.root.glob('*/prefix_*.png'))), 9)
        self.assertIn('torus,1,3,2,2.0', (self.root / 'load_balance.csv').read_text())

    def test_bad_histograms_and_missing_coordinates(self):
        folder = self.root / 'box'
        path = folder / 'prefix_n2_test_global.csv'
        for rows in ('0,2,1\n1,2,3', '0,1,1\n1,3,3'):
            path.write_text('prefix,cpu_prefix_count,gpu_tree_count\n' + rows + '\n')
            with self.assertRaises(ValueError):
                load_geometry(folder, 2, 4)
        (folder / 'rank1_points.csv').write_text('x,y,z\n')
        with self.assertRaisesRegex(ValueError, 'coordinates'):
            load_geometry(folder, 2, 4)
