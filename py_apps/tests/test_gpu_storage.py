"""Regression checks for the replicated octree storage model."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from estimate_gpu_tree import storage


class StorageTests(unittest.TestCase):
    def test_full_depth_one(self):
        # Eight leaves, nine nodes, three level offsets and nine boundaries.
        tree, _ = storage(10000, 'box', 1, 4, depth=1)
        self.assertAlmostEqual(tree * 1e9, 8 * (9 + 2 * 9 + 3))

    def test_replicated_storage_and_peak(self):
        for dist in ('box', 'triangle', 'torus'):
            tree, peak = storage(10**8, dist, 1, 4)
            self.assertEqual(tree, storage(10**8, dist, 1, 32)[0])
            self.assertGreaterEqual(peak, tree + 1.6)
            self.assertLess(peak, 2 * tree)
            self.assertGreater(storage(4 * 10**8, dist, 1, 4)[1], 40)
