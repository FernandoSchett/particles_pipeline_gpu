"""Compare refinement histograms with an independently traversed octree."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pepc_depth import from_metrics, resolve, reference_counts
from tree_reference import cornerstone_reference


class PepcDepthTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_file_layout(self):
        path = self.root / 'restart'
        path.write_bytes((2).to_bytes(8, 'little') + bytes(120 + 216 * 2))
        self.assertEqual(resolve(self.root), (path.resolve(), 2))
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            resolve(path)

    def test_split_rounds_match_parent_keys(self):
        for keys in ([0], [0, 1, 2, 4, 15, 65, 98, 99], [7, 7, 7], list(range(512))):
            leaves, nodes = cornerstone_reference(keys, 3, 1)
            expected = [sum(split for k, split in nodes.items() if (k.bit_length()-1)//3 == d)
                        for d in range(3)]
            (self.root / 'results_strong.csv').write_text(
                'device,mode,execution_mode,power,seed,num_procs,total_particles\n'
                f'gpu,strong,profiling,4,67,16,{len(keys)}\n')
            path = self.root / 'tree_metrics_gpu_rank0.csv'
            with path.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow('run_id device mode power seed ncrit maxdepth nprocs rank scope phase iteration cornerstones cells subdivisions mpi_seconds M L K tree_memory_bytes T_tree'.split())
                base = [1, 'gpu', 'strong', 4, 67, 1, 3, 16, 0]
                frontier = [keys]
                for d in range(4):
                    updated = []
                    splits = 0
                    for cell in frontier:
                        if len(cell) > 1 and d < 3:
                            splits += 1
                            children = [[] for _ in range(8)]
                            for key in cell:
                                children[(key >> (3 * (2-d))) & 7].append(key)
                            updated.extend(children)
                        else:
                            updated.append(cell)
                    writer.writerow(base + ['rank', 'refinement', d, len(frontier)+1,
                                            len(frontier), splits, 0, '', '', '', '', ''])
                    if not splits:
                        break
                    frontier = updated
                writer.writerow(base + ['global', 'summary', '', '', '', '', 0, len(nodes), len(leaves), d, 0, 0])
            self.assertEqual(from_metrics(self.root), (expected, len(keys), 16, 1))
            lines = path.read_text().splitlines(True)
            path.write_text(''.join(lines[:-2] + lines[-1:]))
            with self.assertRaises(ValueError):
                from_metrics(self.root)

    def test_original_counts(self):
        file = self.root / 'pepc.csv'
        file.write_text('depth,internal_nodes\n0,1\n1,8\n2,64\n')
        self.assertEqual(reference_counts(file), [1, 8, 64])
        file.write_text('depth,internal_nodes\n0,1\n1,128\n')
        with self.assertRaises(ValueError):
            reference_counts(file)
