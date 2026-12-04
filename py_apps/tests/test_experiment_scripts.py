"""Exercise real runners with mocked SLURM: never submit jobs or run simulations."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]

class ExperimentScriptsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        shutil.copytree(ROOT / 'scripts', self.root / 'scripts')
        for device in ('cpu', 'gpu'):
            (self.root / f'scripts/load_modules_{device}.sh').write_text(':\n')
        (self.root / 'build').mkdir()
        self.cache('OFF')
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        for name, body in {
            'srun': 'printf "%s %s\\n" "$P_SFC_REPETITION" "$*" >> "$MOCK_LOG"',
            'salloc': 'printf "%s\\n" "$*" >> "$MOCK_LOG"',
            'git': 'echo mock-revision',
        }.items():
            path = self.bin / name
            path.write_text('#!/bin/bash\n' + body + '\n')
            path.chmod(0o755)
        self.env = dict(os.environ, PATH=f'{self.bin}:{os.environ["PATH"]}',
                        SCALE_OUTPUT_DIR=str(self.root / 'results'),
                        METRICS_OUTPUT_DIR=str(self.root / 'results'),
                        MOCK_LOG=str(self.root / 'commands'), POWER='8', REPEATS='2',
                        DISTS='box', NP_LIST='4 8', NCRITS='16 32', MODES='strong weak',
                        P_SFC_RUN_MODE='benchmark')
        self.env.pop('CPU_MAX_NP', None)
        self.env.pop('GPU_MAX_NP', None)

    def cache(self, metrics):
        (self.root / 'build/CMakeCache.txt').write_text(
            f'P_SFC_COLLECT_METRICS:BOOL={metrics}\nP_SFC_ENABLE_VALIDATION:BOOL=OFF\n'
            'BUILD_TESTING:BOOL=OFF\nP_SFC_PARTITION_AWARE:BOOL=ON\nCMAKE_BUILD_TYPE:STRING=Release\n')

    def run_script(self, script, **env):
        return subprocess.run(['bash', str(self.root / 'scripts' / script)],
                              env=dict(self.env, **env), capture_output=True, text=True)

    def test_exact_matrix_and_repetitions(self):
        for device in ('cpu', 'gpu'):
            result = self.run_script(f'run_scale/run_scale_{device}.sh')
            self.assertEqual(result.returncode, 0, result.stderr)
        lines = (self.root / 'commands').read_text().splitlines()
        self.assertEqual(len(lines), 32)
        self.assertEqual(sum(line.startswith('1 ') for line in lines), 16)
        self.assertEqual(sum(line.startswith('2 ') for line in lines), 16)
        self.assertTrue(all('box 8 67' in line for line in lines))
        self.assertTrue(all('--ntasks=4 ' in line or '--ntasks=8 ' in line for line in lines))

    def test_invalid_build_and_matrix(self):
        self.cache('ON')
        self.assertNotEqual(self.run_script('run_scale/run_scale_gpu.sh').returncode, 0)
        self.cache('OFF')
        for env in ({'NP_LIST': '4 4'}, {'NCRITS': '0'}, {'DISTS': 'invalid'}, {'NP_LIST': ' '}):
            self.assertNotEqual(self.run_script('run_scale/run_scale_gpu.sh', **env).returncode, 0)
        self.assertFalse((self.root / 'commands').exists())

    def test_profile_reuses_runner_but_cannot_mix_outputs(self):
        self.assertEqual(self.run_script('run_scale/run_scale_gpu.sh').returncode, 0)
        self.cache('ON')
        result = self.run_script('run_collect_metrics/run_collect_metrics_gpu.sh')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Cannot mix', result.stderr)
        result = self.run_script('run_collect_metrics/run_collect_metrics_gpu.sh',
                                 METRICS_OUTPUT_DIR=str(self.root / 'profiling'))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root / 'profiling/campaign_mode.txt').read_text().strip(), 'profiling')

    def test_reservation_uses_selected_maximum(self):
        result = self.run_script('run_scale/call_scale_gpu.sh', NP_LIST='4 8 16 32')
        self.assertEqual(result.returncode, 0, result.stderr)
        command = (self.root / 'commands').read_text()
        self.assertIn('--ntasks=32', command)
        self.assertIn('--nodes=8', command)
