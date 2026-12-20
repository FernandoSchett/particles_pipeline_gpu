"""Exercise real runners with mocked SLURM: never submit jobs or run simulations."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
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
        (self.root / 'build/src').mkdir()
        for executable in ('p_sfc_exe', 'gpu_mpi_p_sfc_exe'):
            (self.root / 'build/src' / executable).write_text('mock binary')
        self.cache('OFF')
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        for name, body in {
            'srun': 'printf "%s %s\\n" "$P_SFC_REPETITION" "$*" >> "$MOCK_LOG"',
            'salloc': 'printf "%s\\n" "$*" >> "$MOCK_LOG"',
            'git': 'if [[ -n "${P_SFC_JOB_SCRIPT:-}" ]]; then exit 127; fi; echo mock-revision',
        }.items():
            path = self.bin / name
            path.write_text('#!/bin/bash\n' + body + '\n')
            path.chmod(0o755)
        self.env = dict(os.environ, PYTHON=sys.executable, PATH=f'{self.bin}:{os.environ["PATH"]}',
                        SCALE_OUTPUT_DIR=str(self.root / 'results'),
                        METRICS_OUTPUT_DIR=str(self.root / 'results'),
                        MOCK_LOG=str(self.root / 'commands'), POWER='8', REPEATS='2',
                        DISTS='box', NP_LIST='4 8', NCRITS='16 32', MODES='strong weak',
                        P_SFC_RUN_MODE='benchmark')
        for variable in ('STRONG_POWER', 'WEAK_POWER'):
            self.env.pop(variable, None)
        self.env.pop('CPU_MAX_NP', None)
        self.env.pop('GPU_MAX_NP', None)

    def cache(self, metrics):
        (self.root / 'build/CMakeCache.txt').write_text(
            f'P_SFC_COLLECT_METRICS:BOOL={metrics}\nP_SFC_ENABLE_VALIDATION:BOOL=OFF\n'
            'BUILD_TESTING:BOOL=OFF\nP_SFC_PARTITION_AWARE:BOOL=ON\nCMAKE_BUILD_TYPE:STRING=Release\n')

    def run_script(self, script, **env):
        return subprocess.run(['bash', str(self.root / 'scripts' / script)],
                              env=dict(self.env, **env), capture_output=True, text=True)

    def test_saved_python_without_activation(self):
        venv = self.root / 'gsp25_particle_sfc/bin'
        venv.mkdir(parents=True)
        python = venv / 'python'
        python.write_text('#!/bin/bash\necho "$0"\n')
        python.chmod(0o755)
        result = self.run_script('python_env.sh', HOME=str(self.root), VIRTUAL_ENV='', PYTHON='')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(str(python), result.stderr)

    def test_missing_plot_dependencies_stop_before_compilation(self):
        (self.root / 'scripts/compile.sh').write_text('touch "$MOCK_LOG"\n')
        for script in ('run_all_scale.sh', 'run_collect_metrics.sh', 'run_all_tests.sh'):
            result = self.run_script(script, PYTHON='/bin/false')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('setup_py_env.sh', result.stderr)
            self.assertFalse((self.root / 'commands').exists())

    def test_default_scaling_sizes(self):
        self.env.pop('POWER')
        for device in ('cpu', 'gpu'):
            result = self.run_script(f'run_scale/run_scale_{device}.sh', REPEATS='1', NCRITS='1')
            self.assertEqual(result.returncode, 0, result.stderr)
            for mode, power in [('strong', 8), ('weak', 7)]:
                folder = self.root / 'results' / device / f'box_pp{power}_seed67_depth15'
                self.assertIn(f'modes={mode}\n', (folder / 'config.txt').read_text())
                self.assertTrue((folder / 'ncrit1' / f'run_{mode}.log').exists())
        lines = (self.root / 'commands').read_text().splitlines()
        self.assertEqual(len(lines), 8)
        self.assertEqual(sum('box 8 67 strong ' in line for line in lines), 4)
        self.assertEqual(sum('box 7 67 weak ' in line for line in lines), 4)

    def test_default_distributions(self):
        self.env.pop('DISTS')
        for device in ('cpu', 'gpu'):
            result = self.run_script(f'run_scale/run_scale_{device}.sh',
                                     REPEATS='1', NP_LIST='4', NCRITS='64', MODES='weak')
            self.assertEqual(result.returncode, 0, result.stderr)
        lines = (self.root / 'commands').read_text().splitlines()
        self.assertEqual(len(lines), 6)
        for dist in ('box', 'triangle', 'torus'):
            self.assertEqual(sum(f' {dist} 8 67 weak ' in line for line in lines), 2)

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
        for env in ({'WEAK_POWER': '9'}, {'STRONG_POWER': '-1'}, {'NP_LIST': '4 4'}, {'NCRITS': '0'}, {'DISTS': 'invalid'}, {'NP_LIST': ' '}):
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
        result = self.run_script('run_scale/call_scale_gpu.sh', PARALLEL='0', NP_LIST='4 8 16 32')
        self.assertEqual(result.returncode, 0, result.stderr)
        command = (self.root / 'commands').read_text()
        self.assertIn('--ntasks=32', command)
        self.assertIn('--nodes=8', command)

    def test_parallel_jobs_reuse_workers_and_snapshot_build(self):
        self.env.pop('POWER')
        sbatch = self.bin / 'sbatch'
        sbatch.write_text('#!/bin/bash\nset -e\necho "$*" >> "$MOCK_LOG.batch"\nbash "${@: -1}"\n')
        sbatch.chmod(0o755)
        result = self.run_script('run_scale/call_scale_gpu.sh', PARALLEL='1',
                                 MAX_CONCURRENT_JOBS='2', GPU_NP_LIST='4 8')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        batches = (self.root / 'commands.batch').read_text().splitlines()
        self.assertEqual(len(batches), 8)  # 2 modes * 2 ncrit * 2 rank counts
        self.assertTrue(all('--wait' in line and '--exclusive' in line for line in batches))
        runs = (self.root / 'commands').read_text().splitlines()
        self.assertEqual(len(runs), 16)
        self.assertEqual(sum('box 8 67 strong ' in line for line in runs), 8)
        self.assertEqual(sum('box 7 67 weak ' in line for line in runs), 8)
        self.assertTrue(all('/results/.build/src/gpu_mpi_p_sfc_exe' in line for line in runs))
        configs = list((self.root / 'results/jobs').glob('*/gpu/*/config.txt'))
        self.assertEqual(len(configs), 8)
        for config in configs:
            for filename in ('commit.txt', 'source_changes.patch'):
                self.assertEqual((config.parents[2] / filename).read_bytes(),
                                 (self.root / 'results' / filename).read_bytes())

    def test_failed_parallel_job_propagates(self):
        sbatch = self.bin / 'sbatch'
        sbatch.write_text('#!/bin/bash\nexit 9\n')
        sbatch.chmod(0o755)
        result = self.run_script('run_scale/call_scale_gpu.sh', PARALLEL='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Some batch jobs failed', result.stderr)

    def test_mixed_campaign_continues_after_failure_and_reuses_first_free_slot(self):
        # Exercise both entry points without compiling or submitting real jobs.
        (self.root / 'scripts/compile.sh').write_text('exit 0\n')
        sbatch = self.bin / 'sbatch'
        sbatch.write_text("""#!/bin/bash
set -eu
for arg in "$@"; do
    case "$arg" in
        --job-name=*) name=${arg#*=} ;;
        --error=*) err=${arg#*=} ;;
    esac
done
echo "1234;cluster"
case "$name" in
    cpu_box_strong_ncrit16_np4)
        # The first job cannot finish until the third has started.
        for i in {1..100}; do
            if [[ -e "$MOCK_LOG.next" ]]; then break; fi
            sleep 0.02
        done
        [[ -e "$MOCK_LOG.next" ]] || exit 77 ;;
    gpu_box_strong_ncrit16_np4)
        echo 'CUDA out of memory' > "$err"
        exit 9 ;;
    cpu_box_strong_ncrit16_np8)
        touch "$MOCK_LOG.next" ;;
esac
bash "${@: -1}"
""")
        sbatch.chmod(0o755)
        sacct = self.bin / 'sacct'
        sacct.write_text('#!/bin/bash\necho "1234|OUT_OF_MEMORY|9:0|None"\n')
        sacct.chmod(0o755)
        for script, flag in [('run_all_scale.sh', 'OFF'), ('run_collect_metrics.sh', 'ON')]:
            self.cache(flag)
            output = self.root / flag
            self.env.pop('PARALLEL', None)
            result = self.run_script(script, MAX_CONCURRENT_JOBS='2', NCRITS='16',
                                     MODES='strong', CPU_NP_LIST='4 8 16', GPU_NP_LIST='4 8',
                                     SCALE_OUTPUT_DIR=str(output), METRICS_OUTPUT_DIR=str(output))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('completed=4 failed=1', result.stdout, result.stdout + result.stderr)
            status = (output / 'status.tsv').read_text()
            self.assertEqual(status.count('COMPLETED'), 4)
            self.assertIn('FAILED\tgpu_box_strong_ncrit16_np4\t1234\t', status)
            self.assertIn('OUT_OF_MEMORY', status)
            failure = output / 'slurm/gpu_box_strong_ncrit16_np4.failed'
            self.assertIn('CUDA out of memory', failure.read_text())
            self.assertIn('sbatch exit=9', failure.read_text())
            self.assertTrue((output / 'jobs/cpu_box_strong_ncrit16_np16').is_dir())
            (self.root / 'commands.next').unlink()

    def test_default_device_sizes_for_both_campaigns(self):
        for key in ('NP_LIST', 'CPU_NP_LIST', 'GPU_NP_LIST', 'PARALLEL', 'CPU_PER_NODE', 'GPU_PER_NODE'):
            self.env.pop(key, None)
        (self.root / 'scripts/compile.sh').write_text('exit 0\n')
        (self.root / 'py_apps').mkdir()
        for plotter in ('gen_results.py', 'plot_ncrit_metrics.py'):
            (self.root / 'py_apps' / plotter).write_text('')
        sbatch = self.bin / 'sbatch'
        sbatch.write_text('#!/bin/bash\necho "$*" >> "$MOCK_LOG.batch"\nbash "${@: -1}"\n')
        sbatch.chmod(0o755)
        for script, flag in [('run_all_scale.sh', 'OFF'), ('run_collect_metrics.sh', 'ON')]:
            self.cache(flag)
            output = self.root / flag
            self.env.pop('MODES', None)
            if flag == 'ON':
                self.env['MODES'] = 'strong weak'
            modes = ['strong'] if flag == 'ON' else ['strong', 'weak']
            result = self.run_script(script, REPEATS='1', NCRITS='1',
                                     SCALE_OUTPUT_DIR=str(output), METRICS_OUTPUT_DIR=str(output))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            commands = (self.root / 'commands.batch').read_text().splitlines()
            self.assertEqual(len(commands), 12 * len(modes))
            self.assertTrue(any('cpu_box_strong_ncrit1_np256 ' in cmd and '--nodes=2 ' in cmd for cmd in commands))
            self.assertTrue(any('gpu_box_strong_ncrit1_np64 ' in cmd and '--nodes=16 ' in cmd for cmd in commands))
            runs = (self.root / 'commands').read_text().splitlines()
            self.assertEqual(len(runs), 12 * len(modes))
            for device, expected in [('cpu', [4, 8, 16, 32, 64, 128, 256]), ('gpu', [4, 8, 16, 32, 64])]:
                for mode in modes:
                    ranks = [int(line.split('--ntasks=')[1].split()[0]) for line in runs
                             if ('--gpus-per-task' in line) == (device == 'gpu') and f' {mode} table ' in line]
                    self.assertEqual(sorted(ranks), expected)
            (self.root / 'commands.batch').unlink()
            (self.root / 'commands').unlink()
