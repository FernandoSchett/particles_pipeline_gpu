"""Submit independent Slurm configurations and retain diagnostics for each one."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product, zip_longest
import os
from pathlib import Path
import shutil
import subprocess
import sys

SCRIPTS = Path(__file__).resolve().parents[1]


def configurations(devices):
    queues = []
    for device in devices:
        ranks = os.getenv(device.upper() + '_NP_LIST') or os.environ['NP_LIST']
        queues.append(product([device], os.environ['DISTS'].split(), os.environ['MODES'].split(),
                              os.environ['NCRITS'].split(), map(int, ranks.split())))
    for pair in zip_longest(*queues):
        for item in pair:
            if item is not None:
                yield item


def failure_details(base, code):
    """Use accounting when available. Slurm may publish it after sbatch returns."""
    job_id = base.with_suffix('.jobid').read_text().strip().split(';')[0]
    details = [f'sbatch exit={code}']
    if job_id.isdigit() and shutil.which('sacct'):
        try:
            result = subprocess.run(
                ['sacct', '-j', job_id, '-n', '-P', '-o', 'JobID,State,ExitCode,Reason'],
                capture_output=True, text=True, timeout=15)
            base.with_suffix('.sacct').write_text(result.stdout + result.stderr)
            if result.stdout.strip():
                details.append(result.stdout.strip().splitlines()[0])
        except (OSError, subprocess.TimeoutExpired) as error:
            details.append(str(error))
    for suffix in ('.submit.err', '.err', '.out'):
        path = base.with_suffix(suffix)
        if path.exists():
            with path.open('rb') as stream:
                stream.seek(max(0, path.stat().st_size - 8192))
                lines = stream.read().decode(errors='replace').strip().splitlines()
            if lines:
                details.append(' | '.join(lines[-3:])[-600:])
                if suffix != '.submit.err':
                    break
    return ' ; '.join(details).replace('\t', ' ').replace('\n', ' ')


def run_job(campaign, config, name):
    device, dist, mode, ncrit, ranks = config
    gpu = device == 'gpu'
    prefix = device.upper()
    per_node = int(os.getenv(prefix + '_PER_NODE') or (4 if gpu else 128))
    partition = os.getenv(prefix + '_PARTITION') or ('dc-gpu' if gpu else 'dc-cpu')
    duration = os.getenv(prefix + '_TIME') or '05:00:00'
    account = os.getenv('ACCOUNT') or 'pepcexa'
    worker = 'run_collect_metrics' if os.environ['P_SFC_RUN_MODE'] == 'profiling' else 'run_scale'
    output = str(campaign / 'jobs' / name)
    base = campaign / 'slurm' / name
    env = dict(os.environ, P_SFC_JOB_SCRIPT=str(SCRIPTS / worker / f'{worker}_{device}.sh'),
               EXPERIMENT_BUILD_DIR=str(campaign / '.build'), SCALE_OUTPUT_DIR=output,
               METRICS_OUTPUT_DIR=output, NP_LIST=str(ranks), DISTS=dist, MODES=mode, NCRITS=ncrit)
    nodes = (ranks + per_node - 1) // per_node
    command = ['sbatch', '--wait', '--parsable', '--export=ALL', '--exclusive',
               f'--job-name={name}', f'--partition={partition}', f'--account={account}',
               f'--time={duration}', f'--nodes={nodes}', f'--ntasks={ranks}',
               f'--ntasks-per-node={min(ranks, per_node)}', '--cpus-per-task=1']
    if gpu:
        command.append('--gpus-per-task=1')
    command.extend([f'--output={base}.out', f'--error={base}.err', str(campaign / '.build/run_job.sh')])
    print(f'[SUBMIT] {name} nodes={nodes} repetitions={env["REPEATS"]}', flush=True)
    with base.with_suffix('.jobid').open('w') as ids, base.with_suffix('.submit.err').open('w') as errors:
        code = subprocess.run(command, env=env, stdout=ids, stderr=errors).returncode
    return failure_details(base, code) if code else ''


def main(campaign, limit, devices):
    for device in devices:
        setting = os.getenv(device.upper() + '_PER_NODE')
        if setting and (not setting.isdigit() or int(setting) < 1):
            raise SystemExit(f'Invalid ranks per node: {setting}')
    jobs = {f'{d}_{dist}_{mode}_ncrit{n}_np{p}': (d, dist, mode, n, p)
            for d, dist, mode, n, p in configurations(devices)}
    failed = 0
    print(f'[CAMPAIGN] jobs={len(jobs)} limit={limit} status={campaign}/status.tsv', flush=True)
    with (campaign / 'status.tsv').open('w', buffering=1) as status, ThreadPoolExecutor(limit) as pool:
        status.write('state\tconfiguration\tjob_id\tdetails\n')
        pending = {pool.submit(run_job, campaign, config, name): name for name, config in jobs.items()}
        for index, future in enumerate(as_completed(pending), 1):
            name = pending[future]
            base = campaign / 'slurm' / name
            try:
                reason = future.result()
            except Exception as error:
                reason = f'{type(error).__name__}: {error}'
            ids = base.with_suffix('.jobid')
            job_id = ids.read_text().strip().split(';')[0] if ids.exists() else ''
            job_id = job_id if job_id.isdigit() else '-'
            state = 'FAILED' if reason else 'COMPLETED'
            if reason:
                failed += 1
                base.with_suffix('.failed').write_text(reason + '\n')
            status.write(f'{state}\t{name}\t{job_id}\t{reason}\n')
            print(f'[{state}] {index}/{len(jobs)} {name} job={job_id} {reason}', flush=True)
    print(f'[SUMMARY] completed={len(jobs)-failed} failed={failed}', flush=True)
    if failed:
        raise SystemExit(f'Some batch jobs failed; inspect {campaign}/status.tsv and slurm/. '
                         'Plots were not generated for this incomplete campaign.')


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), int(sys.argv[2]), sys.argv[3:])
