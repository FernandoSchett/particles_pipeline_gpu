# Scaling benchmarks

Run `python3 py_apps/estimate_gpu_tree.py` from
the project root to estimate replicated storage and peak usage with ncrit 1.
The tree retains the original device vectors without a final copy. The peak
model includes particle capacity and refinement buffers. Additional Thrust
workspace, CUDA and MPI overhead can raise actual usage.
For a four-rank pilot on a 40 GB GPU, use
`MODES=strong POWER=8 NP_LIST=4 REPEATS=1 bash scripts/run_all_scale.sh`.

Run the full default matrix only with sufficient memory:

```bash
bash scripts/run_all_scale.sh
```

The launcher loads the GPU modules, rebuilds and interleaves CPU and GPU
submissions through `sbatch`. Each configuration gets its own allocation.

- `../run_all_scale.sh`: build and submit both device queues.
- `call_scale_cpu.sh`, `call_scale_gpu.sh`: reserve resources.
- `run_scale_cpu.sh`, `run_scale_gpu.sh`: run the benchmark matrix with `srun`.

To use binaries already built:

```bash
bash scripts/run_scale/call_scale_cpu.sh
bash scripts/run_scale/call_scale_gpu.sh
```

## Benchmark matrix

| Parameter | Default |
| --- | --- |
| Scaling mode | strong, weak |
| `ncrit` | 1 (`NCRITS`) |
| CPU MPI ranks | 4, 8, 16, 32, 64, 128, 256 (`CPU_NP_LIST`) |
| GPU MPI ranks / GPUs | 4, 8, 16, 32, 64 (`GPU_NP_LIST`) |
| Repetitions | 5 for every combination, same seed |
| Particle exponent | strong 8 (`STRONG_POWER`), weak 7 (`WEAK_POWER`) |
| Distribution | box, triangle, torus (`DISTS`) |
| Seed | 67 |
| `maxdepth` | 15 |
| Algorithm | table: redistribution + tree construction |
| CPU threads per rank | 1 (`OMP_NUM_THREADS=1`) |
| Placement | up to 128 CPU ranks/node or 4 GPUs/node |

There are **210 CPU runs + 150 GPU runs = 360** by default. No warm-up run is
discarded. Set `NP_LIST` to override both defaults. Nodes increase
when ranks exceed the configured per-node limit; one rank uses one GPU in GPU runs.

**Strong:** 100,000,000 particles globally for every rank count.

**Weak:** 10,000,000 × MPI ranks globally. For example, eight GPUs use
80,000,000 particles. This is constant *average* work per rank: the existing
initial distribution is deliberately unbalanced, proportional to rank + 1,
and particles are then redistributed by Morton key. The domain size stays
fixed at power 7 during weak scaling; increasing the weak-scaling particle count increases density.

Within the selected matrix, mode, ncrit, resource count, distribution, repetition
number and the resulting weak-scaling total vary. Seed, maxdepth and exponent
stay fixed within a run. Generation uses seed + rank, so changing rank count can
change the exact sample even with a fixed seed.

PEPC inputs are intentionally excluded: their fixed file particle count does
not implement this strong/weak matrix. No correctness tests, histograms or
particle/tree dumps are run here (powers 7 and 8 disable the debug exports).
The existing benchmark timings and RAM estimate are used; this is not a GPU
peak-memory measurement. A full tree with ncrit=1 may exceed available memory;
a failed repetition stops that configuration. Other parallel jobs continue.

## Configuration

```bash
NP_LIST="4 8" REPEATS=5 SEED=67 MAXDEPTH=15 \
  bash scripts/run_all_scale.sh
```

Other environment variables:

- `CPU_PER_NODE=128`, `GPU_PER_NODE=4`.
- `CPU_PARTITION=dc-cpu`, `GPU_PARTITION=dc-gpu`, `ACCOUNT=pepcexa`.
- `CPU_TIME=05:00:00`, `GPU_TIME=05:00:00`: wall time for each **whole allocation**,
  not each individual sample. Adjust for the full sweep and cluster limits.
- `SCALE_OUTPUT_DIR`: optional destination; defaults to a new unique run folder.

Matrix variables (space-separated lists): `DISTS="box triangle torus"`, `MODES="strong weak"`,
`CPU_NP_LIST="4 8 16 32 64 128 256"`, `GPU_NP_LIST="4 8 16 32 64"`, `NCRITS="1"`; scalars `STRONG_POWER=8`, `WEAK_POWER=7`, `REPEATS=5`,
`SEED=67`, `MAXDEPTH=15`. The shared `experiment_config.sh` validates these
settings. Parallel jobs request only their own rank count. Sequential allocations use the largest selected count.
Optional `CPU_MAX_NP` / `GPU_MAX_NP` act as upper limits: a smaller limit rejects
an incompatible list instead of silently skipping configurations.

Two independent ncrit campaigns:

```bash
NP_LIST="8" MODES="strong" NCRITS="16 32 64 128 256" \
  bash scripts/run_all_scale.sh
NP_LIST="8" MODES="strong" NCRITS="16 32 64 128 256" \
  bash scripts/run_collect_metrics.sh
```

Both commands default to five launches per configuration. Setting `POWER`
overrides both defaults. A mode-specific exponent takes precedence over `POWER`.
Use `DISTS="box"` to select only the cube.

At 64 GPUs the default weak run has 640 million particles globally.
The estimated peak is 61.34 GB per GPU with ncrit 1, exceeding 40 GB.
For 40 GB GPUs, run strong separately and use
`MODES=weak GPU_NP_LIST="4 8 16 32"` for weak scaling.
The CPU weak run at 256 ranks has 2.56 billion particles. Check host RAM
before submitting it with 128 ranks per node.

## Outputs

The layout below is relative to each `jobs/<configuration>/` in parallel mode.

```text
results/scale/run_XXXXXX/
├── cpu/torus_pp8_seed67_depth15/
│   ├── config.txt
│   └── ncrit1/
│       ├── results_strong.csv
│       └── run_strong.log
├── cpu/torus_pp7_seed67_depth15/
│   ├── config.txt
│   └── ncrit1/
│       ├── results_weak.csv
│       └── run_weak.log
└── gpu/
    └── ...
```

All distributions and devices use the same layout.
Each CSV contains all rank counts and repetitions for one device/distribution/mode/ncrit.
The directory records ncrit because the current CSV schema has no ncrit column.
`config.txt` records fixed settings and allocation ID. Logs identify the rank
count and repetition preceding each executable invocation. Existing output is
not deleted. Selected timing CSVs must not already exist; use a new campaign
directory to repeat a sweep and avoid silently pooling repetitions.
Keep the run folder intact to preserve the parameter context.

### Scaling plots

`run_all_scale.sh` automatically runs `py_apps/gen_results.py` after both
allocations finish successfully. To regenerate plots from an existing run:

```bash
python3 py_apps/gen_results.py results/scale/run_XXXXXX
```

Requires Matplotlib. Output goes to `plots/` inside that run, separated by
distribution, power, seed, maxdepth, ncrit and scaling mode:

- `times.png`: mean time and sample standard deviation for each stage,
  alongside ideal scaling curves. All phase durations and total duration are
  independently reduced with MPI_MAX after timing.
- `scaling.png`: strong speedup or weak efficiency for each stage.
- `stage_share.png`: each stage's fraction of the sum of phase maxima, showing bottlenecks.
- `scaling_summary.csv`: sample counts, means, deviations, baselines,
  speedups and efficiencies for all configurations.

Stages are Morton key generation, sorting/splitters, MPI redistribution,
combined load balancing, tree construction and total measured pipeline.
The stacked chart excludes combined load balancing to avoid double counting.
The sum of phase maxima is not necessarily the maximum total duration; no
between-stage overhead is inferred from their difference.
Total time excludes allocation, particle generation/input and exports.

Each device uses its own smallest available rank count `p0` as baseline.
Redistribution and combined load balancing start at at least two ranks,
because single-rank runs skip MPI redistribution. Strong speedup is
`T(p0)/T(p)` (ideal: `p/p0`); weak efficiency is `100*T(p0)/T(p)`
(ideal: 100%). Strong efficiency is also saved in the summary CSV.
All repetitions are included; one sample has no estimated deviation.
The script checks constant total N for strong scaling and constant N/p for
weak scaling. CPU ranks and GPU ranks are different resources, not equivalent
hardware units. Ideal curves are reference targets, not correctness tests.

Flat CSV folders can be selected with `--csv-dir PATH`, but every row must
contain `execution_mode=benchmark` and `timing_scope=rank_max`. Legacy CSVs,
profiling rows and validation rows are rejected. Keep the directory structure
for distribution/ncrit/depth context.

### Validation overhead

`run_all_scale.sh` compiles with `-DP_SFC_ENABLE_VALIDATION=OFF` and
`-DBUILD_TESTING=OFF`. CPU particle-order, MPI-boundary, branch-summary and
full-tree validation calls are removed by `#ifdef`, with no runtime activation
branches. `run_all_tests.sh` compiles with both options `ON`.

When using `call_scale_cpu.sh` / `call_scale_gpu.sh` directly, first build with:

```bash
sh scripts/compile.sh -DCMAKE_BUILD_TYPE=Release -DP_SFC_ENABLE_VALIDATION=OFF -DBUILD_TESTING=OFF -DP_SFC_COLLECT_METRICS=OFF -DP_SFC_PARTITION_AWARE=ON
```

The flag defaults to `ON` for ordinary builds. Switching between tests and
benchmarks requires rebuilding; environment variables do not toggle validation.
Basic argument/error checks and synchronization required by the algorithm remain.
Both binaries suppress particle/tree exports for power >= 4. GPU tree summary
printing occurs after the timed region. Old CPU timings that included these
checks should not be mixed with the new benchmark results.

## Optional tree metrics

The dedicated collection pipeline reuses this experiment matrix and writes to
`results/metrics/` (override with `METRICS_OUTPUT_DIR`). Enable instrumentation
and run with:

```bash
bash scripts/run_collect_metrics.sh
```

Or build without running jobs:

```bash
sh scripts/compile.sh -DP_SFC_COLLECT_METRICS=ON -DP_SFC_ENABLE_VALIDATION=OFF -DBUILD_TESTING=OFF
```

`P_SFC_COLLECT_METRICS` defaults to `OFF`. All collection code, counters and
metric storage are guarded by `#ifdef P_SFC_COLLECT_METRICS`. Collection adds
work when enabled; use `OFF` for uninstrumented timings. CSV writes and metric
aggregation collectives happen **after** the existing tree timer stops.

Each output directory additionally receives `tree_metrics_cpu_rank<R>.csv` or
`tree_metrics_gpu_rank<R>.csv`. Rows append across repetitions. A shared
`run_id` ties ranks and iteration/summary rows to one construction; columns
also record device, mode, power, seed, ncrit, maxdepth and number of ranks.
The original timing CSV format is unchanged.

### Refinement rows (`phase=refinement`, `scope=rank`)

- **GPU:** iteration is the actual refinement round, starting at zero. `cells`
  is the current number of leaves; `cornerstones` is the number of boundary
  entries (cells + 1), both **before** splitting. `subdivisions` counts leaves
  marked to split. `mpi_seconds` measures refinement collectives, including
  time waiting for other ranks, excluding device/host copies. Dense mode uses
  a full histogram reduction; partition-aware mode reduces shared counts and
  disseminates split IDs. See [partition-aware refinement](../../docs/partition_aware_tree.md)
  for the additional communication metrics CSV and comparison commands.
  The final convergence check is recorded with zero subdivisions.
- **CPU:** construction is depth-first, not an iterative cornerstone algorithm.
  Rows aggregate work by parent level, starting at root level zero. `cells`
  counts local nodes at that level; `subdivisions` counts expanded parents.
  `cornerstones` is blank (not applicable), and `mpi_seconds` is zero: local
  subdivision does not communicate. Branch exchange happens afterward.

### Summary rows (`phase=summary`)

- `M`: materialized nodes on this rank. The `scope=global` row in rank zero's
  CSV counts unique logical nodes, without duplicate fills/remote branches on
  CPU or duplicate global replicas on GPU.
- `L`: final leaves, with the same local/global distinction (local CPU counts
  can include remote leaf stubs).
- `K`: GPU rounds with at least one split, excluding the convergence check;
  CPU levels with subdivisions. Global K is the maximum across ranks. These
  characterize different algorithms and should not be interpreted as equal units
  of computational work.
- `mpi_seconds`: accumulated construction communication time per rank; global
  reports its maximum. CPU includes branch-count Allgather, branch Allgatherv,
  and the two construction-status Allreduces. Optional correctness-validation
  collectives are excluded; use validation OFF for benchmark instrumentation.
- `tree_memory_bytes`: final tree storage, **not peak memory**. GPU counts the
  exact bytes of the four persistent device arrays. CPU estimates node-vector
  capacity, hash-map key/value payload and bucket pointers, excluding allocator
  and hash-node overhead. Particles, build temporaries and metric buffers are
  excluded. Global memory sums rank storage, including replicas.
- `T_tree`: the existing construction wall time, including metric collection
  when enabled but excluding CSV output and metric reductions. Global reports
  the maximum across ranks. Validation time remains included if validation is ON.

Thus GPU M/L are already global on every rank; do not sum local GPU M/L.
Use the explicit global summary row when comparing total tree sizes.

## GPU refinement backend

`P_SFC_PARTITION_AWARE=ON` (default) uses Morton ownership to reduce only shared
leaf occupancies and then exchange split IDs. The experiment launchers enforce `P_SFC_PARTITION_AWARE=ON`; the dense
reference remains available to correctness tests, not these campaigns.
See [algorithm and validation](../../docs/partition_aware_tree.md).

## Benchmark/profiling provenance

Top-level launchers enforce Release builds, validation/testing OFF and
partition-aware ON after user CMake arguments. Benchmark forces metrics OFF;
profiling forces metrics ON. Direct allocation/runner scripts check the cached
build flags. Each binary also checks `P_SFC_RUN_MODE` against its compiled mode
before allocation, and refuses incompatible output-directory provenance.

Campaign roots record `campaign_mode.txt`, `build_config.txt`, commit and tracked
source changes. Timing rows add `execution_mode`, `timing_scope` and `repetition`
(0 for manual runs without a repetition ID). The mode is derived from the binary,
not trusted from the environment. Old CSV headers cannot be appended to.
`P_SFC_REPETITION` identifies each of the separate process launches.

Generated torus coordinates and radii are unchanged. After generation, both
implementations use the same analytic enclosing cube for Morton keys, including
negative coordinates. The recorded box_length is this Morton-domain side.

## Independent batch jobs per configuration

The default `PARALLEL=1` reuses the runners through `sbatch`, one job for each
(device, distribution, mode, ncrit, rank count). Each job performs its REPEATS
launches sequentially. Different configurations can run concurrently on
exclusive nodes; scheduling and resource availability still apply.
`MAX_CONCURRENT_JOBS=4` bounds submitted, unfinished jobs for this launcher.
It limits jobs, not their summed GPU count. As soon as any job ends, the launcher
submits the next configuration. A rejected submission or failed job leaves
the rest of the queue intact. Failed repetitions are not retried automatically.

Separate device lists override `NP_LIST`:

```bash
export POWER=6 REPEATS=5 PARALLEL=1 MAX_CONCURRENT_JOBS=4
export CPU_NP_LIST="4 8 16 32 64 128 256"
export GPU_NP_LIST="4 8 16 32 64 128"
bash scripts/run_all_scale.sh
# After the benchmark launcher finishes:
bash scripts/run_collect_metrics.sh
```

These are 256 single-threaded CPU processes and 128 GPUs at the largest points.
With the default placement, those jobs request two CPU nodes and 32 GPU nodes.
POWER=6 is a starting size, not a guarantee of capacity: weak/128 uses 128 million
particles globally and still replicates the GPU tree. Inspect capacity first.

The launchers remain attached until the jobs finish; use a persistent terminal
session. They generate plots only when every job succeeds. Do not start both
compilation launchers simultaneously: compilation still uses the shared build/
directory. Once snapshotted, queued jobs use their own copied executables.

Parallel outputs retain the existing CSV schema and per-configuration layout:

- `.build/`: snapshot of executables and build flags for queued jobs.
- `jobs/<device>_<distribution>_<mode>_ncrit<N>_np<P>/`: isolated job results.
- `status.tsv` records the state, configuration, Slurm job ID and diagnostics as jobs finish.
- `slurm/<configuration>.out` and `.err` contain job output. The `.jobid` and
  `.submit.err` files capture the submission response and launcher errors.
- On failure, `.failed` records the exit code and available log excerpts.
  The launcher also requests `.sacct` accounting data when available.
- `plots/`: automatic campaign-wide analysis of all successful configurations.

Both Python plotters discover the nested job directories. No shared timing or
metrics CSV is written by concurrent jobs. `CPU_TIME` and `GPU_TIME` apply to
one configuration with all its repetitions in parallel mode. `PARALLEL=0`
preserves the original sequential allocation workflow.

From the campaign directory, use `tail -f status.tsv` to follow completions,
`grep '^FAILED' status.tsv` to list failures and `squeue --me` for active jobs.
If any job fails, the launcher exits nonzero after draining the queue and skips
automatic plots. Preserve successful CSVs. Failed jobs can contain partial CSVs.
Rerun failed configurations in a fresh directory with the corresponding
device launcher and matching matrix variables.

## Paper figures after a parallel campaign

From the repository root, pass one benchmark campaign containing `status.tsv`
and `jobs/`. This step reads raw timing CSVs and requires no Slurm allocation.

```bash
python3 py_apps/plot_paper_scaling.py results/scale/run_XXXXXX
```

The default matrix expects 72 configurations and five distinct repetitions
per configuration. Use `--help` for different rank lists, powers, ncrit, seed,
depth or repetition count. Profiling campaigns cannot supply benchmark times.

Inspect `plots/paper_ncrit1/coverage.csv` for failed, missing or invalid jobs.
By default any missing point stops rendering. After checking the report, use
`--allow-partial` to render only valid points in a separate `partial/` directory.
Gaps are left unconnected. Missing baseline timings suppress the corresponding
efficiency series. The original jobs and timing files remain unchanged.

The PNG and PDF figures show load balancing (sum of phase maxima), tree
construction, total measured time and total-time efficiency for both modes
and all three geometries. Timing bars show sample standard deviation.
The fifth figure reports mean CPU time divided by mean GPU time for matching
rank counts and workloads. Each CPU rank uses one thread and each GPU rank
uses one GPU. This ratio compares the two implementations at equal rank counts.
The underlying values are in `comparison.csv`.
