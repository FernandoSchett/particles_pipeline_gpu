# Scaling benchmarks

Run from the project root on the cluster:

```bash
bash scripts/run_all_scale.sh
```

This loads the GPU build modules, rebuilds, then reserves CPU and GPU resources
with `salloc`, sequentially. The structure follows `scripts/run_tests/`:

- `../run_all_scale.sh`: build and call both allocations.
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
| `ncrit` | 1, 2, 4, 8, 16, 32, 64, 128, 256 |
| CPU MPI ranks | 1, 2, 4, 8, 16, 32, 64, 128, 256 |
| GPU MPI ranks / GPUs | 1, 2, 4, 8 |
| Repetitions | 5 for every combination, same seed |
| Particle exponent | **8**, fixed |
| Distribution | box (uniform cube), triangle (wedge with triangular faces parallel to x–z), torus |
| Seed | 67 |
| `maxdepth` | 15 |
| Algorithm | table: redistribution + tree construction |
| CPU threads per rank | 1 (`OMP_NUM_THREADS=1`) |
| Placement | up to 128 CPU ranks/node or 4 GPUs/node |

There are **2,430 CPU runs + 1,080 GPU runs = 3,510** by default. No warm-up run is
discarded. Rank counts double up to the configured maximum. Nodes increase
when ranks exceed the configured per-node limit; one rank uses one GPU in GPU runs.

**Strong:** 100,000,000 particles globally for every rank count.

**Weak:** 100,000,000 × MPI ranks globally. For example, eight GPUs use
800,000,000 particles. This is constant *average* work per rank: the existing
initial distribution is deliberately unbalanced, proportional to rank + 1,
and particles are then redistributed by Morton key. The domain size stays
fixed at power 8; increasing the weak-scaling particle count increases density.

Besides mode, ncrit and resource count, distribution, repetition number and the
resulting weak-scaling total vary automatically. Seed, maxdepth and exponent
stay fixed within a run. Generation uses seed + rank, so changing rank count can
change the exact sample even with a fixed seed.

PEPC inputs are intentionally excluded: their fixed file particle count does
not implement this 10^8 strong/weak matrix. No correctness tests, histograms or
particle/tree dumps are run here (power 8 disables the debug exports).
The existing benchmark timings and RAM estimate are used; this is not a GPU
peak-memory measurement. A full tree with ncrit=1 may exceed available memory;
the scripts stop on the first failed execution instead of hiding failed samples.

## Configuration

```bash
CPU_MAX_NP=128 GPU_MAX_NP=4 REPEATS=3 SEED=69 MAXDEPTH=15 \
  bash scripts/run_all_scale.sh
```

Other environment variables:

- `CPU_PER_NODE=128`, `GPU_PER_NODE=4`.
- `CPU_PARTITION=dc-cpu`, `GPU_PARTITION=dc-gpu`, `ACCOUNT=pepcexa`.
- `CPU_TIME=05:00:00`, `GPU_TIME=05:00:00`: wall time for each **whole allocation**,
  not each individual sample. Adjust for the full sweep and cluster limits.
- `SCALE_OUTPUT_DIR`: optional destination; defaults to a new unique run folder.

The distribution list, ncrit list and particle exponent are fixed in the runner scripts.
All three distributions run automatically; `DIST` is no longer an environment override.

## Outputs

```text
results/scale/run_XXXXXX/
├── cpu/torus_pp8_seed67_depth15/
│   ├── config.txt
│   ├── ncrit1/
│   │   ├── results_strong.csv
│   │   ├── results_weak.csv
│   │   ├── run_strong.log
│   │   └── run_weak.log
│   └── ncrit2/ ... ncrit256/
└── gpu/torus_pp8_seed67_depth15/
    └── ...
```

The same directory layout is created for `box_pp8_seed67_depth15` and
`triangle_pp8_seed67_depth15`, separately from `torus_pp8_seed67_depth15`.
Each CSV contains all rank counts and repetitions for one device/distribution/mode/ncrit.
The directory records ncrit because the current CSV schema has no ncrit column.
`config.txt` records fixed settings and allocation ID. Logs identify the rank
count and repetition preceding each executable invocation. Existing output is
not deleted; an explicitly reused `SCALE_OUTPUT_DIR` appends timings and logs.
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
  alongside ideal scaling curves.
- `scaling.png`: strong speedup or weak efficiency for each stage.
- `stage_share.png`: each stage's percentage of total time, showing bottlenecks.
- `scaling_summary.csv`: sample counts, means, deviations, baselines,
  speedups and efficiencies for all configurations.

Stages are Morton key generation, sorting/splitters, MPI redistribution,
combined load balancing, tree construction and total measured pipeline.
The stacked chart excludes combined load balancing to avoid double counting.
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

Legacy flat CSV folders are accepted with `--csv-dir PATH`, but cannot identify
distribution, ncrit or maxdepth: do not mix those configurations in flat files.

### Validation overhead

`run_all_scale.sh` compiles with `-DP_SFC_ENABLE_VALIDATION=OFF` and
`-DBUILD_TESTING=OFF`. CPU particle-order, MPI-boundary, branch-summary and
full-tree validation calls are removed by `#ifdef`, with no runtime activation
branches. `run_all_tests.sh` compiles with both options `ON`.

When using `call_scale_cpu.sh` / `call_scale_gpu.sh` directly, first build with:

```bash
sh scripts/compile.sh -DP_SFC_ENABLE_VALIDATION=OFF -DBUILD_TESTING=OFF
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
leaf occupancies and then exchange split IDs. Pass `-DP_SFC_PARTITION_AWARE=OFF`
to `run_all_scale.sh` for the dense reference, using a separate results directory.
See [algorithm and validation](../../docs/partition_aware_tree.md).
