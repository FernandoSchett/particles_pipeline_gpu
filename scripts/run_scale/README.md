# Scaling benchmarks

Run from the project root on the cluster:

```bash
bash scripts/run_scale/run_all_scale.sh
```

This loads the GPU build modules, rebuilds, then reserves CPU and GPU resources
with `salloc`, sequentially. The structure follows `scripts/run_tests/`:

- `run_all_scale.sh`: build and call both allocations.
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
  bash scripts/run_scale/run_all_scale.sh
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
