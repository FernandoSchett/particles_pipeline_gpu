# JUN + NANDO COOL MERGING ALGORITHM CODE.

## How to run:

1. Clone the repo.
2. Get libs:

         git submodule init
         git submodule update --recursive

3. (OPTIONAL) If in a supercomputer:

        source scripts/load_modules_cpu.sh

        source scripts/load_modules_gpu.sh

4. Compile:

         sh scripts/compile.sh

5.  Run:

        mpirun -np <number_of_processes> ./build/src/p_sfc_exe <distribution_name> <power_particles> <seed> <mode>
        
        mpirun -np <number_of_processes> ./build/src/gpu_mpi_p_sfc_exe <distribution_name> <power_particles> <seed> <mode>
   
6. See Results (Only if power_particles < 4):

            source scripts/setup_py_env.sh
            python3 py_apps/visualise.py
 
## How reproduce the experiments:

1. Run:

         sh scripts/run_all_jobs.sh 

## PEPC input on CPU and GPU

From the project root, use the bundled PEPC snapshot or pass another file as the
last argument:

```bash
mpirun -np 1 ./build/src/gpu_mpi_p_sfc_exe pepc_shape 3 67 strong table results/particles/mpi/particle_000000000001.mpi
```

Use `./build/src/p_sfc_exe` with the same arguments for the CPU pipeline.

The reader supplies the actual particle count. All MPI ranks share a cubic
Morton domain computed from the global coordinate minima and largest axis span.
Key generation subtracts the domain origin without changing the stored physical
coordinates. Existing PEPC keys are replaced with this pipeline's Morton keys.
The bundled snapshot has 10,000 particles, regardless of the `power` argument;
`power < 4` still enables debug particle and tree output. A fixed input snapshot
does not grow with the process count when `weak` is selected.

Run the domain checks, including the bundled snapshot, with:

```bash
ctest --test-dir build -R p_sfc_particle_domain --output-on-failure
```

## Dependencies:

    - MPI
    - CMake
    - Boost
    - CUDA
    
## Next Steps:

1. Tests creation;
2. Strip Mining for more particles;
3. Tree creation;
4. Comparison with Article Distribution Alg[1] and T-digest statistics Alg;
5. Add more space filling curves;
  
## References

[1] TSUZUKI, S.; AOKI, T. Effective Dynamic Load Balance using Space-Filling Curves for Large-scale SPH Simulations on GPU-rich Supercomputers. In: WORKSHOP ON LATEST ADVANCES IN SCALABLE ALGORITHMS FOR LARGE-SCALE SYSTEMS (ScalA), 7., 2016, Salt Lake City, UT. Proceedings… Piscataway, NJ: IEEE, 2016. p. 1–8. DOI: 10.1109/ScalA.2016.5.

## Test inputs and generated outputs

### Shared tree parameters

Both binaries use the same positional arguments:

```text
binary distribution power seed mode algorithm [input|-] [ncrit] [maxdepth]
```

`ncrit` defaults to **1**. `maxdepth` defaults to **15** and accepts **1..20**.
Use `-` in the input position to select the default PEPC file (or when using
synthetic distributions). Existing commands without tree parameters still work.

```bash
mpirun -np 4 ./build/src/p_sfc_exe pepc_shape 3 67 strong table - 64 15
mpirun -np 4 ./build/src/gpu_mpi_p_sfc_exe pepc_shape 3 67 strong table - 64 15
# Explicit input file:
mpirun -np 4 ./build/src/p_sfc_exe pepc_shape 3 67 strong table /path/to/input.mpi 64 15
# Synthetic distribution:
mpirun -np 4 ./build/src/p_sfc_exe box 3 67 strong table - 8 12
```

`ncrit` is the desired maximum number of **particles per leaf**. Leaves stop
splitting at `maxdepth` even if they contain more particles (for example,
coincident particles). `maxdepth` also sets Morton precision: three bits per
level. Changing `ncrit` alone does not change particle keys or MPI partitions.

CPU retains its global fill root and refines cells crossing rank boundaries
until branch ownership is unambiguous. GPU retains empty children in its full
octree. Equal parameters therefore do not imply identical topology/node counts.
The previous GPU default was 64; pass `64` in the `ncrit` position to reproduce that setting.

On the cluster, after rebuilding:

```bash
NCRIT=64 MAXDEPTH=15 GPU_MAX_NP=4 CPU_MAX_NP=4 bash scripts/run_all_tests.sh
```

Use a separate `P_SFC_OUTPUT_DIR` for each parameter combination when collecting
timings: CSV columns remain unchanged, and the chosen parameters are printed
as `[TREE CONFIG]` in the execution log.

See [tree correctness tests](docs/tree_correctness.md) for local CPU/GPU tests,
independent Python references, conservation checks, and edge cases.

Both Slurm test runners use `pepc_shape` and the bundled 10,000-particle snapshot.
The default mode is `strong`, since the input file has a fixed particle count.
Run from the project root with the cluster modules, Python dependencies, account,
and CUDA compiler path in `.env` configured:

```bash
bash scripts/run_all_tests.sh
```

Set `INPUT_FILE` to an absolute path to test another PEPC snapshot:

```bash
INPUT_FILE=/path/to/particles.mpi bash scripts/run_all_tests.sh
```

Particle and tree files (`.par`, `.tree`, `.gtree`) and timing CSVs are written to:

- `results/debug/` for direct executable runs from the project root.
- `results/tests/` for the Slurm test runners.

Set `P_SFC_OUTPUT_DIR` to override the output directory. The executables create
it automatically. The test runners replace previous particle and tree outputs
for their respective device in this directory, while CSV rows are appended.
`PP` must be between 0 and 3 for these tests to produce the required debug files;
the actual particle count comes from the PEPC file. `CPU_MAX_NP` and `GPU_MAX_NP`
limit both the Slurm reservation and the process counts selected from the test lists.

`visualise.py` also searches both output folders. `gen_results.py` reads timing
CSVs only when their rows identify uninstrumented benchmark execution and
rank-max timing. Use `--csv-dir PATH` for a flat benchmark folder; legacy,
validation and profiling timing rows are rejected.
For scaling benchmarks, `run_all_scale.sh` generates stage timing, scaling and
time-share plots automatically in the run's `plots/` folder. Regenerate them
with `python3 py_apps/gen_results.py results/scale/run_XXXXXX`;
see [scaling plots](scripts/run_scale/README.md#scaling-plots).

The PEPC snapshot contains repeated Morton keys. The test suite uses
`verify_par_file.py --key-partitions RANKS` to validate the exact quantile
partition and current owner of every particle, keeping equal keys together.
It does not require an unrealistically uniform particle count across ranks.

### Joint CPU/GPU validation

The GPU test runner also runs both pipelines in a single MPI job on copies of
one host input, compares particle ownership and sorting, then compares host
Morton-prefix histograms against histograms obtained by traversing GPU tree
arrays copied to the host. CSVs and PNGs are saved in
`results/tests/prefix_validation/`. Set `VALIDATION_DEPTH=1` (default) to choose
the histogram level. See [details and cluster commands](docs/tree_correctness.md#joint-cpugpu-prefix-histogram-validation).

## Scaling benchmarks (10^8 particles)

```bash
bash scripts/run_all_scale.sh
```

Runs CPU and GPU strong/weak scaling with `ncrit=1`, five repetitions and
power 8. Strong uses 10^8 total particles; weak uses 10^8 × MPI ranks.
Defaults: box, seed 67, maxdepth 15, and 4/8/16/32 ranks for both devices.
Use `DISTS`, `MODES`, `NP_LIST`, `NCRITS` and `POWER` to select the matrix.
Results go to a new folder under `results/scale/`. The weak/32/ncrit=1 point
requires a capacity review: current replicated tree indices and memory are limiting.
See [benchmark settings and output layout](scripts/run_scale/README.md).

### Optional tree metrics

Compile with `-DP_SFC_COLLECT_METRICS=ON` to collect CPU/GPU refinement counts,
MPI communication time, final nodes/leaves, refinement depth/rounds and final
storage estimates. Default is OFF, using `#ifdef` to exclude instrumentation.

```bash
bash scripts/run_collect_metrics.sh
```

Extra files: `tree_metrics_cpu_rank<R>.csv` / `tree_metrics_gpu_rank<R>.csv` in
each result directory. See [metric definitions](scripts/run_scale/README.md#optional-tree-metrics)
for the CPU/GPU iteration distinction and memory-estimate limits.

### Experiment launchers

```bash
bash scripts/run_all_tests.sh          # Correctness tests
bash scripts/run_all_scale.sh          # Benchmark, metrics forced OFF
bash scripts/run_collect_metrics.sh   # Profiling, metrics forced ON
```

Auxiliary scripts live in `scripts/run_tests/`, `scripts/run_scale/` and
`scripts/run_collect_metrics/`. Collection results go to `results/metrics/`;
set `METRICS_OUTPUT_DIR` to override. See the
[collection instructions](scripts/run_collect_metrics/README.md).

After metric collection, ncrit comparison graphs are generated automatically in
`results/metrics/run_XXXXXX/plots/`, together with `ncrit_summary.csv`.
To regenerate them:

```bash
python3 py_apps/plot_ncrit_metrics.py results/metrics/run_XXXXXX
```

GPU global-tree refinement now defaults to `P_SFC_PARTITION_AWARE=ON`, reusing
Morton ownership and reducing only shared leaf counts. Paper experiment scripts enforce partition-aware mode; the dense reference
remains available in correctness tests. See
[partition-aware refinement](docs/partition_aware_tree.md) for comparisons,
communication metrics and validation.

Experiment selection is shared by benchmark and profiling runners:
`POWER=8`, `REPEATS=5`, `DISTS="box"`, `MODES="strong weak"`,
`NP_LIST="4 8 16 32"`, `NCRITS="1"`, `MAXDEPTH=15`.
For ncrit campaigns, set `NP_LIST="8" MODES="strong" NCRITS="16 32 64 128 256"`
and run `scripts/run_all_scale.sh` and `scripts/run_collect_metrics.sh` separately.
See [configuration and capacity limits](scripts/run_scale/README.md#configuration)
before submitting the weak/32/ncrit=1 configuration.
