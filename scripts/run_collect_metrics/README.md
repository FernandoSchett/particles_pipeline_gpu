# Metric collection experiments

From the project root:

```bash
bash scripts/run_collect_metrics.sh
```

The launcher builds with `P_SFC_COLLECT_METRICS=ON`,
`P_SFC_ENABLE_VALIDATION=OFF` and `BUILD_TESTING=OFF`, then submits CPU and GPU
configurations through `sbatch` with up to four outstanding jobs by default.
Each configuration runs its repetitions sequentially. Failures are isolated
and recorded in `status.tsv` and `slurm/<configuration>.failed`. Other jobs
continue. Automatic plotting requires a complete campaign.

Organization follows the other experiment folders:

- `call_collect_metrics_cpu.sh` / `call_collect_metrics_gpu.sh`: Slurm allocations.
- `run_collect_metrics_cpu.sh` / `run_collect_metrics_gpu.sh`: run experiments,
  reusing the scaling runners so the matrix is defined in one place.

The matrix is selected by the same variables as scaling: default box, triangle and torus, strong/weak,
power 8 for strong and 7 for weak, ncrit 1, five repetitions and 4/8/16/32/64 GPU ranks and 4/8/16/32/64/128/256 CPU ranks.
At 64 GPUs, default weak scaling exceeds the estimated 40 GB device budget. For ncrit sensitivity, use
`NP_LIST="8" MODES="strong" NCRITS="16 32 64 128 256"`.
`CPU_MAX_NP`, `GPU_MAX_NP`, `REPEATS`, `SEED`, `MAXDEPTH` and resource settings
work as documented in [run_scale](../run_scale/README.md).

```bash
NP_LIST="8" MODES="strong" NCRITS="16 32 64 128 256" bash scripts/run_collect_metrics.sh
```

Output: `results/metrics/run_XXXXXX/jobs/<configuration>/{cpu,gpu}/<distribution_parameters>/ncrit<N>/`.
Set `METRICS_OUTPUT_DIR` to override the run directory. This includes normal
timing CSVs/logs and `tree_metrics_<device>_rank<R>.csv` with iteration and final
metrics. Collection has overhead; keep these runs separate from plain scaling.

To use already-built binaries, invoke the corresponding `call_collect_metrics_*.sh`.
They do not rebuild: binaries must have been compiled with metrics ON.

## Automatic plots

After all jobs finish successfully, `run_collect_metrics.sh` calls
`py_apps/plot_ncrit_metrics.py`. Use `PYTHON` to select the interpreter; it needs
Matplotlib from `requirements.txt`. PNG figures and `ncrit_summary.csv` are
saved under `<METRICS_OUTPUT_DIR>/plots/`.

Each figure holds five diagnostic panels versus ncrit: logical node count M,
leaf count L, refinement K, final tree storage and instrumented MPI time.
T_tree remains in the raw metrics CSV for diagnostics but is not plotted or
included in ncrit_summary.csv. Measure performance in a separate benchmark campaign. CPU/GPU
curves share a figure only for the same distribution, scaling mode, power,
seed, maxdepth and MPI rank count. Configurations available on just one device
still produce a figure with that device's curve.

Only rank-zero **global summary** rows are used: replicas are not summed again.
Repetitions are summarized as mean ± sample standard deviation. A single sample
has no error bar; the summary CSV records repetition counts and leaves its
standard deviation blank. CSV means/std retain original units (including bytes);
plots display memory in GiB. K means levels on CPU and split rounds on GPU;
CPU memory is an estimate, GPU memory is final array storage, and MPI time is
the maximum accumulated communication duration across ranks. Metrics were
collected with instrumentation enabled and are not uninstrumented timings.

To regenerate plots without running the experiments, or plot an incomplete run:

```bash
python3 py_apps/plot_ncrit_metrics.py results/metrics/run_XXXXXX
```

The plotter only uses available samples. It does not assume all nine ncrit
values or all repetitions completed. Inspect `ncrit_summary.csv` for coverage.
Iteration rows and individual-rank summaries are not included in these plots.

The plotter requires `campaign_mode.txt` to identify a profiling run.
`gen_results.py` rejects all profiling timing rows. Use new output folders for
each campaign; incompatible modes/builds and existing timing files are refused.

`PARALLEL=1`, `MAX_CONCURRENT_JOBS`, `CPU_NP_LIST` and `GPU_NP_LIST` also apply
to profiling. Jobs keep separate outputs and snapshot the instrumented binaries.
See [parallel configuration jobs](../run_scale/README.md#independent-batch-jobs-per-configuration).
