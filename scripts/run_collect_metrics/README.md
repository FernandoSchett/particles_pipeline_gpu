# Metric collection experiments

From the project root:

```bash
bash scripts/run_collect_metricus.sh
```

The launcher builds with `P_SFC_COLLECT_METRICS=ON`,
`P_SFC_ENABLE_VALIDATION=OFF` and `BUILD_TESTING=OFF`, then allocates CPU/GPU
resources sequentially.

Organization follows the other experiment folders:

- `call_collect_metrics_cpu.sh` / `call_collect_metrics_gpu.sh`: Slurm allocations.
- `run_collect_metrics_cpu.sh` / `run_collect_metrics_gpu.sh`: run experiments,
  reusing the scaling runners so the matrix is defined in one place.

The matrix is identical to scaling: box, triangle, torus; strong/weak; power 8;
ncrit 1,2,4,8,16,32,64,128,256; five repetitions; CPU/GPU rank sweeps.
`CPU_MAX_NP`, `GPU_MAX_NP`, `REPEATS`, `SEED`, `MAXDEPTH` and resource settings
work as documented in [run_scale](../run_scale/README.md).

```bash
CPU_MAX_NP=128 GPU_MAX_NP=4 REPEATS=3 bash scripts/run_collect_metricus.sh
```

Output: `results/metrics/run_XXXXXX/{cpu,gpu}/<distribution_parameters>/ncrit<N>/`.
Set `METRICS_OUTPUT_DIR` to override the run directory. This includes normal
timing CSVs/logs and `tree_metrics_<device>_rank<R>.csv` with iteration and final
metrics. Collection has overhead; keep these runs separate from plain scaling.

To use already-built binaries, invoke the corresponding `call_collect_metrics_*.sh`.
They do not rebuild: binaries must have been compiled with metrics ON.
