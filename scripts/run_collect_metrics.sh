#!/usr/bin/env bash
set -euo pipefail
SCRIPTS_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPTS_DIR")"
METRICS_DIR="$SCRIPTS_DIR/run_collect_metrics"

export P_SFC_RUN_MODE=profiling
source "$PROJECT_ROOT/scripts/run_scale/experiment_config.sh"

source "$SCRIPTS_DIR/load_modules_gpu.sh"
source "$SCRIPTS_DIR/python_env.sh"
sh "$SCRIPTS_DIR/compile.sh" "$@" -DP_SFC_ENABLE_VALIDATION=OFF -DBUILD_TESTING=OFF -DP_SFC_COLLECT_METRICS=ON -DCMAKE_BUILD_TYPE=Release -DP_SFC_PARTITION_AWARE=ON

if [[ -z "${METRICS_OUTPUT_DIR:-}" ]]; then
    mkdir -p "$PROJECT_ROOT/results/metrics"
    METRICS_OUTPUT_DIR="$(mktemp -d "$PROJECT_ROOT/results/metrics/run_XXXXXX")"
fi
mkdir -p "$METRICS_OUTPUT_DIR"
export METRICS_OUTPUT_DIR="$(cd "$METRICS_OUTPUT_DIR" && pwd)"
echo "[INFO] Metrics results: $METRICS_OUTPUT_DIR"

if [[ "$PARALLEL" == 1 ]]; then
    run_parallel_experiments "$METRICS_OUTPUT_DIR" cpu gpu
else
    bash "$METRICS_DIR/call_collect_metrics_cpu.sh"
    bash "$METRICS_DIR/call_collect_metrics_gpu.sh"
fi

"$PYTHON" "$PROJECT_ROOT/py_apps/plot_ncrit_metrics.py" "$METRICS_OUTPUT_DIR"
