#!/usr/bin/env bash
set -euo pipefail
SCRIPTS_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPTS_DIR")"
SCALE_DIR="$SCRIPTS_DIR/run_scale"

export P_SFC_RUN_MODE=benchmark
source "$PROJECT_ROOT/scripts/run_scale/experiment_config.sh"

source "$PROJECT_ROOT/scripts/load_modules_gpu.sh"
source "$SCRIPTS_DIR/python_env.sh"
sh "$PROJECT_ROOT/scripts/compile.sh" "$@" -DCMAKE_BUILD_TYPE=Release -DP_SFC_ENABLE_VALIDATION=OFF -DBUILD_TESTING=OFF -DP_SFC_COLLECT_METRICS=OFF -DP_SFC_PARTITION_AWARE=ON

if [[ -z "${SCALE_OUTPUT_DIR:-}" ]]; then
    mkdir -p "$PROJECT_ROOT/results/scale"
    SCALE_OUTPUT_DIR="$(mktemp -d "$PROJECT_ROOT/results/scale/run_XXXXXX")"
fi
mkdir -p "$SCALE_OUTPUT_DIR"
export SCALE_OUTPUT_DIR="$(cd "$SCALE_OUTPUT_DIR" && pwd)"
echo "[INFO] Scaling results: $SCALE_OUTPUT_DIR"

if [[ "$PARALLEL" == 1 ]]; then
    run_parallel_experiments "$SCALE_OUTPUT_DIR" cpu gpu
else
    bash "$SCALE_DIR/call_scale_cpu.sh"
    bash "$SCALE_DIR/call_scale_gpu.sh"
fi

"$PYTHON" "$PROJECT_ROOT/py_apps/gen_results.py" "$SCALE_OUTPUT_DIR"
