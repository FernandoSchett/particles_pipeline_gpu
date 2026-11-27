#!/usr/bin/env bash
set -euo pipefail
SCRIPTS_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPTS_DIR")"
SCALE_DIR="$SCRIPTS_DIR/run_scale"

source "$PROJECT_ROOT/scripts/load_modules_gpu.sh"
sh "$PROJECT_ROOT/scripts/compile.sh" -DP_SFC_ENABLE_VALIDATION=OFF -DBUILD_TESTING=OFF -DP_SFC_COLLECT_METRICS=OFF "$@"

if [[ -z "${SCALE_OUTPUT_DIR:-}" ]]; then
    mkdir -p "$PROJECT_ROOT/results/scale"
    SCALE_OUTPUT_DIR="$(mktemp -d "$PROJECT_ROOT/results/scale/run_XXXXXX")"
fi
mkdir -p "$SCALE_OUTPUT_DIR"
export SCALE_OUTPUT_DIR="$(cd "$SCALE_OUTPUT_DIR" && pwd)"
echo "[INFO] Scaling results: $SCALE_OUTPUT_DIR"

bash "$SCALE_DIR/call_scale_cpu.sh"
bash "$SCALE_DIR/call_scale_gpu.sh"

"${PYTHON:-python3}" "$PROJECT_ROOT/py_apps/gen_results.py" "$SCALE_OUTPUT_DIR"
