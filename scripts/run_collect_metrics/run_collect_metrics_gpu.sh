#!/usr/bin/env bash
set -euo pipefail
METRICS_DIR="$(cd "$(dirname "$0")" && pwd)"
: "${METRICS_OUTPUT_DIR:?Run call_collect_metrics_gpu.sh or set METRICS_OUTPUT_DIR}"
export P_SFC_RUN_MODE=profiling
export SCALE_OUTPUT_DIR="$METRICS_OUTPUT_DIR"
# Reuse the same experiment matrix; collection is selected at compile time.
bash "$METRICS_DIR/../run_scale/run_scale_gpu.sh"
