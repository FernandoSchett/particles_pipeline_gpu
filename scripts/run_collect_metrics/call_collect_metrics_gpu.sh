#!/usr/bin/env bash
set -euo pipefail
METRICS_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$METRICS_DIR/../.." && pwd)"
export P_SFC_RUN_MODE=profiling
export NP_LIST="${GPU_NP_LIST:-${NP_LIST:-4 8 16 32}}"
source "$PROJECT_ROOT/scripts/run_scale/experiment_config.sh"
check_experiment_build

PARTITION="${GPU_PARTITION:-dc-gpu}"
ACCOUNT="${ACCOUNT:-pepcexa}"
TIME="${GPU_TIME:-05:00:00}"
MAX_NP="$EXPERIMENT_MAX_NP"
if [[ -n "${GPU_MAX_NP:-}" ]]; then
    [[ "$GPU_MAX_NP" =~ ^[1-9][0-9]*$ ]] && ((GPU_MAX_NP >= MAX_NP)) || fail_experiment "GPU_MAX_NP is smaller than NP_LIST"
fi
GPU_PER_NODE="${GPU_PER_NODE:-4}"
[[ "$MAX_NP" =~ ^[1-9][0-9]*$ && "$GPU_PER_NODE" =~ ^[1-9][0-9]*$ ]] || {
    echo "Invalid rank count or ranks per node" >&2; exit 1;
}
export GPU_MAX_NP="$MAX_NP" GPU_PER_NODE
NODES=$(( (MAX_NP + GPU_PER_NODE - 1) / GPU_PER_NODE ))
TASKS_PER_NODE=$(( MAX_NP < GPU_PER_NODE ? MAX_NP : GPU_PER_NODE ))

if [[ -z "${METRICS_OUTPUT_DIR:-}" ]]; then
    mkdir -p "$PROJECT_ROOT/results/metrics"
    METRICS_OUTPUT_DIR="$(mktemp -d "$PROJECT_ROOT/results/metrics/run_XXXXXX")"
fi
mkdir -p "$METRICS_OUTPUT_DIR"
export METRICS_OUTPUT_DIR="$(cd "$METRICS_OUTPUT_DIR" && pwd)"
echo "[INFO] GPU metrics: ranks=$MAX_NP nodes=$NODES results=$METRICS_OUTPUT_DIR"
if [[ "${PARALLEL:-0}" == 1 ]]; then
    run_parallel_experiments "$METRICS_OUTPUT_DIR" gpu
    exit
fi
salloc \
    --partition="$PARTITION" --account="$ACCOUNT" --time="$TIME" \
    --nodes="$NODES" --ntasks="$MAX_NP" --ntasks-per-node="$TASKS_PER_NODE" \
    --gpus-per-task=1 --cpus-per-task=1 \
    bash "$METRICS_DIR/run_collect_metrics_gpu.sh"
