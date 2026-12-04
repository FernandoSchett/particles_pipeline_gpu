#!/usr/bin/env bash
set -euo pipefail
SCALE_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCALE_DIR/../.." && pwd)"
export P_SFC_RUN_MODE=benchmark
export NP_LIST="${CPU_NP_LIST:-${NP_LIST:-4 8 16 32}}"
source "$PROJECT_ROOT/scripts/run_scale/experiment_config.sh"
check_experiment_build

PARTITION="${CPU_PARTITION:-dc-cpu}"
ACCOUNT="${ACCOUNT:-pepcexa}"
TIME="${CPU_TIME:-05:00:00}"
MAX_NP="$EXPERIMENT_MAX_NP"
if [[ -n "${CPU_MAX_NP:-}" ]]; then
    [[ "$CPU_MAX_NP" =~ ^[1-9][0-9]*$ ]] && ((CPU_MAX_NP >= MAX_NP)) || fail_experiment "CPU_MAX_NP is smaller than NP_LIST"
fi
CPU_PER_NODE="${CPU_PER_NODE:-128}"
[[ "$MAX_NP" =~ ^[1-9][0-9]*$ && "$CPU_PER_NODE" =~ ^[1-9][0-9]*$ ]] || {
    echo "Invalid rank count or ranks per node" >&2; exit 1;
}
export CPU_MAX_NP="$MAX_NP" CPU_PER_NODE
NODES=$(( (MAX_NP + CPU_PER_NODE - 1) / CPU_PER_NODE ))
TASKS_PER_NODE=$(( MAX_NP < CPU_PER_NODE ? MAX_NP : CPU_PER_NODE ))

if [[ -z "${SCALE_OUTPUT_DIR:-}" ]]; then
    mkdir -p "$PROJECT_ROOT/results/scale"
    SCALE_OUTPUT_DIR="$(mktemp -d "$PROJECT_ROOT/results/scale/run_XXXXXX")"
fi
mkdir -p "$SCALE_OUTPUT_DIR"
export SCALE_OUTPUT_DIR="$(cd "$SCALE_OUTPUT_DIR" && pwd)"
echo "[INFO] CPU scale: ranks=$MAX_NP nodes=$NODES results=$SCALE_OUTPUT_DIR"
if [[ "${PARALLEL:-0}" == 1 ]]; then
    run_parallel_experiments "$SCALE_OUTPUT_DIR" cpu
    exit
fi
salloc \
    --partition="$PARTITION" --account="$ACCOUNT" --time="$TIME" \
    --nodes="$NODES" --ntasks="$MAX_NP" --ntasks-per-node="$TASKS_PER_NODE" \
    --cpus-per-task=1 \
    bash "$SCALE_DIR/run_scale_cpu.sh"
