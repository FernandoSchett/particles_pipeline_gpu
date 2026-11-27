#!/usr/bin/env bash
set -euo pipefail
SCALE_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCALE_DIR/../.." && pwd)"

PARTITION="${GPU_PARTITION:-dc-gpu}"
ACCOUNT="${ACCOUNT:-pepcexa}"
TIME="${GPU_TIME:-05:00:00}"
MAX_NP="${GPU_MAX_NP:-8}"
GPU_PER_NODE="${GPU_PER_NODE:-4}"
[[ "$MAX_NP" =~ ^[1-9][0-9]*$ && "$GPU_PER_NODE" =~ ^[1-9][0-9]*$ ]] || {
    echo "Invalid rank count or ranks per node" >&2; exit 1;
}
export GPU_MAX_NP="$MAX_NP" GPU_PER_NODE
NODES=$(( (MAX_NP + GPU_PER_NODE - 1) / GPU_PER_NODE ))
TASKS_PER_NODE=$(( MAX_NP < GPU_PER_NODE ? MAX_NP : GPU_PER_NODE ))

if [[ -z "${SCALE_OUTPUT_DIR:-}" ]]; then
    mkdir -p "$PROJECT_ROOT/results/scale"
    SCALE_OUTPUT_DIR="$(mktemp -d "$PROJECT_ROOT/results/scale/run_XXXXXX")"
fi
mkdir -p "$SCALE_OUTPUT_DIR"
export SCALE_OUTPUT_DIR="$(cd "$SCALE_OUTPUT_DIR" && pwd)"
echo "[INFO] GPU scale: ranks=$MAX_NP nodes=$NODES results=$SCALE_OUTPUT_DIR"
salloc \
    --partition="$PARTITION" --account="$ACCOUNT" --time="$TIME" \
    --nodes="$NODES" --ntasks="$MAX_NP" --ntasks-per-node="$TASKS_PER_NODE" \
    --gpus-per-task=1 --cpus-per-task=1 \
    bash "$SCALE_DIR/run_scale_gpu.sh"
