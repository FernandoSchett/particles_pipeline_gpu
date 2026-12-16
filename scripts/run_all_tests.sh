#!/usr/bin/env bash
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPTS_DIR")"
TEST_DIR="$SCRIPTS_DIR/run_tests"
PYTHON="${PYTHON:-python3}"

export P_SFC_OUTPUT_DIR="${P_SFC_OUTPUT_DIR:-$PROJECT_ROOT/results/tests}"
mkdir -p "$P_SFC_OUTPUT_DIR"
P_SFC_OUTPUT_DIR="$(cd "$P_SFC_OUTPUT_DIR" && pwd)"
export INPUT_FILE="${INPUT_FILE:-$PROJECT_ROOT/results/particles/mpi/particle_000000000001.mpi}"
INPUT_FILE="$(realpath "$INPUT_FILE")"
[[ -r "$INPUT_FILE" ]] || { echo "Cannot read input: $INPUT_FILE" >&2; exit 1; }
"$PYTHON" -c 'import numpy, matplotlib'
export FIGURE_POWER="${FIGURE_POWER:-4}"
export FIGURE_RANKS="${FIGURE_RANKS:-${GPU_MAX_NP:-8}}"
[[ "$FIGURE_POWER" =~ ^[3-5]$ ]] || { echo "FIGURE_POWER must be 3, 4 or 5" >&2; exit 1; }
[[ "$FIGURE_RANKS" =~ ^[1-9][0-9]*$ ]] && ((FIGURE_RANKS <= ${GPU_MAX_NP:-8})) || {
    echo "FIGURE_RANKS must fit the GPU allocation" >&2; exit 1;
}
"$PYTHON" -m unittest discover -s "$PROJECT_ROOT/py_apps/tests" -v
cd "$PROJECT_ROOT"

cd "$SCRIPTS_DIR"
source ./load_modules_gpu.sh
sh ./compile.sh -DP_SFC_ENABLE_VALIDATION=ON -DBUILD_TESTING=ON -DP_SFC_COLLECT_METRICS=OFF "$@"

cd "$TEST_DIR"
bash ./call_tests_cpu.sh
mkdir -p "$P_SFC_OUTPUT_DIR/validation"
FIGURE_DIR="$(mktemp -d "$P_SFC_OUTPUT_DIR/validation/n${FIGURE_RANKS}_pp${FIGURE_POWER}_XXXXXX")"
export FIGURE_DIR
echo "[INFO] Validation figures: $FIGURE_DIR"
bash ./call_tests_gpu.sh

# Plot only after the GPU allocation has been released.
"$PYTHON" "$PROJECT_ROOT/py_apps/plot_gpu_validation.py" "$FIGURE_DIR" \
    --ranks "$FIGURE_RANKS" --particles "$((10 ** FIGURE_POWER))"

shopt -s nullglob
par_files=("$P_SFC_OUTPUT_DIR"/particle_file_*.par)
if ((${#par_files[@]} == 0)); then
    echo "[ERROR] No .par files generated" >&2
    exit 1
fi

echo "[INFO] Verifying ${#par_files[@]} particle files"
verification_failed=0
for par_file in "${par_files[@]}"; do
    if [[ ! "$(basename "$par_file")" =~ _n([0-9]+)_ ]]; then
        echo "[ERROR] Cannot determine rank count: $par_file" >&2
        verification_failed=1
        continue
    fi
    if ! "$PYTHON" "$PROJECT_ROOT/py_apps/verify_par_file.py" "$par_file" --key-partitions "${BASH_REMATCH[1]}"; then
        verification_failed=1
    fi
done

tree_files=("$P_SFC_OUTPUT_DIR"/tree_file_cpu_*.tree)
if ((${#tree_files[@]} == 0)); then
    echo "[ERROR] No CPU .tree files generated" >&2
    verification_failed=1
else
    echo "[INFO] Verifying ${#tree_files[@]} CPU tree files"
    for tree_file in "${tree_files[@]}"; do
        name="${tree_file##*/tree_file_cpu_}"
        if ! "$PYTHON" "$PROJECT_ROOT/py_apps/verify_tree_file.py" "$tree_file" --particles "$P_SFC_OUTPUT_DIR/particle_file_cpu_${name%.tree}.par" --input-pepc "$INPUT_FILE" --ncrit "${NCRIT:-1}" --max-depth "${MAXDEPTH:-15}"; then
            verification_failed=1
        fi
    done
fi

global_tree_files=("$P_SFC_OUTPUT_DIR"/tree_file_gpu_*.gtree)
if ((${#global_tree_files[@]} == 0)); then
    echo "[ERROR] No GPU .gtree files generated" >&2
    verification_failed=1
else
    echo "[INFO] Verifying ${#global_tree_files[@]} GPU global tree files"
    for tree_file in "${global_tree_files[@]}"; do
        name="${tree_file##*/tree_file_gpu_}"
        if ! "$PYTHON" "$PROJECT_ROOT/py_apps/verify_global_tree_file.py" "$tree_file" --particles "$P_SFC_OUTPUT_DIR/particle_file_gpu_${name%.gtree}.par" --input-pepc "$INPUT_FILE"; then
            verification_failed=1
        fi
    done
fi

exit "$verification_failed"
