#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
shopt -s nullglob

TEST_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$TEST_DIR/../.." && pwd)"
cd "$TEST_DIR"
export P_SFC_OUTPUT_DIR="${P_SFC_OUTPUT_DIR:-$PROJECT_ROOT/results/tests}"
INPUT_FILE="${INPUT_FILE:-$PROJECT_ROOT/results/particles/mpi/particle_000000000001.mpi}"
INPUT_FILE="$(realpath "$INPUT_FILE")"
[[ -r "$INPUT_FILE" ]] || { echo "Cannot read input: $INPUT_FILE" >&2; exit 1; }
mkdir -p "$P_SFC_OUTPUT_DIR"
P_SFC_OUTPUT_DIR="$(cd "$P_SFC_OUTPUT_DIR" && pwd)"
source ../load_modules_gpu.sh
source ../python_env.sh

export P_SFC_VERIFY_REPLICAS=1

DISTS=(pepc_shape)
SEEDS=(67)
PP="${PP:-3}"
MODE="${MODE:-strong}"
[[ "$PP" =~ ^[0-3]$ ]] || { echo "PP must be between 0 and 3 to write debug files" >&2; exit 1; }
NP_LIST=(1 2 4 8)
GPU_PER_NODE="${GPU_PER_NODE:-4}"
MAX_NP="${GPU_MAX_NP:-8}"

rm -f "$P_SFC_OUTPUT_DIR"/particle_file_gpu_*.par "$P_SFC_OUTPUT_DIR"/tree_file_gpu_*.gtree

for dist in "${DISTS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    for np in "${NP_LIST[@]}"; do
      ((np <= MAX_NP)) || continue
      nodes=$(( (np + GPU_PER_NODE - 1) / GPU_PER_NODE ))
      tasks_per_node=$(( np < GPU_PER_NODE ? np : GPU_PER_NODE ))

      echo "[RUN][GPU] dist=$dist pp=$PP seed=$seed mode=$MODE np=$np nodes=$nodes"
      srun \
        --nodes="$nodes" \
        --ntasks="$np" \
        --ntasks-per-node="$tasks_per_node" \
        --gpus-per-task=1 \
        "$PROJECT_ROOT/build/src/gpu_mpi_p_sfc_exe" "$dist" "$PP" "$seed" "$MODE" table "$INPUT_FILE" "${NCRIT:-1}" "${MAXDEPTH:-15}"

      generated=("$P_SFC_OUTPUT_DIR"/particle_file_gpu_n"${np}"_*.par)
      if ((${#generated[@]} != 1)); then
        echo "[ERROR] Expected one GPU .par file for np=$np, found ${#generated[@]}" >&2
        exit 1
      fi

      mv "${generated[0]}" \
        "$P_SFC_OUTPUT_DIR/particle_file_gpu_${dist}_seed${seed}_${MODE}_n${np}_pp${PP}.par"

      generated_trees=("$P_SFC_OUTPUT_DIR"/tree_file_gpu_n"${np}"_*.gtree)
      if ((${#generated_trees[@]} != 1)); then
        echo "[ERROR] Expected one GPU .gtree file for np=$np, found ${#generated_trees[@]}" >&2
        exit 1
      fi
      mv "${generated_trees[0]}" \
        "$P_SFC_OUTPUT_DIR/tree_file_gpu_${dist}_seed${seed}_${MODE}_n${np}_pp${PP}.gtree"

      # Compare both refinement protocols and a recursive reference on adversarial inputs.
      srun --nodes="$nodes" --ntasks="$np" --ntasks-per-node="$tasks_per_node" \
        --gpus-per-task=1 "$PROJECT_ROOT/build/src/p_sfc_gpu_refinement_tests"

      # One MPI job, with host/device copies of the SAME input on every rank.
      prefix_dir="$P_SFC_OUTPUT_DIR/prefix_validation/n${np}"
      mkdir -p "$prefix_dir"
      P_SFC_OUTPUT_DIR="$prefix_dir" srun \
        --nodes="$nodes" --ntasks="$np" --ntasks-per-node="$tasks_per_node" \
        --gpus-per-task=1 \
        "$PROJECT_ROOT/build/src/p_sfc_cpu_gpu_validation" \
        "$dist" "$PP" "$seed" "$MODE" table "$INPUT_FILE" "${NCRIT:-1}" "${MAXDEPTH:-15}"
      "$PYTHON" "$PROJECT_ROOT/py_apps/plot_prefix_histograms.py" "$prefix_dir"/prefix_*.csv
    done
  done
done

# Exercise small adversarial inputs with the real binary in the same allocation.
if [[ "${RUN_EDGE_CASES:-1}" == 1 ]]; then
    edge_np=$(( MAX_NP < 4 ? MAX_NP : 4 ))
    edge_nodes=$(( (edge_np + GPU_PER_NODE - 1) / GPU_PER_NODE ))
    edge_tasks=$(( edge_np < GPU_PER_NODE ? edge_np : GPU_PER_NODE ))
    "$PYTHON" "$PROJECT_ROOT/py_apps/run_tree_correctness.py" \
        --device gpu --executable "$PROJECT_ROOT/build/src/gpu_mpi_p_sfc_exe" \
        --ncrit "${NCRIT:-1}" --maxdepth "${MAXDEPTH:-15}" \
        --ranks "$edge_np" --launcher srun --rank-flag=-n \
        --launcher-arg="--nodes=$edge_nodes" --launcher-arg="--ntasks-per-node=$edge_tasks" \
        --launcher-arg=--gpus-per-task=1 \
        --output-dir "$P_SFC_OUTPUT_DIR/edge_cases"
fi

# Use the joint host/device validator on synthetic inputs, independently of PEPC dumps.
if [[ -n "${FIGURE_DIR:-}" ]]; then
    nodes=$(( (FIGURE_RANKS + GPU_PER_NODE - 1) / GPU_PER_NODE ))
    tasks_per_node=$(( FIGURE_RANKS < GPU_PER_NODE ? FIGURE_RANKS : GPU_PER_NODE ))
    for dist in box triangle torus; do
        mkdir -p "$FIGURE_DIR/$dist"
        echo "[VALIDATION] $dist ranks=$FIGURE_RANKS power=$FIGURE_POWER seed=67"
        P_SFC_OUTPUT_DIR="$FIGURE_DIR/$dist" P_SFC_EXPORT_OWNERSHIP=1 \
            srun --nodes="$nodes" --ntasks="$FIGURE_RANKS" --ntasks-per-node="$tasks_per_node" \
            --gpus-per-task=1 "$PROJECT_ROOT/build/src/p_sfc_cpu_gpu_validation" \
            "$dist" "$FIGURE_POWER" 67 strong table - "${NCRIT:-1}" "${MAXDEPTH:-15}"
    done
fi
