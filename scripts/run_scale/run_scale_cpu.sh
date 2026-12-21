#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
SCALE_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCALE_DIR/../.." && pwd)"
source "$PROJECT_ROOT/scripts/load_modules_cpu.sh"

if [[ -z "${NP_LIST:-}" ]]; then EXPERIMENT_DEVICE=cpu; fi
source "$SCALE_DIR/experiment_config.sh"
check_experiment_build
MAX_NP="$EXPERIMENT_MAX_NP"
CPU_PER_NODE="${CPU_PER_NODE:-128}"
export OMP_NUM_THREADS=1

[[ "$REPEATS" =~ ^[1-9][0-9]*$ && "$MAX_NP" =~ ^[1-9][0-9]*$ && "$CPU_PER_NODE" =~ ^[1-9][0-9]*$ ]] || {
    echo "Repetitions and resource counts must be positive integers." >&2; exit 1;
}
: "${SCALE_OUTPUT_DIR:?Run call_scale_cpu.sh or set SCALE_OUTPUT_DIR inside an allocation}"
prepare_experiment_directory "$SCALE_OUTPUT_DIR"
for DIST in "${DIST_VALUES[@]}"; do
    for mode in "${MODE_VALUES[@]}"; do
        power="$STRONG_POWER"
        if [[ "$mode" == weak ]]; then power="$WEAK_POWER"; fi
        folder_modes="$mode"
        if [[ "$STRONG_POWER" == "$WEAK_POWER" ]]; then folder_modes="$MODES"; fi
        BASE_OUTPUT="$SCALE_OUTPUT_DIR/cpu/${DIST}_pp${power}_seed${SEED}_depth${MAXDEPTH}"
        mkdir -p "$BASE_OUTPUT"
        printf 'device=cpu\ndistribution=%s\npower=%s\nseed=%s\nmaxdepth=%s\nrepeats=%s\nmax_ranks=%s\nranks_per_node=%s\njob_id=%s\n' \
            "$DIST" "$power" "$SEED" "$MAXDEPTH" "$REPEATS" "$MAX_NP" "$CPU_PER_NODE" "${SLURM_JOB_ID:-manual}" \
            > "$BASE_OUTPUT/config.txt"

        printf 'execution_mode=%s\nrank_list=%s\nmodes=%s\nncrits=%s\n' \
            "$P_SFC_RUN_MODE" "$NP_LIST" "$folder_modes" "$NCRITS" >> "$BASE_OUTPUT/config.txt"
        for ncrit in "${NCRIT_VALUES[@]}"; do
            export P_SFC_OUTPUT_DIR="$BASE_OUTPUT/ncrit${ncrit}"
            mkdir -p "$P_SFC_OUTPUT_DIR"
            [[ ! -e "$P_SFC_OUTPUT_DIR/results_${mode}.csv" ]] || fail_experiment "Samples already exist: use a new campaign directory"
            for np in "${NP_VALUES[@]}"; do
                nodes=$(( (np + CPU_PER_NODE - 1) / CPU_PER_NODE ))
                tasks_per_node=$(( np < CPU_PER_NODE ? np : CPU_PER_NODE ))
                for ((iteration=1; iteration<=REPEATS; ++iteration)); do
                    echo "[RUN][CPU] dist=$DIST mode=$mode power=$power ncrit=$ncrit np=$np nodes=$nodes repetition=$iteration/$REPEATS" \
                        | tee -a "$P_SFC_OUTPUT_DIR/run_${mode}.log"
                    P_SFC_REPETITION="$iteration" srun --nodes="$nodes" --ntasks="$np" --ntasks-per-node="$tasks_per_node" \
                        --cpus-per-task=1 \
                        "$EXPERIMENT_BUILD_DIR/src/p_sfc_exe" \
                        "$DIST" "$power" "$SEED" "$mode" table - "$ncrit" "$MAXDEPTH" \
                        2>&1 | tee -a "$P_SFC_OUTPUT_DIR/run_${mode}.log"
                done
            done
        done
    done
done
