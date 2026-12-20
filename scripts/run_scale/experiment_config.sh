#!/usr/bin/env bash
# Shared configuration only: existing benchmark/profiling launchers own execution.
EXPERIMENT_BUILD_DIR="${EXPERIMENT_BUILD_DIR:-$PROJECT_ROOT/build}"
export EXPERIMENT_BUILD_DIR
STRONG_POWER="${STRONG_POWER:-${POWER:-8}}"
WEAK_POWER="${WEAK_POWER:-${POWER:-7}}"
REPEATS="${REPEATS:-5}"
SEED="${SEED:-67}"
MAXDEPTH="${MAXDEPTH:-15}"
DISTS="${DISTS:-box triangle torus}"
P_SFC_RUN_MODE="${P_SFC_RUN_MODE:-benchmark}"
if [[ "$P_SFC_RUN_MODE" == profiling ]]; then
    MODES=strong
else
    MODES="${MODES:-strong weak}"
fi
export CPU_NP_LIST="${CPU_NP_LIST:-${NP_LIST:-4 8 16 32 64 128 256}}"
export GPU_NP_LIST="${GPU_NP_LIST:-${NP_LIST:-4 8 16 32 64}}"
# A batch worker receives one explicit NP_LIST from the parallel launcher.
case "${EXPERIMENT_DEVICE:-}" in
    cpu) NP_LIST="$CPU_NP_LIST" ;;
    gpu) NP_LIST="$GPU_NP_LIST" ;;
    *) NP_LIST="${NP_LIST:-$GPU_NP_LIST}" ;;
esac
NCRITS="${NCRITS:-1}"
PARALLEL="${PARALLEL:-1}"
[[ "$PARALLEL" == 0 || "$PARALLEL" == 1 ]] || { echo "PARALLEL must be 0 or 1" >&2; exit 1; }
read -r -a DIST_VALUES <<< "$DISTS"
read -r -a MODE_VALUES <<< "$MODES"
read -r -a NP_VALUES <<< "$NP_LIST"
read -r -a NCRIT_VALUES <<< "$NCRITS"
fail_experiment() { echo "[ERROR] $*" >&2; exit 1; }
[[ "$STRONG_POWER" =~ ^[0-8]$ && "$WEAK_POWER" =~ ^[0-8]$ && "$REPEATS" =~ ^[1-9][0-9]*$ && "$SEED" =~ ^[0-9]+$ ]] || fail_experiment "Invalid STRONG_POWER or WEAK_POWER (0..8), REPEATS or SEED"
[[ "$MAXDEPTH" =~ ^[1-9][0-9]*$ ]] && ((MAXDEPTH <= 20)) || fail_experiment "MAXDEPTH must be 1..20"
[[ "$P_SFC_RUN_MODE" == benchmark || "$P_SFC_RUN_MODE" == profiling ]] || fail_experiment "Invalid experiment mode"
for value in "${DIST_VALUES[@]}"; do
    [[ "$value" == box || "$value" == triangle || "$value" == torus ]] || fail_experiment "Invalid distribution: $value"
done
for value in "${MODE_VALUES[@]}"; do
    [[ "$value" == strong || "$value" == weak ]] || fail_experiment "Invalid scaling mode: $value"
done
EXPERIMENT_MAX_NP=0
for value in "${NP_VALUES[@]}"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] && ((value <= 2147483647)) || fail_experiment "Invalid rank count: $value"
    if ((value > EXPERIMENT_MAX_NP)); then EXPERIMENT_MAX_NP=$value; fi
done
for value in "${NCRIT_VALUES[@]}"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] && ((value <= 2147483647)) || fail_experiment "Invalid ncrit: $value"
done
for list in DIST_VALUES MODE_VALUES NP_VALUES NCRIT_VALUES; do
    declare -n entries="$list"
    ((${#entries[@]} > 0)) || fail_experiment "Empty experiment list: $list"
    unset -n entries
done
# Duplicate matrix entries would silently produce more than REPEATS samples.
for list in DISTS MODES NP_LIST NCRITS; do
    read -r -a values <<< "${!list}"
    declare -A seen_values=()
    for value in "${values[@]}"; do
        [[ ! ${seen_values[$value]+present} ]] || fail_experiment "Duplicate $list entry: $value"
        seen_values[$value]=1
    done
    unset seen_values
done
for list in CPU_NP_LIST GPU_NP_LIST; do
    if [[ -n "${!list:-}" ]]; then
        read -r -a values <<< "${!list}"
        ((${#values[@]} > 0)) || fail_experiment "Empty $list"
        declare -A seen_ranks=()
        for value in "${values[@]}"; do
            [[ "$value" =~ ^[1-9][0-9]*$ ]] && ((value <= 2147483647)) || fail_experiment "Invalid $list entry"
            [[ ! ${seen_ranks[$value]+present} ]] || fail_experiment "Duplicate $list entry"
            seen_ranks[$value]=1
        done
        unset seen_ranks
    fi
done
for device in CPU GPU; do
    list_name="${device}_NP_LIST"
    cap_name="${device}_MAX_NP"
    if [[ -n "${!cap_name:-}" ]]; then
        cap="${!cap_name}"
        [[ "$cap" =~ ^[1-9][0-9]*$ ]] && ((cap <= 2147483647)) || fail_experiment "Invalid $cap_name"
        read -r -a values <<< "${!list_name:-$NP_LIST}"
        for value in "${values[@]}"; do
            ((value <= cap)) || fail_experiment "$cap_name is smaller than the selected rank list"
        done
    fi
done
export STRONG_POWER WEAK_POWER REPEATS SEED MAXDEPTH DISTS MODES NP_LIST NCRITS P_SFC_RUN_MODE

check_experiment_build() {
    local cache="$EXPERIMENT_BUILD_DIR/CMakeCache.txt" expected=OFF
    [[ "$P_SFC_RUN_MODE" == profiling ]] && expected=ON
    [[ -r "$cache" ]] || fail_experiment "Build first: missing CMakeCache.txt"
    grep -qx "P_SFC_COLLECT_METRICS:BOOL=$expected" "$cache" || fail_experiment "Binary metrics flag does not match $P_SFC_RUN_MODE"
    for flag in P_SFC_ENABLE_VALIDATION BUILD_TESTING; do
        grep -qx "$flag:BOOL=OFF" "$cache" || fail_experiment "$flag must be OFF for experiments"
    done
    grep -qx 'P_SFC_PARTITION_AWARE:BOOL=ON' "$cache" || fail_experiment "Experiments require partition-aware GPU refinement"
    grep -qx 'CMAKE_BUILD_TYPE:STRING=Release' "$cache" || fail_experiment "Experiments require a Release build"
}

prepare_experiment_directory() {
    local destination="$1"
    mkdir -p "$destination"
    if [[ -e "$destination/campaign_mode.txt" ]]; then
        [[ "$(cat "$destination/campaign_mode.txt")" == "$P_SFC_RUN_MODE" ]] || fail_experiment "Cannot mix benchmark and profiling in $destination"
        cmp -s "$EXPERIMENT_BUILD_DIR/CMakeCache.txt" "$destination/build_config.txt" || fail_experiment "Build changed: use a new campaign directory"
    else
        [[ -z "$(ls -A "$destination")" ]] || fail_experiment "Existing output has no campaign provenance: use a new directory"
        printf '%s\n' "$P_SFC_RUN_MODE" > "$destination/campaign_mode.txt"
        cp "$EXPERIMENT_BUILD_DIR/CMakeCache.txt" "$destination/build_config.txt"
        # Compute nodes reuse the revision recorded before the binary snapshot.
        if [[ -n "${P_SFC_JOB_SCRIPT:-}" && "$EXPERIMENT_BUILD_DIR" == */.build ]]; then
            local campaign="${EXPERIMENT_BUILD_DIR%/.build}"
            [[ "$destination" == "$campaign"/jobs/* ]] || fail_experiment "Unexpected batch output directory"
            cp "$campaign/commit.txt" "$campaign/source_changes.patch" "$destination/"
        else
            git -C "$PROJECT_ROOT" rev-parse HEAD > "$destination/commit.txt"
            git -C "$PROJECT_ROOT" diff --binary > "$destination/source_changes.patch"
        fi
    fi
}

# Submit one independent allocation per configuration; repetitions stay together.
# Existing runners remain responsible for execution and CSV generation.
run_parallel_experiments() {
    local campaign="$1"; shift
    local limit="${MAX_CONCURRENT_JOBS:-4}"
    [[ "$limit" =~ ^[1-9][0-9]*$ ]] || fail_experiment "Invalid MAX_CONCURRENT_JOBS"
    check_experiment_build
    prepare_experiment_directory "$campaign"
    [[ ! -e "$campaign/jobs" ]] || fail_experiment "Parallel campaign already exists; use a new directory"
    # Queued jobs must not depend on build/, which the next campaign may replace.
    mkdir -p "$campaign/.build/src" "$campaign/slurm" "$campaign/jobs"
    cp "$EXPERIMENT_BUILD_DIR/CMakeCache.txt" "$campaign/.build/CMakeCache.txt"
    printf '#!/usr/bin/env bash\nset -euo pipefail\nexec bash "$P_SFC_JOB_SCRIPT"\n' > "$campaign/.build/run_job.sh"
    local device
    for device in "$@"; do
        local executable=p_sfc_exe
        [[ "$device" == gpu ]] && executable=gpu_mpi_p_sfc_exe
        cp "$EXPERIMENT_BUILD_DIR/src/$executable" "$campaign/.build/src/$executable"
    done
    "${PYTHON:-python3}" "$PROJECT_ROOT/scripts/run_scale/parallel_jobs.py" "$campaign" "$limit" "$@"
}
