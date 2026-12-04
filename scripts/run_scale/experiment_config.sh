#!/usr/bin/env bash
# Shared configuration only: existing benchmark/profiling launchers own execution.
POWER="${POWER:-8}"
REPEATS="${REPEATS:-5}"
SEED="${SEED:-67}"
MAXDEPTH="${MAXDEPTH:-15}"
DISTS="${DISTS:-box}"
MODES="${MODES:-strong weak}"
NP_LIST="${NP_LIST:-4 8 16 32}"
NCRITS="${NCRITS:-1}"
P_SFC_RUN_MODE="${P_SFC_RUN_MODE:-benchmark}"
read -r -a DIST_VALUES <<< "$DISTS"
read -r -a MODE_VALUES <<< "$MODES"
read -r -a NP_VALUES <<< "$NP_LIST"
read -r -a NCRIT_VALUES <<< "$NCRITS"
fail_experiment() { echo "[ERROR] $*" >&2; exit 1; }
[[ "$POWER" =~ ^[0-8]$ && "$REPEATS" =~ ^[1-9][0-9]*$ && "$SEED" =~ ^[0-9]+$ ]] || fail_experiment "Invalid POWER (0..8), REPEATS or SEED"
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
export POWER REPEATS SEED MAXDEPTH DISTS MODES NP_LIST NCRITS P_SFC_RUN_MODE

check_experiment_build() {
    local cache="$PROJECT_ROOT/build/CMakeCache.txt" expected=OFF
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
        cmp -s "$PROJECT_ROOT/build/CMakeCache.txt" "$destination/build_config.txt" || fail_experiment "Build changed: use a new campaign directory"
    else
        [[ -z "$(ls -A "$destination")" ]] || fail_experiment "Existing output has no campaign provenance: use a new directory"
        printf '%s\n' "$P_SFC_RUN_MODE" > "$destination/campaign_mode.txt"
        cp "$PROJECT_ROOT/build/CMakeCache.txt" "$destination/build_config.txt"
        git -C "$PROJECT_ROOT" rev-parse HEAD > "$destination/commit.txt"
        git -C "$PROJECT_ROOT" diff --binary > "$destination/source_changes.patch"
    fi
}
