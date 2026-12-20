#!/usr/bin/env bash
# Run one isolated PEPC demonstration using the frozen profiling executable.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
input="${1:-/p/scratch/pepcexa/chew1/particles_1e8}"
campaign="${2:?Pass the restart path and a results/metrics/run_XXXXXX directory}"
build="$(realpath "$campaign/.build")"
binary="$build/src/gpu_mpi_p_sfc_exe"
[[ -x "$binary" ]] && grep -qx 'P_SFC_COLLECT_METRICS:BOOL=ON' "$build/CMakeCache.txt" ||
    { echo "Expected a collect_metrics snapshot with GPU executable" >&2; exit 1; }
python="${PYTHON:-python3}"
"$python" -c 'import matplotlib'
info="$("$python" py_apps/pepc_depth.py --inspect "$input")"
IFS=$'\t' read -r count file <<< "$info"
ranks="${PEPC_RANKS:-16}"
depth="${MAXDEPTH:-20}"
ncrit="${NCRIT:-1}"
[[ "$ranks" =~ ^[1-9][0-9]*$ && "$depth" =~ ^[1-9][0-9]*$ && "$ncrit" =~ ^[1-9][0-9]*$ ]] &&
    ((depth <= 20)) || { echo "Invalid ranks, depth or ncrit" >&2; exit 1; }
if ((count > 100000000)) && [[ "${ALLOW_LARGE_PEPC:-0}" != 1 ]]; then
    echo "Large restart ($count particles). Check replicated tree memory before setting ALLOW_LARGE_PEPC=1." >&2
    exit 1
fi
mkdir -p results/pepc
out="$(mktemp -d "$root/results/pepc/run_XXXXXX")"
printf 'input=%s\nparticles=%s\nranks=%s\nncrit=%s\nmaxdepth=%s\nbinary=%s\n' \
    "$file" "$count" "$ranks" "$ncrit" "$depth" "$binary" | tee "$out/config.txt"
echo "Results: $out"
(
    source scripts/load_modules_gpu.sh
    export P_SFC_RUN_MODE=profiling P_SFC_OUTPUT_DIR="$out" OMP_NUM_THREADS=1
    # power >= 4 disables full debug dumps. The restart header supplies N.
    srun --partition="${GPU_PARTITION:-dc-gpu}" --account="${ACCOUNT:-pepcexa}" \
        --time="${GPU_TIME:-01:00:00}" --nodes="$(((ranks + 3) / 4))" --ntasks="$ranks" \
        --ntasks-per-node="$((ranks < 4 ? ranks : 4))" --gpus-per-task=1 --cpus-per-task=1 \
        --kill-on-bad-exit=1 "$binary" pepc_shape 4 67 strong table "$file" "$ncrit" "$depth"
) 2>&1 | tee "$out/run.log"
"$python" py_apps/pepc_depth.py --metrics "$out" --expected-particles "$count"
