#!/usr/bin/env bash
# Run one isolated PEPC demonstration using the frozen profiling executable.
# Pass --build as the second argument to compile a private snapshot instead.
set -euo pipefail
ulimit -c 0
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
input="${1:-/p/scratch/pepcexa/chew1/particles_1e8}"
campaign="${2:?Pass a restart and either a metrics campaign directory or --build}"
source "$root/scripts/python_env.sh"
info="$("$PYTHON" py_apps/pepc_depth.py --inspect "$input")"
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
destination="$root/results/pepc"
launch=()
if [[ "${PEPC_TRACE:-0}" == 1 ]]; then
    destination="${PEPC_TRACE_DIR:-/p/scratch/pepcexa/$USER/pepc_diagnostics}"
    GPU_TIME="${PEPC_TRACE_TIME:-00:05:00}"
fi
mkdir -p "$destination"
out="$(mktemp -d "$(realpath "$destination")/run_XXXXXX")"
if [[ "$campaign" == --build ]]; then
    build="$out/.build"
    (
        source scripts/load_modules_gpu.sh
        cmake -S "$root" -B "$build" -DCMAKE_BUILD_TYPE=Release \
            -DP_SFC_ENABLE_VALIDATION=OFF -DBUILD_TESTING=OFF \
            -DP_SFC_COLLECT_METRICS=ON -DP_SFC_PARTITION_AWARE=ON
        cmake --build "$build" --target gpu_mpi_p_sfc_exe
    ) 2>&1 | tee "$out/build.log"
else
    build="$(realpath "$campaign/.build")"
fi
binary="$build/src/gpu_mpi_p_sfc_exe"
[[ -x "$binary" ]] && grep -qx 'P_SFC_COLLECT_METRICS:BOOL=ON' "$build/CMakeCache.txt" ||
    { echo "Expected a collect_metrics snapshot with GPU executable" >&2; exit 1; }
printf 'input=%s\nparticles=%s\nranks=%s\nncrit=%s\nmaxdepth=%s\nbinary=%s\n' \
    "$file" "$count" "$ranks" "$ncrit" "$depth" "$binary" | tee "$out/config.txt"
echo "Results: $out"
(
    source scripts/load_modules_gpu.sh
    export P_SFC_RUN_MODE=profiling P_SFC_OUTPUT_DIR="$out" OMP_NUM_THREADS=1
    if [[ "${PEPC_TRACE:-0}" == 1 ]]; then
        mpicc -O2 -shared -fPIC scripts/diagnostics/pepc_trace.c -o "$out/trace.so"
        launch=(env "LD_PRELOAD=$out/trace.so${LD_PRELOAD:+:$LD_PRELOAD}")
        echo "Diagnostic only. Time limit: $GPU_TIME"
    fi
    # power >= 4 disables full debug dumps. The restart header supplies N.
    srun --partition="${GPU_PARTITION:-dc-gpu}" --account="${ACCOUNT:-pepcexa}" \
        --time="${GPU_TIME:-01:00:00}" --nodes="$(((ranks + 3) / 4))" --ntasks="$ranks" \
        --ntasks-per-node="$((ranks < 4 ? ranks : 4))" --gpus-per-task=1 --cpus-per-task=1 \
        --kill-on-bad-exit=1 "${launch[@]}" "$binary" pepc_shape 4 67 strong table "$file" "$ncrit" "$depth"
) 2>&1 | tee "$out/run.log"
"$PYTHON" py_apps/pepc_depth.py --metrics "$out" --expected-particles "$count"
