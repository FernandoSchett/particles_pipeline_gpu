#!/usr/bin/env bash
# Select a plotting interpreter on the login node and preserve its absolute
# path across module loads, directory changes and Slurm job steps.
select_plot_python() {
    local root candidate executable
    root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || return 1
    local -a candidates=()
    if [[ -n "${PYTHON:-}" ]]; then
        candidates+=("$PYTHON")
    else
        [[ -z "${VIRTUAL_ENV:-}" ]] || candidates+=("$VIRTUAL_ENV/bin/python")
        candidates+=("$HOME/gsp25_particle_sfc/bin/python" "$root/.venv/bin/python" python3)
    fi
    for candidate in "${candidates[@]}"; do
        command -v "$candidate" >/dev/null 2>&1 || continue
        if executable="$(MPLBACKEND=Agg "$candidate" -c 'import sys, numpy, matplotlib.pyplot; print(sys.executable)')" && [[ -x "$executable" ]]; then
            export PYTHON="$executable"
            echo "[INFO] Plotting Python: $PYTHON" >&2
            return 0
        fi
    done
    echo "[ERROR] Python with numpy and matplotlib required. Run: source $root/scripts/setup_py_env.sh" >&2
    echo "[ERROR] Check PYTHON if you selected an interpreter explicitly." >&2
    return 1
}
select_plot_python
