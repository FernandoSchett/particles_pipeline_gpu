#!/usr/bin/env bash
# Source this script to keep the environment active in the current shell.
setup_particle_python() {
    local root venv
    root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || return 1
    venv="$HOME/gsp25_particle_sfc"
    if [[ ! -x "$venv/bin/python" ]]; then
        python3 -m venv "$venv" || return 1
    fi
    "$venv/bin/python" -m pip install -r "$root/requirements.txt" || return 1
    source "$venv/bin/activate" || return 1
    export PYTHON="$venv/bin/python"
    source "$root/scripts/python_env.sh"
}
setup_particle_python
