#!/usr/bin/env bash
# @file generate_mlp_layout.sh
#
# @brief Create the venv if needed and launch the MLP layout generator GUI.
#
# @date December, 2025
# @author Gino Francesco Bogo
# @copyright Copyright (c) 2025 Gino Francesco Bogo. MIT License.
# @version 1.0.0

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR="./venv"

if [[ -f "$VENV_DIR/bin/activate" ]]; then
    source "$VENV_DIR/bin/activate"
else
    python3 -m venv "$VENV_DIR"
    source "$VENV_DIR/bin/activate"
fi

# Upgrade pip silently if outdated (never crash or print)
if pip list --outdated 2>/dev/null | grep -qi "^pip "; then
    pip install --upgrade pip >/dev/null 2>&1 || true
fi

PIP_LIST="$(pip list 2>/dev/null)" || true
if echo "$PIP_LIST" | grep -qi "^flet "; then
    :
else
    pip install flet 2>/dev/null || true
fi

if [[ $# -gt 0 ]]; then
    exec ./generate_mlp_layout.py "$@"
else
    nohup ./generate_mlp_layout.py > generate_mlp_layout.log 2>&1 &
    disown
fi

# -----------------------------------------------------------------------------
# End of File
