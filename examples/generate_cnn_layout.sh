#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR="./venv"

if [[ -x "$VENV_DIR/bin/activate" ]]; then
    source "$VENV_DIR/bin/activate"
else
    python3 -m venv "$VENV_DIR"
    source "$VENV_DIR/bin/activate"
fi

PIP_LIST="$(pip list 2>/dev/null)"
if echo "$PIP_LIST" | grep -qi "^flet "; then
    echo "flet is already installed; skipping pip install."
else
    pip install flet
fi

nohup ./generate_cnn_layout.py > generate_cnn_layout.log 2>&1 &
disown
