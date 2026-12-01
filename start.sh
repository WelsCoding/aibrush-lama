#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR="$SCRIPT_DIR/.venv"

if [ ! -d "$VENV_DIR" ]; then
    echo "[aibrush-lama] Creating virtual environment..."
    if command -v uv >/dev/null 2>&1; then
        uv venv "$VENV_DIR"
        source "$VENV_DIR/bin/activate"
        uv pip install -r requirements.txt
    else
        echo "[aibrush-lama] 'uv' not found, falling back to python3 -m venv..."
        python3 -m venv "$VENV_DIR"
        source "$VENV_DIR/bin/activate"
        pip install -r requirements.txt
    fi
else
    source "$VENV_DIR/bin/activate"
fi

exec python main.py "$@"
