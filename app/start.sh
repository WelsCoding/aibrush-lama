#!/usr/bin/env bash
# PaintBench launcher.
#
#   ./start.sh                 start the window
#   ./start.sh --mock          the window, with the scripted painter (no model, no GPU)
#   ./start.sh --headless …    paint without a window (all of bench's flags pass through)
#
# The venv lives in app/.venv and is made with uv. If uv is not installed the script says how to get
# it and stops — it does not fall back to pip, because the brief asks for one way of doing it.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$HERE/.venv"
PY="$VENV/bin/python"

say() { printf '\033[1;34m[paintbench]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[paintbench]\033[0m %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- uv
if ! command -v uv >/dev/null 2>&1; then
  if [ -x "$HOME/.local/bin/uv" ]; then
    export PATH="$HOME/.local/bin:$PATH"
  else
    cat >&2 <<'MSG'
[paintbench] uv is not installed. It is the only tool this app needs to set itself up:

    curl -LsSf https://astral.sh/uv/install.sh | sh

then run this script again.
MSG
    exit 1
  fi
fi

# ---------------------------------------------------------------- venv
if [ ! -x "$PY" ]; then
  say "creating the venv in $VENV (first run only)"
  uv venv --python 3.11 "$VENV"
  say "installing the app, the painting engine's dependencies and Qt6"
  uv pip install --python "$PY" -r "$HERE/requirements.txt"
  uv pip install --python "$PY" -e "$HERE" --no-deps
else
  say "using the existing venv"
fi

# ---------------------------------------------------------------- Qt on a bare Linux
# Qt needs the GL/X stack; on a machine without a desktop session nothing has to be done, but a
# missing libGL on a server install is common enough to point at the package.
if ! "$PY" - <<'PY' >/dev/null 2>&1
import ctypes
ctypes.CDLL("libGL.so.1")
PY
then
  say "note: libGL is missing — on Debian/Ubuntu: sudo apt install libgl1 libegl1 libxkbcommon0 libdbus-1-3"
fi

# ---------------------------------------------------------------- go
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
export QT_AUTO_SCREEN_SCALE_FACTOR=1
# Nothing here uses the desktop portal; asking for it only produces two lines of DBus noise per start.
export QT_LOGGING_RULES="${QT_LOGGING_RULES:-qt.qpa.theme.gnome.debug=false}"

# A Qt crash leaves a signal number and nothing else. Keep the last run's stderr next to the venv so
# there is something to read after the window disappears — `faulthandler` in bench/__main__ writes a
# traceback of every thread into it.
LOG="$HERE/.venv/paintbench-last-run.log"
say "starting PaintBench (stderr goes to $LOG)"
exec 3>&2                      # keep the real stderr, or tee would write into its own pipe
exec 2> >(tee "$LOG" >&3)
exec "$PY" -m bench "$@"
