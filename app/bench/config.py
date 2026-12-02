"""Paths and small helpers shared by the app.

The engine is imported as a plain package from `engine/` — the app never vendors it.
"""
from __future__ import annotations

import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent          # …/app
REPO_DIR = APP_DIR.parent                                  # the repository root
ENGINE_DIR = REPO_DIR / 'engine'
PROJECTS_DIR = REPO_DIR / 'projects'
CONFIG_PATH = Path(os.environ.get('PAINTBENCH_CONFIG', REPO_DIR / 'paintbench.json'))


def engine_on_path() -> Path:
    """Put the engine package on sys.path once. Returns the engine directory."""
    import sys
    p = str(ENGINE_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)
    return ENGINE_DIR


def preset(name: str) -> str:
    """Absolute path of a brush preset ('flat', 'soft', …)."""
    if not name.endswith('.json'):
        name += '.json'
    return str(ENGINE_DIR / 'presets' / name)


PRESETS = ('flat', 'flat_narrow', 'round', 'soft', 'dry', 'liner', 'fan', 'ragged', 'palette_knife')
