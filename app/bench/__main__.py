"""`python -m bench` — start the window, or run a painting headlessly.

    python -m bench                       # the GUI
    python -m bench --headless --prompt "a harbour at dusk" --out /tmp/harbour
    python -m bench --mock                # the scripted painter, no GGUF needed
    python -m bench --benchmark runs.json # a benchmark over several prompts into one report
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from . import config
from .settings import Settings


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='paintbench', description='PaintBench — paint with a local LLM')
    ap.add_argument('--config', default='', help='the settings file (default paintbench.json in the repo)')
    ap.add_argument('--mock', action='store_true', help='use the scripted painter instead of llama.cpp')
    ap.add_argument('--headless', action='store_true', help='no window: paint, save, print the report')
    ap.add_argument('--prompt', default='', help='what to ask the painter')
    ap.add_argument('--reference', default='', help='a reference image')
    ap.add_argument('--out', default='', help='the project folder to write')
    ap.add_argument('--steps', type=int, default=0, help='max steps of this turn')
    ap.add_argument('--benchmark', default='', help='a JSON list of {name, prompt, reference, steps}')
    args = ap.parse_args(argv)

    if args.config:
        from pathlib import Path
        config.CONFIG_PATH = Path(args.config)
    settings = Settings.load()
    if args.mock:
        settings.backend = 'mock'
    if args.steps:
        settings.max_steps = args.steps
    if args.reference:
        settings.reference = args.reference

    if args.benchmark:
        from .benchmark import run_benchmark
        return run_benchmark(args.benchmark, settings, out_dir=args.out or None)
    if args.headless:
        from .headless import run_once
        return run_once(settings, prompt=args.prompt or 'Paint the sheet.', out=args.out or None)

    from PySide6.QtWidgets import QApplication
    from .ui.window import MainWindow
    app = QApplication(sys.argv[:1])
    app.setApplicationName('PaintBench')
    win = MainWindow(settings)
    win.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
