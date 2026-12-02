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

import os

from . import config
from .settings import Settings


def doctor(settings: Settings) -> int:
    """Everything that has to be true before the window can paint — checked without opening it."""
    from .llm import gguf as gguf_mod
    problems = 0
    print(f'settings file: {config.CONFIG_PATH}')
    for label, value in (('llama.cpp build/bin', settings.llama_dir), ('model', settings.model),
                         ('mmproj', settings.mmproj), ('draft model', settings.draft_model)):
        if not value:
            mark = '·' if label != 'model' or settings.backend == 'mock' else '!'
            print(f'  {mark} {label}: not set')
            problems += label in ('model',) and settings.backend != 'mock'
            continue
        exists = os.path.exists(value)
        print(f'  {"✓" if exists else "!"} {label}: {value}')
        problems += not exists
    if settings.llama_dir:
        for name, path in sorted(gguf_mod.find_binaries(settings.llama_dir).items()):
            print(f'  {"✓" if path else "!"} {name}')
            problems += not path and name == 'llama-server'
    if settings.model and os.path.exists(settings.model):
        try:
            facts = gguf_mod.read_gguf(settings.model)
            d = facts.as_dict()
            print(f'  ✓ GGUF: {d["arch"]} · {d["layers"]} layers · {d["file_type"]} · {d["size_gb"]} GB · '
                  f'ctx {d["ctx_train"]} · experts {d["experts"] or "none"} · '
                  f'vision {"yes" if d["vision"] else "needs an mmproj"}')
            plan = gguf_mod.plan_launch(facts, settings.llama_dir, settings.mmproj or None,
                                        budget_vram_gb=settings.vram_gb, budget_ram_gb=settings.ram_gb,
                                        host=settings.host, port=settings.port, parallel=settings.parallel,
                                        api_key=settings.api_key, draft_model=settings.draft_model or None,
                                        ctx=settings.ctx or None, extra=settings.extra_args)
            print('  · the command it would run:')
            print('    ' + ' '.join(plan['argv']))
        except Exception as e:
            print(f'  ! cannot read the GGUF: {e}')
            problems += 1
    problems += _check_the_port(settings)
    problems += _check_the_server(settings)
    try:
        import PySide6                                        # noqa: F401
        print('  ✓ PySide6')
    except ImportError:
        print('  ! PySide6 is missing — the window cannot open (start.sh installs it)')
        problems += 1
    print('backend:', settings.backend)
    return 0 if problems == 0 else 1


def _check_the_port(settings: Settings) -> int:
    """Is anything already holding the port this app would use?"""
    from .llm.server_manager import port_is_free, port_pid, next_free_port
    if port_is_free(settings.host, settings.port):
        print(f'  ✓ port {settings.port} is free for llama-server')
        return 0
    holder = port_pid(settings.port)
    free = next_free_port(settings.host, settings.port)
    print(f'  ! port {settings.port} is already in use' + (f' by pid {holder}' if holder else ''))
    print(f'    the app will refuse to start its own server there — stop that process, or set '
          f'`--set port={free}`')
    return 1


def _check_the_server(settings: Settings) -> int:
    """Ask a running llama-server to call one trivial tool. The only honest test of tool support.

    It is also the only way to see, before a painting is started, the failure that Qwen3.5/3.6/3.8
    show: the server accepts `tools`, calls none, and answers with prose forever.
    """
    from .llm.server import LlamaServer

    client = LlamaServer(settings.base_url, settings.api_key, reuse_prompt=settings.cache_prompt)
    if not client.alive():
        print(f'  · llama-server is not running at {settings.base_url} — start the app, or '
              f'`{os.path.join(settings.llama_dir, "llama-server")} …` yourself, then run --doctor again')
        return 0
    print(f'  ✓ llama-server answers at {settings.base_url}')
    probe = [{'type': 'function', 'function': {
        'name': 'report', 'description': 'Report a colour as [r, g, b].',
        'parameters': {'type': 'object', 'properties': {
            'color': {'type': 'array', 'items': {'type': 'integer'}}}, 'required': ['color']}}}]
    try:
        got = client.complete([{'role': 'system', 'content': 'Call the tool. Answer with a call only.'},
                               {'role': 'user', 'content': 'Call report with color [10, 20, 30].'}],
                              tools=probe, tool_choice='required', max_tokens=200,
                              thinking=False, mode='native')
    except Exception as e:
        print(f'  ! the tool probe failed: {e}')
        return 1
    if got.tool_calls:
        print(f'  ✓ the model calls a tool when asked ({got.tool_calls[0]["name"]})')
        return 0
    print('  ! the model answered without calling the tool:')
    print('      ' + (got.text or '(nothing)').strip().replace('\n', ' ')[:240])
    print('    that is exactly the failure this app works around: Settings → The painter → '
          '"Tools are offered as: written catalogue" (the default) asks for one JSON call per '
          'answer in the prompt instead. If even that fails, the model or the build is the cause — '
          'see app/README.md, "When the painter only talks".')
    return 0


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
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                    help='write a setting before starting, e.g. --set llama_dir=/home/me/llama.cpp/build/bin '
                         '(repeatable; saved to the settings file)')
    ap.add_argument('--print-config', action='store_true', help='show the settings file and exit')
    ap.add_argument('--tool-mode', default='', choices=['auto', 'native', 'prompt'],
                    help='how the model is told about the tools (default: auto)')
    ap.add_argument('--doctor', action='store_true',
                    help='check the settings, the binaries, the model file — and, if the server is up, '
                         'whether it will actually call a tool — then exit')
    args = ap.parse_args(argv)

    if args.config:
        from pathlib import Path
        config.CONFIG_PATH = Path(args.config)
    settings = Settings.load()
    if args.set:
        problems = Settings.set_many(settings, args.set)
        for problem in problems:
            print(f'  ! {problem}', file=sys.stderr)
        settings.save()
        print(f'settings written to {config.CONFIG_PATH}')
    if args.tool_mode:
        settings.tool_mode = args.tool_mode
    if args.mock:
        settings.backend = 'mock'
    if args.steps:
        settings.max_steps = args.steps
    if args.reference:
        settings.reference = args.reference
    if args.print_config:
        print(json.dumps(settings.as_dict(), indent=2, ensure_ascii=False))
        return 0
    if args.doctor:
        return doctor(settings)

    if args.benchmark:
        from .benchmark import run_benchmark
        return run_benchmark(args.benchmark, settings, out_dir=args.out or None)
    if args.headless:
        from .headless import run_once
        return run_once(settings, prompt=args.prompt or 'Paint the sheet.', out=args.out or None)

    # A hard crash in Qt leaves nothing behind but a signal number. `faulthandler` turns it into a
    # Python traceback of every thread on stderr — the difference between "segfault" and a fix.
    import faulthandler
    faulthandler.enable()

    from PySide6.QtWidgets import QApplication
    from .ui.window import MainWindow
    app = QApplication(sys.argv[:1])
    app.setApplicationName('PaintBench')
    win = MainWindow(settings)
    win.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
