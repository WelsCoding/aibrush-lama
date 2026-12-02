"""Paint without a window — and print an honest report of what it cost.

This is the same loop the window runs, with the events printed instead of drawn. It is the way to
test a backend, to benchmark two GGUFs against each other, and to make a sheet on a machine without
a display.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from .agent import Agent
from .llm.mock import MockModel
from .llm.server_manager import ServerManager
from .painting import Painting
from .settings import Settings


def make_agent(painting: Painting, settings: Settings, server: ServerManager | None = None,
               on_event=None) -> Agent:
    """The same wiring the window uses, so a headless run and a GUI run behave the same."""
    if settings.backend == 'mock':
        return Agent(painting, None, max_steps=settings.max_steps, temperature=settings.temperature,
                     max_tokens=settings.max_tokens, thinking=settings.thinking,
                     tool_mode=getattr(settings, 'tool_mode', 'auto'),
                     mock=MockModel(painting.width, painting.height), on_event=on_event)
    server = server or ServerManager()
    return Agent(painting, server.client(settings), max_steps=settings.max_steps,
                 temperature=settings.temperature, max_tokens=settings.max_tokens,
                 thinking=settings.thinking, tool_mode=getattr(settings, 'tool_mode', 'auto'),
                 on_event=on_event)


def run_once(settings: Settings, prompt: str = 'Paint the sheet.', out: str | None = None,
             quiet: bool = False) -> int:
    t0 = time.time()
    out_dir = Path(out or settings.project_dir or f'paintbench-{int(t0)}')
    painting = Painting(settings.canvas_width, settings.canvas_height, ground=tuple(settings.ground),
                        px_on_mm=settings.px_on_mm, project_dir=str(out_dir))
    if settings.reference:
        painting.set_reference(settings.reference, settings.reference_note)

    def on_event(kind, data):
        if quiet:
            return
        if kind in ('text', 'reasoning'):
            print(('  [thinking] ' if kind == 'reasoning' else '') + data.get('text', '').strip()
                  .replace('\n', ' ')[:300])
        elif kind == 'tool':
            print(f'  [tool] {data.get("name")} → {json.dumps(data.get("answer"), ensure_ascii=False)[:220]}')
        elif kind == 'steer':
            print(f'  [steer] {data.get("text")}')

    server = ServerManager(on_log=(lambda l: None if quiet else print('  [llama] ' + l[:200])))
    started_server = False
    if settings.backend != 'mock':
        report = server.start(settings)
        if not report.get('ok'):
            print('the backend did not start:', report.get('why'))
            return 2
        started_server = True
    try:
        agent = make_agent(painting, settings, server, on_event)
        print(f'painting {painting.width}×{painting.height} — "{prompt}" [{settings.backend}]')
        r = agent.run(prompt)
    finally:
        if started_server:
            server.stop()
    folder = painting.save_project(str(out_dir))
    png = str(Path(folder) / 'canvas.png')
    print(f'\nsteps {r.steps} · strokes {len(painting.strokes)} · '
          f'{r.seconds:.1f} s of painting, {time.time() - t0:.1f} s in all')
    print(f'layers: {", ".join(painting.canvas.layers) or "—"}')
    print(f'project: {folder}\ncanvas:  {png}')
    (Path(folder) / 'run.json').write_text(json.dumps(
        {'prompt': prompt, 'steps': r.steps, 'seconds': round(r.seconds, 2),
         'strokes': len(painting.strokes), 'tools': r.tool_calls, 'backend': settings.backend},
        indent=2), encoding='utf-8')
    return 0


def main(argv=None) -> int:
    settings = Settings.load()
    prompt = sys.argv[1] if len(sys.argv) > 1 else 'Paint the sheet.'
    return run_once(settings, prompt)
