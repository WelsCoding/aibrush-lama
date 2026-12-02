"""A benchmark: the same prompts through whichever GGUF sits in Settings, one report for all.

Each run keeps its project folder, so a run can be opened, continued or judged by eye; the report
holds the numbers a benchmark is worth having: did the model finish, how many strokes, how long,
did it use the tools in a sane proportion (masses before accents, no confetti), how much of the sheet
is still bare ground.

The judgement of the sheet by eye is deliberately not automated: the report says what was done, the
picture says whether it is any good.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .headless import make_agent
from .llm.server_manager import ServerManager
from .painting import Painting
from .settings import Settings


def _bare_share(painting: Painting) -> float:
    """How much of the sheet is still the bare ground — a cheap "did it cover the canvas" measure."""
    pic = painting.picture().astype(np.int16)
    ground = np.array(painting.canvas.ground_srgb, dtype=np.int16)
    near = (np.abs(pic - ground).max(axis=2) <= 3)
    return round(float(near.mean()), 3)


def run_one(settings: Settings, name: str, prompt: str, out_dir: Path, steps: int = 0,
            reference: str = '') -> dict:
    t0 = time.time()
    folder = out_dir / name
    painting = Painting(settings.canvas_width, settings.canvas_height, ground=tuple(settings.ground),
                        px_on_mm=settings.px_on_mm, project_dir=str(folder))
    if reference:
        painting.set_reference(reference, settings.reference_note)
    if steps:
        settings = Settings(**{**settings.__dict__, 'max_steps': steps})
    server = ServerManager(on_log=lambda l: None)
    started = False
    if settings.backend != 'mock':
        got = server.start(settings)
        if not got.get('ok'):
            return {'name': name, 'ok': False, 'why': got.get('why')}
        started = True
    try:
        agent = make_agent(painting, settings, server)
        report = agent.run(prompt)
    finally:
        if started:
            server.stop()
    painting.save_project(str(folder))
    tools = report.tool_calls
    made = {'stroke': tools.count('stroke') + tools.count('wash'), 'look': tools.count('look'),
            'reference': tools.count('look_reference') + tools.count('describe_reference') +
                         tools.count('sample_reference'), 'undo': tools.count('undo'),
            'dry': tools.count('dry')}
    return {'name': name, 'ok': True, 'prompt': prompt, 'steps': report.steps,
            'seconds': round(report.seconds, 1), 'wall': round(time.time() - t0, 1),
            'strokes': len(painting.strokes), 'layers': list(painting.canvas.layers),
            'tool_mix': made, 'bare_ground': _bare_share(painting),
            'mean_L': painting.measure()['L'], 'project': str(folder),
            'finished': bool(made['stroke']) and report.steps > 0}


def run_benchmark(path: str, settings: Settings, out_dir: str | None = None) -> int:
    tasks = json.loads(Path(path).read_text(encoding='utf-8'))
    stamp = time.strftime('%Y%m%d-%H%M%S')
    root = Path(out_dir or f'paintbench-benchmark-{stamp}')
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in tasks:
        row = run_one(settings, task.get('name') or f'task-{len(rows) + 1}', task.get('prompt', ''),
                      root, steps=int(task.get('steps', 0) or 0), reference=task.get('reference', ''))
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
    report = {'when': stamp, 'model': settings.model, 'backend': settings.backend,
              'settings': {'temperature': settings.temperature, 'max_steps': settings.max_steps,
                           'canvas': [settings.canvas_width, settings.canvas_height]},
              'runs': rows}
    (root / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    _write_markdown(root / 'report.md', report)
    print(f'\nreport: {root / "report.md"}')
    return 0


def _write_markdown(path: Path, report: dict) -> None:
    lines = [f'# PaintBench report — {report["when"]}', '',
             f'model: `{report["model"] or "mock"}` · backend: {report["backend"]} · '
             f'canvas {report["settings"]["canvas"][0]}×{report["settings"]["canvas"][1]}', '',
             '| run | steps | strokes | layers | bare ground | mean L | seconds | finished | project |',
             '|---|---|---|---|---|---|---|---|---|']
    for r in report['runs']:
        if not r.get('ok'):
            lines.append(f'| {r["name"]} | — | — | — | — | — | — | failed: {r.get("why", "")} | — |')
            continue
        lines.append(f'| {r["name"]} | {r["steps"]} | {r["strokes"]} | {len(r["layers"])} | '
                     f'{r["bare_ground"]:.2f} | {r["mean_L"]} | {r["seconds"]} | '
                     f'{"yes" if r["finished"] else "no"} | `{r["project"]}` |')
    lines += ['', '`bare ground` — the share of the sheet still the ground colour: a low number means the '
                  'model actually covered the canvas; `strokes` against `seconds` is the price of the sheet.',
              '', 'Judge the sheets by eye: open `canvas.png` in each project folder.']
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
