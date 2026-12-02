"""The tools a model is given, in JSON.

Design notes — these are the "painting tools by an LLM, for LLMs" part of the brief:

* every tool takes plain numbers in px of the canvas, so the model never has to know the engine;
* nothing returns pixels. `look` returns a *picture to the eye* (the UI shows it to the model as an
  image), `describe_reference`/`sample_reference` return words and numbers. There is no tool that
  returns raw reference pixels, so "trace the reference" is not expressible in the tool language;
* the tools are coarse on purpose: six brushes and four loads cover most of what a model can be
  expected to decide, and a stroke is a decision (place, direction, tone, brush, load), not a
  correction of individual pixels;
* `plan` and `check` let a model think in words before and after painting — with weaker models the
  plan is what keeps the sheet from turning into confetti.

Each tool: `spec()` → JSON schema for the chat template, `run(painting, **args)` → JSON-able answer.
"""
from __future__ import annotations

import json
from typing import Any, Callable

from .. import painting as painting_mod


# ------------------------------------------------------------------------------ helpers

def _rgb(value) -> tuple:
    """Accept [r, g, b], '#rrggbb' or a named tone; return an (r, g, b) tuple."""
    if isinstance(value, str):
        v = value.strip()
        if v.startswith('#') and len(v) == 7:
            return tuple(int(v[i:i + 2], 16) for i in (1, 3, 5))
        named = NAMED.get(v.lower())
        if named:
            return named
        raise ValueError(f'colour {value!r}: give [r, g, b] 0–255 or #rrggbb, or one of '
                         f'{", ".join(sorted(NAMED))}')
    if isinstance(value, (list, tuple)) and len(value) == 3:
        return tuple(max(0, min(255, int(round(float(c))))) for c in value)
    raise ValueError('colour: [r, g, b] 0–255 or #rrggbb')


NAMED = {
    'ivory': (240, 235, 220), 'ochre': (198, 152, 78), 'umber': (94, 66, 48), 'sienna': (150, 82, 46),
    'sky': (128, 168, 205), 'ultramarine': (42, 58, 130), 'verdigris': (86, 140, 124), 'olive': (104, 108, 62),
    'crimson': (150, 40, 46), 'charcoal': (46, 44, 46), 'lead_white': (246, 246, 240), 'ground': (150, 141, 126),
}


def _colour_or_name(p, value):
    """A named mix of the palette (`palette`) is passed through; a colour is parsed."""
    if isinstance(value, str):
        name = value.strip()
        if name in getattr(p.canvas, '_mixes', {}):
            return name
    return _rgb(value)


def _points(points) -> list:
    """[[x, y], …] — a list of points; a single [x, y] is accepted as a jab."""
    if not points:
        raise ValueError('points: a list [[x, y], …] with at least one point')
    if len(points) == 2 and all(isinstance(v, (int, float)) for v in points):
        points = [points]
    return [[float(p[0]), float(p[1])] for p in points]


# ------------------------------------------------------------------------------ the tools

class Tool:
    name = ''
    summary = ''
    schema: dict = {}

    def spec(self) -> dict:
        return {'type': 'function', 'function': {
            'name': self.name, 'description': self.summary,
            'parameters': self.schema or {'type': 'object', 'properties': {}}}}

    def run(self, p: 'painting_mod.Painting', **kwargs) -> dict:      # pragma: no cover - overridden
        raise NotImplementedError


class Stroke(Tool):
    name = 'stroke'
    summary = ('Lay one stroke. Give the path as 2–6 control points in px (x, y), the colour, the brush '
               'and the load. The paint follows the hand: a straight line between two points, a curve '
               'through more. `end` decides how the stroke begins and ends: "stop" (pressed, lifted in '
               'place), "lift" (slowly lifted), "lift_off" (broken off), "swiping" (taken aside).')
    schema = {'type': 'object', 'properties': {
        'points': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'number'}},
                   'description': '[[x, y], …] in px of the canvas, 2–6 points'},
        'color': {'oneOf': [{'type': 'array', 'items': {'type': 'integer'}, 'minItems': 3, 'maxItems': 3},
                            {'type': 'string'}],
                  'description': '[r, g, b] 0–255, or the name of a mix from `palette`'},
        'brush': {'type': 'string', 'enum': list(painting_mod.BRUSHES)},
        'width': {'type': 'number', 'description': 'width of the brush in px; omit for the default of the brush'},
        'load': {'type': 'string', 'enum': list(painting_mod.LOADS)},
        'layer': {'type': 'string', 'description': 'a layer of its own, e.g. "sky", "foliage". New layers are created by naming them.'},
        'end': {'type': 'string', 'enum': ['stop', 'lift', 'lift_off', 'swiping']},
        'pressure': {'type': 'number', 'description': '0.2–1.0, how hard the hand presses'},
        'dry_after': {'type': 'boolean', 'description': 'dry the layer after this stroke (pastose, or the next layer over it)'},
    }, 'required': ['points', 'color']}

    def run(self, p, points=None, color=None, brush='flat', width=None, load='normal', layer='base',
            end='stop', pressure=0.7, dry_after=False) -> dict:
        paint = _colour_or_name(p, color)
        return p.lay(_points(points), paint, brush=brush, width=width, layer=layer, load=load,
                     end=end, pressure=pressure, dry_after=dry_after)


class Wash(Tool):
    name = 'wash'
    summary = ('Fill a rectangle with a set of parallel strokes — the quick way to block in a mass. '
               'Give the region, the colour, the direction in degrees (0 = left→right, 90 = top→bottom), '
               'the distance between the strokes in px and how ragged the ends are.')
    schema = {'type': 'object', 'properties': {
        'region': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 4, 'maxItems': 4,
                   'description': '[x0, y0, x1, y1] in px'},
        'color': {'type': 'array', 'items': {'type': 'integer'}, 'minItems': 3, 'maxItems': 3},
        'angle': {'type': 'number', 'description': '0–180 degrees'},
        'spacing': {'type': 'number', 'description': 'px between the axes of the strokes; ~0.6 of the brush width is dense'},
        'brush': {'type': 'string', 'enum': list(painting_mod.BRUSHES)},
        'width': {'type': 'number'},
        'load': {'type': 'string', 'enum': list(painting_mod.LOADS)},
        'layer': {'type': 'string'},
        'ragged': {'type': 'number', 'description': '0–1: how much the ends wander'},
    }, 'required': ['region', 'color']}

    def run(self, p, region=None, color=None, angle=0.0, spacing=30.0, brush='flat', width=None,
            load='normal', layer='base', ragged=0.25) -> dict:
        import math
        x0, y0, x1, y1 = [float(v) for v in region]
        rgb = _rgb(color)
        b = p.brush(brush, width)
        w = float(b.width)
        sp = max(4.0, float(spacing))
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        diag = math.hypot(x1 - x0, y1 - y0)
        a = math.radians(float(angle))
        dx, dy = math.cos(a), math.sin(a)
        nx, ny = -dy, dx
        n = max(1, int(diag / sp))
        laid = 0
        for k in range(-n // 2, n // 2 + 1):
            off = k * sp
            px, py = cx + nx * off, cy + ny * off
            if not (min(x0, x1) - w <= px <= max(x0, x1) + w and min(y0, y1) - w <= py <= max(y0, y1) + w):
                continue
            half = diag / 2.0
            jitter = (float(ragged) * sp * ((k * 37) % 11 - 5) / 5.0)
            pts = [[px - dx * (half + jitter), py - dy * (half + jitter)],
                   [px + dx * (half - jitter), py + dy * (half - jitter)]]
            r = p.lay(pts, rgb, brush=brush, width=w, layer=layer, load=load, end='lift_off',
                      seed=1000 + k + laid)
            laid += 1
        return {'ok': True, 'strokes': laid, 'layer': layer,
                'words': f'{laid} strokes of {brush} {w:g} px into {layer}'}


class Look(Tool):
    name = 'look'
    summary = ('Look at your own canvas (or a region of it) as a picture. Use it every few strokes: '
               'the canvas is the only judge of what came out. Optional `region` [x0, y0, x1, y1], '
               '`scale` 0.25–4.')
    schema = {'type': 'object', 'properties': {
        'region': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 4, 'maxItems': 4},
        'scale': {'type': 'number'},
    }}

    def run(self, p, region=None, scale=1.0) -> dict:
        # the picture itself is attached by the caller (see `runner`), here it is only metadata
        pic = p.look(region, scale=float(scale))
        return {'ok': True, 'picture': pic, 'size': list(pic.shape[1::-1]),
                'words': f'your canvas, {pic.shape[1]}×{pic.shape[0]} px' + ('' if region is None else f' of {list(region)}')}


class LookReference(Tool):
    name = 'look_reference'
    summary = ('Look at the reference image as a picture. You may look at it now and then; you may not '
               'copy it. After looking, say in a sentence what you are going to paint, and paint that.')
    schema = {'type': 'object', 'properties': {
        'region': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 4, 'maxItems': 4},
        'scale': {'type': 'number'},
    }}

    def run(self, p, region=None, scale=1.0) -> dict:
        import numpy as np
        from PIL import Image
        ref = p.reference
        if ref is None:
            return {'ok': False, 'why': 'no reference image is attached; paint from the prompt alone'}
        pic = ref
        if region is not None:
            h, w = ref.shape[:2]
            x0, y0, x1, y1 = [int(round(v)) for v in region]
            pic = ref[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
        if float(scale) != 1.0 and pic.size:
            hh, ww = pic.shape[:2]
            pic = np.asarray(Image.fromarray(pic).resize((max(1, int(ww * scale)), max(1, int(hh * scale))),
                                                        Image.LANCZOS))
        return {'ok': True, 'picture': pic, 'size': list(pic.shape[1::-1]),
                'words': 'the reference. Remember: this is not a picture to trace — decide what it shows '
                         'and paint that from your knowledge.'}


class DescribeReference(Tool):
    name = 'describe_reference'
    summary = ('A written description of the reference: aspect, a 4×4 grid of tones L 0–100, the main '
               'colours. Use it to plan. It contains no pixels.')
    schema = {'type': 'object', 'properties': {}}

    def run(self, p) -> dict:
        return p.reference_report()


class SampleReference(Tool):
    name = 'sample_reference'
    summary = ('Ask about one place of the reference in words: its tone L, how uneven it is, whether an '
               'edge runs through it, the direction of the change. No pixels.')
    schema = {'type': 'object', 'properties': {
        'region': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 4, 'maxItems': 4},
    }, 'required': ['region']}

    def run(self, p, region=None) -> dict:
        return p.sample_region(region)


class MeasureCanvas(Tool):
    name = 'measure_canvas'
    summary = 'The mean tone of the canvas or of a region: L 0–100, chroma, hue, hex.'
    schema = {'type': 'object', 'properties': {
        'region': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 4, 'maxItems': 4},
    }}

    def run(self, p, region=None) -> dict:
        return p.measure(region)


class Dry(Tool):
    name = 'dry'
    summary = ('Dry the paint. Wet paint mixes with the next stroke and drags; dry paint stays and is '
               'painted over. Dry a layer, or everything before starting a new layer.')
    schema = {'type': 'object', 'properties': {'layer': {'type': 'string'}}}

    def run(self, p, layer=None) -> dict:
        return p.dry(layer)


class NewLayer(Tool):
    name = 'new_layer'
    summary = ('Start a new layer and paint the next strokes into it (pass `layer` to `stroke`). '
               'Layers stack in the order they are made: the background first, the accents last.')
    schema = {'type': 'object', 'properties': {'name': {'type': 'string'}}, 'required': ['name']}

    def run(self, p, name='layer') -> dict:
        return {'ok': True, 'layer': name,
                'words': f'layer {name!r} will be started by the first stroke that names it'}


class Palette(Tool):
    name = 'palette'
    summary = ('Mix a colour and give it a name, then use the name in strokes as `color` — one mix used '
               'over many strokes is what makes a sheet hold together.')
    schema = {'type': 'object', 'properties': {
        'name': {'type': 'string'},
        'color': {'type': 'array', 'items': {'type': 'integer'}, 'minItems': 3, 'maxItems': 3},
        'kind': {'type': 'string', 'enum': ['opaque', 'semi_opaque', 'transparent', 'glazing']},
    }, 'required': ['name', 'color']}

    def run(self, p, name='mix', color=None, kind='opaque') -> dict:
        rgb = _rgb(color)
        p.canvas.palette({str(name): rgb})
        return {'ok': True, 'name': name, 'rgb': list(rgb),
                'words': f'the mix {name!r} = {rgb}; use color="{name}" in strokes'}


class Undo(Tool):
    name = 'undo'
    summary = 'Undo the last N strokes (and anything else laid since).'
    schema = {'type': 'object', 'properties': {'count': {'type': 'integer'}}}

    def run(self, p, count=1) -> dict:
        return p.undo(int(count))


class SaveProject(Tool):
    name = 'save_project'
    summary = 'Save the whole project (canvas, journal, project.json) so the painting can be continued later.'
    schema = {'type': 'object', 'properties': {'folder': {'type': 'string'}}}

    def run(self, p, folder=None) -> dict:
        path = p.save_project(folder)
        return {'ok': True, 'folder': path}


class Plan(Tool):
    name = 'plan'
    summary = ('Write your plan down before painting: what is primary, what is secondary, the order of '
               'work, which brush for which part, where paint is thick and where thin, where an edge is '
               'hard. For you this is memory: after many strokes only what you wrote is still yours.')
    schema = {'type': 'object', 'properties': {'text': {'type': 'string'}}, 'required': ['text']}

    def run(self, p, text='') -> dict:
        p.canvas.note({'plan': str(text)}, stage=p.canvas._stage or 1)
        p.plan = str(text)
        return {'ok': True, 'words': 'plan noted; now paint it'}


class Critique(Tool):
    name = 'critique'
    summary = ('After looking at your canvas, say what is weak and what you will change. This is how you '
               'stop before the sheet is merely finished.')
    schema = {'type': 'object', 'properties': {'text': {'type': 'string'}}, 'required': ['text']}

    def run(self, p, text='') -> dict:
        p.canvas.note({'critique': str(text)}, stage=p.canvas._stage or 1)
        p.critiques.append(str(text))
        return {'ok': True, 'words': 'critique noted'}


ALL: dict[str, Tool] = {t.name: t for t in (Stroke(), Wash(), Look(), LookReference(), DescribeReference(),
                                           SampleReference(), MeasureCanvas(), Dry(), NewLayer(), Palette(),
                                           Undo(), SaveProject(), Plan(), Critique())}


def specs() -> list[dict]:
    """The tool list for the chat template."""
    return [t.spec() for t in ALL.values()]


def catalogue() -> str:
    """The tools written out as text, for templates that have no tool channel of their own.

    A local model that ignores the `tools` array will still call a tool that is described in its
    instructions and asked for as JSON — the difference is not the model, it is whether anyone told
    it. Kept terse: this goes into the system message on every request.
    """
    lines = ['One call per answer, as JSON and nothing else on its own line:', '']
    for t in ALL.values():
        props = (t.schema or {}).get('properties', {})
        required = set((t.schema or {}).get('required', []))
        args = []
        for key, spec in props.items():
            kind = spec.get('type') or ('|'.join(sorted({k.get('type', '') for k in spec['oneOf']}))
                                        if 'oneOf' in spec else 'any')
            bit = f'{key}{"" if key in required else "?"}: {kind}'
            if spec.get('enum'):
                bit += ' = ' + '|'.join(map(str, spec['enum']))
            args.append(bit)
        lines.append(f'- {t.name}({", ".join(args)}) — {t.summary}')
    lines += ['', 'Shape: {"name": "wash", "arguments": {"region": [0,0,900,300], "color": [120,150,190]}}']
    return '\n'.join(lines)


def _parameters(tool: Tool) -> str:
    """The tool's own argument names, so a failure tells the model how to correct it."""
    props = (tool.schema or {}).get('properties', {})
    required = set((tool.schema or {}).get('required', []))
    return ', '.join(f'{k}{"" if k in required else "?"}' for k in props) or 'no arguments'


def _closest(name: str) -> str:
    """The tool names nearest to a misspelling — models do write `draw` or `stoke`."""
    import difflib
    near = difflib.get_close_matches(str(name), list(ALL), n=3, cutoff=0.5)
    return ', '.join(near)


def call(p: 'painting_mod.Painting', name: str, arguments, verbose: Callable[[str], None] | None = None) -> dict:
    """Run one tool call from the model. `arguments` may be a dict or a JSON string.

    A failure is an *answer*, never an exception: the model is told what went wrong, what the tool
    expects, and what to do instead. A tool that raises silently would end a painting session.
    """
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or '{}')
        except json.JSONDecodeError as e:
            return {'ok': False, 'why': f'the arguments were not complete JSON: {e}',
                    'next': 'the call was cut off before it finished — call the tool again, with '
                            'fewer points if the stroke is long'}
    tool = ALL.get(str(name))
    if tool is None:
        near = _closest(name)
        return {'ok': False, 'why': f'there is no tool {name!r}',
                'next': (f'did you mean {near}? ' if near else '') +
                        f'the tools are: {", ".join(ALL)}'}
    try:
        answer = tool.run(p, **(arguments or {}))
    except TypeError as e:                                  # a wrong or missing argument
        return {'ok': False, 'why': f'{e}'.split('(')[0].strip() + f' (for {name})',
                'next': f'{name} takes: {_parameters(tool)}'}
    except Exception as e:                                  # the model must see the failure, not the app
        return {'ok': False, 'why': f'{type(e).__name__}: {e}',
                'next': f'that did not work; {name} takes: {_parameters(tool)}. Try again with valid '
                        f'arguments, or use another tool.'}
    if verbose:
        verbose(f'[tool] {name} {json.dumps(arguments)[:160]} → {json.dumps(_thin(answer))[:200]}')
    return answer


def _thin(answer: dict) -> dict:
    """The answer with pictures dropped, for logs and for the text the model reads."""
    return {k: v for k, v in answer.items() if k != 'picture'}
