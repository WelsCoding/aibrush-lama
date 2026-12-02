"""5e, 5e-2 (B-1, B-2, B-7): the calibration of coverage — the table of a single pass over dry ground and its inverse
function.

The table `calibration.json` next to the module: preset × width (mm) × load × pressure × the look of the paint ×
thinner (0, 0.3, 0.5, 0.7, 1) → the coverage (1 − the gap of the ground, as at `gap.gap_map`), the thickness of the film
(units of h, as `Layer.thickness`), the share of the band with paint (1 − the gaps: the place where the coverage is not
below half of the body). A node — a straight pass of 45 mm on a clean canvas of 400×200 at 8 px/mm, the ground
(166, 146, 129), the path `path_with_pressure` with an entry and an exit of half a width; the band in the middle is
measured: the middle half of the pass along its length (22.5 mm), the inner 80 % of the width of the track across. The
number of a node — the mean of eight seeds (a brush already 2.5 mm wide — of 32: its pass by a seed wanders by 20–30 %);
`spread` — the σ of a single pass by a seed.

The colour of the paint (5e-2). An opaque heavy one covers with its body — its coverage does not depend on the colour. A
transparent one, a semi-opaque one and any paint with the thinner 1 let the light through the film (`pass` of the layer =
the colour of the film to the power of its thickness), and a light one lets more through than a dark one: at the same
load it covers 2–5 times weaker. The laying of a pass (the coverage and the thickness of the layer, the tone of the
strands) does not depend on the colour — bit for bit; that is why a node is measured with one paint (70, 80, 110), and
the table, besides its coverage, holds `through`: the gap of the same pass, recounted over the pixels by the formula of
`gap.gap_map` for grey paints with the linear light exp(s), s — `GRID`. The gap of a paint of the colour (r, g, b) — the sum
over the channels with the weight of the brightness of the values of that curve at s = ln of the channel. At a liquid
paint (the thinner 1) the tone of the strands comes together by a pigment mixture, and a light paint darkens from it and
a dark one does not: the node of the liquid one is repeated with the grey paints `LEVELS` (the seeds `SEEDS_SHIFT`), and
the table holds `shift` of the ln light of the light channel. To a non-covering paint `load_for` and `along_table` without
`color=` answer with an error.

Between the nodes — interpolation: the coverage and the share by the log of the load (the coverage of a non-covering one —
by the log of the optical depth of the film, `_depth`), the thickness by the load itself; by the log of the width, by the
pressure. The inverse — `load_for`: by the curve of the coverage against the load at the width, the pressure, the look and
the thinner of the brush; outside the table and the unreachable — a `ValueError` in words with the nearest reachable one.

The recomputation — `python3 -m brush.calibration --recompute [--processes 16]`; the table holds the `hash_` of the physics
it was measured with (the code of the laying, of the numbers, of the brush, of the paths and of the measurement of a node
without comments and description strings, and the presets). `--verify` — the hash and live passes at the nodes against the
table. The test `tests/test_calibration_5e.py` fails if the table has parted from the core.

The table — by a dry single pass over clean ground. Over wet paint, overlapping, in series — not it (B-3): there it is the
probe and `c.sweep`. The table does not touch the canvas, the brushes or the journal of a sheet — it only reads its own
file.

The thinner (Debt-t). The coverage falls with the thinner smoothly (curves by 11 points, 7 presets), except at the start:
any thinner above 0 turns on the flow (`even`), and at a liner the coverage of an opaque paint drops at once by 0.1.
Between the nodes — a straight line by the coverage itself (the thickness, the share, the σ). The nodes 0 and 1 — in
`calibration.json`, the rest — a file per node (`calibration_r0.3.json` …): a file above 5 MB does not go into git.
"""
import ast
import hashlib
import inspect
import json
import math
import os
import sys
import textwrap
import warnings

import numpy as np

_PACKAGE = os.path.dirname(os.path.abspath(__file__))      # brush/
FILE = os.path.join(_PACKAGE, 'calibration.json')
_PRESETS = os.path.join(os.path.dirname(_PACKAGE), 'presets')

# ----------------------------------------------------------------- the stand of a node
PX_ON_MM = 8.0
GROUND = (166, 146, 129)
CANVAS = (400, 200)
STROKE_T = (20, 380)                  # the x of the pass, px (45 mm); y — the middle of the canvas
WINDOW = (110, 290)                # the x of the band of measurement: the middle half of the pass
ACROSS = 0.8                    # the share of the width of the track across, the inner one
COLOR = (70, 80, 110)             # the paint of a node: a dark one against the light ground
SEEDS = (1, 2, 3, 4, 5, 6, 7, 8)
SEEDS_NARROW = tuple(range(1, 33))   # a brush narrower than 2.5 mm (20 px): a pass by a seed wanders by 20–30 % — the mean over 32 passes
NARROW_MM = 2.5
# 5e-2: the ln of the linear light of the grey paint for which a node holds the gap (`through`): from the white one (0)
# to the darkest (`paint._HALF`); denser at the light ones — there the gap of a non-covering paint changes fastest
GRID = (0.0, -0.03, -0.08, -0.2, -0.4, -0.8, -1.4, -2.2, -3.2, -4.82831)

# 5e-2, a liquid paint: the ln of the light of the grey paints with which the pass of a node is repeated for the shift of
# the tone of a light paint (darker than exp(−0.8) there is no shift), and the seeds at which it is measured
LEVELS = (0.0, -0.08, -0.2, -0.4)
WITHOUT_SHIFT = -0.8
SEEDS_SHIFT = (1, 2)

# ----------------------------------------------------------------- the grid of nodes
KINDS = ('opaque', 'semi_opaque', 'transparent')
THINNERS = (0.0, 1.0, 0.3, 0.5, 0.7)     # the order of the axis in the table: the first two — in the main file, the rest — a file per node
IN_MAIN = 2
PRESSURES = (0.3, 0.45, 0.6, 0.8)
LOADS = (0.002, 0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.2, 0.28, 0.4, 0.55, 0.7, 0.9)
WIDTHS_MM = {                     # per preset, mm (at 8 px/mm ×8 — px). A narrow brush with a point (`point` 1: soft,
    # round, flat_narrow) passes from 12 to 16 px from a sharp tip to flat (`numbers._SHARP`): the coverage there
    # steps by two — the nodes every 1 px; otherwise the coverage hardly depends on the width — the nodes sparser
    'flat': (2.0, 3.0, 4.0, 6.0, 9.0, 12.5, 18.0),
    'soft': (1.0, 1.5, 1.625, 1.75, 1.875, 2.0, 3.0, 5.0, 9.0, 15.0),
    'flat_narrow': (0.75, 1.0, 1.25, 1.5, 1.625, 1.75, 1.875, 2.0, 2.5),
    'round_': (1.0, 1.25, 1.5, 1.625, 1.75, 1.875, 2.0, 2.5, 3.5, 5.0, 7.0),
    'dry': (2.0, 3.0, 4.5, 6.0, 9.0, 12.0),
    'liner': (0.25, 0.375, 0.5),
    'palette_knife': (2.0, 3.0, 5.5, 8.0),
}
FIELDS = ('coverage', 'thickness', 'share', 'spread', 'thickness_spread')
MEASURE = ('coverage', 'thickness', 'share')
COLOR_FIELDS = ('through', 'through_spread', 'shift')   # 5e-2: per node — lists: the gap and its σ by a seed at the points `GRID`; the shift of the tone of a liquid one at `LEVELS`

# the files a single dry pass depends on (the hash — by their code without comments and description strings)
_PRESET_OF = {'round_': 'round'}    # the key of a brush shape -> the name of its preset file (the round one is underscored in the code)
_PHYSICS = ('laying.py', 'numbers.py', 'tool.py', 'brush.py', 'strands.py', 'soft.py', 'groove.py', 'paint.py',
           'mm.py', 'path.py', 'merging.py', 'grain.py', 'gap.py', 'knife.py')


# ----------------------------------------------------------------- the measurement of a node
def _film(pk, col, pr, paint):
    """5e-2: what in the band of a pass does not depend on the colour of the paint — (the bare place 1 − the coverage, the
    exponent of the film e, the ln of the tone). pk, col (linear), pr — the coverage, the colour and the pass of the
    layer, `paint_` — the linear colour the pass was laid with. The film lets `colour ** e` through
    (`paint.skip_film`), e — by the thickness, one for all the channels; the colour of the film in a pixel — the paint ×
    the tone of the strand. An opaque heavy one (pr None) lets no light through the film: e = 0."""
    from .paint import _HALF
    bare = 1.0 - pk
    if pr is None:
        return bare, np.zeros(pk.shape), np.zeros(col.shape)
    lc = np.log(np.clip(col, _HALF, 1.0)).sum(axis=-1)
    e = np.where(lc < -1e-9, np.log(np.maximum(pr, 1e-300)).sum(axis=-1) / np.minimum(lc, -1e-9), 0.0)
    return bare, e, np.log(np.maximum(col, 1e-12) / np.maximum(np.asarray(paint, np.float64), 1e-12))


def _through(film, s):
    """5e-2: the gap of the band of a pass (`_film`) for a paint with the ln of the linear light s (a number — a grey one,
    a triple — by the channels) — by the same formula as `gap.gap_map`: the bare place × the brightness of the pass of the
    film."""
    from .paint import _HALF
    from .gap import BRIGHTNESS
    bare, e, lton = film
    return float((bare * (np.exp(e[..., None] * np.clip(np.asarray(s, np.float64) + lton, math.log(_HALF), 0.0))
                          @ BRIGHTNESS.astype(np.float64))).mean())


def _stroke_t_node(preset, width_mm, load, pressure, kind, thinner, seed, color):
    """One pass of the stand with a paint of the colour `color` (sRGB) on its own clean canvas: None (it did not land) or a
    dict — 'coverage' (1 − the gap of `gap.gap_map`), 'thickness', 'share' and 'film' (`_film` of the band of measurement)."""
    from .canvas import Canvas
    from .brush import Brush, path_with_pressure
    from .paint import Paint, to_linear
    sh_ = float(width_mm) * PX_ON_MM
    h_ = Canvas(CANVAS[0], CANVAS[1], ground=GROUND, px_on_mm=PX_ON_MM, cores=1, hints=False)
    k_ = Brush.from_file(os.path.join(_PRESETS, preset + '.json'), width=sh_)
    yc = CANVAS[1] // 2
    points = path_with_pressure([(STROKE_T[0], yc), (STROKE_T[1], yc)], sh_, pressure=float(pressure), entry=sh_ / 2, convergence=sh_ / 2, seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        resp_ = h_.stroke(points, Paint(color, kind), k_, layer='node', seed=seed, load=float(load),
                   thinner=float(thinner) if thinner else None)
    if not resp_:
        return None
    w = resp_.width or sh_
    y0 = max(0, int(round(yc - ACROSS / 2 * w)))
    y1 = min(CANVAS[1], max(y0 + 1, int(round(yc + ACROSS / 2 * w)) + 1))
    p_ = h_.gap_map((WINDOW[0], y0, WINDOW[1], y1), hole_count=0)
    sl = h_.layers['node']
    pk = np.asarray(sl.coverage[y0:y1, WINDOW[0]:WINDOW[1]], np.float64)
    tl = np.asarray(sl.thickness[y0:y1, WINDOW[0]:WINDOW[1]], np.float64)
    col = np.asarray(sl.color[y0:y1, WINDOW[0]:WINDOW[1]], np.float64)
    pr = None if sl.skip is None else np.asarray(sl.skip[y0:y1, WINDOW[0]:WINDOW[1]], np.float64)
    body = float(np.percentile(pk, 90))
    return {'coverage': float(1.0 - p_.summary['gap_map']), 'thickness': float(tl.mean()),
            'share': float((pk >= 0.5 * body).mean()) if body > 0 else 0.0,
            'film': _film(pk, col, pr, to_linear(color))}


def _grey(s):
    """sRGB 0–255 of a grey paint with the ln of the linear light s."""
    from .paint import from_linear
    return tuple(float(v) for v in from_linear(np.full(3, math.exp(s))) * 255.0)


def measure_node(preset, width_mm, load, pressure, kind, thinner, seed=1, color=COLOR, shift=False):
    """One pass of a node: the coverage, the thickness, the share of the band with paint, `through` (the gap by `GRID`) — a
    dict. The canvas is its own, clean. color — the paint of the pass (the table was measured with `COLOR`; another one —
    a live pass for verification). shift — at a liquid paint (the thinner 1) also `shift`: the tone of the strands of a
    liquid paint comes together to a common one in the pigment state (`laying._runny`), and a light paint darkens from
    it (a white one — by ~10 %) and a dark one does not — that cannot be learned from a pass with a dark paint. That is
    why the pass is repeated with the grey paints `LEVELS`, and for each the shift of the ln light is looked for with
    which the count by the film of the pass gives the live gap."""
    r_ = _stroke_t_node(preset, width_mm, load, pressure, kind, thinner, seed, color)
    if r_ is None:
        d_ = {'coverage': 0.0, 'thickness': 0.0, 'share': 0.0, 'through': [1.0] * len(GRID)}
    else:
        film = r_.pop('film')
        d_ = dict(r_, through=[_through(film, s) for s in GRID])
    if shift:
        d_['shift'] = [0.0] * len(LEVELS)
        for k, s in enumerate(LEVELS if r_ is not None and thinner else ()):
            zh_ = _stroke_t_node(preset, width_mm, load, pressure, kind, thinner, seed, _grey(s))
            if zh_ is None:
                continue
            target, lo, hi = 1.0 - zh_['coverage'], -1.0, 0.3
            for _ in range(24):                      # the gap grows with the light of the paint — by halving
                d = 0.5 * (lo + hi)
                lo, hi = (lo, d) if _through(film, s + d) > target else (d, hi)
            d_['shift'][k] = 0.5 * (lo + hi)
    return d_


def seeds_node(width_mm):
    return SEEDS_NARROW if float(width_mm) < NARROW_MM else SEEDS


def _node(task):
    preset, sh_, n_, nj, kind, r_ = task
    rr = [measure_node(preset, sh_, n_, nj, kind, r_, seed, shift=seed in SEEDS_SHIFT) for seed in seeds_node(sh_)]
    d_ = {p_: float(np.mean([r[p_] for r in rr])) for p_ in MEASURE}
    d_['spread'] = float(np.std([r['coverage'] for r in rr]))            # a single pass by a seed: the σ of the coverage
    d_['thickness_spread'] = float(np.std([r['thickness'] for r in rr]))
    skv = np.array([r['through'] for r in rr])
    d_['through'], d_['through_spread'] = [float(v) for v in skv.mean(axis=0)], [float(v) for v in skv.std(axis=0)]
    d_['shift'] = [float(v) for v in np.mean([r['shift'] for r in rr if 'shift' in r], axis=0)]
    return d_


# ----------------------------------------------------------------- the hash of the physics
def _code_without_words(text, without_import=False):
    """The code without comments and description strings: an edit of words does not change the hash, an edit of a number or
    of a line of code does. `without_import` — also without the import lines (at the measurement of a node: what it
    calls is hashed by its own files)."""
    tree = ast.parse(text)
    if without_import:
        for node in ast.walk(tree):
            body = getattr(node, 'body', None)
            if isinstance(body, list):
                node.body = [at_ for at_ in body if not isinstance(at_, (ast.Import, ast.ImportFrom))] or [ast.Pass()]
    for node in ast.walk(tree):
        body = getattr(node, 'body', None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                and isinstance(getattr(body[0], 'value', None), ast.Constant) and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree, include_attributes=False)


def hash_physics(folder=None):
    """sha256 (the first 16 signs) of the code of the physics of a pass, of the measurement of a node, of the grid and of the
    presets; `folder` — the package `brush/` (its own copy — for the watch), the presets — next to it."""
    folder = folder or _PACKAGE
    h = hashlib.sha256()
    for name in _PHYSICS:
        with open(os.path.join(folder, name), encoding='utf-8') as f:
            h.update(name.encode() + b'\0' + _code_without_words(f.read()).encode() + b'\0')
    for f_ in (measure_node, _stroke_t_node, _film, _through, _grey, _node):
        h.update(_code_without_words(textwrap.dedent(inspect.getsource(f_)), without_import=True).encode())
    h.update(json.dumps([PX_ON_MM, GROUND, CANVAS, STROKE_T, WINDOW, ACROSS, COLOR, SEEDS, SEEDS_NARROW, NARROW_MM, GRID, LEVELS, WITHOUT_SHIFT, SEEDS_SHIFT]).encode())
    presets = os.path.join(os.path.dirname(folder), 'presets')
    for name in sorted(WIDTHS_MM):
        with open(os.path.join(presets, _PRESET_OF.get(name, name) + '.json'), encoding='utf-8') as f:
            h.update(json.dumps(json.load(f), sort_keys=True, ensure_ascii=False).encode())
    return h.hexdigest()[:16]


# ----------------------------------------------------------------- the recomputation
def _tasks():
    for preset, shh in WIDTHS_MM.items():
        for kind in KINDS:
            for r_ in THINNERS:
                for sh_ in shh:
                    for nj in PRESSURES:
                        for n_ in LOADS:
                            yield (preset, sh_, n_, nj, kind, r_)


def part(file_name, r_):
    """The file name of the node of the thinner `r_` at the main file of the table (the files `calibration_r03.json` …)."""
    root, tail = os.path.splitext(file_name)
    tag = f'{r_:g}'.replace('.', '')
    return f'{root}_r{tag}{tail}'


def write_parts(t_, file_name, fields):
    """The table `t_` (the fields of the presets — [the look][the thinner]…) — into the main file (the nodes `IN_MAIN`) and a
    file per the other nodes."""
    for k in [None] + list(range(IN_MAIN, len(THINNERS))):
        avg = slice(0, IN_MAIN) if k is None else slice(k, k + 1)
        presets = {p_: {'widths_mm': d_['widths_mm'], **{field: [kind[avg] for kind in d_[field]] for field in fields}}
                   for p_, d_ in t_['presets'].items()}
        d_ = {**t_, 'presets': presets} if k is None else {'hash_': t_['hash_'], 'thinner': THINNERS[k], 'presets': presets}
        with open(file_name if k is None else part(file_name, THINNERS[k]), 'w', encoding='utf-8') as f:
            json.dump(d_, f, ensure_ascii=False, separators=(',', ':'))


def read_parts(file_name, fields):
    """The table of the main file with the nodes of the thinner out of the part files; no part or it was measured with
    another physics — no node (`t_['thinners']` — the nodes that there are). The fields of the presets — arrays."""
    with open(file_name, encoding='utf-8') as f:
        t_ = json.load(f)
    pieces = [t_]
    t_['thinners'] = list(THINNERS[:IN_MAIN])
    for r_ in THINNERS[IN_MAIN:]:
        if not os.path.exists(part(file_name, r_)):
            break
        with open(part(file_name, r_), encoding='utf-8') as f:
            d_ = json.load(f)
        if d_['hash_'] != t_['hash_']:
            break
        t_['thinners'].append(r_)
        pieces.append(d_)
    for name, pr in t_['presets'].items():
        for p_ in fields(t_):
            pr[p_] = np.concatenate([np.asarray(d_['presets'][name][p_], np.float64) for d_ in pieces], axis=1)
    return t_


def recompute(processes=16, file_name=FILE, print_=print):
    """Measure the whole table anew (in processes, not more than 16) and write `file_name`. It answers with the seconds of
    the count."""
    import multiprocessing as mp
    import time
    processes = max(1, min(16, int(processes)))
    h_ = hash_physics()                       # before the count: the source of the module edited during the count will not knock the hash off
    tasks = list(_tasks())
    t = time.time()
    with mp.get_context('fork').Pool(processes) as pool:
        numbers = pool.map(_node, tasks, chunksize=8)
    sec = time.time() - t
    by = {(z_[0], z_[1], z_[2], z_[3], z_[4], z_[5]): ch_ for z_, ch_ in zip(tasks, numbers)}
    presets = {}
    for preset, shh in WIDTHS_MM.items():
        d_ = {'widths_mm': list(shh)}
        for p_ in FIELDS:     # [the look][the thinner][the width][the pressure][the load]
            d_[p_] = [[[[[round(by[(preset, sh_, n_, nj, kind, r_)][p_], 5) for n_ in LOADS] for nj in PRESSURES]
                      for sh_ in shh] for r_ in THINNERS] for kind in KINDS]
        for p_ in COLOR_FIELDS:     # the same — by lists
            d_[p_] = [[[[[[round(v, 4) for v in by[(preset, sh_, n_, nj, kind, r_)][p_]] for n_ in LOADS] for nj in PRESSURES]
                      for sh_ in shh] for r_ in THINNERS] for kind in KINDS]
        presets[preset] = d_
    t_ = {'hash_': h_, 'node_count': len(tasks),
         'stroke_count': sum(len(seeds_node(z_[1])) + (len(LEVELS) * len(SEEDS_SHIFT) if z_[5] else 0) for z_ in tasks), 'seconds': round(sec, 1),
         'processes': processes,
         'stand': {'px_on_mm': PX_ON_MM, 'ground': GROUND, 'canvas': CANVAS, 'stroke_x': STROKE_T, 'window_x': WINDOW,
                   'across': ACROSS, 'color': COLOR, 'seeds': SEEDS, 'narrow_seeds': SEEDS_NARROW, 'narrow_mm': NARROW_MM},
         'axes': {'kind': KINDS, 'thinner': THINNERS, 'pressure': PRESSURES, 'load': LOADS, 'through': GRID, 'shift': LEVELS},
         'fields': FIELDS, 'polya_cveta': COLOR_FIELDS, 'presets': presets}
    write_parts(t_, file_name, FIELDS + COLOR_FIELDS)
    print_(f'calibration: {len(tasks)} nodes, {t_["stroke_count"]} passes, {processes} processes — {sec:.0f} s → {file_name}')
    return sec


# ----------------------------------------------------------------- reading
_TABLE = {}


def table(file_name=FILE):
    """The table out of a file (once per process); one measured with another physics — a warning, the numbers the ones in
    the file."""
    if file_name not in _TABLE:
        if not os.path.exists(file_name):
            raise FileNotFoundError(f'calibration: there is no table {file_name} — python3 -m brush.calibration --recompute')
        t_ = read_parts(file_name, lambda t_: list(t_['fields']) + list(t_.get('polya_cveta', ())))
        for pr in t_['presets'].values():
            if 'shift' in pr:
                # the shift of the tone of a liquid one — only the darkening of a light paint (measured: 0…−0.115). Where the
                # pass hardly covers (the gaps of the white and the grey exp(−0.4) differ by less than 0.002), the search
                # of the shift runs into its own bounds: the gap does not depend on it — there is no shift there; upwards
                # (lighter than the white) there is never a shift
                skv = pr['through']
                empty = (skv[..., 0] - skv[..., GRID.index(-0.4)]) < 0.002
                pr['shift_as_measured'] = pr['shift']               # for the verification against a live node
                pr['shift'] = np.where(empty[..., None], 0.0, np.clip(pr['shift'], -0.2, 0.0))
        if t_.get('hash_') != hash_physics():
            warnings.warn(f'calibration: the table was measured with another physics (the hash {t_.get("hash_")}, the core '
                          f'{hash_physics()}) — the numbers may part from a pass; '
                          'python3 -m brush.calibration --recompute', stacklevel=3)
        _TABLE[file_name] = t_
    return _TABLE[file_name]


def _names_presets():
    names = {}
    for preset in WIDTHS_MM:
        with open(os.path.join(_PRESETS, _PRESET_OF.get(preset, preset) + '.json'), encoding='utf-8') as f:
            names[json.load(f)['name']] = preset
    return names


def _preset_brushes(brush, px_on_mm):
    """(the preset, the width in mm) of a brush; a brush whose fields are not as at the preset — a warning with their
    names."""
    from dataclasses import asdict
    from .brush import Brush
    if isinstance(brush, str):
        if brush not in WIDTHS_MM:
            raise ValueError(f'calibration: the preset {brush!r} — the table has {", ".join(WIDTHS_MM)}')
        raise ValueError('calibration: a brush is needed (`Brush.from_file(…, width=…)`) and not the name of a preset — the width is taken out of it')
    preset = _names_presets().get(brush.name)
    if preset is None:
        raise ValueError(f'calibration: the brush «{brush.name}» is not of the presets ({", ".join(WIDTHS_MM)}) — there '
                         'is no table for it; the load — by a probe or `c.sweep`')
    if brush.width_mm is not None:
        sh_ = float(brush.width_mm)
    else:
        sh_ = float(brush.width) / float(px_on_mm or PX_ON_MM)
    ref = asdict(Brush.from_file(os.path.join(_PRESETS, preset + '.json')))
    own_part = asdict(brush)
    other = sorted(p_ for p_ in ref if p_ not in ('width', 'width_mm', 'load') and own_part[p_] != ref[p_])
    if other:
        warnings.warn(f'calibration: the brush «{preset}» is not as at its preset: {", ".join(other)} — the table was '
                      'measured with the preset, a pass may land otherwise; check it with a probe', stacklevel=3)
    return preset, sh_


def _index(axes, v, log):
    """(i, the share) — between the nodes i and i+1; v inside [axes[0], axes[-1]]."""
    oo = np.log(axes) if log else np.asarray(axes, np.float64)
    vv = math.log(v) if log else float(v)
    if len(oo) == 1:
        return 0, 0.0
    i = int(np.clip(np.searchsorted(oo, vv) - 1, 0, len(oo) - 2))
    return i, float(np.clip((vv - oo[i]) / (oo[i + 1] - oo[i]), 0.0, 1.0))


def _in_limits(name, v, axes, where):
    if not (axes[0] - 1e-9 <= v <= axes[-1] + 1e-9):
        near = min(max(v, axes[0]), axes[-1])
        raise ValueError(f'calibration: {name} {v:g} is outside the table{where} — it has {axes[0]:g}…{axes[-1]:g}; the nearest — {near:g}')


def _thinner(r_):
    """The thinner as a number 0–1 (None — the heavy one, 0)."""
    r_ = 0.0 if r_ is None else float(r_)
    if not 0.0 <= r_ <= 1.0:
        raise ValueError(f'calibration: the thinner {r_:g} is outside the table — it has 0 (the heavy one) … 1 (the liquid '
                         f'one); the nearest — {min(max(r_, 0.0), 1.0):g}')
    return r_


def weights_thinner(t_, r_):
    """[(the number of a node of the axis of the thinner of the table `t_`, the weight)] — a straight line between
    neighbouring nodes."""
    if len(t_['thinners']) < len(THINNERS) and r_ not in t_['thinners']:
        raise ValueError(f'calibration: the thinner {r_:g} — this table has only '
                         f'{", ".join(f"{v:g}" for v in t_["thinners"])} (there are no part files or they were measured '
                         'with another physics) — recompute: python3 -m brush.calibration --recompute, '
                         'python3 -m brush.rows --recompute')
    nodes = sorted(t_['thinners'])
    i, a = _index(nodes, r_, False)
    return [(t_['thinners'].index(nodes[k]), w) for k, w in ((i, 1.0 - a), (min(i + 1, len(nodes) - 1), a)) if w > 0.0]


def _kind(kind):
    kind = 'glazing' if kind == 'glaze' else kind
    if kind == 'glazing':
        raise ValueError("calibration: the look 'glazing_' — the turbidity 0: it does not cover, the coverage 0 at any "
                         'load; the table has nothing for it under the coverage; the thickness of the film — '
                         '`load_for(brush, thickness=…, kind=\'glazing_\')` (as at a transparent one)')
    if kind not in KINDS:
        raise ValueError(f'calibration: the look {kind!r} — the table has {", ".join(KINDS)}; the turbidity as a number — by a probe')
    return KINDS.index(kind)


def _curve(t_, preset, sh_, pressure, iv, r_, field):
    """The values of a field by the nodes of the load at the width `sh_`, the pressure and the thinner `r_` — by
    interpolation over the width (log), the pressure and the thinner."""
    return sum(w * _curve_node(t_, preset, sh_, pressure, iv, ir, field) for ir, w in weights_thinner(t_, r_))


def _curve_node(t_, preset, sh_, pressure, iv, ir, field):
    """The same in the node of the thinner number `ir`."""
    pr = t_['presets'][preset]
    shh = pr['widths_mm']
    _in_limits('width', sh_, shh, f' «{preset}» (mm)')
    _in_limits('pressure', pressure, PRESSURES, '')
    i, a = _index(shh, sh_, True)
    j, b = _index(PRESSURES, pressure, False)
    m_ = pr[field][iv, ir]
    j1 = min(j + 1, len(PRESSURES) - 1)
    i1 = min(i + 1, len(shh) - 1)
    return ((1 - a) * ((1 - b) * m_[i, j] + b * m_[i, j1]) + a * ((1 - b) * m_[i1, j] + b * m_[i1, j1]))


LINEARLY = ('thickness', 'thickness_spread')    # the film follows the load directly — between the nodes by the load itself, the rest — by the log


def _depth(coverage):
    """The ln of the optical depth of the film: the coverage = 1 − exp(−the depth). At a non-covering paint the depth
    follows the load by a power (a thin film — the coverage ∝ the load^p, a thick one — saturates), and between the
    nodes of the load it is twice as exact as a straight line by the log of the load (5e-2, measured over the nodes every
    other one)."""
    return np.log(-np.log(1.0 - np.clip(coverage, 1e-6, 1.0 - 1e-6)))


def _along_load(curve, load, field='coverage', depth=False):
    i, a = _index(LOADS, load, field not in LINEARLY)
    no, ve = curve[i], curve[min(i + 1, len(LOADS) - 1)]
    if depth and min(no, ve) > 1e-6:
        return float(1.0 - math.exp(-math.exp((1 - a) * _depth(no) + a * _depth(ve))))
    return float((1 - a) * no + a * ve)


def _turbidity_zero(kind):
    if isinstance(kind, str):
        return kind in ('glazing', 'glaze')
    return isinstance(kind, (int, float, np.floating)) and not isinstance(kind, bool) and float(kind) == 0.0


def _glaze(kind, color):
    """O-1, the tail of F-1: a paint of the turbidity 0 (`'glazing_'`, the turbidity 0 as a number — by the argument
    `kind` or by the look of `color`) under `thickness=`: the thickness of the film does not depend on the turbidity — the
    row `'transparent'` is taken (a flat one of 24 px, the load 0.0189 — the thickness 0.00567 at both). Under
    `coverage=` — the former error of `_kind`: the turbidity 0 does not cover."""
    vk = getattr(color, 'kind', None)
    if kind is not None:
        if not _turbidity_zero(kind):
            return False
        if vk is not None and not _turbidity_zero(vk):
            raise ValueError(f'calibration: kind={kind!r} and the paint color= — {vk!r}; leave one')
        return True
    return _turbidity_zero(vk)


def _kind_paints(kind, color):
    """The look as a word: the argument `kind` or the look of the paint `color` (`Paint(rgb, 'transparent')`); both and
    different — an error."""
    vk = getattr(color, 'kind', None)
    vk = 'opaque' if vk == 1.0 else vk
    if kind is None:
        return 'opaque' if vk is None else vk
    if vk is not None and (not isinstance(vk, str) or _kind(vk) != _kind(kind)):
        raise ValueError(f'calibration: kind={kind!r} and the paint color= — {vk!r}; leave one')
    return kind


def _color(color):
    """The colour of the paint (sRGB 0–255: a tuple, a `Paint`, the answer of `eye.color(L, C, h)`) -> the ln of the linear
    light by the channels; None — None."""
    if color is None:
        return None
    from .paint import to_linear, _HALF
    try:
        c_ = np.asarray(tuple(color), np.float64)
    except (TypeError, ValueError):
        c_ = np.zeros(0)
    if c_.shape != (3,) or not np.all(np.isfinite(c_)) or c_.min() < 0.0 or c_.max() > 255.0:
        raise ValueError(f'calibration: color={color!r} — sRGB (r, g, b) 0–255 is needed, as at a `Paint`, or `eye.color(L, C, h)`')
    return np.log(np.clip(to_linear(c_), _HALF, 1.0))


def _color_gap(kr, s, log=True, shift=None):
    """The gap of a paint with the ln of the channels s by the curves `through` of `kr` (the nodes of the load, the points
    `GRID`): by a channel — between the points of the grid (the gap — by the logarithm: at an even film it is exp(e·s);
    the σ — directly), the channels — with the weight of the brightness, as at `gap.gap_map`. `shift` (the nodes of the
    load, `LEVELS`) — a liquid paint: the light channel is darker by the shift of its level."""
    from .gap import BRIGHTNESS
    x = -np.asarray(GRID)
    kr = np.asarray(kr, np.float64)
    rows = np.arange(len(kr))
    result = np.zeros(len(kr))
    for weight, sc in zip(BRIGHTNESS.astype(np.float64), s):
        ss = np.full(len(kr), float(sc))
        if shift is not None:
            uu = [-u for u in LEVELS] + [-WITHOUT_SHIFT]
            ss = np.minimum(ss + np.array([np.interp(-sc, uu, list(row) + [0.0]) for row in shift]), 0.0)
        xx = np.clip(-ss, x[0], x[-1])
        i = np.clip(np.searchsorted(x, xx) - 1, 0, len(x) - 2)
        a = (xx - x[i]) / (x[i + 1] - x[i])
        no, ve = kr[rows, i], kr[rows, i + 1]
        if log:
            v = np.exp((1 - a) * np.log(np.maximum(no, 1e-6)) + a * np.log(np.maximum(ve, 1e-6)))
            v = np.where(np.maximum(no, ve) <= 1e-6, 0.0, v)
        else:
            v = (1 - a) * no + a * ve
        result = result + weight * v
    return result


NEEDED_COLOR = ('{who}: color=… is needed: the coverage of a non-covering paint depends on the colour — {where} lets '
              'the light through the film, a light one covers 2–5 times weaker than a dark one; give the paint of the '
              'pass: color=(r, g, b), a `Paint` or `eye.color(L, C, h)`')


def _coverage(t_, preset, sh_, pressure, iv, r_, s):
    """The curve of the coverage by the nodes of the load and its σ at the thinner `r_` — a straight line between the
    nodes of the thinner."""
    parts = [(w, _coverage_node(t_, preset, sh_, pressure, iv, ir, s)) for ir, w in weights_thinner(t_, r_)]
    return sum(w * ch_[0] for w, ch_ in parts), sum(w * ch_[1] for w, ch_ in parts)


def _coverage_node(t_, preset, sh_, pressure, iv, ir, s):
    """The same in the node of the thinner number `ir`: an opaque heavy one — the fields of the table, a non-covering
    one — by `through` and the colour."""
    if iv == 0 and ir == 0:
        return _curve_node(t_, preset, sh_, pressure, iv, ir, 'coverage'), _curve_node(t_, preset, sh_, pressure, iv, ir, 'spread')
    if 'through' not in t_['presets'][preset]:
        raise ValueError('calibration: the table was measured before 5e-2, there is no colour in it — python3 -m brush.calibration --recompute')
    shift = _curve_node(t_, preset, sh_, pressure, iv, ir, 'shift') if ir else None
    return (1.0 - _color_gap(_curve_node(t_, preset, sh_, pressure, iv, ir, 'through'), s, shift=shift),
            _color_gap(_curve_node(t_, preset, sh_, pressure, iv, ir, 'through_spread'), s, log=False, shift=shift))


def _what_behind_paint(iv, r_):
    return f'{KINDS[iv]}{f" with the thinner {r_:g}" if r_ else ""} paint'


def along_table(brush, load, pressure=0.6, kind=None, thinner=None, px_on_mm=None, color=None):
    """What a single pass over dry ground will give: {'coverage', 'thickness', 'share', 'spread', 'thickness_spread'} by
    the table. `color` — the paint of the pass (sRGB 0–255, a `Paint` — the look comes from it too, `eye.color(L, C, h)`): at
    a non-covering one (transparent, semi-opaque, any with a thinner) it is obligatory — its coverage depends on the
    colour; at an opaque heavy one it is not needed. Outside the table and a non-covering one without a colour —
    ValueError."""
    t_ = table()
    preset, sh_ = _preset_brushes(brush, px_on_mm)
    from .tool import LOADS as NAMES
    n_ = NAMES[load] if isinstance(load, str) else float(load)
    _in_limits('load', n_, LOADS, '')
    iv, r_ = _kind(_kind_paints(kind, color)), _thinner(thinner)
    s = _color(color)
    if (iv or r_) and s is None:
        raise ValueError(NEEDED_COLOR.format(who='along_table', where=_what_behind_paint(iv, r_)))
    response = {p_: round(_along_load(_curve(t_, preset, sh_, pressure, iv, r_, p_), n_, p_), 4) for p_ in FIELDS}
    if iv or r_:
        kr, σ = _coverage(t_, preset, sh_, pressure, iv, r_, s)
        response['coverage'], response['spread'] = round(_along_load(kr, n_, depth=True), 4), round(_along_load(σ, n_), 4)
    return response


def load_for(brush, coverage=None, pressure=0.6, kind=None, thinner=None, thickness=None, px_on_mm=None, color=None):
    """B-2: the load as a number at which a single pass of this brush over dry ground covers to `coverage` (1 − the gap of
    the ground, as at `gap.gap_map`) or lays a film of `thickness` (h, as `Layer.thickness`) — by the table
    `calibration.json`.

    The brush — out of a preset (`Brush.from_file`), the width in mm or px (px — with `px_on_mm`, 8 by default). The look
    — `'opaque'` (the default), `'semi_opaque'`, `'transparent'`; `'glazing_'` (the turbidity 0, also as a number) —
    only under `thickness=`, by the string `'transparent'` (the thickness of the film does not depend on the turbidity),
    under `coverage=` — a `ValueError` (it does not cover); the thinner — 0–1 (the nodes 0, 0.3, 0.5, 0.7, 1). `color` —
    the paint of the pass (sRGB 0–255, a `Paint` — the look is taken from it too, `eye.color(L, C, h)`): under `coverage` at
    a non-covering one (transparent, semi-opaque, any with a thinner) it is obligatory — a light one covers weaker than a
    dark one at the same load; at an opaque heavy one and under `thickness` it is not needed. The unreachable (a coverage
    above the one at the load 0.9, below the one at 0.002), outside the table and a non-covering one without a colour — a
    `ValueError` in words."""
    if (coverage is None) == (thickness is None):
        raise ValueError('load_for: one of the two — coverage= or thickness=')
    field, target = ('coverage', float(coverage)) if coverage is not None else ('thickness', float(thickness))
    t_ = table()
    preset, sh_ = _preset_brushes(brush, px_on_mm)
    less = field == 'thickness' and _glaze(kind, color)
    iv, r_ = (KINDS.index('transparent') if less else _kind(_kind_paints(kind, color))), _thinner(thinner)
    s = _color(color)
    if field == 'coverage':
        if (iv or r_) and s is None:
            raise ValueError(NEEDED_COLOR.format(who='load_for', where=_what_behind_paint(iv, r_)))
        kr = _coverage(t_, preset, sh_, pressure, iv, r_, s)[0]
    else:
        kr = _curve(t_, preset, sh_, pressure, iv, r_, field)
    kr = np.maximum.accumulate(kr)      # it does not fall: the first load that gives the target
    where = (f'«{preset}» {sh_:g} mm, the pressure {pressure:g}, '
             f'{"glazing (the thickness — as at a transparent one)" if less else KINDS[iv]}, the thinner {r_:g}')
    if field == 'coverage' and (iv or r_):
        where += ', the colour ({:g}, {:g}, {:g})'.format(*tuple(color)[:3])
    if target > kr[-1] + 1e-9:
        raise ValueError(f'load_for: {field} {target:g} is unreachable — {where}: the largest {kr[-1]:.3f} at the load '
                         f'{LOADS[int(np.argmax(kr >= kr[-1] - 1e-9))]:g}; more — a wider brush, a denser one (opaque, '
                         'without a thinner) or a darker paint, or a second pass over what has dried')
    if target < kr[0] - 1e-9:
        raise ValueError(f'load_for: {field} {target:g} is unreachable — {where}: the smallest {kr[0]:.4f} at the load '
                         f'{LOADS[0]:g}; thinner — a wiped brush (the load 0) over the wet or a more transparent paint')
    k = int(np.argmax(kr >= target - 1e-12))
    if k == 0:
        return float(LOADS[0])
    a = (target - kr[k - 1]) / (kr[k] - kr[k - 1]) if kr[k] > kr[k - 1] else 1.0
    if field == 'coverage' and (iv or r_) and kr[k] > kr[k - 1] > 1e-6:      # a non-covering one: between the nodes — by the depth of the film
        a = float(np.clip((_depth(target) - _depth(kr[k - 1])) / (_depth(kr[k]) - _depth(kr[k - 1])), 0.0, 1.0))
    if field in LINEARLY:
        return round(float(LOADS[k - 1] + a * (LOADS[k] - LOADS[k - 1])), 5)
    lo, lv = math.log(LOADS[k - 1]), math.log(LOADS[k])
    return round(float(math.exp(lo + a * (lv - lo))), 5)


# ----------------------------------------------------------------- the verification
def verify(node_count=8, nodes=None, file_name=FILE, print_=print):
    """The hash and live passes at the nodes against the table: `nodes` — a list (the preset, the width in mm, the load,
    the pressure, the look, the thinner) or `node_count` of them at an equal step over the grid. It answers with a list
    of the divergences in words (empty — it agrees)."""
    t_ = table(file_name)
    troubles = []
    if t_['hash_'] != hash_physics():
        troubles.append(f'the hash of the table {t_["hash_"]} ≠ the hash of the core {hash_physics()}')
    if nodes is None:
        tasks = list(_tasks())
        step = max(1, len(tasks) // node_count)
        nodes = tasks[step // 2::step][:node_count]
    for z_ in nodes:
        preset, sh_, n_, nj, kind, r_ = z_
        pr = t_['presets'][preset]
        and_ = (KINDS.index(kind), t_['thinners'].index(r_), pr['widths_mm'].index(sh_), PRESSURES.index(nj), LOADS.index(n_))
        live = _node(z_)
        for p_ in FIELDS + COLOR_FIELDS:
            if p_ not in pr:
                troubles.append(f'the table has no field «{p_}» — it was measured before 5e-2')
                break
            for k, (v, zh_) in enumerate(zip(np.atleast_1d(pr['shift_as_measured' if p_ == 'shift' else p_][and_]), np.atleast_1d(live[p_]))):
                if abs(zh_ - v) > 1e-4 + 1e-4 * abs(v):
                    troubles.append(f'the node {z_}: {p_}{f" [{k}]" if p_ in COLOR_FIELDS else ""} in the table '
                                    f'{v:.5f}, the live pass {zh_:.5f}')
    print_('calibration: it agrees with the core' if not troubles
           else 'calibration: it has parted from the core —\n  ' + '\n  '.join(troubles))
    return troubles


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='python3 -m brush.calibration', description=__doc__.split('\n')[0])
    ap.add_argument('--recompute', action='store_true', help='measure the table anew')
    ap.add_argument('--processes', type=int, default=16, help='the processes of the count, not more than 16')
    ap.add_argument('--verify', action='store_true', help='the hash and the live nodes against the table')
    but_ = ap.parse_args(argv)
    if but_.recompute:
        recompute(but_.processes)
        _TABLE.clear()
    if but_.verify or not but_.recompute:
        return 1 if verify() else 0
    return 0


if __name__ == '__main__':
    sys.exit(main())
