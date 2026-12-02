"""B-5: the relief as a number — `grooves_for`: the σ and the span of the grooves of one pass (`c.grooves`, with light and
without) before laying, and the load (or `medium`, the thinner) for an order of σ.

The table `texture.json` beside the module (the change of the Engine 187): in it the nodes without a thinner, the nodes of a
thinner of 0.3 … 1 — one file per node (`texture_r0.3.json` …, Bd-1): as one file the table is more than 5 MB. A node — a
straight pass of 45 mm (`path_with_pressure`, the entry and the convergence of half a width) on a clean canvas of 600×400 at
8 px/mm, the ground (166, 146, 129); the measure — `c.grooves` of the body of the track: the middle half of the length of
the pass, the middle half of the width of the track (`r_.width`). The axes: the preset × the width (mm) × the load × the
pressure × the kind × (the thinner, `medium`) × the lightness of the paint L (greys 30 … 245) → the means over the seeds of σ
and the span without light, with a light of 0.4 and 0.8, σ over the seed and the share of the tone. The seeds per node — by
the width (`SEEDS_ALONG_WIDTH`): σ of a single pass over the seed at a brush narrower than 2 mm wanders by 30–60 %, at a wide
one — by 5–10 % (the window of the measure is wider, there are more grooves in it), but under a light pressure at a wide one
too up to 20–25 % — so a node takes more seeds while the error of its mean is above 5 % (`SHARE_NOISE`, up to three times its
own).

A thinner r lays a pass with medium max(medium, r) (`paint.thin`); at a semi-opaque and a transparent one a pass does not take
`medium` without a thinner. So the nodes are pairs (r, medium from r to 1), `COMBINATIONS`.

`spread_tone`: a node is taken with 1 (as with the presets); with 0 — the same first seeds, the share "tone" = σ²(0) / σ²(1)
by a pair of the same seeds (the ripple of the tone of the strands — its own, over the grooves), and σ²(rt) = σ²(1) · (tone +
(1 − tone) · rt²). The share of the tone — at every node of the pressure: it follows the pressure (soft 5 mm, a load of 0.35,
a thinner of 0.5: 0.67 at 0.3, 0.28 at 0.8; before Bd-1 it was taken at 0.8 for all the pressures, and `soft` with a
`spread_tone` of 0.6 at 0.3–0.45 came out 20–30 % more even than the live one).

The colour of the paint. The laying of a pass does not depend on the colour (5e-2): the coverage and the thickness of the
layer are the same bit for bit, the colour of the layer — the paint × the tone of the strands. So a pass of a node is laid
once with the grey paint 110, and for the greys 30–225 the colour and the skip of the layer are recounted in the frame of the
window (σ of the same pass with live paint — the same up to 2 %); at 245 the tone of the strands runs into white, and the pass
is laid with live paint. The count goes by the OKLab lightness of the paint (`lightness`): the chroma hardly changes σ — at a
covering one up to 5 %, at a transparent one a saturated colour is 10–15 % calmer than a grey of the same lightness (a
measurement of 40 colours).

Between the nodes — by log of the load, log of the width, the pressure (the nodes 0.3 / 0.45 / 0.6 / 0.8: σ over the pressure
goes with a break — at a round one with a thinner of 1 it falls five times from 0.3 to 0.6 and further is almost even), the
thinner, `medium` and L directly; the force of the light s — σ² = σ₀² + (σ₀.₄² − σ₀²)·(s/0.4)^p, p — by the node 0.8.
Outside the axes — a `ValueError` with the nearest. A recount — `python3 -m brush.texture --recompute [--processes 16]`
(17 472 nodes — 3.5 h on 14 processes, Bd-1: a PC on 16 processes counts ~4 times faster than one — it runs into the memory);
the hash — the hash of the physics of a single pass (`calibration.hash_physics`), the code of the light and of the measure, the
code of the measure of a node of this module.

Only a count: the canvas, the brush and the journal are not touched, nothing is laid.
"""
import inspect
import json
import math
import os
import sys
import textwrap
import warnings

import numpy as np

from . import calibration as cal

FILE = os.path.join(cal._PACKAGE, 'texture.json')

# ----------------------------------------------------------------- the bench of a node
CANVAS = (600, 400)
STROKE_T = (120, 480)                 # the x of the pass, px (45 mm at 8 px/mm); y — the middle of the canvas
# the seeds per node by the width of the brush, mm: σ of a single pass over the seed at a narrow one — 30–60 %, at a wide one — 5–10 % (the window is wider)
SEEDS_ALONG_WIDTH = ((9.0, 3), (4.0, 5), (2.5, 7), (1.5, 9), (0.0, 10))
SEEDS_TONE = (1, 2, 3)            # the same seeds with a `spread_tone` of 0 — paired to 1: the share of the tone in σ²
# more seeds: σ of a single pass over the seed under a light pressure wanders at a wide one too (round 7 mm, a pressure of
# 0.3 — by 22 %: five seeds gave a node 19 % above the mean of forty, Bd-1). While the error of the mean σ with a light of
# 0.4 at the grey `BASE` is above `SHARE_NOISE` of it (and above `HALF_NOISE` L), a node takes as many more following seeds —
# up to `TOPUP` times its own
SHARE_NOISE = 0.05
HALF_NOISE = 0.05
TOPUP = 3
# soft and round from 1.5 to 3.5 mm go from a sharp tip to lying flat: σ over the width goes in a wave — the nodes oftener;
# at a flat one with `medium` σ from 4 to 6 mm falls twofold
# at a round and a soft one with a thinner σ over the width from 3.5 mm does not go straight in log (round, a thinner of 1, a
# pressure of 0.8: 3.5 → 7 mm — 2.0 → 0.38 L, at a soft one 5 → 7 mm — 1.0 → 0.35, by 15 — 0.01): the nodes every ×1.1–1.45;
# at a round one from 5.5 to 6 mm with a thinner of 1 σ falls 1.5 times — the node 6.25 (Bd-1)
WIDTHS_MM = {'flat': (2.0, 4.0, 5.0, 6.5, 9.0, 13.0, 18.0),
             'soft': (1.0, 1.5, 2.0, 3.0, 3.5, 5.0, 7.0, 10.0, 15.0),
             'round_': (1.0, 1.5, 2.0, 2.5, 3.5, 4.5, 5.5, 6.25, 7.0),
             'flat_narrow': (0.75, 1.5, 2.5)}
LOADS = (0.03, 0.08, 0.18, 0.35, 0.6, 0.9)
# σ over the pressure is not straight: at a round one with a thinner it falls five times from 0.3 to 0.6 and further is
# almost even (round 7 mm, a thinner of 1: 3.2 → 0.58 → 0.38 L); a straight line 0.3–0.8 at 0.6 gave three times more than
# the live one (Bd-1). The nodes — as in the calibration of the coverage
PRESSURES = (0.3, 0.45, 0.6, 0.8)
# A thinner r lays a pass with medium = max(medium, r) (`paint.thin`; at a non-covering one `medium` without a thinner does
# not go). The nodes — pairs (r, the medium of the pass): for every r — its own nodes of medium from r to 1
THINNERS = (0.0, 0.3, 0.5, 0.7, 1.0)
EVEN_AT = {0.0: (0.0, 0.5, 1.0), 0.3: (0.3, 1.0), 0.5: (0.5, 1.0), 0.7: (0.7, 1.0), 1.0: (1.0,)}
COMBINATIONS = tuple((r_, ro) for r_ in THINNERS for ro in EVEN_AT[r_])
LIGHTNESS = (30, 70, 110, 150, 190, 225, 245)        # the grey paints of a node; up to 225 — by repainting a pass with the grey 110
REPAINT = 225
BASE = 110
FORCES = (0.4, 0.8)
FIELDS = ('σ0', 'σ4', 'σ8', 'r0', 'r4', 'r_8', 'with_σ0', 'with_σ4', 'tone')   # σ and the span without light, with a light of 0.4 and 0.8;
# σ over the seed without light and with a light of 0.4; the tone — σ² of a pass of the brush with a `spread_tone` of 0 to σ²
# with 1 (with a light of 0.4, pairs of seeds)


def _even_stroke(kind, thinner, even_const):
    """The medium with which the pass will lie: max(medium, the thinner); at a non-covering one without a thinner — 0."""
    r_ = float(thinner or 0.0)
    if kind != 'opaque' and r_ <= 0.0:
        return 0.0
    return max(float(even_const or 0.0), r_)


def _stroke_t(preset, width_mm, load, pressure, kind, thinner, even_const, rt, seed, grey):
    """One pass of a node with grey paint: (the canvas, the window of the body of the track)."""
    from .canvas import Canvas
    from .brush import Brush, path_with_pressure
    from .paint import Paint
    sh_ = float(width_mm) * cal.PX_ON_MM
    h_ = Canvas(CANVAS[0], CANVAS[1], ground=cal.GROUND, px_on_mm=cal.PX_ON_MM, cores=1, hints=False)
    k_ = Brush.from_file(os.path.join(cal._PRESETS, preset + '.json'), width=sh_, spread_tone=float(rt))
    yc = CANVAS[1] // 2
    points = path_with_pressure([(STROKE_T[0], yc), (STROKE_T[1], yc)], sh_, pressure=float(pressure), entry=sh_ / 2, convergence=sh_ / 2, seed=seed)
    d_ = {}
    if even_const:
        d_['even_const'] = float(even_const)
    if thinner:
        d_['thinner'] = float(thinner)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        resp_ = h_.stroke(points, Paint((grey,) * 3, kind), k_, layer='node', seed=seed, load=float(load), **d_)
    w = (resp_.width if resp_ and resp_.width else 0) or sh_
    len_ = STROKE_T[1] - STROKE_T[0]
    window = (STROKE_T[0] + len_ // 4, max(0, int(round(yc - w / 4))), STROKE_T[1] - len_ // 4, min(CANVAS[1], int(round(yc + w / 4)) + 1))
    return h_, window


def _measure(h_, window):
    """The σ and the span of the grooves of a window: without light, with a light of `FORCES`."""
    b_ = [h_.grooves(window, light=False)] + [h_.grooves(window, light=True, force=s) for s in FORCES]
    return [r['sigma'] for r in b_] + [r['span'] for r in b_]


def _repaint(sl, c_, pr, k, frame):
    """The colour and the skip of the layer of a pass in the frame (y0, y1, x0, x1) — as at the same pass with paint k times
    lighter (linear light): the colour of the layer — the paint × the tone of the strands, the skip — the colour raised to the
    exponent of the film (`calibration._film`). c_, pr — the arrays of the pass as it lay (outside the frame the paint is not
    measured)."""
    from .paint import _HALF
    y0, y1, x0, x1 = frame
    c0 = c_[y0:y1, x0:x1]
    c2 = c0 * k
    if pr is not None:
        lc = np.log(np.clip(c0, _HALF, 1.0)).sum(axis=-1)
        e = np.where(lc < -1e-9, np.log(np.maximum(pr[y0:y1, x0:x1], 1e-300)).sum(axis=-1) / np.minimum(lc, -1e-9), 0.0)
        sl.skip[y0:y1, x0:x1] = np.exp(e[..., None] * np.log(np.clip(c2, _HALF, 1.0)))
    sl.color[y0:y1, x0:x1] = c2


def _measures(preset, width_mm, load, pressure, kind, r_, ro, rt, seed):
    """One seed: [L][6] — the measure of the pass with all the greys of `LIGHTNESS`."""
    from .paint import to_linear
    h_, window = _stroke_t(preset, width_mm, load, pressure, kind, r_, ro, rt, seed, BASE)
    sl = h_.layers['node']
    c_ = np.array(sl.color[:], np.float32)
    pr = None if sl.skip is None else np.array(sl.skip[:], np.float32)
    sl.color = c_.copy()
    if pr is not None:
        sl.skip = pr.copy()
    field = 40                                       # the light and the measure take the neighbours of the window no farther than a few px
    frame = (max(0, window[1] - field), min(CANVAS[1], window[3] + field), max(0, window[0] - field), min(CANVAS[0], window[2] + field))
    lin = lambda v: float(to_linear(np.array([float(v)], np.float64))[0])
    row = []
    for L in LIGHTNESS:
        if L <= REPAINT:
            _repaint(sl, c_, pr, lin(L) / lin(BASE), frame)
            row.append(_measure(h_, window))
        else:
            row.append(_measure(*_stroke_t(preset, width_mm, load, pressure, kind, r_, ro, rt, seed, L)))
    return row


def measure_node(preset, width_mm, load, pressure, kind, thinner, even_const):
    """A node (a brush with a `spread_tone` of 1): [L][the field of `FIELDS`] — the means over the seeds and the share of the
    tone (the seeds `SEEDS_TONE`). The seeds — `seeds_for` and more by the noise of the mean (`SHARE_NOISE`, `HALF_NOISE`,
    `TOPUP`)."""
    seeds = seeds_for(width_mm)
    n = len(seeds)
    by = [_measures(preset, width_mm, load, pressure, kind, thinner, even_const, 1.0, with_) for with_ in seeds]
    ib = LIGHTNESS.index(BASE)
    while len(by) < TOPUP * n:
        v = np.array([r_[ib][1] for r_ in by])
        if v.std(ddof=1) / math.sqrt(len(v)) <= max(SHARE_NOISE * v.mean(), HALF_NOISE):
            break
        by += [_measures(preset, width_mm, load, pressure, kind, thinner, even_const, 1.0, with_)
               for with_ in range(len(by) + 1, len(by) + n + 1)]
    by = np.array(by)
    ts = [with_ for with_ in SEEDS_TONE if with_ in seeds]          # by: (the seeds, L, 6)
    without = np.array([_measures(preset, width_mm, load, pressure, kind, thinner, even_const, 0.0, with_) for with_ in ts])
    s1 = (by[:len(ts), :, 1] ** 2).mean(axis=0)
    tone = np.where(s1 > 1e-6, (without[:, :, 1] ** 2).mean(axis=0) / np.maximum(s1, 1e-6), 1.0)
    avg, ssigma = by.mean(axis=0), by[:, :, :2].std(axis=0)
    return [[round(float(v), 3) for v in list(avg[i]) + list(ssigma[i]) + [tone[i]]] for i in range(len(LIGHTNESS))]


def seeds_for(width_mm):
    n = next(n for sh_, n in SEEDS_ALONG_WIDTH if float(width_mm) >= sh_)
    return tuple(range(1, n + 1))


def _node(z_):
    return measure_node(*z_)


def _tasks():
    for preset, shh in WIDTHS_MM.items():
        for kind in cal.KINDS:
            for r_, ro in COMBINATIONS:
                if kind != 'opaque' and r_ == 0.0 and ro > 0.0:
                    continue                           # at a non-covering one medium without a thinner does not go
                for sh_ in shh:
                    for nj in PRESSURES:
                        for n_ in LOADS:
                            yield (preset, sh_, n_, nj, kind, r_, ro)


def hash_():
    """The hash of the physics of a single pass, of the light and of the measure of the grooves, of the code of the measure of a
    node with the axes — 16 characters."""
    import hashlib
    h = hashlib.sha256(cal.hash_physics().encode())
    for name in ('light.py', 'eye.py'):
        with open(os.path.join(cal._PACKAGE, name), encoding='utf-8') as f:
            h.update(cal._code_without_words(f.read()).encode())
    from . import canvas
    for f_ in (canvas.Canvas.picture, canvas.Canvas._color, canvas.Canvas.relief, _stroke_t, _measure, _repaint, _measures,
              measure_node, seeds_for):
        src = textwrap.dedent(inspect.getsource(f_))
        src = chr(10).join(ln for ln in src.splitlines() if ln.strip())
        h.update(cal._code_without_words(src, without_import=True).encode())
    h.update(json.dumps([CANVAS, STROKE_T, SEEDS_ALONG_WIDTH, SEEDS_TONE, SHARE_NOISE, HALF_NOISE, TOPUP, WIDTHS_MM, LOADS, PRESSURES,
                         'the tone at every pressure', COMBINATIONS, LIGHTNESS, REPAINT, BASE, FORCES], ensure_ascii=False).encode())
    return h.hexdigest()[:16]


def recompute(processes=16, file_name=FILE, print_=print):
    """To take the table anew (no more than 16 processes) and write it to `file_name`. It answers with the seconds of the
    count."""
    import multiprocessing as mp
    import time
    processes = max(1, min(16, int(processes)))
    h_ = hash_()                       # before the count: the source of the module edited during the count will not break the hash
    tasks = list(_tasks())
    tasks.sort(key=lambda z_: -z_[1] * len(seeds_for(z_[1])))         # the heavy ones — first
    t = time.time()
    with mp.get_context('fork').Pool(processes) as pool:
        numbers = pool.map(_node, tasks, chunksize=2)
    sec = time.time() - t
    by = dict(zip(tasks, numbers))
    presets = {}
    for preset, shh in WIDTHS_MM.items():
        # [kind][the combination (thinner, medium)][width][pressure][load][L][field]; at a non-covering one medium without a
        # thinner does not go — the node there is (0, 0)
        presets[preset] = {'widths_mm': list(shh), 'nodes': [[[[[by[(preset, sh_, n_, nj, kind, r_, ro if (kind == 'opaque' or r_) else 0.0)]
                                                             for n_ in LOADS] for nj in PRESSURES] for sh_ in shh]
                                                          for r_, ro in COMBINATIONS] for kind in cal.KINDS]}
    t_ = {'hash_': h_, 'node_count': len(tasks), 'seconds': round(sec, 1), 'processes': processes,
         'axes': {'load': LOADS, 'pressure': PRESSURES, 'combinations': COMBINATIONS, 'L': LIGHTNESS, 'force': FORCES,
                 'fields': FIELDS},
         'presets': presets}
    for r_, (k0, k1) in _pieces().items():            # the main file — the thinner 0, the others — one file per node
        pp = {p_: {'widths_mm': d_['widths_mm'], 'nodes': [kind[k0:k1] for kind in d_['nodes']]} for p_, d_ in presets.items()}
        d_ = {**t_, 'presets': pp} if r_ == 0.0 else {'hash_': h_, 'thinner': r_, 'presets': pp}
        with open(part(file_name, r_), 'w', encoding='utf-8') as f:
            json.dump(d_, f, ensure_ascii=False, separators=(',', ':'))
    print_(f'texture: {len(tasks)} nodes in {sec:.0f} s on {processes} processes → {file_name} and the parts '
           f'{", ".join(os.path.basename(part(file_name, r_)) for r_ in THINNERS[1:])}')
    _TABLE.clear()
    return sec


def part(file_name, r_):
    """The file of the nodes of a thinner r_: 0 — the main one, `file_name`; the others — `texture_r03.json` …: as one file the
    table is more than 5 MB, and such a one does not go into git."""
    if r_ == 0.0:
        return file_name
    root, tail = os.path.splitext(file_name)
    tag = f'{r_:g}'.replace('.', '')
    return f'{root}_r{tag}{tail}'


def _pieces():
    """{thinner: (the first, after the last) combination of `COMBINATIONS` of its file}."""
    k_ = {}
    for i, (r_, _) in enumerate(COMBINATIONS):
        k_[r_] = (k_.get(r_, (i,))[0], i + 1)
    return k_


# ----------------------------------------------------------------- reading
_TABLE = {}


def table(file_name=FILE):
    if file_name not in _TABLE:
        if not os.path.exists(file_name):
            raise FileNotFoundError(f'grooves_for: there is no table {file_name} — python3 -m brush.texture --recompute')
        with open(file_name, encoding='utf-8') as f:
            t_ = json.load(f)
        already = {p_: len(d_['nodes'][0]) for p_, d_ in t_['presets'].items()}
        for r_ in sorted({r_ for r_, _ in t_['axes']['combinations']}):
            if r_ == 0.0 or all(n == len(t_['axes']['combinations']) for n in already.values()):
                continue                    # the table as one file (taken before Bd-1) — there are no parts
            f_ = part(file_name, r_)
            if not os.path.exists(f_):
                raise FileNotFoundError(f'grooves_for: there is no part of the table {f_} (thinner {r_:g}) — '
                                        'python3 -m brush.texture --recompute')
            with open(f_, encoding='utf-8') as f:
                d_ = json.load(f)
            if d_.get('hash_') != t_.get('hash_'):
                raise ValueError(f'grooves_for: the part {f_} was taken from another physics (hash {d_.get("hash_")}, the main file '
                                 f'{t_.get("hash_")}) — python3 -m brush.texture --recompute')
            for p_, pr in t_['presets'].items():
                pr['nodes'] = [but_ + b_ for but_, b_ in zip(pr['nodes'], d_['presets'][p_]['nodes'])]
        for pr in t_['presets'].values():
            pr['nodes'] = np.asarray(pr['nodes'], np.float64)
        if t_.get('hash_') != hash_():
            warnings.warn(f'grooves_for: the table of the texture was taken from another physics (hash {t_.get("hash_")}, the core '
                          f'{hash_()}) — python3 -m brush.texture --recompute', stacklevel=3)
        _TABLE[file_name] = t_
    return _TABLE[file_name]


def _weights(axes, v, log=False):
    """[(index, weight)] of a linear interpolation along an axis (v is already within the limits)."""
    i, a = cal._index(axes, v, log)
    return [(i, 1.0 - a)] + ([(i + 1, a)] if a > 0 and i + 1 < len(axes) else [])


def _in_limits(name, v, axes, where=''):
    if not (axes[0] - 1e-9 <= v <= axes[-1] + 1e-9):
        near = min(max(v, axes[0]), axes[-1])
        raise ValueError(f'grooves_for: {name} {v:g} is outside the table{where} — it has {axes[0]:g}…{axes[-1]:g}; the nearest — {near:g}')


def _point_fields(t_, preset, sh_, load, pressure, iv, spread, even_const, rt, L):
    """The fields of σ and of the span (`FIELDS` without the tone) at a point. A thinner r lays a pass with medium max(medium,
    r): at the node r — the nodes of medium from r; by `spread_tone` — σ² = σ²(1) · (tone + (1 − tone) · rt²), the tone — its
    own at every node of the pressure."""
    pr = t_['presets'][preset]
    at_ = pr['nodes']
    pressures = tuple(t_['axes']['pressure'])
    result = np.zeros(len(FIELDS) - 1)
    for ir, wr in _weights(THINNERS, spread):
        rn = THINNERS[ir]
        axes = EVEN_AT[rn] if (iv == 0 or rn > 0) else (0.0,)
        ro = min(max(float(even_const or 0.0), rn), axes[-1]) if (iv == 0 or rn > 0) else 0.0
        for io_, wo in _weights(axes, ro):
            k = COMBINATIONS.index((rn, axes[io_]))
            for ish, wsh in _weights(pr['widths_mm'], sh_, True):
                for ig, wg in _weights(LOADS, load, True):
                    for iL, wL in _weights(LIGHTNESS, L):
                        for in_, wn in _weights(pressures, pressure):
                            w = wr * wo * wsh * wg * wL * wn
                            if w:
                                tone = at_[iv, k, ish, in_, ig, iL, -1]
                                m_ = tone + (1.0 - tone) * rt ** 2
                                result += w * at_[iv, k, ish, in_, ig, iL, :-1] * math.sqrt(max(m_, 0.0))
    return result


def _with_light(p_, force):
    """(σ, the span) at a force of the light: σ² = σ₀² + (σ₀.₄² − σ₀²)·(s/0.4)^p, p — by the node 0.8; the span — by the same
    law."""
    if force <= 0:
        return p_[0], p_[3]
    def law(v0, v4, v8):
        d4, d8 = v4 ** 2 - v0 ** 2, v8 ** 2 - v0 ** 2
        if d4 <= 1e-9:
            return math.sqrt(max(v0 ** 2 + max(d8, 0.0) * (force / FORCES[1]) ** 2, 0.0))
        p = float(np.clip(math.log(max(d8, 1e-9) / d4, 2.0), 0.5, 3.0))
        return math.sqrt(max(v0 ** 2 + d4 * (force / FORCES[0]) ** p, 0.0))
    return law(p_[0], p_[1], p_[2]), law(p_[3], p_[4], p_[5])


def _axis_paints(brush, kind, thinner, even_const, color, px_on_mm):
    from .eye import lightness
    preset, sh_ = cal._preset_brushes(brush, px_on_mm)
    if preset not in WIDTHS_MM:
        raise ValueError(f'grooves_for: the brush "{preset}" — the table of the texture is for {", ".join(WIDTHS_MM)}; the '
                         'grooves of this brush — by a test and `c.grooves`')
    _in_limits('width', sh_, WIDTHS_MM[preset], f' "{preset}" (mm)')
    iv = cal._kind(cal._kind_paints(kind, color))
    if color is None:
        raise ValueError('grooves_for: color=… is needed — the σ of the grooves follows the lightness of the paint: on this '
                         'ground a dark one (L 30) ripples almost twice as strongly as a middle one (L 90); give the paint '
                         'of the pass: (r, g, b), a `Paint` or `color(L, C, h)`')
    cal._color(color)                                    # a check of the kind of the colour
    L = float(lightness(np.asarray(tuple(color)[:3], np.float64)))
    rt = float(brush.spread_tone)
    _in_limits('the spread_tone of the brush', rt, (0.0, 1.0))
    return preset, sh_, iv, L, rt


COVERS = 0.2      # an order of σ: a load not below this — a film, not a wipe; lower — only if the order cannot be taken otherwise


def grooves_for(brush, σ=None, load=None, pressure=0.6, kind=None, thinner=None, even_const=None, force=None,
                color=None, light=True, px_on_mm=None):
    """B-5: the grooves of one pass as a number — what `c.grooves` of the body of the track will show after the laying, before
    it.

    With a load (without σ) — a forecast: {'sigma', 'span' — with a light of the force `force` (the default — the working
    0.4), 'σ_no_light', 'span_no_light', 'spread' and 'spread_no_light' — σ over the seed (by that much one pass wanders
    around the mean)}. With an order σ= (with light; `light=False` — without it) — what would give this σ: {'load',
    'even_const', 'thinner'} and the forecast at this point. A given `medium` and `thinner` are not touched — the load is
    chosen (and with a given load — `medium` at a covering one or the thinner); the ones not given: first the load without
    `medium` and thinner (of several — the greatest: it covers more densely); if there is none or it is below 0.2 (`COVERS`:
    a wipe, the ground shows through it) — `medium` (at a covering one), then the thinner: the least ones at which the order
    is taken with a load from 0.2, otherwise — with the greatest load.

    The brush — a preset `flat`, `soft`, `round`, `flat_narrow` (the width in mm or px with `px_on_mm`); `spread_tone` is
    taken from it (0–1). color — the paint of the pass (sRGB, a `Paint` — the kind comes from it too, `color(L, C, h)`), it is
    required. The bench of the table — clean ground (166, 146, 129), 8 px/mm, a pass of 45 mm; over a ground of one's own,
    over paint lying there, in rows — closer to a test. Outside the axes and unreachable — a `ValueError` with the nearest.
    Only a count: it lays nothing."""
    t_ = table()
    preset, sh_, iv, L, rt = _axis_paints(brush, kind, thinner, even_const, color, px_on_mm)
    _in_limits('pressure', float(pressure), PRESSURES)
    force = 0.4 if force is None else float(force)
    _in_limits('force', force, (0.0, FORCES[1]))
    for name, v, axes in (('thinner', thinner, THINNERS), ('even_const', even_const, (0.0, 1.0))):
        if v is not None:
            _in_limits(name, float(v), axes)
    opaque = iv == 0

    def forecast(n_, r_, ro):
        p_ = _point_fields(t_, preset, sh_, n_, float(pressure), iv, r_, ro, rt, L)
        with_, rz = _with_light(p_, force)
        sb = math.sqrt(max(p_[6] ** 2 + (p_[7] ** 2 - p_[6] ** 2) * (force / FORCES[0]) ** 2, 0.0)) if force < FORCES[0] else p_[7]
        return {'sigma': round(float(with_), 2), 'span': round(float(rz), 1), 'σ_no_light': round(float(p_[0]), 2),
                'span_no_light': round(float(p_[3]), 1), 'spread': round(float(sb), 2),
                'spread_no_light': round(float(p_[6]), 2)}

    if σ is None:
        if load is None:
            raise ValueError('grooves_for: give load= (a forecast) or σ= (an order)')
        n_ = _load(load)
        return forecast(n_, float(thinner or 0.0), float(even_const or 0.0))

    target, field = float(σ), ('sigma' if light else 'σ_no_light')
    measure_kind = lambda n_, r_, ro: forecast(n_, r_, ro)[field]
    setka_n = np.exp(np.linspace(math.log(LOADS[0]), math.log(LOADS[-1]), 61))
    setka_p = np.linspace(0.0, 1.0, 41)

    def roots(f, xs):
        """the x where f(x) = the target (linearly between the points of the grid), ascending."""
        v = np.array([f(x) - target for x in xs])
        k_ = []
        for i in range(len(xs) - 1):
            if v[i] == 0 or v[i] * v[i + 1] < 0:
                k_.append(float(xs[i] + (xs[i + 1] - xs[i]) * v[i] / (v[i] - v[i + 1])) if v[i] != v[i + 1] else float(xs[i]))
        if v[-1] == 0:
            k_.append(float(xs[-1]))
        return k_, v + target

    where = f'"{preset}" {sh_:g} mm, pressure {float(pressure):g}, {cal.KINDS[iv]}, the L of the paint {L:.0f}, spread_tone {rt:g}'
    if load is not None:                     # a load is given — to choose the medium or the thinner
        n_ = _load(load)
        if opaque and even_const is None:
            name, f = 'even_const', (lambda x: measure_kind(n_, float(thinner or 0.0), x))
        elif thinner is None:
            name, f = 'thinner', (lambda x: measure_kind(n_, x, float(even_const or 0.0)))
        else:
            raise ValueError('grooves_for: with σ= and load= leave free even_const= (a covering one) or thinner=')
        k_, v = roots(f, setka_p)
        if not k_:
            raise ValueError(f'grooves_for: σ {target:g} L is unreachable with a load of {n_:g} ({where}): {name} 0…1 gives '
                             f'{v.min():.1f}…{v.max():.1f} L; another load — without load=')
        x = k_[0]
        r_ = x if name == 'thinner' else float(thinner or 0.0)
        ro = x if name == 'even_const' else float(even_const or 0.0)
        return dict(load=n_, even_const=round(ro, 3), thinner=round(r_, 3), **forecast(n_, r_, ro))

    r0, ro0 = float(thinner or 0.0), float(even_const or 0.0)
    k_, v = roots(lambda x: measure_kind(x, r0, ro0), setka_n)
    best_known = (k_[-1], r0, ro0) if k_ else None                 # (the load, the thinner, the medium): of the roots — the greatest load
    least, naib = float(v.min()), float(v.max())
    free = [p_ for p_ in (('even_const',) if opaque and even_const is None else ()) + (('thinner',) if thinner is None else ())]
    for name in free:
        if best_known is not None and best_known[0] >= COVERS:
            break
        for x in setka_p[1:]:
            r_, ro = (x, ro0) if name == 'thinner' else (r0, x)
            k_, vv = roots(lambda n_: measure_kind(n_, r_, ro), setka_n)
            least, naib = min(least, float(vv.min())), max(naib, float(vv.max()))
            if not k_ or (best_known is not None and k_[-1] <= best_known[0]):
                continue
            # between the points of the grid it is more exact: the same search over the field itself at the load found
            n_ = k_[-1]
            kk, _ = roots((lambda y: measure_kind(n_, y, ro0)) if name == 'thinner' else (lambda y: measure_kind(n_, r0, y)),
                          np.linspace(max(0.0, x - 0.025), x, 6))
            x = kk[0] if kk else x
            best_known = (n_, x, ro0) if name == 'thinner' else (n_, r0, x)
            if n_ >= COVERS:
                break
    if best_known is not None:
        n_, r_, ro = round(best_known[0], 4), round(best_known[1], 3), round(best_known[2], 3)
        return dict(load=n_, even_const=ro, thinner=r_, **forecast(n_, r_, ro))
    near = least if target < least else naib
    than = ' and '.join(free) or 'load'
    raise ValueError(f'grooves_for: σ {target:g} L{"" if light else " without light"} is unreachable ({where}; chosen was: '
                     f'load{", " + than if free else ""}): the table has {least:.1f}…{naib:.1f} L; the nearest — '
                     f'{near:.1f} L' + ('; more evenly — a wider brush, a softer hair or a lighter paint, closer to the ground'
                                        if target < least else '; more rippled — darker paint, narrower bristle, a lighter hand'))


def _load(load):
    from .tool import LOADS as NAMES
    n_ = NAMES[load] if isinstance(load, str) else float(load)
    _in_limits('load', n_, LOADS)
    return n_


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='python3 -m brush.texture', description=__doc__.split('\n')[0])
    ap.add_argument('--recompute', action='store_true')
    ap.add_argument('--processes', type=int, default=16)
    but_ = ap.parse_args(argv)
    if but_.recompute:
        recompute(but_.processes)
    else:
        t_ = table()
        print(f'texture: hash {t_["hash_"]}, core {hash_()}, nodes {t_["node_count"]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
