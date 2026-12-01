"""C-5 (C-17 of the balance): the softness of the edge as a number — `edge_for`: which edge (`r_.edge`: the border in mm and
px, the tornness, a word) one pass will give before laying, and what to take for an order of a border — the load, the
pressure and, if need be, the `border` field of the brush.

Why a bench and not a table (the measurement of the Engine 191, 960 points × 3 seeds). The border does not follow one number:
at `soft` 32 over dry paint it grows from a heavy hand to a light one (0.12 → 0.35 mm), over wet paint — the other way and not
monotonically: a load of 0.05–0.1 lays 0.06 mm, 0.2–0.3 — 0.42 mm; wet paint 0.1 thick puts the border out altogether,
0.3–0.4 gives the widest, 0.7 — narrower again. The `border` field of bristle widens the edge (flat 40: 0.25 → 0.62 mm),
round 22 over wet paint gives no more than 0.23 mm. The brush of the model — any, with any fields; a table for every one will
not be taken. So the count is the pass itself on a bench of its own in memory: a pass 0.06–0.15 s; a forecast — 24 seeds (48
where one pass wanders by 0.08 mm and more), 2–7 s; an order — a sweep of the grid over 6 seeds and a check of the best ones
with all of them, over dry paint 20–110 s, over wet paint 70–150 s.

The bench (in mm it is the same at any `px_on_mm`; at 8 px/mm — 600×200 px): clean ground (166, 146, 129), smooth; a pass of
`path_with_pressure` straight, 50 mm (`length=` 10–200), 12.5 mm from the edge, in the middle of the height, with the paint
(40, 40, 60), into the layer 'base', with the brush of the model (a copy of it), the seeds `SEEDS` 101–124. Over wet paint —
under the pass in the same layer a fill: `flat` 5 mm in rows along the course, a step of 3.25 mm, `medium=1`, a pressure of
0.6, with light paint (220, 200, 160), the seeds 50 + the number of the row; the load of the fill — 0.6 (`along_wet=True`) or
by the curve of the wet thickness (`along_wet=` as a number, or a place of the canvas).

The measure — `r_.edge` of a pass (`response.py`: the border — px from 10 to 50 % of the level of the body across the course,
the median of the two sides). The word — the majority over the seeds. Only a count: the canvas, the brush and the journal of
the model are not touched.
"""
import math
import warnings

import numpy as np

GROUND = (166, 146, 129)
PX = 8.0
LENGTH = 50.0                                # the pass of the bench, mm
LENGTHS = (10.0, 200.0)
FIELD_MM = 12.5                              # from the edge of the bench to the pass, mm
HEIGHT_MM = 25.0
PAINT = (40, 40, 60)
FILL = (220, 200, 160)
ROWS_MM = (5.0, 3.25, 5.0, 21.25)           # the width of the `flat` fill, the step of the rows, from the edge of the bench in x, in
                                            # the height — up to the last row (the rows from 5 mm to 21.25 mm)
LOAD_FILL = 0.6                      # `along_wet=True`
FILL_LOADS = (0.15, 0.3, 0.45, 0.6, 0.8, 1.0)   # the curve of the wet thickness (under `along_wet=` as a number)
SEEDS = tuple(range(101, 125))               # a forecast
SEEDS_SEARCH = SEEDS[:6]                      # the sweep for an order
SEEDS_WIDER = tuple(range(101, 149))          # a forecast where one pass wanders by NOISE and more: 48 seeds
NOISE = 0.08                                  # mm σ over the seed — from it the 'noise' in the answer (over wet paint — 0.1–0.2 mm)
LOAD_GRID = (0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.65, 0.85)
GRID_PRESSURE = (0.35, 0.5, 0.65, 0.85)
FIELDS_BORDER = (0.15, 0.3, 0.5, 0.7)          # the `border` field of the brush, if the brush as it is is not enough (in ascending order)
TOLERANCE = (0.04, 0.12)                       # the own goal of the sweep: within max(0.04 mm, 12 %) of the order (the acceptance — 0.08 / 25 %)
WEIGHT_SPREAD = 1.0                          # a point of the sweep is judged by |μ − order| + σ: an even one is better than an exact one
                                            # (over wet paint one pass wanders by 0.1–0.2 mm)
CHECKS = 4                                  # the best points of the sweep that are checked with all `SEEDS`
WITHOUT_PRICE = (0.85, 10.0)                     # Debt-t: closed not below and the tone of the track not farther from the colour of the paint (L) — the edge "without a price"
WET = 1e-3                                 # the wet thickness below which the pass goes over dry paint
_FILL = {}                               # (load, px, length) -> the canvas of the bench (the memory of the process)
_CURVES = {}                                # (px, length) -> [(the load of the fill, the thickness)]


def _px(v, px):
    return float(v) * px


def _canvas(px, len_):
    from .canvas import Canvas
    return Canvas(int(round((float(len_) + 2 * FIELD_MM) * px)), int(round(HEIGHT_MM * px)), ground=GROUND, px_on_mm=px,
                 cores=1, hints=False)


def _window(px, len_):
    """The window of the pass of the bench (x0, y0, x1, y1), px: the middle half of the length, ±1 mm across — there the wet
    thickness is measured."""
    a, b = _px(FIELD_MM, px), _px(FIELD_MM + len_, px)
    yc = _px(HEIGHT_MM / 2, px)
    return (int(a + (b - a) / 4), int(yc - px), int(b - (b - a) / 4), int(yc + px) + 1)


def fill(load, px=PX, len_=LENGTH):
    """The canvas of the bench: None — dry ground; a number — a wet fill with this load (rows along the course). By a copy from
    the memory."""
    import copy
    if load is None:
        return _canvas(px, len_)
    key = (round(float(load), 4), float(px), round(float(len_), 2))
    if key not in _FILL:
        from .brush import Brush
        from .path import path_with_pressure
        from . import calibration as cal
        import os
        h_ = _canvas(px, len_)
        sh_, step, from2, until = (_px(v, px) for v in ROWS_MM)
        k_ = Brush.from_file(os.path.join(cal._PRESETS, 'flat.json'), width=sh_)
        x1 = h_.width - from2
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            y, i = from2, 0
            while y <= until + 1e-6:
                t_ = path_with_pressure([(from2, y), (x1, y)], sh_, pressure=0.6, seed=50 + i)
                h_.stroke(t_, FILL, k_, seed=50 + i, load=float(load), even_const=1, layer='base')
                y, i = y + step, i + 1
        if len(_FILL) >= 16:
            _FILL.pop(next(iter(_FILL)))
        _FILL[key] = h_
    return copy.deepcopy(_FILL[key])


def thickness_stand(load, px=PX, len_=LENGTH):
    """The wet thickness of the fill of the bench under the pass (units of `Layer.thickness`, as in `blending.wet_thickness`)."""
    from .blending import wet_thickness
    return wet_thickness(fill(load, px, len_), _window(px, len_))


def _curve(px, len_):
    key = (float(px), round(float(len_), 2))
    if key not in _CURVES:
        _CURVES[key] = [(n_, thickness_stand(n_, px, len_)) for n_ in FILL_LOADS]
    return _CURVES[key]


def _load_fill(thickness, px, len_):
    k_ = _curve(px, len_)
    t_ = [v for _, v in k_]
    if not (t_[0] - 1e-9 <= thickness <= t_[-1] + 1e-9):
        near = min(max(thickness, t_[0]), t_[-1])
        raise ValueError(f'edge_for: the wet under the pass {thickness:.3f} — the bench lays a fill {t_[0]:.3f}…{t_[-1]:.3f}; '
                         f'the nearest — {near:.3f}' + ('; thinner — the pass is almost over dry paint: along_wet=None'
                                                      if thickness < t_[0] else ''))
    return float(np.interp(thickness, t_, [n_ for n_, _ in k_]))


def _wet_film(along_wet, canvas, spot, layer, px, len_):
    """(the load of the fill of the bench or None, the wet thickness under the pass, where from)."""
    if spot is not None:
        if canvas is None:
            raise ValueError('edge_for: spot= is read with canvas=c')
        from .blending import _wet_of_layers
        sl = _wet_of_layers(canvas, tuple(int(round(v)) for v in spot))
        and_ = layer or 'base'
        t_ = sl.get(and_, (0.0, 0.0))[0]
        if along_wet is not None and along_wet is not True:
            raise ValueError('edge_for: spot= or along_wet= as a number — one of the two')
        if t_ < WET:
            return None, round(t_, 4), f'spot, layer {and_!r}: dry'
        return _load_fill(t_, px, len_), round(t_, 4), f'spot, layer {and_!r}'
    if along_wet is None or along_wet is False:
        return None, 0.0, 'dry_state'
    if along_wet is True:
        return LOAD_FILL, round(thickness_stand(LOAD_FILL, px, len_), 4), 'bench: a fill of 0.6'
    t_ = float(along_wet)
    if t_ < WET:
        return None, 0.0, 'dry_state'
    return _load_fill(t_, px, len_), round(t_, 4), 'thickness'


def zamer_hoda(h_, brush, load, pressure, seed, px=PX, len_=LENGTH, thinner=None, paint=PAINT):
    """One pass of the bench over the canvas `h_` (it lays on `h_`!) — the answer of the pass. The same measures the live one in
    the test of the item."""
    from .path import path_with_pressure
    sh_ = float(brush.width)
    yc = _px(HEIGHT_MM / 2, px)
    t_ = path_with_pressure([(_px(FIELD_MM, px), yc), (_px(FIELD_MM + len_, px), yc)], sh_, pressure=float(pressure), seed=seed)
    d_ = {'thinner': float(thinner)} if thinner else {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return h_.stroke(t_, paint, brush.copy(), seed=seed, load=load, layer='base', **d_)


def _forecast(brush, nz, load, pressure, px, len_, thinner, paint, seeds=SEEDS):
    base = fill(nz, px, len_)
    with_ = base.snapshot()
    k_, r_, words, close, tone = [], [], [], [], []
    for seed in seeds:
        resp_ = zamer_hoda(base, brush, load, pressure, seed, px, len_, thinner, paint)
        base.rollback(with_)
        if resp_ is None or resp_.edge is None:
            k_.append(0.0), r_.append(0.0), words.append('no trace')
            continue
        close.append(float(resp_.closed)), tone.append(float(resp_.color['L']))
        k_.append(float(resp_.edge['border'])), r_.append(float(resp_.edge['tornness'])), words.append(resp_.edge['word'])
    k_ = np.asarray(k_) / px
    if seeds == SEEDS and float(k_.std()) >= NOISE:                # it wanders — the mean is more exact: 48 seeds
        return _forecast(brush, nz, load, pressure, px, len_, thinner, paint, SEEDS_WIDER)
    word = max(set(words), key=lambda w: (words.count(w), w))
    noise = ({'noise': f'one pass wanders by ±{float(k_.std()):.2f} mm: into the border {float(k_.mean()):.2f} comes the mean of passes, '
                   f'while one pass — into ±{2 * float(k_.std()):.2f}; more evenly — over dry paint or with another load'}
           if float(k_.std()) >= NOISE else {})
    price = _price(close, tone, float(k_.mean()), paint, nz is not None) if tone else {}
    return {**noise, **price, 'border_mm': round(float(k_.mean()), 3), 'border_px': round(float(k_.mean() * px), 2),
            'spread_mm': round(float(k_.std()), 3), 'torn_px': round(float(np.mean(r_)), 2), 'word': word,
            'words': {w: words.count(w) for w in sorted(set(words))}, 'seed_count': len(seeds)}


def _price(closed, tone, border, paint, along_wet):
    """Debt-t: what was paid for the edge — the closed and the tone of the body of the track (L of the grey scale, as in
    `r_.color`) against the colour of the paint, and in words. Paler — the tone went from the paint to what lies under the
    pass (the ground of the bench, over wet paint — the fill), whether it became darker or lighter — by both L."""
    from .eye import lightness
    z_, L = float(np.mean(closed)), float(np.mean(tone))
    Lk = float(lightness(np.asarray(paint, np.float64)))
    Ln = float(lightness(np.asarray(FILL if along_wet else GROUND, np.float64)))
    d = (L - Lk) * (1.0 if Ln >= Lk else -1.0)                # > 0 — went to what lies there
    tone_text = (f'the pass is paler than the ordered colour by {abs(d):.0f} L: the track L {L:.0f}, the paint L {Lk:.0f}' if d >= 0.5 else
            f'the tone of the track L {L:.0f}, of the paint L {Lk:.0f}')
    expensive = z_ < WITHOUT_PRICE[0] or d > WITHOUT_PRICE[1]
    word = f'a border of {border:.2f} mm — ' + (f'at a price: closed {z_:.2f}, {tone_text}' if expensive else f'without a price: closed {z_:.2f}, {tone_text}')
    return {'closed': round(z_, 3), 'tone': round(L, 1), 'paler': round(d, 1), 'price': word}


def _load(load):
    from .tool import LOADS as NAMES
    if isinstance(load, str):
        if load not in NAMES or load == 'dry':
            raise ValueError(f'edge_for: the load {load!r} — as a number or {", ".join(k_ for k_ in NAMES if k_ != "dry")}')
        return float(NAMES[load])
    n_ = float(load)
    if not (0.03 <= n_ <= 1.0):
        raise ValueError(f'edge_for: the load {n_:g} — from 0.03 to 1; the nearest — {min(max(n_, 0.03), 1.0):g}')
    return n_


def _tolerance(target):
    return max(TOLERANCE[0], TOLERANCE[1] * target)


def edge_for(brush, border_mm=None, load=None, pressure=None, along_wet=None, canvas=None, spot=None, layer=None,
             field=True, length=None, px_on_mm=None, thinner=None, color=None):
    """C-5: the edge of one pass as a number — before laying; it lays nothing.

    With `load=` (and `pressure=`, 0.6 by default) — a forecast of `r_.edge`: {'border_mm', 'border_px', 'spread_mm' (σ over
    the seed), 'torn_px', 'word' ('soft' / 'hard' / 'torn' — the majority of the seeds), 'words', 'seed_count' (24; where one
    pass wanders by 0.08 mm and more — 48), 'noise' (only then: in words, by how much one pass wanders), 'load', 'pressure',
    'border_brushes' (the field of the brush), 'wet_data': {'thickness', 'from_where'}}; and the price of the edge (Debt-t):
    'closed' (`r_.closed`), 'tone' (L of the body of the track), 'paler' (by how much L the body of the track went from the
    paint to what lies under the pass), 'price' — in words: "a border of 0.50 mm — at a price: closed 0.29, the pass is paler
    than the ordered colour by 80 L: …" or "— without a price: …". The colour — `color=` (without it the paint of the bench
    (40, 40, 60)), under the pass — the ground of the bench or its light fill: on a sheet of one's own the shift of the tone
    is another one, `closed` — the same.

    With an order `border_mm=` — the same at the point where 24 seeds give a border closest to the order, and what to take:
    'load', 'pressure', 'field' — {} or {'border': v} (the field of the brush, if the brush as it is was not enough;
    `field=False` — do not touch), 'brush' — a copy of the brush with this field (lay with it). A pressure is given — only with
    it. Wider or narrower than reachable — a `ValueError` with the nearest and with what to do otherwise (wider than 0.7 mm —
    by a blending: `c.transition`, the recipe "A spot with a falloff").

    The wet under the pass: `along_wet=None` — dry ground; `True` — a fill of the bench with a load of 0.6 (the wet thickness
    ~0.39); a number — the wet thickness of the layer of the pass (units of `Layer.thickness`, as in `blend_for(thickness=)`,
    the bench 0.10…0.72); or `canvas=c, spot=(x0, y0, x1, y1)` — the thickness of the wet layer of the pass `layer=`
    ('base' by default) at the place; the canvas is only read. A pass takes the wet of its own layer only: the wet in other
    layers does not change the border.

    The bench — `brush/edge.py`: a straight pass of 50 mm (`length=`), smooth ground, the wet — even rows of one paint along
    the course. Its own path, grain, grooves of the place — closer to `c.test`."""
    px = float(canvas.px_on_mm) if (canvas is not None and canvas.px_on_mm) else float(px_on_mm or PX)
    len_ = LENGTH if length is None else float(length)
    if not (LENGTHS[0] <= len_ <= LENGTHS[1]):
        raise ValueError(f'edge_for: the length of the pass {len_:g} mm — the bench {LENGTHS[0]:g}…{LENGTHS[1]:g} mm; the nearest — '
                         f'{min(max(len_, LENGTHS[0]), LENGTHS[1]):g}')
    if pressure is not None and not (0.05 <= float(pressure) <= 1.0):
        raise ValueError(f'edge_for: the pressure {float(pressure):g} — from 0.05 to 1; the nearest — {min(max(float(pressure), 0.05), 1.0):g}')
    if thinner is not None and not (0.0 <= float(thinner) <= 1.0):
        raise ValueError(f'edge_for: the thinner {float(thinner):g} — from 0 to 1')
    paint = PAINT if color is None else tuple(int(round(float(v))) for v in tuple(color)[:3])
    nz, thickness, from_where = _wet_film(along_wet, canvas, spot, layer, px, len_)
    wet_data = {'thickness': thickness, 'from_where': from_where}
    own_paint = float(getattr(brush, 'border', 0.0) or 0.0)

    def result(p_, k_, n_, nj, field_out):
        p_.update(load=round(float(n_), 4), pressure=float(nj), border_brushes=round(float(getattr(k_, 'border', 0.0) or 0.0), 3),
                 wet_data=dict(wet_data), field=dict(field_out))
        return p_

    if border_mm is None:
        if load is None:
            raise ValueError('edge_for: give load= (a forecast) or border_mm= (an order)')
        n_ = _load(load)
        nj = 0.6 if pressure is None else float(pressure)
        return result(_forecast(brush, nz, n_, nj, px, len_, thinner, paint), brush, n_, nj, {})
    if load is not None:
        raise ValueError('edge_for: with border_mm= do not give a load — it is being chosen (a pressure — you may)')
    target = float(border_mm)
    if not (0.0 < target <= 5.0):
        raise ValueError(f'edge_for: the border {target:g} mm — above 0 (mm, from 10 to 50 % of the body across the course)')
    pressures = (float(pressure),) if pressure is not None else GRID_PRESSURE
    brushes = [(brush, {})]
    if field and getattr(brush, 'shape', '') != 'palette_knife':
        brushes += [(brush.with_(border=v), {'border': v}) for v in FIELDS_BORDER if v > own_paint + 1e-6]
    points, verified, checked = [], [], set()       # the points: (the score, μ, σ, the i of the brush, the load, the pressure)
    for i, (k_, _) in enumerate(brushes):
        for n_ in LOAD_GRID:
            for nj in pressures:
                p_ = _forecast(k_, nz, n_, nj, px, len_, thinner, paint, SEEDS_SEARCH)
                if p_['word'] != 'no trace':
                    μ, σ = p_['border_mm'], p_['spread_mm']
                    points.append((abs(μ - target) + WEIGHT_SPREAD * σ, μ, σ, i, n_, nj))
        if not points:
            continue
        if not any(t_[3] == i and abs(t_[1] - target) <= _tolerance(target) for t_ in points) and i + 1 < len(brushes):
            continue                                 # this brush does not reach — wider by the field
        for score, μ, σ, j, n_, nj in sorted(points)[:CHECKS]:     # the best ones — with all the seeds; the brush that reached — without wider
            if (j, n_, nj) in checked:
                continue
            checked.add((j, n_, nj))
            p_ = _forecast(brushes[j][0], nz, n_, nj, px, len_, thinner, paint)
            verified.append((abs(p_['border_mm'] - target) + WEIGHT_SPREAD * p_['spread_mm'], p_, j, n_, nj))
            if abs(p_['border_mm'] - target) <= _tolerance(target) and p_['spread_mm'] <= max(0.05, 0.2 * target):
                break
        _, p_, j, n_, nj = min(verified, key=lambda t_: t_[0])
        if abs(p_['border_mm'] - target) <= max(0.08, 0.25 * target):
            k_, field_out = brushes[j]
            p_ = result(p_, k_, n_, nj, field_out)
            p_['brush'] = k_.copy()
            return p_
    if not points:
        raise ValueError('edge_for: the pass leaves no trace at any load and pressure of the grid — the brush or the paint?')
    _, μ, σ, i, n_, nj = min(points, key=lambda t_: abs(t_[1] - target))     # the nearest without the weight of the spread — also with 24 seeds
    if (i, n_, nj) not in checked:
        verified.append((0.0, _forecast(brushes[i][0], nz, n_, nj, px, len_, thinner, paint), i, n_, nj))
    _, p_, i, n_, nj = min(verified, key=lambda t_: abs(t_[1]['border_mm'] - target))   # the nearest — checked with 24 seeds
    if abs(p_['border_mm'] - target) <= max(0.08, 0.25 * target):   # what is checked is within the tolerance of the order — the order, not an error
        k_, field_out = brushes[i]
        p_ = result(p_, k_, n_, nj, field_out)
        p_['brush'] = k_.copy()
        return p_
    field_out = brushes[i][1]
    than = (f'pressure {pressures[0]:g}' if len(pressures) == 1 else 'a pressure of 0.35…0.85') + ', a load of 0.05…0.85' + (
        f', the border field up to {max(own_paint, FIELDS_BORDER[-1]):g}' if field and len(brushes) > 1 else ', the field of the brush as it is')
    if target > p_['border_mm']:
        advice = ('; wider with one pass is impossible — by a blending over it: `c.transition` (the recipe "A spot with a falloff")'
                 + ('' if field or own_paint >= FIELDS_BORDER[-1] else ', or field=True — wider by the field of the brush'))
    else:
        advice = '; narrower — a heavier hand (a bigger load), with bristle without a border, over dry or dried-off paint'
    pk = field_out
    near = (f'{p_["border_mm"]:.2f} ± {p_["spread_mm"]:.2f} mm (the load {n_:g}, the pressure {nj:g}' + (f', the border field {pk["border"]:g}' if pk else '')
            + (f'; closed {p_["closed"]:.2f}' if 'closed' in p_ else '') + ')')
    wet = '' if nz is None else f', over wet paint {thickness:.2f}'
    raise ValueError(f'edge_for: the border {target:g} mm is unreachable ({than}{wet}): the nearest — {near}' + advice)
