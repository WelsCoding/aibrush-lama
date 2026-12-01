"""O-1 (D-1, C-13 of the balance): how many mm of the path what is on the brush will cover — `b.enough(…)`, before laying.

Live paint (`b.pick(color, amount)`) is spent pass by pass; the model learned when to pick more only by a test. Here the
test is on a bench of its own in memory, with a copy of the brush: the brush of the model, its canvas and its journal are
not touched.

Why a bench and not a table. The path of a brush depends not only on the preset and the width: on the load, the pressure,
how much is on the brush and what is on the tips. A table for every brush will not be taken; a series of passes on the
bench — 0.05–0.2 s per pass. The path in mm does not depend on the px of the canvas (R-1: the supply of the pile — in mm;
`flat` 6 mm — 174, 178 and 179 mm at 4, 8 and 16 px/mm), except for a brush narrow on this canvas (24 px and narrower: its
physics holds px — `round_` 3 mm goes 51 mm at 4 px/mm and 132 at 8 and 16).

The bench: clean smooth ground `GROUND`, the scale — of the canvas of the model (`canvas=` or `px_on_mm=`); passes straight
along `stroke_t_mm` (40 mm by default) one after another without picking, each in its own row (the wet of the previous pass
does not lie under the next one); the seed of a series — one for all its passes (`SEEDS`, 12 series). The measure —
`r_.closed` of a pass. The threshold — `share` (0.5 by default) of what the first pass of the same brush closed with a full
fresh load (`pick(…, 1)`) with the same load and pressure. "Enough for N mm" — the path up to the place where the closed of
the passes crosses the threshold: the closed of a pass stands in its middle, between the middles — linearly; up to the
middle of the first — from what a fresh brush closed. The answer — the mean of the series, the spread — their σ.
"""
import math
import warnings

import numpy as np

GROUND = (235, 232, 225)
SEEDS = tuple(7 * s + 3 for s in range(12))     # the seed of a series (the same as in the bench of Acceptance 277 `path12s.py`)
SHARE = 0.5
STROKE_T_MM = 40.0
STROKES_MM = (5.0, 400.0)
TO_MM = 2000.0                                  # not measured further: "it will cover more than 2000 mm"
FIELD_MM = 4.0                                   # from the edge of the bench to the pass, mm
ROWS = 12                                      # rows on one canvas of the bench (further — a new one)


def _px(brush, canvas, px_on_mm):
    if canvas is not None and getattr(canvas, 'px_on_mm', None):
        return float(canvas.px_on_mm)
    if px_on_mm:
        return float(px_on_mm)
    raise ValueError('enough: give canvas= (or px_on_mm=) — the bench lays the passes in px of the canvas, and a brush narrow '
                     'on it (24 px and narrower) holds px: `round_` 3 mm with a full load goes 51 mm at 4 px/mm and 132 at 8')


def _width_px(k_, px):
    return float(k_.width_mm) * px if k_.width_mm is not None else float(k_.width)


class _Stand:
    """The rows of the passes of one series: canvas after canvas, `ROWS` rows each, the brush — its own copy."""

    def __init__(self, brush, px, stroke_t_mm, pressure, load, thinner, seed):
        self.k_, self.px, self.L, self.pressure, self.seed = brush, px, float(stroke_t_mm), pressure, int(seed)
        self.d_ = {}
        if load is not None:
            self.d_['load'] = load
        if thinner:
            self.d_['thinner'] = float(thinner)
        self.sh_ = _width_px(brush, px)
        self.step = max(self.sh_ * 1.6, 3.0 * px)
        self.h_, self.row = None, ROWS

    def stroke_t(self):
        from .canvas import Canvas
        from .path import path_with_pressure
        if self.row >= ROWS:
            field = FIELD_MM * self.px + self.sh_
            self.h_ = Canvas(int(round(self.L * self.px + 2 * field)), int(round(ROWS * self.step + 2 * field)), ground=GROUND,
                           px_on_mm=self.px, cores=1, hints=False)
            self.field, self.row = field, 0
        y = self.field + (self.row + 0.5) * self.step
        self.row += 1
        t_ = [(self.field, y), (self.field + self.L * self.px, y)]
        if self.pressure is not None:
            t_ = path_with_pressure(t_, self.sh_, pressure=float(self.pressure), seed=self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            resp_ = self.h_.stroke(t_, None, self.k_, seed=self.seed, **self.d_)
        return 0.0 if resp_ is None else float(resp_.closed)


def _fresh(brush):
    """The same brush with the same paint at a full fresh load, without anything picked up on the tips."""
    from .tool import Loaded
    from .numbers import _BASKETS
    n_ = brush.with_()
    kr = brush._paint
    n_._paint = Loaded(tuple(kr), np.ones(_BASKETS), np.ones(_BASKETS))
    return n_


def _path(z_, threshold, L, z0):
    """The mm up to the place where the closed crosses the threshold: `z_` — the closed of the passes in order (whether the last one is below the threshold or not)."""
    xs = [0.0] + [(i + 0.5) * L for i in range(len(z_))]
    ys = [z0] + list(z_)
    for i in range(1, len(ys)):
        if ys[i] < threshold:
            a, b = ys[i - 1], ys[i]
            t = (a - threshold) / (a - b) if a > b else 0.0
            return xs[i - 1] + min(max(t, 0.0), 1.0) * (xs[i] - xs[i - 1]), True
    return None, False


def enough(brush, pressure=None, share=SHARE, load=None, stroke_t_mm=STROKE_T_MM, thinner=None,
           canvas=None, px_on_mm=None):
    """O-1: `b.enough(…)` — how many mm of the path the live paint now on the brush will cover — before laying; the brush, the
    canvas and the journal are not touched. Passes along `stroke_t_mm` with this brush, this pressure (None — as a pass by
    points (x, y)) and load (None — of the brush) without picking, until `closed` of a pass falls below `share` of what a
    fresh full brush of the same load closed. The scale — of the canvas (`canvas=` or `px_on_mm=`, required: the bench is in
    px of the canvas). The answer — a dict: 'mm', 'stroke_count', 'spread_mm', 'closed_fresh', 'threshold',
    'closed_passes' (the mean of the series over the passes), 'remaining', 'more' (if it did not run out within `TO_MM`),
    … The reference "Paint on the brush"."""
    from .tool import Loaded
    kr = brush._paint
    if not isinstance(kr, Loaded):
        raise ValueError('enough: the paint on the brush is not live — ' + (
            'the brush is not picked: `b.pick(color, amount)`' if kr is None else
            'picked without an amount (or a pass with a colour): the brush is full on every pass, it will always cover; '
            'live — `b.pick(color, 1)`'))
    if brush.shape == 'palette_knife':
        raise ValueError('enough: the palette knife does not spend paint with its pile — the path is not measured')
    px = _px(brush, canvas, px_on_mm)
    L = float(stroke_t_mm)
    if not (STROKES_MM[0] <= L <= STROKES_MM[1]):
        raise ValueError(f'enough: stroke_t_mm {L:g} — from {STROKES_MM[0]:g} to {STROKES_MM[1]:g}; the nearest — '
                         f'{min(max(L, STROKES_MM[0]), STROKES_MM[1]):g}')
    d_ = float(share)
    if not 0.0 < d_ < 1.0:
        raise ValueError(f'enough: share {share} — from 0 to 1, not including (0.5 — half as rich as a fresh brush)')
    if pressure is not None and not (0.05 <= float(pressure) <= 1.0):
        raise ValueError(f'enough: pressure {float(pressure):g} — from 0.05 to 1; None — as a pass by points (x, y)')
    if thinner is not None and not (0.0 <= float(thinner) <= 1.0):
        raise ValueError(f'enough: thinner {float(thinner):g} — from 0 to 1')
    until = int(math.ceil(TO_MM / L))
    series_all = []                                  # (the bench, the closed of a fresh one, the closed of the passes, the mm or None)
    for seed in SEEDS:
        z0 = _Stand(_fresh(brush), px, L, pressure, load, thinner, seed).stroke_t()
        st, z_, n = _Stand(brush.copy(), px, L, pressure, load, thinner, seed), [], None
        while n is None and len(z_) < until:
            z_.append(st.stroke_t())
            n = _path(z_, d_ * z0, L, z0)[0]
        series_all.append([st, z0, z_, n])
    longer = max(len(with_[2]) for with_ in series_all)     # the closed over the passes — for all the series up to one pass
    for with_ in series_all:
        while len(with_[2]) < longer:
            with_[2].append(with_[0].stroke_t())
    reached = sum(with_[3] is not None for with_ in series_all)
    mm = [until * L if with_[3] is None else with_[3] for with_ in series_all]
    fresh, rows = [with_[1] for with_ in series_all], [with_[2] for with_ in series_all]
    m_ = np.asarray(mm)
    along_strokes = [round(float(v), 4) for v in np.mean(np.asarray(rows), axis=0)]
    with np.errstate(all='ignore'):
        resp_ = {'mm': round(float(m_.mean()), 1), 'stroke_count': round(float(m_.mean()) / L, 2), 'spread_mm': round(float(m_.std()), 1),
             'closed_fresh': round(float(np.mean(fresh)), 4), 'threshold': round(d_ * float(np.mean(fresh)), 4), 'share': d_,
             'closed_passes': along_strokes, 'remaining': brush.remaining, 'stroke_t_mm': L, 'px_on_mm': px,
             'pressure': None if pressure is None else float(pressure), 'seed_count': len(SEEDS)}
    if reached < len(SEEDS):
        resp_['more'] = (f'in {len(SEEDS) - reached} series of {len(SEEDS)} the closed did not fall below the threshold within {TO_MM:g} mm: '
                       f'it will cover more than {TO_MM:g} mm')
    return resp_


class Load(float):
    """O-1: the answer of `load_for` for a brush with live paint — the same number (they lay with it) with the fields of the remainder."""
    enough = enough_mm = on_stroke_t = None

    def __reduce__(self):
        return float, (float(self),)


PX_FORECAST = 8.0                               # the px of the canvas of forecasts without `px_on_mm` (as in the calibration)


def with_remainder(response, brush, pressure, thinner, px_on_mm, length, plan=False):
    """O-1: a forecast (`load_for` — a number, `plan_coverage` — a dict) and the remainder of the brush: for a brush without
    live paint — the answer as it is (bit for bit), otherwise — with the path of the remainder by `enough` with this load
    and pressure. `length` — the mm of the pass (of the row)."""
    from .tool import Loaded
    if length is not None and not float(length) > 0.0:
        raise ValueError(f'length {length} — the mm of the pass (of the row), more than 0')
    if not isinstance(getattr(brush, '_paint', None), Loaded):
        return response
    n_ = response['load'] if plan else float(response)
    h_ = enough(brush, pressure=pressure, load=n_, thinner=thinner or None, px_on_mm=px_on_mm or PX_FORECAST)
    mm = h_['mm']
    if plan:
        response = dict(response, enough_mm=mm, enough=h_)
        if length is not None:
            response['rows_to_refill'] = int(mm // float(length))
        return response
    resp_ = Load(n_)
    resp_.enough, resp_.enough_mm = h_, mm
    if length is not None:
        resp_.on_stroke_t = bool(mm >= float(length))
    return resp_
