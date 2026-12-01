"""The hand by a patch: a ready journal of passes -> the same journal where the passes are led by a hand (Rm-1 — a
brush by control points; Rm-2 — raw points, tools, the tape).

    python3 -m hand.patch input.jsonl output.jsonl [--force 0.15] [--human N] [--grain N] [--force-subject face=0.1 …]
                        [--without-wet] [--tape_band]

Run it from the folder `engine/` (as `python3 -m brush.replay`). The engine is not touched: the output is an ordinary
journal, an ordinary replay lays it, and the replay does not count the hand — the points of a pass lie ready in the row
("core").

The force: 0 — the journal as it is, byte for byte; towards 0.3 the geometry of a pass is wholly the hand's; above — the
hand is wider (there is no ceiling). The number — for the whole journal; `--force-subject name=number` (may be repeated) —
its own force for an object (the field "object" of a row or of the last mark). 'Human' (what is constant at a hand:
right-handed or left-handed, the support, the slope, the reach, the grip) and 'grain' (the stream of chance of this run)
without a key are taken at random, once, are printed and are written into the row of the canvas:
    "arm": {"person": N, "seed": N, "strength": 0.15, "by_object": {…}, "who": "patch"}
The same input, force, human and grain — the same output byte for byte.

The row of a pass by control points that the hand led: instead of "ctrl", "end", "entry", "pressure", "path_seed",
"path_rng", "angle" — "core" (ready points: x, y, the pressure, dt ms, the tilt °, the azimuth rad[, the turn °]) and
"arm_from" — the original intention: the removed fields as they were and the order of the keys of the row. A pass the
hand made in two touches — two rows, the second with "arm_part": 1. By "arm_from" the journal is patched anew (the patch
first returns the rows to the original ones) and at the force 0 returns to the original one.

What is taken out of a row as the intention: the control points (the goals), the bend — by the neighbouring points, the
pressure, the width of the brush (the tolerance of a goal — from it), the look of the end (a stop — the order 'slowly', a
lift and a swipe — 'quickly'), the object and the stage (the interest in the place). The entry, the body and the end of
the pressure — always the ones the model chose: the hand only sways the pressure.
To a pass of the engine the drift of the hand from its intention is added (arcs through the goals) and not the difference
of two passes: a smooth curve through rare control points stays smooth; at a pass of three and more control points the
goals of the hand are taken from the curve of the engine. The time of a step — as at the engine, the hand sways it up to
1.3 times to the power of the force (at a goal it lingers but does not stand). The points of a pass are written rarer
(`RARELY_PX`): without the dropped point the straight line between the neighbours goes from the pass by not more than
0.2 px.

Rm-2 — raw passes and tools. A row with a ready path ("core", "points") — the intention whole: the hand takes a few goals
out of the path (a simplified polyline), leads its own pass to them, and to the written points only that by which the
pass of the hand parted from its own intention is added: the drift, the arc of the lever, the cut of a corner, the
undershoot; the tempo (dt) and the pressure sway around the written ones. The points are as many, the columns of the tilt,
the azimuth and the turn — as the model wrote them; the small form of the path stays its own. The original points — in
"arm_from". The handle `wet_rows` (`--without-wet`) — such rows as they are. A pass by control points with a profile
along the pass ("pressure_along", "rotation_along", "tilt_along", "azimuth_along") is first counted by the points of the
core, as the replay lays them, and goes the same way; with a break-off along the pass (a multiplier of 0) — as it is. The
drift from the written path is limited: not further than 4 mm per unit of force (0.15 — up to 0.6 mm), and at a pass by
control points too.
The tools — their own measure of the force of the hand (`MEASURE`): a brush 1; a palette knife 0.6; a stylus 0.8; a rag 1;
a scraper and a knife 0.5 (a hard edge goes evener than hair). A band of tape (`--tape_band`, off by default) — a small
error of the place and the angle: 2 mm and 2° per unit of force (0.15 — 0.3 mm and 0.3°), the mask is shifted and turned
around its middle, the original one — in "arm_from".
Always as it is: a jab into one point, a set of lines ("lines"), a pass shorter than 0.5 mm.
There are no eyes and no finishing in the patch: the hand does not see the canvas. The state (the warm-up, the fatigue,
the confidence, the attention, the boredom, the courage, the sessions) goes by the journal from pass to pass; a mark of a
stage — a pause. A big journal is read row by row."""
import argparse
import hashlib
import json
import math
import os
import secrets
import shutil
import sys
import time

import numpy as np

_ENGINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ENGINE not in sys.path:
    sys.path.insert(0, _ENGINE)

from .motion import Human, to_points          # noqa: E402
from .alive import Livehand                # noqa: E402

FORCE = 0.15                                  # Den 27.11 00:49 +04: 'By default 0.15'
HEADER = 'arm'                            # the field of the row of the canvas ("hand" is taken by the pressure of the hand)
INTENTION = 'arm_from'                       # the field of a row of a pass: the original fields of the pass
PART = 'arm_part'                           # the field of a row of a pass: the second and the further touch of the same pass
PATCHED = 'arm_fill'                        # the field of a row of a pass: a pass of the finishing of the hand live (Rm-4) — there is no intention of the model behind it
ORDER = {'stop': 0.35, 'lift_off': 0.8, 'swiping': 0.9}
ALONG_STROKE = ('pressure_along', 'load_along', 'rotation_along', 'tilt_along', 'azimuth_along')
V_YADRO = ('pressure_along', 'rotation_along', 'tilt_along', 'azimuth_along')      # these profiles go into the points of the core
REMOVE = ('ctrl', 'end', 'entry', 'pressure', 'path_seed', 'path_rng', 'angle')
_STROKE = ('ctrl', 'points', 'core')
# Rm-2: a tool has its own measure of the force of the hand — a hard edge goes evener than hair, the tape lies almost in place
MEASURE = {'brush': 1.0, 'palette_knife': 0.6, 'stylus': 0.8, 'rag': 1.0, 'scraper': 0.5, 'knife': 0.5}
DRIFT_MM = 4.0                                # further than this many mm per unit of force the hand does not go from the written path
BAND_MM, BAND_GRAD = 2.0, 2.0              # the error of the place and of the angle of the tape per unit of force
RARELY_PX = 0.2                               # the pass of the hand by control points is written with points rarer: without the dropped point
#                                              the straight line between the neighbours goes from the pass by not more than this many px (None — all the points)
STEP_TIME = 1.3                            # by how many times the hand sways the time of a step of a pass by control points (to the power of the force);
#                                              at 2 a flat brush left a nick across the pass at every goal (the stand of 267)
SHORT_MM = 0.5                            # a raw pass shorter — a touch in place, as a jab: as it is
# the name of an object — all the hand knows about the place besides the brush and the stage: a background is written more freely, an eye — more collected
_BACKGROUND = ('background', 'underpaint', 'imprimatura', 'sky', 'fill', 'distance', 'backgr', 'underpaint', 'sky')
_IMPORTANT = ('eye', 'glare', 'accent', 'light', 'face', 'nose', 'mouth', 'thin_map', 'detail', 'highlight', 'eye', 'face', 'detail')


# ---------------------------------------------------------------------------------------------- the pass of the engine
class _Seeds:
    """The seed of a pass of a row, as the replay will take it (`brush.replay._row_seed`, `Canvas.stroke_seed`): "seed";
    without it at a journal with "seeds": "tree" — out of the seed of the sheet, the stage, the object and the points (and
    the count of the rows with the same points above); at the former one — from the number of the row. `on_output` — the
    same count over the rows of the NEW journal: a pass of the hand carries its own "seed" and does not go into the count of
    the replay, so to a row 'as it is' below the replay would give another seed — such a row is written its seed."""

    def __init__(self):
        self.sheet, self.tree, self.replays, self.out = 0, False, {}, {}

    def canvas(self, d):
        self.sheet, self.tree = int(d.get('seed', 0)), d.get('seeds') == 'tree'

    def _key(self, d, txt):
        eh, resp_ = d.get('stage', txt['stage']), d.get('object', txt['object'])
        try:
            t_ = np.ascontiguousarray(d.get('core', d.get('points', d.get('ctrl'))), dtype=np.float64)
        except (TypeError, ValueError):
            return None
        h = hashlib.blake2b(json.dumps([self.sheet, None if eh is None else str(eh), None if resp_ is None else str(resp_),
                                        list(t_.shape)]).encode('utf-8'), digest_size=8)
        h.update(t_.tobytes())
        return int.from_bytes(h.digest(), 'little') >> 1

    @staticmethod
    def _seed(key, n):
        return int.from_bytes(hashlib.blake2b(key.to_bytes(8, 'little') + n.to_bytes(4, 'little'),
                                              digest_size=4).digest(), 'little') & 0x7FFFFFFF

    def seed(self, d, number, txt):
        if 'seed' in d:
            return int(d['seed'])
        if not self.tree:
            return number
        key = self._key(d, txt)
        if key is None:
            return number
        n = self.replays.get(key, 0)
        self.replays[key] = n + 1
        return self._seed(key, n)

    def on_output(self, d, txt):
        key = self._key(d, txt)
        if key is None:
            return None
        n = self.out.get(key, 0)
        self.out[key] = n + 1
        return self._seed(key, n)


def path_engine(d, seed_stroke):
    """The points with which the engine itself lays this row (as at `brush.replay`): x, y, the pressure, dt — px of the journal."""
    from brush import gesture, path_with_pressure
    from brush.path import generator_hoda
    ctrl = np.asarray(d['ctrl'], float)
    if 'path_rng' in d:
        rng = generator_hoda(d['path_rng'])
    else:
        rng = np.random.default_rng([int(d.get('path_seed', seed_stroke)), 7])
    pressure = float(d.get('pressure', 0.85))
    entry = None if d.get('entry') is None else float(d['entry'])
    size = float(d.get('size', 12.0))
    if 'end' in d:
        return np.asarray(gesture(ctrl, size, d['end'], rng, pressure=pressure, entry=entry), float)
    return np.asarray(path_with_pressure(ctrl, size, rng, pressure=pressure, entry=entry), float)


def engine_core(d, seed_stroke):
    """The points of the core of a row with the profiles along the pass, as the replay lays them: the path of the engine,
    the angles of the brush in the hand ("rotation_along", "tilt_along", "azimuth_along"), the pressure along the pass
    ("pressure_along"). A break-off along the pass (a multiplier of 0) — None."""
    from brush.replay import pressure_along, angles_along, sections_touches
    t_ = path_engine(d, seed_stroke)
    if any(d.get(k) is not None for k in ('rotation_along', 'tilt_along', 'azimuth_along')):
        t_ = angles_along(t_, d.get('rotation_along'), d.get('tilt_along'), d.get('azimuth_along'))
    if d.get('pressure_along') is not None:
        t_ = pressure_along(t_, d['pressure_along'])
        if sections_touches(t_, d['pressure_along']) is not None:
            return None
    return np.asarray(t_, float)


def _share(xy):
    s_ = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    return s_ / max(s_[-1], 1e-9)


def _into_limit(dx, dy, limit, drag=None, where=None):
    """The drift (dx, dy) is limited smoothly: not further than `limit` (None — without a limit). `drag` — the memory of the
    eye (`live.Drag`): the mean drift of a pass is corrected by the passes already lying under the path `where`. The
    answer: dx, dy, the lengths of the drift."""
    if drag is not None and len(dx):
        m = np.array([dx.mean(), dy.mean()])
        m2 = drag(where, m)
        dx, dy = dx + (m2[0] - m[0]), dy + (m2[1] - m[1])
    r_ = np.hypot(dx, dy)
    if limit is None:
        return dx, dy, r_
    limit = max(float(limit), 1e-9)
    k_ = np.where(r_ > 1e-9, limit * np.tanh(r_ / limit) / np.maximum(r_, 1e-9), 1.0)
    return dx * k_, dy * k_, r_ * k_


def _sway(Hp, u, g):
    """By how many times the hand sways the pressure at the share of the path u (0–1): around its own mean, at the ends of a pass — 1."""
    body = Hp > 0.5 * Hp.max()
    k_ = np.clip(Hp / max(float(np.median(Hp[body])), 1e-6), 0.6, 1.4)
    u_koncov = np.clip(np.minimum(u, 1 - u) / 0.12, 0, 1)               # the entry and the end — as they are written
    return (1 + (k_ - 1) * u_koncov) ** g


def tempo_hand(hand, rec):
    """By how many times this pass of the hand is longer than its usual pass of the same length (a collected hand is slower,
    a fluent one faster), 0.5–2."""
    f = lambda b: 0.15 + 0.80 * (1 - b) ** 1.6          # noqa: E731 — as `Hand.duration`
    return float(np.clip(f(rec['b']) / f(hand.ch0.tempo), 0.5, 2.0))


def _support(stroke_t, px_mm, u):
    """The intention of the hand — arcs through the goals of the pass (mm) — by points in px at the shares of the path u (0–1)."""
    C_, bend = np.asarray(stroke_t['points'], float), stroke_t['curvature']
    f = np.linspace(0.0, 1.0, 33)
    O_ = np.vstack([_arc(C_[k], C_[k + 1], bend[k], f[(1 if k else 0):]) for k in range(len(C_) - 1)]) * px_mm
    uO = _share(O_)
    return np.column_stack([np.interp(u, uO, O_[:, 0]), np.interp(u, uO, O_[:, 1])])


def attach(H, E, force, limit=None, lead_away=None, tempo=1.0, drag=None, stroke_t=None, px_mm=8.0):
    """The pass of the hand H (px, the columns of the core) is tied to the pass of the engine E: at the force 0 it is the
    pass of the engine, towards the force 0.3 the drift of the hand in full measure, but not further than `limit` px from
    the pass of the engine (None — without a limit). With `stroke_t` (the intention of the hand, mm) to the pass of the
    engine only that by which the hand parted from its own intention is added — by arcs through the goals (as at the raw
    points, `lead`): the smooth curve of the engine between rare control points stays smooth and does not break at the
    goals; without `stroke_t` — the former count: the difference of the pass of the hand and the pass of the engine. The
    pressure — always the profile of the engine (the entry, the body and the end were chosen by the model), the hand only
    sways it around its own mean. The tilt of the handle grows with the force. The time of a pass — as at the engine (the
    paint lies by the time of the touch, and the model chose it), multiplied by `tempo` to the power of the force; along
    the pass the time parts as the hand went (an acceleration, a middle, a braking). `lead_away` — a list: the median of
    the drift, px, goes into it. `drag` — the memory of the eye in px: f(the path, the mean drift) -> the mean drift (the
    passes of one place go together)."""
    g = float(np.clip(force / 0.3, 0.0, 1.0))
    uH, uE = _share(H[:, :2]), _share(E[:, :2])
    Ex, Ey, Ep = (np.interp(uH, uE, E[:, k]) for k in (0, 1, 2))
    out = H.copy()
    Oh, Ou = (Ex, Ey) if stroke_t is None else _support(stroke_t, px_mm, uH).T
    dx, dy, r_ = _into_limit(g * (H[:, 0] - Oh), g * (H[:, 1] - Ou), limit, drag, np.column_stack([Ex, Ey]))
    out[:, 0] = Ex + dx
    out[:, 1] = Ey + dy
    out[:, 2] = np.clip(Ep * _sway(H[:, 2], uH, g), 0, 1)
    if out.shape[1] > 3:
        if stroke_t is None:
            out[:, 3] = H[:, 3] * (float(E[:, 3].sum()) / max(float(H[:, 3].sum()), 1e-9)) * tempo ** g
        else:
            # the time of a step — as at the engine at this share of the path; the hand sways it up to `STEP_TIME` times to
            # the power of the force: at a goal it lingers but does not stand — a standing brush left a seam across the pass
            dt = np.diff(np.interp(uH, uE, np.cumsum(E[:, 3])), prepend=0.0)
            ds = np.hypot(*np.diff(H[:, :2], axis=0).T)
            ρ = (H[1:, 3] / np.maximum(ds, 1e-9)) / max(float(H[1:, 3].sum()) / max(float(ds.sum()), 1e-9), 1e-9)
            dt[1:] *= np.clip(ρ, 1.0 / STEP_TIME, STEP_TIME) ** g
            out[:, 3] = dt * (float(E[:, 3].sum()) / max(float(dt.sum()), 1e-9)) * tempo ** g
    if out.shape[1] > 4:
        out[:, 4] *= g
    if lead_away is not None:
        lead_away.append(float(np.median(r_)))
    return out


def _rarer(t_, tolerance=RARELY_PX):
    """The points of a pass of the hand (px; x, y, the pressure, dt ms, the tilt °, the azimuth rad, the turn °) — rarer:
    those stay without which the straight line between the neighbours goes from the pass further than `tolerance`. The
    measure is one for all the columns, in px of the place: the pressure 0.01 — 0.2 px, the time of a pass 1 ms — 0.3 px,
    the tilt and the turn 1° — 0.3 px, the azimuth 0.04 rad — 0.2 px. The time of the dropped points goes to the next kept
    one: the time of the pass is the same. The hand puts points every 0.4 px — the journal of a still life grew fivefold;
    the core between the points goes by a straight line, and on the picture there is no difference (the stand of the engine
    267: 0.3 out of 255 on average)."""
    A = np.asarray(t_, float)
    n = len(A)
    if tolerance is None or n < 4:
        return A
    t = np.cumsum(A[:, 3])
    weight = [1.0, 1.0, 20.0, 0.3, 0.3, 5.0, 0.3]
    F = np.column_stack([A[:, 0], A[:, 1], A[:, 2] * weight[2], t * weight[3]] + [A[:, k] * weight[min(k, 6)] for k in range(4, A.shape[1])])
    s_ = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(A[:, :2], axis=0).T))])
    hold = np.zeros(n, bool)
    hold[[0, -1]] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        w = ((s_[a + 1:b] - s_[a]) / max(s_[b] - s_[a], 1e-9))[:, None]
        off = np.abs(F[a + 1:b] - (F[a] + w * (F[b] - F[a]))).max(axis=1)
        i = int(np.argmax(off))
        if off[i] > tolerance:
            m = a + 1 + i
            hold[m] = True
            stack += [(a, m), (m, b)]
    idx = np.nonzero(hold)[0]
    B = A[idx].copy()
    B[:, 3] = np.diff(np.concatenate([[0.0], t[idx]]))
    return B


# ---------------------------------------------------------------------------------------------- the intention
def _bends(P):
    """Control points — a smooth curve through them: the bend of a segment = the turn of the tangent between its ends, °."""
    n = len(P)
    touch_map = np.zeros((n, 2))
    touch_map[0], touch_map[-1] = P[1] - P[0], P[-1] - P[-2]
    for i in range(1, n - 1):
        touch_map[i] = P[i + 1] - P[i - 1]
    cor = np.arctan2(touch_map[:, 1], touch_map[:, 0])
    return [math.degrees((cor[j + 1] - cor[j] + math.pi) % (2 * math.pi) - math.pi) for j in range(n - 1)]


def intention_from_lines(d, px_mm):
    P = np.asarray(d['ctrl'], float)[:, :2] / px_mm
    hold = np.concatenate([[True], np.hypot(*np.diff(P, axis=0).T) > 0.05])     # a point repeated in place — not a goal
    P = P[hold]
    if len(P) < 2:
        return None, None
    W = float(d.get('size', 16.0)) / px_mm
    stroke_t = dict(points=[tuple(p) for p in P], curvature=_bends(P), tolerance=float(np.clip(0.3 * W, 0.6, 4.0)),
               pressure=float(d.get('pressure', 0.8)) / 0.8, role=(d.get('object'), d.get('brush', d.get('tool'))))
    return stroke_t, ORDER.get(d.get('end'))


def _simplify(P, tolerance):
    """A raw path — into a few goals: the numbers of the points without which the polyline goes from the path further than the tolerance (mm)."""
    hold = np.zeros(len(P), bool)
    hold[[0, -1]] = True
    stack = [(0, len(P) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        d = P[b] - P[a]
        L = np.hypot(*d)
        Q = P[a + 1:b] - P[a]
        off = np.abs(Q[:, 0] * d[1] - Q[:, 1] * d[0]) / L if L > 1e-9 else np.hypot(*Q.T)
        i = int(np.argmax(off))
        if off[i] > tolerance:
            m = a + 1 + i
            hold[m] = True
            stack += [(a, m), (m, b)]
    return np.nonzero(hold)[0]


def intention_from_wet(A, d, px_mm, width_px):
    """A ready path (the points of the core A: x, y, the pressure, …, px of the journal) — the intention: the goals — a
    simplified polyline (from 0.5 mm and coarser while there are more than ten goals), the bend — by the neighbouring
    goals. The answer: the pass and the numbers of the goal points; None — the hand does not take it."""
    P = A[:, :2] / px_mm
    tolerance = 0.5
    idx = _simplify(P, tolerance)
    while len(idx) > 10:
        tolerance *= 1.6
        idx = _simplify(P, tolerance)
    hold = np.concatenate([[True], np.hypot(*np.diff(P[idx], axis=0).T) > 0.05])
    if not hold[-1] and len(idx) > 2:                  # the pass came back to the start: the end stays a goal, the neighbour goes
        hold[-1], hold[-2] = True, False
    idx = idx[hold]
    if len(idx) < 2 or idx[-1] != len(P) - 1 or (np.hypot(*np.diff(P[idx], axis=0).T) <= 0.05).any():
        return None, None
    C_ = P[idx]
    p = A[:, 2]
    pressure = float(np.median(p[p > 0.5 * p.max()])) / 0.8 if p.max() > 0 else 1.0
    W = width_px / px_mm
    stroke_t = dict(points=[tuple(q) for q in C_], curvature=_bends(C_), tolerance=float(np.clip(0.3 * W, 0.6, 4.0)),
               pressure=float(np.clip(pressure, 0.3, 1.25)), role=(d.get('object'), d.get('brush', d.get('tool'))))
    return stroke_t, idx


def _arc(A, B, curvature, f):
    """The points on the arc from A to B with the tangent turned by `curvature`° at the shares f (as `motion._on_arc`, at once)."""
    Δ = math.radians(curvature)
    if abs(Δ) < 1e-4:
        return A + np.outer(f, B - A)
    chord = B - A
    R = np.hypot(*chord) / (2 * math.sin(Δ / 2))
    θ0 = math.atan2(chord[1], chord[0]) - Δ / 2
    C = A + R * np.array([math.cos(θ0 + math.pi / 2), math.sin(θ0 + math.pi / 2)])
    v = A - C
    c, s_ = np.cos(Δ * f), np.sin(Δ * f)
    return C + np.column_stack([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1]])


def lead(A, idx, stroke_t, pieces, force, px_mm, lead_away=None, tempo=1.0, drag=None):
    """A ready path A (px) through the hand. To every written point only that by which the pass of the hand (the pieces of
    the touch, mm) parted from its own intention is added — by arcs through the goals — at the same share of the path: the
    drift, the arc of the lever, the cut of a corner, the undershoot. The drift grows with the force up to 0.3 and not
    further than `DRIFT_MM`·the force. The pressure sways around the written one (at the ends — as it is written), the time
    of a step — by the pass of the hand around the written one (0.5–2 times) and the whole pass — `tempo` times to the power
    of the force. The points are as many; the columns from the fifth — as they were."""
    g = float(np.clip(force / 0.3, 0.0, 1.0))
    H = np.vstack(pieces)
    P = A[:, :2] / px_mm
    C_, bend = np.asarray(stroke_t['points'], float), stroke_t['curvature']
    n, m = len(P), len(idx) - 1
    s_ = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    j = np.clip(np.searchsorted(idx, np.arange(n), side='right') - 1, 0, m - 1)
    f = (s_ - s_[idx[j]]) / np.maximum(s_[idx[j + 1]] - s_[idx[j]], 1e-9)
    chords = np.hypot(*np.diff(C_, axis=0).T)
    half = np.radians(np.asarray(bend, float)) / 2
    Lc = chords * np.where(np.abs(half) > 1e-4, half / np.sin(np.where(np.abs(half) > 1e-4, half, 1.0)), 1.0)
    cum = np.concatenate([[0.0], np.cumsum(Lc)])
    u = (cum[j] + f * Lc[j]) / max(cum[-1], 1e-9)
    support = np.empty((n, 2))
    for k in range(m):
        here = j == k
        if here.any():
            support[here] = _arc(C_[k], C_[k + 1], bend[k], f[here])
    uH = _share(H[:, :2])
    dx, dy, r_ = _into_limit(g * (np.interp(u, uH, H[:, 0]) - support[:, 0]), g * (np.interp(u, uH, H[:, 1]) - support[:, 1]),
                           DRIFT_MM * force if DRIFT_MM else None, drag, P)
    out = A.copy()
    out[:, 0] += dx * px_mm
    out[:, 1] += dy * px_mm
    out[:, 2] = np.clip(A[:, 2] * np.interp(u, uH, _sway(H[:, 2], uH, g)), 0, 1)
    if A.shape[1] > 3 and np.isfinite(A[:, 3]).all():
        tH = np.cumsum(H[:, 3])
        τ = np.interp(u, uH, tH / max(tH[-1], 1e-9))
        du, dτ = np.diff(u), np.diff(τ)
        ρ = np.where(du > 1e-9, dτ / np.maximum(du, 1e-9), 1.0)
        out[1:, 3] = A[1:, 3] * (np.clip(ρ, 0.5, 2.0) * tempo) ** g
    if lead_away is not None:
        lead_away.append(float(np.median(r_)))
    return out


def lead_away_strip(d, force, r, px_mm):
    """A band of tape with a small error of the place and the angle: the mask is shifted (the σ `BAND_MM`·the force) and
    turned around its middle (the σ `BAND_GRAD`·the force). The answer: the row of the mask, the shift mm, the angle °; an
    empty mask — None."""
    from scipy import ndimage
    from brush.tape import mask_to_row, mask_from_lines
    m_ = mask_from_lines(d['mask'], d['shape'])
    ys, xs = np.nonzero(m_)
    if not len(ys):
        return None
    shift = r.standard_normal(2) * BAND_MM * force                       # mm: in x, in y
    angle = float(r.standard_normal()) * BAND_GRAD * force
    c_ = np.array([ys.mean(), xs.mean()])
    c, s_ = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    M = np.array([[c, s_], [-s_, c]])                                   # from where the pixel of the output is taken: a turn back
    dest = c_ + np.array([shift[1], shift[0]]) * px_mm
    fresh = ndimage.affine_transform(m_.astype(np.float32), M, offset=c_ - M @ dest, order=1, mode='nearest') > 0.5
    return mask_to_row(fresh), (float(shift[0]), float(shift[1])), angle


def _points(d):
    """The ready points of a row ("core" or "points") as an array; None — not numbers or not a table."""
    try:
        A = np.array(d['core'] if 'core' in d else d['points'], dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return A if A.ndim == 2 and len(A) >= 1 else None


def vid_hoda(d):
    """How the hand takes a row of a pass: ('targets', None) — a pass by control points; ('core', None) — control points with
    a profile along the pass; ('wet_rows', None) — ready points; (None, why) — as it is."""
    if 'lines' in d:
        return None, 'lines_set'
    if 'ctrl' in d:
        try:
            c = np.asarray(d['ctrl'], float)
        except (TypeError, ValueError):
            return None, 'jab'
        if not (c.ndim == 2 and c.shape[1] >= 2 and len(c) >= 2 and bool((np.hypot(*np.diff(c[:, :2], axis=0).T) > 1e-6).any())):
            return None, 'jab'
        return ('core' if any(d.get(k) is not None for k in ALONG_STROKE) else 'targets'), None
    return 'wet_rows', None


def _hand(d):
    """The row of Rm-1: a pass of a brush by control points without a profile along the pass (the hand builds the whole path and ties it to the pass of the engine)."""
    return 'tool' not in d and any(k in d for k in _STROKE) and vid_hoda(d)[0] == 'targets'


def tool(d, shapes):
    """What the pass was made with — a name for `MEASURE`: the "tool" of the row, a palette knife (the shape of a brush or the name of a preset) or a brush."""
    if 'tool' in d:
        return str(d['tool'])
    if shapes.get(d.get('brush')) == 'palette_knife' or 'palette_knife' in str(d.get('preset', '')):
        return 'palette_knife'
    return 'brush'


class Interest:
    """The interest in the place (0 — a background, the hand free; 1 — important, the hand collected). Out of the "object"
    and "stage" of a row (its own or of the last mark): the narrower the brushes of an object among the brushes of the
    picture and the later the stage, the more important the place; the name of an object ('background', 'eyes') — a small
    correction. Where there is no object and stage — the former guess: the width of the brush of a pass and the count of
    the marks. It is built by the first pass of the journal (`account` at every row, then `ready`). The width of a pass —
    the "size" of a row, without it — the width of the brush out of its row "def"."""

    def __init__(self, records=None):
        self.Ws, self._along, self._stages, self.marks, self.widths = [], {}, [], 0, {}
        if records is not None:                           # at once: [(the row as a dict, the current stage and object), …]
            for d, txt in records:
                self.account(d, txt)
            self.ready()

    def width(self, d):
        w = d.get('size')
        if w is None:
            w = self.widths.get(d.get('brush'))
        return None if w is None else float(w)

    def account(self, d, txt):
        if 'mark' in d:
            self.marks += 1
        if 'def' in d and isinstance(d.get('brush'), str):
            try:
                self.widths[d['brush']] = float((d['def'] or {}).get('width'))
            except (TypeError, ValueError):
                pass
            return
        if 'lines' in d or not any(k in d and isinstance(d[k], list) and len(d[k]) >= 2 for k in _STROKE):
            return
        w = self.width(d)
        resp_, eh = d.get('object', txt['object']), d.get('stage', txt['stage'])
        if w is not None:
            self.Ws.append(w)
            if resp_ is not None:
                self._along.setdefault(str(resp_), []).append(w)
        if eh is not None and eh not in self._stages:
            self._stages.append(eh)

    def ready(self):
        self.Ws = sorted(self.Ws) or [16.0]
        stages = self._stages
        if all(isinstance(eh, (int, float)) for eh in stages):
            stages.sort()
        self.stages = {str(eh): i / max(len(stages) - 1, 1) for i, eh in enumerate(stages)}
        self.subjects = {resp_: self._spot(float(np.median(w))) for resp_, w in self._along.items()}
        self.marks = max(1, self.marks)
        self._along = None

    def _spot(self, w):
        return float(np.searchsorted(self.Ws, w) / len(self.Ws))            # 0 — the narrowest brush of the picture

    def __call__(self, d, txt, mark):
        w = self.width(d)
        spot = self._spot(self.Ws[len(self.Ws) // 2] if w is None else w)
        resp_, eh = d.get('object', txt['object']), d.get('stage', txt['stage'])
        if resp_ is None and eh is None:
            return float(np.clip(0.75 * (1 - spot) + 0.35 * mark / self.marks, 0, 1))
        word = 0.0
        if resp_ is not None:
            name = str(resp_).lower()
            spot = 0.6 * self.subjects.get(str(resp_), spot) + 0.4 * spot
            word = -0.12 * any(with_ in name for with_ in _BACKGROUND) + 0.12 * any(with_ in name for with_ in _IMPORTANT)
        stage = self.stages.get(str(eh), mark / self.marks) if eh is not None else mark / self.marks
        return float(np.clip(0.75 * (1 - spot) + 0.35 * stage + word, 0, 1))


# ---------------------------------------------------------------------------------------------- the journal
def _line(d):
    return json.dumps(d, ensure_ascii=False)


def _parse(l):
    s = l.strip()
    return json.loads(s) if s and not s.startswith('#') else {}


def _remove(l):
    """A row of the journal after the patch -> the original one: (the row or None — there was no row, whether the hand was in it)."""
    if '"arm' not in l or l.lstrip().startswith('#'):
        return l, False
    d = json.loads(l)
    if PART in d or PATCHED in d:
        return None, True
    if INTENTION in d:
        n_ = d[INTENTION]
        fields = {**{k: v for k, v in d.items() if k != INTENTION}, **n_['fields']}
        return _line({k: fields[k] for k in n_['keys']}), True
    if HEADER in d and ('canvas' in d or 'note' in d):
        return (_line({k: v for k, v in d.items() if k != HEADER}) if 'canvas' in d else None), True
    return l, False


def remove_hand(journal_rows):
    """A journal after the patch -> the original one: the rows with "arm_from" return to the intention (the fields and the
    order of the keys — as they were), the rows "arm_part" and the passes of finishing "arm_fill" (Rm-4) go, out of the row
    of the canvas "arm" goes. A journal without the hand is returned as it is (the same rows)."""
    out, was = [], False
    for l in journal_rows:
        x, b_ = _remove(l)
        was = was or b_
        if x is not None:
            out.append(x)
    return out, was


def _forces(force, force_subjects):
    shared = FORCE if force is None else float(force)
    by = {str(k): float(v) for k, v in (force_subjects or {}).items()}
    if shared < 0 or any(v < 0 for v in by.values()) or not all(map(math.isfinite, [shared, *by.values()])):
        raise ValueError('the force of the hand — a number from 0: 0 — the journal as it is, 0.15 — the default, towards 0.3 the geometry of a pass is wholly the hand\'s')
    return shared, by


def _count(shared, by):
    return dict(hand=0, as_is=0, pieces=0, sessions=0, why={}, force=shared, force_subjects=by, removed=False,
                path_frac={}, tools={}, bands=0, drift_mm=None)


def run_line(d, seed_stroke, hand, txt, interest, mark, shapes, px_mm, shared, by, wet_rows, count, lead_away, eye=None):
    """One row of a pass or of a removal (a dict) through the hand — the common course of the patch and of live writing
    (`hand.live`). The answer: (the new rows as dicts — the first with "arm_from", the further touches with "arm_part";
    None) or (None, why as it is). `txt` — the stage and the object from the last mark, `interest` — `Interest`, `mark` —
    how many marks above, `shapes` — {the name of a brush: the shape}; `count` and `lead_away` (mm) are filled up. `eye`
    (Rm-4, only live) — a function: a pass -> what the hand does otherwise having seen the canvas under the pass (`slow`,
    `truer`, `lighter` for `Livehand.stroke`; it corrects the tolerance in the pass itself)."""
    out = []
    path, why = vid_hoda(d)
    than = tool(d, shapes)
    field = A = None
    if path == 'wet_rows':
        field = 'core' if 'core' in d else 'points'
        A = _points(d)
        if not wet_rows:
            path, why = None, 'raw points off'
        elif A is None or A.shape[1] < 3 or not np.isfinite(A[:, :3]).all():
            path, why = None, 'raw points without pressure'
        elif len(A) < 2 or float(np.sum(np.hypot(*np.diff(A[:, :2], axis=0).T))) < SHORT_MM * px_mm:
            path, why = None, 'jab' if len(A) < 2 else 'short stroke'
    if path is None:
        return None, why
    subject = d.get('object', txt['object'])
    with_ = (by.get(str(subject), shared) if subject is not None else shared) * MEASURE.get(than, 0.5)
    if with_ == 0:
        return None, 'force 0'
    if path == 'core':                               # a profile along the pass: the points of the core as the replay lays them, further — as the raw ones
        try:
            A = engine_core(d, seed_stroke)
        except ValueError:
            A = None
        if A is None or len(A) < 2:
            return None, 'break-off along the stroke'
    hand.force = with_
    idx = order = E = None
    if path == 'targets':
        stroke_t, order = intention_from_lines(d, px_mm)
        if stroke_t is not None:
            E = path_engine(d, seed_stroke)
        if stroke_t is not None and len(stroke_t['points']) >= 3:
            # a curve through rare control points: the goals of the hand — from the smooth curve of the engine and not the
            # control points themselves (arcs through them break at the points, and the pass came out with a kink); the
            # pressure — as the model named it
            along_curve, _ = intention_from_wet(E, d, px_mm, float(d.get('size', 16.0)))
            if along_curve is not None:
                stroke_t = {**along_curve, 'pressure': stroke_t['pressure']}
    else:
        stroke_t, idx = intention_from_wet(A, d, px_mm, interest.width(d) or 16.0)
    pieces = []
    if stroke_t is not None:
        if hand.time_step_away():
            hand.with_.novyi_seans()
            hand.hand.where = None
        stroke_t['interest'] = interest(d, txt, mark)
        pieces, rec = hand.stroke_t(stroke_t, order=order, **(eye(stroke_t) if eye is not None else {}))
        hand.saw(rec)
    if not pieces or not all(np.isfinite(k_).all() for k_ in pieces):
        return None, 'the hand did not lead it'
    limit = DRIFT_MM * with_ * px_mm if DRIFT_MM else None
    drift_px = (lambda where, m: hand.drag(where / px_mm, m / px_mm) * px_mm) if hand.drag is not None else None
    if path == 'targets':
        flat = shapes.get(d.get('brush')) == 'flat'
        base = {k: v for k, v in d.items() if k not in REMOVE}
        if 'seed' not in base:
            base['seed'] = seed_stroke                    # the hair — with the same seed as the pass without the hand had
        time_ = float(E[:, 3].sum()) / max(sum(float(k_[:, 3].sum()) for k_ in pieces), 1e-9) if E.shape[1] > 3 else 1.0
        if len(pieces) > 1:                               # the hand lifted off along the pass: the pieces are its, the time — as at the engine
            pieces, E = [np.column_stack([k_[:, :3], k_[:, 3] * time_, k_[:, 4:]]) for k_ in pieces], None
        for k, piece in enumerate(pieces):
            # at a small force the engine itself turns the flat one; a tool needs no angles of the brush
            t_ = to_points(piece[:, :4] if 'tool' in d else piece if (flat and with_ >= 0.3) else piece[:, :6], px_mm)
            if E is not None and len(t_) >= 3:
                at_ = []
                t_ = attach(np.asarray(t_, float), E, with_, limit, at_, tempo_hand(hand, rec), drift_px, stroke_t, px_mm).tolist()
                lead_away.append(at_[0] / px_mm)
            n_ = dict(base)
            n_['core'] = [[round(v, 3) for v in p] for p in _rarer(t_).tolist()]
            if k:
                n_['seed'] = int(base['seed']) + k
                n_[PART] = k
            else:
                n_[INTENTION] = {'keys': list(d), 'fields': {f: d[f] for f in REMOVE if f in d}}
            out.append(n_)
            count['pieces'] += 1
    else:
        B = lead(A, idx, stroke_t, pieces, with_, px_mm, lead_away, tempo_hand(hand, rec), hand.drag)
        if not np.isfinite(B).all():
            return None, 'the hand did not lead it'
        if path == 'core':
            remove = REMOVE + V_YADRO
            n_ = {k: v for k, v in d.items() if k not in remove}
            n_['core'] = [[round(v, 3) for v in p] for p in B.tolist()]
            if d.get('pressure_along') is not None and 'hand' not in d and 'tool' not in d:
                n_['hand'] = True                         # with a profile of the pressure the pass was laid "the hand leads the pressure" — so it stays
            fields = {f: d[f] for f in remove if f in d}
        else:
            src = d[field]
            n_ = dict(d)
            n_[field] = [[round(v, 3) for v in p[:4]] + list(q[4:]) for p, q in zip(B.tolist(), src)]
            fields = {field: src}
        if 'seed' not in n_:
            n_['seed'] = seed_stroke
        n_[INTENTION] = {'keys': list(d), 'fields': fields}
        out.append(n_)
        count['pieces'] += 1
    count['hand'] += 1
    count['path_frac'][path] = count['path_frac'].get(path, 0) + 1
    count['tools'][than] = count['tools'].get(than, 0) + 1
    return out, None


def _run(source, hand, shared, by, header, wet_rows, tape_band, count):
    """A journal through the hand, row after row. `source()` — a new pass over the rows of the source journal (the hand is
    already not in them); the passes are two: what the journal is (the brushes, the objects, the stages), then the patch
    itself. A generator of the rows of the new journal."""
    interest, txt, is_canvas = Interest(), dict(stage=None, object=None), False
    for l in source():
        d = _parse(l)
        if 'mark' in d:
            txt = {p_: d.get(p_, txt[p_]) for p_ in txt}
        is_canvas = is_canvas or 'canvas' in d
        interest.account(d, txt)
    interest.ready()

    seeds = _Seeds()
    px_mm, shapes, mark, shift, inscribed = 8.0, {}, 0, 0, False
    txt = dict(stage=None, object=None)
    lead_away = []
    if not is_canvas:                                 # a journal without a row of the canvas: the header of the hand — by a note of the first row
        yield _line({'note': 'hand', HEADER: header})
        shift, inscribed = 1, True

    def as_is(l, d, number, own, why):
        count['as_is'] += 1
        count['why'][why] = count['why'].get(why, 0) + 1
        if 'seed' not in d:
            # the tree of the seeds: the replay counts the rows with the same points without its own "seed" — the passes of
            # the hand went out of the count; at a former journal: the seed went from the number of the row, and it is
            # shifted. The seed is written, the row is returned by "arm_from"
            if (seeds.on_output(d, txt) != own) if seeds.tree else bool(shift):
                return _line({**d, 'seed': own, INTENTION: {'keys': list(d), 'fields': {}}})
        return l

    for number, l in enumerate(source(), 1):
        d = _parse(l)
        if not d:
            yield l
            continue
        if 'mark' in d:
            txt = {p_: d.get(p_, txt[p_]) for p_ in txt}
        if 'canvas' in d and not inscribed:
            seeds.canvas(d)
            px_mm = float(d.get('px_per_mm') or px_mm)
            yield _line({**d, HEADER: header})
            inscribed = True
            continue
        if 'def' in d and isinstance(d.get('brush'), str):
            shapes[d['brush']] = (d['def'] or {}).get('shape')
        if 'mark' in d:
            mark += 1
            hand.with_.pause(0.5)
            hand.hand.where = None
        if 'tape' in d and 'mask' in d and 'shape' in d:
            if tape_band and shared > 0:
                fresh = lead_away_strip(d, shared, hand.with_.r, px_mm)
                if fresh is not None:
                    count['bands'] += 1
                    yield _line({**d, 'mask': fresh[0], INTENTION: {'keys': list(d), 'fields': {'mask': d['mask']}}})
                    continue
            yield l
            continue
        if not any(k in d for k in _STROKE):
            yield l
            continue
        seed_stroke = seeds.seed(d, number, txt)
        fresh, why = run_line(d, seed_stroke, hand, txt, interest, mark, shapes, px_mm, shared, by, wet_rows, count, lead_away)
        if fresh is None:
            yield as_is(l, d, number, seed_stroke, why)
            continue
        for n_ in fresh:
            yield _line(n_)
        shift += len(fresh) - 1
    count['sessions'] = hand.with_.session
    if lead_away:
        count['drift_mm'] = tuple(float(v) for v in np.percentile(lead_away, [50, 95]))


def _header(human, grain, shared, by, who, wet_rows, tape_band):
    return dict(person=human, seed=grain, strength=shared, **({'by_object': by} if by else {}),
                **({} if wet_rows else {'raw': False}), **({'tape': True} if tape_band else {}), who=who)


def rewrite(journal_rows, force=FORCE, human=None, grain=None, force_subjects=None, who='patch', wet_rows=True, tape_band=False):
    """The rows of a journal -> (the rows of the new journal, the count, the hand). The rows — without the newline at the
    end. `force` — a number for the whole journal, `force_subjects` — {the object: the force}. `human`, `grain` — None:
    random, once; the chosen ones — in `count['human']`, `count['grain']` and in the row of the canvas. The force 0
    everywhere — the same rows (a journal without the hand — as it is). `wet_rows=False` — the rows with ready points
    ("core", "points") as they are; `tape_band=True` — the tape with an error of the place and the angle."""
    shared, by = _forces(force, force_subjects)
    journal_rows, was_patch = remove_hand([l.rstrip('\n') for l in journal_rows])
    count = _count(shared, by)
    count['removed'] = was_patch
    if shared == 0 and not any(by.values()):
        return journal_rows, count, None
    human = secrets.randbelow(1_000_000) if human is None else int(human)
    grain = secrets.randbelow(1_000_000) if grain is None else int(grain)
    count.update(human=human, grain=grain)
    hand = Livehand(Human(human), grain=grain, force=shared)
    out = list(_run(lambda: iter(journal_rows), hand, shared, by, _header(human, grain, shared, by, who, wet_rows, tape_band),
                         wet_rows, tape_band, count))
    return out, count, hand


def _lines_file(path):
    """The rows of a file without the newline, as `text.split('\\n')`: after the last newline — an empty one."""
    end = False
    with open(path, encoding='utf-8', newline='') as f:
        for l in f:
            end = l.endswith('\n')
            yield l[:-1] if end else l
    if end:
        yield ''


def _write(path, journal_rows):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        for i, l in enumerate(journal_rows):
            f.write(('\n' + l) if i else l)


def rewrite_file(entry, output, force=FORCE, human=None, grain=None, force_subjects=None, who='patch', wet_rows=True, tape_band=False):
    """The same as `rewrite`, from a file into a file row after row: a big journal is not loaded into memory. The answer:
    (the count, the hand). The force 0 and a journal without the hand — the file is copied byte for byte."""
    shared, by = _forces(force, force_subjects)
    count = _count(shared, by)

    def source():
        for l in _lines_file(entry):
            x, b_ = _remove(l)
            count['removed'] = count['removed'] or b_
            if x is not None:
                yield x

    if shared == 0 and not any(by.values()):
        for _ in source():
            pass
        if count['removed']:
            _write(output, source())
        else:
            shutil.copyfile(entry, output)
        return count, None
    human = secrets.randbelow(1_000_000) if human is None else int(human)
    grain = secrets.randbelow(1_000_000) if grain is None else int(grain)
    count.update(human=human, grain=grain)
    hand = Livehand(Human(human), grain=grain, force=shared)
    _write(output, _run(source, hand, shared, by, _header(human, grain, shared, by, who, wet_rows, tape_band),
                               wet_rows, tape_band, count))
    return count, hand


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python3 -m hand.patch', description='The hand by a patch: a journal of passes -> a journal where the passes are led by a hand (a brush and tools, control and raw points). The engine is not touched; the output is laid by an ordinary replay.')
    ap.add_argument('entry', help='journal .jsonl')
    ap.add_argument('output', help='a new journal .jsonl (not the same file)')
    ap.add_argument('--force', type=float, default=FORCE, help='0 — the journal as it is; 0.15 — the default; towards 0.3 the geometry of a pass is wholly the hand\'s; above — wider')
    ap.add_argument('--force-subject', action='append', default=[], metavar='NAME=NUMBER', help='its own force for an object (the "object" of a row or of a mark); may be repeated')
    ap.add_argument('--human', type=int, default=None, help='the number of the hand (what is constant: right-handed/left-handed, the support, the slope, the reach, the grip); without the key — random')
    ap.add_argument('--grain', type=int, default=None, help='the stream of chance of this run; without the key — random')
    ap.add_argument('--without-wet', action='store_true', help='the rows with ready points ("core", "points") — as they are')
    ap.add_argument('--tape_band', action='store_true', help='a band of tape — with a small error of the place and the angle (without the key — as it is)')
    a = ap.parse_args(argv)
    if os.path.abspath(a.entry) == os.path.abspath(a.output):
        ap.error('the input and the output are one file: the journal without the hand is needed to patch it anew')
    by = {}
    for pair in a.force_subject:
        name, sign, value = pair.rpartition('=')
        try:
            by[name] = float(value.replace(',', '.'))
        except ValueError:
            sign = ''
        if not sign or not name:
            ap.error(f'--force-subject {pair!r}: NAME=NUMBER is needed, for example face=0.1')
    t0 = time.time()
    try:
        count, hand = rewrite_file(a.entry, a.output, a.force, a.human, a.grain, by, wet_rows=not a.without_wet, tape_band=a.tape_band)
    except ValueError as e:
        ap.error(str(e))
    if hand is None:
        print(f'{a.output}: the force 0 — ' + ('the hand is removed, the rows are returned to the original ones'
                                             if count['removed'] else 'the journal as it is, byte for byte; the header of the hand is not written'))
        return 0
    zh_ = hand.journal
    print(f'{a.output}: the human {count["human"]}, the grain {count["grain"]}, the force {count["force"]:g}'
          + (', by the objects ' + ', '.join(f'{k}={v:g}' for k, v in count['force_subjects'].items()) if count['force_subjects'] else ''))
    print(f'  the hand: {hand.ch0.line()}')
    all_total = count['hand'] + count['as_is']
    names = {'targets': 'by control points', 'wet_rows': 'by raw points', 'core': 'with a pressure profile'}
    print(f'  passes by the hand {count["hand"]} out of {all_total} ({100 * count["hand"] / max(all_total, 1):.1f} %; the rows {count["pieces"]}): '
          + ', '.join(f'{names[k]} {v}' for k, v in count['path_frac'].items()) + '; '
          + ', '.join(f'{k} {v}' for k, v in count['tools'].items()))
    print(f'  as it is {count["as_is"]}' + (' (' + ', '.join(f'{k} {v}' for k, v in count['why'].items()) + ')' if count['why'] else '')
          + (f', bands with an error of the place {count["bands"]}' if a.tape_band else '')
          + f', sessions {count["sessions"]}, {time.time() - t0:.1f} s')
    if count['drift_mm']:
        print(f'  the drift from the written path: the median {count["drift_mm"][0]:.2f} mm, 95 % of the passes — up to {count["drift_mm"][1]:.2f} mm')
    if zh_:
        b = [z_['b'] for z_ in zh_]
        print(f'  the tempo {np.mean(b):.2f} ({min(b):.2f}–{max(b):.2f}), the fatigue towards the end {zh_[-1]["fatigue"]:.2f}')
    print(f'  the replay: python3 -m brush.replay {a.output} --out sheet.png; the same journal again — the same keys --human, --grain')
    return 0


if __name__ == '__main__':
    sys.exit(main())
