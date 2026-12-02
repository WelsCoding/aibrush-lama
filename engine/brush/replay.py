"""Replay of a journal of passes:

    python -m brush.replay journal.jsonl --out sheet.png

A row of the journal is JSON:
    {"layer": "ground", "size": 7.8, "color": [138, 158, 128], "ctrl": [[x, y], ...], "opacity": 1.0}
From ctrl a path is built with the pressure 'entry — body — exit'. Optional fields of a row:
"colors" — several paints on the brush: [[r, g, b, share], ...] or [[[r, g, b], share], ...] (instead of "color");
"layout" — the layout of the paints: "bands", "row", "mix", "tip", "mixed_in" (Nt-5: a mixture of paints on the brush); "load" — the load: "wipe", "usual",
"impasto_" or a number; "wipe": true — to wipe the brush before the pass (otherwise it carries what it has picked up with the previous
pass of the same brush); "end" — the end of the pass: "lift", "break_off", "stop_", "smudge_"; "mix_below": true —
to mix with the wet paint of the layers below too; "level" — 0–1: the covering paint is fluid — behind the pile it closes into an even layer without grooves, and with the laid wet paint of its own layer, edge to edge or overlapping, it merges without a slit (item 15, K4: the seam of two fluid passes is decided whole — edge to edge and overlapping it closes over the whole length, the gap left by the hand stays a gap; with a pass without "level" it does not close; the rim at the priming as it has lain; K7: the loading of "colors" in bands with "level" — the film is even, the bands of paints separate, the border 1–3 px); "ridges" — 0–1: a brush with paint, with a light hand, lays onto the crests of the laid paint and skips the hollows (item 13); "reserve" — a dry break-off (item 17): over how many widths of the brush the paint lasts, above zero — the pass begins dense and tears into islands; "touch" — the touch of a flat brush: 1 — flat, 0 — on the edge; "seed", "preset" (a name from the presets folder or a path to a .json),
"paint" — the kind of paint: "opaque" (so without the field), "semi_opaque", "transparent", "glazing_" (a cloudiness of 0) or a cloudiness of 0–1;
"pressure" (the pressure of the body 0–1), "dry" (to dry it out this much before the pass);
"pressure_along" — the pressure along the pass: [[share of the path 0–1, multiplier ≥ 0], ...], the shares strictly ascending; the pressure of the points
of the path (after "end"/"pressure") is multiplied by the profile over the share of the path gone, between the knots by the straight
(`brush.path.pressure_along`, the same count as at the analyser); null — as without the field; a multiplier of 0 — the brush above the canvas:
there is no track and no load, and after it the brush enters anew (`brush.path.sections_touches`, 11zh);
with the field the hand drives the pressure (K8.1): a flat brush laid flat touches with the width by the very pressure — set weakly it sits down
with the middle of the ferrule and opens up to the whole width by a pressure of 0.55 (`Canvas.stroke(…, pressure_hand=True)`); without the field — as it was;
"hand": false with the field — the hand does not drive the pressure (Nt-2: so the journal writes the pass of `pressure_along(…)` with the control points, when
`Canvas.stroke` was called without `pressure_hand=True`); "hand": true — the hand drives it without the field too;
"tool" — the removal of wet paint along the pass (K8.4), the row lays no paint: "rag" (a clump of cloth "size" px: a thin tone and
the bands of threads and folds along the pass) or "scraper" (an edge "size" px across the pass: down to the priming, a roll behind the ends of the edge,
a clump on the lift), or "stylus" (K-14a: a round hard end of a diameter of "size" px scratches a groove — the wet is
pushed apart into rolls at the sides, the volume is the same; from a pressure of 0.8 — down to the dry or the priming, weaker — a groove in the paint; it takes no
seed); the path and the pressure — as at a pass, "layer" — this layer only; it does not touch the dry (`Canvas.remove`);
"knife" (M-3, `Canvas.press`) — an edge "size" px flat cuts away the dried and the wet above the plane of the blade; "depth" — mm,
deeper than this under the highest point under the knife the blade does not sit down over the pass (without the field — the pressure drives the depth);
"medium" — 0–1 (G-1): paint with a thinner — thinner, more transparent, it flows (the grooves close up at a non-covering one too), the dry break-off
"reserve" stretches longer; with "load": "dry" and 0 — an error of the journal; without the field — thick, as it was;
"fibers" — 0–1 (K6), only with "load": "dry" (with another load — an error of the journal): the pile of a half-empty brush is combed out — the body of the pass is dense, the edge tears into fibres
along the pass, the gaps long along the pass; without the field — as it was (clots);
"load_along" — the giving of paint along the pass (K5), only at a soft brush: [[share of the path 0–1, multiplier 0–1], ...], the shares strictly
ascending, between the knots by the straight; the hand releases the brush — the track of the same width and with the same border, the film thinner by so many
times (the tone goes down along the pass without a change of the pressure and the width; a released brush does not spend paint and does not take off the wet); with the field, even with ones, the film lies on the path of a hair
(on an arc the inner side of the track is not thicker than the outer), the drift of the stop and the clot go by the giving — a pass in a circle and in a spiral too; null — as without the field; at bristle
and together with the break-off of the brush ("pressure_along" with a multiplier of 0) — an error with the number of the row;
"entry" — the length of the entry of the pressure, px of the journal; "angle" — at a jab from one point the direction of the brush, degrees from the x axis (11zh).
The brush in the hand along the pass (K1) — fields in the form of "pressure_along": [[share of the path 0–1, degrees], ...], the shares strictly ascending,
between the knots by the straight, null — as without the field; the units — degrees everywhere:
"rotation_along" — the turn of the brush in the fingers from the direction of the pass: 0 — the brush across the pass (with its wide side), 90 — on the edge
along the pass; the angle is held from the pass on an arc too; "tilt_along" — the tilt of the handle, 0–85 (0 — upright): the strands stretch behind the brush
further (the law of the core, `laying`); "azimuth_along" — where the handle is tilted to, from the direction of the pass (0 — the strands stretch
back along the pass, as without the field). The translation into the columns of the core (x, y, pressure, dt, tilt °, azimuth rad, rotation ° from the x axis) —
`angles_along`; at a jab from one point there is no pass — there it is "angle", the fields along the pass do not act. If at least one field is there — the brush has
the turn held by the hand: the turning of a flat brush after the pass with a lag is gone (with "rotation_along" without the field — 0 over the whole pass).
The brush is one for every pair of 'preset, size': its dirt passes from pass to pass while there is no "wipe". The row {"canvas": [width, height], "ground": [r, g, b]} sets the canvas
(if it stands before the first pass), the row {"dry": 0.5} — to dry everything out, {"set": 0.5} — to let it set, {"wet": 1.0} —
to soak the dry (M-3, `Canvas.soften`);
for all of them there may be "layer" and "area": [x0, y0, x1, y1] (the coordinates of the journal: multiplied by the scale). The row {"tape": name, "shape": [w, h],
"mask": …} — a tape of adhesive tape (N-3, `Canvas.tape`; the mask — zlib(packbits) in base64, at a scale — by the nearest pixel; "layer",
"height" mm), {"untape": name or null} — to take it off (`Canvas.remove_tape`). "set" in a row of a pass — to set everything before the pass.
Raw points of the path (K2) — "points": [[x, y, pressure, dt, tilt, azimuth, rotation], …] instead of "ctrl": the path as it is — a polyline
by the points themselves (the angle stays an angle), the pressure and the angles between the points by the straight, there is no entry, no exit and no default pressure.
The columns — from three (x, y, pressure 0–1), the same number at every point: dt — ms per step from the previous point in px of the journal (absent or
null — 1 ms per px), the tilt of the handle — degrees 0–85, the azimuth — where the handle is tilted to, degrees from the direction of the pass (0 — the strands stretch back
along the pass, as without the column), the rotation — degrees on the canvas from the x axis, as "angle" (the direction of the brush, its wide side
across it; between the points — by the shortest arc; without the column a flat brush turns after the pass by itself). One point — a jab; a point repeated in place — a standing. "ctrl", "end", "entry", "pressure", "angle"
with "points" — an error with the number of the row; "pressure_along" multiplies the pressure of the points, the field of K1 replaces its own column (the others —
as the hand has given). In Python the same — `Canvas.stroke(points_journal(points, scale, brush.lag * width), …)`; its own points of the core by a polyline — `Canvas.stroke(points, …, polyline=True)`.
Finishing (K3): `--save sheet.npz` writes everything the next pass depends on — the canvas, the brushes (the exact width and dirt of each), the scale, the seed, the preset and
the number of the last row laid; `--from sheet.npz [--start N]` takes this state and lays the rows of the journal from the number N
(the number of the row of the file, as in the error messages; without `--start` — from the row after the saved one). A journal in two goes —
the same pixels and the same `.npz` as the journal whole. In Python — `load_state`, `repeat(…, state=, start=)`,
`save_state`.
Checkpoints (1g): without `--from` the replay writes the state into the folder `<name of --out>.points/` (`--checkpoints`) before
the mark of a new stage, once every `--every-sec` seconds (300), every `--every` passes and at the end; it prints the progress and how much is
left. `--resume` — from the nearest point by which the journal has not changed (after a break and after an edit of a row), the result bit for
bit as from the beginning. In the folder — the last point of each stage and up to 12 intermediate ones as a ladder (denser at the end of the journal),
not more than `--checkpoints-max` GB (2); the excess goes away by itself (first the intermediate ones, the furthest from the end), by a row into stderr; `--save` — a hard link to the point of the end. In Python — `assemble`."""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import warnings
from dataclasses import asdict

import numpy as np

from .brush import Brush, path_with_pressure, gesture, pressure_along, sections_touches, polyline, jab, _window
from .path import generator_hoda
from .canvas import Canvas, Emptystroke
from .soft import recoil_along
from .paint import Paint
from .tool import hint

from . import scale as mm_

_HINTS = False      # 5b: the replay keeps silent (the stand of the hints turns them on here)
_BELOW = {}              # M-7: of the passes of this run that at a scale < 1 lay below the setting: {'soft': n, 'narrow_band': n}
from .journal import PHYSICS, difference_physics, previous_scraper, previous_turnaround, previous_stylus, _mark_medium, s_metkoi_mediuma

# E-7: the fields of the rows of the journal. A row with an unfamiliar field — an error with the number of the row and the nearest name; in a journal without
# the header "physics" (written before the built-in journal) — a warning, the field is skipped, as before.
FIELDS_CANVAS = {'canvas', 'ground', 'px_per_mm', 'grain', 'physics', 'seed', 'seeds', 'arm'}      # 'arm' — Rm-1: who and with which hand led the passes (`hand/patch.py`); the replay does not read it
FIELDS_INTENTIONS = {'stage', 'object', 'intent'}
FIELDS_STROKE = {'lines', 'layer', 'size', 'color', 'colors', 'ctrl', 'points', 'core', 'opacity', 'layout', 'load', 'wipe', 'end',
              'mix_below', 'level', 'ridges', 'reserve', 'touch', 'seed', 'preset', 'paint', 'pressure', 'dry', 'set',
              'pressure_along', 'tool', 'fibers', 'load_along', 'entry', 'angle', 'rotation_along', 'tilt_along',
              'azimuth_along', 'brush_tone', 'stripe', 'stripe_len', 'brush', 'hand', 'path_seed', 'path_rng', 'medium',
              'swatch', 'depth', 'arm_from', 'arm_part', 'arm_fill'} | FIELDS_INTENTIONS      # 'arm_from', 'arm_part' — Rm-1: the intention of a pass that the hand has led; 'arm_fill' — Rm-4: a pass of the finishing of the hand; the replay does not read them
FIELDS_DRYING = {'dry', 'set', 'wet', 'layer', 'area'} | FIELDS_INTENTIONS
FIELDS_LAYERS = {'layer_drop', 'layer_order'} | FIELDS_INTENTIONS
FIELDS_BANDS = {'tape', 'shape', 'mask', 'layer', 'height', 'untape', 'arm_from'} | FIELDS_INTENTIONS   # N-3: the adhesive tape — the tape and the taking off
FIELDS_BRUSHES = {'brush', 'def', 'wipe', 'dirt', 'pick', 'colors', 'paint', 'layout', 'pick_linear', 'pick_cover', 'pick_medium', 'swatch', 'left'} | FIELDS_INTENTIONS
FIELDS_PALETTE = {'palette', 'color', 'paint'} | FIELDS_INTENTIONS     # M-1: the mixing of the palette
FIELDS_LOAD = {'load_brush', 'wipe', 'rinse', 'color', 'colors', 'paint', 'swatch', 'amount', 'layout'} | FIELDS_INTENTIONS   # D-1: the live paint of the brush
NE_S_YADROM = ('ctrl', 'points', 'end', 'entry', 'pressure', 'angle', 'pressure_along', 'path_seed', 'path_rng') + ('rotation_along', 'tilt_along', 'azimuth_along')
FREE = ('mark', 'note', 'saved')      # the rows that the replay does not execute: the fields in them — any

_PRESETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'presets')


def _brush(name, size, cache, tone_brushes=None, scale=1.0):
    key = (name, round(size, 2)) if tone_brushes is None else (name, round(size, 2), float(tone_brushes))
    if key not in cache:
        if name is None:
            name = 'flat' if size >= 20 else 'flat_narrow'
        path = name if name.endswith('.json') else os.path.join(_PRESETS, name + '.json')
        replacements = {} if tone_brushes is None else {'tone_brushes': float(tone_brushes)}       # 11a: the field of the journal "brush_tone"
        k_ = Brush.from_file(path, width=size, **replacements)
        if scale != 1.0 and k_.step_mm is None:      # D-8: the step of the pile of a preset — px of the journal, as "size"
            k_.step = float(k_.step) * scale
        cache[key] = k_
    return cache[key]


FIELDS_ANGLES = ('rotation_along', 'tilt_along', 'azimuth_along')


def _profile_angle(profile, where, limit=None):
    """The profile of an angle along the pass — [[share of the path, degrees], …]: the shares 0–1 strictly ascending, the degrees — finite,
    with a limit (min, max) — within it. The answer — an array (n, 2) or None. A bent one — a ValueError with `where` at the start."""
    if profile is None:
        return None
    try:
        p_ = np.asarray(profile, dtype=np.float64)
    except (TypeError, ValueError):
        p_ = None
    if p_ is None or p_.ndim != 2 or p_.shape[1] != 2 or len(p_) < 1 or not np.isfinite(p_).all():
        raise ValueError(f'{where}: a list of pairs [share of the path, degrees]')
    if (p_[:, 0] < 0).any() or (p_[:, 0] > 1).any():
        raise ValueError(f'{where}: the share of the path is outside 0–1')
    if (np.diff(p_[:, 0]) <= 0).any():
        raise ValueError(f'{where}: the shares of the path are not ascending')
    if limit is not None and ((p_[:, 1] < limit[0]).any() or (p_[:, 1] > limit[1]).any()):
        raise ValueError(f'{where}: the degrees are outside {limit[0]:g}–{limit[1]:g}')
    return p_


def _stroke_t_points(xy):
    """The direction of the pass at every point of a polyline, radians without jumps: the mean of the neighbouring segments; at points standing
    in place — the direction of the nearest segment with a length."""
    d = np.diff(xy, axis=0)
    exists = np.hypot(d[:, 0], d[:, 1]) > 1e-6
    if not exists.any():
        return np.zeros(len(xy))
    cor = np.arctan2(d[:, 1], d[:, 0])
    number = np.arange(len(d))
    k_blizh = np.where(exists, number, -1)
    np.maximum.accumulate(k_blizh, out=k_blizh)                  # an empty segment takes the direction of the previous one
    first_idx = int(np.argmax(exists))
    k_blizh[k_blizh < 0] = first_idx
    cor = np.unwrap(cor[k_blizh])
    return np.concatenate([[cor[0]], 0.5 * (cor[:-1] + cor[1:]), [cor[-1]]])


def angles_along(points, rotation=None, tilt_val=None, azimuth=None):
    """K1, the fields of the journal "rotation_along", "tilt_along", "azimuth_along": the profiles [[share of the path, degrees], …] -> the columns of
    the core (tilt °, azimuth rad, rotation ° from the x axis) at the points of a pass (x, y, pressure, dt). The share of the path — by the length of the polyline
    of the points, as at `pressure_along`; between the knots by the straight. The rotation and the azimuth — from the direction of the pass at this point: the brush
    is held to the pass on an arc too. Not one profile — the points as they were (the same object)."""
    turn = _profile_angle(rotation, 'rotation_along')
    tilt = _profile_angle(tilt_val, 'tilt_along', (0.0, 85.0))
    az = _profile_angle(azimuth, 'azimuth_along')
    t_ = np.asarray(points, np.float64)
    if (turn is None and tilt is None and az is None) or t_.ndim != 2 or t_.shape[1] < 4 or len(t_) < 2:
        return points
    t_ = t_[:, :4]
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(t_[:, :2], axis=0).T))])
    d_ = s / max(s[-1], 1e-9)
    stroke_t = _stroke_t_points(t_[:, :2])

    def by(p_):
        return np.zeros(len(t_)) if p_ is None else np.interp(d_, p_[:, 0], p_[:, 1])
    # the core (`path._path`): the angle of the brush = the rotation − 90°, across the brush — its wide axis; a rotation of 0 of the journal — the angle = the pass
    return np.column_stack([t_, by(tilt), stroke_t + np.radians(by(az)), np.degrees(stroke_t) + by(turn) + 90.0])


NE_S_TOCHKAMI = ('ctrl', 'end', 'entry', 'pressure', 'angle', 'path_seed', 'path_rng')


def _stroke_t_polyline(xy, lag=0.0):
    """Where the strands stretch to at the points of a packed polyline, radians without jumps — as without the column of the azimuth at the core (`path._path`):
    the tangent of the pass, smoothed by a window of 1.5 px, and at a flat brush — the turning after the pass with a lag (px of the path; the same
    law as at the turn of the brush itself). The break of the hand is passed by the strands over this length, and not by a jump at one point: a jump
    tore the track with a row of holes across the brush."""
    d = np.diff(xy, axis=0)
    length = np.hypot(d[:, 0], d[:, 1])
    s = np.concatenate([[0.0], np.cumsum(length)])
    if s[-1] <= 1e-6:
        return np.zeros(len(xy))
    ss = np.linspace(0.0, s[-1], max(int(np.ceil(s[-1] / 0.25)) + 1, 3))
    ds = ss[1] - ss[0]
    exists = np.concatenate([[True], length > 1e-9])              # the points standing in place give no length
    x, y = np.interp(ss, s[exists], xy[exists, 0]), np.interp(ss, s[exists], xy[exists, 1])
    dx, dy = _window(np.gradient(x, ds), int(1.5 / ds)), _window(np.gradient(y, ds), int(1.5 / ds))
    stroke_t = np.unwrap(np.arctan2(dy, dx))
    if lag > 0:
        share = 1.0 - np.exp(-ds / max(float(lag), 1e-3))
        stroke_t = stroke_t.tolist()
        at_ = stroke_t[min(len(stroke_t) - 1, int(2.0 / ds))]
        behind_stroke = []
        for f_ in stroke_t:
            at_ += (f_ - at_) * share
            behind_stroke.append(at_)
        stroke_t = np.array(behind_stroke)
    return np.interp(s, ss, stroke_t)


def points_journal(points, scale=1.0, lag=0.0):
    """K2, the field of the journal "points": [[x, y, pressure, dt, tilt, azimuth, rotation], …] -> the points of the core (x, y, pressure, dt_ms,
    tilt °, azimuth rad, rotation ° of the core) — as many columns as are given (without dt — four), the path — a polyline by the points themselves
    (`brush.polyline`: the segments are packed with points every half pixel, the pressure and the angles between the points of the hand by the straight).
    The coordinates and dt — of the journal (× the scale: the speed of the hand in the widths of the brush does not depend on the scale); dt absent or null —
    1 ms per px of the path (the speed of the body at `path_with_pressure`). The rotation — degrees on the canvas from the x axis, as "angle": the direction
    of the brush, its wide side stands across it. The azimuth — degrees from the direction of the pass, as "azimuth_along": 0 — the strands
    stretch back along the pass, as without the column (at one point there is no pass — from the rotation); the lag — px of the path over which
    the strands of a flat brush turn after a break of the pass: `brush.lag · width`, at a round one — 0 (so the replay calls it).
    Neither an entry, nor an exit, nor a spline. A bent field — a ValueError."""
    try:
        p_ = np.array(points, dtype=np.float64)
    except (TypeError, ValueError):
        p_ = None
    if p_ is not None and p_.shape == (1, 2):  # Z-10: a jab with one point [x, y] — as `[(x, y)]` in Python: the core builds the pressure
        return p_ * scale
    if p_ is None or p_.ndim != 2 or not 3 <= p_.shape[1] <= 7 or len(p_) < 1:
        raise ValueError('points: a list of points [x, y, pressure, dt, tilt, azimuth, rotation], '
                         'the same number of columns at each, from three to seven (a jab — one point, [[x, y]] is allowed)')
    if p_.shape[1] == 3:
        p_ = np.column_stack([p_, np.full(len(p_), np.nan)])
    no_dt = np.isnan(p_[:, 3])
    p_[no_dt, 3] = 0.0
    if not np.isfinite(p_).all():
        raise ValueError('points: not a number (null is allowed in dt only)')
    if (p_[:, 2] < 0).any() or (p_[:, 2] > 1).any():
        raise ValueError('points: the pressure is outside 0–1')
    if (p_[:, 3] < 0).any():
        raise ValueError('points: dt is less than 0')
    if p_.shape[1] >= 5 and ((p_[:, 4] < 0).any() or (p_[:, 4] > 85).any()):
        raise ValueError('points: the tilt is outside 0–85')
    p_[:, :2] *= scale
    p_[:, 3] *= scale
    steps = np.concatenate([[0.0], np.hypot(*np.diff(p_[:, :2], axis=0).T)])
    p_[no_dt, 3] = steps[no_dt]
    if p_.shape[1] >= 6:
        p_[:, 5] = np.radians(p_[:, 5])
    p_ = polyline(p_)
    if p_.shape[1] >= 6:                      # the azimuth — from the pass at this point of the polyline
        if (steps > 1e-6).any():
            p_[:, 5] += _stroke_t_polyline(p_[:, :2], lag)
        elif p_.shape[1] >= 7:
            p_[:, 5] += np.radians(p_[:, 6])
    if p_.shape[1] >= 7:
        p_[:, 6] += 90.0
    return p_


def _mm_replay(px_on_mm, scale):
    """D-8: px per mm of the canvas of the replay. A journal without "px_per_mm" is written on the native canvas of the physics (8 px/mm): in another scale the
    canvas gets 8 · scale, so that the numbers of the physics follow it (`mm.py`); in a scale of 1 — as in the journal."""
    if px_on_mm is None:
        from .mm import NATIVE
        return None if scale == 1.0 else NATIVE * float(scale)
    return float(px_on_mm) * scale


def _case_brushes(z_):
    """D-1: a row of the live paint of the brush — {"load_brush": name, colour, "amount", "layout"}, {"wipe": name}, {"rinse": name} —
    its key; otherwise None (at a pass "wipe": true — a field, and not a row)."""
    if 'ctrl' in z_ or 'points' in z_ or 'core' in z_ or 'brush' in z_:
        return None
    return next((p_ for p_ in ('load_brush', 'wipe', 'rinse') if isinstance(z_.get(p_), str)), None)


def _load_journal(z_, case, number, brushes, mixes=None):
    """D-1: a row of the live paint — by the same call of the brush by which it was written: `pick(colour, amount)`, `wipe()`, `rinse()`."""
    k_ = brushes.get(z_[case])
    if k_ is None:
        raise ValueError(f'journal, row {number}: brush {z_[case]} is not defined (there is no row {{"brush": "{z_[case]}", "def": …}} above)')
    if case == 'wipe':
        k_.wipe()
    elif case == 'rinse':
        k_.wash()
    else:
        from .palette import color_from_lines
        try:
            k_.pick(color_from_lines(z_, mixes or {}, _color(z_)), z_.get('amount'), z_.get('layout', 'bands'))
        except ValueError as e:
            raise ValueError(f'journal, row {number}: {e}') from None


def _brush_journal(z_, number, brushes, scale, mixes=None):
    """The rows of a brush of the built-in journal (`brush/journal.py`): "def" — the brush by all fields (a new one or an edited one: the dirt and
    what is picked stay at an edited one), "wipe", "dirt", "pick" / "pick_linear"."""
    name = z_['brush']
    if 'def' in z_:
        fields = dict(z_['def'])
        from .tool import Brush
        excess = set(fields) - set(Brush.__dataclass_fields__)
        if excess:
            raise ValueError(f'journal, row {number}: brush {name}: ' + '; '.join(hint(l_, Brush.__dataclass_fields__) for l_ in sorted(excess)))
        if scale != 1.0 and fields.get('width_mm') is None:
            fields['width'] = float(fields['width']) * scale
        if scale != 1.0 and fields.get('step_mm') is None and 'step' in fields:      # D-8: the step of the pile — px of the journal, as the width
            fields['step'] = float(fields['step']) * scale
        k_ = brushes.get(name)
        if k_ is None:
            brushes[name] = Brush.from_dict(fields)
        else:
            for field, v in fields.items():
                setattr(k_, field, v)
        return
    k_ = brushes.get(name)
    if k_ is None:
        raise ValueError(f'journal, row {number}: brush {name} is not defined (there is no row {{"brush": "{name}", "def": …}} above)')
    if z_.get('wipe'):
        k_._left = None                   # the former row {"brush", "wipe": true}: there is nothing picked up on the tips (the live paint is taken off by the row {"wipe": name})
    if 'dirt' in z_:
        k_._left = tuple(np.asarray(a, dtype=np.float64) for a in z_['dirt'])
    if 'pick_linear' in z_:
        from .tool import _Paints
        paints = [(np.asarray(c, dtype=np.float64), float(d_)) for c, d_ in z_['pick_linear']]
        if z_.get('pick_cover') is not None:
            paints = _Paints(paints)
            paints.turbidity = float(z_['pick_cover'])
        paints = s_metkoi_mediuma(paints, z_.get('pick_medium'))     # debt 3 Nt-5: the medium of the load — as it was picked
        k_._paint, k_._pick = (paints, z_.get('layout', 'bands')), None
        if z_.get('left') is not None:        # D-1: the live paint as it is — how much of it is in the pile and on the tips
            from .tool import Loaded
            k_._paint = Loaded(k_._paint, *z_['left'])
    elif 'pick' in z_:
        if z_['pick'] is None:
            k_._paint = k_._pick = None
        else:
            from .palette import color_from_lines
            k_.pick(color_from_lines(z_, mixes or {}, _color(z_, 'pick')), None, z_.get('layout', 'bands'))


def _color(z_, field='color'):
    """The colour of a row: "color" (or "pick") / "colors" and "paint" — the kind of one paint, of all the paints of the load or as a list for every
    paint. "color": null — None (a pass with the loaded paint)."""
    pick = 'colors' in z_ or field == 'pick' and isinstance(z_[field], list) and len(z_[field]) > 0 and isinstance(z_[field][0], list)
    color = z_['colors'] if 'colors' in z_ else z_.get(field, (0, 0, 0))
    if color is None or 'paint' not in z_:
        return color
    if not pick:
        return Paint(color, z_['paint'])
    views = z_['paint'] if isinstance(z_['paint'], list) else [z_['paint']] * len(color)
    if len(views) != len(color):
        raise ValueError('"paint" as a list — a kind for every paint of "colors"')
    return [(Paint(eh[:3] if len(eh) != 2 else eh[0], in_), eh[3] if len(eh) == 4 else eh[1] if len(eh) == 2 else 1.0)
            for eh, in_ in zip(color, views)]


def _check_fields(z_, number, strict, said):
    """E-7: an unfamiliar field — an error with the nearest name (at an old journal — a warning once per field)."""
    if any(k_ in z_ for k_ in FREE):
        return
    if 'canvas' in z_:
        known = FIELDS_CANVAS
    elif 'palette' in z_:
        known = FIELDS_PALETTE
    elif 'brush' in z_ and isinstance(z_['brush'], str) and not ('core' in z_ or 'ctrl' in z_ or 'points' in z_):
        known = FIELDS_BRUSHES
    elif _case_brushes(z_) is not None:
        known = FIELDS_LOAD
    elif 'ctrl' in z_ or 'points' in z_ or 'core' in z_:
        known = FIELDS_STROKE
    elif 'dry' in z_ or 'set' in z_ or 'wet' in z_:
        known = FIELDS_DRYING
    elif 'layer_drop' in z_ or 'layer_order' in z_:
        known = FIELDS_LAYERS
    elif 'tape' in z_ or 'untape' in z_:
        known = FIELDS_BANDS
    else:
        known = set()
    excess = [k_ for k_ in z_ if k_ not in known]
    if not excess:
        return
    if not known:
        raise ValueError(f'journal, row {number}: cannot tell what kind of row this is (the fields {sorted(z_)}): a pass needs "ctrl", "points" '
                         'or "core"; drying needs "dry", "set" or "wet"; a mark — "mark"; a note — "note"')
    all_items = FIELDS_CANVAS | FIELDS_STROKE | FIELDS_BRUSHES | FIELDS_LAYERS | FIELDS_BANDS | FIELDS_PALETTE | FIELDS_LOAD | set(FREE)
    text = '; '.join(hint(l_, known if hint(l_, known) != f'there is no field {l_}' else all_items) for l_ in excess)
    if strict:
        raise ValueError(f'journal, row {number}: {text}')
    for l_ in excess:
        if l_ not in said:
            said.add(l_)
            warnings.warn(f'journal, row {number}: {hint(l_, known)} — a journal without "physics", the field is skipped', stacklevel=4)


def _seed_lines(z_, number, seed, tree, h_, txt):
    """The seed of a pass of a row: "seed"; without it — at a journal with "seeds": "tree" (A-9) from the seed of the sheet, the stage, the object and the points
    of the row ("ctrl" / "points" / "core" as they are written), as `Canvas.seed_stroke`; at a former journal — from the number of the row."""
    if 'seed' in z_:
        return int(z_['seed'])
    if not tree:
        return seed * 1_000_003 + number
    wet_rows = z_.get('core', z_.get('points', z_.get('ctrl')))
    return h_.seed_stroke(np.asarray(wet_rows, dtype=np.float64), z_.get('stage', txt['stage']), z_.get('object', txt['object']),
                       take=True)


def select(journal_rows, stage=None, subject=None):
    """A-6: the rows of the journal whose "stage" and "object" are these (None — any; compared as a string, the stage 4 and "4" are one).
    At a row without its own fields they are — from the last mark {"mark": …} above. The answer — a list (number of the row, record) of the passes,
    the removals, the marks and the notes."""
    response, txt = [], {'stage': None, 'object': None}
    for number, line in enumerate(journal_rows, 1):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        z_ = json.loads(line)
        if 'mark' in z_:
            txt = {p_: z_.get(p_, txt[p_]) for p_ in txt}
        if not any(k_ in z_ for k_ in ('ctrl', 'points', 'core', 'mark', 'note')):
            continue
        eh, resp_ = z_.get('stage', txt['stage']), z_.get('object', txt['object'])
        if (stage is None or str(eh) == str(stage)) and (subject is None or str(resp_) == str(subject)):
            response.append((number, z_))
    return response


def save_state(path, state):
    """K3: the state of the replay (a dict from `repeat(…, state=)`) into a .npz — the canvas and everything the next
    pass depends on: every brush of the cache (and a clean one) with its own width and dirt, the scale, the seed, the preset, the number of the last laid
    row. The width of a brush — the one with which the first row of the journal started it (exactly, and not the key of the cache: the key is rounded to the
    hundredths, and two rows with the sizes 19.191 and 19.199 write with one brush — the width of the first). The brushes — in the order of the keys:
    a journal whole and a journal in two goes give one file."""
    brushes, arrays = [], {}
    def order_(kk):
        return ('' if kk[0][0] is None else '!' + str(kk[0][0]),) + tuple(kk[0][1:])
    for key, k_ in sorted(state['cache'].items(), key=order_):
        j = len(brushes)
        if k_._left is not None:
            arrays[f'k{j}'], arrays[f'd{j}'] = (np.asarray(a, dtype=np.float64) for a in k_._left)
        brushes.append({'preset': key[0], 'size': key[1], 'tone': key[2] if len(key) > 2 else None,
                      'width': float(k_.width), 'dirty': k_._left is not None,
                      'picked': getattr(k_, '_picked', None), 'balance': getattr(k_, '_balance', None)})
    named = []                                 # the brushes of the built-in journal: by all fields, with the dirt and the loaded paint
    for name, k_ in sorted(state.get('brushes', {}).items()):
        j = len(named)
        if k_._left is not None:
            arrays[f'nk{j}'], arrays[f'nd{j}'] = (np.asarray(a, dtype=np.float64) for a in k_._left)
        paint = None
        if k_._paint is not None:
            kr, layout = k_._paint
            paint = {'paints': [[np.asarray(c, np.float64).tolist(), float(d_)] for c, d_ in kr],
                      'turbidity': getattr(kr, 'turbidity', None), 'layout': layout}
            label = _mark_medium(kr).get('pick_medium')    # debt 3 Nt-5: the medium of the load — with the paint of the brush
            if label is not None:
                paint['medium'] = label
            if hasattr(k_._paint, 'supply'):       # D-1: the live paint — how much of it is in the pile and on the tips
                paint['remaining'] = [k_._paint.supply.tolist(), k_._paint.drop.tolist()]
        named.append({'name': name, 'fields': asdict(k_), 'dirty': k_._left is not None, 'paint': paint,
                        'picked': getattr(k_, '_picked', None), 'balance': getattr(k_, '_balance', None)})
    meta = {'scale': float(state['scale']), 'seed': int(state['seed']), 'preset': state['preset'],
            'line': int(state['line']), 'brushes': brushes}
    if named:
        meta['named'] = named
    state['canvas'].save(path, over=(meta, arrays))


def load_state(path):
    """K3: the state of the replay from the file of `--save` — a dict for `repeat(…, state=)`: 'canvas', 'cache' (the brushes of the same
    width as they were, with their dirt), 'scale_', 'seed', 'preset', 'row' (the last laid row of the journal)."""
    h_, meta, arrays = Canvas.load(path, over=True, hints=_HINTS)
    if meta is None or 'brushes' not in meta:
        raise ValueError(f'{path}: the file has only the canvas, there is no state of the brushes and no place in the journal '
                         '(written before K3 or `Canvas.save`) — it cannot be finished from')
    cache = {}
    for j, d_ in enumerate(meta['brushes']):
        if 'width' not in d_:
            raise ValueError(f'{path}: the brushes are written without the exact width (a file of the former record `--save`) — '
                             'the finishing from it will part from the journal whole; reassemble the first go')
        k_ = _brush(d_['preset'], d_['width'], cache, d_['tone'], float(meta['scale']))
        if (len(cache), round(d_['width'], 2)) != (j + 1, d_['size']):
            raise ValueError(f'{path}: the brush {j} is written bent — the width {d_["width"]} does not go with the key {d_["size"]}')
        if d_['dirty']:
            k_._left = (arrays[f'k{j}'], arrays[f'd{j}'])
        if d_['picked'] is not None or d_['balance'] is not None:
            k_._picked, k_._balance = d_['picked'], d_['balance']
    from .tool import Brush, _Paints
    named = {}
    for j, d_ in enumerate(meta.get('named', [])):
        k_ = named[d_['name']] = Brush.from_dict(d_['fields'])
        if d_['dirty']:
            k_._left = (arrays[f'nk{j}'], arrays[f'nd{j}'])
        if d_['paint'] is not None:
            kr = [(np.asarray(c, dtype=np.float64), float(share)) for c, share in d_['paint']['paints']]
            if d_['paint']['turbidity'] is not None:
                kr = _Paints(kr)
                kr.turbidity = d_['paint']['turbidity']
            kr = s_metkoi_mediuma(kr, d_['paint'].get('medium'))
            k_._paint = (kr, d_['paint']['layout'])
            if d_['paint'].get('remaining') is not None:
                from .tool import Loaded
                k_._paint = Loaded(k_._paint, *d_['paint']['remaining'])
        if d_['picked'] is not None or d_['balance'] is not None:
            k_._picked, k_._balance = d_['picked'], d_['balance']
    return {'canvas': h_, 'cache': cache, 'brushes': named, 'scale': meta['scale'], 'seed': meta['seed'],
            'preset': meta['preset'], 'line': meta['line']}


def repeat(journal_rows, width=4800, height=3000, ground=(150, 141, 126), scale=1.0, preset=None,
              seed=0, print_=None, state=None, start_val=1, selection=None, point=None, cores=None):
    """To lay the passes of a journal onto a new canvas. rows — an iterator of JSONL rows. The answer: (the canvas, the number of passes).
    state (K3) — a dict: after the replay it holds everything for `save_state`; if it already has 'canvas' and 'cache'
    (`load_state`) — the passes go over this canvas with these brushes, and not from a clean sheet (the scale, the seed and the
    preset — the ones in the call: at a finishing they are given the former ones). start — from which row of the journal to lay (counting from 1):
    the rows before it are skipped unlooked at, the numbers of the rows and the seeds of the passes — as in the journal whole. selection (A-6) — (stage, object):
    to lay only the passes and the removals with these "stage" and "object" (None — any; without their own fields — from the mark above), the other
    rows (the canvas, the brushes, the drying) — all. A pass without a track — a warning with the number of the row. point (E-5) — a call of
    point(laid, z, txt, n) before every row that the replay executes: laid — the last laid row
    (the state in `state` — after it), z — the row that is about to lie, txt — the stage and the object before it, n — of passes;
    so `assemble` writes the checkpoints. cores (E-1) — how many processes count the passes: the passes whose rectangles do not
    intersect go at once, the result — bit for bit as on one (`brush/cores.py`); None — `KIST_CORES` or the cores of the machine, not
    more than 16; 1 — one core."""
    from .cores import number_cores
    box = []                    # the queue of the passes of the canvas of this replay: at the end and on an error its processes are stopped
    try:
        return _repeat(journal_rows, width, height, ground, scale, preset, seed, print_, state, start_val, selection, point,
                          number_cores(cores), box)
    except ValueError as e:      # an error of a pass counted on the cores sounds later than its row: the number of the row — with it
        if getattr(e, 'label', None) is not None and not str(e).startswith('journal, row'):
            raise ValueError(f'journal, row {e.label}: {e}') from None
        raise
    finally:
        for isp in box:
            isp._stop()
            isp.h_.__dict__.pop('_ready', None)
            isp.h_.__dict__.pop('_mark', None)
        h_ = (state or {}).get('canvas')
        if h_ is not None:                # K-3: the frames and the skipping — only for the time of the replay
            for field in ('_frames', '_past', '_mark'):
                h_.__dict__.pop(field, None)


def _repeat(journal_rows, width, height, ground, scale, preset, seed, print_, state, start_val, selection, point, cores, box):
    def ready(number, meas, words):       # the warnings of a pass — with the number of the row, in the order of the journal
        for text, kind in words:
            empty = isinstance(kind, type) and issubclass(kind, Emptystroke)
            warnings.warn(f'journal, row {number}: {text}' if empty else text, Emptystroke if empty else kind, stacklevel=4)

    def border(layers=False):             # E-1: before the drying, the removal, the layers, the point and the end — all the passes are counted (the canvas does this by itself too)
        if h_ is not None:
            h_._border()

    if state is None:
        state = {}
    h_ = state.get('canvas')
    cache = state.setdefault('cache', {})
    brushes = state.setdefault('brushes', {})
    state['_compute'] = border
    laid = int(state.get('line', 0))
    frames, past, before = state.get('frames'), state.get('past') or (), state.get('before')   # K-3 (`retroactive.py`)
    strict, said = False, set()
    px_on_mm = grain = None
    seed_sheet, tree = 0, False      # A-9: "seed" and "seeds": "tree" of the header
    txt = {'stage': None, 'object': None}
    scraper_previous = False           # Dl-2: a journal of the former physics — the scraper by the former count (bit for bit)
    turnaround_previous = False          # Dl-2g: a journal of the physics before Dl-2g — the exact turnaround of the scraper by the former count (bit for bit)
    stylus_previous = False           # Dl-2d: a journal of the physics before Dl-2d — the exact turnaround of the stylus by the former count (bit for bit)
    n = 0
    for number, line in enumerate(journal_rows, 1):
        if number < start_val:
            if '"physics"' in line or '"mark"' in line:
                z_ = json.loads(line)
                strict = strict or 'physics' in z_ and 'canvas' in z_
                if 'canvas' in z_:
                    tree = z_.get('seeds') == 'tree'
                    scraper_previous = previous_scraper(z_.get('physics'))
                    turnaround_previous = previous_turnaround(z_.get('physics'))
                    stylus_previous = previous_stylus(z_.get('physics'))
                if 'mark' in z_:
                    txt = {p_: z_.get(p_, txt[p_]) for p_ in txt}
            continue
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        try:
            z_ = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f'journal, row {number}: not JSON ({e})') from None
        if point is not None and h_ is not None:
            state.update(canvas=h_, scale=scale, seed=seed, preset=preset, line=laid)
            point(laid, z_, txt, n)                           # the point is written after `state['_finish']()`
        laid = number
        if 'canvas' in z_ and 'physics' in z_:
            strict = True
        _check_fields(z_, number, strict, said)
        if 'mark' in z_:
            txt = {p_: z_.get(p_, txt[p_]) for p_ in txt}
        if any(k_ in z_ for k_ in FREE):
            continue
        if 'canvas' in z_ and h_ is None:
            width, height = z_['canvas']
            ground = z_.get('ground', ground)
            px_on_mm, grain = z_.get('px_per_mm'), z_.get('grain')
            seed_sheet, tree = int(z_.get('seed', 0)), z_.get('seeds') == 'tree'
            if z_.get('seeds') not in (None, 'tree'):
                raise ValueError(f'journal, row {number}: "seeds" — only "tree" (the seed of a row from the sheet, the stage, the object and the points)')
            if z_.get('physics') not in (None, PHYSICS):
                warnings.warn(difference_physics(z_['physics']), stacklevel=2)
            scraper_previous = previous_scraper(z_.get('physics'))
            turnaround_previous = previous_turnaround(z_.get('physics'))
            stylus_previous = previous_stylus(z_.get('physics'))
            continue
        if h_ is None:
            h_ = Canvas(int(width * scale), int(height * scale), ground,
                      px_on_mm=_mm_replay(px_on_mm, scale), grain=grain, seed=seed_sheet, cores=cores, hints=_HINTS)
        if not tree:                       # a former journal: the seeds from the number of the row, there is no count of the replays (and the `.npz` is the former one)
            h_._replays = None
        if selection is not None and any(k_ in z_ for k_ in ('ctrl', 'points', 'core')):
            eh, resp_ = z_.get('stage', txt['stage']), z_.get('object', txt['object'])
            if (selection[0] is not None and str(eh) != str(selection[0])) or (selection[1] is not None and str(resp_) != str(selection[1])):
                continue
        if 'tape' in z_ or 'untape' in z_:                          # N-3: the adhesive tape — the tape lies, the tape is taken off
            border(layers=True)
            try:
                if 'tape' in z_:
                    from .tape import mask_from_lines, to_size
                    if 'mask' not in z_ or 'shape' not in z_:
                        raise ValueError('a tape needs "mask" and "shape"')
                    mask = to_size(mask_from_lines(z_['mask'], z_['shape']), h_.height, h_.width)
                    h_.tape(mask, layer=z_.get('layer'), name=z_['tape'], height_mm=z_.get('height'))
                else:
                    h_.remove_tape(z_['untape'])
            except (KeyError, ValueError) as e:
                raise ValueError(f'journal, row {number}: {e}') from None
            continue
        if 'layer_drop' in z_ or 'layer_order' in z_:                # 1v: the layer is taken away, the order of the layers — `Canvas.remove_layer`, `layer_order`
            if 'layer_drop' in z_ and 'layer_order' in z_:
                raise ValueError(f'journal, row {number}: "layer_drop" and "layer_order" — by different rows')
            border(layers=True)
            try:
                if selection is not None:                            # debt Rm-2: the passes of a layer are selected past it — there is no layer, there is nothing to take away,
                    if 'layer_drop' in z_ and str(z_['layer_drop']) not in h_._layers:         # the order — at those that exist
                        continue
                    if 'layer_order' in z_:
                        exists = [str(and_) for and_ in z_['layer_order'] if str(and_) in h_._layers]
                        h_.poryadok_sloev(exists + [and_ for and_ in h_._layers if and_ not in exists])
                        continue
                if 'layer_drop' in z_:
                    h_.remove_layer(z_['layer_drop'])
                else:
                    h_.poryadok_sloev(z_['layer_order'])
            except (KeyError, ValueError) as e:
                raise ValueError(f'journal, row {number}: {e}') from None
            continue
        if 'palette' in z_:                                      # M-1: the mixing of the palette — to start it or to correct it
            try:
                h_.palette.add(z_['palette'], _color(z_))
            except ValueError as e:
                raise ValueError(f'journal, row {number}: {e}') from None
            continue
        if _case_brushes(z_) is not None:                           # D-1: the live paint of the brush
            _load_journal(z_, _case_brushes(z_), number, brushes, h_.__dict__.get('_mixes'))
            continue
        if isinstance(z_.get('brush'), str) and not any(p_ in z_ for p_ in ('ctrl', 'points', 'core')):
            try:                                                 # A-1: a brush of the built-in journal
                _brush_journal(z_, number, brushes, scale, h_.__dict__.get('_mixes'))
            except KeyError as e:
                raise ValueError(f'journal, row {number}: {e}') from None
            continue
        wet_rows = 'points' in z_                                   # K2: raw points of the path instead of "ctrl"
        has_core = 'core' in z_
        if 'ctrl' not in z_ and not wet_rows and not has_core:
            region = z_.get('area')
            if region is not None and scale != 1.0:          # 11zh: the rectangle — in the coordinates of the journal
                region = [float(v) * scale for v in region]
            border()
            if 'dry' in z_:
                h_.dry(float(z_['dry']), layer=z_.get('layer'), region=region)
            if 'set' in z_:
                h_.grab(float(z_['set']), layer=z_.get('layer'), region=region)
            if 'wet' in z_:                                      # M-3: to soak
                h_.soften(float(z_['wet']), layer=z_.get('layer'), region=region)
            continue
        if 'dry' in z_ or 'set' in z_:
            border()
        if 'dry' in z_:
            h_.dry(float(z_['dry']))
        if 'set' in z_:
            h_.grab(float(z_['set']))
        size = float(z_.get('size', 12.0)) * scale
        if has_core:                                                # A-1: the points of the core as they lay in Python, without a recount of the path
            excess = [field for field in NE_S_YADROM if field in z_]
            if excess:
                raise ValueError(f'journal, row {number}: at "core" there are no fields ' + ', '.join(f'"{p_}"' for p_ in excess)
                                 + ' — "core" — the points of the core, the path and the pressure are in them')
            points = np.array(z_['core'], dtype=np.float64)
            if points.ndim != 2 or not 2 <= points.shape[1] <= 7 or len(points) < 1:
                raise ValueError(f'journal, row {number}: "core" — a list of points [x, y, pressure, dt, tilt, azimuth, rotation], from two columns')
            if scale != 1.0:
                points[:, :2] *= scale
                if points.shape[1] >= 4:
                    points[:, 3] *= scale
            seed_stroke = _seed_lines(z_, number, seed, tree, h_, txt)
            pieces = None
        else:
            size = float(z_.get('size', 12.0)) * scale
            if wet_rows:
                excess = [field for field in NE_S_TOCHKAMI if field in z_]
                if excess:
                    raise ValueError(f'journal, row {number}: at "points" there are no fields ' + ', '.join(f'"{p_}"' for p_ in excess)
                                     + ' — the path, the pressure and the rotation are set by the points')
                try:
                    if 'tool' in z_:                  # K8.4: the rag and the scraper do not turn after the pass
                        ctrl = points_journal(z_['points'], scale, 0.0)
                    else:
                        k_ = _brush(z_.get('preset', preset), size, cache, z_.get('brush_tone'), scale)
                        ctrl = points_journal(z_['points'], scale, 0.0 if k_.shape == 'round_' else k_.lag * size)
                except ValueError as e:
                    raise ValueError(f'journal, row {number}: {e}') from None
            else:
                ctrl = np.asarray(z_['ctrl'], dtype=np.float64) * scale
                if ctrl.ndim != 2 or ctrl.shape[1] < 2:
                    raise ValueError(f'journal, row {number}: ctrl must be a list of points [x, y]')
            seed_stroke = _seed_lines(z_, number, seed, tree, h_, txt)
            if 'path_rng' in z_:              # A-3: the generator of the path from Python — in the same state
                rng = generator_hoda(z_['path_rng'])
            else:
                rng = np.random.default_rng([int(z_.get('path_seed', seed_stroke)), 7])
            pressure = float(z_.get('pressure', 0.85))
            entry = None if z_.get('entry') is None else float(z_['entry']) * scale      # 11zh: the length of the entry, px of the journal
            on_spot = len(ctrl) == 1 or not (np.hypot(*np.diff(ctrl[:, :2], axis=0).T) > 1e-6).any()
            if wet_rows:
                points = ctrl
            elif on_spot and (z_.get('angle') is not None or 'end' in z_):
                # 11zh: a jab from one point — a touch in place; "angle" — the direction of the brush, degrees from the x axis (y down);
                # "end" does not act at a jab (a gesture on a zero path gave a pressure of 0 and there was no track)
                points = jab(ctrl[0, 0], ctrl[0, 1], pressure, z_.get('angle'))     # Z-10: the same as `jab` in Python
            elif 'end' in z_:
                points = gesture(ctrl, size, z_['end'], rng, pressure=pressure, entry=entry)
            else:
                points = path_with_pressure(ctrl, size, rng, pressure=pressure, entry=entry)
            if not on_spot and any(z_.get(field) is not None for field in FIELDS_ANGLES):     # K1: the brush in the hand along the pass
                try:
                    hand = points
                    points = angles_along(points, z_.get('rotation_along'), z_.get('tilt_along'), z_.get('azimuth_along'))
                    if wet_rows:                        # K2: a field along the pass replaces its own column of the points, the others — as the hand has given
                        for column, field in ((4, 'tilt_along'), (5, 'azimuth_along'), (6, 'rotation_along')):
                            if z_.get(field) is None and hand.shape[1] > column:
                                points[:, column] = hand[:, column]
                except ValueError as e:
                    raise ValueError(f'journal, row {number}: {e}') from None
            pieces = None
            if z_.get('pressure_along') is not None:                              # 11d: the pressure along the pass
                try:
                    points = pressure_along(points, z_['pressure_along'])
                    pieces = sections_touches(points, z_['pressure_along'])          # 11zh: a multiplier of 0 — the brush above the canvas
                except ValueError as e:
                    raise ValueError(f'journal, row {number}: {e}') from None
        if 'tool' in z_:                      # K8.4: the removal of wet paint — a rag or a scraper, it lays no paint
            if 'brush' in z_:
                raise ValueError(f'journal, row {number}: a removal ("tool") has no brush — take "brush" away')
            border()
            try:
                if z_['tool'] == 'knife':               # M-3: `press` — a cut along the pass of the knife; the depth — mm, it does not change with the scale
                    h_.press(points, width=size, layer=z_.get('layer'), depth=z_.get('depth'))
                else:
                    h_._scraper_previous = scraper_previous
                    h_._scraper_turnaround_previous = turnaround_previous
                    h_._stylus_turnaround_previous = stylus_previous
                    h_.remove(points, z_['tool'], size, seed_stroke, z_.get('layer'))
            except ValueError as e:
                raise ValueError(f'journal, row {number}: {e}') from None
            n += 1
            continue
        if isinstance(z_.get('brush'), str):  # A-1: a brush of the built-in journal — by name
            if z_['brush'] not in brushes:
                raise ValueError(f'journal, row {number}: brush {z_["brush"]} is not defined (there is no row {{"brush": "{z_["brush"]}", "def": …}} above)')
            if 'preset' in z_ or 'brush_tone' in z_:
                raise ValueError(f'journal, row {number}: at "brush" there is no "preset" and no "brush_tone" — the brush is set by the row "def"')
            brush = brushes[z_['brush']]
        else:
            brush = _brush(z_.get('preset', preset), size, cache, z_.get('brush_tone'), scale)
        if z_.get('wipe'):
            brush.wipe()
        try:
            color = _color(z_)              # the kind of paint: one paint — it, a load — each one or as a list for every paint
            if 'swatch' in z_:            # M-1: the mixing — the colour from a row of the palette above (an edit of the mixing — its passes with a new colour)
                from .palette import color_from_lines
                color = color_from_lines(z_, h_.__dict__.get('_mixes', {}), color)
        except (ValueError, KeyError) as e:
            raise ValueError(f'journal, row {number}: {e}') from None
        bands = None                        # item 13: the width of a band of the load and the length of a piece of paint in it, px of the journal
        if z_.get('stripe') is not None or z_.get('stripe_len') is not None:
            bands = tuple(None if z_.get(field) is None else float(z_[field]) * scale for field in ('stripe', 'stripe_len'))
            if any(v is not None and v <= 0 for v in bands):
                raise ValueError(f'journal, row {number}: "stripe" and "stripe_len" — above zero')
        ridges = z_.get('ridges')            # item 13, part 2: a brush with paint, with a light hand, goes by the crests of the laid paint, 0–1
        if ridges is not None and not 0.0 <= float(ridges) <= 1.0:
            raise ValueError(f'journal, row {number}: "ridges" — from 0 to 1')
        even_const = z_.get('level')              # item 15: fluid covering paint — the grooves of its hairs close behind the pile, 0–1; K4: with the laid wet fluid pass of its own layer beside it the pass closes with a seam whole, there is no slit at the joint
        if even_const is not None and not 0.0 <= float(even_const) <= 1.0:
            raise ValueError(f'journal, row {number}: "level" — from 0 to 1')
        supply = z_.get('reserve')            # item 17: a dry break-off — over how many widths of the brush the paint lasts
        if supply is not None and not float(supply) > 0.0:
            raise ValueError(f'journal, row {number}: "reserve" — above zero')
        fibres = z_.get('fibers')           # K6: a half-empty brush ("load": "dry") with combed-out pile — the body dense, the edge in fibres, 0–1
        if fibres is not None and not 0.0 <= float(fibres) <= 1.0:
            raise ValueError(f'journal, row {number}: "fibers" — from 0 to 1')
        if fibres and ((brush.load if z_.get('load') is None else z_['load']) != 'dry' or brush.shape == 'palette_knife'):
            raise ValueError(f'journal, row {number}: "fibers" — only with "load": "dry" (a half-empty brush, not a palette knife)')
        thinner = z_.get('medium')       # G-1: paint with a thinner — thinner, more transparent, it flows, 0–1
        if thinner is not None:
            from .paint import check_thinner
            try:
                thinner = check_thinner(thinner, brush.load if z_.get('load') is None else z_['load'])
            except ValueError as e:
                raise ValueError(f'journal, row {number}: {e}') from None
        recoil = z_.get('load_along')        # K5: a soft brush gives the film thinner along the pass
        if recoil is not None:
            try:
                recoil_along(recoil, brush)
            except ValueError as e:
                raise ValueError(f'journal, row {number}: {e}') from None
            if pieces is not None:
                raise ValueError(f'journal, row {number}: "load_along" together with the break-off of the brush ("pressure_along" with a multiplier of 0) — split into rows')
        how = dict(stage=z_.get('stage', txt['stage']), subject=z_.get('object', txt['object']),
                   layer=str(z_.get('layer', 'base')), opacity=float(z_.get('opacity', 1.0)),
                   layout=z_.get('layout', 'bands'), load=z_.get('load'), mix_below=bool(z_.get('mix_below', False)),
                        touch=z_.get('touch'), bands=bands, along_ridges=float(ridges) if ridges else None,
                        even_const=float(even_const) if even_const else None, supply=None if supply is None else float(supply), load_along=recoil, fibres=float(fibres) if fibres else None,
                   pressure_hand=bool(z_['hand']) if 'hand' in z_ else z_.get('pressure_along') is not None, thinner=thinner)
        if not box:                                             # E-1: the canvas of the replay counts on as many cores as are given to the replay
            ya = h_.__dict__.get('_cores')
            if ya is not None and ya.cores != cores:
                ya.close()
                h_._cores = None
            if h_.__dict__.get('_cores') is None:
                h_._core_count = cores
            if h_._queue() is not None:
                box.append(h_._queue())
                h_._ready = ready
        if scale < 1.0:                                        # M-7: a draft — the soft and the narrow keep px
            what = mm_.holds_px(brush, how['load'], h_.px_on_mm)
            what = 'soft' if 'soft' in what else 'narrow_band' if 'narrow_band' in what else None     # the soft, the narrow — as the soft
            if what:
                _BELOW[what] = _BELOW.get(what, 0) + 1
        if frames is not None:                                    # K-3: the frames of the passes of a row — to the replay; past — to take into account, not to lay
            h_._frames, h_._mark = frames, number
            h_._past = number in past
            if before is not None and not h_._past:
                before(number, h_, brush, how['layer'])
        for k, piece in enumerate([points] if pieces is None else pieces):
            measure, h_.measure = getattr(h_, 'measure', True), False    # 3g: the answer of a pass is not needed to the replay — without a measure of the track
            try:
                if box:                                         # E-1: the pass — into the queue for the cores
                    h_._mark = number
                    try:
                        h_.stroke(piece, color, brush, seed=seed_stroke + k, **how)
                    except ValueError as e:
                        raise ValueError(f'journal, row {getattr(e, "label", number)}: {e}') from None if hasattr(e, 'label') else e
                    continue
                with warnings.catch_warnings(record=True) as empty_strokes:
                    warnings.simplefilter('always', Emptystroke)
                    h_.stroke(piece, color, brush, seed=seed_stroke + k, **how)
            finally:
                h_.measure = measure
            for w in empty_strokes:
                warnings.warn(f'journal, row {number}: {w.message}' if issubclass(w.category, Emptystroke) else w.message,
                              w.category if not issubclass(w.category, Emptystroke) else Emptystroke, stacklevel=3)
        n += 1
        if print_ and n % 1000 == 0:
            print_(f'{n} passes')
    if h_ is None:
        h_ = Canvas(int(width * scale), int(height * scale), ground,
                  px_on_mm=_mm_replay(px_on_mm, scale), grain=grain, seed=seed_sheet, cores=cores, hints=_HINTS)
        if not tree:
            h_._replays = None
    if box:
        box[0].close()
    h_.__dict__.pop('_past', None)
    state.pop('_compute', None)
    h_._stage, h_._subject = txt['stage'], txt['object']        # as at the canvas that wrote the journal: from the last mark
    state.update(canvas=h_, scale=scale, seed=seed, preset=preset, line=laid)
    return h_, n


def _hashes_str(journal_rows):
    """E-5, A-8: the hash of the beginning of the journal up to every row: answer[k] — the sha256 of the rows 1…k (answer[0] — of an empty beginning). A row
    is taken as it is written, without the end of the line: an edit of any letter in the row k changes answer[k], answer[k+1], …, and not earlier."""
    h, response = hashlib.sha256(), [hashlib.sha256().hexdigest()]
    for line in journal_rows:
        h.update(line.rstrip('\r\n').encode('utf-8'))
        h.update(b'\n')
        response.append(h.copy().hexdigest())
    return response


_KIND_POINTS = re.compile(r'^line_(\d{7})\.json$')
_KIND_PARTS = re.compile(r'^line_\d{7}\.(?:npz|json)?\.?part(\d*)')   # an unfinished record: `line_N.partPID…`
_KIND_NPZ = re.compile(r'^line_(\d{7})\.npz$')
PREDEL_TOCHEK_GB = 2.0         # 1g: the default limit of the folder of the points — L4 (6 stages of ~200 MB each) holds whole
LADDER = 12                  # 1g: of the intermediate points (not the last in a stage) — not more than this many, and without a limit


def points_folders(folder):
    """E-5: the checkpoints in a folder — a list of (row, path .npz, dict .json), by row. A point — a pair of
    `line_NNNNNNN.npz` (the state of `save_state` after the row N) and `.json` beside it (the hash of the beginning of the journal,
    the parameters of the replay); the `.json` is written last, without it the `.npz` is not a point (the record has broken off)."""
    response = []
    if not os.path.isdir(folder):
        return response
    for name in sorted(os.listdir(folder)):
        m_ = _KIND_POINTS.match(name)
        if not m_:
            continue
        path = os.path.join(folder, name)
        try:
            with open(path, encoding='utf-8') as f:
                d_ = json.load(f)
        except (OSError, ValueError):
            continue
        npz = path[:-5] + '.npz'
        if os.path.exists(npz):
            response.append((int(m_.group(1)), npz, d_))
    return response


def _write_point(folder, line, state, hash_, parameters, why):
    os.makedirs(folder, exist_ok=True)
    name = os.path.join(folder, f'line_{line:07d}')
    part = f'{name}.part{os.getpid()}'     # each process has its own: two replays into one folder do not hinder each other
    save_state(part + '.npz', state)
    os.replace(part + '.npz', name + '.npz')
    with open(part + '.json', 'w', encoding='utf-8') as f:
        json.dump({'line': line, 'hash_': hash_, 'parameters': parameters, 'why': why}, f, ensure_ascii=False)
    os.replace(part + '.json', name + '.json')


def _size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def _remove(path_frac):
    for path in path_frac:            # the `.json` first: without it the `.npz` is no longer a point, even if the removal breaks off
        try:
            os.remove(path)
        except FileNotFoundError:        # another replay of the same folder has removed it
            pass


def _live(pid):
    if not pid or int(pid) == os.getpid():
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _gb(byte):
    return f'{byte / 1e9:.2f} GB' if byte >= 1e9 else f'{byte / 1e6:.1f} MB'


def _min(with_):
    with_ = int(round(with_))
    return f'{with_ // 60}:{with_ % 60:02d}'


def _sections(journal_rows):
    """1g: the number of the section of the journal after every row — how many times up to it (inclusively) the stage has changed by a mark, as the
    stage is counted by `repeat` (`txt`): answer[k] — the section after the row k, answer[0] = 0."""
    response, stage, section = [0], None, 0
    for line in journal_rows:
        if '"mark"' in line:
            try:
                z_ = json.loads(line)
            except ValueError:
                z_ = {}
            if isinstance(z_, dict) and 'mark' in z_ and str(z_.get('stage', stage)) != str(stage):
                stage, section = z_.get('stage', stage), section + 1
        response.append(section)
    return response


def assemble(journal_rows, folder, width=4800, height=3000, ground=(150, 141, 126), scale=1.0, preset=None, seed=0,
            selection=None, continue_=False, every=None, every_s=300.0, print_=None, times_per_s=30.0,
            limit=PREDEL_TOCHEK_GB, cores=None):
    """E-5, A-8: a replay with checkpoints in a folder. A point — the state of the replay after a row (as `--save`) and the hash of the
    journal up to this row; it is written before every new stage (a row with another "stage", usually the mark 1a), every
    `every` passes (None — not), every `every_sec` seconds of the count (None — not) and after the last row.
    resume=True — to begin from the nearest point up to which the beginning of the journal has not changed: after a break — from the last one,
    after an edit of a row — from the last point before it (an edit in the stage 5 does not recount the stages 1–4); the result is the same bit for bit
    as a replay from the beginning. The parameters of the replay (the scale, the seed, the preset, the canvas, the selection, the version of the physics) enter the point: with others
    the point is not taken.
    What is kept in the folder (1g): the points of the stages — the last point of every stage (this is the point 'before the stage' of the next one, at
    the last stage — the freshest) — and the intermediate ones as a ladder: denser nearer the end of the journal, rarer further away (the gap between
    neighbouring points grows with how far it is from the end), so that an edit of a recent pass inside a long stage
    starts from a point near it. Of the intermediate ones — not more than `LADDER` (12). Away go the points with which the journal has
    parted, and the scraps of a record. limit — GB per folder (None — without a limit, only `LADDER` holds): before a record
    (a place for the largest) and after it, while the folder is above the limit, goes the intermediate point whose gap
    between its neighbours is the smallest against their distance from the end; if there are no intermediate ones — the point of a stage without which the neighbours stand
    the nearest (the last one — only if it alone is above the limit). On every removal — a row into `print_` (absent — into
    stderr).
    print_ — where to write the progress (the row, the passes, the stage, gone and left), once every `every_sec` seconds, and about the points.
    The answer — (the canvas, how many passes are laid in this go, the state, from which row the go has begun)."""
    journal_rows = list(journal_rows)
    hashes = _hashes_str(journal_rows)
    section = _sections(journal_rows)
    say = print_ or (lambda s: print(s, file=sys.stderr, flush=True))
    predel_b = None if limit is None else float(limit) * 1e9
    parameters = {'physics': PHYSICS, 'width': width, 'height': height, 'ground': [float(v) for v in ground],
                 'scale': float(scale), 'preset': preset, 'seed': int(seed),
                 'selection': None if selection is None else [None if v is None else str(v) for v in selection]}
    stroke_count = [0]                             # of passes in the rows up to the k-th: for the time left and the thinning of the points
    for line in journal_rows:
        stroke_count.append(stroke_count[-1] + ('"ctrl"' in line or '"points"' in line or '"core"' in line))
    hold = {}                               # row -> (path .npz, why, the bytes of the pair)
    if os.path.isdir(folder):
        for name in sorted(os.listdir(folder)):  # the scraps of a record (killed on a record) and an `.npz` without a `.json` — not points
            path = os.path.join(folder, name)
            m_ = _KIND_PARTS.match(name)
            if m_ and not _live(m_.group(1)):
                say(f'removed the scrap of the record of the point {path} ({_gb(_size(path))})')
                _remove([path])
            m_ = _KIND_NPZ.match(name)
            if m_ and not os.path.exists(path[:-4] + '.json') and time.time() - os.path.getmtime(path) > 60:
                say(f'removed {path}: without a .json this is not a point ({_gb(_size(path))})')
                _remove([path])
    for line, path, d_ in points_folders(folder):
        pair = [path[:-4] + '.json', path]
        if d_.get('parameters') == parameters and line < len(hashes) and d_.get('hash_') == hashes[line]:
            hold[line] = (path, d_.get('why', ''), sum(_size(p_) for p_ in pair))
        else:
            why = 'the journal up to it has changed' if d_.get('parameters') == parameters else 'other parameters of the replay'
            say(f'removed the point {path} (row {line}): {why}')
            _remove(pair)

    def remove_point(line, why):
        path, was, byte = hold.pop(line)
        say(f'removed the point {path} (row {line}, {was}, {_gb(byte)}): {why}')
        _remove([path[:-4] + '.json', path])

    def displace(why):
        """To remove one point: first an intermediate one, where the ladder is the densest, the points of the stages — when there are no intermediate ones."""
        row = sorted(hold)
        poslednyaya_v = {}
        for with_ in row:
            poslednyaya_v[section[with_]] = with_
        support = set(poslednyaya_v.values())    # the last of a stage: the 'before the stage' of the next one, at the last — the freshest
        end = stroke_count[row[-1]]
        price = []
        for i, with_ in enumerate(row):
            if with_ in support:
                continue
            until, she, after = stroke_count[row[i - 1]] if i else 0, stroke_count[with_], stroke_count[row[i + 1]]
            # without it an edit of a pass between it and the next one begins earlier by 'it − to' passes; the recent is edited more often —
            # the weight of an edit at d passes from the end ~ 1 / (d + 1); the price — how many passes anew this costs on average
            price.append(((she - until) * np.log((end - she + 1) / (end - after + 1)), with_, after - until, end - after))
        if price:
            _, with_, gap, distance = min(price)
            remove_point(with_, f'{why}; an intermediate one: without it the neighbouring points are {gap} passes apart, '
                            f'the next one — {distance} passes from the last')
            return
        if len(row) == 1:
            remove_point(row[0], why + ' (raise --checkpoints-max)')
            return
        edges = [0] + row
        # without the point i the neighbours left stand at passes[next] − passes[former]: to remove the one where this is the smallest
        price = [(stroke_count[edges[i + 2]] - stroke_count[edges[i]], row[i]) for i in range(len(row) - 1)]
        remove_point(min(price)[1], why + '; no intermediate ones are left — the point of a stage')

    def tidy(over=0):
        """The ladder of the intermediate points and the limit of the folder; over — the bytes that are about to be written."""
        while len(hold) - len({section[with_] for with_ in hold}) > LADDER:
            displace(f'there are more intermediate points than {LADDER}')
        if predel_b is None:
            return
        while hold and sum(v[2] for v in hold.values()) + over > predel_b:
            if len(hold) == 1:
                displace(f'there is no place for a new point within the limit {_gb(predel_b)}' if over else
                          f'one is above the limit {_gb(predel_b)}')
                break
            displace(f'the folder is above the limit {_gb(predel_b)}')

    tidy()
    state, start_val = {}, 1
    if continue_ and hold:
        line = max(hold)
        path = hold[line][0]
        t = time.perf_counter()
        state = load_state(path)
        start_val = line + 1
        if print_:
            print_(f'continuing from the point {path} (row {line}), the loading {time.perf_counter() - t:.1f} s')
    elif print_ and continue_:
        print_(f'there are no points for this journal in {folder} — from the beginning')
    recorded = set()
    state['frames'] = {k: v for k, v in _read_frames(folder, hashes).items() if k < start_val}   # K-3: the frames of the passes
    all_total, already = len(journal_rows), stroke_count[start_val - 1]
    t0 = last_t = progress_t = time.perf_counter()
    last_n = 0

    def put_point(laid, why):
        if laid in hold or laid in recorded:
            return
        t = time.perf_counter()
        tidy(max((v[2] for v in hold.values()), default=0))
        state.get('_compute', lambda: None)()              # E-1: the passes that are still being counted on the cores — into the canvas
        _write_point(folder, laid, state, hashes[laid], parameters, why)
        path = os.path.join(folder, f'line_{laid:07d}.npz')
        recorded.add(laid)
        hold[laid] = (path, why, _size(path) + _size(path[:-4] + '.json'))
        if print_:
            print_(f'point: row {laid} ({why}), {_gb(hold[laid][2])}, the record {time.perf_counter() - t:.1f} s')
        tidy()

    def point(laid, z_, txt, n):
        nonlocal last_t, last_n, progress_t
        here = time.perf_counter()
        why = None
        if 'mark' in z_ and str(z_.get('stage', txt['stage'])) != str(txt['stage']):
            why = f'before the stage {z_["stage"]}'
        elif every and n - last_n >= every:
            why = f'{n - last_n} passes'
        elif every_s is not None and here - last_t >= every_s:
            why = f'{here - last_t:.0f} s of the count'
        if why and n > last_n and laid >= start_val:
            put_point(laid, why)
            last_t, last_n = time.perf_counter(), n
        if print_ and here - progress_t >= times_per_s:
            progress_t = here
            done = stroke_count[laid] - already
            remaining = stroke_count[-1] - stroke_count[laid]
            passed = here - t0
            score = f', about {_min(passed / done * remaining)} left' if done > 0 else ''
            print_(f'row {laid} of {all_total} ({100 * laid / max(all_total, 1):.0f} %), passes {stroke_count[laid]} of '
                   f'{stroke_count[-1]}, the stage {txt["stage"]}; gone {_min(passed)}{score}')

    h_, n = repeat(journal_rows, width, height, ground, scale, preset, seed, state=state, start_val=start_val,
                     selection=selection, point=point, cores=cores)
    end = state['line']
    if end >= start_val:
        put_point(end, 'the end of the journal')
    _write_frames(folder, hashes, state.pop('frames'))
    return h_, n, state, start_val


FRAMES = 'frames.json'


def _read_frames(folder, hashes):
    """K-3: the frames of the passes from `<folder>/frames.json` — {row: [the frame of a piece or None, …]}, only of the rows up to which the beginning of the journal
    is the same (the frame of a row depends only on the rows up to it and on itself)."""
    try:
        with open(os.path.join(folder, FRAMES), encoding='utf-8') as f:
            d_ = json.load(f)
    except (OSError, ValueError):
        return {}
    return {int(k): v[1] for k, v in d_.get('journal_rows', {}).items() if int(k) < len(hashes) and hashes[int(k)][:16] == v[0]}


def _write_frames(folder, hashes, frames):
    """K-3: the frames of the passes of the replay — into `<folder>/frames.json` with the hash of the beginning of the journal up to every row."""
    os.makedirs(folder, exist_ok=True)
    d_ = {'journal_rows': {str(k): [hashes[k][:16], v] for k, v in sorted(frames.items()) if k is not None and k < len(hashes)}}
    part = os.path.join(folder, f'{FRAMES}.part{os.getpid()}')
    with open(part, 'w', encoding='utf-8') as f:
        json.dump(d_, f, separators=(',', ':'))
    os.replace(part, os.path.join(folder, FRAMES))


def _save_as_point(path, state, folder):
    """`--save` (1g): if the point of the same row lies in the folder of the points — it is the same file byte for byte, and `--save` becomes
    a hard link to it, and not a second file of the same volume. The link takes the place whole; the file of the point and the file of `--save`
    then live apart: a removal of the point does not touch `--save`, a record over `--save` (and `Canvas.save`) breaks the link, and
    does not rewrite the point. Another disk or no links — the file itself is written."""
    if folder is not None:
        point = os.path.join(folder, f'line_{int(state["line"]):07d}.npz')
        if os.path.exists(point) and os.path.exists(point[:-4] + '.json'):
            part = f'{path}.part{os.getpid()}'
            try:
                os.link(point, part)
                os.replace(part, path)
                return
            except OSError:
                if os.path.exists(part):
                    os.remove(part)
    save_state(path, state)


def _line_draft(scale, px_on_mm):
    """M-7: the row of the result of a replay at a scale < 1 — how many passes of a soft and a narrow brush (`scale.holds_px`) of this run
    have lain below the tuning of the physics; at a scale of 1 (and more) — None."""
    if scale >= 1.0:
        return None
    m_, at_ = _BELOW.get('soft', 0), _BELOW.get('narrow_band', 0)
    p = mm_.NATIVE * scale if px_on_mm is None else float(px_on_mm)
    from .hints import _mn
    return (f'draft ×{scale:g} ({p:g} px/mm, the physics is tuned to {mm_.NATIVE:g}): below the tuning have lain '
            f'{_mn(m_, "stroke", "strokes", "strokes")} of the soft and {at_} of the narrow brush (already {mm_.NARROW_PX:g} px here) — the air and the thin '
            f'are to be judged at 1:1')


def main(argv=None):
    p_ = argparse.ArgumentParser(prog='python -m brush.replay', description='A replay of a journal of passes by the engine Brush.')
    p_.add_argument('journal', help='a .jsonl file, "-" — the standard input')
    p_.add_argument('--out', default=None, help='the finished 16-bit PNG picture (needed, except with --list)')
    p_.add_argument('--stage', default=None, help='only the passes of the stage ("stage"; without its own field — from the mark "mark" above)')
    p_.add_argument('--object', dest='subject', default=None, help='only the passes of the object ("object")')
    p_.add_argument('--list', dest='list_', action='store_true',
                   help='not to lay but to print the selected rows (the passes, the removals, the marks, the notes) with the numbers')
    p_.add_argument('--width', type=int, default=4800)
    p_.add_argument('--height', type=int, default=3000)
    p_.add_argument('--ground', type=int, nargs=3, default=(150, 141, 126), metavar=('R', 'G', 'B'))
    p_.add_argument('--scale', type=float, default=None, help='a multiplier of the coordinates and the sizes of the journal (without the key — 1; with --from — as in the saved one)')
    p_.add_argument('--preset', default=None, help='a preset for all the passes (by default a flat bristle by the size)')
    p_.add_argument('--seed', type=int, default=None, help='the seed of the journal (without the key — 0; with --from — as in the saved one)')
    p_.add_argument('--no-light', action='store_true', help='without the light by the relief')
    p_.add_argument('--light', type=float, default=None, help='the strength of the light (a restrained one by default)')
    p_.add_argument('--shadow', type=float, nargs='?', const=True, default=0.0,
                   help='a falling shadow by the relief (item 20): without a number — the working strength, a number 0–1 — the strength; without the key there is no shadow')
    p_.add_argument('--save', default=None, help='to save the state .npz: the canvas, the brushes, the scale, the seed, the number of the last row')
    p_.add_argument('--from', dest='from_', default=None, metavar='CANVAS.npz',
                   help='a finishing (K3): to take the state from the file --save and lay the journal over it; the size and the ground of the canvas — from the file')
    p_.add_argument('--start', type=int, default=None, metavar='N',
                   help='from which row of the journal to lay (the number of the row of the file, from 1); only with --from; without the key — from the row after the saved one')
    p_.add_argument('--layers', default=None, help='a folder: the RGBA layers, the map of thickness and the layer of light as separate PNGs')
    p_.add_argument('--checkpoints', default=None, metavar='FOLDER',
                   help='where to write the checkpoints (E-5); without the key — beside --out: <name>.points/')
    p_.add_argument('--no-checkpoints', dest='without_points', action='store_true', help='not to write checkpoints')
    p_.add_argument('--every', type=int, default=None, metavar='N', help='a point every N passes (without the key — by the time)')
    p_.add_argument('--every-sec', dest='every_s', type=float, default=300.0, metavar='S_',
                   help='a point every C seconds of the count (300); 0 — not by the time')
    p_.add_argument('--checkpoints-max', dest='limit', type=float, default=PREDEL_TOCHEK_GB, metavar='GB',
                   help=f'the limit of the folder of the points, GB ({PREDEL_TOCHEK_GB:g}); the excess goes away by itself, a row about every removal; 0 — without a limit')
    p_.add_argument('--cores', dest='cores', type=int, default=None, metavar='N',
                   help='E-1: how many processes count the passes (the result bit for bit as on one); without the key — KIST_CORES or the cores of the machine, not more than 16; 1 — one core')
    p_.add_argument('--resume', action='store_true',
                   help='to continue from the nearest point up to which the journal has not changed: after a break and after an edit of a row')
    but_ = p_.parse_args(argv)
    _BELOW.clear()
    if but_.list_:
        f = sys.stdin if but_.journal == '-' else open(but_.journal, encoding='utf-8')
        try:
            selected = select(f, but_.stage, but_.subject)
        finally:
            if f is not sys.stdin:
                f.close()
        for number, z_ in selected:
            if 'core' in z_ or 'points' in z_:
                z_ = {k_: v for k_, v in z_.items() if k_ not in ('core', 'points')} | {'points': len(z_.get('core', z_.get('points')))}
            print(number, json.dumps(z_, ensure_ascii=False))
        print(f'{sum(1 for _, z_ in selected if any(k_ in z_ for k_ in ("ctrl", "points", "core")))} passes', file=sys.stderr)
        return 0
    if but_.out is None:
        p_.error('--out is needed (or --list — to print the rows)')
    if but_.start is not None and but_.from_ is None:
        p_.error('--start without --from: to lay not from the beginning is possible only over a saved state')
    if but_.start is not None and but_.start < 1:
        p_.error('--start — the number of a row of the journal, from 1')
    if but_.resume and but_.from_ is not None:
        p_.error('--resume and --from — different ways: --resume takes a point from the folder of the points, --from — the file of --save')
    if but_.from_ is not None and but_.checkpoints is not None:
        p_.error('--checkpoints and --from: the points are written by a replay from the beginning of the journal; with --from — only --save')
    if but_.resume and but_.without_points:
        p_.error('--resume without points: there is nothing to continue from (take away --no-checkpoints)')
    if but_.every is not None and but_.every < 1:
        p_.error('--every — a number of passes, from 1')
    if but_.limit < 0:
        p_.error('--checkpoints-max — GB, from 0 (0 — without a limit)')
    state, start_val = {}, 1
    if but_.from_ is not None:
        t = time.perf_counter()
        try:
            state = load_state(but_.from_)
        except (OSError, ValueError, KeyError) as e:
            p_.error(f'--from: {e}')
        for key, name, given in (('--scale', 'scale', but_.scale), ('--seed', 'seed', but_.seed), ('--preset', 'preset', but_.preset)):
            if given is not None and given != state[name]:
                p_.error(f'{key} {given} — but the saved one is laid with {state[name]}: the finishing goes with the same, the key may be left out')
        but_.scale, but_.seed, but_.preset = state['scale'], state['seed'], state['preset']
        start_val = state['line'] + 1 if but_.start is None else but_.start
        print(f'the state {but_.from_}: row {state["line"]}, the loading {time.perf_counter() - t:.1f} s; laying from the row {start_val}',
              file=sys.stderr)
    but_.scale = 1.0 if but_.scale is None else but_.scale
    but_.seed = 0 if but_.seed is None else but_.seed
    t = time.perf_counter()
    f = sys.stdin if but_.journal == '-' else open(but_.journal, encoding='utf-8')
    selection = None if but_.stage is None and but_.subject is None else (but_.stage, but_.subject)
    print_ = lambda s: print(s, file=sys.stderr, flush=True)
    try:
        if but_.from_ is None and not but_.without_points:     # E-5, A-8: a replay with checkpoints
            folder = but_.checkpoints or os.path.splitext(but_.out)[0] + '.points'
            h_, n, state, _ = assemble(f, folder, but_.width, but_.height, tuple(but_.ground), but_.scale, but_.preset, but_.seed,
                                         selection=selection, continue_=but_.resume, every=but_.every, cores=but_.cores,
                                         every_s=but_.every_s or None, print_=print_, limit=but_.limit or None)
        else:
            folder = None
            h_, n = repeat(f, but_.width, but_.height, tuple(but_.ground), but_.scale, but_.preset, but_.seed,
                             print_=print_, state=state, start_val=start_val, selection=selection, cores=but_.cores)
    finally:
        if f is not sys.stdin:
            f.close()
    dt = time.perf_counter() - t
    h_.png(but_.out, light=not but_.no_light, force=but_.light, shadow=but_.shadow)
    if but_.save:
        _save_as_point(but_.save, state, folder)
    if but_.layers:
        os.makedirs(but_.layers, exist_ok=True)
        for name in h_.layers:
            h_.png_layer(os.path.join(but_.layers, f'layer_{name}.png'), name)
        h_.png_thickness(os.path.join(but_.layers, 'thickness.png'))
        h_.png_light(os.path.join(but_.layers, 'light.png'), force=but_.light, shadow=but_.shadow)
    print(f'{n} passes in {dt:.1f} s ({n / max(dt, 1e-9):.0f} per second) -> {but_.out}', file=sys.stderr)
    line = _line_draft(but_.scale, h_.px_on_mm)
    if line:
        print(line, file=sys.stderr)
    if h_.empty_strokes:     # v4, 1d: passes without a trace — by the count in the result (the word `Emptystroke` — at the first of every kind)
        print('without a trace: ' + ', '.join(f'{kind} — {k}' for kind, k in h_.empty_strokes.items()), file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
