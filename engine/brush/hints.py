"""v4, 5b (V-40 "b", DECISION DEN 18.11 12:35 +04): hints along the way — a fact of the canvas or the journal in numbers and
what is at hand.

The specification — `spec/CARD_AB_hints.md`, section "B". A hint — a line to stderr (`warnings.warn(Hint(…))`, like
`Emptystroke`) of the form `hint: <fact> — at hand: <tool>, <tool>[, …]`: a fact without judgement, no fewer than two
tools, their order reshuffled by the seed of the sheet and the number of the hint, what to do — not said. Everything said
and held back — `c.hints` (`print(c.hints)`).

Read only: pixels, seeds and the journal do not depend on the hints (the journal is a product, a hint does not go into
it). The count — per stroke, by the fields already known (the arguments of the stroke, `closed`, `color`, `wet_data` of
the response); there is no new count over pixels.

Triggers (the thresholds are in the specification):
    C1 "series"           — in a subject (without a mark — in a layer) ≥ 40 passes with one brush (the fields without a
                            name and a width; the width in steps of two), in one sector of tilt of 30° and with one load
                            (step 0.1); a wiped brush does not count;
    C3 "stage start"      — the stage is being written from the same save (or the journal — from the same first mark) for
                            the 3rd time;
    C4 "eyes"             — ≥ 1000 strokes since the last `view`, `views`, `overview`, while the canvas was output whole
                            (`png`, `picture` without a region); once per stage, on that very output; a whole output does
                            not reset the count (M-10 (b): C4 sounds on it itself) — the line says so;
    C5 "responses"        — in a subject ≥ 10 strokes without a trace, while the response of a stroke was read for fewer
                            than 1 % of the passes;
    C6 "first stroke of a layer" — the first stroke of a new layer: `closed` < 0.1; on its own stroke (with cores — at
                            the border);
    C8 "one spot over"    — a soft brush with paint went ≥ 20 times over the wet of its own layer
                            (`r_.wet_data['on_wet']` ≥ 0.5) through one tile of 64 px (the centre of the tile — under
                            the trace of the brush); once per layer;
    C10 "thick layer", C11 "rollers at the borders", C12 "impasto" — (v4, M-2) the count per layer, `hints_relief.py`;
                            only on `c.save` and `c.close` (the canvas is computed), only layers with new strokes;
    C13 "dirt on the brush" — (v4, M-4) the brush picked up wet paint of a foreign tone
                            (`r_.wet_data['to_applied']` ≥ 0.1, the tone of the trace of that pass against the named one
                            — ΔL ≥ 8 or Δa, b ≥ 0.02) and within `DIRT_STROKES` following passes, not wiped, lay further
                            than `DIRT_WIDTHS` widths from the place of picking — in the subject ≥ `THRESHOLD_DIRT` such
                            passes; in the fact — how many of the passes of this brush are in the subject and the tone of
                            the trace against the named one;
    C14 "sameness of a spot" — (v4, the mirror with an address) a zone (a subject, without a mark — a layer) with
                            ≥ 30 new passes since the last measure: the journal of the sheet — spot by spot
                            (`sameness.spots_strokes`: zone × cell of 50 mm, from 30 passes); the worst spot with a score
                            ≥ 0.6 — with its frame and what is narrow (brush, load, width, length, tilt, wiping), and how
                            many such spots the zone has; a canvas without a journal — silent;
    C17 "colouring with dots" — (v4, M-12) a zone (a subject, without a mark — a layer) with ≥ 30 new passes since the
                            last measure, and out of all its passes, by the journal of the sheet, from
                            `sameness.SHARE_POINTS` (0.3) are shorter than `sameness.SHORT` (1.5) of their own width —
                            how many and the p50 of length/width; once per zone; a canvas without a journal — silent;
    C22 "straightness"    — (DECISION DEN 26.11 17:38 +04; the yardstick — evenness, Den 26.11 20:49 +04: "if the line
                            is even, it is not a human") a zone (a subject, without a mark — a layer) with ≥ 30 new
                            passes since the last measure, and out of its passes, by the journal of the sheet, longer
                            than `STRAIGHTNESS_WIDTHS` (4) of their own widths — from `STRAIGHTNESS_STROKES` (30) —
                            even ones (`even`: within 0.05 of the width from a smooth curve in two pieces or a proper
                            wave) from `STRAIGHTNESS_SHARE` (0.9); a curve, humped, winding, trembling — no, whether it
                            is straight on the whole or an arc. In the fact — also the share of straight ones (the path
                            against the chord up to `STRAIGHT_CURVATURE`), the share in one tilt of ±15°, the edges of
                            the strips of tape (`c.tape`) over the zone, mm, and, if `c.manner(…, sample=)` was called,
                            the straight edges of the spots of the sample and of the canvas: "looks like a drawing by a
                            ruler" (straight from 0.9) or "by a French curve"; at hand — the own points of the hand,
                            the pressure and the turn along the pass; once per zone; a canvas without a journal —
                            silent;
    C23 "depth"           — (DECISION DEN 26.11 17:38 +04) on `c.save`, by the picture with light
                            (`hints_depth.py`): the subjects (from 3, the places of their strokes) have one sharpness
                            (the share of hard edges of all of them from 0.66) or a flat tone inside (the median of the
                            spread up to 45 L) — "looks like an appliqué"; once per sheet; the measure — no more often
                            than every 300 strokes;
    C15 "scale"           — (v4, M-9) the canvas is not at `mm.NATIVE` (8) px/mm, the first stroke with a brush that
                            holds px (`scale.holds_px`: narrow at 24 px and below here or at 8 px/mm, soft, dry, the rim
                            of the opaque) — once per canvas, on that stroke (with cores — at the border): which brushes
                            and widths depart from the tuning and how this one does;
    C16 "colour by formula" — (v4, M-1) out of the first `FORMULA_STROKES` passes of the subject (without a mark — of
                            the layer) with paint not from the palette (a colour without the name of a mix) and of
                            different colours among them — from `FORMULA_SHARE`; once per subject, on the hundredth pass
                            (with cores — at the border); at hand — `c.palette_from`, `c.palette`;
    C19 "wet foreign", C20 "grey with a soft brush" — (v4, G-8) on the stroke itself (with cores — at the border), by
                            `r_.foreign` and `r_.grey` of the response (`meeting.py`: the thresholds and the count): a
                            pass over a wet foreign colour — what was picked up and the shift of the tone; a soft brush
                            onto dry in a new layer — the share of the way of the tone; each — once per stage (without a
                            stage — per subject, without it — per layer);
    C21 "under the top layer" — (v4, Sl-1) on the stroke itself (with cores — at the border): the pass lay under the
                            paint of the layers above and is visible on the sheet for less than `under_top.CLOSED`
                            (0.25) of the trace (`r_.visible`, `r_.closed_flag`); once per stage, like C19;
    C9 "spread of colour" — (v4, 5d) in a subject ≥ 40 passes with paint, while the named colours of neighbouring
                            passes (the centre of a pass in one tile of 16 mm) diverged in a, b of OKLab by no more than
                            σ 0.010 and in L by no more than σ 4 (the grey scale); the count — by the named colours
                            (the argument `color` or a set), not by pixels; in the fact — also the measure
                            `c.manner(…, sample=)` of this sheet "colour in a blot" of the canvas and of the sample, if
                            it was called.

When: at the border — a change of the subject or the stage by a mark, `c.save`, `c.close`, the end of the process; C3 —
at the start (`Canvas.load(…, journal=)` or the first mark of a new journal), C4 and C6 — on their own call. Each pair
"kind × subject (layer, stage)" sounds once per sheet; at the border — one line, the senior by the order of
`SENIORITY` (the others wait, the line ends with "(more N: c.hints)"); per process — no more than three lines.

Memory: for a canvas with a journal — the file `<journal>.hints.json` (what was said, what waits, the starts, the count
per save: `load` from a stage takes the count of that save); the file is erased — the hints from the beginning. A canvas
without a journal remembers in itself.

The channel (M-2+M-4-2, DECISION DEN 18.11 23:23 +04 "A"): the said line goes to stdout as well (if stdout is not the
same file as stderr: in a terminal the line is single; at the end of the process — stderr only), while everything new
since the last output — said and waiting — goes in the field `hints` of the response of `c.view` and `c.save` (each once
per sheet, `Hints.new`). The memory is checked against the count of strokes at the start (`load(…, journal=)` — the
counter of the save, a new journal — zero) and at the border: the waiting and the said ones whose fact was counted by
strokes that are no longer in the journal are forgotten (`forget`; the key stays — the pair does not sound more often
than before).

The switch: `Canvas(…, hints=False)`, the environment `KIST_HINTS=0`, on the fly `c.hints.disable()` or one kind
`c.hints.disable('series')` (what is disabled is remembered by the file of the sheet);
`warnings.filterwarnings('ignore', category=brush.Hint)` in a script mutes stderr only (the key
`-W ignore::brush.Hint` Python rejects: the name of the module is not in Latin letters). Always silent:
`brush.replay`, `c.test`, the parts `variants` and `sweep`.
"""
import atexit
import copy
import json
import math
import os
import random
import re
import time
import warnings
import weakref

import numpy as np

from . import scale as M_

THRESHOLD_SERIES = 40        # C1
THRESHOLD_START = 3         # C3
THRESHOLD_EYE = 1000       # C4
THRESHOLD_EMPTY = 10       # C5
SHARE_READ = 0.01      # C5: the response was read for fewer than this share of the passes of the subject
THRESHOLD_CLOSED = 0.1     # C6
THRESHOLD_SPOTS = 20        # C8
ALONG_WET = 0.5         # C8
TILE = 64             # C8: px
CELL = 32             # C1: the share of the canvas under the series — in cells of this many px
SPREAD_STROKES = 40      # C9: passes with paint in the subject
SPREAD_AB = 0.010      # C9: σ of a, b OKLab (a length) of the named colours in a tile — no more than
SPREAD_L = 4.0         # C9: σ of L of the grey scale — no more than
SPREAD_MM = 16.0       # C9: the tile of neighbourhood, mm (without px/mm — 128 px)
ON_PROCESS = 3
SNAPSHOTS = 40            # the count is kept for this many last saves in the memory file
DIRT_PICKED = 0.1   # C13: what was picked up against what was laid — the picking
DIRT_L = 8.0          # C13: the tone of the trace of the picking pass against the named one: L of the grey scale
DIRT_AB = 0.02        # C13: … or a, b OKLab (a length)
DIRT_STROKES = 3         # C13: what was picked up is visible in the trace for this many following passes (measured: ΔL 16 → 4 → 2 → 0)
DIRT_WIDTHS = 8.0       # C13: "far" — further than this many widths of the brush (and not closer than 64 px)
THRESHOLD_DIRT = 2         # C13: passes with foreign paint picked up in the subject
FORMULA_STROKES = 100     # C16: the first this many passes of the subject with paint
CUT_SHARE = 0.10     # C18 (M-3): more than this share of the canvas was cut off by the knife (`c.press`)
FORMULA_SHARE = 0.8      # C16: of them, not from the palette, and of different colours among them — no less than this share
STRAIGHTNESS_WIDTHS = 4.0     # C22: what counts — passes longer than this many of their own widths (a short pass is always straight)
STRAIGHTNESS_STROKES = 30      # C22: no fewer such passes in the zone
STRAIGHT_CURVATURE = 1.005    # C22: the path against the chord no longer than this — the pass is straight (the points on one line; a spline along an arc — from 1.01)
THRESHOLD_EVENNESS = 0.05   # C22 (`even`): the path departs from a smooth curve (a French curve) by no more than this share of its width — even
EVENNESS = (0.1, 2, 0.1, 0.75, 600)   # C22: the smoothing of the path, of the widths; the pieces of the smooth curve; the wave — the departure up to a share of the spread;
                        # the threshold no less than this, px; no more points of the path (a long pass — sparser, W/8)
RIM_MM = 10.0        # C22: the rim of a strip shorter than this over the zone — not in the fact (a cell of 32 px touches the neighbouring zone)
STRAIGHTNESS_SHARE = 0.9      # C22: even ones from this share (the sheets of the runs 18–26.11: `gesture` passes over 2–4 points — 0.93–1.0)

KINDS = {'S_1': 'series', 'S_3': 'stage start', 'S_4': 'eyes', 'S_5': 'responses', 'S_6': 'first stroke of a layer', 'S_8': 'one spot over',
        'S_9': 'spread of colour', 'S_10': 'thick layer', 'S_11': 'rollers at the borders', 'S_12': 'impasto', 'S_13': 'dirt on the brush',
        'S_14': 'sameness of a spot', 'S_15': 'scale', 'S_16': 'colour by formula', 'S_17': 'colouring with dots', 'S_18': 'cut by the knife',
        'S_19': 'wet foreign', 'S_20': 'grey with a soft brush', 'S_21': 'under the top layer', 'S_22': 'straightness', 'S_23': 'depth'}
SENIORITY = ('S_21', 'S_19', 'S_20', 'S_15', 'S_3', 'S_6', 'S_16', 'S_17', 'S_23', 'S_13', 'S_11', 'S_10', 'S_14', 'S_1', 'S_22', 'S_12', 'S_18', 'S_8', 'S_9', 'S_5', 'S_4')
EYES = ('view', 'views', 'overview', 'difference', 'transition', 'mean', 'windows', 'grey', 'darker', 'gap_map', 'grooves',
         'sameness', 'regularity', 'manner', 'sweep', 'grid')
_LOOK = ('view', 'views', 'overview')           # C4: after them the count of strokes is from zero
_FOLDER = os.path.dirname(os.path.abspath(__file__))
_at_end = [False]                                  # `_process_end` is running
_in_process = [0]                                   # the lines said by this process
_live = weakref.WeakSet()


class Hint(UserWarning):
    """5b: a hint along the way — a fact of the canvas and what is at hand (`c.hints`, to switch off — `Canvas(…, hints=False)`)."""


_format_previous = warnings.formatwarning


def _format_hint(message, category, filename, lineno, line=None):
    """5d (the tail of 5b): in stderr a hint is a line of its own `hint: …`, without "Hint:" before it and without the line
    of the source under it; the other warnings — as they were."""
    if isinstance(category, type) and issubclass(category, Hint):
        return f'{message}\n'
    return _format_previous(message, category, filename, lineno, line)


warnings.formatwarning = _format_hint


def enabled(hints=None):
    """The argument `hints=` of the canvas: None — by the environment `KIST_HINTS` (0 — switched off), otherwise as given."""
    if hints is None:
        return os.environ.get('KIST_HINTS', '1').strip() not in ('0', 'no', 'false', 'False', 'off')
    return bool(hints)


def _reset_process():
    """For tests: the count of the lines of the process — from zero (a new process)."""
    _in_process[0] = 0


def _ch_(v, n=1):
    return f'{v:.{n}f}'.replace('.', ',')


def _z_(text):
    """The words of the response of a stroke — with commas in the numbers, like all the hints."""
    return re.sub(r'(?<=\d)\.(?=\d)', ',', text)


def _mn(n, one, two, five):
    n = int(n)
    if n % 10 == 1 and n % 100 != 11:
        return f'{n} {one}'
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return f'{n} {two}'
    return f'{n} {five}'


def _hermite_basis(t, k):
    """C22: the basis of a cubic in `k` pieces with a smooth tangent (the knots every 1/k, in a knot — a point and a
    tangent) at the points `t` (0–1): the values, the first and the second derivatives in t — three matrices N×2(k+1)."""
    h = 1.0 / k
    i = np.minimum((t / h).astype(np.int64), k - 1)
    s = t / h - i
    s2, s3 = s * s, s * s * s
    f_ = [(2 * s3 - 3 * s2 + 1, 6 * s2 - 6 * s, 12 * s - 6), ((s3 - 2 * s2 + s) * h, (3 * s2 - 4 * s + 1) * h, (6 * s - 4) * h),
         (-2 * s3 + 3 * s2, -6 * s2 + 6 * s, -12 * s + 6), ((s3 - s2) * h, (3 * s2 - 2 * s) * h, (6 * s - 2) * h)]
    out = []
    for pr in range(3):
        B = np.zeros((len(t), 2 * (k + 1)))
        r = np.arange(len(t))
        for j, (column, f) in enumerate(zip((2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3), f_)):
            B[r, column] = f[pr] / h ** pr
        out.append(B)
    return out


def _to_template(p, t):
    """C22: the greatest departure of the points `p` (N×2, px, along the length `t` 0–1) from a smooth curve of `EVENNESS[1]`
    pieces (a cubic with a smooth tangent: a line, an arc, a clothoid, an S with one bend — a French curve over 2–3
    points), px. Fitted by least squares, a point — to the foot of its perpendicular (4 steps of Newton)."""
    k = int(EVENNESS[1])
    for step in range(5):
        B, B1, B2 = _hermite_basis(t, k)
        c = np.linalg.lstsq(B, p, rcond=None)[0]
        f, d1, d2 = B @ c, B1 @ c, B2 @ c
        if step == 4:
            break
        e = p - f
        H = (d1 * d1).sum(1) - (e * d2).sum(1)
        t = np.maximum.accumulate(np.clip(t + np.where(H > 1e-9, (e * d1).sum(1) / np.maximum(H, 1e-9), 0.0), 0.0, 1.0))
    d1 = d1 / np.maximum(np.hypot(*d1.T), 1e-12)[:, None]
    return float(np.abs(((p - f) * np.stack([-d1[:, 1], d1[:, 0]], 1)).sum(1)).max())


def _wave(p, W):
    """C22: whether the path `p` (N×2, px) of a brush of width `W` is a proper wave: across the chord — a parabola plus a
    sine with a period from 1.5 widths to the chord, and the path departs from them by no more than `EVENNESS[2]` of the
    spread of the sine."""
    h_ = p[-1] - p[0]
    Lh = float(np.hypot(*h_))
    if Lh < 3.0 * W:
        return False
    h_ /= Lh
    v, y = (p - p[0]) @ h_, (p - p[0]) @ np.array([-h_[1], h_[0]])
    if np.any(np.diff(v) <= 0.0):
        return False
    Q = np.linalg.qr(np.stack([np.ones_like(v), v / Lh, (v / Lh) ** 2], 1))[0]
    y = y - Q @ (Q.T @ y)

    def sine(P):
        S = np.stack([np.sin(2 * np.pi * v[:, None] / P), np.cos(2 * np.pi * v[:, None] / P)], 1)   # N×2×k
        S = S - np.einsum('ij,jak->iak', Q, np.einsum('ij,iak->jak', Q, S))
        a, b, c = (S[:, 0] ** 2).sum(0), (S[:, 0] * S[:, 1]).sum(0), (S[:, 1] ** 2).sum(0)
        g0, g1 = (S[:, 0] * y[:, None]).sum(0), (S[:, 1] * y[:, None]).sum(0)
        dt = np.maximum(a * c - b * b, 1e-12)
        k0, k1 = (c * g0 - b * g1) / dt, (a * g1 - b * g0) / dt
        return y[:, None] - S[:, 0] * k0 - S[:, 1] * k1, np.hypot(k0, k1)

    PP = np.geomspace(1.5 * W, Lh, 240)
    i = int(np.argmin((sine(PP)[0] ** 2).sum(0)))
    lo, hi = PP[max(i - 1, 0)], PP[min(i + 1, len(PP) - 1)]
    for _ in range(20):
        a, b = lo + (hi - lo) * 0.382, lo + (hi - lo) * 0.618
        ea, eb = ((sine(np.array([a, b]))[0]) ** 2).sum(0)
        lo, hi = (lo, b) if ea < eb else (a, hi)
    r, A = sine(np.array([(lo + hi) / 2]))
    return bool(np.abs(r[:, 0]).max() <= EVENNESS[2] * A[0])


def even_map(m_):
    """C22: whether a pass of the journal is even (the stroke of `sameness.strokes_journal`) — by the word of Den 26.11 20:49
    +04 "the hint must keep silent on curves, uneven, trembling lines — no matter whether it is an arc or a straight
    line. If the line is even, it is not a human."
    Even is the one whose curvature along the length is simple: the path (the spline of the points `"ctrl"`,
    `path._axial`, or its own points `"points"`, `"core"`; every W/8, no more than `EVENNESS[4]` points, smoothed over
    `EVENNESS[0]` of the width, no less than 1.5 px) departs from the best smooth curve of `EVENNESS[1]` pieces
    (`_to_template`: a line, an arc, a clothoid, an S with one bend) by no more than `THRESHOLD_EVENNESS` of its width
    (no less than `EVENNESS[3]` px — finer the eye does not see), or it goes as a proper wave (`_wave`). A hump, a dent,
    a kink, a winding, a tremor — uneven, on a straight base and on an arc. Remembered in the stroke (`m['_r']`)."""
    r_ = m_.get('_r')
    if r_ is not None:
        return r_
    z_, W = m_['record'], max(float(m_['width']), 1e-6)
    if 'ctrl' in z_:
        from .path import _axial
        t_ = _axial(np.asarray([list(q) for q in z_['ctrl']], np.float64)[:, :2], step=max(W / 8, 0.5))[0]
    else:
        a = np.asarray([list(q) for q in z_.get('points', z_.get('core')) or []], np.float64)
        t_ = a.reshape(len(a), -1)[:, :2] if a.size else np.zeros((0, 2))
    r_ = True
    if len(t_) >= 3:
        from scipy.ndimage import gaussian_filter1d
        d = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(t_, axis=0).T))])
        h = max(W / 8, 0.5)
        n = int(d[-1] / h) + 1
        if n >= 12:
            n = min(n, EVENNESS[4])
            u = np.linspace(0.0, d[-1], n)
            p = np.stack([np.interp(u, d, t_[:, 0]), np.interp(u, d, t_[:, 1])], 1)
            p = gaussian_filter1d(p, max(EVENNESS[0] * W, 1.5) / (u[1] - u[0]), axis=0, mode='nearest')
            r_ = _to_template(p, u / u[-1]) <= max(THRESHOLD_EVENNESS * W, EVENNESS[3]) or _wave(p, W)
    m_['_r'] = bool(r_)
    return m_['_r']


LINE = 230            # 5d: the line of a hint — up to this many characters (without "(more N: c.hints)")


def fit(head, parts, tail, tools, leaves=None):
    """A fact: a head, the parts in order, a tail. While the line `hint: <fact> — at hand: <tools>` is longer than
    `LINE`, the parts leave one by one — in the order of `leaves` (the numbers of the parts; None — from the end); the
    head and the tail stay (C22, C23)."""
    parts = list(parts)
    for i in (reversed(range(len(parts))) if leaves is None else leaves):
        if len(f'hint: {head}{"".join(parts)}{tail} — at hand: ' + ', '.join(tools)) <= LINE:
            break
        parts[i] = ''
    return head + ''.join(parts) + tail


def _time(with_):
    return f'{_ch_(with_ / 60.0)} min' if with_ >= 90 else f'{with_:.0f} s'


def _fresh_count():
    return {'resp_': {}, 'with_': {}, 'after_eye': 0, 'outputs': 0, 'k_': {}, 'new_cells_layers': {}}


def to_json(v):
    if isinstance(v, set):
        return sorted(v)
    raise TypeError(type(v))


def _from_json(with_):
    for resp_ in with_.get('resp_', {}).values():
        for s in resp_['series_all'].values():
            s[4] = set(s[4])
    return with_


def _difference(old, new_val):
    """Nt-2: what to do with `new_val` (a count or its part) to get `old`; equal — {}, None — it is simpler to take `old`
    whole. For a dict — {'=': {key: value}, '-': {key: 1}, '~': {key: the difference deeper}} (the order of the keys is
    kept: another — None); for a list of the same length — {'[': {number: the difference}} (more than half changed —
    None); for a set — {'s': what to remove, 'a': what to add}; whole — {'*': value}. The snapshots are only read."""
    if old is new_val:
        return {}
    if type(old) is not type(new_val):
        return None
    if isinstance(old, dict):
        left_out = [k_ for k_ in new_val if k_ not in old]
        if [k_ for k_ in new_val if k_ in old] + [k_ for k_ in old if k_ not in new_val] != list(old):
            return None
        z_, g_ = {}, {}
        for k_, v in old.items():
            if k_ not in new_val:
                z_[k_] = v
                continue
            r_ = _difference(v, new_val[k_])
            if r_ is None:
                z_[k_] = v
            elif r_:
                g_[k_] = r_
        r_ = {}
        if z_:
            r_['='] = z_
        if left_out:
            r_['-'] = {k_: 1 for k_ in left_out}
        if g_:
            r_['~'] = g_
        return r_
    if isinstance(old, (list, tuple)):
        if len(old) != len(new_val):
            return None
        g_ = {}
        for i, (v, n_) in enumerate(zip(old, new_val)):
            r_ = _difference(v, n_)
            if r_ is None:
                g_[i] = {'*': v}
            elif r_:
                g_[i] = r_
        if 2 * len(g_) > len(old):              # most of it changed — whole is shorter
            return None
        return {'[': g_} if g_ else {}
    if isinstance(old, (set, frozenset)):
        if old == new_val:
            return {}
        return {'s': _along_order(new_val - old), 'a': _along_order(old - new_val)}
    return {} if old == new_val else None


def _kind_file(v):
    """Nt-2: the count the way the memory file will read it: the keys of a dict — as a string, as json writes them (a
    repeated key — the value of the last one), tuples — as lists; sets — as sets (the file writes them as a list in
    order). The difference of the snapshots is counted on this form: an unwrapped snapshot — the same one that would be
    read from the file whole."""
    if isinstance(v, dict):
        d_ = {}
        for k_, x in v.items():
            d_[_key_json(k_)] = _kind_file(x)
        return d_
    if isinstance(v, (list, tuple)):
        return [_kind_file(x) for x in v]
    return v


def _key_json(k_):
    if isinstance(k_, str):
        return k_
    return json.loads(json.dumps({k_: 0})).popitem()[0]


def _along_order(m_):
    try:
        return sorted(m_)
    except TypeError:
        return sorted(m_, key=repr)


def _with_difference(new_val, r_):
    """The reverse of `_difference`: a part of a snapshot out of the same part of the one following it and of its own
    difference. What was not touched — the same objects (the snapshots are not edited), `new_val` is not touched. `r_` —
    as the memory file records it (the keys and the numbers — as strings) or as it was counted; a set from the file
    arrives as a list — the answer is then a set."""
    if not r_:
        return new_val
    if '*' in r_:
        return r_['*']
    if '[' in r_:
        with_ = list(new_val)
        for i, ri in r_['['].items():
            with_[int(i)] = _with_difference(with_[int(i)], ri)
        return with_
    if 's' in r_ or 'a' in r_:                # the way the file writes a set: as a list in order (`_to_json`)
        return sorted((set(new_val) - set(r_.get('s', ()))) | set(r_.get('a', ())))
    z_, left_out, g_ = r_.get('=', {}), r_.get('-', {}), r_.get('~', {})
    with_ = {}
    for k_, v in new_val.items():
        if k_ in left_out:
            continue
        with_[k_] = z_[k_] if k_ in z_ else _with_difference(v, g_[k_]) if k_ in g_ else v
    for k_, v in z_.items():
        if k_ not in with_:
            with_[k_] = v
    return with_


class _Account:
    """A mark in the response of a stroke: the first reading of its fields — into the count "the response was read" of the subject (C5). It does not go into pickle."""
    __slots__ = ('p_', 'subject', 'stage')

    def __init__(self, p_, subject, stage):
        self.p_, self.subject, self.stage = weakref.ref(p_), subject, stage

    def read(self):
        p_ = self.p_()
        if p_ is not None:
            resp_ = p_.count['resp_'].get(self.subject)
            if resp_ is not None:
                resp_['read'] += 1
            eh = p_.count.get('eh', {}).get(self.stage)           # Sv-1
            if eh is not None:
                eh['read_back'] += 1
            p_.called('response')

    def __reduce__(self):
        return (type(None), ())


def warn_hint(message, stacklevel=2, prefixes=None):
    """warnings.warn with skip_file_prefixes where the interpreter has it (3.12+) and without it elsewhere."""
    prefixes = (_FOLDER,) if prefixes is None else prefixes
    try:
        warnings.warn(message, stacklevel=stacklevel, skip_file_prefixes=prefixes)
    except TypeError:                                    # python < 3.12: no skip_file_prefixes
        warnings.warn(message, stacklevel=stacklevel)


def function_taken(name):
    """Sv-1: a function was called outside the canvas (`load_for`, `blend_for`, `measure`) — the tool of the hints goes into the count."""
    for p_ in list(_live):
        if p_.on and p_._pid == os.getpid():
            p_.called(name)


class Hints:
    """`c.hints`: what was said and what waits; `disable()`, `disable('series')`. `print(c.hints)` — everything as lines."""

    def __init__(self, canvas=None, on=True, journal=None, fresh=True):
        self._h_ = None if canvas is None else weakref.ref(canvas)
        self.on = bool(on)
        self.off = set()
        self.said = []           # [{'kind', 'key', 'text', 'counter'}]: the counter — of the strokes of the canvas when the fact was counted
        self.wait = []
        self.forgotten = []            # the keys of the forgotten ones (`forget`): the pair does not sound again
        self.given = set()         # the keys already given in the field `hints` (`new_cells`)
        self.starts = {}             # the key of a start -> {'n', 'previous': [strokes, s], 'going': [strokes, s]}
        self.snapshots = {}            # 'file#counter' -> the count at the moment of the save
        self._differences = {}          # Nt-2: the key of a snapshot -> (the snapshot, the next one, the difference to it) — for the memory file
        self._file_kinds = {}             # Nt-2: the key of a snapshot -> (the snapshot, the same in the form of the file, `_kind_file`)
        self.taken_count = {}             # Sv-1: the calls of the tools of the hints per sheet (`called`)
        self.eyes = {}             # the calls of each eye and each measure per sheet
        self.sample = None         # C9: "colour in a blot" p50 [canvas, sample] of the last `c.manner(…, sample=)`
        self.sample_edges = None    # C22, C23: {'straight': [canvas, sample], 'hard': [canvas, sample]} of the same measure
        self.count = _fresh_count()
        self.path = None
        self._journal = None         # C14: the mirror of spots reads the journal of the sheet
        self._start = None           # (the key, the counter of the canvas, the time)
        self._first = False        # a new journal: the start is counted from the first mark
        if journal is not None and self.on:
            self._journal = os.path.abspath(os.fspath(journal))
            self.path = self._journal + '.hints.json'   # the end of the process may come from another folder
            self._read()
            self._first = True
            if self.on and fresh:
                self.forget(0)          # the journal is written from the beginning: everything counted by the former strokes is erased
        self._pid = os.getpid()     # a branch process (cores, variants) with a copy of the canvas is silent and writes no file
        if self.on:
            _live.add(self)

    # ------------------------------------------------------------ outside
    def disable(self, kind=None):
        """Switch off all the hints (the kind None) or one kind: 'series', 'stage start', 'eyes', 'responses', 'first stroke
        of a layer', 'one spot over', …, 'cut by the knife' (or 'C1'…'C18'). For a canvas with a journal what is
        switched off is remembered by the file of the sheet."""
        if kind is None:
            self.on = False
        else:
            k_ = kind if kind in KINDS else {v: k for k, v in KINDS.items()}.get(kind)
            if k_ is None:
                raise ValueError(f'hints.disable: there is no kind {kind!r} (there are: {", ".join(KINDS.values())})')
            self.off.add(k_)
            self.wait = [p_ for p_ in self.wait if p_['kind'] != k_]
        self._write(always=True)

    def new_cells(self):
        """The channel: the texts of the hints (said and waiting) that were not yet in the field `hints` of the response; each
        — once per sheet. The field `hints` of the response of `c.view` and `c.save`."""
        if not self.on:
            return []
        n_ = [p_ for p_ in self.said + self.wait if p_['key'] not in self.given]
        if n_:
            for p_ in n_:
                p_.setdefault('taken_count', self._how_much(p_))
            self.given.update(p_['key'] for p_ in n_)
            self._write()
        return [p_['text'] for p_ in n_]

    # ------------------------------------------------------------ Sv-1: the summary of a stage
    def called(self, name):
        self.taken_count[name] = self.taken_count.get(name, 0) + 1

    def _how_much(self, p_):
        from .summary import tools
        return sum(self.taken_count.get(and_, 0) for and_ in tools(p_['text']))

    def unanswered(self):
        """The said ones (or given in the field `hints`) after which not one of their tools has been called at hand."""
        return [p_ for p_ in self.said + self.wait if 'taken_count' in p_ and self._how_much(p_) == p_['taken_count']]

    def strokes_sheet(self):
        """The strokes of the journal of the sheet (read through) and its meta: (strokes, meta); no journal or it does not read — None."""
        if self._journal is None:
            return None
        from . import sameness as O_
        d_ = self.__dict__.get('_reread')
        if d_ is None or d_.path != self._journal:
            d_ = self.__dict__['_reread'] = O_.Readthrough(self._journal)
        try:
            return d_.strokes(), d_.meta
        except (OSError, ValueError):
            self.__dict__.pop('_reread', None)
            return None

    def summary(self, stage, aloud=False):
        """Sv-1: the summary of a stage (None — without a stage). aloud — also to stdout if new strokes landed since the last summary of the stage."""
        from . import summary as S_
        key = '' if stage is None else str(stage)
        t_ = S_.assemble(self, key)
        if t_ and aloud:
            eh = self.count['eh'][key]
            if eh['stroke_count'] > eh['said']:
                eh['said'] = eh['stroke_count']
                try:
                    print(t_, flush=True)
                except (OSError, ValueError):
                    pass
        return t_

    def stage_summary(self, h_):
        """The stage the summary is about now: the current one; if it has no strokes (the stage is given by the strokes
        themselves) — the stage of the last stroke, if nothing has been said about it yet."""
        eh = self.count.get('eh', {})
        key = '' if h_._stage is None else str(h_._stage)
        if not eh.get(key, {}).get('stroke_count'):
            k_ = self.count.get('last stage')
            if k_ in eh and eh[k_]['stroke_count'] > eh[k_]['said']:
                return k_
        return key

    def forget(self, counter):
        """The check against the journal: the hints counted after `counter` strokes (or without a mark of the count) — by
        strokes that are no longer in the journal (a restart of the stage from a save, the sheet from the beginning) —
        leave the said and the waiting ones, the key — into `forgotten`; the count per save later than this one — too."""
        erased = lambda p_: p_.get('counter') is None or p_['counter'] > counter
        for sp in (self.said, self.wait):
            for p_ in [p_ for p_ in sp if erased(p_)]:
                sp.remove(p_)
                if p_['key'] not in self.forgotten:
                    self.forgotten.append(p_['key'])
                self.given.discard(p_['key'])
        for k_ in [k_ for k_ in self.snapshots if int(k_.rsplit('#', 1)[1]) > counter]:
            del self.snapshots[k_]

    def __iter__(self):
        return iter([p_['text'] for p_ in self.said + self.wait])

    def __len__(self):
        return len(self.said) + len(self.wait)

    def __str__(self):
        if not self.on and not len(self):
            return 'the hints are switched off'
        ch_ = [f'hints: said {len(self.said)}, waiting {len(self.wait)}' + ('' if self.on else ' (switched off)')
             + (f'; the kinds switched off: {", ".join(KINDS[k_] for k_ in sorted(self.off))}' if self.off else '')]
        ch_ += ['  said:    ' + p_['text'] for p_ in self.said]
        ch_ += ['  waiting: ' + p_['text'] for p_ in self.wait]
        return '\n'.join(ch_)

    __repr__ = __str__

    # ------------------------------------------------------------ memory
    def _read(self):
        try:
            with open(self.path, encoding='utf-8') as f:
                d_ = json.load(f)
        except (OSError, ValueError):
            return
        self.said, self.wait = list(d_.get('said', [])), list(d_.get('wait', []))
        self.starts, self.eyes = dict(d_.get('starts', {})), dict(d_.get('eyes', {}))
        self.sample = d_.get('sample')
        self.sample_edges = d_.get('sample_edges')
        self.taken_count = dict(d_.get('taken_count', {}))
        self.snapshots = self._snapshots_file(d_)
        self.off = set(d_.get('off', []))
        self.forgotten, self.given = list(d_.get('forgotten', [])), set(d_.get('given', []))
        if d_.get('off_all_items'):
            self.on = False

    def _snapshots_file(self, d_):
        """Nt-2: the snapshots of the count from the memory file. "snapshots" — the last one whole (for a file before Nt-2 —
        all of them whole), "snaps_back" — [[key, difference], …] of the former ones in order: each — by a difference to
        the one following it (`_difference`)."""
        full = d_.get('snapshots', {})
        back_idx = d_.get('snaps_back', [])
        if not back_idx or len(full) != 1:
            return {k_: _from_json(v) for k_, v in full.items()}
        (k_posl, txt), = full.items()
        chain = [(k_posl, txt)]
        for k_, r_ in reversed(back_idx):
            txt = _with_difference(txt, r_)
            chain.append((k_, txt))
        chain.reverse()
        for (k_, with_), (_, sl), (_, r_) in zip(chain, chain[1:], back_idx):
            self._differences[k_] = (with_, sl, r_)         # already counted: the write does not count them anew
        snapshots = {k_: _from_json(with_) for k_, with_ in chain}
        self._file_kinds = {k_posl: (snapshots[k_posl], snapshots[k_posl])}     # what was read from the file — already in its form
        return snapshots

    def _snapshots_for_file(self):
        """Nt-2: the snapshots for the memory file — the last one whole, the former ones by a difference to the next (the file
        does not grow as "saves × the whole count"). The difference of a pair is counted once: the snapshots are not
        edited after a save."""
        keys = list(self.snapshots)
        if len(keys) < 2:
            self._differences, self._file_kinds = {}, {}
            return {k_: self.snapshots[k_] for k_ in keys}, None
        views = self._file_kinds

        def kind(k_):                               # the form of the file — once per snapshot, and only for the pair being counted
            with_, was = self.snapshots[k_], views.get(k_)
            if was is None or was[0] is not with_:
                was = views[k_] = (with_, _kind_file(with_))
            return was[1]
        back_idx, raznicy = [], {}
        for k_, sl in zip(keys, keys[1:]):
            with_, n_ = self.snapshots[k_], self.snapshots[sl]
            was = self._differences.get(k_)
            if was is not None and was[0] is with_ and was[1] is n_:
                r_ = was[2]
            else:
                r_ = _difference(kind(k_), kind(sl))
                if r_ is None:
                    r_ = {'*': with_}
            raznicy[k_] = (with_, n_, r_)
            back_idx.append([k_, r_])
        self._differences = raznicy
        self._file_kinds = {keys[-1]: views[keys[-1]]} if keys[-1] in views else {}    # the next pair needs only the last one
        return {keys[-1]: self.snapshots[keys[-1]]}, back_idx

    def _write(self, always=False):
        if self.path is None or (not self.on and not always) or self._pid != os.getpid():
            return
        snapshots, back_idx = self._snapshots_for_file()
        d_ = {'said': self.said, 'wait': self.wait, 'starts': self.starts, 'eyes': self.eyes,
             'off': sorted(self.off), 'off_all_items': not self.on, 'snapshots': snapshots, 'sample': self.sample,
             'sample_edges': self.sample_edges, 'forgotten': self.forgotten, 'given': sorted(self.given), 'taken_count': self.taken_count}
        if back_idx:
            d_['snaps_back'] = back_idx
        part = f'{self.path}.part{os.getpid()}'
        try:
            with open(part, 'w', encoding='utf-8') as f:
                json.dump(d_, f, ensure_ascii=False, default=to_json, separators=(',', ':'))
            os.replace(part, self.path)
        except OSError:
            pass

    # ------------------------------------------------------------ service
    def _canvas(self):
        return None if self._h_ is None else self._h_()

    def quietly(self, h_):
        return not self.on or self._pid != os.getpid() or h_.__dict__.get('_quiet', 0) or h_.__dict__.get('_quietly', 0)

    def _add(self, kind, key, fact, tools):
        if kind in self.off or key in self.forgotten or any(p_['key'] == key for p_ in self.said + self.wait):
            return
        h_ = self._canvas()
        and_ = list(tools)
        random.Random(f'{0 if h_ is None else h_.seed}:{len(self)}').shuffle(and_)   # rule 3: the first one does not become a path
        self.wait.append({'kind': kind, 'key': key, 'text': f'hint: {fact} — at hand: ' + ', '.join(and_),
                          'counter': 0 if h_ is None else int(h_._counter)})

    def _say(self):
        """The border: one line — the senior of the waiting ones; no more than `ON_PROCESS` lines per process."""
        if not self.on or not self.wait or _in_process[0] >= ON_PROCESS:
            return
        self.wait.sort(key=lambda p_: SENIORITY.index(p_['kind']))
        p_ = self.wait.pop(0)
        self.said.append(p_)
        p_.setdefault('taken_count', self._how_much(p_))
        _in_process[0] += 1
        self._write()               # said — to the file at once: at the end of the process the border wrote the file before the line,
                                       # and the next process said it again
        text = p_['text'] + (f' (more {len(self.wait)}: c.hints)' if self.wait else '')
        warn_hint(Hint(text), stacklevel=2)
        if not _at_end[0]:            # the end of the process: the stdout of the script is already over (its last line is being read) —
            _to_stdout(text)           # only stderr is there, and the field of the response gets the line next process

    @staticmethod
    def _name(key):
        return f'subject "{key.split(":", 1)[1]}"' if key.startswith('resp_:') else f'layer "{key.split(":", 1)[1]}"'

    @staticmethod
    def _selection(key):
        return f'subject={key.split(":", 1)[1]!r}' if key.startswith('resp_:') else f'layer={key.split(":", 1)[1]!r}'

    # ------------------------------------------------------------ the stroke
    def stroke_accepted(self, h_, points, brush, load, layer, subject, new_layer, paints, name_brushes=None, mix=False, stage=None):
        """`Canvas._accept_stroke`: C1 (series), C4 (strokes without eyes); the layers and the spots of the subject (C10–C12);
        the mark of the stroke for `stroke_lay` (C5, C6, C8, C13)."""
        with_ = self.count
        with_['after_eye'] += 1
        ko = ('resp_:' + str(subject)) if subject is not None else ('with_:' + str(layer))
        resp_ = with_['resp_'].setdefault(ko, {'stroke_count': 0, 'series_all': {}, 'empty_strokes': {}, 'read': 0})
        resp_['stroke_count'] += 1
        n_ = brush.load if load is None else load
        try:
            wiped = brush.thickness_film(n_) <= 0.0
        except Exception:                                    # noqa: BLE001 — a load the stroke will not take anyway
            wiped = False
        t_ = np.asarray(points, np.float64)
        t_ = t_[:, :2] if t_.ndim == 2 and t_.shape[1] >= 2 else np.zeros((0, 2))
        sh_ = float(brush.width_mm * h_.px_on_mm) if brush.width_mm is not None and h_.px_on_mm else float(brush.width)
        soft = getattr(brush, 'border', 0.0) > 0.0 and brush.shape != 'palette_knife'
        if not wiped and len(t_):
            from dataclasses import asdict
            fields = {k_: v for k_, v in asdict(brush).items() if k_ not in ('name', 'width', 'width_mm')}
            chord = t_[-1] - t_[0]
            if math.hypot(*chord) > 1e-6:
                tilt_val = math.degrees(math.atan2(chord[1], chord[0])) % 180.0
                sector = int(((tilt_val + 15.0) % 180.0) // 30.0)
            else:
                sector = -1
            ng = f'{int(math.floor(float(n_) / 0.1))}' if isinstance(n_, (int, float)) else str(n_)
            key = json.dumps([fields, int(math.floor(math.log2(max(sh_, 1e-3)))), sector, ng], sort_keys=True, ensure_ascii=False)
            s = resp_['series_all'].get(key)
            if s is None:
                slovo_ng = (f'with a load of {_ch_(int(ng) / 10)}–{_ch_(int(ng) / 10 + 0.1)}' if isinstance(n_, (int, float))
                            else f'with the load "{n_}"')
                s = resp_['series_all'][key] = [0, f'{"soft" if soft else brush.shape} {sh_:.0f} px', sector, slovo_ng, set()]
            s[0] += 1
            kl = _cells(t_, sh_ / 2.0, h_.full_width, h_.full_height)
            s[4].update(kl)
            if paints:                                         # M-2, C12: the spots and layers of the subject
                nx = math.ceil(h_.full_width / CELL)
                mask = int(resp_.get('spots', '0'), 16)
                for c in kl:
                    mask |= 1 << ((c // 100000) * nx + c % 100000)
                resp_['spots'] = format(mask, 'x')
                resp_.setdefault('layers', {})[str(layer)] = 1
                with_.setdefault('new_cells_layers', {})[str(layer)] = 1
        if paints and not wiped and len(t_):                # C9: the named colour of the pass — into the tile of its centre
            t_mm = SPREAD_MM * h_.px_on_mm if h_.px_on_mm else 128.0
            c_ = t_.mean(axis=0)
            pl = resp_.setdefault('cveta', {}).setdefault(f'{int(c_[1] // t_mm)}:{int(c_[0] // t_mm)}', [0.0] * 7)
            resp_['with_paint'] = resp_.get('with_paint', 0) + 1
            for x, d_ in _cveta(paints):
                pl[0] += d_
                for i in range(3):
                    pl[1 + i] += d_ * x[i]
                    pl[4 + i] += d_ * x[i] * x[i]
        label = {'resp_': ko, 'layer': str(layer)}
        label['eh'] = '' if stage is None else str(stage)       # Sv-1
        if new_layer:
            self.called('new layer')
        label['stage'] = ('eh:' + str(stage)) if stage is not None else ko      # G-8: once per stage
        if paints and not wiped and len(t_) and resp_.get('formula') != 0:     # M-1, C16: the first 100 passes with paint
            f_ = resp_.setdefault('formula', [0, 0, []])
            f_[0] += 1
            if not mix:
                f_[1] += 1
                klyuch_cveta = ':'.join(f'{float(v):.4f}' for c, d_ in paints for v in (*np.asarray(c).ravel(), d_))
                if klyuch_cveta not in f_[2]:
                    f_[2].append(klyuch_cveta)
            if f_[0] >= FORMULA_STROKES:
                different = len(f_[2])
                if f_[1] >= FORMULA_SHARE * f_[0] and different >= FORMULA_SHARE * f_[1]:
                    self._add('S_16', 'S_16:' + ko, fact_formulas(self._name(ko), f_[0], f_[1], different),
                                   TOOLS_FORMULAS + [f'h_.sameness({self._selection(ko)})'])
                    label['formula'] = 1
                resp_['formula'] = 0                               # once per subject: the first hundred is counted
        if h_.px_on_mm is not None and float(h_.px_on_mm) != M_.NATIVE and 'S_15:canvas' not in self._keys():   # M-9
            what = M_.holds_px(brush, n_, h_.px_on_mm)
            if what:
                self._scale(h_, brush, name_brushes, what, sh_)
                label['scale'] = 1
        if new_layer and not wiped and paints:
            label['fresh'] = _lightness(paints)
        if soft and not wiped and len(t_):
            label['tiles'] = _tiles(t_, sh_ / 2.0)
        if paints and not wiped and len(t_):                # C13: the brush, the place of the pass, the named tone
            from .tool import wet_field
            c_ = _cveta(paints)
            label['brush'] = [id(brush), str(name_brushes or brush.name), wet_field(brush, '_left') is None]
            label['where'] = [float(t_[:, 0].mean()), float(t_[:, 1].mean()), max(DIRT_WIDTHS * sh_, 64.0)]
            label['tone'] = [sum(x[i] * d_ for x, d_ in c_) for i in range(3)]
            k_ = self.__dict__.setdefault('_brushes', {})
            z_ = k_.get(id(brush))
            if z_ is None or z_[0]() is not brush:
                k_[id(brush)] = [weakref.ref(brush), []]
        return label

    def stroke_lay(self, h_, label, meas, emptiness, at_once):
        """The stroke is computed (`Canvas._account_empty`): C5 (the empty ones, the reading of the response), C6, C8."""
        with_ = self.count
        resp_ = with_['resp_'].get(label['resp_'])
        from . import summary as S_                             # Sv-1
        eh = with_.setdefault('eh', {}).setdefault(label['eh'], S_.fresh())
        with_['last stage'] = label['eh']
        S_.account(eh, meas, label.get('tone'), emptiness)
        if meas is None:
            if resp_ is not None and emptiness is not None:
                resp_['empty_strokes'][emptiness] = resp_['empty_strokes'].get(emptiness, 0) + 1
        elif hasattr(meas, '__dict__') and 'closed' in meas.__dict__:
            meas.__dict__['_tally'] = _Account(self, label['resp_'], label['eh'])
        d_ = getattr(meas, '__dict__', {}) if meas is not None else {}
        meeting = self._meeting(h_, label, d_)
        if meeting and at_once:
            self._write()
            self._say()
        if 'fresh' in label and 'closed' in d_ and 'grey' not in d_:     # C6; a stroke without a trace says `Emptystroke`, without a measure (`measure=False`) — we do not judge
            closed = float(d_['closed'])
            if closed < THRESHOLD_CLOSED:
                layer = label['layer']
                color = d_.get('color')
                wet_amount = (d_.get('wet_data') or {}).get('on_wet', 0.0)
                tone = ('no trace is visible' if color is None
                       else f'the tone of the trace L {color["L"]:.0f} against the named one {label["fresh"]:.0f}')
                under = 'there is no wet paint under it' if not wet_amount else f'onto wet {_ch_(wet_amount, 2)}'
                self._add('S_6', 'S_6:' + layer, f'the first stroke of the layer "{layer}" — closed {_ch_(closed, 2)}, {tone}, {under}',
                               ['h_.test', 'print(resp_)', 'c.sweep(strokes, load=[…])', f'c.view(region, without=[{layer!r}])'])
                if at_once:
                    self._write()
                    self._say()
        if ('scale' in label or 'formula' in label) and at_once:     # M-9: on the first stroke of such a brush; C16 — on the hundredth
            self._write()
            self._say()
        if 'brush' in label:
            self._dirt(label, d_ if meas is not None else {})
        if 'tiles' in label and meas is not None and d_.get('color') is not None:      # C8
            if (d_.get('wet_data') or {}).get('on_wet', 0.0) >= ALONG_WET:
                p_ = with_['with_'].setdefault(label['layer'], {})
                L = round(float(d_['color']['L']), 1)
                for t_ in label['tiles']:
                    k_ = str(t_)
                    z_ = p_.get(k_)
                    if z_ is None:
                        p_[k_] = [1, L, L]
                    else:
                        z_[0] += 1
                        z_[2] = L

    def _meeting(self, h_, label, d_):
        """G-8: C19 and C20, Sl-1: C21 — by the fields of the response `foreign` and `grey` (`meeting.parse`). True — a new one was added."""
        from . import meeting as V_
        was = len(self.wait)
        if 'foreign' in d_:
            layer = label['layer']
            self._add('S_19', 'S_19:' + label['stage'], f'layer "{layer}" — {_z_(V_.word_foreign(d_["foreign"], True))}',
                           ['blend_for(b, spot, canvas=c)', 'c.dry(…, region=)', 'c.stroke(…, layer=)'])
        if 'grey' in d_:
            self._add('S_20', 'S_20:' + label['stage'], f'layer "{label["layer"]}" — {_z_(V_.word_grey(d_["grey"], d_["color"]["L"]))}',
                           ['load_for(b, coverage=)', 'c.dry(…, region=)', 'h_.test'])
        if d_.get('closed_flag') is not None:
            from . import under_top as N_
            if d_['visible'] < N_.CLOSED:
                self._add('S_21', 'S_21:' + label['stage'], f'a pass into the layer "{label["layer"]}": {_z_(N_.word(d_["visible"], d_["closed_flag"]))}',
                               ['c.layer_order(names)', 'c.stroke(…, layer=new_top)', f'c.view(region, without=[{d_["closed_flag"]!r}])'])
        return len(self.wait) > was

    def _keys(self):
        return {p_['key'] for p_ in self.said + self.wait} | set(self.forgotten)

    def _scale(self, h_, brush, name_brushes, what, sh_):
        """C15 "scale" (M-9): the canvas is not at `mm.NATIVE` px/mm and the first stroke with a brush that holds px
        (`scale.holds_px`): once per canvas — which brushes and widths depart from the tuning here and how this one does."""
        p = float(h_.px_on_mm)
        ch_ = lambda v: _ch_(v, 0) if abs(v - round(v)) < 0.05 else _ch_(v)
        name = str(name_brushes or getattr(brush, 'name', '') or brush.shape)
        self._add('S_15', 'S_15:canvas',
                       f'canvas {ch_(p)} px/mm, the physics at {M_.NATIVE:.0f}: px hold at a narrow width already below {ch_(M_.NARROW_PX / p)} mm '
                       f'({M_.NARROW_PX:.0f} px; at {M_.NATIVE:.0f} px/mm — already below {ch_(M_.NARROW_PX / M_.NATIVE)} mm), a soft, dry brush, '
                       f'the rim of the opaque; "{name}" {ch_(sh_ / p)} mm = {sh_:.0f} px: {", ".join(what)}',
                       ['c.test(points, brush=b)', 'c.view(region, scale=4)', 'h_.gap_map(region)'])

    def _dirt(self, label, d_):
        """C13: the picking of a foreign tone by the brush and the passes that landed far after it (by the fields of the response: `wet_data`, `color`)."""
        go, name, clean = label['brush']
        z_ = self.__dict__.get('_brushes', {}).get(go)
        if z_ is None:
            return
        picks = z_[1]
        if clean:                                       # wiped (or new) before this pass
            if picks:
                self.called('brush')                       # Sv-1: the tools of C13 `b.wipe()`, `b.c()`
            picks.clear()
        cx, cy, far = label['where']
        L, a, b = label['tone']
        k_ = self.count.setdefault('k_', {}).setdefault(json.dumps([name, label['resp_']], ensure_ascii=False), [0, 0, 0.0, 0.0, 0.0])
        k_[1] += 1
        color = d_.get('color')
        if color is not None:
            C, h = float(color['C']), math.radians(float(color['h']))
            dL, dab = abs(float(color['L']) - L), math.hypot(C * math.cos(h) - a, C * math.sin(h) - b)
        further = [math.hypot(p[0] - cx, p[1] - cy) for p in picks]
        further = [r for r in further if r > far]
        if further and color is not None:
            k_[0] += 1
            k_[2], k_[3], k_[4] = max(k_[2], dL), max(k_[3], dab), max(k_[4], max(further))
        for p in picks:
            p[2] += 1
        picks[:] = [p for p in picks if p[2] < DIRT_STROKES]
        if color is not None and (d_.get('wet_data') or {}).get('to_applied', 0.0) >= DIRT_PICKED \
                and (dL >= DIRT_L or dab >= DIRT_AB):
            picks.append([cx, cy, 0])

    # ------------------------------------------------------------ relief
    def relief(self, h_):
        """M-2: C10–C12 per layer, in the layers into which strokes landed since the last count; `c.save`, `c.close` (the canvas is computed)."""
        if not self.on or self._pid != os.getpid() or not {'S_10', 'S_11', 'S_12'} - self.off:
            return
        new_cells = self.count.get('new_cells_layers') or {}
        if not new_cells:
            return
        from . import hints_relief as R_
        was = {p_['key'] for p_ in self.said + self.wait}
        layers = {s for s in new_cells if s in h_.layers and not {'S_10:with_:' + s, 'S_11:with_:' + s} <= was}
        nx = math.ceil(h_.full_width / CELL)
        subjects = {}
        for ko, resp_ in self.count['resp_'].items():
            if 'spots' in resp_ and 'S_12:' + ko not in was and any(s in new_cells for s in resp_.get('layers', {})):
                mask = int(resp_['spots'], 16)
                bits = np.nonzero(np.unpackbits(np.frombuffer(mask.to_bytes((mask.bit_length() + 7) // 8, 'little'), np.uint8),
                                                bitorder='little'))[0]
                subjects[ko] = (list(resp_['layers']), set(((bits // nx) * 100000 + bits % nx).tolist()))
        for kind, key, fact, and_ in R_.count(h_, layers, subjects):
            self._add(kind, key, fact, and_)
        self.count['new_cells_layers'] = {}

    def cut(self, h_, cells):
        """M-3: C18 — what share of the canvas was cut off by the knife (`c.press`). `cells` — {the number of a `CELL` px cell:
        the px cut} of this pass; per cell the greatest over the pass is remembered (a repeated pass over a place does
        not double the area)."""
        if not self.on or self._pid != os.getpid() or 'S_18' in self.off:
            return
        with_ = self.count.setdefault('cut', {})
        for k_, n in cells.items():
            with_[str(k_)] = max(int(n), int(with_.get(str(k_), 0)))
        share = sum(with_.values()) / max(h_.full_width * h_.full_height, 1)
        if share > CUT_SHARE:
            self._add('S_18', 'S_18:canvas', f'cut off by the knife (`c.press`): {share:.0%} of the canvas — the cut is smooth, the texture of a stroke is not on it',
                           ['c.view(region)', 'c.grooves(region)', 'c.png_heights(path)'])

    # ------------------------------------------------------------ eyes
    def eye(self, name):
        self.eyes[name] = self.eyes.get(name, 0) + 1
        self.called(name)
        if name in _LOOK:
            self.count['after_eye'] = 0
            self.count['outputs'] = 0

    def output(self, h_):
        """The canvas was output whole (`png`, `picture` without a region): C4 — on this call."""
        with_ = self.count
        with_['outputs'] += 1
        if with_['after_eye'] < THRESHOLD_EYE:
            return
        stage = h_._stage
        count = ', '.join(f'{and_} {self.eyes.get(and_, 0)}' for and_ in EYES if and_ in ('view', 'views', 'overview', 'difference')
                         or self.eyes.get(and_, 0))
        zeros = {'view': 'c.view(region, nearby=)', 'views': 'c.views(target=)', 'overview': 'c.overview(target)', 'difference': 'c.difference(target)'}
        and_ = [in_ for k_, in_ in zeros.items() if not self.eyes.get(k_, 0)]
        for k_, in_ in zeros.items():
            if len(and_) >= 2:
                break
            if in_ not in and_:
                and_.append(in_)
        self._add('S_4', f'S_4:{stage}', f'{_mn(with_["after_eye"], "stroke", "strokes", "strokes")} without view, views, overview (png, picture — not in '   # M-10 (b): what
                       f'the count); output whole {_mn(with_["outputs"], "time", "times", "times")}; per sheet {count}', and_)   # in the count — in words
        self._write()
        self._say()

    def manner(self, m_):
        """`c.manner(…, sample=)`: "colour in a blot" p50 of the canvas and of the sample — into the fact C9; the straight
        edges of the blots and the hard edges of the canvas and of the sample — into the facts C22, C23."""
        def pair(section, field):
            try:
                a, b = m_.canvas[section][field], m_.sample[section][field]
            except Exception:                                # noqa: BLE001 — a measure without a sample or without the section
                return None
            return None if a is None or b is None else [float(a), float(b)]
        if m_ is None or getattr(m_, 'sample', None) is None:
            return
        k_ = {'of_straight': pair('blot_edges', 'of_straight'), 'hard_share': pair('edges', 'hard_share')}
        if any(k_.values()):
            self.sample_edges = k_
        try:
            self.sample = [float(m_.canvas['color_in_patch']['p50']), float(m_.sample['color_in_patch']['p50'])]
        except Exception:                                    # noqa: BLE001 — a measure without a sample or without the section
            return

    # ------------------------------------------------------------ starts, saves
    def start(self, h_, key, from_where):
        """C3: `Canvas.load(…, journal=)` (the key — a save) or the first mark of a new journal."""
        z_ = self.starts.setdefault(key, {'n': 0})
        z_['n'] += 1
        if 'goes' in z_:
            z_['previous'] = z_['goes']
        z_['goes'] = [0, 0.0]
        self._start = (key, h_._counter, time.monotonic())
        if z_['n'] >= THRESHOLD_START and 'previous' in z_:
            m_, sec = z_['previous']
            self._add('S_3', 'S_3:' + key, f'{from_where} is written for the {z_["n"]}-th time; the previous start — '
                           f'{_mn(m_, "stroke", "strokes", "strokes")}, {_time(sec)} of the count',
                           ['c.sweep', 'c.variants and c.take', 'c.snapshot and c.rollback', 'python -m brush.replay … --scale',
                            'python -m brush.replay … --resume'])
        self._write()
        self._say()

    def mark(self, h_, text, stage, subject, previous=None):
        if previous != h_._stage:                          # Sv-1: the stage is over — its summary, before the lines of the border
            self.summary(previous, aloud=True)
        if self._first:
            self._first = False
            self.start(h_, 'start_val#' + json.dumps([str(text), stage, subject], ensure_ascii=False, default=str),
                      f'the sheet with the first mark "{text or stage or subject}"')
        self.border(h_)

    def loaded(self, h_, path, counter):
        self.forget(counter)            # the journal is cut at this save: what was counted by strokes after it is erased
        name = os.path.basename(os.fspath(path))
        key = f'{name}#{counter}'
        with_ = self.snapshots.get(key)
        self.count = copy.deepcopy(with_) if with_ is not None else _fresh_count()
        self._first = False
        self.start(h_, key, f'the sheet from "{name}"')

    def saved(self, h_, path):
        """The answer — the summary of the stage (Sv-1): said before the lines of the border, by the hints that sounded before it."""
        summary = self.summary(self.stage_summary(h_), aloud=True)
        self.relief(h_)
        self.depth(h_)
        key = f'{os.path.basename(os.fspath(path))}#{h_._counter}'
        self.snapshots.pop(key, None)
        self.snapshots[key] = copy.deepcopy(self.count)
        while len(self.snapshots) > SNAPSHOTS:
            del self.snapshots[next(iter(self.snapshots))]
        self.border(h_)
        return summary

    # ------------------------------------------------------------ C14: the mirror with an address
    def _spots(self):
        """C14 (the mirror with an address, DECISION DEN 18.11 23:33 +04): the zones (a subject, without a mark — a layer)
        that have had from `sameness.SPOT_STROKES` passes since the last measure — by the journal of the sheet, spot by
        spot (`sameness.spots_strokes`); the worst spot of the zone with a score from `sameness.THRESHOLD_SPOTS` — into
        the hint. A canvas without a journal — silent."""
        if self._journal is None or {'S_14', 'S_17', 'S_22'} <= self.off:
            return
        from . import sameness as O_
        was = {p_['key'] for p_ in self.said + self.wait} | set(self.forgotten)
        needed = lambda kind, ko: kind not in self.off and f'{kind}:{ko}' not in was
        zones, zony14 = {}, set()
        for ko, resp_ in self.count['resp_'].items():
            if (needed('S_14', ko) or needed('S_17', ko) or needed('S_22', ko)) and resp_['stroke_count'] - resp_.get('measures', 0) >= O_.SPOT_STROKES:
                z_ = ('subject' if ko.startswith('resp_:') else 'layer', ko.split(":", 1)[1])
                zones[z_] = ko
                if needed('S_14', ko):
                    zony14.add(z_)
        if not zones:
            return
        r_ = self.strokes_sheet()
        if r_ is None:
            return
        strokes, meta = r_
        for ko in zones.values():
            self.count['resp_'][ko]['measures'] = self.count['resp_'][ko]['stroke_count']
        self._points(O_, strokes, {z_: ko for z_, ko in zones.items() if needed('S_17', ko)})
        self._straightness(O_, strokes, {z_: ko for z_, ko in zones.items() if needed('S_22', ko)})
        if not zony14:
            return
        spots, subjects, _ = O_.spots_strokes(strokes, O_._cell_px(meta, None), zony14)
        said = set()
        for d_ in spots:                                  # worst first: the first spot of a zone is its worst
            z_ = ('subject', d_['subject']) if 'subject' in d_ else ('layer', d_['layer'])
            if z_ in said or d_['score'] < O_.THRESHOLD_SPOTS:
                continue
            said.add(z_)
            ko, ob = zones[z_], subjects[z_]
            narrow_any = ([t_ for t_ in d_['narrow_by'] if t_[0] not in ('wiped', 'points')][:3]     # the dots — by their own hint C17
                    + [t_ for t_ in d_['narrow_by'] if t_[0] == 'wiped'])
            self._add('S_14', 'S_14:' + ko, f'{self._name(ko)}, frame {tuple(d_["frame"])}: {d_["stroke_count"]} passes — '
                           + ', '.join(t_[2] for t_ in narrow_any) + f'; spots from {_ch_(O_.THRESHOLD_SPOTS)} — {ob["worst"]} of {ob["n_spots"]}',
                           ['c.sameness(path=…)', f'h_.sameness({self._selection(ko)})', 'c.views(region)'])
            if any(p_['key'] == 'S_1:' + ko for p_ in self.said + self.wait):      # C1 speaks about the series already: the address —
                p_ = next((p_ for p_ in self.wait if p_['key'] == 'S_14:' + ko), None)   # by the field `hints` and in
                if p_ is not None:                                                    # `c.hints`, without a second
                    self.wait.remove(p_)                                              # line about the same zone
                    self.said.append(p_)

    def _points(self, O_, strokes, zones):
        """C17 (M-12): a zone (a kind, a name) → the key of the count; for a zone with from `O_.SPOT_STROKES` passes in the
        journal, the share of passes shorter than `O_.SHORT` of their own width from `O_.SHARE_POINTS` — the fact in the
        same words as in the mirror."""
        if not zones:
            return
        gr = {}
        for m_ in strokes:
            z_ = O_._name_zones(m_)
            if z_ in zones:
                gr.setdefault(z_, []).append(m_)
        for z_, mm in gr.items():
            if len(mm) < O_.SPOT_STROKES:
                continue
            h_ = O_._stroke_t([O_._stroke_features(m_) for m_ in mm])
            share = h_['shorter_than_1.5_width']
            if share < O_.SHARE_POINTS:
                continue
            ko = zones[z_]
            self._add('S_17', 'S_17:' + ko, f'{self._name(ko)} — {O_.word_points(share)} ({len(mm)} in all), '
                           f'length/width p50 {_ch_(h_["length/width"][1], 2)}',
                           [f'h_.sameness({self._selection(ko)})', 'c.sameness(path=…)', 'c.manner(region, sample=)'])

    def _straightness(self, O_, strokes, zones):
        """C22: a zone (a kind, a name) → the key of the count; for a zone with from `STRAIGHTNESS_STROKES` passes longer than
        `STRAIGHTNESS_WIDTHS` of their own widths, the share of straight ones (the path against the chord up to
        `STRAIGHT_CURVATURE`) from `STRAIGHTNESS_SHARE` — the fact: the straight ones, one tilt of ±15°, the edges of
        the strips."""
        if not zones:
            return
        gr = {}
        for m_ in strokes:
            z_ = O_._name_zones(m_)
            if z_ in zones:
                gr.setdefault(z_, []).append(m_)
        for z_, mm in gr.items():
            p_ = [O_._stroke_features(m_) for m_ in mm]
            d_ = [q for q in p_ if q['length'] >= STRAIGHTNESS_WIDTHS * max(q['width'], 1e-6)]
            if len(d_) < STRAIGHTNESS_STROKES:
                continue
            dm = [m_ for m_, q in zip(mm, p_) if q['length'] >= STRAIGHTNESS_WIDTHS * max(q['width'], 1e-6)]
            even_share = float(np.mean([even_map(m_) for m_ in dm]))
            if even_share < STRAIGHTNESS_SHARE:
                continue
            curvature = np.asarray([q['curvature'] for q in d_], np.float64)
            share = float((curvature <= STRAIGHT_CURVATURE).mean())
            ko = zones[z_]
            n_ = np.asarray([q['tilt_val'] for q in d_], np.float64)
            n_ = n_[np.isfinite(n_)]
            tilt_val = ''
            if len(n_):
                h = np.bincount(np.floor(n_ % 180.0).astype(np.int64) % 180, minlength=180)
                windows = np.convolve(np.concatenate([h, h[:29]]), np.ones(30, np.int64), 'valid')[:180]
                i = int(np.argmax(windows))                    # the 30° window with the most passes: [i, i + 30)
                in_ = n_[((n_ - i) % 180.0) < 30.0]
                with_ = math.degrees(math.atan2(np.sin(np.radians(2 * in_)).mean(), np.cos(np.radians(2 * in_)).mean())) / 2 % 180
                tilt_val = f', a tilt of {with_:.0f}°±15° in {100.0 * len(in_) / len(n_):.0f} %'
            tape_band = self._kromki(ko)
            at_ = ''
            k_ = (self.sample_edges or {}).get('of_straight')
            if k_:
                at_ = f'; the straight edges of the sample {_ch_(100 * k_[1], 0)} %, of the canvas {_ch_(100 * k_[0], 0)} %'
            and_ = ['c.stroke(hand points, …)', 'pressure_along(points, …)', 'angles_along(…, rotation=)']
            than = 'by a ruler' if share >= STRAIGHTNESS_SHARE else 'by a French curve'
            hand = self._hand_can()            # Rm-3: the hand is switched off and the model may switch it on — a line about it
            if hand:
                and_.append('c.hand(…)')
            # the words about the hand leave first if the line is long (the tool `c.hand(…)` stays)
            fact = fit(f'{self._name(ko)} — even {100 * even_share:.0f} % of {len(d_)} long passes, straight {100 * share:.0f} %',
                          [tilt_val, tape_band, at_, f'; it looks like a drawing {than}', '; an even line is not a human' if hand else ''], '', and_,
                          leaves=(4, 0, 1))
            self._add('S_22', 'S_22:' + ko, fact, and_)

    def _hand_can(self):
        """C22 (Rm-3): the hand of the canvas is switched off, while the `hand.json` handle does not forbid the model to switch it on."""
        h_ = self._canvas()
        r_ = None if h_ is None else h_.__dict__.get('_hand')
        return r_ is None or (not r_.on and r_.position != 'disabled')

    def _kromki(self, ko):
        """C22: the rims of the strips of tape over the cells of the zone, mm — in words (empty — there is no tape over the zone)."""
        tapes = self.count.get('tapes') or {}
        resp_ = self.count['resp_'].get(ko) or {}
        if not tapes or 'spots' not in resp_:
            return ''
        spots = int(resp_['spots'], 16)
        mm, n = 0.0, 0
        for mask, length in tapes.values():
            m_ = int(mask, 16)
            all_total = bin(m_).count('1')
            common = bin(m_ & spots).count('1')
            if all_total and length * common / all_total >= RIM_MM:
                mm += length * common / all_total
                n += 1
        return f', tape along the rim {mm:.0f} mm' if n else ''

    def tape_band(self, h_, name, mask):
        """`c.tape`: the rim of a strip — by `CELL` cells (the number of the bit — as in `r_['spots']`) and by length, mm — into the count C22."""
        if not self.on or self._pid != os.getpid() or 'S_22' in self.off:
            return
        m_ = np.asarray(mask, bool)
        rim = m_.copy()
        rim[1:-1, 1:-1] &= ~(m_[:-2, 1:-1] & m_[2:, 1:-1] & m_[1:-1, :-2] & m_[1:-1, 2:])
        ys, xs = np.nonzero(rim)
        if not len(ys):
            return
        nx = math.ceil(h_.full_width / CELL)
        bits = np.unique((ys // CELL) * nx + xs // CELL)
        b = np.zeros(int(bits.max()) // 8 + 1, np.uint8)
        np.bitwise_or.at(b, bits // 8, (1 << (bits % 8)).astype(np.uint8))
        length = len(ys) / float(h_.px_on_mm or M_.NATIVE)
        self.count.setdefault('tapes', {})[str(name)] = [format(int.from_bytes(b.tobytes(), 'little'), 'x'), round(length, 1)]

    def depth(self, h_):
        """C23: `c.save` — the subjects have one sharpness or a flat tone (`hints_depth.py`); the measure — from
        `hints_depth.STROKES` new strokes since the last one."""
        if not self.on or self._pid != os.getpid() or 'S_23' in self.off:
            return
        if 'S_23:canvas' in self._keys():
            return
        from . import hints_depth as G_
        if h_._counter - self.count.get('depth', 0) < G_.STROKES:
            return
        self.count['depth'] = int(h_._counter)
        nx = math.ceil(h_.full_width / CELL)
        subjects = {}
        for ko, resp_ in self.count['resp_'].items():
            if ko.startswith('resp_:') and 'spots' in resp_:
                mask = int(resp_['spots'], 16)
                bits = np.nonzero(np.unpackbits(np.frombuffer(mask.to_bytes((mask.bit_length() + 7) // 8, 'little'), np.uint8),
                                                bitorder='little'))[0]
                subjects[ko] = set(((bits // nx) * 100000 + bits % nx).tolist())
        if len(subjects) < G_.SUBJECTS:
            return
        f_ = G_.count(h_, subjects, CELL, (self.sample_edges or {}).get('hard_share'))
        if f_ is not None:
            self._add('S_23', f_[0], f_[1], f_[2])

    # ------------------------------------------------------------ the border
    def border(self, h_=None):
        """A change of the subject or the stage, a save, a close, the end of the process: C1, C5, C8 — by the count; one line."""
        h_ = self._canvas() if h_ is None else h_
        if h_ is None or not self.on or self._pid != os.getpid():
            return
        self.forget(h_._counter)         # the check: a fact cannot be counted by strokes the canvas does not have
        if self._start is not None:
            k_, c0, t0 = self._start
            if k_ in self.starts:
                self.starts[k_]['goes'] = [int(h_._counter - c0), round(time.monotonic() - t0, 1)]
        for ko, resp_ in self.count['resp_'].items():
            if resp_['series_all']:
                s = max(resp_['series_all'].values(), key=lambda s: s[0])
                if s[0] >= THRESHOLD_SERIES:
                    sector = 'without a tilt' if s[2] < 0 else f'in the sector {s[2] * 30}°±15°'
                    cell_count = math.ceil(h_.full_width / CELL) * math.ceil(h_.full_height / CELL)
                    share = 100.0 * len(s[4]) / max(cell_count, 1)
                    self._add('S_1', 'S_1:' + ko, f'{self._name(ko)} — {_mn(resp_["stroke_count"], "stroke", "strokes", "strokes")}, of them {s[0]} '
                                   f'with one brush ({s[1]}), {sector}, {s[3]}; under them {share:.0f} % of the canvas',
                                   [f'h_.sameness({self._selection(ko)})', 'c.views(region)', 'c.manner(region, sample=)'])   # 5d: the line up to ~220 characters
            r_ = _spread(resp_)
            if r_ is not None and r_[1] <= SPREAD_AB and r_[2] <= SPREAD_L:
                at_ = ''
                if self.sample:
                    at_ = f'; colour in a blot (c.manner): the canvas {_ch_(self.sample[0], 4)}, the sample {_ch_(self.sample[1], 4)}'
                self._add('S_9', 'S_9:' + ko, f'{self._name(ko)} — {_mn(resp_["with_paint"], "stroke", "strokes", "strokes")} with paint; '
                               f'σ of the named colours in a tile of {SPREAD_MM:.0f} mm: a, b {_ch_(r_[1], 3)}, L {_ch_(r_[2])}{at_}',
                               ['c.manner(region, sample=)', 'measure(picture)', 'c.difference(target)'])
            empty = sum(resp_['empty_strokes'].values())
            if empty >= THRESHOLD_EMPTY and resp_['read'] < SHARE_READ * resp_['stroke_count']:
                views = sorted(resp_['empty_strokes'].items(), key=lambda t: -t[1])[:2]
                self._add('S_5', 'S_5:' + ko, f'{self._name(ko)} — {_mn(empty, "stroke", "strokes", "strokes")} without a trace ('
                               + ', '.join(f'{in_[:40]} {n}' for in_, n in views) + f'), the response of the stroke was read for {resp_["read"]} of {resp_["stroke_count"]}',
                               ['c.empty_strokes', 'print(r_)', 'r_.breaks', 'c.rectangle_stroke'])
        self._spots()                   # after C1: about a zone where C1 has already said the series, C14 does not sound as a line
        for key, k_ in self.count.get('k_', {}).items():
            if k_[0] >= THRESHOLD_DIRT:
                name, ko = json.loads(key)
                self._add('S_13', 'S_13:' + key, f'brush "{name}", {self._name(ko)} — what was picked up {k_[4]:.0f} px from here '
                               f'in {_mn(k_[0], "pass", "passes", "passes")} of {k_[1]}; the tone of the trace against the named one — up to ΔL {_ch_(k_[2])}, '
                               f'Δa, b {_ch_(k_[3], 3)}', ['b.wipe()', 'c.view(region)', 'b.pick(color)'])
        for layer, p_ in self.count['with_'].items():
            if not p_:
                continue
            k_, z_ = max(p_.items(), key=lambda t: t[1][0])
            if z_[0] >= THRESHOLD_SPOTS:
                tx, ty = int(k_) % 100000, int(k_) // 100000
                from2 = sum(1 for v in p_.values() if v[0] >= THRESHOLD_SPOTS)
                self._add('S_8', 'S_8:' + layer, f'a soft brush with paint over the wet of the layer "{layer}" through one spot '     # 5d: the line up to ~220 characters
                               f'(the tile of {TILE} px at {tx * TILE}, {ty * TILE}) {_mn(z_[0], "time", "times", "times")}, tiles from {THRESHOLD_SPOTS} — {from2}; '
                               f'the tone of the first pass L {z_[1]:.0f}, of the last one L {z_[2]:.0f}',
                               ['r_.wet_data', 'c.transition(region)', 'c.dry(…, region=)'])
        self._write()
        self._say()


TOOLS_FORMULAS = ['c.palette_from(region, sample, n)', 'c.palette({name: colour})']


def fact_formulas(zone, stroke_count, not_from_palette, different):
    """C16 (M-1): the fact "colour by formula" — both to the hint and to the mirror of sameness."""
    return (f'{zone} — of the first {_mn(stroke_count, "stroke", "strokes", "strokes")} with paint, not from the palette {not_from_palette}, '
            f'they have {different} different colours: a colour by formula for every pass, not by mixes')


def _to_stdout(text):
    """The channel: the said line — also to stdout if it is not the same file as stderr (otherwise the line is already visible)."""
    import sys
    try:
        a, b = os.fstat(sys.stdout.fileno()), os.fstat(sys.stderr.fileno())
        if (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino):
            return
    except (AttributeError, OSError, ValueError):       # stdout is replaced (tests, a notebook) — we write into it
        pass
    try:
        print(text, flush=True)
    except (OSError, ValueError):
        pass


def _cveta(paints):
    """C9: the named paints of a pass [(linear RGB, a share)] -> [((L of the grey scale, a, b of OKLab), a share)], the shares summing to 1."""
    from .paint import from_linear
    from .eye import oklab, _L
    in_ = sum(float(d_) for _, d_ in paints) or 1.0
    result = []
    for c, d_ in paints:
        lab = oklab(np.clip(from_linear(np.asarray(c, np.float64)) * 255.0, 0.0, 255.0))
        result.append(((float(_L(lab[0])), float(lab[1]), float(lab[2])), float(d_) / in_))
    return result


def _spread(resp_):
    """C9: σ of the named colours inside the tiles of neighbourhood, brought together over all the tiles: (passes with paint,
    σ a, b, σ L) or None (fewer passes than the threshold, or the neighbours in the tiles are less than a quarter of the
    passes — the passes are apart, the count is not about the neighbours)."""
    n = resp_.get('with_paint', 0)
    if n < SPREAD_STROKES:
        return None
    ss, st = np.zeros(3), 0.0
    for pl in resp_.get('cveta', {}).values():
        w = pl[0]
        if w <= 1.0 + 1e-9:
            continue
        avg = np.asarray(pl[1:4]) / w
        ss += np.maximum(np.asarray(pl[4:7]) - w * avg * avg, 0.0)
        st += w - 1.0
    if st < 0.25 * n:
        return None
    σ = np.sqrt(ss / st)
    return n, float(math.hypot(σ[1], σ[2])), float(σ[0])


def _lightness(paints):
    """The tone of the named paint — L of the grey scale (as `color['L']` of the response)."""
    from .paint import from_linear
    from .eye import lightness
    try:
        lin = sum(np.asarray(c, np.float64) * float(d_) for c, d_ in paints)
        return float(lightness(np.clip(from_linear(lin) * 255.0, 0.0, 255.0)))
    except Exception:                                        # noqa: BLE001
        return float('nan')


def _along(t_, step):
    """The points of the path every no more than `step` px."""
    if len(t_) < 2:
        return t_
    d = np.hypot(*np.diff(t_, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(d)])
    if s[-1] <= 0:
        return t_[:1]
    u = np.linspace(0.0, s[-1], max(2, int(math.ceil(s[-1] / step)) + 1))
    return np.column_stack([np.interp(u, s, t_[:, 0]), np.interp(u, s, t_[:, 1])])


def _cells(t_, r, width, height=None):
    """The `CELL` px cells under a path of width 2r (the number — y · 100000 + x)."""
    p_ = _along(t_, CELL / 2.0)
    k = int(math.ceil(r / CELL))
    o = np.arange(-k, k + 1)
    cx = np.floor(p_[:, 0] / CELL).astype(np.int64)
    cy = np.floor(p_[:, 1] / CELL).astype(np.int64)
    X = (cx[:, None, None] + o[None, None, :]).repeat(len(o), 1)
    Y = (cy[:, None, None] + o[None, :, None]).repeat(len(o), 2)
    m_ = (X >= 0) & (Y >= 0) & (X * CELL < width) & ((Y * CELL < height) if height else True)
    return set(np.unique(Y[m_] * 100000 + X[m_]).tolist())


def _tiles(t_, r):
    """The `TILE` px tiles the trace of a brush of width 2r passed through (the centre of a tile — no further than r from the path)."""
    p_ = _along(t_, TILE / 4.0)
    k = int(math.ceil(r / TILE)) + 1
    o = np.arange(-k, k + 1)
    cx = np.floor(p_[:, 0] / TILE).astype(np.int64)
    cy = np.floor(p_[:, 1] / TILE).astype(np.int64)
    X = (cx[:, None, None] + o[None, None, :]).repeat(len(o), 1)
    Y = (cy[:, None, None] + o[None, :, None]).repeat(len(o), 2)
    dx = (X + 0.5) * TILE - p_[:, 0, None, None]
    dy = (Y + 0.5) * TILE - p_[:, 1, None, None]
    m_ = (X >= 0) & (Y >= 0) & (dx * dx + dy * dy <= max(r, TILE / 2.0) ** 2)
    return sorted(set((Y[m_] * 100000 + X[m_]).tolist()))


@atexit.register
def _end_process():
    _at_end[0] = True
    for p_ in list(_live):
        try:
            p_.border()
        except Exception:                                    # noqa: BLE001 — the interpreter is closing
            pass


OFF = Hints(None, on=False)
