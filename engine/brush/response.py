"""v4, 3c (K-1): the response of a stroke — a rectangle and a measure of the trace. Read only: the canvas, the brush,
the seeds and the journal stay as they are.

`Canvas.stroke` answers with a `Response` — the same tuple (x0, y0, x1, y1) as before, with the fields of the measure.
Right at the end of the stroke itself (with cores, during the stroke, the numbers the same as on a single core), the
cheap part is counted: `color` — the tone of the canvas over the painted pixels of the trace, `body`, `closed`,
`wet_data` — from the fields of the stroke (the coverage of the new film, the touch of the brush, the wet paint taken
off). The expensive part — `width`, `tufts`, `breaks`, `edge` — on request: it is counted at the first access to any of
them out of the fields of the trace the response carries with it (coverage and touch inside the rectangle, 1 byte per
pixel, and the path); it does not depend on what was laid onto the canvas after the stroke.

The unrolling of the trace: the fields of coverage and touch are taken along the pass in rows across it (a row per 1 px
of the pass, for a brush wider than 32 px — per 1/32 of the width; the sampling across goes every 0.5 px, for a brush
from 24 px — every 1 px); width, tufts, breaks and edge are measured in it. The level of the body is the 90th
percentile of the coverage under the brush; "the paint is laid" — coverage from half of it.
"""
import math

import numpy as np

from . import eye
from .paint import from_linear

UNDER_BRUSH = 0.5        # the touch from which a pixel counts as under the brush
BODY = 0.5              # the share of the level of the body from which the paint is "laid" (the edge of the trace goes by it too)
BORDER_FROM = 0.1          # the border of the edge: from this share of the level of the body up to BODY, px
ROWS = 1500            # the ceiling of rows of the unrolling: a long pass is sampled more sparsely
TONE_ALONG = 16384          # the tone of the trace: no more than this many painted pixels (for a big trace, every k-th)
_ALONG_REQUEST = ('width', 'tufts', 'breaks', 'edge')
_READ = _ALONG_REQUEST + ('color', 'body', 'closed', 'wet_data', 'foreign', 'grey', 'visible', 'closed_flag', 'words')


class Response(tuple):
    """The answer of `Canvas.stroke`: the rectangle written (x0, y0, x1, y1) — as a tuple — and what came out:

    color     — the tone of the trace on the canvas, as `c.average` gives it: {'L', 'C', 'h', 'rgb', 'hex'}; the mean
                tone of the canvas (without the light of the relief, through the layers above) over the painted pixels
                of the trace — where the coverage of the new film is not below half the level of the body (if there are
                more than 16 thousand of them, every k-th). None — no trace is visible;
    body      — 0–1: the coverage of the body of the trace (the 90th percentile of the coverage of the new film under
                the brush): a covering pass ~1, a wipe 0.2–0.4;
    closed    — 0–1: how far the new paint covered what lay under the brush (the mean coverage of the film under the
                brush): a covering pass ~1, a wipe 0.2–0.4, a dry brush — the share of the islands;
    tufts     — 0–1: the share of the place inside the trace (between its edges, from the first paint of the pass to the
                last) where the paint did not lie — coverage below half the level of the body: grooves down to the
                ground, islands of a dry brush, a torn pass;
    width     — px: the width of the trace across the pass (the median along the pass, from edge to edge);
    wet_data  — {'on_wet': the share of the place under the brush where wet paint lay, 'picked': what share of it the
                brush took off, 'to_applied': what was taken off against what was laid by this stroke (by the volume of
                paint)}; for the palette knife also 'onto_knife' — what share of the wet under the knife was cut onto
                the knife and left the canvas (pressure from 0.85);
    breaks    — the list of places where the pass tore: {'from2': (x, y), 'until': (x, y), 'length': px, 'spot': (the
                share of the pass from, to), 'cause': 'pressure' — the brush came off the canvas, 'paint' — the brush
                went on, the paint did not lie}; the entry and the lift of the brush at the start and the end of a pass
                are not a break, and paint that ran out before the pass ended is a break to its end;
    edge      — {'border': px from 10 to 50 % of the level of the body across the pass (the median of the two sides),
                'left', 'right' — the same per side (left and right along the pass), 'tornness': px, how far the edge
                wanders along the pass, 'word': 'hard' | 'soft' | 'torn'}; None — no trace is visible.
    remaining — D-1: how much live paint is left in the pile of the brush after the pass, a share of a full brush 0–1
                (`b.pick(color, amount)`, a pass without colour); None — the paint is not live: the brush is full on
                every pass.

    foreign   — G-8: a pass over a wet foreign colour — {'picked': what was taken off against what was laid,
                'was_there', 'named': tones (L, C, h, rgb, hex), 'ΔL', 'Δh', 'Δab': the tone of the trace against the
                named one ('Δh' None — one of the colours has no hue)}; None — not one (the thresholds are in
                `meeting.py`);
    grey      — G-8: a soft brush with covering paint onto dry in a new layer — {'closed', 'path': what share of the way
                from what lay there to the named colour the tone of the trace covered, 'was_there', 'named'}; None —
                not one.
    visible   — Sl-1: the share of the trace visible on the sheet — not covered by the layers above
                (`under_top.py`); 1 — nothing is over the pass, the pass is in the top layer, or there is no trace;
    covered   — Sl-1: the name of the layer that covered most, when `visible` is below 0.9; None — none.

    `color`, `body`, `closed`, `wet_data`, `foreign`, `grey`, `visible` are counted together with the stroke; `width`,
    `tufts`, `breaks`, `edge` — at the first access to any of them (or `print(o)`): the unrolling of the trace out of
    the fields the response carries with it.
    `print(o)` — a line in words; `tuple(o)`, `o[0]`, `x0, y0, x1, y1 = o`, `o == (…)` — as with a tuple."""

    remaining = None
    foreign = None
    grey = None
    visible = 1.0
    closed_flag = None

    def __new__(cls, rectangle, **fields):
        resp_ = tuple.__new__(cls, rectangle)
        resp_.__dict__.update(fields)
        return resp_

    def __getnewargs__(self):
        return (tuple(self),)

    def __getattribute__(self, name):
        if name in _READ:                    # 5b: the response was read — into the score of the hints (C5)
            d_ = tuple.__getattribute__(self, '__dict__')
            at_ = d_.get('_tally')
            if at_ is not None:
                d_['_tally'] = None
                at_.read()
        return tuple.__getattribute__(self, name)

    def __getattr__(self, name):
        if name in _ALONG_REQUEST and '_trace' in self.__dict__:
            self.__dict__.update(_unfold(self.__dict__.pop('_trace')))
            return self.__dict__[name]
        raise AttributeError(name)

    @property
    def words(self):
        ch_ = [f'{tuple(self)}']
        if self.color is None:
            ch_.append('no trace is visible')
        else:
            ch_.append(f"color L {self.color['L']:.0f} C {self.color['C']:.3f} h {self.color['h']:.0f} {self.color['hex']}")
        ch_.append(f'closed {self.closed:.2f}, tufts {self.tufts:.2f}')
        if self.width:
            ch_.append(f'width {self.width:.0f} px')
        if self.wet_data['on_wet'] > 0:
            ch_.append(f"onto wet {self.wet_data['on_wet']:.2f}, picked up {self.wet_data['picked']:.2f}" + (f", onto the knife {self.wet_data['onto_knife']:.2f}" if self.wet_data.get('onto_knife') else ''))
        if self.foreign is not None:
            from .meeting import word_foreign
            ch_.append(word_foreign(self.foreign))
        if self.grey is not None:
            from .meeting import word_grey
            ch_.append(word_grey(self.grey, self.color['L']))
        if self.closed_flag is not None:
            from .under_top import word
            ch_.append(word(self.visible, self.closed_flag))
        if self.breaks:
            ch_.append('breaks: ' + '; '.join(f"{r_['from2']}–{r_['until']} {r_['length']:.0f} px ({r_['cause']})" for r_ in self.breaks))
        if self.remaining is not None:
            ch_.append(f'left on the brush {self.remaining:.2f}' + (' — the paint has run out, pick some up' if self.remaining < 0.02 else ''))
        if self.edge is not None:
            ch_.append(f"edge {self.edge['word']} (border {self.edge['border']:.1f} px, tornness {self.edge['tornness']:.1f} px)")
        return ' · '.join(ch_)

    def __str__(self):
        return self.words


def _tone(h_, p_, where):
    """The mean tone of the canvas over the pixels `where` of the rectangle `p_` — by the same count as `eye.average`
    (L of the grey scale, a, b of OKLab; the tone without the light of the relief)."""
    if not where.any():
        return None
    tone = h_.picture(light=False, region=p_)[where]
    if len(tone) > TONE_ALONG:
        tone = tone[::-(-len(tone) // TONE_ALONG)]
    lab = eye.oklab(np.clip(from_linear(tone) * 255.0, 0.0, 255.0))
    L, ma, mb = float(eye._L(lab[:, 0]).mean()), float(lab[:, 1].mean()), float(lab[:, 2].mean())
    C = math.hypot(ma, mb)
    h = math.degrees(math.atan2(mb, ma)) % 360.0 if C >= 1e-6 else 0.0
    rgb = eye.color(L, C, h)
    return {'L': round(L, 2), 'C': round(C, 4), 'h': round(h, 1), 'rgb': rgb, 'hex': eye.hex_(rgb)}


def _take(fields, X, Y):
    """The fields (of one shape) at the points (X, Y) of their pixels (the centre of a pixel is an integer + 0.5), bilinearly; outside the field — 0."""
    V_, SH_ = fields[0].shape
    u, v = X - 0.5, Y - 0.5
    j0, i0 = np.floor(u), np.floor(v)
    fu, fv = u - j0, v - i0
    j0, i0 = np.clip(j0.astype(np.int64) + 1, 0, SH_), np.clip(i0.astype(np.int64) + 1, 0, V_)   # into the field with a border of zeros 1 px wide
    inside = (u > -1.0) & (u < SH_) & (v > -1.0) & (v < V_)                                     # beyond the border it is zero, not the edge of the field
    w00, w01, w10, w11 = (1 - fv) * (1 - fu) * inside, (1 - fv) * fu * inside, fv * (1 - fu) * inside, fv * fu * inside
    result = []
    for a in fields:
        b = np.zeros((V_ + 2, SH_ + 2))
        b[1:-1, 1:-1] = a
        result.append(b[i0, j0] * w00 + b[i0, j0 + 1] * w01 + b[i0 + 1, j0] * w10 + b[i0 + 1, j0 + 1] * w11)
    return result


def _scan(alpha, touch, x, y, W, angle):
    """The fields along the pass in rows across it: (coverage, touch — (rows, samples), x and y of the rows, the length of the pass up to the row, px)."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    steps = np.hypot(np.diff(x), np.diff(y))
    length = np.concatenate([[0.0], np.cumsum(steps)])
    n = int(min(max(round(length[-1] / max(1.0, W / 32.0)), 1), ROWS)) + 1
    s = np.linspace(0.0, length[-1], n)
    xs, ys = (np.interp(s, length, x), np.interp(s, length, y)) if length[-1] > 0 else (x[:1].copy(), y[:1].copy())
    s = s[:len(xs)]
    d = max(2.0, 0.1 * W)                                    # the tangent — by a chord of ±d px: the jitter of the path does not sway it
    tx = np.interp(s + d, length, x) - np.interp(s - d, length, x) if length[-1] > 0 else np.ones(1)
    ty = np.interp(s + d, length, y) - np.interp(s - d, length, y) if length[-1] > 0 else np.zeros(1)
    norm = np.hypot(tx, ty)
    tx, ty = np.where(norm > 1e-9, tx / np.maximum(norm, 1e-9), 1.0), np.where(norm > 1e-9, ty / np.maximum(norm, 1e-9), 0.0)
    R, dt = 0.65 * W + 6.0, (0.5 if W < 24 else 1.0)         # across: wider than the trace with a margin; the sampling 0.5 px, for a wide brush 1 px
    t = np.arange(-R, R + 0.5 * dt, dt)                      # t > 0 — to the right of the pass (y downwards)
    X = xs[:, None] - ty[:, None] * t[None, :] - angle[0]
    Y = ys[:, None] + tx[:, None] * t[None, :] - angle[1]
    A, K = _take((alpha, touch), X, Y)
    return A, K, xs, ys, s, t


def _rows(m_):
    """Runs of successive True: [(from, to inclusive), …]."""
    m_ = np.asarray(m_, bool)
    if not m_.any():
        return []
    k_ = np.flatnonzero(np.diff(np.concatenate([[False], m_, [False]]).astype(np.int8)))
    return [(int(a), int(b) - 1) for a, b in zip(k_[::2], k_[1::2])]


def _run_medians(a, window):
    """A running median of a series (an odd window), the edges — by mirroring."""
    window = int(window) | 1
    if window <= 1 or len(a) < 3:
        return a.copy()
    r = min(window // 2, len(a) - 1)
    b = np.pad(a, r, mode='reflect')
    return np.median(np.lib.stride_tricks.sliding_window_view(b, 2 * r + 1), axis=1)


def _quantile(a, q):
    """The q-th quantile of a series (the nearest in order) — without sorting the whole series."""
    k = int(round(q * (a.size - 1)))
    return float(np.partition(a, k)[k])


def measure_trace(h_, rectangle, fields):
    """The answer of a stroke from the fields of the trace that `laying.lay_stroke(measure=…)` gives and the tone of the
    canvas `h_` in its rectangle: the cheap part — at once, the unrolling of the trace (`_unfold`) — on request, out of
    the fields put into the response."""
    alpha, touch, W = fields['alpha'], fields['touch'], float(fields['W'])
    under = touch > UNDER_BRUSH
    under_brush = alpha[under]
    spot = under_brush.size
    body = _quantile(under_brush, 0.9) if spot else 0.0
    threshold = BODY * body
    visible = spot > 0 and body >= 0.01
    wet_data = fields['wet_data']
    if wet_data is not None and spot:
        lay = wet_data[under]
        along_wet, lay = float((lay > 1e-4).mean()), float(lay.sum())
    else:
        lay, along_wet = 0.0, 0.0
    removed, laid = float(fields['removed']), float(fields['laid'])
    resp_ = dict(color=_tone(h_, rectangle, alpha >= threshold) if visible else None, body=round(body, 4),
             closed=round(float(under_brush.mean()), 4) if spot else 0.0,
             wet_data={'on_wet': round(along_wet, 3), 'picked': round(min(removed / lay, 1.0), 3) if lay > 1e-9 else 0.0,
                    'to_applied': round(removed / laid, 3) if laid > 1e-9 else 0.0})
    if 'on_knife' in fields:                      # "palette knife": what was cut onto the knife left the canvas
        resp_['wet_data']['onto_knife'] = round(min(float(fields['on_knife']) / lay, 1.0), 3) if lay > 1e-9 else 0.0
    if not visible:
        return Response(rectangle, width=0.0, tufts=1.0, breaks=[], edge=None, **resp_)
    x, y = np.asarray(fields['x']), np.asarray(fields['y'])
    k = max(1, int(len(x) / max(float(np.hypot(np.diff(x), np.diff(y)).sum()), 1.0)))      # the path carried along — a point per ~1 px of the pass
    k8 = lambda a: np.rint(np.clip(a, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Response(rectangle, _trace=dict(alpha=k8(alpha), touch=k8(touch), body=body, W=W, angle=tuple(fields['angle']),
                                           x=np.append(x[:-1:k], x[-1]).astype(np.float32), y=np.append(y[:-1:k], y[-1]).astype(np.float32)), **resp_)


def _unfold(trace):
    """The expensive part of the response — the unrolling of the trace: {'width', 'tufts', 'breaks', 'edge'} out of the fields the response carries with it."""
    W, body = trace['W'], trace['body']
    threshold = BODY * body
    resp_ = dict(width=0.0, tufts=1.0, breaks=[], edge=None)
    A, K, xs, ys, s, t = _scan(trace['alpha'] / 255.0, trace['touch'] / 255.0, trace['x'], trace['y'], W, trace['angle'])
    landed, kis = A >= threshold, K > UNDER_BRUSH
    dt, step = float(t[1] - t[0]), (float(s[1] - s[0]) if len(s) > 1 else 1.0)     # the sample across and the row along, px
    f = kis.sum(1) * dt                                       # the width of the touch of the row, px
    g = (landed & kis).sum(1) * dt                             # of it — with paint
    exists = landed.any(1)
    lev = np.where(exists, t[np.argmax(landed, 1)], np.nan)      # the edges of the trace of the row: the first and the last point with paint
    is_right = np.where(exists, t[landed.shape[1] - 1 - np.argmax(landed[:, ::-1], 1)], np.nan)
    span = np.where(exists, is_right - lev + dt, 0.0)
    if exists.any():                                            # tufts — inside the trace: between the edges of the row, from the first row with paint to the last
        a, b = int(np.argmax(exists)), len(exists) - 1 - int(np.argmax(exists[::-1]))
        inside = kis[a:b + 1] & np.where(exists[a:b + 1, None], (t[None, :] >= lev[a:b + 1, None]) & (t[None, :] <= is_right[a:b + 1, None]), True)
        resp_['tufts'] = round(float((inside & ~landed[a:b + 1]).sum() / max(int(inside.sum()), 1)), 4)
    f_body = float(np.median(f[f > 0])) if (f > 0).any() else 0.0
    torn = f < 0.25 * f_body
    share = np.where(f > 0, g / np.maximum(f, dt), 0.0)
    share = _run_medians(share, max(3, min(int(round(0.25 * W / step)), 41)))
    usually = float(np.percentile(share[~torn], 75)) if (~torn).any() else 0.0
    empty = ~torn & (share < min(0.5, 0.5 * usually))
    int_ = ~torn & ~empty
    if int_.any():
        resp_['width'] = round(float(np.median(span[int_])), 1)
    # --- breaks: the brush came off between touches ('pressure') or went on without paint ('paint')
    shorter = max(3.0, 0.2 * W)
    first_idx, last = (int(np.flatnonzero(int_)[0]), int(np.flatnonzero(int_)[-1])) if int_.any() else (len(s), -1)
    L = float(s[-1]) if len(s) > 1 and s[-1] > 0 else 1.0
    for cause, mask in (('pressure', torn), ('paint', empty)):
        for a, b in _rows(mask):
            inside = a > first_idx and b < last
            tail = cause == 'paint' and a > first_idx and s[b] - s[a] + step >= max(shorter, 0.5 * W)   # the paint ran out before the end of the pass
            if s[b] - s[a] + step < shorter or not (inside or tail):
                continue
            resp_['breaks'].append({'from2': (int(round(xs[a])), int(round(ys[a]))), 'until': (int(round(xs[b])), int(round(ys[b]))),
                                 'length': round(float(s[b] - s[a] + step), 1), 'spot': (round(float(s[a] / L), 3), round(float(s[b] / L), 3)),
                                 'cause': cause})
    resp_['breaks'].sort(key=lambda r_: r_['spot'])
    # --- edge: the border (10–50 % of the level of the body) and the tornness of the edge along the pass, per side
    if int_.sum() >= 3:
        low_side = A >= BORDER_FROM * body
        lev10 = t[np.argmax(low_side, 1)]
        prav10 = t[low_side.shape[1] - 1 - np.argmax(low_side[:, ::-1], 1)]
        border_mask, tatters = [], []
        window = max(5, min(int(round(W / step)), 41))
        for rim, outer, sign in ((lev, lev10, 1.0), (is_right, prav10, -1.0)):
            e = rim[int_]
            border_mask.append(float(np.median(sign * (e - outer[int_]))))
            ost = e - _run_medians(e, window)
            tatters.append(float(np.percentile(ost, 90) - np.percentile(ost, 10)) / 2.563)
        border, tornness = max(0.0, 0.5 * (border_mask[0] + border_mask[1])), 0.5 * (tatters[0] + tatters[1])
        word = 'torn' if tornness >= max(1.5, 0.05 * W) else 'soft' if border >= max(2.0, 0.05 * W) else 'hard'
        resp_['edge'] = {'border': round(border, 1), 'left': round(max(border_mask[0], 0.0), 1), 'right': round(max(border_mask[1], 0.0), 1),
                     'tornness': round(tornness, 2), 'word': word}
    return resp_
