"""K-4: the measure of a manner by a picture — a sample of painting and a canvas by one ruler, and the difference between
them.

Everything measured at a sample is measured by the picture, and by the same count — at a canvas. The picture is first
brought to the working scale `WORKING` px/mm (by the px/mm of the picture), so the millimetres of both are the same.

- **palette** — the colour blurred to 0,5 mm, by steps of OKLab `STEP` in L, a, b: `'mixes'` — how many steps cover 90 % of
  the area, `'eff'` — exp(entropy) of the shares, `'main'` — up to 8 steps (the share, '#rrggbb');
- **tone in a blot** — σ of the lightness L (grey scale 0–255) around the one blurred to a blot of `BLOT` mm, per pixel:
  p10, p50, p90; **colour in a blot** — the same in a, b of OKLab (the length of the deviation);
- **edges** — L by cells of 0,5 mm, a drop over 2 mm of not less than `THRESHOLD_EDGES` L (`eye._edges`): `'share'` of the
  edge cells, `'hard'` — the share of hard ones among the edges (more than 60 % of the drop per one step of 0,5 mm),
  `'soft'`;
- **directions** — the structure tensor of the lightness in a window of `window` mm (places with a step of half a window):
  the direction of the pass — across the drop, ° 0–180 (0 — along x, 90 — along y downwards), `'order'` — the coherence
  0–1 (1 — all the dashes of the window are parallel), sectors of 30° with their shares (the weight — the order), `'eff'`,
  `'at_neighbours'` — the median of the difference of the directions of neighbouring places, °;
- **hatchline** — the length and the width of a dash in every place: over how many mm the correlation of the texture
  (lightness minus the one blurred to a blot) along the direction of the place and across it falls to a half (the shifts
  `LAGS` 0,5–16 mm): p10, p50, p90 mm, σ/mean, `'eff'` — exp(entropy) of the octaves (steps by two, as at `sameness`),
  `'on_floor'` — the share of places shorter than the first shift of 0,5 mm: where there are more than half of them, the
  dash does not go into the difference ('already 0,5 mm — it is not told apart');
- **stroke width** — a blot-pass across the direction of the place: chords between the edges (a drop of lightness and of
  colour at ±1 mm from `THRESHOLD_EDGES`) along lines every 2 mm across the pass; an edge with one mix on either side of it
  (`MIX`, `MIX_L`) does not break the chord — the passes of one mix overlapping are measured by one blot; a chord — a pass,
  if its edges go as a band along the pass (on the neighbouring line the same edges ±0,5 mm) and inside there is a texture
  finer than `TEXTURE` (not evener than `BACKGROUND` L: an even ground, a gap between the passes or a fill — the
  background, not a pass); true ~2–15 mm, the scale `WIDTH_STROKE` 1–20 mm: p10, p50, p90, σ/mean, `'eff'` of the octaves,
  `'chords'`, `'wider'` — the share of chords wider than 20 mm, `'background'` — the share of the area without texture. The
  passes are not sorted out into pieces;
- **limit** — how many mm `analysis.LIMIT_PX` px of the snapshot take: a feature finer is not told apart and is said with a
  word, not with a number (a snapshot stretched to 4 px/mm does not hide its own pixel);
- **strokes by the analysis** (Mn-1, Mn-1b, `analysis.py`) — candidate passes by the ladder of the reductions of the
  snapshot: the length, the width, the length to the width — by percentiles of the usual passes, and only if they are
  confirmed by the same snapshot √2 times finer (otherwise a word); the count of the passes not finer than the limit per
  dm², the shares of the stretches and of the hits, the share of the area without passes; with a sample they are compared
  at the common limit;
- **the edges of the blots** — the share of straight ones, the width of the transition of an edge;
- at a canvas also the **passes** — by the journal (`sameness`): the length and the width in mm, the tilt — by those who
  wrote.

The canvas is only read. There are no random numbers."""
import math
import os

import numpy as np

from . import eye
from . import analysis as R_
from . import quick
from .measure_file import File

WORKING = 4.0             # px/mm of the count
STEP = 0.02            # the step of the mix in OKLab (the same as 'by eye' at `sameness`)
BLOT = 4.0               # mm: the size of the blot for the spread of the tone inside
THRESHOLD_EDGES = 8.0          # L: the drop from which a place is an edge (as at `views`)
LAGS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)    # mm: the shifts of the correlation of a dash; longer than the last — 'from 16 mm'
PORYADOK = 0.15            # places with a lesser coherence do not go into 'at_neighbours'
WIDTH_STROKE = (1.0, 20.0)  # mm: the scale of the width of a pass by the picture
LINES = 2.0               # mm: the step of the lines across the pass
BACKGROUND = 1.0                 # L: the texture (lightness minus the one blurred to 1 mm) evener — the background without a pass (the share 'background')
TEXTURE = 0.5             # mm: the middle of the chord — the background, if the texture finer than TEXTURE is evener than BACKGROUND; by a measure of 1 mm the edge of a pass
                          # reaches into the gap of the ground 2–3 mm between the passes, and the gap went as a pass
BLUR, PEREPAD = 0.5, 1.0  # mm: the edges of the chords — by the colour blurred to BLUR, the drop at ±PEREPAD
MIX = 255 * STEP     # a, b ×255: on either side of an edge the colour is closer — one mix, the edge does not break the chord
MIX_L = 2 * THRESHOLD_EDGES  # L: and the lightness is closer (the band of the load, the groove of the pile inside a pass)
LITTLE_CHORDS = 20            # fewer chords — the width of a pass does not go into the difference
HALF_CHORDS = 2.0           # mm: narrower chords are not read (the edges — a drop at ±1 mm)
ON_HALF_CHORDS = 0.1        # the share of the chords at the floor from which the width by the chords of a snapshot is not named (p10 — already the floor)
STEP_EDGES = 0.5            # mm: the step of the cell of hard edges; the limit of the snapshot is rougher — a hard edge is not told apart
CONFIRMED = 0.2        # p50 of the length and of the width of the passes on a snapshot √2 times finer — within this share: the size is confirmed by the picture
ON_HALF = 0.5             # the share of places at the first shift from which a dash is not told apart


class Measure:
    """The measure of one picture: `summary` — a dict of the sections ('palette', 'tone_in_blot', 'color_in_patch', 'edges',
    'directions', 'hatchline', at a canvas also 'stroke_list'); `m['edges']` — the same as `m.summary['edges']`; `arrays` — the maps
    of the working scale for the sheet; `words` — as a string (print); `from_where` — {'angle' of the measured piece in px of the picture, 'side' px of the picture,
    'limit_', 'window'}."""
    __slots__ = ('summary', 'arrays', 'words', 'what', 'px_on_mm', 'size', 'from_where', 'file_name')

    def album(self, path=None, n_spots=None, cores=None):
        """Mn-3: the most unlike places of the picture ×2, under each — its numbers and its address in px; one PNG. In detail — `brush.album`."""
        from .album import album
        return album(self, None, path, n_spots, cores)

    def __getitem__(self, key):
        return self.summary[key]

    def stroke(self, x, y):
        """The shape of the pass of the analysis at the point (x, y) px of the measured piece (at a sample with an area — from its
        corner): `analysis.shape` — a dict with 'word'; there is no pass — None."""
        r_ = self.arrays['analysis']
        S = r_['marks']
        j = int(S[int(y), int(x)]) if 0 <= y < S.shape[0] and 0 <= x < S.shape[1] else 0
        return R_.shape(r_, j - 1) if j else None

    def __repr__(self):
        return self.words


class _Arrays(dict):
    """The maps of the measure; 'picture' and 'tone_in_blot' of a measure read from a file are counted from the snapshot when they are asked for."""

    def __missing__(self, key):
        if key == 'picture':
            self[key] = _to_working(self['snapshot'], self['px_on_mm'])
        elif key == 'tone_in_blot':
            self[key] = _tone_in_blot(eye._L(quick.oklab(self['picture'].astype(np.uint8))[..., 0]))[0]
        else:
            raise KeyError(key)
        return self[key]


class Manner:
    """The answer of `c.manner`: `canvas`, `sample` — `Measure` (there may be no sample), `difference` — {feature: {'canvas',
    'sample', 'times'}}, `words` — the report as a string; `summary` — the summary of the canvas (`m['directions']`); `sheet` — a PNG array
    'picture | directions | edges and the chords of the width of a pass | the passes by the analysis' for the canvas and the sample; `spots` — with a sample: the cells of the canvas where
    it is more varied or more uniform than the sample (`manner_spots`), the worst first; without a sample — []; `translation` — with a sample: the pass
    of the sample in the shares of its side, translated into the mm of this canvas, and the brushes of the presets beside (`manner_translation`)."""
    __slots__ = ('canvas', 'sample', 'difference', 'words', 'sheet', 'spots', 'translation')

    def album(self, path=None, n_spots=None, cores=None):
        """Mn-3: the most unlike places of the sample ×2 and the same places of the canvas beside, under each — its numbers and its address; one PNG. Without
        a sample — the places of the canvas. In detail — `brush.album`."""
        from .album import album
        if self.sample is None:
            return album(self.canvas, None, path, n_spots, cores)
        return album(self.sample, self.canvas, path, n_spots, cores)

    @property
    def summary(self):
        return self.canvas.summary

    def __getitem__(self, key):
        return self.canvas.summary[key]

    def __repr__(self):
        return self.words


# ---------------------------------------------------------------- the count

def _gaussian(a, σ):
    from scipy import ndimage
    return ndimage.gaussian_filter(a, σ, mode='reflect') if σ > 0 else a


class _Blur:
    """The blurred lightness: one σ is counted once."""
    def __init__(self, L):
        self.L, self.was = L, {}

    def __call__(self, σ):
        if σ not in self.was:
            self.was[σ] = _gaussian(self.L, σ)
        return self.was[σ]


def _to_working(rgb, px_on_mm):
    """sRGB 0–255 (H, W, 3) at px_on_mm -> sRGB float of the working scale."""
    from PIL import Image
    k = WORKING / float(px_on_mm)
    a8 = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    if abs(k - 1.0) < 1e-6:
        return a8.astype(np.float64)
    sh_, in_ = max(8, int(round(a8.shape[1] * k))), max(8, int(round(a8.shape[0] * k)))
    return np.asarray(Image.fromarray(a8).resize((sh_, in_), Image.LANCZOS), np.float64)


def _eff(shares):
    p = np.asarray(shares, np.float64)
    p = p[p > 0] / p.sum()
    return float(math.exp(-(p * np.log(p)).sum())) if p.size else 0.0


def _pc(v, n=2):
    v = np.asarray(v, np.float64).ravel()
    v = v[np.isfinite(v)]
    if not v.size:
        return None
    p10, p50, p90 = np.percentile(v, [10, 50, 90])
    avg = float(v.mean())
    return {'p10': round(float(p10), n), 'p50': round(float(p50), n), 'p90': round(float(p90), n), 'avg': round(avg, n),
            'sigma/mean': round(float(v.std()) / avg, 3) if avg > 1e-9 else None}


def _palette(rgb, lab):
    smooth = np.stack([_gaussian(lab[..., i], 0.5 * WORKING) for i in range(3)], -1)
    key = np.floor(smooth / STEP).astype(np.int64).reshape(-1, 3)
    low_side = key.min(0)
    row = key.max(0) - low_side + 1
    ref = ((key[:, 0] - low_side[0]) * row[1] + key[:, 1] - low_side[1]) * row[2] + key[:, 2] - low_side[2]   # the order — by L, a, b
    n = np.bincount(ref)
    exists = np.flatnonzero(n)
    n = n[exists]
    order_ = np.argsort(-n, kind='stable')
    shares = n[order_] / n.sum()
    mix_count = int(np.searchsorted(np.cumsum(shares), 0.9) + 1)
    main = []
    sums = [np.bincount(ref, rgb[..., i].ravel())[exists] for i in range(3)]      # integers: the order of the sum does not matter
    for j in order_[:8]:
        main.append((round(float(n[j] / n.sum()), 3), eye.hex_(np.array([with_[j] for with_ in sums]) / n[j])))
    return {'mix_count': mix_count, 'steps': int(len(n)), 'eff': round(_eff(n), 1), 'main': main}


def _directions(L, window_px, blurred=None):
    Lg = (blurred or _Blur(L))(0.5 * WORKING)
    gy, gx = np.gradient(Lg)
    σ = window_px / 2.0
    step = max(1, int(window_px // 2))
    grid = quick.Grid(gx, σ, step // 2, step)
    Jxx, Jyy, Jxy = (grid.blur(v) for v in (gx * gx, gy * gy, gx * gy))
    tone_drop = 0.5 * np.degrees(np.arctan2(2 * Jxy, Jxx - Jyy))
    θ = (tone_drop + 90.0) % 180.0                                       # the pass — across the drop
    with_ = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / np.maximum(Jxx + Jyy, 1e-9)
    k_ = np.floor(((θ + 15.0) % 180.0) / 30.0).astype(int)
    weights = np.bincount(k_.ravel(), weights=with_.ravel(), minlength=6)
    shares = weights / max(weights.sum(), 1e-12)
    main = [(int(i) * 30, round(float(shares[i]), 3)) for i in np.argsort(-shares, kind='stable')[:3] if shares[i] > 0]
    z = (with_ * np.exp(2j * np.radians(θ))).sum() / max(with_.sum(), 1e-12)
    R = float(abs(z))
    various = []
    for a, b, ca, cb in ((θ[:, 2:], θ[:, :-2], with_[:, 2:], with_[:, :-2]), (θ[2:], θ[:-2], with_[2:], with_[:-2])):   # across the window
        d = np.abs(a - b) % 180.0
        d = np.minimum(d, 180.0 - d)
        various.append(d[(ca > PORYADOK) & (cb > PORYADOK)])
    various = np.concatenate(various)
    summary = {'main': main, 'eff': round(_eff(weights), 2), 'order_': round(float(np.median(with_)), 3),
              'sigma': round(float(np.degrees(math.sqrt(max(-2 * math.log(max(R, 1e-12)), 0.0))) / 2), 1),
              'at_neighbours': round(float(np.median(various)), 1) if various.size else None, 'n_spots': int(θ.size)}
    return summary, θ, with_, step


def _hatchline(L, θ, window_px, step, limit=0.0, blurred=None):
    """The length and the width of a dash in every place: the distance over which the correlation of the texture (the
    lightness minus the one blurred to a blot) along the direction of the place and across it falls to a half; the shifts —
    `LAGS` mm by 6 directions through 30°."""
    blurred = blurred or _Blur(L)
    h = blurred(0.25 * WORKING) - blurred(BLOT * WORKING / 2.0)
    σ = window_px / 2.0
    grid = quick.Grid(h, σ, step // 2, step)
    E = np.maximum(grid.shift(0, 0), 1e-9)
    C = np.ones((6, len(LAGS)) + E.shape)
    along_i = np.round(θ / 30.0).astype(int) % 6
    across_i = (along_i + 3) % 6
    for i in range(6):
        u = math.radians(30 * i)
        wait = [along_i == i, across_i == i]                         # the places where the correlation has not fallen to a half yet
        for j, d in enumerate(LAGS):
            nodes = wait[0] | wait[1]
            if not nodes.any():
                break
            dx, dy = int(round(d * WORKING * math.cos(u))), int(round(d * WORKING * math.sin(u)))
            C[i, j] = grid.shift(dy, dx, nodes) / E
            wait = [m_ & (C[i, j] >= 0.5) for m_ in wait]
    lag = np.log(np.asarray(LAGS))

    def to_half(c):                                    # c (the lags, …) -> mm where the correlation falls to 0,5
        below = c < 0.5
        first_idx = np.where(below.any(0), np.argmax(below, 0), len(LAGS))
        response = np.full(c.shape[1:], LAGS[-1] * 1.0)
        for j in range(len(LAGS)):
            where = first_idx == j
            if j == 0:
                response[where] = LAGS[0]                     # shorter than the first shift — 'up to 0,5 mm'
            else:
                a, b = c[j - 1][where], c[j][where]
                t = np.clip((a - 0.5) / np.maximum(a - b, 1e-9), 0, 1)
                response[where] = np.exp(lag[j - 1] + t * (lag[j] - lag[j - 1]))
        return response
    len_ = to_half(np.take_along_axis(C, along_i[None, None], 0)[0])
    wid = to_half(np.take_along_axis(C, across_i[None, None], 0)[0])
    log2 = lambda v: np.floor(np.log2(v) + 1e-9).astype(int).ravel()
    with_ = {'length': _pc(len_), 'width': _pc(wid)}
    for k_, v in (('length', len_), ('width', wid)):
        with_[k_]['eff'] = round(_eff(np.unique(log2(v), return_counts=True)[1]), 2)
        with_[k_]['on_half'] = round(float((v <= max(LAGS[0], limit) + 1e-9).mean()), 3)
        with_[k_]['half'] = max(LAGS[0], round(limit, 2))
        if limit > LAGS[0] and with_[k_]['on_half'] > ON_HALF:               # a pixel of the snapshot, not a dash: there is no number
            with_[k_].update({and_: None for and_ in ('p10', 'p50', 'p90', 'avg', 'sigma/mean', 'eff')})
    with_['until'] = LAGS[-1]
    return with_, len_, wid


def _width_stroke(L, lab, θ, log, step, limit=0.0, blurred=None):
    """The width of a pass by the picture: the chords between the edges along the lines across the pass of the place
    (every `LINES` mm, 6 directions through 30°). An edge — a local maximum of the drop |c(t + 1 mm) − c(t − 1 mm)| of the
    lightness L and of a, b OKLab ×255 from `THRESHOLD_EDGES` (as at 'edges'), by the colour blurred to `BLUR`. Edges with
    one mix on either side of them (`quick.mixes`, the threshold `MIX_L`) do not break the chord: the passes of one mix
    overlapping are measured by one blot. A chord goes into the count if the place at its middle is with the pass of this
    direction (the order from `PORYADOK`), its edges are on the neighbouring line too (±0,5 mm — a band along the pass) and
    the texture finer than `TEXTURE` in the middle of the chord is not evener than `BACKGROUND`."""
    from scipy import ndimage
    V_, SH_ = L.shape
    blurred = blurred or _Blur(L)
    kan = [blurred(BLUR * WORKING)] + [_gaussian(lab[..., i] * 255.0, BLUR * WORKING) for i in (1, 2)]
    fact, chalk = (np.sqrt(_gaussian((blurred(0.25 * WORKING) - blurred(r_ * WORKING)) ** 2, r_ / 2 * WORKING))
                for r_ in (1.0, TEXTURE))
    k = int(round(PEREPAD * WORKING))
    add = int(round(0.5 * WORKING))
    lo, hi = WIDTH_STROKE
    R = math.hypot(V_, SH_)
    t = np.arange(-R / 2, R / 2, 1.0)
    of = np.arange(-R / 2, R / 2, LINES * WORKING)
    wid, wider, chords = [], 0, []
    for i in range(6):
        u = math.radians(30 * i + 90)                                  # the line — across the pass of 30·i°
        ux, uy = math.cos(u), math.sin(u)
        row = of[np.abs(of) <= 0.5 * (V_ * abs(ux) + SH_ * abs(uy)) + 1.0, None]   # they do not catch the other lines of the picture
        X = SH_ / 2 + row * -uy + t[None] * ux
        Y = V_ / 2 + row * ux + t[None] * uy
        inside = (X >= 0) & (X <= SH_ - 1) & (Y >= 0) & (Y <= V_ - 1)
        fit = np.zeros_like(inside)
        fit[:, k:-k] = inside[:, 2 * k:] & inside[:, :-2 * k]
        g_ = np.flatnonzero(fit)
        square, prof = 0.0, []
        for c in kan:
            p_ = ndimage.map_coordinates(c, [Y.ravel(), X.ravel()], order=1, mode='nearest')
            prof.append(p_)
            square = square + (p_[g_ + k] - p_[g_ - k]) ** 2
        tone_drop = np.zeros(X.shape)
        tone_drop.ravel()[g_] = np.sqrt(square)
        peak = (tone_drop >= THRESHOLD_EDGES) & (tone_drop >= ndimage.maximum_filter1d(tone_drop, 2 * k + 1, axis=1))
        peak[:, 1:] &= ~peak[:, :-1]                                     # out of the consecutive ones — the first
        line, e = np.nonzero(peak)
        n = X.shape[1]
        live = quick.mixes(prof, line, e, k, n, MIX, MIX_L)
        line, e = line[live], e[live]
        r, a, b = line[:-1], e[:-1], e[1:]
        yes = (line[1:] == r) & ((b - a) / WORKING >= lo)
        r, a, b = r[yes], a[yes], b[yes]
        m = (a + b) // 2
        gi = np.clip(np.rint((Y[r, m] - step // 2) / step).astype(np.int64), 0, θ.shape[0] - 1)
        gj = np.clip(np.rint((X[r, m] - step // 2) / step).astype(np.int64), 0, θ.shape[1] - 1)
        yes = (np.rint(θ[gi, gj] / 30.0).astype(np.int64) % 6 == i) & (log[gi, gj] >= PORYADOK)
        r, a, b = r[yes], a[yes], b[yes]
        nearby = np.zeros((peak.shape[0] + 2, n), bool)                  # where on the line an edge is closer than `extra`
        nearby[1:-1] = ndimage.maximum_filter1d(peak.astype(np.uint8), 2 * add + 1, axis=1, mode='constant') > 0
        yes = (nearby[r, a] & nearby[r, b]) | (nearby[r + 2, a] & nearby[r + 2, b])      # the row q — in `nearby` by the row q + 1
        r, a, b = r[yes], a[yes], b[yes]
        if not len(r):
            continue
        len_ = b - a > 2 * k + 2
        s0, s1 = np.where(len_, a + k, a), np.where(len_, b - k + 1, b + 1)
        whose = np.repeat(np.arange(len(r)), s1 - s0)
        num = r[whose] * n + s0[whose] + np.arange(len(whose)) - np.r_[0, np.cumsum(s1 - s0)[:-1]][whose]
        middle = ndimage.map_coordinates(chalk, [Y.ravel()[num], X.ravel()[num]], order=1, mode='nearest')
        yes = quick.medians(middle, whose, len(r)) >= BACKGROUND
        r, a, b = r[yes], a[yes], b[yes]
        w = (b - a) / WORKING
        wider += int((w > hi).sum())
        yes = w <= hi
        w, r, a, b = w[yes], r[yes], a[yes], b[yes]
        wid += list(w)
        chords += list(zip(w, X[r, a], Y[r, a], X[r, b], Y[r, b]))
    wid = np.asarray(wid)
    with_ = _pc(wid) if wid.size else {'p10': None, 'p50': None, 'p90': None, 'avg': None, 'sigma/mean': None}
    with_['eff'] = round(_eff(np.unique(np.floor(np.log2(wid) + 1e-9), return_counts=True)[1]), 2) if wid.size else None
    with_['chords'] = int(wid.size)
    with_['wider'] = round(wider / max(wid.size + wider, 1), 3)
    with_['background'] = round(float((fact < BACKGROUND).mean()), 3)
    with_['palette_scale'] = WIDTH_STROKE
    half = max(HALF_CHORDS, limit)
    with_['half'] = round(half, 2)
    with_['on_half'] = round(float((wid <= half + 0.25).mean()), 3) if wid.size else 0.0
    if limit > LAGS[0] and with_['on_half'] > ON_HALF_CHORDS:                 # the floor of the scale and a pixel of the snapshot, not a pass
        with_.update({and_: None for and_ in ('p10', 'p50', 'p90', 'avg', 'sigma/mean', 'eff')})
    return with_, chords


def _share(v, w, q):
    """A weighted quantile: at the passes with the weight `w` the share `q` of the weight lies not above the answer."""
    i = np.argsort(v, kind='stable')
    c = np.cumsum(w[i])
    return float(v[i][min(int(np.searchsorted(c, q * c[-1])), len(i) - 1)])


def _pc_v(v, w, n=2):
    return {and_: round(_share(v, w, q), n) for and_, q in (('p10', 0.1), ('p50', 0.5), ('p90', 0.9))}


def _int(r_):
    """The numbers of the usual passes of the analysis and their median of the width by the area: whole (without the
    fields), not narrower than its half. Few — None."""
    resp_ = r_['areas']
    c_ = np.flatnonzero(~resp_['at_edge'] & (resp_['weight'] > 0) & r_['strokes'])
    if len(c_) < R_.LITTLE_STROKES:
        return None
    return c_[resp_['width'][c_] >= 0.5 * _share(resp_['width'][c_], (resp_['weight'] * resp_['area'])[c_], 0.5)]


def _sizes(r_, px, side):
    """A usual pass of the analysis: the length, the width, the length to the width — by percentiles over the number of
    whole passes (without the fields) not narrower than the half of the width on which the half of the area of the passes
    falls: finer — snippets, and how many of them is decided by the limit of the snapshot, not by the picture. 'in_shares' —
    the length and the width in the shares of the long side of the picture (`side` px), 'in_widths' — in the widths of a
    brush (p50 of the width): they do not depend on the mm scale. 'range_' — how far the median may stand differently
    because of a small number of passes (σ of the rank of the median at their weights), a share. Few passes — None."""
    g_ = _int(r_)
    if g_ is None:
        return None
    d_, sh_, weight, pl = (r_['areas'][and_][g_] for and_ in ('length', 'width', 'weight', 'area'))
    span = 0.0
    for v, w in ((d_, weight), (sh_, weight), (sh_, weight * pl)):             # and the threshold W/2 stands on the median by the area
        σ = 0.5 * math.sqrt(float((w * w).sum())) / float(w.sum())
        m_ = _share(v, w, 0.5)
        span = max(span, *(abs(_share(v, w, min(max(0.5 + z_ * σ, 0.0), 1.0)) / m_ - 1.0) for z_ in (-1, 1)))
    W = _share(sh_, weight, 0.5)
    return {'length': _pc_v(d_ / px, weight), 'width': _pc_v(sh_ / px, weight), 'length_to_width': _pc_v(d_ / sh_, weight), 'span': span,
            'in_shares': {'length': _pc_v(d_ / side, weight, 5), 'width': _pc_v(sh_ / side, weight, 5)},
            'in_widths': {'length': _pc_v(d_ / W, weight), 'width': _pc_v(sh_ / W, weight)}}


SIZES = ('length', 'width', 'length_to_width', 'in_shares', 'in_widths')
SHAPE_CLOSE = 0.1        # widths: p50 of the shape on a snapshot √2 times finer — within this or the `CONFIRMED` share: the shape is confirmed


def _shape(f_):
    """The shape of a usual pass by the measurements of `R_.shapes`: the entry and the exit — the length and the
    bluntness p10–p50–p90 (of the widths of a brush), the shares of the ends by their names (`hand.end_face`), the strands
    on a torn one, the curvature. Fewer passes with visible ends than `R_.LITTLE_STROKES` — None."""
    from . import hand
    f_ = [z_ for z_ in f_ if z_['W'] >= hand.VISIBLE and z_['length_to_width'] >= hand.SHORT]
    if len(f_) < R_.LITTLE_STROKES:
        return None
    weight = np.array([z_['weight'] for z_ in f_])
    with_ = {'stroke_count': len(f_), 'curvature': _pc_v(np.array([z_['curvature'] for z_ in f_]), weight, 3)}
    for and_ in ('entry', 'convergence'):
        with_[and_] = {k_: _pc_v(np.array([z_[and_][k_] for z_ in f_]), weight, 3) for k_ in ('length', 'bluntness')}
        with_[and_]['narrowed'] = round(float((weight * [hand.narrowed(z_[and_]) for z_ in f_]).sum() / weight.sum()), 3)
        t_ = np.array([z_['W'] >= hand.VISIBLE_END for z_ in f_])    # the ends — only at the passes where the tooth is wider than the limit of the snapshot
        with_[and_]['end_faces'] = None
        if t_.sum() >= R_.LITTLE_STROKES:
            names = np.array([hand.end_face(z_[and_], z_['W']) for z_ in f_])
            with_[and_]['end_faces'] = {n_: round(float((weight * t_ * (names == n_)).sum() / (weight * t_).sum()), 3)
                             for n_ in ('straight_line', 'round', 'narrowed', 'torn')}
    with_['visible_ends_at'] = int(sum(z_['W'] >= hand.VISIBLE_END for z_ in f_))
    return with_


def _shape_diverged(a, b):
    """What in the shape on the finer snapshot came out different: the line 'exit 0,3 instead of 0,5 of the width' or ''."""
    no = []
    for and_, k_, word in (('entry', 'length', 'entry'), ('convergence', 'length', 'convergence'),
                        ('entry', 'bluntness', 'the bluntness of the entry'), ('convergence', 'bluntness', 'exit_bluntness')):
        v, w = a[and_][k_]['p50'], b[and_][k_]['p50']
        if abs(v - w) > max(SHAPE_CLOSE, CONFIRMED * v):
            no.append(f'{word} {_ch_(w, 2)} instead of {_ch_(v, 2)} of the width')
    return ', '.join(no)


def _why(size_pre, size2, span, before):
    """What the size was not confirmed by on the snapshot √2 times finer — only what has really diverged. About the limit —
    when the width of a pass is at it (the band of the finest level of the analysis) and has gone together with it."""
    if size2 is None:
        return f'on the snapshot 1,4 times finer there are fewer than {R_.LITTLE_STROKES} whole passes'
    ushlo = {and_: size2[and_]['p50'] / size_pre[and_]['p50'] - 1.0 for and_ in ('width', 'length')}
    not_ = [and_ for and_ in ushlo if abs(ushlo[and_]) > CONFIRMED]
    than = ', '.join(f'{and_} {_ch_(size2[and_]["p50"])} instead of {_ch_(size_pre[and_]["p50"])} mm' for and_ in not_ or
                    [max(ushlo, key=lambda and_: abs(ushlo[and_]))])
    response = f'on the snapshot 1,4 times finer {than}'
    if not not_:                                                    # each in the share on its own, the sum of the errors did not add up
        response += (f' ({_ch_(100 * max(abs(v) for v in ushlo.values()), 0)} %), and the passes are few — the median wanders by '
                  f'{_ch_(100 * span, 0)} %; together more than {_ch_(100 * CONFIRMED, 0)} %')
    elif span > 0.5 * CONFIRMED:
        response += f'; the passes are few — the median wanders by {_ch_(100 * span, 0)} %'
    if ushlo['width'] > CONFIRMED and size_pre['width']['p50'] <= before * R_.BAND[1] / R_.BAND[0]:
        response = f'the width is at the limit of the snapshot ({_ch_(before)} mm) and goes together with it: {response}'
    return response


def _analysis(snapshot, px_on_mm, limit=None, side=None):
    """The candidate passes and the edges of the blots of a snapshot: (the summary of the passes, the summary of the
    edges, the analysis). The `limit` in mm is rougher than the limit of the snapshot — the ladder of the analysis ends on
    it (at two pictures of different resolution — one count). `side` px — the long side of the whole picture if the snapshot
    is a piece of it. The size is a number only if the picture itself confirms it: the same analysis of a snapshot √2 times
    finer (the limit rougher by as much) gives p50 of the length and of the width within `CONFIRMED` and the median does not
    rest on a handful of regions; otherwise — a word with what did not add up. The shape — the same way, by its own
    confirmation (`_shape`)."""
    px = float(px_on_mm)
    before_px = max(float(limit or 0.0) * px, R_.LIMIT_PX)
    before = before_px / px
    side = float(side or max(snapshot.shape[:2]))
    r_ = R_.parse(snapshot, before_px)
    r_['px_on_mm'] = px
    resp_ = r_['areas']
    r_['strokes'] = R_.normal_width(resp_)[1]
    all_area = float(snapshot.shape[0] * snapshot.shape[1])
    weight = resp_['weight'] * r_['strokes']
    count = float(weight.sum())
    with_ = {'stroke_count': int(round(count)), 'limit': round(before, 3), 'word': None, 'side': round(side / px, 1),
         'per_dm2': round(count / (all_area / (px * 100.0) ** 2), 1),
         'no_strokes': round(float(np.clip(1.0 - (weight * resp_['area']).sum() / all_area, 0.0, 1.0)), 3),
         'fields': round(float(np.clip((resp_['weight'] * ~r_['strokes'] * resp_['area']).sum() / all_area, 0.0, 1.0)), 3)}
    prt = float(weight[resp_['kind'] == 'stretch'].sum())
    with_['shares'] = {'stretches': round(prt / max(count, 1e-9), 3), 'hits': round(1.0 - prt / max(count, 1e-9), 3)}
    with_.update({and_: None for and_ in SIZES + ('shape',)})
    size_pre = _sizes(r_, px, side)
    int_ = _int(r_)
    r_['shapes'] = [] if int_ is None else R_.shapes(r_, int_)
    shape = _shape(r_['shapes'])
    r2, size2 = None, None
    if (size_pre is not None and size_pre['span'] <= CONFIRMED) or shape is not None:
        # the snapshot is finer and its limit rougher: the size that goes from the limit will go together with it
        finer = R_._to_level(r_['picture'], math.sqrt(2.0))
        r2 = R_.parse(finer, before_px) if min(finer.shape[:2]) >= R_.SIDE_MIN else None
        if r2 is not None:
            r2['strokes'] = R_.normal_width(r2['areas'])[1]
            size2 = _sizes(r2, px / math.sqrt(2.0), side / math.sqrt(2.0))
    if size_pre is None:
        with_['word'] = (f'whole strokes {int((~resp_["at_edge"] & (resp_["weight"] > 0) & r_["strokes"]).sum())} — few, the sizes are not named; a pass already '
                      f'{_ch_(before)} mm or closer to its neighbour than the step of paint is not told apart')
    elif size_pre['span'] > CONFIRMED:
        with_['word'] = (f'the size rests on a handful of large regions (the median wanders by {size_pre["span"] * 100:.0f} %): the passes '
                      'by which to name the size are few — the sizes are not a number')
    else:
        ushlo = None if size2 is None else max(abs(size2[and_]['p50'] / size_pre[and_]['p50'] - 1.0) for and_ in ('length', 'width'))
        if ushlo is not None:                                      # two independent errors: from the limit and from the small number of passes
            ushlo = math.hypot(ushlo, size_pre['span'])
        with_['confirmed'] = None if ushlo is None else round(ushlo, 3)
        if ushlo is None or ushlo > CONFIRMED:
            with_['word'] = f'the size of a pass was not confirmed: {_why(size_pre, size2, size_pre["span"], before)} — the sizes are not a number'
        else:
            with_.update({and_: size_pre[and_] for and_ in SIZES})
    with_['shape_word'] = None
    if shape is None:
        with_['shape_word'] = f'passes with visible ends fewer than {R_.LITTLE_STROKES}'
    else:
        c2 = _int(r2) if r2 is not None else None
        f2 = _shape(R_.shapes(r2, c2)) if c2 is not None else None
        diverged = 'there are few passes with visible ends' if f2 is None else _shape_diverged(shape, f2)
        if diverged:
            with_['shape_word'] = f'not confirmed: on the snapshot 1,4 times finer {diverged}'
        else:
            with_['shape'] = shape
    if before > R_.LIMIT_PX / px * (1 + 1e-6):                             # the edges — on the snapshot reduced to the common limit
        snapshot = R_._to_level(r_['picture'], before_px / R_.LIMIT_PX)
        px = R_.LIMIT_PX / before
    k_ = R_.edges_blots(snapshot)
    p_ = k_['transition']
    edge = {'of_straight': None if k_['of_straight'] is None else round(k_['of_straight'], 3), 'borders': round(k_['borders'], 4),
            'transition': None, 'on_half': None, 'half': round(before, 3)}
    if p_.size:
        edge['on_half'] = round(float((p_ <= R_.LIMIT_PX).mean()), 3)
        if edge['on_half'] <= ON_HALF:
            edge['transition'] = round(float(np.median(p_)) / px, 2)
    return with_, edge, r_


def _tone_in_blot(L, blurred=None):
    """The spread of the lightness around the one blurred to a blot: (the map, p10–p50–p90)."""
    sigmap = BLOT * WORKING / 2.0
    blurred = blurred or _Blur(L)
    Lf, Lc = blurred(0.25 * WORKING), blurred(sigmap)
    tone = np.sqrt(np.maximum(_gaussian((Lf - Lc) ** 2, sigmap), 0.0))
    return tone, {k_: v for k_, v in _pc(tone).items() if k_ != 'sigma/mean'}


def _edges_spots(L, px_on_mm):
    """The edges by cells of 0,5 mm: (the shares, the map of the hard ones, the map of the soft ones); a snapshot rougher
    than `STEP_EDGES` does not tell the hard from the soft."""
    _, hard, soft = eye._edges(eye._cells(L, 2), THRESHOLD_EDGES)
    edges = hard | soft
    with_ = {'share': round(float(edges.mean()), 3), 'hard_share': round(float(hard.sum() / max(edges.sum(), 1)), 3),
         'soft': round(float(soft.sum() / max(edges.sum(), 1)), 3)}
    if R_.LIMIT_PX / float(px_on_mm) > STEP_EDGES:
        with_.update({'hard_share': None, 'soft': None})
    return with_, hard, soft


def measure(picture, px_on_mm=None, window=8.0, what='picture', region=None, light=True, limit=None,
          side=None, as_file=True):
    """K-4: the measure of the manner of a picture — sRGB 0–255 (H, W, 3), a path to a PNG/JPG, a `Canvas` or a path to an
    `.npz`; `px_on_mm` — how many px per mm of the picture (at a canvas — its own, at a picture without it — 8 and a word
    about this in the report), `region` — a piece (x0, y0, x1, y1) in px of the picture, `light` — a canvas with the light of
    the relief (as on a snapshot of a picture), `window` — mm, the window of the directions and of a dash; `limit` — mm: the
    passes by the analysis not finer than this (to compare two snapshots of different resolution — with the limit of the
    coarse one, `m['limit_']`); `side` — px of the long side of the whole picture if the picture is a cut of it (with
    `region` and at a canvas — itself): from it the shares of a pass. The answer — `Measure`; it serves in
    `c.manner(sample=…)` and `c.sameness(sample=…)`. The measure of a picture given by a path is written beside it as a file
    and another time read from it (`measure_file`); `by_file=False` — no."""
    from .canvas import Canvas
    from .hints import function_taken
    function_taken('measure')
    file_name = None
    if isinstance(picture, (str, bytes)) or hasattr(picture, '__fspath__'):
        path = os.fsdecode(picture)
        picture = eye._load(path)
        file_name = File(path) if as_file and not isinstance(picture, Canvas) else None
    say, angle = '', (0, 0)
    if isinstance(picture, Canvas):
        angle = eye._frame(picture, region)[:2]
        px_on_mm = px_on_mm or picture.px_on_mm or 8.0
        side = side or max(picture.width, picture.height)
        rgb = eye._kind(picture, eye._frame(picture, region), light)
    else:
        rgb = np.asarray(picture, np.float64)
        side = side or max(rgb.shape[:2])
        if region is not None:
            x0, y0, x1, y1 = (int(v) for v in region)
            rgb, angle = rgb[y0:y1, x0:x1], (x0, y0)
        if not px_on_mm:
            px_on_mm, say = 8.0, ' (the scale is not given — 8 px/mm is taken)'
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError(f'measure: the picture — (H, W, 3) sRGB 0–255, but {rgb.shape} came')
    snapshot = np.clip(np.round(rgb[..., :3]), 0, 255).astype(np.uint8)
    limit_mm = R_.LIMIT_PX / float(px_on_mm)
    arguments = [float(px_on_mm), float(window), None if region is None else [int(v) for v in region],
              None if limit is None else float(limit), float(side)]
    m_ = file_name and _from_file(file_name, arguments, snapshot, float(px_on_mm), what, say)
    if m_:
        return m_
    rgb = _to_working(rgb[..., :3], px_on_mm)
    window_px = window * WORKING
    if min(rgb.shape[:2]) < window_px:
        raise ValueError(f'measure: the picture {rgb.shape[1] / WORKING:.0f}×{rgb.shape[0] / WORKING:.0f} mm is smaller than the window '
                         f'{window} mm — window= is smaller or the piece is bigger')
    lab = quick.oklab(rgb.astype(np.uint8))                       # `_to_working` — integers
    L = eye._L(lab[..., 0])
    with_ = {'palette': _palette(rgb, lab)}
    sigmap = BLOT * WORKING / 2.0
    blurred = _Blur(L)
    tone, with_['tone_in_blot'] = _tone_in_blot(L, blurred)
    ab = 0.0
    for i in (1, 2):
        ab = ab + (_gaussian(lab[..., i], 0.25 * WORKING) - _gaussian(lab[..., i], sigmap)) ** 2
    ab = np.sqrt(np.maximum(_gaussian(ab, sigmap), 0.0))
    with_['color_in_patch'] = {k_: v for k_, v in _pc(ab, 4).items() if k_ != 'sigma/mean'}
    with_['edges'], hard, soft = _edges_spots(L, px_on_mm)
    with_['limit'] = round(limit_mm, 3)
    with_['directions'], θ, log, step = _directions(L, window_px, blurred)
    with_['hatchline'], len_, wid = _hatchline(L, θ, window_px, step, limit_mm, blurred)
    with_['stroke_width'], chords = _width_stroke(L, lab, θ, log, step, limit_mm, blurred)
    with_['strokes_analysis'], with_['blot_edges'], analysis = _analysis(snapshot, px_on_mm, limit, side)
    m_ = Measure()
    m_.file_name = file_name
    m_.summary, m_.what, m_.px_on_mm, m_.size = with_, what, float(px_on_mm), (rgb.shape[1] / WORKING, rgb.shape[0] / WORKING)
    m_.from_where = {'angle': tuple(int(v) for v in angle), 'side': float(side), 'limit': limit, 'window': float(window)}
    m_.arrays = _Arrays({'picture': rgb, 'direction': θ, 'order_': log, 'step': step, 'hard': hard, 'soft': soft,
                 'tone_in_blot': tone, 'length': len_, 'width': wid, 'chords': chords, 'snapshot': snapshot, 'analysis': analysis, 'px_on_mm': float(px_on_mm)})
    if file_name:
        self = ('picture', 'tone_in_blot', 'snapshot', 'px_on_mm', 'chords', 'analysis')
        file_name.write('measure', arguments, {
            'summary': with_, 'size': m_.size, 'from_where': m_.from_where, 'arrays': {and_: v for and_, v in m_.arrays.items() if and_ not in self},
            'chords': np.array(chords, np.float64).reshape(-1, 5), 'analysis': {and_: v for and_, v in analysis.items() if and_ != 'picture'}})
    m_.words = _words_measures(m_) + say
    return m_


def _from_file(file_name, arguments, snapshot, px_on_mm, what, say):
    """The measure from the file beside the picture or None."""
    d_ = file_name.take('measure', arguments)
    try:
        if d_ is None or d_['analysis']['marks'].shape != snapshot.shape[:2]:
            return None
        m_ = Measure()
        m_.file_name, m_.what, m_.px_on_mm = file_name, what, px_on_mm
        m_.summary, m_.size, m_.from_where = d_['summary'], d_['size'], d_['from_where']
        m_.arrays = _Arrays(d_['arrays'], chords=[tuple(h_) for h_ in d_['chords']], snapshot=snapshot,
                             analysis=dict(d_['analysis'], picture=snapshot), px_on_mm=px_on_mm)
        m_.words = _words_measures(m_) + say
        return m_
    except (KeyError, TypeError, AttributeError):                  # not our file
        return None


def _analysis_on_limit(m_, limit, side):
    """The summaries of the passes and of the edges of the blots of the measure `m` at another limit; at a measure with a
    file — with the file too."""
    file_name, snapshot = getattr(m_, 'file_name', None), m_.arrays['snapshot']
    x, y = m_.from_where['angle']
    arguments = [m_.px_on_mm, [x, y, x + snapshot.shape[1], y + snapshot.shape[0]], float(limit), float(side)]
    response = file_name and file_name.take('strokes', arguments)
    if not response:
        response = _analysis(snapshot, m_.px_on_mm, limit, side)[:2]
        if file_name:
            file_name.write('strokes', arguments, response)
    return response


# ---------------------------------------------------------------- the words and the difference

def _ch_(v, n=1):
    if v is None:
        return '—'
    v = 0.0 if abs(v) < 0.5 * 10 ** -n else float(v)                  # without '-0'
    return f'{v:.{n}f}'.replace('.', ',')


def _words_hatchline(k_, v):
    if v.get('on_half', 0) > ON_HALF:
        return f'{k_} already {_ch_(v.get("half", LAGS[0]))} mm in {_ch_(100 * v["on_half"], 0)} % of the places — it is not told apart'
    return f'{k_} {_ch_(v["p10"])}–{_ch_(v["p90"])} mm (σ/mean {_ch_(v["sigma/mean"], 2)}, eff {_ch_(v["eff"])})'


def _words_stroke(in_):
    background = f', the background without texture {_ch_(100 * in_["background"], 0)} % of the place' if in_['background'] >= 0.05 else ''
    if not in_['chords']:
        return f'the width of a pass by the picture: there are no bands between the edges{background}'
    if in_['p50'] is None:
        return (f'the width of a pass by the chords: {_ch_(100 * in_["on_half"], 0)} % of the chords are not wider than {_ch_(in_["half"])} mm — the snapshot is too small, '
                f'it is not told apart{background}')
    little = ' — few, it does not go into the difference' if in_['chords'] < LITTLE_CHORDS else ''
    wider = f', wider than {_ch_(in_["palette_scale"][1], 0)} mm — {_ch_(100 * in_["wider"], 0)} % of the chords' if in_['wider'] >= 0.05 else ''
    return (f'the width of the blot-pass by the chords {_ch_(in_["p10"])}–{_ch_(in_["p50"])}–{_ch_(in_["p90"])} mm (p10–p50–p90, σ/mean '
            f'{_ch_(in_["sigma/mean"], 2)}, chords {in_["chords"]}{little}{wider}{background})')


def _words_analysis(r_, k_):
    d_, tr = r_['shares'], lambda v, n=1: f'{_ch_(v["p10"], n)}–{_ch_(v["p50"], n)}–{_ch_(v["p90"], n)}'
    count = (f'not finer than {_ch_(r_["limit"])} mm — {r_["stroke_count"]}, per dm² {_ch_(r_["per_dm2"], 0)}; stretches {_ch_(100 * d_["stretches"], 0)} %, '
            f'hits {_ch_(100 * d_["hits"], 0)} %; without passes {_ch_(100 * r_["no_strokes"], 0)} % of the area, of them the fields (wider than '
            f'{_ch_(R_.FIELD, 0)} widths of a pass) — {_ch_(100 * r_["fields"], 0)} %')
    if r_['word']:
        mz = f'the passes by the analysis: {r_["word"]}; {count}'
    else:
        mz = (f'the passes by the analysis: the length {tr(r_["length"])} mm, the width {tr(r_["width"])} mm (p10–p50–p90), '
              f'the length to the width {_ch_(r_["length_to_width"]["p50"])}; in the widths of a brush (p50 of the width) the length {tr(r_["in_widths"]["length"])}, the width '
              f'{tr(r_["in_widths"]["width"], 2)}; of the long side of the picture {_ch_(r_["side"], 0)} mm the length '
              f'{_ch_(100 * r_["in_shares"]["length"]["p50"], 2)} %, the width {_ch_(100 * r_["in_shares"]["width"]["p50"], 2)} %; {count}')
    mz += f'; {_words_shapes(r_)}'
    if k_['of_straight'] is None:
        return mz + '; there are no edges of the blots'
    per = (f'the transition {_ch_(k_["transition"])} mm' if k_['transition'] is not None else
           f'the transition at {_ch_(100 * k_["on_half"], 0)} % is not wider than {_ch_(k_["half"])} mm — sharper is not told apart')
    return f'{mz}; the edges of the blots: straight {_ch_(100 * k_["of_straight"], 0)} %, {per}'


def _words_shapes(r_):
    f_ = r_['shape']
    if f_ is None:
        return f'the shape of a pass: {r_["shape_word"]}'
    t_ = []
    for and_ in ('entry', 'convergence'):
        k_ = f_[and_]
        names = ('' if k_['end_faces'] is None else
                 ' (' + ', '.join(f'{n_} {_ch_(100 * v, 0)} %' for n_, v in k_['end_faces'].items() if v >= 0.005) + ')')
        t_.append(f'{and_} {_ch_(k_["length"]["p50"])} (p90 {_ch_(k_["length"]["p90"])}), the bluntness {_ch_(k_["bluntness"]["p50"], 2)}, narrowed at '
                 f'{_ch_(100 * k_["narrowed"], 0)} %{names}')
    visible = (f'; the ends by their names — at {f_["visible_ends_at"]} passes' if f_['entry']['end_faces'] is not None else
             '; a torn end is not told from an even one: the passes are already 12 px of the snapshot')
    return (f'the shape of a pass in the widths of a brush ({f_["stroke_count"]} passes; the entry — where there is more solid paint, the hand is not seen by the picture): '
            f'{"; ".join(t_)}; the curvature {_ch_(f_["curvature"]["p50"], 2)} of the length{visible}')


def _words_measures(m_):
    with_ = m_.summary
    p_, t_, c_, k_, n_, sh_ = (with_[k] for k in ('palette', 'tone_in_blot', 'color_in_patch', 'edges', 'directions', 'hatchline'))
    parts = [f'{m_.what} {_ch_(m_.size[0], 0)}×{_ch_(m_.size[1], 0)} mm',
             f'mixes {p_["mix_count"]} (90 % of the area; steps {p_["steps"]}, eff {_ch_(p_["eff"])})',
             f'the tone in a blot σ {_ch_(t_["p50"])} L (p10–p90 {_ch_(t_["p10"])}–{_ch_(t_["p90"])}), the colour in a blot {_ch_(c_["p50"], 3)}',
             f'the edges {_ch_(100 * k_["share"], 0)} % of the place, ' + (f'hard ones {_ch_(100 * k_["hard_share"], 0)} %' if k_['hard_share'] is not None else
                                                        f'the hard are not told from the soft: a snapshot finer than {_ch_(STEP_EDGES)} mm does not see them'),
             'the directions ' + ', '.join(f'{g_}°±15 — {_ch_(100 * d_, 0)} %' for g_, d_ in n_['main'][:2])
             + f' (eff {_ch_(n_["eff"])}, the order {_ch_(n_["order_"], 2)}, at the neighbours {_ch_(n_["at_neighbours"], 0)}°)',
             'the dash of the texture: ' + ', '.join(_words_hatchline(k_, sh_[k_]) for k_ in ('length', 'width')),
             _words_analysis(with_['strokes_analysis'], with_['blot_edges']), _words_stroke(with_['stroke_width'])]
    if 'strokes' in with_:
        mz = with_['strokes']
        if mz.get('stroke_count'):
            parts.append(f'passes of the journal {mz["stroke_count"]}: the length {_ch_(mz["length"]["p10"])}–{_ch_(mz["length"]["p90"])} mm '
                         f'(σ/mean {_ch_(mz["length"]["sigma/mean"], 2)}), the width {_ch_(mz["width"]["p10"])}–{_ch_(mz["width"]["p90"])}'
                         f' mm (σ/mean {_ch_(mz["width"]["sigma/mean"], 2)}), the tilt σ {_ch_(mz["tilt_val"]["sigma"], 0)}°')
    return '; '.join(parts)


# a feature: (the section, the key, what more — wider, the unit, the digits)
PRIZNAKI = {'mix_count': ('palette', 'mix_count', 'palette', '', 0),
            'tone_in_blot': ('tone_in_blot', 'p50', 'the spread of the tone in a blot', ' L', 1),
            'color_in_patch': ('color_in_patch', 'p50', 'the spread of the colour in a blot', '', 3),
            'edges': ('edges', 'share', 'the share of the edges', '', 3),
            'hard_share': ('edges', 'hard_share', 'the share of the hard edges', '', 2),
            'tilt_val': ('directions', 'eff', 'the spread of the tilt (eff of the 30° sectors)', '', 2),
            'at_neighbours': ('directions', 'at_neighbours', 'the divergence of the tilt of neighbouring places', '°', 0),
            'order_': ('directions', 'order_', 'the parallelism of the dashes in the window', '', 2),
            'dash_length': ('hatchline', ('length', 'p50'), 'dash_length', ' mm', 1),
            'length_spread': ('hatchline', ('length', 'sigma/mean'), 'the spread of the length of a dash (σ/mean)', '', 2),
            'length_variants': ('hatchline', ('length', 'eff'), 'the variants of the length of a dash (eff of octaves)', '', 2),
            'dash_width': ('hatchline', ('width', 'p50'), 'dash_width', ' mm', 1),
            'width_spread': ('hatchline', ('width', 'sigma/mean'), 'the spread of the width of a dash (σ/mean)', '', 2),
            'stroke_width': ('stroke_width', 'p50', 'the width of a pass (p50)', ' mm', 1),
            'stroke_width_spread': ('stroke_width', 'sigma/mean', 'the spread of the width of a pass (σ/mean)', '', 2),
            'strokes_per_dm2': ('strokes_analysis', 'per_dm2', 'passes per dm²', '', 0),
            'stroke_length_parsed': ('strokes_analysis', ('length', 'p50'), 'stroke_length', ' mm', 1),
            'stroke_width_parsed': ('strokes_analysis', ('width', 'p50'), 'stroke_width_parsed', ' mm', 1),
            'length_to_width': ('strokes_analysis', ('length_to_width', 'p50'), 'the length of a pass to its width', '', 1),
            'stroke_length_in_shares': ('strokes_analysis', ('in_shares', 'length', 'p50'), 'the length of a pass of the side of the picture', '', 4),
            'stroke_width_in_shares': ('strokes_analysis', ('in_shares', 'width', 'p50'), 'the width of a pass of the side of the picture', '', 4),
            'stroke_exit': ('strokes_analysis', ('shape', 'convergence', 'length', 'p50'), 'stroke_exit', ' widths', 2),
            'exit_bluntness': ('strokes_analysis', ('shape', 'convergence', 'bluntness', 'p50'), 'exit_bluntness', '', 2),
            'stretches': ('strokes_analysis', ('shares', 'stretches'), 'the share of the stretches', '', 2),
            'no_strokes': ('strokes_analysis', 'no_strokes', 'the area without passes', '', 2),
            'straight_edges': ('blot_edges', 'of_straight', 'the share of the straight edges of the blots', '', 2),
            'edge_transition': ('blot_edges', 'transition', 'the transition of an edge of the blots', ' mm', 1)}
ON_COMMON = ('strokes_analysis', 'blot_edges')   # the features that are compared at the common resolution of two pictures
IN_HOW_MUCH = 1.5          # from this ratio the report says 'already' or 'wider'


def _take(d, key):
    for k_ in (key if isinstance(key, tuple) else (key,)):
        d = d.get(k_) if isinstance(d, dict) else None
    return d


def _shares_on_common(h_, resp_, commons, limit):
    """The summaries of the passes for a comparison in the shares of the side: the limit — common in the shares, not in mm
    (at a picture of 1 m and a canvas of 25 cm it is different in mm). The coarse picture — its measure; the fine one, if the
    coarse one has the size as a number, — by the analysis with the same limit in the shares."""
    st = [m_['strokes_analysis']['side'] for m_ in (h_, resp_)]
    rel = [m_['limit'] / with_ for m_, with_ in zip((h_, resp_), st)]
    and_ = int(rel[1] > rel[0])                                      # the coarse one
    response = [m_['strokes_analysis'] for m_ in (h_, resp_)]
    if response[and_]['word'] is None and rel[1 - and_] < 0.99 * rel[and_]:
        m_ = (h_, resp_)[1 - and_]
        p_ = rel[and_] * st[1 - and_]
        response[1 - and_] = (commons[1 - and_]['strokes_analysis'] if abs(p_ - limit) < 0.01 * limit else
                        _analysis_on_limit(m_, p_, st[1 - and_] * m_.px_on_mm)[0])
    return response


def _difference(h_, resp_):
    """The dash, at which any side has more than `ON_HALF` places at the first shift, — 'times' None and 'on_floor'; the
    width of a pass, where any side has fewer chords than `LITTLE_CHORDS`, — 'times' None and 'chords'. The passes by the
    analysis and the edges of the blots — at the common limit (the coarse one of the two): a sharper picture is measured
    reduced, and its numbers here are other than in its measure."""
    r_ = {}
    limit = max(h_['limit'], resp_['limit'])
    commons = [m_.summary if abs(m_['limit'] - limit) < 0.01 * limit else
             dict(zip(ON_COMMON, _analysis_on_limit(m_, limit, m_['strokes_analysis']['side'] * m_.px_on_mm)))
             for m_ in (h_, resp_)]
    shares = _shares_on_common(h_, resp_, commons, limit)
    for name, (section, key, *_ ) in PRIZNAKI.items():
        a, b = (_take((common if section in ON_COMMON else m_.summary)[section], key) for m_, common in zip((h_, resp_), commons))
        if 'in_shares' in key:
            a, b = (_take(d_, key) for d_ in shares)
        k = (b / a) if a not in (None, 0) and b is not None else None
        r_[name] = {'canvas': a, 'sample': b, 'times': round(k, 2) if k is not None else None}
        if section == 'stroke_width':
            little = min(m_.summary[section]['chords'] for m_ in (h_, resp_))
            if little < LITTLE_CHORDS:
                r_[name].update({'times': None, 'chords': little})
        if section == 'hatchline':
            half = max(_take(m_.summary['hatchline'], (key[0], 'on_half')) or 0.0 for m_ in (h_, resp_))
            if half > ON_HALF:
                r_[name].update({'times': None, 'on_half': half})
    return r_


def _slova_raznicy(r_):
    already, wider = [], []
    for name, (_, _, word, unit, n) in PRIZNAKI.items():
        v = r_[name]
        k = v['times']
        if k is None:
            continue
        t = f'{word}: the canvas {_ch_(v["canvas"], n)}{unit}, the sample {_ch_(v["sample"], n)}{unit}'
        if k >= IN_HOW_MUCH:
            already.append(f'{t} — the sample has {_ch_(k)} times more')
        elif k == 0:
            wider.append(f'{t} — the sample has none at all')
        elif k <= 1 / IN_HOW_MUCH:
            wider.append(f'{t} — the canvas has {_ch_(1 / k)} times more')
    parts = []
    if already:
        parts.append('the canvas has less than the sample: ' + '; '.join(already))
    if wider:
        parts.append('the canvas has more than the sample: ' + '; '.join(wider))
    if not parts:
        parts.append(f'by all the features the canvas and the sample are closer than {_ch_(IN_HOW_MUCH)} times')
    return '. '.join(parts)


# ---------------------------------------------------------------- the canvas

def _strokes(h_, journal, frame, subject, stage, layer):
    from . import sameness as O_
    path = journal if journal is not None else (h_._journal_for_reading() if hasattr(h_, '_journal_for_reading') else None)   # M-10 (a)
    if path is None:
        return None
    all_items = O_.strokes_journal(path)
    zone = O_.select(all_items, subject, stage, layer, None if (subject or stage or layer) else frame)
    if not zone:
        return {'stroke_count': 0}
    resp_ = O_.report(zone)
    mm = 1.0 / float(getattr(h_, 'px_on_mm', None) or 8.0)
    def in_mm(v):
        return {k_: (round(z * mm, 2) if k_ in ('avg', 'sigma', 'p10', 'p50', 'p90') and z is not None else z)
                for k_, z in v.items()}
    return {'stroke_count': len(zone), 'length': in_mm(resp_['length']), 'width': in_mm(resp_['width']), 'tilt_val': resp_['tilt_val']}


def _brushes():
    """The width in mm of the brushes `presets/*.json` (the px of a preset — at 8 px/mm): {the file name: mm}."""
    import json
    import os
    folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'presets')
    response = {}
    for f_ in sorted(os.listdir(folder)):
        if f_.endswith('.json'):
            with open(os.path.join(folder, f_), encoding='utf-8') as p_:
                response[f_[:-5]] = json.load(p_)['width'] / 8.0
    return response


def translation_manner(mo, side_mm, px_on_mm):
    """Mn-2: the pass of the sample (`Measure` of the sample) on a canvas with the long side `canvas_side_mm`: 'length' and
    'width' mm p10–p50–p90 — the same shares of the side as at the sample; 'width_px' p50; 'of_brush' — {preset: {'mm' its
    width, 'widths' — how many of its widths are in p50 of the width of the pass}}. Only the translation of the numbers: the
    brush is chosen by the one who writes. The size of the sample as a word — {'word'}."""
    r_ = mo['strokes_analysis']
    response = {'word': r_['word'], 'side': round(float(side_mm), 1), 'sample_side': r_['side']}
    if r_['word'] is not None:
        return response
    for and_ in ('length', 'width'):
        response[and_] = {k_: round(v * side_mm, 2) for k_, v in r_['in_shares'][and_].items()}
    w = r_['in_shares']['width']['p50'] * side_mm
    response['width_px'] = round(w * px_on_mm, 1)
    response['brushes'] = {k_: {'mm': round(mm, 2), 'widths': round(w / mm, 2)} for k_, mm in _brushes().items()}
    return response


def _words_translation(p_):
    if p_['word'] is not None:
        return 'the translation into the mm of the canvas: the size of the pass of the sample is a word — there is nothing to translate (a crop of the sample with passes or a bigger snapshot)'
    tr = lambda v: f'{_ch_(v["p10"], 2)}–{_ch_(v["p50"], 2)}–{_ch_(v["p90"], 2)}'
    brushes = ', '.join(f'{k_} {_ch_(v["mm"], 2)} mm — {_ch_(v["widths"], 2)}' for k_, v in p_['brushes'].items())
    return (f'the pass of the sample in the shares of the side on this canvas ({_ch_(p_["side"], 0)} mm; the sample {_ch_(p_["sample_side"], 0)} mm): the width '
            f'{tr(p_["width"])} mm, the length {tr(p_["length"])} mm; p50 of the width — {_ch_(p_["width_px"])} px of the canvas; in the widths of the brushes '
            f'of the presets: {brushes}')


def manner(h_, region=None, sample=None, region_sample=None, px_on_mm_sample=None, subject=None, stage=None,
           layer=None, journal=None, light=True, window=8.0, path=None, without=None, until=None):
    """K-4: the measure of the manner of a canvas in `region` (by a picture, with the light of the relief by default — as
    on a snapshot of a picture) and, if `sample` is given (a path to a picture, an sRGB array, a `Canvas` or an `.npz`, or a
    ready `Measure`), — its measure by the same ruler and the difference. `px_on_mm_of_sample` — how many px per mm the
    picture of the sample has (without it — as at the canvas, and the report says so); `region_of_sample` — a piece of the
    sample in its px. The passes of the canvas — by the journal (`subject`, `stage`, `layer` or by the centre in the
    region). `path` — a PNG 'picture | directions | edges | passes' of the canvas and of the sample. The canvas is only
    read."""
    from .canvas import Canvas
    h_ = eye.without_layers(h_, without, until)
    frame = eye._frame(h_, region)
    px = float(getattr(h_, 'px_on_mm', None) or 8.0)
    mh = measure(eye._kind(h_, frame, light), px, window, 'canvas', side=max(h_.width, h_.height))
    mh.from_where['angle'] = tuple(int(v) for v in frame[:2])
    mh.summary['strokes'] = _strokes(h_, journal, frame, subject, stage, layer) or {'stroke_count': None}
    mh.words = _words_measures(mh)
    mo, say = sample, ''
    if sample is not None and not isinstance(sample, Measure):
        by_path = isinstance(sample, (str, bytes)) or hasattr(sample, '__fspath__')
        pxo = px_on_mm_sample
        if not pxo and not isinstance(eye._load(os.fsdecode(sample)) if by_path else sample, Canvas):
            pxo, say = px, f' (the scale of the sample is not given — taken as at the canvas, {_ch_(px, 1)} px/mm; px_on_mm_of_sample=)'
        mo = measure(sample, pxo, window, 'sample', region_sample, light)
        mo.words += say
    m_ = Manner()
    m_.canvas, m_.sample = mh, mo
    m_.difference = _difference(mh, mo) if mo is not None else {}
    m_.spots, sl = spots_manner(mh, mo, frame, px) if mo is not None else ([], '')
    m_.translation = translation_manner(mo, max(h_.width, h_.height) / px, px) if mo is not None else {}
    m_.words = mh.words + ('.\n' + mo.words + '.\n' + _words_translation(m_.translation) + '.\n' + sl + '.\n' + _slova_raznicy(m_.difference) if mo is not None else '')
    m_.sheet = _sheet([mh] + ([mo] if mo is not None else []), path)
    return m_


# ---------------------------------------------------------------- by cells (a mirror with an address)

CELL_MANNER = 50.0      # mm: a cell of the canvas; at a sample smaller than a cell — a cell by its smaller side
SPOTS_MANNER = 8           # the worst cells in the words


def _along_cells(m_, cell_mm):
    """The cells of the measure (the working scale): [(x0, y0, x1, y1 in mm from the corner of the picture, the tone in a
    blot p50, the mixes)]; a cell at the edge smaller than a half — does not go."""
    rgb, tone = m_.arrays['picture'], m_.arrays['tone_in_blot']
    in_, sh_ = tone.shape
    k = max(8, int(round(cell_mm * WORKING)))
    lab = eye.oklab(rgb)
    result = []
    for y0 in range(0, in_, k):
        for x0 in range(0, sh_, k):
            y1, x1 = min(in_, y0 + k), min(sh_, x0 + k)
            if (y1 - y0) * (x1 - x0) < 0.5 * k * k:
                continue
            result.append((x0 / WORKING, y0 / WORKING, x1 / WORKING, y1 / WORKING, float(np.median(tone[y0:y1, x0:x1])),
                         _palette(rgb[y0:y1, x0:x1], lab[y0:y1, x0:x1])['mix_count']))
    return result


def spots_manner(mh, mo, frame, px_on_mm, cell=CELL_MANNER):
    """The canvas by cells of `cell` mm against the sample by the same cell (the median of its cells): the spread of the
    tone in a blot (p50 of the cell) and the mixes (90 % of the area of the cell). A place — a cell where the canvas is more
    varied or more uniform than the sample by `IN_HOW_MUCH` times and by more in either of the two. The answer — (the places,
    the words): the places — dicts 'frame' (px of the canvas), 'tone_in_patch' and 'mixes' — (the canvas, the sample),
    'times' — the sample / the canvas by each, 'word' ('more_uniform' / 'more_varied'); the worst first."""
    kl = min(cell, mo.size[0], mo.size[1])
    resp_ = _along_cells(mo, kl)
    if not resp_:
        return [], f'by cells: the sample {_ch_(mo.size[0], 0)}×{_ch_(mo.size[1], 0)} mm — there are no cells'
    ton_o, zam_o = float(np.median([c[4] for c in resp_])), float(np.median([c[5] for c in resp_]))
    spots = []
    for x0, y0, x1, y1, tone, lock in _along_cells(mh, kl):
        kt = ton_o / max(tone, 1e-3)
        kz = zam_o / max(lock, 1)
        k_ = max((kt, kz, 1 / max(kt, 1e-9), 1 / max(kz, 1e-9)))
        if k_ < IN_HOW_MUCH:
            continue
        one = max(kt, kz) >= IN_HOW_MUCH
        motley = min(kt, kz) <= 1 / IN_HOW_MUCH
        word = 'more uniform and more varied' if one and motley else 'more_uniform' if one else 'more_varied'
        spots.append({'frame': (int(round(frame[0] + x0 * px_on_mm)), int(round(frame[1] + y0 * px_on_mm)),
                                int(round(frame[0] + x1 * px_on_mm)), int(round(frame[1] + y1 * px_on_mm))),
                      'tone_in_blot': (round(tone, 2), round(ton_o, 2)), 'mix_count': (lock, round(zam_o, 1)),
                      'times': (round(kt, 2), round(kz, 2)), 'word': word, '_k_': k_})
    spots.sort(key=lambda d_: -d_['_k_'])
    for d_ in spots:
        del d_['_k_']
    n_o = sum(1 for d_ in spots if 'more_uniform' in d_['word'])
    n_p = sum(1 for d_ in spots if 'more_varied' in d_['word'])
    ch_ = [f'by cells of {_ch_(kl, 0)} mm (the sample — the median of its cells: the tone in a blot {_ch_(ton_o)} L, the mixes {_ch_(zam_o, 0)}): '
         f'more uniform than the sample by {_ch_(IN_HOW_MUCH)} times and more — {n_o}, more varied — {n_p}']
    for i, d_ in enumerate(spots[:SPOTS_MANNER], 1):
        kt, kz = d_['times']
        raz = lambda k: f'{_ch_(1 / k)} times more' if k < 1 else f'{_ch_(k)} times less'
        ch_.append(f'  {i}. the frame {d_["frame"]}: {d_["word"]} — the tone in a blot {_ch_(d_["tone_in_blot"][0])} L ({raz(kt)}), '
                 f'the mixes {d_["mix_count"][0]} ({raz(kz)})')
    return spots, '\n'.join(ch_)


# ---------------------------------------------------------------- the sheet

PANEL = (420, 340)


def _fit(a, frame=PANEL):
    from PIL import Image
    sh_, in_ = frame
    k = min(sh_ / a.shape[1], in_ / a.shape[0])
    im = Image.fromarray(np.clip(np.round(a), 0, 255).astype(np.uint8))
    im = im.resize((max(1, int(a.shape[1] * k)), max(1, int(a.shape[0] * k))), Image.LANCZOS)
    field = Image.new('RGB', (sh_, in_), (128, 128, 128))
    field.paste(im, (0, 0))
    return field, k


def _sheet(measures, path):
    from PIL import ImageDraw
    panels, signatures = [], []
    for m_ in measures:
        a = m_.arrays
        kar, k = _fit(a['picture'])
        panels.append(np.asarray(kar, np.float64))
        signatures.append(f'{m_.what}: the picture')
        shadow, _ = _fit(a['picture'] * 0.35 + 80)
        d_ = ImageDraw.Draw(shadow)
        θ, with_, step = a['direction'], a['order_'], a['step']
        r_ = max(1, math.ceil(max(θ.shape) / 32))                        # not denser than 32 dashes along the long side
        for i in range(0, θ.shape[0], r_):
            for j in range(0, θ.shape[1], r_):
                cx, cy = (step // 2 + j * step) * k, (step // 2 + i * step) * k
                r = 0.5 * r_ * step * k * (0.3 + 0.7 * min(1.0, float(with_[i, j]) / 0.6))
                dx, dy = r * math.cos(math.radians(θ[i, j])), r * math.sin(math.radians(θ[i, j]))
                d_.line([(cx - dx, cy - dy), (cx + dx, cy + dy)], fill=(255, 230, 120), width=1)
        panels.append(np.asarray(shadow, np.float64))
        signatures.append(f'{m_.what}: the directions (the length — the order)')
        k_ = np.zeros(a['hard'].shape + (3,))
        k_[a['soft']] = (40, 70, 115)                              # the edges are muted: the chords are on top
        k_[a['hard']] = (115, 115, 115)
        kr, _ = _fit(k_)
        d_ = ImageDraw.Draw(kr)
        lo, hi = WIDTH_STROKE
        for w, x0, y0, x1, y1 in a.get('chords', ()):              # the chords of the width of a pass: yellow narrow — magenta wide
            t = min(1.0, math.log(w / lo) / math.log(hi / lo))
            d_.line([(x0 * k, y0 * k), (x1 * k, y1 * k)], fill=(255, int(230 * (1 - t)), int(255 * t)), width=1)
        panels.append(np.asarray(kr, np.float64))
        signatures.append(f'{m_.what}: the edges (lighter — hard ones), the chords of a pass')
        r_ = a['analysis']
        S = np.r_[0, np.where(r_['strokes'], np.arange(len(r_['strokes'])) + 1, 0)][r_['marks']]   # without the fields; the small levels
                                                                # of a big snapshot — only in the tiles
        b_ = np.zeros(S.shape, bool)
        b_[1:] |= S[1:] != S[:-1]
        b_[:, 1:] |= S[:, 1:] != S[:, :-1]
        k_ = np.array(r_['picture'], np.uint8)
        k_[b_] = (255, 0, 255)
        panels.append(np.asarray(_fit(k_)[0], np.float64))
        signatures.append(f'{m_.what}: the passes by the analysis')
    return eye._sheet(panels, signatures, path)
