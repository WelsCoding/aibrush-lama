"""Eyes: a look at the canvas in sRGB 8 bit, the colour in OKLab and the lightness L of the grey scale 0–255, the
difference with a target, the measures.

The canvas is only read: the pixels, the seeds and the journal do not change. All the numbers of lightness — L: the
lightness of OKLab expressed by the grey scale of sRGB 0–255 (the grey (v, v, v) has L = v). The colours at the input and
the output — sRGB 0–255; the canvas — `c.picture` (linear light) turned into sRGB. The target (the sample) it is compared
with — one of: a picture (a path to a PNG/JPG or an array (H, W, 3) sRGB 0–255 in the coordinates of the canvas), a canvas
(a `Canvas` or a path to an `.npz` of `save`), a function of the colour `f(x, y)` — x, y the arrays of the coordinates of
the canvas, the answer (…, 3) sRGB 0–255.
"""
import math
import os

import numpy as np

from .paint import from_linear

# OKLab (B. Ottosson, 2020): linear sRGB -> LMS -> cube root -> Lab
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])
_M1i, _M2i = np.linalg.inv(_M1), np.linalg.inv(_M2)
GREY_OUTSIDE = 128                       # the view: a place nearby where there is no sample


def _lin(c):
    c = np.asarray(c, np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _srgb(l):
    l = np.clip(np.asarray(l, np.float64), 0.0, 1.0)
    return 255.0 * np.where(l <= 0.0031308, 12.92 * l, 1.055 * l ** (1 / 2.4) - 0.055)


def oklab(rgb):
    """sRGB 0–255 (…, 3) -> OKLab (…, 3): L 0–1, a, b."""
    return np.cbrt(_lin(rgb) @ _M1.T) @ _M2.T


def from_oklab(lab):
    """OKLab (…, 3) -> sRGB 0–255 (…, 3), float, clipped into 0–255."""
    return _srgb((np.asarray(lab, np.float64) @ _M2i.T) ** 3 @ _M1i.T)


def _L(lab_L):
    """L of OKLab (0–1) -> L of the grey scale 0–255."""
    return _srgb(np.asarray(lab_L, np.float64) ** 3)


def _from_L(L):
    """L of the grey scale 0–255 -> L of OKLab 0–1."""
    return np.cbrt(_lin(L))


def lightness(rgb):
    """L of the grey scale: the lightness of OKLab of a colour sRGB 0–255 (…, 3), expressed by the grey sRGB 0–255
    (the grey (v, v, v) — L = v)."""
    return _L(oklab(rgb)[..., 0])


def color(L, C, h):
    """The colour out of L of the grey scale 0–255, the chroma C of OKLab and the tone h (degrees, 0 — towards red, 90 —
    towards yellow) -> sRGB. Numbers — a tuple (r, g, b) of integers 0–255 (good for `stroke`); arrays — float (…, 3).
    `color(246, 0.034, 72)` — (255, 243, 222), #fff3de. Outside the gamut of sRGB — clipped into 0–255. The inverse —
    `lch`."""
    scalar = all(np.ndim(v) == 0 for v in (L, C, h))
    L, C, h = (np.asarray(v, np.float64) for v in (L, C, h))
    lab = np.stack(np.broadcast_arrays(_from_L(L), C * np.cos(np.radians(h)), C * np.sin(np.radians(h))), -1)
    rgb = from_oklab(lab)
    return tuple(int(v) for v in np.round(rgb)) if scalar else rgb


def lch(rgb):
    """sRGB 0–255 -> (L, C, h): L of the grey scale 0–255, the chroma of OKLab, the tone in degrees 0–360. The inverse of
    `color`. For an array (…, 3) — three arrays."""
    lab = oklab(rgb)
    L, C = lightness(rgb), np.hypot(lab[..., 1], lab[..., 2])
    h = np.where(C < 1e-6, 0.0, np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0)
    if np.ndim(L) == 0:
        return round(float(L), 2), round(float(C), 4), round(float(h), 1)
    return L, C, h


def hex_(rgb):
    """sRGB 0–255 -> '#rrggbb'."""
    return '#%02x%02x%02x' % tuple(int(v) for v in np.clip(np.round(np.asarray(rgb, np.float64)), 0, 255))


def difference_colors(a, b):
    """The difference of two colours sRGB 0–255 (or of arrays): dL = L(a) − L(b) in the grey scale; da, db — in the plane
    a, b of OKLab; dab — the length (da, db). Numbers — the dict {'dL', 'da', 'db', 'dab'}."""
    la, lb = oklab(a), oklab(b)
    dL = lightness(a) - lightness(b)
    da, db = la[..., 1] - lb[..., 1], la[..., 2] - lb[..., 2]
    if np.ndim(dL) == 0:
        return {'dL': round(float(dL), 2), 'da': round(float(da), 4), 'db': round(float(db), 4),
                'dab': round(float(np.hypot(da, db)), 4)}
    return {'dL': dL, 'da': da, 'db': db, 'dab': np.hypot(da, db)}


# ---------------------------------------------------------------- the canvas and the target in sRGB

def _frame(h_, region):
    """A region (x0, y0, x1, y1) or None -> the frame in the coordinates of the canvas, clipped by the canvas."""
    gy, gx = h_._region(region)
    if gy.stop <= gy.start or gx.stop <= gx.start:
        raise ValueError(f'eye: the region {region} is past the canvas ({h_.x0}, {h_.y0}, {h_.x0 + h_.width}, {h_.y0 + h_.height})')
    return h_.x0 + gx.start, h_.y0 + gy.start, h_.x0 + gx.stop, h_.y0 + gy.stop


def _kind(h_, frame, light, force=None, surface=None):
    """The canvas in the frame -> sRGB 0–255 float64 (not rounded). surface — G-2, the output key of `Canvas.picture`."""
    if surface is None:
        return np.clip(from_linear(h_.picture(light=light, force=force, region=frame)) * 255.0, 0.0, 255.0)
    return np.clip(from_linear(h_.picture(light=light, force=force, region=frame, surface=surface)) * 255.0, 0.0, 255.0)


_CACHE = {}


def _load(path):
    """A picture (sRGB 0–255 float) or a canvas by a path; the last two — in memory while the file is unchanged."""
    path = os.path.expanduser(str(path))
    key = (os.path.abspath(path), os.path.getmtime(path))
    if key not in _CACHE:
        if path.endswith('.npz'):
            from .canvas import Canvas
            what = Canvas.load(path, cores=1)
        else:
            from PIL import Image
            with Image.open(path) as im:
                what = np.asarray(im.convert('RGB'), np.float64)
        while len(_CACHE) >= 2:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = what
    return _CACHE[key]


def _target(target, frame, light, force=None, outside=None):
    """The target at the frame of the canvas -> sRGB 0–255 float64 (H, W, 3). outside=None — the target is smaller than
    the frame: a ValueError; outside=a number — the missing part by this grey."""
    from .canvas import Canvas
    x0, y0, x1, y1 = frame
    if isinstance(target, (str, os.PathLike)):
        target = _load(target)
    if isinstance(target, Canvas):
        gy, gx = target._region(frame)
        if gy.stop - gy.start == y1 - y0 and gx.stop - gx.start == x1 - x0:
            return _kind(target, frame, light, force)
        a = None
        if gy.stop > gy.start and gx.stop > gx.start:
            a = _kind(target, (target.x0 + gx.start, target.y0 + gy.start, target.x0 + gx.stop, target.y0 + gy.stop), light, force)
        shift_legend = (target.x0 + gx.start - x0, target.y0 + gy.start - y0)
        return _add(a, shift_legend, frame, outside, 'canvas-target')
    if callable(target):
        yy, xx = np.mgrid[y0:y1, x0:x1]
        a = np.asarray(target(xx.astype(np.float64), yy.astype(np.float64)), np.float64)
        if a.shape != (y1 - y0, x1 - x0, 3):
            raise ValueError(f'eye: the function of the target returned {a.shape}, (H, W, 3) is needed = '
                             f'{(y1 - y0, x1 - x0, 3)}: f(x, y) gets the arrays of the coordinates of the canvas and '
                             'answers sRGB 0–255 at every point')
        return a
    a = np.asarray(target)
    if a.ndim != 3 or a.shape[2] < 3:
        raise ValueError(f'eye: the target — a picture (H, W, 3) sRGB 0–255, a canvas, a path or a function f(x, y); given {type(target).__name__} {a.shape}')
    a = a[..., :3].astype(np.float64)
    if a.shape[0] >= y1 and a.shape[1] >= x1:
        return a[y0:y1, x0:x1]
    piece = a[y0:min(y1, a.shape[0]), x0:min(x1, a.shape[1])] if y0 < a.shape[0] and x0 < a.shape[1] else None
    return _add(piece, (0, 0), frame, outside, f'picture-target {a.shape[1]}×{a.shape[0]}')


def _add(a, shift_legend, frame, outside, what):
    x0, y0, x1, y1 = frame
    if outside is None:
        raise ValueError(f'eye: {what} does not cover the region {frame}: measure only where the target is')
    p_ = np.full((y1 - y0, x1 - x0, 3), float(outside))
    if a is not None:
        p_[shift_legend[1]:shift_legend[1] + a.shape[0], shift_legend[0]:shift_legend[0] + a.shape[1]] = a
    return p_


def _to_8(a):
    return (np.clip(a, 0, 255) + 0.5).astype(np.uint8)


def _scale(a8, scale):
    if scale == 1:
        return a8
    from PIL import Image
    im = Image.fromarray(a8)
    size = (max(1, int(im.width * scale)), max(1, int(im.height * scale)))
    whole = scale > 1 and float(scale).is_integer()
    return np.asarray(im.resize(size, Image.NEAREST if whole else Image.LANCZOS))


# ---------------------------------------------------------------- B-1 the view

def view(h_, region=None, scale=1.0, light=True, force=None, nearby=None, path=None, without=None, until=None,
           surface=None):
    """The canvas through the eyes: sRGB 8 bit (uint8 (H, W, 3)) of the region (x0, y0, x1, y1), enlarged `scale` times
    (an integer above 1 — every pixel as a square, without smoothing; otherwise Lanczos). light, force — as at
    `picture`. nearby — a sample (a target of any kind, see the module) or a list of them: the same place at the same
    scale stands to the right of the canvas in one row; where there is no sample — grey 128. path — write a PNG 8 bit
    (Pillow is needed). without — a layer or a list of layers that are not seen; until — only the layers below this one
    are seen (B-5): the canvas as without them, `c.layers` does not change (`without_layers`). surface — G-2, the output
    key: 'matte', 'semi_matte', 'varnish' (None — the default: a weak narrow glare without a haze; the sample of `nearby`
    — always with the default). The answer — an array of the row."""
    h_ = without_layers(h_, without, until)
    frame = _frame(h_, region)
    parts = [_kind(h_, frame, light, force, surface)]
    for resp_ in ([] if nearby is None else nearby if isinstance(nearby, (list, tuple)) else [nearby]):
        parts.append(_target(resp_, frame, light, force, outside=GREY_OUTSIDE))
    row = _scale(_to_8(np.concatenate(parts, 1)), scale)
    if path is not None:
        from PIL import Image
        Image.fromarray(row).save(os.path.expanduser(str(path)))
    return row


# ---------------------------------------------------------------- B-2 the mean colour

def mean(h_, region=None, light=False):
    """The mean colour of a region of the canvas: L — the mean L of the grey scale over the pixels, a, b — the means of
    OKLab, out of them C, h and rgb. light=False — the tone of the paint without the light of the relief (so the measures
    are taken). The answer — {'L', 'C', 'h', 'rgb', 'hex'}."""
    a = _kind(h_, _frame(h_, region), light)
    lab = oklab(a)
    L = float(_L(lab[..., 0]).mean())
    ma, mb = float(lab[..., 1].mean()), float(lab[..., 2].mean())
    C = math.hypot(ma, mb)
    h = math.degrees(math.atan2(mb, ma)) % 360.0 if C >= 1e-6 else 0.0
    rgb = color(L, C, h)
    return {'L': round(L, 2), 'C': round(C, 4), 'h': round(h, 1), 'rgb': rgb, 'hex': hex_(rgb)}


def transition(h_, region, axis='x', step=8, light=False):
    """U-1: the fall of the tone across a seam. The profile of L — the mean L of the grey scale over the pixels across the
    axis (`axis='x'` — by the columns of the region, the profile from left to right; `'y'` — by the rows, from top
    downwards). The ends — the median L of the first and the last tenth of the profile (not less than 8 px). The
    transition of 10–90 % — from the last place before the middle of the fall where the tone is still closer than 10 % to
    the start, to the first place after the middle where it is further than 90 %; the middle — the place where the tone
    is closest to a half. The grade — the largest difference of L over `step` px along the profile and its place.
    light=False — the tone of the paint without the light of the relief. The answer — a dict: 'L_from', 'L_to',
    'from_10', 'to_90' (px of the canvas along the axis), 'width' (px), 'grade' (L), 'where' (px of the canvas),
    'profile' (numpy, L along the axis)."""
    x0, y0, x1, y1 = _frame(h_, region)
    if axis not in ('x', 'y'):
        raise ValueError("transition: the axis — 'x' or 'y'")
    L = lightness(_kind(h_, (x0, y0, x1, y1), light)).mean(axis=0 if axis == 'x' else 1)
    n, start_idx = len(L), x0 if axis == 'x' else y0
    step = int(step)
    if n < max(2 * step, 16):
        raise ValueError(f'transition: the profile of {n} px — too little for the step {step}')
    k_ = max(8, n // 10)
    but_, b_ = float(np.median(L[:k_])), float(np.median(L[-k_:]))
    t = (L - but_) / (b_ - but_) if abs(b_ - but_) > 1e-9 else np.zeros(n)
    with_ = int(np.argmin(np.abs(t - 0.5)))
    until = np.nonzero(t[:with_ + 1] < 0.1)[0]
    after = np.nonzero(t[with_:] > 0.9)[0]
    i10 = int(until[-1]) + 1 if len(until) else 0
    i90 = with_ + int(after[0]) if len(after) else n - 1
    d = np.abs(L[step:] - L[:-step])
    i = int(np.argmax(d))
    return {'L_from': round(but_, 2), 'L_to': round(b_, 2), 'from_10': start_idx + i10, 'to_90': start_idx + i90, 'width': i90 - i10,
            'grade': round(float(d[i]), 2), 'where': start_idx + i + step // 2, 'profile': L}


# ---------------------------------------------------------------- B-6 the difference

class Difference:
    """The answer of `c.difference`: `map_` — dL = L of the canvas − L of the target (float32 (H, W)), `map_ab` — the
    length of the difference in the plane a, b; `summary` — a dict of numbers; `region`. The print — the summary."""

    def __init__(self, map_, map_ab, summary, region):
        self.map_, self.map_ab, self.summary, self.region = map_, map_ab, summary, region

    def __getitem__(self, key):
        return self.summary[key]

    def __repr__(self):
        return f'Difference({self.summary})'


def _sum_windows(d, w, s):
    """The means of d in the squares w×w at the step s (the left top — 0, s, 2s … while the window is inside): (the means
    (n, m), y0, x0)."""
    c = np.zeros((d.shape[0] + 1, d.shape[1] + 1))
    c[1:, 1:] = d.cumsum(0).cumsum(1)
    ys, xs = np.arange(0, d.shape[0] - w + 1, s), np.arange(0, d.shape[1] - w + 1, s)
    if not len(ys) or not len(xs):
        return np.zeros((0, 0)), ys, xs
    Y, X = np.meshgrid(ys, xs, indexing='ij')
    return (c[Y + w, X + w] - c[Y, X + w] - c[Y + w, X] + c[Y, X]) / (w * w), ys, xs


def _dl(h_, target, region, light):
    frame = _frame(h_, region)
    l_, c_ = _kind(h_, frame, light), _target(target, frame, light)
    return l_, c_, frame


def difference(h_, target, region=None, light=False, window=None, worst=5, path=None, palette_scale=10.0):
    """The canvas against the target in a region: the map dL = L of the canvas − L of the target and the summary — the
    mean, the σ, the min, the max of dL, the mean dab (the length of the difference in the plane a, b of OKLab) and the
    worst windows: squares with the side `window` px (without it — the long side of the region / 8) at the step of half a
    window, the largest by |the mean dL|, not overlapping each other — [(x0, y0, x1, y1, dL)] in the coordinates of the
    canvas. light=False — the tone of the paint without the light of the relief. path — a PNG 8 bit of the map: grey 128
    — dL 0, lighter — the canvas is lighter than the target, ±`palette_scale` L — white and black."""
    l_, c_, frame = _dl(h_, target, region, light)
    ol, score = oklab(l_), oklab(c_)
    d = _L(ol[..., 0]) - _L(score[..., 0])
    dab = np.hypot(ol[..., 1] - score[..., 1], ol[..., 2] - score[..., 2])
    x0, y0, x1, y1 = frame
    w = int(window) if window else max(2, int(round(max(d.shape) / 8)))
    w = min(w, *d.shape)
    s = max(1, w // 2)
    avg, ys, xs = _sum_windows(d, w, s)
    hud, taken = [], []
    for k in np.argsort(-np.abs(avg), axis=None):
        i, j = np.unravel_index(k, avg.shape)
        r = (x0 + int(xs[j]), y0 + int(ys[i]), x0 + int(xs[j]) + w, y0 + int(ys[i]) + w)
        if any(r[0] < q[2] and q[0] < r[2] and r[1] < q[3] and q[1] < r[3] for q in taken):
            continue
        taken.append(r)
        hud.append(r + (round(float(avg[i, j]), 2),))
        if len(hud) >= worst:
            break
    summary = {'mean': round(float(d.mean()), 2), 'sigma': round(float(d.std()), 2), 'min': round(float(d.min()), 2),
              'max_': round(float(d.max()), 2), 'dab': round(float(dab.mean()), 4), 'window': w, 'worst': hud}
    if path is not None:
        from PIL import Image
        Image.fromarray(_to_8(128.0 + d * (127.0 / palette_scale))).save(os.path.expanduser(str(path)))
    return Difference(d.astype(np.float32), dab.astype(np.float32), summary, frame)


# ---------------------------------------------------------------- B-7 the measures

def windows(h_, target, width, n=3, region=None, tolerance=2.0, light=False):
    """The measure 'a window of N widths'. The brief L4: 'A window of 3 widths' (`jab.window`): a square with the side of
    three widths of the track of the brush the place was painted with (a brush of 100 px — a window of 300 px) walks over
    the sheet at the step of half a window; the mean L of the sheet in every window — a profile of ± 2 L. It catches a
    skew of the tone and not a ripple.
    Here: d = L of the canvas − L of the target over the pixels of the region; a square with the side of n·width px (an
    integer), the step — half of the side (an integer), from the left top of the region while the window is inside; in
    every window — the mean d. The answer — {'min', 'max_', 'in_tolerance' (the share of the windows with |the mean| ≤
    the tolerance), 'windows', 'window' (the side), 'worst' (x0, y0, x1, y1, dL), 'word'}. A window bigger than the short
    side of the region is squeezed to it; 'word' says so (otherwise None)."""
    l_, c_, frame = _dl(h_, target, region, light)
    d = lightness(l_) - lightness(c_)
    w = int(n * width)
    if w < 1:
        raise ValueError(f'windows: the window of {w} px — n·the width from 1 px')
    word = None
    if w > min(d.shape):
        word = f'the window of {w} px is bigger than the region {d.shape[1]}×{d.shape[0]} px — squeezed to {min(d.shape)} px'
        w = min(d.shape)
    s = max(1, w // 2)
    avg, ys, xs = _sum_windows(d, w, s)
    i, j = np.unravel_index(int(np.argmax(np.abs(avg))), avg.shape)
    x0, y0 = frame[0], frame[1]
    return {'word': word, 'min': round(float(avg.min()), 1), 'max_': round(float(avg.max()), 1),
            'in_tolerance': round(float(np.mean(np.abs(avg) <= tolerance)), 2), 'windows': int(avg.size), 'window': w,
            'worst': (x0 + int(xs[j]), y0 + int(ys[i]), x0 + int(xs[j]) + w, y0 + int(ys[i]) + w, round(float(avg[i, j]), 1))}


def _reduce(a, n):
    k = int(np.ceil(max(a.shape[:2]) / n))
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h, :w].reshape(h // k, k, w // k, k, *a.shape[2:]).mean((1, 3)), k


def grey(h_, target, n=200, region=None, light=False):
    """The measure 'the grey N'. The brief L4: 'The grey 200' (`jab.grey`): the sheet and the profile — in L, reduced by
    averaging so that the long side is 200 px (a cell of ~12 px, about a jab of a narrow brush); the σ of the
    difference — not above the number of the row. It catches a ripple and the spots the size of a jab.
    Here: d = L of the canvas − L of the target over the pixels of the region; the cell k = ⌈the long side of the region
    / n⌉ px, the region without a remainder up to a multiple of k; the mean d in every cell; the σ of these means. The
    answer — {'sigma', 'cell' (k), 'size' (H, W) of the reduced one}."""
    l_, c_, frame = _dl(h_, target, region, light)
    m_, k = _reduce(lightness(l_) - lightness(c_), n)
    return {'sigma': round(float(m_.std()), 2), 'cell': k, 'size': m_.shape}


def darker(h_, region, background, light=False, until=None):
    """The measure 'the object is darker than the background by X'. The brief L4: the wall is darker than the vault above
    it (`forest.wall.darker`) — the visible wall against the vault above it.
    Here: X = the mean L of the background − the mean L of the region of the canvas (above zero — the region is darker).
    The background — a rectangle (x0, y0, x1, y1) of this same canvas or a target (a picture, a canvas, a function
    f(x, y)) at the same region. `until` (U-2) — a layer: the background rectangle is measured on the canvas only with
    the layers below it (as `view(until=…)`: the upper layer — a halo, a veil — does not go into the L of the background);
    the region — over the whole canvas. With a target background `until` — a ValueError. The answer — {'darker', 'L',
    'L_background'}."""
    frame = _frame(h_, region)
    L = float(lightness(_kind(h_, frame, light)).mean())
    if isinstance(background, (tuple, list)) and len(background) == 4 and all(np.ndim(v) == 0 for v in background):
        hf = without_layers(h_, None, until)
        Lf = float(lightness(_kind(hf, _frame(hf, background), light)).mean())
    else:
        if until is not None:
            raise ValueError('darker: until — only with a background rectangle of the canvas (a target does not know the layers of a canvas)')
        Lf = float(lightness(_target(background, frame, light)).mean())
    return {'darker': round(Lf - L, 1), 'L': round(L, 2), 'L_background': round(Lf, 2)}


def _blur(a, r):
    """The mean over a square (2r+1)² by sums; past the edge — the extreme value."""
    for axis in (0, 1):
        c = np.cumsum(np.pad(a, [(r + 1, r) if i == axis else (0, 0) for i in (0, 1)], mode='edge'), axis)
        a = (np.take(c, range(2 * r + 1, c.shape[axis]), axis) - np.take(c, range(0, c.shape[axis] - 2 * r - 1), axis)) / (2 * r + 1)
    return a


def grooves(h_, region=None, width=12, light=True, force=None):
    """The measure 'the grooves, L'. The brief L4: `jab.grooves` — the hair inside a jab does not go into dL; not wider
    than 12 px.
    Here: L of the canvas with the light of the relief (the light, the force — as at `picture`) minus its mean in a square
    of (2·width + 1) px around the point — what is already within `width` px stays (the hair, the grooves), the tone of a
    jab and the profile go; the answer — {'sigma' (the σ of the rest), 'span' (the 95th minus the 5th percentile of the
    rest)} over the region. The number of the measure — the σ and not the span; the light of the relief is in it (without
    the light — `light=False`: on a flat of 100 px the σ is twice smaller)."""
    frame = _frame(h_, region)
    x0, y0, x1, y1 = frame
    r = int(width)
    field = (max(h_.x0, x0 - r), max(h_.y0, y0 - r), min(h_.x0 + h_.width, x1 + r), min(h_.y0 + h_.height, y1 + r))
    L = lightness(_kind(h_, field, light, force))
    resp_ = (L - _blur(L, r))[y0 - field[1]:y1 - field[1], x0 - field[0]:x1 - field[0]]
    p5, p95 = np.percentile(resp_, [5, 95])
    return {'sigma': round(float(resp_.std()), 2), 'span': round(float(p95 - p5), 1)}


# ---------------------------------------------------------------- B-5 without a layer, up to a layer

def without_layers(h_, without=None, until=None):
    """The canvas for the eyes without the layers `without` (a name or a list of names) and only with the layers below
    the layer `until` (`until` itself does not go in) — a copy of the fields of the canvas, the layers — the same
    objects, read only: `c.layers`, the journal, the pixels do not change. Without `without` and `until` — the canvas
    itself. No such layer — a KeyError with the list of the layers."""
    if without is None and until is None:
        return h_
    h_.compute()
    names = list(h_.layers)
    without = [] if without is None else [without] if isinstance(without, str) else list(without)
    for and_ in without + ([] if until is None else [until]):
        if and_ not in names:
            raise KeyError(f'eye: there is no layer {and_!r} (the layers from bottom to top: {names})')
    leave = names[:names.index(until)] if until is not None else names
    from .canvas import Canvas
    in_ = object.__new__(Canvas)
    in_.__dict__.update(h_.__dict__)
    in_.__dict__.update(_layers={and_: h_.layers[and_] for and_ in leave if and_ not in without}, _cores=None, _core_count=1, journal=None, _snapshots=[],
                     _hints=None)
    return in_


# ---------------------------------------------------------------- K-6 the views of a canvas

from .numbers import _SHADOW

MM_ON_H = _SHADOW[0] / 8.0        # mm of paint in a unit of the thickness h: 3.2 px of height per h at 8 px/mm (`numbers._SHADOW`) — 0.4 mm
WARM_H = 60.0                  # warm-cold: the axis of the tone of OKLab towards the orange (60°); the cold — towards the blue (240°)
KINDS = ('squint_kind', 'tone', 'chroma', 'warm', 'edges', 'thickness', 'wetness', 'directions', 'sizes')
_LIN8 = _lin(np.arange(256)).astype(np.float32)
_FONTS = ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/TTF/DejaVuSans.ttf',
           '/usr/share/fonts/dejavu/DejaVuSans.ttf', '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
           '/Library/Fonts/Arial Unicode.ttf', 'C:/Windows/Fonts/arial.ttf')


class Views:
    """The answer of `c.views`: `sheet` — uint8 (H, W, 3) of the sheet of the views; `arrays` — a dict of arrays by the
    cells (`cell` px of the canvas per cell, the cell (i, j) — x from x0 + j·cell, y from y0 + i·cell); `summary` — the
    numbers; `region`. `c['tone']` — an array. The print — the summary."""

    def __init__(self, sheet, arrays, summary, region, cell):
        self.sheet, self.arrays, self.summary, self.region, self.cell = sheet, arrays, summary, region, cell

    def __getitem__(self, key):
        return self.arrays[key]

    def __repr__(self):
        return f'Views({self.summary})'


def _cells(a, k):
    """The means of a (H, W[, …]) in the cells k×k; the rest of the edge (less than k) is dropped."""
    if k == 1:
        return a.astype(np.float32)
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h, :w].reshape(h // k, k, w // k, k, *a.shape[2:]).mean((1, 3), dtype=np.float32)


_JOURNALS = {}


def _strokes_journal(path):
    """The passes of the journal: [(the number of the row, the layer, the width px, the points (n, 2))] — by the journal
    as it is; the passes of a layer removed by the row "layer_drop" drop out. It remembers the last journal while the file
    is unchanged."""
    import io
    if isinstance(path, (bytes, bytearray)):             # M-10 (a): the journal before the saving — by bytes
        import hashlib
        key = ('bytes_', hashlib.sha1(path).hexdigest())
        open_seam = lambda: io.StringIO(bytes(path).decode('utf-8'))
    else:
        path = os.path.expanduser(os.fspath(path))
        key = (os.path.abspath(path), os.path.getmtime(path), os.path.getsize(path))
        open_seam = lambda: open(path, encoding='utf-8')
    if key in _JOURNALS:
        return _JOURNALS[key]
    import json
    brushes, strokes, px_mm = {}, [], None
    with open_seam() as f:
        for number, s in enumerate(f, 1):
            s = s.strip()
            if not s or s.startswith('#'):
                continue
            z_ = json.loads(s)
            if 'canvas' in z_:
                px_mm = z_.get('px_per_mm')
            if 'def' in z_ and isinstance(z_.get('brush'), str):
                d_ = z_['def']
                brushes[z_['brush']] = (d_['width_mm'] * px_mm) if d_.get('width_mm') and px_mm else d_.get('width')
            if 'layer_drop' in z_:
                strokes = [m_ for m_ in strokes if m_[1] != z_['layer_drop']]
            wet_rows = z_.get('ctrl', z_.get('points', z_.get('core')))
            if wet_rows is None or 'tool' in z_:
                continue
            t_ = np.asarray([p[:2] for p in wet_rows], np.float64).reshape(-1, 2)
            sh_ = z_.get('size', brushes.get(z_.get('brush')))
            strokes.append((number, z_.get('layer', 'base'), float(sh_ or 1.0), t_))
    _JOURNALS.clear()
    _JOURNALS[key] = strokes
    return strokes


def _thin_out(t_, step):
    """The points of the path between which there is not less than `step` px (the first and the last — always)."""
    if len(t_) <= 2:
        return t_
    d = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(t_, axis=0).T))])
    i = np.unique(np.searchsorted(d, np.arange(0.0, d[-1], step)))
    return t_[np.unique(np.concatenate([i, [len(t_) - 1]]))]


def _strokes(strokes, layers, frame, k, n, coverage, threshold=0.3):
    """The passes on a grid of cells. In a cell — the upper pass of the uppermost layer whose paint covers the cell by
    not less than `threshold` (`coverage` — {layer: the share of the cell}); in a layer the upper one — the later by the
    journal. A cell where the passes went but there is no paint at any of them (a thin haze, a dry pass) takes the upper
    pass with the largest coverage. The answer — (the direction ° 0–180 (0 — along x, 90 — along y downwards; NaN — there
    is no pass), the width px, the length px, the number of the row of the journal (0 — none)) — arrays (n_y, n_x), and
    how many passes touched the region."""
    from PIL import Image, ImageDraw
    ny, nx = n
    x0, y0, x1, y1 = frame
    along_layer = {with_: [] for with_ in layers}
    for m_ in strokes:
        if m_[1] not in along_layer:
            continue
        t_ = m_[3]
        r = m_[2] / 2 + 1
        if t_[:, 0].max() + r < x0 or t_[:, 0].min() - r > x1 or t_[:, 1].max() + r < y0 or t_[:, 1].min() - r > y1:
            continue
        along_layer[m_[1]].append(m_)
    angles, widths, lengths, indexes = [np.nan], [np.nan], [np.nan], [0]
    go = np.zeros((ny, nx), np.int64)
    best_known = np.full((ny, nx), -1.0, np.float32)       # the coverage of the layer that gave the pass to the cell; 2 — the layer covers
    for layer in reversed(layers):
        if not along_layer[layer]:
            continue
        im = Image.new('I', (nx, ny), 0)
        d_ = ImageDraw.Draw(im)
        for number, _, sh_, t_ in along_layer[layer]:
            t_ = _thin_out(t_, max(2.0 * k, sh_ / 4))
            len_ = float(np.hypot(*np.diff(t_, axis=0).T).sum()) if len(t_) > 1 else 0.0
            p = (t_ - (x0, y0)) / k
            w = max(1, int(round(sh_ / k)))
            if len(t_) == 1 or len_ < 1e-6:
                angles.append(np.nan); widths.append(sh_); lengths.append(len_); indexes.append(number)
                c = p[0]
                d_.ellipse((c[0] - w / 2, c[1] - w / 2, c[0] + w / 2, c[1] + w / 2), fill=len(angles) - 1)
                continue
            for a, b in zip(p[:-1], p[1:]):
                angles.append(float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0])) % 180.0))
                widths.append(sh_); lengths.append(len_); indexes.append(number)
                d_.line([tuple(a), tuple(b)], fill=len(angles) - 1, width=w)
        and_ = np.asarray(im)
        cov = np.where(coverage[layer] >= threshold, 2.0, coverage[layer])
        where = (and_ > 0) & (cov > best_known)
        go[where], best_known[where] = and_[where], cov[where]
    return (np.asarray(angles, np.float32)[go], np.asarray(widths, np.float32)[go], np.asarray(lengths, np.float32)[go],
            np.asarray(indexes, np.int64)[go], sum(len(v) for v in along_layer.values()))


def shift(a, d, axis):
    """a shifted by d cells along the axis (past the edge — the extreme value): the answer[i] = a[i + d]."""
    n = a.shape[axis]
    i = np.clip(np.arange(n) + d, 0, n - 1)
    return np.take(a, i, axis)


def _edges(L, threshold):
    """The edges by cells of L: the drop — |L(+2) − L(−2)| along the axis where it is larger; a hard one — more than 60 %
    of the drop falls on one step of a cell (the transition is already ~2 cells), a soft one — stretched."""
    best_mask, share = np.zeros_like(L), np.zeros_like(L)
    for axis in (0, 1):
        p_ = np.abs(shift(L, 2, axis) - shift(L, -2, axis))
        step = np.maximum.reduce([np.abs(shift(L, d + 1, axis) - shift(L, d, axis)) for d in (-2, -1, 0, 1)])
        q = np.where(p_ > 1e-6, step / np.maximum(p_, 1e-6), 0.0)
        where = p_ > best_mask
        best_mask, share = np.where(where, p_, best_mask), np.where(where, q, share)
    edge = best_mask >= threshold
    return best_mask.astype(np.float32), edge & (share > 0.6), edge & (share <= 0.6)


def _font(size):
    from PIL import ImageFont
    for p_ in _FONTS:
        if os.path.exists(p_):
            return ImageFont.truetype(p_, size)
    return ImageFont.load_default()


def _grey(a, lo, hi):
    v = np.clip((np.nan_to_num(a, nan=lo) - lo) / max(hi - lo, 1e-9), 0.0, 1.0) * 255.0
    return np.repeat(v[..., None], 3, -1)


def _sheet(panels, signatures, path):
    """Panels (H, W, 3) of one size — a grid by three in a row, a caption above each."""
    from PIL import Image, ImageDraw
    ny, nx = panels[0].shape[:2]
    shp = max(12, min(18, nx // 28))
    header, field = shp + 8, 6
    rows = (len(panels) + 2) // 3
    font = _font(shp)
    col = max([nx] + [int(math.ceil(font.getlength(t_))) + 4 for t_ in signatures])    # a caption does not run into its neighbour
    sheet = Image.new('RGB', (3 * col + 4 * field, rows * (ny + header + field) + field), (255, 255, 255))
    d_ = ImageDraw.Draw(sheet)
    for i, (p_, t_) in enumerate(zip(panels, signatures)):
        x, y = field + (i % 3) * (col + field), field + (i // 3) * (ny + header + field)
        d_.text((x + 2, y + 2), t_, fill=(0, 0, 0), font=font)
        sheet.paste(Image.fromarray(_to_8(p_)), (x, y + header))
    a = np.asarray(sheet)
    if path is not None:
        sheet.save(os.path.expanduser(str(path)))
    return a


def _ch_(v, n=1):
    return f'{v:.{n}f}'.replace('.', ',')


def legend_thickness(path, p16, max_mm, above, what):
    """M-10 (c): `<name>.legend.png` next to the map of the thickness `path` — the same map 8 bit with the same absolute
    scale (0 — black, `canvas.SCALE_THICKNESS_MM` and thicker — white, one for all the canvases; grey — the root of a
    share of the scale, so that a thin 0.05–0.2 mm is told apart) and under it a band of the scale with the captions in
    mm, the share of the place thicker than the scale and the largest thickness. The answer — the path of the legend."""
    from PIL import Image, ImageDraw
    from .canvas import SCALE_THICKNESS_MM
    in_, sh_ = p16.shape[:2]
    map_ = (np.sqrt(p16.astype(np.float64) / 65535.0) * 255.0 + 0.5).astype(np.uint8)   # the root: the thin one is told apart
    shp = max(12, min(22, sh_ // 40))
    font = _font(shp)
    field = 8
    share = above / max(1, in_ * sh_)
    t1 = f'the thickness, mm — {what}; one scale for all the canvases: 0 black, {_ch_(SCALE_THICKNESS_MM, 1)} and thicker white, grey — the root'
    t2 = f'the largest {_ch_(max_mm, 2)} mm; thicker than the scale — {_ch_(100 * share, 1)} % of the place'
    W = max(sh_, 420, int(math.ceil(max(font.getlength(t1), font.getlength(t2)))) + 2 * field)
    low_side = 3 * shp + 4 * field + 14
    sheet = Image.new('L', (W, in_ + low_side), 255)
    sheet.paste(Image.fromarray(map_), (0, 0))
    d_ = ImageDraw.Draw(sheet)
    x0, x1 = field, W - field
    y = in_ + field
    band = np.tile(np.linspace(0, 255, x1 - x0).astype(np.uint8), (14, 1))
    sheet.paste(Image.fromarray(band), (x0, y))
    d_.rectangle((x0 - 1, y - 1, x1, y + 14), outline=0)
    for mm in (0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.2, SCALE_THICKNESS_MM):     # grey — the root of a share of the scale
        x = x0 + (x1 - x0 - 1) * math.sqrt(mm / SCALE_THICKNESS_MM)
        d_.line((x, y + 14, x, y + 20), fill=0)
        t_ = _ch_(mm, 2 if mm < 0.1 and mm else 1)
        d_.text((min(max(x - font.getlength(t_) / 2, 0), x1 - font.getlength(t_)), y + 21), t_, fill=0, font=font)
    d_.text((x0, y + 24 + shp), t1, fill=0, font=font)
    d_.text((x0, y + 28 + 2 * shp), t2, fill=0, font=font)
    dest = os.path.splitext(os.fspath(path))[0] + '.legend.png'
    sheet.save(dest)
    return dest


def views(h_, region=None, journal=None, without=None, until=None, size=500, path=None, light=True, target=None):
    """K-6: the canvas in nine sections in one call — one sheet PNG (three in a row; the first row — the masses, the tone,
    the thickness: M-2) and the arrays by the cells. The cell k = ⌈the long side of the region / size⌉ px of the canvas;
    a section — the mean over a cell. The sections (the keys of `arrays`):
      'squint' — L blurred by ~1/60 of the long side (an eye squinted), 'masses' — the same in five steps of the tone 0–4
          (equal shares from the min to the max of the squint), on the sheet — in grey;
      'tone' — L of the grey scale 0–255; 'saturation' — the chroma C of OKLab; 'warmth' — the projection of a, b of
          OKLab on the axis of the tone 60° (> 0 — towards the orange, warm; < 0 — towards the blue, cold; on the sheet
          ±0.06 is the whole colour);
      'edges' — the drop of L over 4 cells (|L(+2) − L(−2)|, along the axis where it is larger), 'hard_', 'soft_' — bool:
          an edge — a drop ≥ 8 L; a hard one — more than 60 % of the drop per one step of a cell (the transition is already
          ~2 cells), otherwise soft (on the sheet the hard ones in white, the soft ones in blue);
      'thickness' — the relief of all the layers (`c.relief`, the light is counted by it), mm; 'layer_thickness' — {layer:
          the thickness of the layer, mm} (B-4; the unit h — `MM_ON_H` = 0.4 mm); 'wetness' — the largest wetness over the
          layers × the coverage, 0–1;
      'direction' — the angle of the pass of the upper stroke in a cell, ° 0–180 (0 — along x, 90 — along y downwards,
          45 — from the left top to the right bottom; NaN — there is no stroke), 'stroke_width', 'stroke_length' (px),
          'stroke' — the number of the row of the journal of the upper stroke (0 — none): by the journal of the canvas
          (`c.journal`) or `journal` — a path .jsonl; the path of a pass — the points of the row ("ctrl" / "points" /
          "core") of the polyline, the width — "size" or of the brush; the upper one — out of the uppermost layer whose
          paint covers the cell by 0.3 and more (a haze and a dry pass that hardly landed do not close the lower one), in
          a layer — the later by the journal. On the sheet
          the directions — dashes by cells of 12 px over the colour of the corner; the sizes — the lighter the wider.
    `target` — a sample (a target of any kind, see the module): a tenth panel is its squint in the same steps of the tone
    as at the canvas, the keys 'target_squint' (NaN outside the field of the target), 'target_masses' (−1 outside the
    field), 'has_target' (bool: the cell entirely in the field of the target); the squint of the target is blurred only
    over its own field, outside it on the sheet — a grey hatching 'no target'; in the summary 'squint - target' — the mean
    and the σ of the difference of the squints over the field of the target, L, 'has_target' — its share. A target past
    the region — a ValueError.
    The view of the canvas — `view` (the light, the force as at it); without, until — without layers and only below a
    layer (B-5), in the passes too. The canvas is only read. path — a PNG of the sheet. The answer — `Views`: `sheet`,
    `arrays`, `summary` (the cell, the passes, the masses — the shares of the steps, L p5/p50/p95, the mean C, the shares
    of the warm and the cold, the shares of the hard and the soft edges, the thickness mm mean/max, the share of the wet
    > 0.5, the directions — the shares of four sectors)."""
    from PIL import Image, ImageDraw
    if journal is None:
        reading = getattr(h_, '_journal_for_reading', None)    # M-10 (a): also a journal taken out of an .npz for reading
        journal = None if reading is None else reading()
    h_ = without_layers(h_, without, until)
    frame = _frame(h_, region)
    x0, y0, x1, y1 = frame
    k = max(1, int(math.ceil(max(x1 - x0, y1 - y0) / max(1, int(size)))))
    kind = view(h_, frame, light=light)
    lin = _cells(_LIN8[kind], k)
    ny, nx = lin.shape[:2]
    if ny < 5 or nx < 5:
        raise ValueError(f'views: the region {frame} at the cell {k} px — {nx}×{ny} cells, 5×5 and more is needed: a bigger size')
    ramka_s = (x0, y0, x0 + nx * k, y0 + ny * k)
    lab = oklab(_srgb(lin))
    L = _L(lab[..., 0]).astype(np.float32)
    C = np.hypot(lab[..., 1], lab[..., 2]).astype(np.float32)
    t_ = (lab[..., 1] * math.cos(math.radians(WARM_H)) + lab[..., 2] * math.sin(math.radians(WARM_H))).astype(np.float32)
    r = max(1, int(round(max(nx, ny) / 120)))

    def squint(L):
        for _ in range(3):
            L = _blur(L, r)
        return L.astype(np.float32)

    squint_kind = squint(L)
    lo, hi = float(squint_kind.min()), float(squint_kind.max())
    grade_count = lambda p_: np.clip(np.floor((p_ - lo) / max(hi - lo, 1e-6) * 5), 0, 4).astype(np.int8)
    masses = grade_count(squint_kind)
    tone_drop, hard, soft = _edges(L, 8.0)
    gy, gx = h_._region(ramka_s)
    thickness = _cells(h_.relief(gy.start, gy.stop, gx.start, gx.stop), k) * MM_ON_H
    along_layers, wet_amount, covers = {}, np.zeros((ny, nx), np.float32), {}
    for name, with_ in h_.layers.items():
        along_layers[name] = _cells(np.asarray(with_.thickness[gy, gx]), k) * MM_ON_H
        p_ = np.asarray(with_.coverage[gy, gx])
        covers[name] = _cells(p_, k)
        wet_amount = np.maximum(wet_amount, _cells(np.asarray(with_.wetness[gy, gx]) * p_, k))
    stroke_count = 0
    if journal is not None:
        angle, width, length, number, stroke_count = _strokes(_strokes_journal(journal), list(h_.layers), ramka_s, k, (ny, nx), covers)
    else:
        angle, width, length = (np.full((ny, nx), np.nan, np.float32) for _ in range(3))
        number = np.zeros((ny, nx), np.int64)
    arrays = {'squint_kind': squint_kind, 'masses': masses, 'tone': L, 'chroma': C, 'warm': t_, 'edges': tone_drop,
               'hard': hard, 'soft': soft, 'thickness': thickness, 'layer_thickness': along_layers, 'wetness': wet_amount,
               'direction': angle, 'stroke_width': width, 'stroke_length': length, 'stroke': number}
    # ---- the panels
    p_mass = np.repeat((40.0 + masses * 47.5)[..., None], 3, -1)
    p_ton = _grey(L, 0, 255)
    cmax = max(0.02, float(np.percentile(C, 99)))
    p_nas = _grey(C, 0, cmax)
    tn = np.clip(t_ / 0.06, -1, 1)[..., None]
    p_tep = 128.0 + np.where(tn > 0, tn * (np.array([255, 140, 30]) - 128.0), -tn * (np.array([40, 110, 255]) - 128.0))
    p_kr = np.zeros((ny, nx, 3))
    p_kr[soft] = np.array([90, 170, 255]) * np.clip(tone_drop[soft] / 40.0, 0.35, 1.0)[:, None]
    p_kr[hard] = 255.0
    tmax = max(0.05, float(np.percentile(thickness, 99.5)))
    p_tol = _grey(thickness, 0, tmax)
    p_syr = 255.0 - np.clip(wet_amount, 0, 1)[..., None] * (255.0 - np.array([30, 80, 200]))
    exists = ~np.isnan(angle)
    cor = np.radians(np.nan_to_num(angle))
    p_nap = np.full((ny, nx, 3), 235.0)
    if exists.any():
        tint = color(np.full(angle.shape, 200.0), np.full(angle.shape, 0.07), np.degrees(2 * cor))
        p_nap[exists] = tint[exists]
    im = Image.fromarray(_to_8(p_nap))
    d_ = ImageDraw.Draw(im)
    s = 12
    c2, s2 = np.where(exists, np.cos(2 * cor), 0.0), np.where(exists, np.sin(2 * cor), 0.0)
    for i in range(0, ny - s // 2, s):
        for j in range(0, nx - s // 2, s):
            n_ = exists[i:i + s, j:j + s].sum()
            if n_ < s * s / 4:
                continue
            a = 0.5 * math.atan2(s2[i:i + s, j:j + s].sum(), c2[i:i + s, j:j + s].sum())
            cx, cy, dx, dy = j + s / 2, i + s / 2, 0.45 * s * math.cos(a), 0.45 * s * math.sin(a)
            d_.line([(cx - dx, cy - dy), (cx + dx, cy + dy)], fill=(0, 0, 0), width=1)
    p_nap = np.asarray(im, np.float64)
    wmax = float(np.nanmax(width)) if exists.any() or np.isfinite(width).any() else 1.0
    p_raz = np.where(np.isfinite(width)[..., None], _grey(np.log(np.maximum(np.nan_to_num(width, nan=1.0), 1.0)),
                                                         0.0, math.log(max(wmax, 2.0))), np.array([255.0, 230, 230]))
    p5, p50, p95 = (float(v) for v in np.percentile(L, [5, 50, 95]))
    signatures = [f'squint: the masses in 5 steps, L {_ch_(lo, 0)}–{_ch_(hi, 0)}', 'the tone L 0–255',
                  f'the thickness 0–{_ch_(tmax, 2)} mm',
                  f'the saturation C 0–{_ch_(cmax, 3)}', 'warm-cold ±0.06', 'edges: white hard, blue soft',
                  'wetness 0–1 (the bluer the wetter)',
                  'the directions of the passes' + ('' if journal else ': there is no journal'),
                  f'the width of a pass 1–{_ch_(wmax, 0)} px (log)' if journal else 'the sizes of the passes: there is no journal']
    panels = [p_mass, p_ton, p_tol, p_nas, p_tep, p_kr, p_syr, p_nap, p_raz]   # M-2: the thickness — in the first row
    if target is not None:
        ca = _target(target, ramka_s, light, outside=np.nan)
        given = ~np.isnan(ca[..., 0])
        covered = _cells(given.astype(np.float32), k)[:ny, :nx] > 0.999      # the cell entirely in the field of the target
        if not covered.any():
            raise ValueError(f'views: the target does not cover a single cell of the region {ramka_s}: measure only where the target is')
        c_ = _cells(_LIN8[_to_8(np.where(given[..., None], ca, GREY_OUTSIDE))], k)[:ny, :nx]
        m_ = covered.astype(np.float32)
        pc = squint(np.where(covered, _L(oklab(_srgb(c_))[..., 0]), 0.0)) / np.maximum(squint(m_), 1e-6)
        pc = np.where(covered, pc, np.nan).astype(np.float32)          # the squint only over the field of the target, outside — NaN
        mc = np.where(covered, grade_count(np.nan_to_num(pc, nan=lo)), -1).astype(np.int8)
        arrays['target_squint'], arrays['target_masses'], arrays['has_target'] = pc, mc, covered
        pmc = np.repeat((40.0 + np.maximum(mc, 0) * 47.5)[..., None], 3, -1)
        yy, xx = np.mgrid[0:ny, 0:nx]
        pmc[~covered] = np.where((((xx + yy) // 4) % 2 == 0)[~covered, None], 150.0, 205.0)   # no target — a hatching
        panels.append(pmc)
        signatures.append('the squint of the target: the same steps' + ('' if covered.all() else '; the hatch — no target'))
    sheet = _sheet(panels, signatures, path)
    # ---- the summary
    all_total = float(ny * nx)
    well = angle[exists]
    sector = [float(np.mean((well >= a - 22.5) & (well < a + 22.5) | ((well >= a + 157.5) if a == 0 else False))) if well.size else 0.0
               for a in (0, 45, 90, 135)]
    summary = {'cell': k, 'cell_count': (ny, nx), 'stroke_count': stroke_count,
              'masses': [round(float(np.mean(masses == i)), 3) for i in range(5)],
              'L': (round(p5, 1), round(p50, 1), round(p95, 1)), 'C': round(float(C.mean()), 4),
              'warm': round(float(np.mean(t_ > 0.01)), 3), 'cool': round(float(np.mean(t_ < -0.01)), 3),
              'hard': round(float(hard.sum() / all_total), 3), 'soft': round(float(soft.sum() / all_total), 3),
              'thickness_mm': (round(float(thickness.mean()), 3), round(float(thickness.max()), 3)),
              'wet_amount': round(float(np.mean(wet_amount > 0.5)), 3),
              'directions': dict(zip(('0°', '45°', '90°', '135°'), (round(v, 3) for v in sector))),
              'with_stroke': round(float(exists.mean()), 3)}
    if target is not None:
        dp = (squint_kind - arrays['target_squint'])[covered]
        summary['squint - target'] = (round(float(dp.mean()), 2), round(float(dp.std()), 2))
        summary['has_target'] = round(float(covered.mean()), 3)
    return Views(sheet, arrays, summary, ramka_s, k)


# ---------------------------------------------------------------- B-10 from afar and close up

def overview(h_, target, region=None, crop_count=4, window=300, size=800, path=None, light=True, without=None, until=None):
    """B-10: from afar and close up in one sheet. Above — the whole region, the long side `size` px, on it by frames with
    numbers — `crop_count` (3–5) places of the largest divergence from the target: squares with the side `window` px of
    the canvas by the largest |mean dL| (`difference`, the tone without the light, not overlapping); below — these places
    1:1, 'the canvas | the target', two in a row, above each its number, the frame and dL. light — at the pictures of the
    sheet (as at `view`); without, until — B-5. path — a PNG of the sheet. The answer — {'sheet' (uint8), 'worst'
    [(x0, y0, x1, y1, dL)], 'summary' (the summary of `difference`)}."""
    from PIL import Image, ImageDraw
    h_ = without_layers(h_, without, until)
    frame = _frame(h_, region)
    x0, y0, x1, y1 = frame
    r_ = difference(h_, target, frame, window=min(int(window), x1 - x0, y1 - y0), worst=int(crop_count))
    m_ = min(1.0, size / max(x1 - x0, y1 - y0))
    from_afar = Image.fromarray(view(h_, frame, scale=m_, light=light))
    d_ = ImageDraw.Draw(from_afar)
    font = _font(16)
    for i, (a, b, c, e, _) in enumerate(r_.summary['worst'], 1):
        q = [(a - x0) * m_, (b - y0) * m_, (c - x0) * m_, (e - y0) * m_]
        d_.rectangle(q, outline=(255, 0, 0), width=2)
        d_.text((q[0] + 3, q[1] + 1), str(i), fill=(255, 0, 0), font=font)
    crops = [Image.fromarray(view(h_, w[:4], light=light, nearby=target)) for w in r_.summary['worst']]
    shk, vk = (max(k_.width for k_ in crops), max(k_.height for k_ in crops)) if crops else (0, 0)
    field, header = 6, 24
    sh_ = max(from_afar.width, 2 * shk + field) + 2 * field
    in_ = from_afar.height + 2 * field + ((len(crops) + 1) // 2) * (vk + header + field)
    sheet = Image.new('RGB', (sh_, in_), (255, 255, 255))
    sheet.paste(from_afar, (field, field))
    d_ = ImageDraw.Draw(sheet)
    for i, (k_, w) in enumerate(zip(crops, r_.summary['worst'])):
        x, y = field + (i % 2) * (shk + field), from_afar.height + 2 * field + (i // 2) * (vk + header + field)
        d_.text((x + 2, y + 3), f'{i + 1}: {w[:4]}  dL {_ch_(w[4])}  the canvas | the target', fill=(0, 0, 0), font=font)
        sheet.paste(k_, (x, y + header))
    if path is not None:
        sheet.save(os.path.expanduser(str(path)))
    return {'sheet': np.asarray(sheet), 'worst': r_.summary['worst'], 'summary': r_.summary}


# ---------------------------------------------------------------- M-6 the grid and the laying of a sample

LAYING = ('as_is', 'fit', 'crop', 'stretch_out')


def lay(sample, width, height, laying='as_is'):
    """M-6: a sample (a path to a picture or an array (H, W, 3) sRGB 0–255) in the coordinates of the canvas width ×
    height — an array (height, width, 3) float64 sRGB and a dict of the laying. `laying`: 'as_is' — a pixel of the sample
    = a pixel of the canvas from the corner (0, 0), as `nearby` at `view` (where there is no sample — grey 128); 'fit' —
    whole, the proportion the same, the margins grey around the centre; 'crop' — it covers the canvas, the proportion the
    same, the surplus at the edges cut off evenly; 'stretch' — into the size of the canvas, the proportion of the sample
    is lost. The dict: 'laying', 'scale' (sx, sy — px of the canvas per px of the sample), 'shift' (dx, dy): the point of
    the sample (u, v) — on the canvas (dx + u·sx, dy + v·sy); 'sample' — its width and height. The answer is good as
    `nearby=` and as a target of the eyes. The canvas is not needed and is not touched."""
    from PIL import Image
    if laying not in LAYING:
        raise ValueError(f'the laying {laying!r}: there are {", ".join(repr(at_) for at_ in LAYING)}')
    a = _load(sample) if isinstance(sample, (str, os.PathLike)) else np.asarray(sample)
    if a.ndim != 3 or a.shape[2] < 3:
        raise ValueError(f'lay: the sample — a picture (H, W, 3) sRGB 0–255 or a path to it; given {a.shape}')
    a = np.asarray(a[..., :3], np.float64)
    in_, sho = a.shape[:2]
    width, height = int(width), int(height)
    p_ = np.full((height, width, 3), float(GREY_OUTSIDE))
    if laying == 'as_is':
        sx = sy = 1.0
        dx = dy = 0.0
        p_[:min(in_, height), :min(sho, width)] = a[:height, :width]
    else:
        if laying == 'stretch_out':
            sx, sy = width / sho, height / in_
        else:
            s = (min if laying == 'fit' else max)(width / sho, height / in_)
            sx = sy = s
        nsh, nv = max(1, int(round(sho * sx))), max(1, int(round(in_ * sy)))
        dx, dy = (width - nsh) / 2.0, (height - nv) / 2.0
        im = Image.fromarray(_to_8(a)).resize((nsh, nv), Image.LANCZOS)
        b = np.asarray(im, np.float64)
        x0, y0 = int(math.floor(dx)), int(math.floor(dy))
        # the piece b that lies on the canvas
        bx0, by0 = max(0, -x0), max(0, -y0)
        cx0, cy0 = max(0, x0), max(0, y0)
        w = min(nsh - bx0, width - cx0)
        h = min(nv - by0, height - cy0)
        p_[cy0:cy0 + h, cx0:cx0 + w] = b[by0:by0 + h, bx0:bx0 + w]
        dx, dy = float(x0), float(y0)
    return p_, {'laying': laying, 'scale': (round(sx, 6), round(sy, 6)), 'shift': (dx, dy), 'sample': (sho, in_)}


def _step_grid(length):
    for sh_ in (10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000):
        if length / sh_ <= 12:
            return sh_
    return 10000


def _draw_grid(a8, frame, step, scale, font):
    """Lines every `step` px of the canvas — a dash of white/black (seen on any tone), the captions in px of the canvas
    with an outline."""
    from PIL import Image, ImageDraw
    x0, y0, x1, y1 = frame
    im = Image.fromarray(a8)
    d_ = ImageDraw.Draw(im)
    V_, SH_ = a8.shape[:2]
    dotted = (np.arange(max(V_, SH_)) // 4) % 2 == 0
    a = np.asarray(im).copy()
    xs = [x for x in range(int(math.ceil(x0 / step)) * step, x1, step)]
    ys = [y for y in range(int(math.ceil(y0 / step)) * step, y1, step)]
    for x in xs:
        with_ = int(round((x - x0) * scale))
        if 0 <= with_ < SH_:
            a[:, with_] = np.where(dotted[:V_, None], 255, 0)
    for y in ys:
        with_ = int(round((y - y0) * scale))
        if 0 <= with_ < V_:
            a[with_, :] = np.where(dotted[:SH_, None], 255, 0)
    im = Image.fromarray(a)
    d_ = ImageDraw.Draw(im)
    for x in xs:
        with_ = int(round((x - x0) * scale))
        if 0 <= with_ < SH_:
            d_.text((with_ + 3, 2), str(x), fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    for y in ys:
        with_ = int(round((y - y0) * scale))
        if 0 <= with_ < V_ and with_ > 0:
            d_.text((3, with_ + 2), str(y), fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    return np.asarray(im)


def grid(h_, sample=None, step=None, region=None, scale=1.0, laying='as_is', nearby=False, path=None, light=True):
    """M-6: the grid in px of the canvas with the captions — over the canvas (sample None) or over the sample laid on the
    canvas (`lay`: 'as_is' — as `nearby` at `view`, 'fit', 'crop', 'stretch_out'); nearby=True — 'the canvas | the
    sample', both with the grid. step — px of the canvas between the lines (None — a round one, ~6–12 lines per the long
    side of the region); region, scale, light — as at `view`: the line x — the left edge of the pixel x of the canvas. A
    picture only: the canvas, the journal and the seeds are not touched. The answer — uint8 of the row; path — a PNG; at
    the answer (`Row`) the field `laying` — the dict of `lay` (or None without a sample)."""
    from .canvas import Row
    frame = _frame(h_, region)
    x0, y0, x1, y1 = frame
    step = _step_grid(max(x1 - x0, y1 - y0)) if step is None else int(step)
    if step < 1:
        raise ValueError('grid: the step — px of the canvas, from 1')
    parts, uk = [], None
    if sample is None or nearby:
        parts.append(_kind(h_, frame, light))
    if sample is not None:
        resp_, uk = lay(sample, h_.full_width, h_.full_height, laying)
        parts.append(resp_[y0:y1, x0:x1])
    font = _font(max(11, min(16, int(12 * max(1.0, scale)))))
    frames = [_draw_grid(_scale(_to_8(ch_), scale), frame, step, scale, font) for ch_ in parts]
    if len(frames) > 1:
        field = np.full((frames[0].shape[0], 6, 3), 255, np.uint8)
        row = np.concatenate([frames[0], field, frames[1]], 1)
    else:
        row = frames[0]
    if path is not None:
        from PIL import Image
        Image.fromarray(row).save(os.path.expanduser(str(path)))
    row = np.ascontiguousarray(row).view(Row)
    row.laying = uk
    row.hints = []
    return row
