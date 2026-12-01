"""The signature of a tool (9): "brush, load → numbers", taken from a trial stroke actually laid down.

The numbers are measured from the picture, not taken from the preset, and a sample is measured with the same measure:
  step_grooves(grey, angle)        the step of the grooves across the pass, px — the length of the transverse profiles
                                   divided by the number of grooves in them;
  edge_width(profiles)             the sharpness of the edge — the width of the 10–90 % transition from the
                                   background to the paint, px;
  showthrough(color, paint, low)   the share of the lower layer in the colour of the trace (0 — it covers, 1 — there
                                   is no paint).
The trial stroke: straight, across the canvas, eight widths long, dark paint onto a light ground, pressure 0.85.
The step of the grooves goes with light (as in a photograph of the sample), the edge and the showthrough without:
light at the edge gives a bevel (a highlight and a shadow), that is relief, not a transition of colour."""
import numpy as np

from .paint import from_linear, to_linear
from .path import path_with_pressure

_BRIGHTNESS = np.array([0.2126, 0.7152, 0.0722])
GROUND = (200, 190, 170)
PAINT = (70, 60, 45)


def grey_map(picture_lin):
    """A linear picture (H, W, 3) -> sRGB lightness 0..255 (as in a photograph)."""
    return (from_linear(picture_lin) * 255.0) @ _BRIGHTNESS


def pass_angle(grey_band):
    """The main direction of the grooves of a band (a structure tensor), radians, along the pass."""
    gy, gx = np.gradient(np.asarray(grey_band, np.float64))
    return 0.5 * np.arctan2(2.0 * (gx * gy).sum(), (gx * gx).sum() - (gy * gy).sum()) + np.pi / 2


def _sample(a, xs, ys):
    """Bilinear sampling of `a` at the points (xs, ys)."""
    V_, SH_ = a.shape
    xs = np.clip(xs, 0, SH_ - 1.001)
    ys = np.clip(ys, 0, V_ - 1.001)
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    fx, fy = xs - x0, ys - y0
    return (a[y0, x0] * (1 - fx) * (1 - fy) + a[y0, x0 + 1] * fx * (1 - fy)
            + a[y0 + 1, x0] * (1 - fx) * fy + a[y0 + 1, x0 + 1] * fx * fy)


def transverse(grey_band, angle, half=None, step_along=2.0):
    """Profiles across the pass (a row is one profile, a step of 0.5 px) from the middle of the band."""
    a = np.asarray(grey_band, np.float64)
    V_, SH_ = a.shape
    half = half if half is not None else 0.45 * min(V_, SH_)
    tx, ty = np.cos(angle), np.sin(angle)
    nx, ny = -ty, tx
    cx, cy = (SH_ - 1) / 2.0, (V_ - 1) / 2.0
    s = np.arange(-half, half + 1e-9, step_along)
    t = np.arange(-half, half + 1e-9, 0.5)
    xs = cx + s[:, None] * tx + t[None, :] * nx
    ys = cy + s[:, None] * ty + t[None, :] * ny
    return _sample(a, xs, ys)


def _details(profiles):
    """The fine detail of the profiles (a step of 0.5 px): without the smooth part (a quadratic fit), the noise of a pixel smoothed (σ 0.35 px)."""
    p_ = np.asarray(profiles, np.float64)
    t = np.linspace(-1.0, 1.0, p_.shape[1])
    V = np.vstack([np.ones_like(t), t, t * t]).T
    d_ = p_ - (np.linalg.lstsq(V, p_.T, rcond=None)[0].T @ V.T)
    g = np.exp(-0.5 * (np.arange(-3, 4) * 0.5 / 0.35) ** 2)
    g /= g.sum()
    return np.array([np.convolve(r, g, 'same') for r in d_])[:, 3:-3]


def step_grooves(grey_band=None, angle=None, half=None, profiles=None, threshold=0.3):
    """The step of the grooves across the pass, px: the length of the profiles divided by the number of grooves in them. A
    groove is a local minimum of the fine detail deeper than `threshold` of its σ (every profile has its own σ, so the
    measure does not depend on contrast). The profiles across the pass, a step of 0.5 px: your own (`profiles`) or from
    the middle of the band `grey` at the angle of the pass (None — the angle comes from the structure tensor).
    None — there are no grooves."""
    if profiles is None:
        if angle is None:
            angle = pass_angle(grey_band)
        profiles = transverse(grey_band, angle, half)
    n, L = 0, 0.0
    for r in _details(profiles):
        s = r.std()
        n += int(((r[1:-1] < r[:-2]) & (r[1:-1] <= r[2:]) & (r[1:-1] < -threshold * s)).sum())
        L += (len(r) - 1) * 0.5
    return L / n if n else None


def edge_width(profiles, low_side=0.1, top=0.9):
    """The width of the transition, px: profiles (a row runs from the background to the paint, a step of 1 px). The level
    of the background is the median of the first 3 px, of the paint the median of the last third; the transition runs
    from the first share `low_side` to the first share `top`. The mean over the profiles (not the median: the widths of
    a single stroke are two-humped — one side sharp, the other torn, and the median jumped between the humps)."""
    sh_ = []
    for p in np.asarray(profiles, np.float64):
        f_, k_ = np.median(p[:3]), np.median(p[2 * len(p) // 3:])
        if abs(k_ - f_) < 8.0:                                   # there is no drop — nothing to measure
            continue
        q = (p - f_) / (k_ - f_)
        def where(level):
            i = int(np.argmax(q >= level))
            if q[i] < level:
                return None
            return i - 1 + (level - q[i - 1]) / max(q[i] - q[i - 1], 1e-9) if i > 0 else 0.0
        a, b = where(low_side), where(top)
        if a is not None and b is not None and b >= a:
            sh_.append(b - a)
    return float(np.mean(sh_)) if sh_ else None


def showthrough(color_lin, paint_lin, low_lin):
    """The share of the lower layer in the colour of the trace: the projection of (color − paint) onto (low − paint), linear RGB; the mean."""
    k_, n_ = np.asarray(paint_lin, np.float64), np.asarray(low_lin, np.float64)
    d_ = n_ - k_
    t = ((np.asarray(color_lin, np.float64).reshape(-1, 3) - k_) @ d_) / float(d_ @ d_)
    return float(np.clip(t, 0.0, 1.0).mean())


def trial_stroke(brush, load=None, seed=1, px_on_mm=None):
    """Lay down the trial stroke of the signature; returns (canvas, the y axis, x0, x1, the width of the brush in px)."""
    from .canvas import Canvas
    k_ = brush.v_pikselyah(px_on_mm).copy()
    k_.wipe()
    W = float(k_.width)
    L = 8.0 * W
    h_ = Canvas(int(L + 4 * W), int(4 * W), ground=GROUND, px_on_mm=px_on_mm)
    y = 2.0 * W
    ctrl = np.array([[2 * W, y], [2 * W + L / 2, y], [2 * W + L, y]])
    points = path_with_pressure(ctrl, W, np.random.default_rng(seed), pressure=0.85)
    h_.stroke(points, PAINT, k_, layer='test', seed=seed, load=load)
    return h_, y, 2 * W, 2 * W + L, W


def _signature_stroke(brush, load, seed, px_on_mm):
    h_, y, x0, x1, W = trial_stroke(brush, load, seed, px_on_mm)
    xa, xb = int(x0 + 0.2 * (x1 - x0)), int(x0 + 0.8 * (x1 - x0))
    with_light = grey_map(h_.picture(light=True))
    without = h_.picture(light=False)
    grey_without = grey_map(without)
    yi = int(round(y))
    # the profiles across the pass — columns ±0.42 of the width from the axis, on a grid of 0.5 px
    h = 0.42 * W
    ys = np.arange(y - h, y + h + 1e-9, 0.5)
    y0 = int(np.floor(ys[0]))
    piece = with_light[y0:int(np.ceil(ys[-1])) + 2, xa:xb]
    prof = np.array([np.interp(ys - y0, np.arange(piece.shape[0]), piece[:, j]) for j in range(piece.shape[1])])
    # the edge: columns every 2 px, a profile from the background (0.9 of the width away from the axis) to the axis, both sides
    d_ = int(0.9 * W)
    top = grey_without[yi - d_:yi + 1, xa:xb:2].T
    low_band = grey_without[yi:yi + d_ + 1, xa:xb:2].T[:, ::-1]
    h2 = max(int(0.25 * W), 2)
    return (prof, np.vstack([top, low_band]),
            showthrough(without[yi - h2:yi + h2 + 1, xa:xb], to_linear(PAINT), to_linear(GROUND)))


def signature(brush, load=None, seed=1, px_on_mm=None, stroke_count=12):
    """The signature of a tool: {'step_grooves', 'rim', 'showthrough'} (px, px, a share); with px_on_mm — in mm as well.
    There are `stroke_count` trial strokes (seeds from `seed`), the middle of each is measured (the middle 60 % of the
    length): the step over ±0.42 of the width from the axis with light, the edge over both sides without light, the
    showthrough over ±0.25 of the width from the axis without light; the profiles of all the strokes go into one
    measure. The brush does not get dirty."""
    prof, kr, pr = [], [], []
    for i in range(stroke_count):
        but_, b_, in_ = _signature_stroke(brush, load, int(seed) * 1009 + i, px_on_mm)
        prof.append(but_)
        kr.append(b_)
        pr.append(in_)
    step = step_grooves(profiles=np.vstack(prof))
    rim = edge_width(np.vstack(kr))
    response = {'step_grooves': step, 'rim': rim, 'showthrough': float(np.mean(pr))}
    if px_on_mm:
        response['step_grooves_mm'] = None if step is None else step / px_on_mm
        response['rim_mm'] = None if rim is None else rim / px_on_mm
    return response
