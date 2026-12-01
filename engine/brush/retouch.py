"""M-3: the correction of dried paint — `soften` and `press` (in the journal — a line {"wet": …} and a line with "tool":
"knife").

Neither a brush, nor a knife without paint, nor a rag takes the dried paint (F-3: a dry one does not crumple). The painter has
two tricks for that.

**Soften** — oil (or a solvent) over the dry paint: the top of the film swells and is taken by the brush, the rag and the knife
again. The oil enters from above and not deep: at one go no more than `_SOFTEN[0]` of the thickness (h) from the surface
becomes wet — in thin painting that is the whole layer, in an impasto ridge only the skin, the body under it stands hard. The
wetness of a layer — the share of its thickness that is wet and lies on top (so the knife and the removal read it): what is
softened — `share` × the depth reached. A repeated call does not go deeper (the oil stands on the same skin), a layer above
takes the depth for its own thickness. The set (`set_`) is taken off by the same measure: the crust softens by the share of
the thickness reached.

**Press** — a pass of the knife flat over the dry paint: the knife cuts off what is above its plane and leaves an even
platform. The plane is not a line under the hand but a blade: it lies on the canvas by its sole (`_PRESS[1]` mm along the
course × the width of the edge). The support of the blade — the paint under the sole, not the ground beside it (M-3-2): a
point from a quarter of the highest one under the sole holds the blade in full measure, a thinner one — in the measure of its
thickness, bare ground does not hold and does not pull the blade down. A weak pressure — the knife rides over the peaks (the
mean of the heights of the upper 15 % of the support) and takes nothing; with pressure the blade sits down to the body of the
paint under it (the median of the heights of the support): a pressure of 0.6 — half the way from the peaks to the body, from
0.9 — down to the body. The body of a pass the knife does not tear off: below this median the blade does not go, however hard
one presses, — and where the edge comes off a ridge aslant and for the most part hangs over the ground, it stands on the
ridge. A thin layer beside a ridge is a weak support: a ridge on an even layer is cut down to it, a ridge on bare ground — to
its own middle. `depth` (mm) — a careful pass: below the highest point under the sole the blade does not sit by more than
that in one pass. A layer named in `layer` is not cut under the whole paint of another layer. Everything above the plane —
dry and wet — goes onto the knife and off the canvas: dry crumb gives no roller. The colour stays the colour of the layer
(the cut opens the inside of the same pass), where the layer is cut through — what is under it opens; the ground and the
grain the knife does not cut. There are no random numbers."""
import numpy as np

from .fast import clamp
from .removal import _step, _remove

MM_ON_H = 0.4                # mm of paint in a unit of thickness h (`Canvas.MM_ON_H`)
_SOFTEN = (0.25,)            # by so many h from the surface the oil softens the dry paint (0.1 mm — the skin of the film)
_PRESS = (None, 4.0, 0.3, 0.9, 0.03, 0.15, 0.02, 0.25)   # [0] the depth by default, mm: below the highest point under the sole the knife does not go in one pass (None — there is no limit: the pressure leads the depth); [1] the length of the sole of the knife along the course, mm; [2] the pressure up to which the knife rides over the peaks; [3] the pressure from which the blade sits on the body; [4] the pressure below which the knife does not touch the canvas (as in `_KNIFE[7]`); [5] the share of the heights under the sole whose mean is the peaks; [6] h, thinner than which a cut is not counted as a trace; [7] the share of the highest point under the sole from which the paint holds the blade in full measure (thinner — in the measure of the thickness, bare ground does not hold)
_PIECE = 256


def soften(canvas, share, layer=None, region=None):
    """To give the dry top of the paint wetness again (the header of the module). share 0–1; layer — a name or None (all of
    them: the depth is counted from the surface, the upper layers take it); region — (x0, y0, x1, y1) or None. The answer:
    the area where the wetness grew, px."""
    share = float(clamp(share, 0.0, 1.0))
    if share <= 0.0:
        return 0
    gy, gx = canvas._region(region)
    names = list(canvas.layers)
    if layer is not None and layer not in names:
        return 0
    grew = 0
    for y0 in range(gy.start, gy.stop, _PIECE):
        for x0 in range(gx.start, gx.stop, _PIECE):
            where = (slice(y0, min(y0 + _PIECE, gy.stop)), slice(x0, min(x0 + _PIECE, gx.stop)))
            above = None                                           # the thickness of the layers above the current one
            for name in names[::-1]:
                with_ = canvas.layers[name]
                h = np.asarray(with_.thickness[where], np.float64)
                if not h.any():
                    continue
                if layer is None or name == layer:
                    depth = _SOFTEN[0] if above is None else np.maximum(_SOFTEN[0] - above, 0.0)
                    reached_mask = np.minimum(h, depth)               # the thickness of the layer the oil has reached
                    w = np.asarray(with_.wetness[where], np.float64)
                    wet_amount = np.maximum(h * w, share * reached_mask)
                    w2 = np.where(h > 1e-9, clamp(wet_amount / np.maximum(h, 1e-9), 0.0, 1.0), w)
                    softer = share * np.where(h > 1e-9, reached_mask / np.maximum(h, 1e-9), 0.0)
                    sch = np.asarray(with_.grip[where], np.float64)
                    sh2 = sch * (1.0 - softer)
                    became = (w2 > w + 1e-7)
                    if became.any() or (sh2 < sch - 1e-7).any():
                        grew += int(became.sum())
                        with_.wetness[where] = w2.astype(np.float32)
                        with_.grip[where] = sh2.astype(np.float32)
                above = h if above is None else above + h
    return grew


class Pressed:
    """The answer of `c.press`: `rectangle` (x0, y0, x1, y1) of the course of the knife; `under_knife` — px under the blade;
    `cut` — px where the knife took the paint off; `on_knife` — the volume of what was cut, h·px² (it left the canvas), `mm3`
    — the same in mm³; `share` — what was cut against the paint that lay under the knife; `deeper` — the deepest cut, mm;
    `wet` — the share of wet paint in what was cut; `why` — a word if the knife took nothing off."""
    __slots__ = ('rectangle', 'under_knife', 'cut', 'on_knife', 'mm3', 'share', 'deeper', 'wet', 'why', '_cells')

    def __init__(self, **fields):
        for name in self.__slots__:
            setattr(self, name, fields.get(name))

    def __bool__(self):
        return bool(self.cut)

    def __repr__(self):
        if not self.cut:
            return f'Pressed(nothing was cut: {self.why})'
        return (f'Pressed(cut {self.cut} px of {self.under_knife} under the knife, onto the knife {self.on_knife:.1f} h·px² '
                f'({self.mm3:.2f} mm³, {self.share:.0%} of the paint under the knife), the deepest {self.deeper:.2f} mm'
                + (f', wet in what was cut {self.wet:.0%}' if self.wet else '') + ')')


def _plane(S, p, depth_h, px_on_mm):
    """The height of the blade at every step of the course (N,). S (N, nu) — the thickness of the paint under the edge by the
    steps (a step of 0.5 px), p (N,) — the pressure. The sole — a window of steps `_PRESS[1]` mm long around the edge. The
    support of the blade — the paint under the sole: bare ground beside it neither holds nor pulls down. The body — the
    height below which half of the support lies (the median of the heights with the weight of a point: from `_PRESS[7]` of
    the highest — 1, thinner — in the measure of the thickness), the peaks — the mean of the heights of the upper
    `_PRESS[5]` of the support. Where the knife is lifted (a pressure below `_PRESS[4]`) or there is no paint under the
    sole — +inf. The windows are read through px (every second step and every second point of the edge) and counted in
    pieces of steps: the memory of a course — tens of MB at any length."""
    N, nu = S.shape
    half = max(1, int(round(0.5 * _PRESS[1] * px_on_mm / 0.5)))
    half += half % 2                                                 # even: the window through a step is symmetric around the edge
    touches_flag = p >= _PRESS[4]
    Sk = np.where(touches_flag[:, None], S, 0.0)[:, ::2]               # under a lifted knife the paint does not go into the support
    Sk = np.pad(Sk, ((half, half), (0, 0)))
    m = (half + 1) * Sk.shape[1]                                    # points in the window
    top, body, peak = np.full(N, np.inf), np.full(N, np.inf), np.full(N, np.inf)
    piece = max(1, int(4e6 // m))
    for i0 in range(0, N, piece):
        i1 = min(i0 + piece, N)
        windows = np.lib.stride_tricks.sliding_window_view(Sk[i0:i1 + 2 * half], 2 * half + 1, axis=0)[:, :, ::2].reshape(i1 - i0, m)
        row = np.sort(windows, axis=1)
        retains = clamp(row / np.maximum(_PRESS[7] * row[:, -1:], 1e-12), 0.0, 1.0)   # the weight of a point in the support: from a quarter of the highest — full, thinner — in the measure of the thickness, ground — zero
        accumulates = np.cumsum(retains, axis=1)
        all_total = accumulates[:, -1]
        exists = row[:, -1] > 1e-9
        j = (accumulates >= 0.5 * all_total[:, None]).argmax(axis=1)
        weight = np.where(accumulates > (1.0 - _PRESS[5]) * all_total[:, None], retains, 0.0)
        body[i0:i1] = np.where(exists, row[np.arange(i1 - i0), j], np.inf)
        top[i0:i1] = np.where(exists, (weight * row).sum(axis=1) / np.maximum(weight.sum(axis=1), 1e-12), np.inf)
        peak[i0:i1] = np.where(exists, row[:, -1], np.inf)
    force = clamp((p - _PRESS[2]) / (_PRESS[3] - _PRESS[2]), 0.0, 1.0)
    with np.errstate(invalid='ignore'):
        z = np.maximum(body + (top - body) * (1.0 - force), np.where(force > 0.0, peak - depth_h * np.maximum(force, 1e-9), np.inf))   # deeper than `depth` below the highest point under the sole the blade does not sit in one pass
    return np.where(touches_flag & (force > 0.0) & np.isfinite(body), z, np.inf)


def press(canvas, points, width, layer=None, depth=None):
    """A pass of the knife flat over the paint lying there: to cut off everything above the plane of the blade (the header of
    the module). points — (x, y, pressure, …); width — the length of the edge, px; layer — a name (only it is cut, and only
    where there is no paint of another layer above it) or None (all of them, from the top down); depth — mm, not deeper than
    that below the highest point under the knife in one pass (None — there is no limit, the pressure leads the depth). The
    answer — `Pressed`."""
    if not width > 0:
        raise ValueError('press: the knife width must be above zero')
    depth_mm = _PRESS[0] if depth is None else float(depth)
    if depth_mm is not None and not depth_mm > 0:
        raise ValueError('press: the depth is mm, above zero')
    pm = float(canvas.px_on_mm or 8.0)
    path, d = _step(points, 0.5)
    x, y, p = path[:, 0] - canvas.x0, path[:, 1] - canvas.y0, path[:, 2]
    N = len(path)
    W = float(width)
    r = W / 2 + 2.0
    bx0, by0 = max(int(np.floor(x.min() - r)), 0), max(int(np.floor(y.min() - r)), 0)
    bx1, by1 = min(int(np.ceil(x.max() + r)) + 1, canvas.width), min(int(np.ceil(y.max() + r)) + 1, canvas.height)
    empty = lambda why: Pressed(rectangle=(bx0 + canvas.x0, by0 + canvas.y0, bx1 + canvas.x0, by1 + canvas.y0), under_knife=0, cut=0,   # noqa: E731
                                   on_knife=0.0, mm3=0.0, share=0.0, deeper=0.0, wet=0.0, why=why)
    if bx1 <= bx0 or by1 <= by0:
        return empty('stroke past the canvas')
    if not (p >= _PRESS[4]).any():
        return empty('the knife never touched the canvas (pressure 0)')
    where = (slice(by0, by1), slice(bx0, bx1))
    bh, bw = by1 - by0, bx1 - bx0
    names = list(canvas.layers)
    cuts = [name for name in names if layer is None or name == layer]
    if not cuts:
        return empty(f'there is no layer {layer!r}' if layer is not None else 'there is no paint on the canvas')
    surface = np.asarray(canvas.relief(by0, by1, bx0, bx1, full_level=True), np.float64)
    # --- the edge by the steps: which pixels are under it and at what height it goes
    nu = max(2, int(np.ceil(W / 0.5)))
    uu = (np.arange(nu) + 0.5) * (W / nu) - W / 2
    ax, ay = -d[:, 1], d[:, 0]
    ix = np.floor(x[:, None] + uu[None, :] * ax[:, None] - bx0).astype(np.intp)
    iy = np.floor(y[:, None] + uu[None, :] * ay[:, None] - by0).astype(np.intp)
    ok = (ix >= 0) & (ix < bw) & (iy >= 0) & (iy < bh)
    S = np.where(ok, surface[clamp(iy, 0, bh - 1), clamp(ix, 0, bw - 1)], np.nan)
    S = np.where(np.isnan(S), 0.0, S)                              # beyond the edge of the canvas there is no paint
    z = _plane(S, p, np.inf if depth_mm is None else depth_mm / MM_ON_H, pm)
    Z = np.full(bh * bw, np.inf)
    q = (iy * bw + ix)[ok]
    np.minimum.at(Z, q, np.broadcast_to(z[:, None], (N, nu))[ok])
    under = np.zeros(bh * bw, bool)
    under[q[np.broadcast_to((p >= _PRESS[4])[:, None], (N, nu))[ok]]] = True
    Z, under = Z.reshape(bh, bw), under.reshape(bh, bw)
    excess = np.where(np.isfinite(Z), np.maximum(surface - Z, 0.0), 0.0)
    if not (excess > 1e-9).any():
        resp_ = empty('the knife rides over the peaks: there is nothing above the plane of the blade (a pressure from 0.3 '
                  'sits the blade lower; an even place has nothing to cut)' if excess.size and under.any() else 'nothing under the knife')
        resp_.under_knife = int(under.sum())
        return resp_
    # --- the cut: from the top down the layers, no more than the thickness of a layer
    canvas._to_records((bx0 + canvas.x0, by0 + canvas.y0, bx1 + canvas.x0, by1 + canvas.y0))
    lay = 0.0
    removed_total, wet = np.zeros((bh, bw)), 0.0
    left = excess.copy()
    above = np.zeros((bh, bw))                                     # the thickness of the layers above the current one, which are not cut
    for name in names[::-1]:
        with_ = canvas.layers[name]
        h = np.asarray(with_.thickness[where], np.float64)
        if name not in cuts:
            above = above + h
            continue
        lay += float(h[under].sum())
        remove = np.where(above > 1e-6, 0.0, np.minimum(left, h))   # under the whole paint of another layer the knife does not reach: there the layer is not cut
        if (remove > 0.0).any():
            wet += float(np.minimum(remove, h * np.asarray(with_.wetness[where], np.float64)).sum())
            if with_.skip is not None:                             # a non-covering film thinner — lighter
                share = np.where(h > 1e-6, clamp((h - remove) / np.maximum(h, 1e-6), 0.0, 1.0), 1.0)
                with_.skip[where] = np.power(np.asarray(with_.skip[where], np.float64), share[..., None]).astype(np.float32)
            _remove(with_, where, remove.astype(np.float32))
            removed_total += remove
            left = left - remove
    volume = float(removed_total.sum())
    trace = removed_total > _PRESS[6]
    if volume <= 0.0:
        resp_ = empty('above the plane of the blade there is no paint of the layer — the ground or another layer is there')
        resp_.under_knife = int(under.sum())
        return resp_
    ys, xs = np.nonzero(trace)                                    # to the mirror of C18: the px cut by cells of 32 px (`hints.CELL`)
    indexes, how_much = np.unique(((ys + by0 + canvas.y0) // 32) * 100000 + (xs + bx0 + canvas.x0) // 32, return_counts=True)
    return Pressed(_cells=dict(zip(indexes.tolist(), how_much.tolist())),
                   rectangle=(bx0 + canvas.x0, by0 + canvas.y0, bx1 + canvas.x0, by1 + canvas.y0), under_knife=int(under.sum()),
                   cut=int(trace.sum()), on_knife=volume, mm3=volume * MM_ON_H / (pm * pm), share=volume / max(lay, 1e-12),
                   deeper=float(removed_total.max()) * MM_ON_H, wet=wet / volume, why=None)
