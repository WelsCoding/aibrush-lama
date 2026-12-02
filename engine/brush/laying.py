"""The laying onto the canvas: the transfer of paint along the crests, the raster, the writing into a layer."""
import numpy as np

from .fast import clamp, cover, along_counts, along_ridge, between_steps

from .paint import to_ks, from_ks, BANDS, skip_film
from .numbers import (
    _A_PRESSURE, _LIFT_GR, _JAB_TUFT, _BOR_RASTEK, _SIDE, _SIDE_PICK, _SIDE_ONE, _SIDE_SHIFT, _LENGTHS_FLAT, _SHARES, _DRIFT, _BREATHES, _BEHIND_EDGE, _TIP,
    _BASKETS, _EDGE_ONE, _EDGE_NARROW, _RIM, _CIRCLE2, _SOFT_RUB, _SOFTNESS, _FERRULE, _LAG_GR, _OVERLOAD,
    _FLAT, _PAD, _PAD_0, _PAD_STROKE_T, _FIELD, _THRESHOLD_RUB, _LAYER_PRESSURE, _GRIP, _TAU, _TONE_STROKE_T, _ANGLE,
    _STROKE_T_RUB, _TAPE_STEP, _HATCHLINE, _HATCHLINE_ONE, _CORE)
from . import numbers as CH_
from .tool import scale_thickness
from .path import _path, supply_fringe
from .strands import _edge_ridge, _window_along, _landing, _composition, _noise, reveals_hand
from .pick import _pick, _layout, _hatchline
from .tiles import Tiles
from .groove import grooves, uneven_supply, profile_grooves, groove_tone
from .merging import Jets, Ridge, Gap, Edge
from .grain import along_grain
from .soft import Soft, spread_fn
from . import soft as M_
from .knife import stroke_t_knife


def _blur(a, raz=1):
    """The blur [1 2 1]/4 along both axes, `passes` times. Beyond the edge — zero."""
    for _ in range(raz):
        b = a * 0.5
        b[1:] += a[:-1] * 0.25
        b[:-1] += a[1:] * 0.25
        a = b * 0.5
        a[:, 1:] += b[:, :-1] * 0.25
        a[:, :-1] += b[:, 1:] * 0.25
    return a


def _box(a, r):
    """The mean over a square (2r+1)^2 through the accumulated sums. Beyond the edge — zero."""
    k = 2 * r + 1
    c = np.cumsum(cover(a, ((r + 1, r), (0, 0))), axis=0)
    a = (c[k:] - c[:-k]) / k
    c = np.cumsum(cover(a, ((0, 0), (r + 1, r))), axis=1)
    return (c[:, k:] - c[:, :-k]) / k


   # raster
def _splashes2(xs, ys, bw, bh, weights, piece=1 << 20, at_once=True):
    """To spread the samples (xs, ys — in the pixels of the rectangle of a pass) onto a grid twice finer
    with a 3x3 kernel (a quadratic B-spline) and to fold 2x2. The answer — a list of fields (bh, bw).
    The samples go in pieces of `piece` (v4, 1d): the 3x3 kernel of one piece holds 9 × piece numbers, and not 9 × all the samples of a pass
    (the spiral of a halo R 440 — 24.7 million samples, 1.66 GB per one field). It adds by `np.add.at` in the order of the samples — the same
    sums in the same order as `np.bincount` all at once: bit for bit."""
    fw, fh = 2 * bw, 2 * bh
    shifts = np.array([-fw - 1, -fw, -fw + 1, -1, 0, 1, fw - 1, fw, fw + 1], dtype=np.intp)
    if at_once and len(xs) <= piece and len(weights) > 1 and bw > 1 and _at_once():
        return _splashes_at_once(xs, ys, bw, bh, weights, shifts)
    fields = [np.zeros(fw * fh) for _ in weights]
    for a in range(0, len(xs), piece):
        xr = xs[a:a + piece] * 2.0 - 0.5
        yr = ys[a:a + piece] * 2.0 - 0.5
        ix = np.rint(xr).astype(np.intp)
        iy = np.rint(yr).astype(np.intp)
        good = (ix >= 1) & (ix < fw - 1) & (iy >= 1) & (iy < fh - 1)
        vk = [w[a:a + piece] for w in weights]
        if not good.all():
            ix, iy, xr, yr = ix[good], iy[good], xr[good], yr[good]
            vk = [w[good] for w in vk]
        fx = xr - ix
        fy = yr - iy
        wx = np.stack([0.5 * (0.5 - fx) ** 2, 0.75 - fx * fx, 0.5 * (0.5 + fx) ** 2], axis=1)
        wy = np.stack([0.5 * (0.5 - fy) ** 2, 0.75 - fy * fy, 0.5 * (0.5 + fy) ** 2], axis=1)
        w9 = (wy[:, :, None] * wx[:, None, :]).reshape(-1, 9)
        idx = ((iy * fw + ix)[:, None] + shifts[None, :]).ravel()
        del xr, yr, ix, iy, fx, fy, wx, wy
        for i, w in enumerate(vk):
            if a == 0 and len(xs) <= piece:   # E-3: one piece — `np.bincount` over the zeros: the same sums in the same order
                fields[i] = np.bincount(idx, (w9 * w[:, None]).ravel(), fw * fh)
            else:
                np.add.at(fields[i], idx, (w9 * w[:, None]).ravel())
    return [_fold_2x2(f, bh, bw) for f in fields]


def _good_counts(xs, ys, fw, fh, weights):
    """The samples inside the grid `_splashes2` with their shares of the 3x3 kernel — the same numbers as in its loop (one piece)."""
    xr = xs * 2.0 - 0.5
    yr = ys * 2.0 - 0.5
    ix = np.rint(xr).astype(np.intp)
    iy = np.rint(yr).astype(np.intp)
    good = (ix >= 1) & (ix < fw - 1) & (iy >= 1) & (iy < fh - 1)
    if not good.all():
        ix, iy, xr, yr = ix[good], iy[good], xr[good], yr[good]
        weights = [w[good] for w in weights]
    fx = xr - ix
    fy = yr - iy
    wx = (0.5 * (0.5 - fx) ** 2, 0.75 - fx * fx, 0.5 * (0.5 + fx) ** 2)
    wy = (0.5 * (0.5 - fy) ** 2, 0.75 - fy * fy, 0.5 * (0.5 + fy) ** 2)
    w9 = np.empty((len(ix), 9))   # `(wy[:, :, None] * wx[:, None, :]).reshape(-1, 9)` by columns
    for a in range(3):
        for b in range(3):
            np.multiply(wy[a], wx[b], out=w9[:, 3 * a + b])
    return ix, iy, w9, weights


def _splashes_at_once(xs, ys, bw, bh, weights, shifts):
    """E-2: `_splashes2` in one piece — all the fields in one pass. A sample — a column of a sparse matrix with nine cells
    of the grid (the CSC is ready without a sort), `csc_matvecs` goes by the samples in order and adds into every cell
    `the share of the kernel × the weight` of all the fields at once, from zero — the same products and the same sums in the same order as `np.bincount`
    of every field: bit for bit (the check — `_at_once`). Eight passes of `bincount` and eight multiplications 9 × N — one pass."""
    fw, fh = 2 * bw, 2 * bh
    ix, iy, w9, weights = _good_counts(xs, ys, fw, fh, weights)
    n, K, M = len(ix), len(weights), fw * fh
    idx = ((iy * fw + ix)[:, None] + shifts[None, :]).ravel()
    Wn = np.empty((n, K))
    for i, w in enumerate(weights):
        Wn[:, i] = w
    Y = np.zeros((M, K))
    _SP.csc_matvecs(M, n, K, np.arange(0, 9 * n + 1, 9, dtype=np.intp), idx, w9.ravel(), Wn.ravel(), Y.ravel())
    g = Y.reshape(bh, 2, bw, 2, K)   # bw > 1: `_fold_2x2` elementwise
    with_ = (g[:, 0, :, 0] + g[:, 0, :, 1]) + (g[:, 1, :, 0] + g[:, 1, :, 1])
    return [np.ascontiguousarray(with_[..., i]) for i in range(K)]


_SP, _SP_GODEN = None, None


def _at_once():
    """Whether `_splashes_at_once` is possible: there is `scipy.sparse._sparsetools` and on a probe it gives the same bytes as `np.bincount`
    (a build with FMA or another order of the sums — no, and then the former path counts)."""
    global _SP, _SP_GODEN
    if _SP_GODEN is None:
        try:
            from scipy.sparse import _sparsetools as sp
            _SP = sp
            t_ = np.arange(3000.0)   # a probe without random numbers: fractional places, a spread of the orders
            xs, ys = 6.0 + 7.0 * np.sin(t_ * 0.7311), 4.0 + 5.0 * np.cos(t_ * 1.1173)
            weights = [np.sin(t_ * (0.37 + 0.21 * j)) * 10.0 ** np.round(8.0 * np.sin(t_ * (0.53 + j))) for j in range(3)]
            weights[2][::7] = 0.0
            fw, fh = 24, 16
            sdv = np.array([-fw - 1, -fw, -fw + 1, -1, 0, 1, fw - 1, fw, fw + 1], dtype=np.intp)
            but_ = _splashes_at_once(xs, ys, 12, 8, weights, sdv)
            b_ = _splashes2(xs, ys, 12, 8, weights, at_once=False)
            _SP_GODEN = all(x.tobytes() == y.tobytes() for x, y in zip(but_, b_))
        except Exception:
            _SP_GODEN = False
    return _SP_GODEN


def _fold_2x2(f, bh, bw):
    """`f.reshape(bh, 2, bw, 2).sum(axis=(1, 3))` bit for bit (E-3): numpy with bw > 1 adds pairs of rows, (a + b) + (c + d);
    with bw = 1 — by its own order, there — by the same one."""
    if bw == 1:
        return f.reshape(bh, 2, bw, 2).sum(axis=(1, 3))
    g = f.reshape(bh, 2, bw, 2)
    return (g[:, 0, :, 0] + g[:, 0, :, 1]) + (g[:, 1, :, 0] + g[:, 1, :, 1])


def _ryadom_s_plenkoi(film):
    """The pixels not farther than 2 px from the film (the mask) — taken out of `put_stroke` as it was."""
    bh, bw = film.shape
    tight = cover(film, 2)
    nearby = np.zeros((bh, bw), dtype=bool)
    for dy, dx in _CIRCLE2:
        nearby |= tight[2 + dy:2 + dy + bh, 2 + dx:2 + dx + bw]
    return nearby


def _wet_below(lower, take, wet_h, Co):
    """The wet paint with which a pass mixes: its own (wet_h, the colour Co) and of the lower layers, if it was asked (`mix_below`);
    a set film is mobile only in part. The answer — (the thickness, the colour of the mixture by the thickness, [(layer, thickness, wet,
    colour)] of the lower ones). Taken out of `put_stroke` (F-1: the function at the ceiling of the lines)."""
    wet_c, low_side = Co, []
    for ns in lower:
        hn, wn = take(ns.thickness), take(ns.wetness)
        sn = hn * wn * (1.0 - _GRIP * clamp(take(ns.grip), 0.0, 1.0))
        if sn.max() > 1e-4:
            low_side.append((ns, hn, sn, take(ns.color, True)))
    if low_side:
        total = wet_h.copy()
        col = (Co if Co is not None else np.zeros(wet_h.shape + (3,))) * wet_h[..., None]
        for _, _, sn, cn in low_side:
            total += sn
            col += cn * sn[..., None]
        wet_c = col / np.maximum(total, 1e-9)[..., None]
        wet_h = total
    return wet_h, wet_c, low_side


def _color_without_coverage(C, A, h, Co, ho, c_, V, eps):
    """F-1: a film of a turbidity of 0 does not cover (the coverage 0) but lies as paint of its own colour: the next stroke picks it up and
    mixes with it. Where there is no coverage but there is thickness, the colour — a mixture of the lying and the new paint by the thickness; where there is
    coverage, the colour is the former one."""
    empty = (A <= eps) & (h > eps)
    if not empty.any():
        return C
    C = C.copy()
    vl = ho[empty] if Co is not None else 0.0
    lies = Co[empty] if Co is not None else 0.0
    C[empty] = (lies * np.asarray(vl)[..., None] + c_[empty] * V[empty][:, None]) / np.maximum(np.asarray(vl) + V[empty], eps)[:, None]
    return C


def _on_gap(p_, hol, local, color, thickness, turbidity, Co):
    """Item 10, instrument 3: non-covering paint — the turbid share of the film covers with its own colour (the coverage), the rest darkens what lies
    at the showing through: both the paint of its own layer (Co — the answer) and what is under the layer (sk — the array of the skip of the layer). How much — is decided by
    the thickness of the film in this place."""
    T_ = skip_film(color, thickness, turbidity)
    p_[hol] = p_[hol] * T_[local]
    return None if Co is None else Co * T_


def _gap_behind_thickness(p_, hol, local, was, became):
    """Item 10, instrument 3 (3a-2): the brush has taken off or levelled the wet non-covering paint of a layer — its skip goes with the thickness:
    where the layer has become thinner, the lower one lightens, where thicker — darkens (the skip — a power of the thickness, `paint.skip_film`)."""
    share = np.where(was > 1e-6, clamp(became / np.maximum(was, 1e-6), 0.0, 2.0), 1.0)
    p_[hol] = np.power(p_[hol], share[local][..., None])


def _drains(V, low_side, runny=1.0):
    """Item 10, instrument 3: fluid (non-covering) paint flows down after the brush. Its own (3a-2): behind the pile it closes up — a slit
    of a hair wide draws together, the grooves of its own hairs level out (the thinner, the evener), the wide bands of the
    stroke remain. What lies: from the crests of the relief `low` it runs down into its pits — in a pit the layer is thicker, on a crest thinner. What is levelled is
    the thickness of the paint, the paint is the same amount; it does not flow past its own trace."""
    all_total = V.sum()
    exists = ((V > 0.0) | (_blur((V > 0.0) * 1.0) >= 0.5)) * 1.0
    even_const = _blur(V, CH_._KIND[5]) / np.maximum(_blur(exists, CH_._KIND[5]), 1e-6)
    V = V + (even_const - V) * exists * runny
    top = (low_side + V) * exists
    even_const = _blur(top, CH_._KIND[4]) / np.maximum(_blur(exists, CH_._KIND[4]), 1e-6)
    V2 = np.maximum(V + (even_const - top) * exists * (CH_._KIND[3] * runny), 0.0)
    return V2 * (all_total / max(V2.sum(), 1e-12))


def _sag(V, color, low_side, runny):
    """`_drains` for the film of a pass: paint has come into a drawn-together slit from the neighbours — and their colour (`color` is corrected in place)."""
    V2 = _drains(V, low_side, runny)
    pulled = (V2 > 0.0) & ~(V > 0.0)
    if pulled.any():
        color[pulled] = (np.stack([_blur(color[..., i] * V) for i in range(3)], axis=-1)[pulled]
                          / np.maximum(_blur(V)[pulled], 1e-9)[:, None])
    return V2


def _frame(a, field=0):
    """K4: the slices of the smallest rectangle with the mask `a`, widened by `field` px (within the array); None — the mask is empty."""
    ys, xs = np.flatnonzero(a.any(axis=1)), np.flatnonzero(a.any(axis=0))
    if not len(ys):
        return None
    return (slice(max(int(ys[0]) - field, 0), int(ys[-1]) + 1 + field), slice(max(int(xs[0]) - field, 0), int(xs[-1]) + 1 + field))


def _circle(a, R):
    """K4: the mask `a` widened by a circle of the radius `R` px (a pixel is in the answer if there is a pixel of the mask in the circle around it).
    Beyond the edge — empty. It is counted only around the mask: by a row — the distance to the nearest pixel of it, by a column — the chords of the
    circle."""
    result = np.zeros(a.shape, dtype=bool)
    Ri = int(R)
    frame = _frame(a, Ri)
    if frame is None:
        return result
    a = a[frame]
    H, Wd = a.shape
    far = min(Ri + 1, 255)
    if Ri:
        x = np.arange(Wd, dtype=np.int32)
        d = np.minimum(x - np.maximum.accumulate(np.where(a, x, -Wd - Ri - 2), axis=1),
                       np.minimum.accumulate(np.where(a, x, 2 * Wd + Ri + 2)[:, ::-1], axis=1)[:, ::-1] - x)
        d = np.minimum(d, far).astype(np.uint8 if Ri < 255 else np.int32)
    else:
        d = np.where(a, 0, 1).astype(np.uint8)
    b = np.full((H + 2 * Ri, Wd), far, dtype=d.dtype)
    b[Ri:Ri + H] = d
    part = result[frame]
    for dy in range(-Ri, Ri + 1):
        part |= b[Ri + dy:Ri + dy + H] <= int((R * R - dy * dy) ** 0.5)
    return result


def _meniscus(film, R):
    """K4: the film of fluid paint (the mask), closed up by a meniscus of the radius `R` px: without the film only the place remains where
    a circle of such a radius stands without touching it. A slit and a hole narrower than 2R close up wholly; a wedge between two edges is filled up to
    a concave arc of the radius R; past the common tangent of two edges and past the outer edge the paint does not go."""
    m = int(R) + 1
    frame = _frame(film, m)
    result = np.zeros(film.shape, dtype=bool)
    if frame is None:
        return result
    a = cover(film[frame], m)
    result[frame] = ~_circle(~_circle(a, R), R)[m:-m, m:-m]
    return result


def _pour(grain, where, passes=64):
    """K4: the connected pieces of the mask `where` in which there is at least one pixel of `grain` (the whole piece from it): passes by the rows and
    the columns — a segment of the mask touched by the grain is taken whole; not more than `passes` pairs of passes."""
    already = grain & where
    if not already.any():
        return already
    H, Wd = where.shape
    segments = []
    for axis in (1, 0):
        start_idx = np.cumsum(~where, axis=axis, dtype=np.int64)
        start_idx += (np.arange(H, dtype=np.int64)[:, None] * (Wd + 1)) if axis == 1 else (np.arange(Wd, dtype=np.int64)[None, :] * (H + 1))
        segments.append((start_idx, int(start_idx.max()) + 1))
    was = int(already.sum())
    for _ in range(passes):
        for start_idx, all_total in segments:
            already = where & (np.bincount(start_idx[already], minlength=all_total) > 0)[start_idx]
        became = int(already.sum())
        if became == was:
            break
        was = became
    return already


def _seam(own_paint, foreign_side, trace_own, trace_foreign, W):
    """K4: the place between the film of its own fluid stroke and a lying wet fluid film, which the paint closes up. It is decided not by a
    pixel but by the seam whole: along the zone where both edges are near, the paint closes up if the traces of the two brushes (where the pile reached
    the canvas) have come together close at least somewhere — from this place the meniscus goes along the whole seam and fills its pockets up to the width of
    two radii `_MENISCUS`; where the edges part as a wedge, the filling ends in a concave arc. A seam where the traces have not come together anywhere
    (the gap was left by the hand) stays a gap with edges, as they lay."""
    R = max(CH_._MENISCUS[0] * W, CH_._MENISCUS[1])
    both_sides = own_paint | foreign_side
    zone = _circle(own_paint, R + 1.0) & _circle(foreign_side, R + 1.0)
    meeting = _circle(trace_own | own_paint, 1.5) & _circle(trace_foreign | foreign_side, 1.5)
    if not (meeting & zone).any():
        return None
    seam = _pour(meeting, zone)
    slit = _meniscus(both_sides, R) & ~both_sides
    slit = _pour(seam, slit)   # the pocket of the seam is taken whole, and there where it has come away from one of the edges
   # a hole closed by paint on all sides (a hollow of the edge of one stroke against the edge of another) — not a wedge: outwards it is not
   # open, the paint goes into it from both shores for the length of the levelling `_EVEN`
    holes = _holes(both_sides | slit, max(CH_._EVEN * W, R))
    if holes is not None:
        slit |= _pour(_circle(foreign_side, 1.5), _pour(_circle(own_paint | slit, 1.5), holes))   # a hole of the seam: it has both shores
    return slit if slit.any() else None


def _holes(film, R):
    """K4: the holes of the film of fluid paint, closed by it on all sides (not open outwards, to the ground beyond the edge), — the part of them
    where a circle of the radius `R` px does not stand; None — there are none."""
    background = ~film
    edge = np.zeros_like(background)
    edge[0], edge[-1], edge[:, 0], edge[:, -1] = True, True, True, True
    holes = background & ~_pour(edge, background)
    if not holes.any():
        return None
    frame = _frame(holes, 2 * (int(R) + 1))   # the meniscus — only around the holes
    holes[frame] &= _meniscus(film[frame], R)
    return holes if holes.any() else None


def _level_seam(V2, exists, slit, nearby, foreign_side, r, W, share):
    """K4: the fluid paint of two shores spreads along the seam to a common level. Its own film (`V2`, the mask `exists` — with the seam
    `slit` already) and the lying one (`nearby`, the mask `foreign_side`, where its own stroke has not covered it) at the seam — one layer: it is levelled by the same three
    means as its own film, over a length of not less than the diameter of the meniscus (the paint passes a seam of such a width from two shores), by
    `share`. No dip is left in the seam: the level in it — common with the shores, the shores at the seam are as much lower; the paint in the layer is
    the same amount. It is counted only within the reach of the seam — a circle of one and a half such lengths around it, at the edge the force dies away. The answer: (its own film, how much the lying one has given — None, if nothing)."""
    rsh = max(r, int(np.ceil(2.0 * max(CH_._MENISCUS[0] * W, CH_._MENISCUS[1]))))
    sh_ = _frame(slit, 6 * rsh)
    e_, V = exists[sh_] > 0.0, V2[sh_]
    ch_ = foreign_side[sh_] & ~e_
    def thrice(a):
        return _box(_box(_box(a, rsh), rsh), rsh)
   # up to here the paint of the seam flows: a circle around the seam, not a square, and it dies away smoothly — there is no border along the axes of the canvas
    rk = max(1, rsh // 2)
    force = _box(_box(_box(_circle(slit[sh_], 1.5 * rsh) * 1.0, rk), rk), rk) * (e_ | ch_)
    U = np.where(e_, V, nearby[sh_] * ch_)
    Un = U + (thrice(U) / np.maximum(thrice((e_ | ch_) * 1.0), 1e-6) - U) * force * share
    Un = Un - force * U * ((Un.sum() - U.sum()) / max((force * U).sum(), 1e-12))   # the paint is the same amount: the remainder — to the same place, by the same force
    Un = np.maximum(Un, 0.0)
    V2 = V2.copy()
    V2[sh_] = np.where(e_, Un, V)
    ushlo = np.zeros(V2.shape)
    ushlo[sh_] = np.where(ch_, U - Un, 0.0)
    return V2, ushlo


def _even(V, color, W, share, tau, nearby=None, c_ryadom=None, touches=None, trace=None, paints=None):
    """Item 15: the layer of fluid covering paint behind the pile is levelled over a length of `_EVEN` widths of the brush (not less than 2 px) —
    three means over a square; the paint is the same amount, past its own film it does not flow. The pigment flows with it: the colour converges to the mean
    over the same length (`color` is corrected in place). A hole in its own film narrower than `_EVEN_SLIT` closes up (`_meniscus`). K4: with
    a lying wet fluid film of its own layer (`nearby` — its thickness, `c_nearby` — the colour, `trace` — the trace of the fluid brush in the layer,
    `touches` — the trace of its own pile) the stroke closes up by the seam whole (`_seam`) — its own paint runs into it at the levelling,
    the pigment in the seam — of both sides; the edge at the ground — where it has landed."""
    r = max(2, int(round(CH_._EVEN * W)))
    own_paint = V > 0.69 * tau   # the film that covers at least half; a sparse rim thinner than that lies as it has landed
    n = max(2, int(round(CH_._EVEN_SLIT * W)))   # a hole in its own film not wider than this closes up; the edge of the film — where it was
    exists = _meniscus(own_paint, 0.5 * n)
    holes = _holes(exists, max(CH_._EVEN * W, CH_._MENISCUS[1]))   # a hole inside its own film: the paint goes into it from all sides for the length of the levelling
    if holes is not None: exists |= holes
    foreign_side = ((nearby > 0.69 * tau) & (trace > 0.5)) if nearby is not None and trace is not None else None   # fluid with fluid: without the trace of a fluid brush the lying stroke — not a shore
    slit = _seam(own_paint, foreign_side, touches > CH_._MENISCUS[2], trace > CH_._MENISCUS[2], W) if foreign_side is not None and foreign_side.any() else None
    if slit is not None:
        exists = exists | slit
        n = max(n, int(np.ceil(max(CH_._MENISCUS[0] * W, CH_._MENISCUS[1]))))
    exists = exists * 1.0
    def thrice(a):
        return _box(_box(_box(a, r), r), r)
    weight = np.maximum(thrice(exists), 1e-6)
    V2 = V + (thrice(V * exists) / weight - V) * exists * share
    V2 = np.where(exists > 0.0, V2 * ((V * exists).sum() / max((V2 * exists).sum(), 1e-12)), V)
    ushlo = None
    if slit is not None: V2, ushlo = _level_seam(V2, exists, slit, nearby, foreign_side, r, W, share)
    if exists.any():
   # the paint converges together with the pigment: the tone of the strands and the foreign paint in the slit converge to a common one (in the pigment state);
   # it is counted only in the frame of the film and only by it
        rc = max(r, int(round(CH_._EVEN_TONE * W)))   # paint mixed with oil of one tone: the tone converges over the whole width of the brush
        rm = _frame(exists > 0.0, rc)
        where, ves_c, col = exists[rm] > 0.0, (V * exists)[rm], color[rm]
        if paints is not None:
            _tone_pick(col, where, ves_c, V2[rm], paints, rc, r, share)
        else:
            ks = np.zeros((2 * BANDS,) + where.shape)
            ks[:, where] = (to_ks(col[where]) * ves_c[where][:, None]).T
            c_ = from_ks(_box_color(_box_color(ks, rc), rc)[:, where].T / np.maximum(_box(_box(ves_c, rc), rc)[where], 1e-9)[:, None])
   # a share of its own paint has stayed in place, the rest has flowed in with the common tone: into a drawn-together hole (there was no own paint,
   # the pixel has no colour) the paint comes with its pigment whole
            remaining = (V[rm][where] * (1.0 - share))[:, None]
            came = np.maximum(V2[rm][where][:, None] - remaining, 0.0)
            col[where] = (col[where] * remaining + c_ * came) / np.maximum(remaining + came, 1e-12)
        if slit is not None:
   # paint has come into the seam from both shores: the pigment — of its own film and of the neighbouring one by the thickness at the shores (at every shore —
   # its paint near the seam, the two shores are mixed by the pigment)
            sh_ = _frame(slit, n)
            shch_, v_s, v_ch, col = slit[sh_], V2[sh_] * own_paint[sh_], nearby[sh_] * foreign_side[sh_], color[sh_]
            m_s, m_ch = _box(v_s, n)[shch_][:, None], _box(v_ch, n)[shch_][:, None]
            c_s = _box_color(np.moveaxis(col * v_s[..., None], -1, 0), n)[:, shch_].T / np.maximum(m_s, 1e-9)
            c_ch = _box_color(np.moveaxis(c_ryadom[sh_] * v_ch[..., None], -1, 0), n)[:, shch_].T / np.maximum(m_ch, 1e-9)
            col[shch_] = from_ks((to_ks(c_s) * m_s + to_ks(c_ch) * m_ch) / np.maximum(m_s + m_ch, 1e-9))
    return V2, ushlo


def _shares_paints(c_, paints):
    """K7a: the shares of the paints of the set in the colour of a pixel (N, 3) -> (N, n), summing to 1. The raster lays the paints into a pixel in the linear
    colour, and the colour of a pixel — their weighted sum: the shares — that mixture of the paints of the set which is nearest to the colour of the pixel
    (the least squares, no negative shares). There is no threshold of "whose paint": a pixel at the joint of bands carries both."""
    k_ = np.asarray(paints, np.float64)
    u = (c_ - k_[-1]) @ np.linalg.pinv((k_[:-1] - k_[-1]).T).T
    w = np.maximum(np.concatenate([u, 1.0 - u.sum(1, keepdims=True)], axis=1), 0.0)
    return w / w.sum(1, keepdims=True)


def _tone_pick(col, where, V, V2, paints, rc, r, share):
    """K7, K7a: the pigment of the fluid film of a set in several paints (`col` is corrected in place; `where` — the film, `V` — the paint before
    the levelling, `V2` — after). The film levels the thickness, and the pigment goes only with the paint. A pixel carries the shares of the paints of the set
    (`_shares_paints`), and the paint of every band is mixed with oil by itself: its tone (the difference from the loaded colour) converges
    to the common one over the length `r_c` by its own paint, the shares in the pixel — as they have landed. What lay, lies in place; into a groove and a slit
    (`V2` > `V`) the surplus of the neighbours (`V` > `V2`) flows with its shares of the paints: it spreads over the film in circles (three means
    in a row, the radius from step to step twice bigger, in sum not farther than the length of the levelling `r`), and the place where the paint arrives takes it from what has come — the nearer
    shore is in time first. At the joint of bands both paints converge and are mixed by the pigment."""
    exists, n, k_ = where & (V > 0.0), len(paints), np.asarray(paints, np.float64)
    w = np.zeros((n,) + where.shape)
    w[:, exists] = _shares_paints(col[exists], k_).T
    δ = np.zeros(col.shape)
    δ[exists] = col[exists] - w[:, exists].T @ k_
    a = np.zeros((4 * n,) + where.shape)   # per paint: its tone by its thickness (3) and the thickness
    for q in range(n):
        a[4 * q:4 * q + 3], a[4 * q + 3] = np.moveaxis(δ, -1, 0) * (w[q] * V), w[q] * V
    b = _box_color(_box_color(a, rc), rc)
    def tone(q, m_):
        return k_[q] + (b[4 * q:4 * q + 3, m_] / np.maximum(b[4 * q + 3, m_], 1e-12)).T
    own = np.zeros(col.shape)
    own[exists] = col[exists] - δ[exists] * share + sum((tone(q, exists) - k_[q]) * w[q][exists][:, None] for q in range(n)) * share
    remaining, came = np.minimum(V, V2) * exists, np.maximum(V2 - V * exists, 0.0) * where
    excess, waits, landed = w * (np.maximum(V - V2, 0.0) * exists), came.copy(), np.zeros(w.shape)
    put2, ρ = 0.0, 1
    while True:
        put2 += ρ * (ρ + 1.0)   # three means of the radius ρ spread the paint over √(ρ(ρ+1)) px; the steps are added by squares
        if waits.max() <= 1e-12 or put2 > max(r * r, 2.0): break
        excess = _box_color(_box_color(_box_color(excess, ρ), ρ), ρ) * where
        all_total = excess.sum(0)
        taken_count = np.minimum(waits, all_total) / np.maximum(all_total, 1e-300)
        landed += excess * taken_count
        excess *= 1.0 - taken_count
        waits -= taken_count * all_total
        ρ *= 2
    landed += w * waits   # what the surplus of the neighbours has not covered — the own paint of this place
    waits = waits * ~exists   # a bare place further than the length of the levelling: the paint — the one that has come, and if there is none — the one around at the length of the tone
    if (waits > 1e-12).any():
        around = np.where(landed.sum(0) > 0.0, landed, b[3::4])
        landed += around / np.maximum(around.sum(0), 1e-300) * waits
    came = landed.sum(0)
    col[exists] = own[exists]
    m_ = where & (came > 0.0)   # only the place where the paint has come is mixed by the pigment
    ks = to_ks(clamp(own[m_], 0.0, 1.0)) * remaining[m_][:, None]
    for q in range(n):
        ks += to_ks(clamp(tone(q, m_), 0.0, 1.0)) * landed[q][m_][:, None]
    col[m_] = from_ks(ks / (remaining + came)[m_][:, None])


def _box_color(a, r):
    """`_box` for a field (channels, H, W) — all the channels at once, the same numbers."""
    k = 2 * r + 1
    C, H, Wd = a.shape
    b = np.zeros((C, H + k, Wd))
    b[:, r + 1:r + 1 + H] = a
    c = np.cumsum(b, axis=1)
    a = (c[:, k:] - c[:, :-k]) / k
    b = np.zeros((C, H, Wd + k))
    b[:, :, r + 1:r + 1 + Wd] = a
    c = np.cumsum(b, axis=2)
    return (c[:, :, k:] - c[:, :, :-k]) / k


def _relief_film(V, thick, bor):
    """Fluid paint flows down (item 5): the fine relief of the grooves after the brush is smoothed, the thick one holds the crest. What flows down is the oil,
    and not the pigment (5v): the relief is evener, but the showing through of the lower layer at the bottom of a groove and its tone — as they have landed. Past the edge of the trace the paint
    does not flow: the smoothing goes only over what is painted."""
    if not (thick < _BOR_RASTEK[1] and bor is not None):
        return V
    is_V = (V > 0.0) * 1.0
    return V + (_blur(V, 2) / np.maximum(_blur(is_V, 2), 1e-6) - V) * is_V * (_BOR_RASTEK[0] * (1.0 - thick / _BOR_RASTEK[1]))


def _edge_slope(exists, thinner):
    """v4, 5v: the share of the thickness of the film at its edge (the mask `exists`) — a smoothstep by the distance to the edge inwards into the film over the length
    `numbers._RIM_MM` in mm; None — the slope is shorter than a pixel or there is no edge."""
    m_ = float(thinner or 0.0)
    L = (CH_._RIM_MM[0] + (CH_._RIM_MM[1] - CH_._RIM_MM[0]) * m_ ** CH_._RIM_MM[2]) * 8.0 * CH_._MM
    if L <= 1.0 + 1e-9 or not exists.any() or exists.all():
        return None
    from scipy.ndimage import distance_transform_edt
    t = clamp((distance_transform_edt(exists) - 0.5) / L, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _rim(V_r, thinner, underfill=None):
    """v4, 5v: the edge of the film of a pass — not a drop into a pixel: the relief of the film at the edge falls to zero over the length `numbers._RIM_MM` in mm
    (thick — sharply, fluid — softly, by the thinner), a smoothstep by the distance to the edge inwards into the film: a step of the height of the film
    becomes a slope of the same height. The oil of the edge goes into the stroke, past the edge it does not flow; the pigment (the colour and the coverage)
    lies as it has landed. v4, 5d: and over the wet paint of its own layer — by the same slope (`_merged` did not take off a 1 px drop: a pale
    thread along the contour of every stroke with a thinner, the stand's diagnosis of the crests of the slide). v4, 5d-2: over the wet paint only that
    which stands above the former surface falls away by the slope: `underfill` — how much wet paint under the stroke has decreased (taken by the brush,
    displaced, gone into the seam); the film fills that much up to the level without a slope — otherwise there is a hollow at the edge over the wet, and a fluid
    filling in rows sews every row with a seam. Over the dry `underfill` 0 — as in 5v. Shorter than a pixel — as it was."""
    slope = _edge_slope(V_r > 0.0, thinner)
    if slope is None:
        return V_r
    V2 = V_r * slope
    return V2 if underfill is None else V2 + (V_r - V2) * clamp(underfill / np.maximum(V_r, 1e-9), 0.0, 1.0)


def _mix_in(V, kneaded_in, c_nov, Co, eps):
    """The film of a pass with the lying wet paint kneaded in place: (the thickness that paints, its colour) — taken out of
    `put_stroke` as it was (5v)."""
    M = V if kneaded_in is None else V + kneaded_in
    c_verh = c_nov
    if kneaded_in is not None:
        mixture = kneaded_in > 1e-5
        if mixture.any():
            c_verh = c_nov.copy()
            share_new = V[mixture] / (M[mixture] + eps)
            c_verh[mixture] = from_ks(to_ks(Co[mixture]) * (1.0 - share_new)[:, None] + to_ks(c_nov[mixture]) * share_new[:, None])
    return M, c_verh


def _runny(V, color, W, even_const, tau, low_side, nearby=None, c_ryadom=None, touches=None, trace=None, paints=None):
    """Item 15, the field of a pass `even_const`: the fluid covering paint (loaded thick, with oil) closes up behind the pile into an even layer —
    the slits and the grooves of its own hairs and the bands of the strands are drawn together by the paint of the neighbours (`_level_seam`); past its own film it does not flow —
    the edge as it has landed. The relief of the layers under its own (`low` — the share of it seen through the upper layer, the grooves of the underpainting) it
    fills: in a pit the layer is thicker, on a crest thinner. The answer: (the pigment of the film, its relief)."""
    (V, ushlo), V_r = _even(V, color, W, even_const, tau, nearby, c_ryadom, touches, trace, paints), None
    V_r = V
    if np.ndim(low_side):
        exists = (V > 0.0) * 1.0
        V_r = np.maximum(V - (low_side - _blur(low_side * exists, 6) / np.maximum(_blur(exists, 6), 1e-6)) * exists * even_const, 0.3 * V)
    return V, V_r, ushlo


def _close_seam(V_r, low_side, dry_flag, runny_factor, thinner=0.0):
    """F-2: the fluid film of a pass (`V_r` — its relief) over dry lying paint flows into the hollows of its relief: `low` —
    the surface under the film (the lying paint of its own layer and of the layers below), nobody touches it. The film itself flows: from the place
    where its top (`low` + the film) is higher, to a neighbour where it is lower — and the readier, the thicker it is (`_CLOSE[0]`, the cube): the film in a
    hair holds to the relief, a thick one spreads to the level. A place gives only what it has: from a crest above the
    film it comes off whole, and the crest stands as it stood — a thick pass holds the relief, the ripple of fine writing drowns. The paint is
    the same amount, past its own trace it does not flow; the slope of the edge of the film (`_rim`, by the thinner) — its equilibrium form: to the edge
    the film does not flow down and does not stand up as a wall. `dry` — the share of the dry in what lies under the film (over the wet of its own layer — as
    it was); `fluid` — 0–1 (`even_const`, the thinner): how much time the film has before it sets. The pigment (the colour, the coverage)
    lies as it has landed."""
    V0, step_count, dt, degree, ceiling = CH_._CLOSE
    n = int(min(np.ceil(step_count * float(runny_factor) * CH_._MM ** 2), ceiling))
    exists = V_r > 0.0
    frame = _frame(exists & (dry_flag > 0.0), 2)
    if n <= 0 or frame is None:
        return V_r
    slope = _edge_slope(exists, thinner)
    V, b, m_ = V_r[frame].copy(), low_side[frame], exists[frame]
    e = None if slope is None else np.maximum(slope[frame], 0.05)
    along_x, along_y = m_[:, 1:] & m_[:, :-1], m_[1:] & m_[:-1]   # it flows only over its own trace
    for _ in range(n):
        s = b + V if e is None else b + V / e   # the top of the film, as if there were no slope of the edge
        podv = np.minimum(V / V0, 1.0) ** degree * dt
        if e is not None: podv = podv * e
        dx, dy = (s[:, :-1] - s[:, 1:]) * along_x, (s[:-1] - s[1:]) * along_y   # > 0 — it flows to the right, downwards
        to_right, left_dir = np.maximum(dx, 0.0) * podv[:, :-1], np.maximum(-dx, 0.0) * podv[:, 1:]
        down, up = np.maximum(dy, 0.0) * podv[:-1], np.maximum(-dy, 0.0) * podv[1:]
        ushlo = np.zeros_like(V)
        ushlo[:, :-1] += to_right; ushlo[:, 1:] += left_dir; ushlo[:-1] += down; ushlo[1:] += up
        share = np.minimum(V / np.maximum(ushlo, 1e-12), 1.0)   # a place does not give more than it has
        to_right, left_dir, down, up = to_right * share[:, :-1], left_dir * share[:, 1:], down * share[:-1], up * share[1:]
        V[:, :-1] += left_dir - to_right; V[:, 1:] += to_right - left_dir
        V[:-1] += up - down; V[1:] += down - up
    result = V_r.copy()
    result[frame] = V_r[frame] + (np.maximum(V, 0.0) - V_r[frame]) * clamp(dry_flag[frame], 0.0, 1.0)
    return result * (V_r.sum() / max(float(result.sum()), 1e-12))


def _trace_runny(layer, hol, even_const, trace, alpha):
    """K4: the trace of the fluid brush in a layer (`Layer.runny`) — by it the next fluid stroke will find this one: where the pile of a stroke with `even_const`
    reached the canvas and where its paint has landed. Non-fluid paint that has landed on top erases the trace by its own coverage."""
    if even_const:
        if layer.runny is None: layer.runny = np.zeros(layer.thickness.shape, np.float32) if isinstance(layer.thickness, np.ndarray) else Tiles(layer.thickness.shape)
        layer.runny[hol] = np.maximum(layer.runny[hol], trace)
    else:
        layer.runny[hol] = layer.runny[hol] * (1.0 - alpha)


def _merged(h, w, V, even_const):
    """Item 15: with lying wet paint of its own layer nearby the fluid one grows together — the step at the seam of two strokes flows down."""
    seam = (_blur((V > 0.0) * 1.0, CH_._EVEN_SEAM) > 0.02) * (h > 1e-9) * clamp(w * 2.0 - 1.0, 0.0, 1.0)
    return h + (_blur(h * seam, CH_._EVEN_SEAM) / np.maximum(_blur(seam, CH_._EVEN_SEAM), 1e-6) - h) * seam * even_const


def _covers(M, tau, turbidity):
    """Item 10, instrument 3: the thickness with which a non-covering film covers with its own colour — its turbid share; in a film thinner than
    the covering thickness `tau` it covers weaker than its share: the grains of the pigment in one layer do not close up; in a thick place (a clot
    of a dry brush, an impasto layer) they close up, and the paint covers (3a-2)."""
    return M * turbidity * clamp(M / tau, 0.0, 1.0) ** (CH_._KIND[6] * (1.0 - turbidity))


def _levels_wet(h, w, even_map, to_even):
    """F-3: with what force the brush levels the lying paint of its own layer under itself (the field) and where it stands dry (the share, the field).
    Only what is wet moves. A bump the brush cuts off by its wetness `w` (at a crust `grab` — by the mobile share): a dried one
    stands. A hollow and a bare place next to it the brush floods with what it has driven off the paint around — by the wetness of the paint in the window
    of levelling (weighted by the thickness): among the dry there is nothing to flood with. Over wet paint (`w` = 1) — the numbers are the same as before F-3."""
    wet = _box(_box(h * w, 8), 8)
    w_around = clamp(np.divide(wet, even_map, out=np.zeros_like(even_map), where=even_map > 0.0), 0.0, 1.0)
    return (CH_._EVENS[0] + CH_._EVENS[1] * w) * np.where(to_even > 0.0, w_around, w), np.where(h > 1e-9, 1.0 - w, 0.0)


def _carries_wetness(h_to, h_after, w, sch, C, A, wiped=False):
    """"Palette knife", the first row: the paint that a stroke has driven from one place to another carries the wetness and the grip of the place
    it has come from. From where — the paint that has decreased in the same window in which the brush levels (two boxes of 8 px): its wetness
    and grip, weighted by the decreased thickness. Before, what arrived was written with the wetness of the place of arrival — on the bare ground 0:
    wet paint driven onto the ground next to it counted as dry, and it had no colour at all (the colour of a pixel without coverage — what has
    remained in the array: the next stroke mixed it into its own film). What has arrived carries the colour to where there was no coverage; where
    its own paint with a coverage lies, its colour is the former one. Where nothing has arrived — as it was. The answer: the wetness, the grip, the colour.
    Z-1: at a wiped brush (`wiped`) what has arrived carries the colour also to where there is almost no coverage (not more than `_BEZ_CVETA`:
    a thickness without pigment — the flowed relief of former strokes, the colour in the array random, up to black), and to where in the window
    nothing has decreased (the brush has taken the rest of the volume over all the wet paint under itself) — the mean colour of what has decreased over
    the whole stroke, as the wetness and the grip: without a colour (black, the colour of an empty place of a layer) the film does not lie. Other brushes —
    as it was."""
    came = np.maximum(h_after - h_to, 0.0)
    if not (came > 0.0).any():
        return w, sch, C
    ushlo = np.maximum(h_to - h_after, 0.0)
    ob = _box(_box(ushlo, 8), 8)
    all_total = float(ushlo.sum())
    w0, s0 = (float((ushlo * w).sum()) / all_total, float((ushlo * sch).sum()) / all_total) if all_total > 1e-12 else (1.0, 0.0)
    exists = ob > 1e-9 * max(float(ob.max()), 1e-30)
    w_hist = np.where(exists, _box(_box(ushlo * w, 8), 8) / np.where(exists, ob, 1.0), w0)
    s_ist = np.where(exists, _box(_box(ushlo * sch, 8), 8) / np.where(exists, ob, 1.0), s0)
    remaining = h_to - ushlo
    znam = np.maximum(h_after, 1e-12)
    bare = (came > 0.0) & (A <= 1e-6) & exists
    if C is not None and bare.any():
        C = C.copy()
        C[bare] = np.moveaxis(_box_color(_box_color(np.moveaxis(C * ushlo[..., None], -1, 0), 8), 8), 0, -1)[bare] / ob[bare][:, None]
    if wiped and C is not None and all_total > 1e-12:
        almost = (came > 0.0) & (A <= CH_._BEZ_CVETA) & ~bare
        if almost.any():
            hist = np.where(exists[..., None], np.moveaxis(_box_color(_box_color(np.moveaxis(C * ushlo[..., None], -1, 0), 8), 8), 0, -1) / np.where(exists, ob, 1.0)[..., None], (C * ushlo[..., None]).sum(axis=(0, 1)) / all_total)
            C = C.copy() if not bare.any() else C
            C[almost] = hist[almost]
    return (np.where(came > 0.0, clamp((w * remaining + w_hist * came) / znam, 0.0, 1.0), w),
            np.where(came > 0.0, clamp((sch * remaining + s_ist * came) / znam, 0.0, 1.0), sch), C)


def _knife(layer, path, k_, W, H, clean, mt, tau, paints, touch, grain, under, take, ho, Ao, wo, conv, Co, local, hol, frame, record, opacity, turbidity, skip, measure, why, X, Y):
    """"Palette knife": a stroke of the knife (`knife.stroke_t_knife`) — into the layer. The knife cuts off the wet above the edge, drags it in a roll along the stroke, lays it into
    the empty under the edge, squeezes rolls past the ends of the edge and leaves a lump where it has torn off; it does not crush the hard (the grain, the layers below,
    what is dried in its own layer). Here — only the writing: the coverage, the colour, the thickness, the wetness and the grip of the layer."""
    bx0, by0, bw, bh = frame
    low_side = np.zeros((bh, bw))
    if grain is not None:
        low_side = low_side + grain(bx0, by0, bx0 + bw, by0 + bh)[0]
    for ns in under:
        low_side = low_side + take(ns.thickness)
    r_ = stroke_t_knife(path, W, H, clean, mt, paints, k_.touch if touch is None else touch, low_side, ho, wo, conv, Co, frame, widths=k_.supply, field=_FIELD - 1.0)
    if r_ is None or (r_['removed'] <= 0.0 and not r_['V'].any()):
        return _empty(why, 'pressure' if r_ is None and not clean else 'clean' if clean else 'empty', X, Y)
    eps = 1e-9
    coverage_from = lambda h: 1.0 - np.exp(-np.maximum(h, 0.0) / tau)   # noqa: E731
    V, c_, h1 = r_['V'], r_['c_'], r_['h']
   # where the wet film has been cut off — what is under it opens (as at the brush)
    A1 = Ao * clamp(coverage_from(h1) / np.maximum(coverage_from(ho), 1e-6), 0.0, 1.0) ** 0.7
    C1 = np.zeros((bh, bw, 3)) if Co is None else Co + (r_['c_meshano'] - Co) * r_['mixed'][..., None]
    alpha = coverage_from(V if turbidity >= 1.0 else _covers(V, tau, turbidity)) * opacity
    C_wet = C1
    if turbidity < 1.0: C1 = _on_gap(skip(), hol, local, c_, V * opacity, turbidity, C1)
    A_new = alpha + A1 * (1.0 - alpha)
    C_new = (C1 * (A1 * (1.0 - alpha))[..., None] + c_ * alpha[..., None]) / np.maximum(A_new, eps)[..., None]
    h_new = h1 + V
    w_new = np.where(h_new > eps, (r_['w'] * h1 + r_['wV'] * V) / np.maximum(h_new, eps), 0.0)
    sch_new = np.where(h_new > eps, (r_['sch'] * h1 + r_['shV'] * V) / np.maximum(h_new, eps), 0.0)
    if layer.skip is not None: _gap_behind_thickness(layer.skip, hol, local, ho, h1)
    layer.color[hol] = _color_without_coverage(C_new, A_new, h_new, C_wet, h1, c_, V, eps)[local]
    layer.coverage[hol] = A_new[local]
    layer.thickness[hol] = np.maximum(h_new[local], 0.0); layer.wetness[hol] = clamp(w_new[local], 0.0, 1.0); layer.grip[hol] = clamp(sch_new[local], 0.0, 1.0)
    if layer.runny is not None: _trace_runny(layer, hol, 0.0, np.maximum(r_['touch'], V > 0.0)[local], alpha[local])
    k_._picked = r_['supply']
    if measure is not None: measure(dict(alpha=alpha[local], touch=r_['touch'][local], laid=float(V[local].sum()), wet_data=None if r_['wet_data'] is None else r_['wet_data'][local], removed=r_['removed'], on_knife=r_['on_knife'], x=path['x'], y=path['y'], W=W, angle=(record[0], record[1])))
    return record


   # pass
def _narrow(W):
    """Item 10: how many times the brush is narrower than 16 px (`_SHARP[0]`) (1 — not narrower): by so much finer is its edge over the wet — otherwise
    a brush of 3–6 px is all "edge" and gives no paint of its own over the wet."""
    return min(W / CH_._SHARP[0], 1.0)


def _noise_field(rng, a, b, step):
    """N-2: a smooth field (len(a), len(b)) on the plane (a, b) — nodes about `step` of the same units apart on a lattice rotated
    by a random angle (without axes: the edges of the spots lie on no straight line either along the stroke or across it), the mean 0, the spread ~1."""
    step = max(float(step), 1e-3)
    f_ = rng.uniform(0.0, np.pi)
    A, B = np.asarray(a, float)[:, None], np.asarray(b, float)[None, :]
    if not A.size or not B.size:
        return np.zeros((A.shape[0], B.shape[1]))   # a brush in one crest: there is no field between the crests (the leading ones are 0)
    u = (A * np.cos(f_) - B * np.sin(f_)) / step
    v = (A * np.sin(f_) + B * np.cos(f_)) / step
    u, v = u - u.min() + rng.random(), v - v.min() + rng.random()
    nodes = rng.standard_normal((int(u.max()) + 2, int(v.max()) + 2))
    iu, iv = u.astype(np.intp), v.astype(np.intp)
    fu, fv = u - iu, v - iv
    fu, fv = fu * fu * (3.0 - 2.0 * fu), fv * fv * (3.0 - 2.0 * fv)
    return ((nodes[iu, iv] * (1.0 - fv) + nodes[iu, iv + 1] * fv) * (1.0 - fu)
            + (nodes[iu + 1, iv] * (1.0 - fv) + nodes[iu + 1, iv + 1] * fv) * fu) * 1.6


def _threshold_tuft(with_, k_, path, W, sharp, ss):
    """N-2: the threshold of the touch of the crests (N, nr) of a round brush set on a place. A tuft in a section is a circle of hairs: along
    the imprint (`path._imprint_tuft`, the pressure on it is the one the hand has given) go not the same hairs but the rows of the tuft.
    A hair is touching if it reaches the canvas at its distance ρ from the axis of the tuft in the circle (the threshold `_A_PRESSURE`·ρ^1.15, as at a
    crest across), and if it is in the tuft: beyond the circle of the opened tuft only the tips go — each with its own length.
    The lengths — a field over the circle (a strand — a spot, a hair — the grain), and not along a crest over the whole imprint: along a stroke the strand is the same one
    over the whole length, at a jab in a straight band it would lie as a facet and a slit. The chance — its own stream from the seed: the former ones are not shifted."""
    from scipy.special import ndtr
    rng = np.random.default_rng(np.random.SeedSequence(ss.entropy, spawn_key=tuple(ss.spawn_key) + (0x4E2,)))
    resp_ = _pointed(W, sharp)
    A_ = _A_PRESSURE * (1.0 - CH_._SHARP[5] * resp_)
    pressure = float(path['p'].max())
    reaches = min(max((pressure - 0.04) / A_, 0.0) ** (1.0 / 1.15), 1.0)
    L = max(float(path['L']), 1e-6) / supply_fringe(W)   # the length of the circle of the tuft (`path._imprint_tuft`: the path with a margin for the fringe)
    along = path['s'] - 0.5 * float(path['L'])   # px from the middle of the imprint
    d = along / (0.5 * L) * reaches   # in the radii of the tuft
    ρ = np.sqrt(d[:, None] ** 2 + with_.dist[None, :] ** 2)
    step = max(float(np.median(2.0 * with_.halfwidth)), 1.0)
    width_strands = max(5.0 * CH_._MM, W * (0.30 - 0.12 * k_.clumps))
    along_stroke = along * (0.5 * W) / (0.5 * L) * max(reaches, 1e-3)   # the rows of the tuft — in px of its section, as the crests across
    strand = ndtr(_noise_field(rng, along_stroke, with_.center, _JAB_TUFT[0] * width_strands))
    hair_single = ndtr(_noise_field(rng, along_stroke, with_.center, _JAB_TUFT[1] * step))
    force = k_.clumps
    threshold = A_ * ρ ** 1.15 + k_.spread_lengths * (_JAB_TUFT[4] * (strand ** 1.2) * (0.25 + 0.75 * force) + 0.14 * hair_single ** 1.5)
    threshold = threshold - threshold.min() + 0.04
   # where the tuft ends: every hair has its own tip — the fringe. A crest touches if its inner edge is in the tuft;
   # the samples of the profile beyond the circle lay no paint (`mask`): otherwise the outermost crest laid a straight facet √(R·the width of the crest) long
    tips = _noise_field(rng, along_stroke, with_.u, step)
    krai_m = 1.0 + _JAB_TUFT[2] * tips                         # (N, nm)
    r_vn = clamp((np.abs(with_.center) - with_.halfwidth) / (0.5 * W), 0.0, None)
    _vn = np.sqrt(d[:, None] ** 2 + r_vn[None, :] ** 2)
    krai_g = np.stack([krai_m[:, with_.ridge_center == q].min(axis=1) for q in range(with_.nr)], axis=1)
    threshold = threshold + 4.0 * clamp((_vn - krai_g) / 0.04, 0.0, 1.0)
    rho_m = np.sqrt(d[:, None] ** 2 + (with_.u / (0.5 * W))[None, :] ** 2)
   # the groove of a hair — a dash: along the imprint go different hairs, every tip presses in its own way (N, nv)
    leading = (with_.center[1:] + with_.center[:-1]) * 0.5
    dashes = clamp(0.5 + _noise_field(rng, along_stroke, leading, _JAB_TUFT[3] * step), 0.0, 1.0)
   # the burden of the hairs: along a stroke a strand carries the same over the whole stroke (`strands._composition`, `burden`), at a jab the rows of the tuft are different
   # hairs: the burden goes as a field over the circle with the same spread (a strand, a hair), otherwise the crests lie in bands across the spot
    burden = np.exp(0.30 * force * _noise_field(rng, along_stroke, with_.u, _JAB_TUFT[0] * width_strands) + 0.14 * _noise_field(rng, along_stroke, with_.u, step))
    return threshold, _Tuft(clamp((krai_m - rho_m) / 0.03 + 0.5, 0.0, 1.0), dashes, burden / burden.mean())


class _Withoutlayer:
    """K-14b: a layer for the dry count of the lines (`stroke_lines`): there is no wet, the canvas has no edges."""
    _wet = False


def linii_hoda(points, k_, seed, load=None, touch=None, hand=False):
    """K-14b: the lines by which a stroke of a tuft brush will lie (`Brush.gaps` > 0) — one per tuft that will touch the
    canvas: [the length of the touch px, the width of the tuft px, the pressure of the tuft above its threshold of touch (the mean along the line)]. The same count
    of the path, of the composition of the brush and of the touch as at `put_stroke` with these points, this brush (in px of the canvas) and this seed, up to the first
    reading of the canvas: it lays and changes nothing. How much paint will be enough for a tuft is not visible here: the line — where it touches.
    At a brush with a solid pile — an empty list. The journal writes them into the row of the stroke by the field "lines", they are read by the mirror of
    sameness (`sameness.py`)."""
    if getattr(k_, 'tufts', 0.0) <= 0 or k_.shape == 'palette_knife':
        return []
    response = []
    put_stroke(_Withoutlayer, points, [(np.full(3, 0.5), 1.0)], k_, seed, load=load, touch=touch, window=(0, 0, 10 ** 9, 10 ** 9), hand=hand, lines=response)
    return response


def _lines_tufts(lines, with_, touch_map, reserve, ds):
    """K-14b: the lines of a stroke by the tufts (`stroke_lines`): a tuft touches where at least one of its crests touches."""
    for j in range(with_.ns):
        g_ = np.nonzero((with_.strand == j) & (with_.exists > 0))[0]
        if not len(g_):
            continue
        lies = touch_map[:, g_].max(axis=1) > 0.5
        if lies.sum() * ds < 1.0:
            continue
        lines.append([round(float(lies.sum() * ds), 1), round(float(2.0 * with_.halfwidth[g_].sum()), 1),
                      round(float(reserve[:, g_].max(axis=1)[lies].mean()), 2)])
    return None


def _imprint_tufts(with_, path, reserve, T_, ss):
    """K-14b: a jab with a brush of tufts (`strands._tufts`) — every tuft lays its own imprint, and not all at once a band along the
    path. The path of a jab — the thickness of the imprint `T` (`thickness_jab`) and the spending of the tips under the pressure (`path._imprint_tuft`).
    K-14b-2: a tuft that has touched the canvas lies with all its thickness `T`, as a flat one lies (a clump — a spot, and not a
    speck: before K-14b-2 the thickness did not go along the length of the imprint); above it — the spending of the tips of this tuft: the more it has
    of pressure above the threshold of touch (a long tuft, the middle of a fan), the more it has bent and the longer it has lain. A fan
    in one row has no thickness — a dash of one spending, as it was. The place of the imprint within the thickness of the brush — its own: the tufts stick out
    forward and back at random (its own stream of the chance). The answer — the multiplier of the touch (N, nr)."""
    rng = np.random.default_rng(np.random.SeedSequence(ss.entropy, spawn_key=tuple(ss.spawn_key) + (7714,)))
    s, L = path['s'], path['L']
    weight = np.maximum(with_.exists, 1e-9)
    rec = np.bincount(with_.strand, weights=reserve.max(axis=0) * weight, minlength=with_.ns) / np.bincount(with_.strand, weights=weight, minlength=with_.ns)
    share = clamp(rec / max(float(rec.max()), 1e-6), 0.0, 1.0)
    consumption = np.maximum((L - T_) * share, 1.5)
    length = T_ + consumption
    spot = 0.5 * L + (rng.random(with_.ns) - 0.5) * np.maximum(L - length, 0.0) * (T_ / max(L, 1e-6) if T_ > 0 else 0.0)
   # the hairs of a tuft are not all of one length: a crest has its own spending, shorter than the tuft's, and not exactly in its place (the imprint of a tuft is not a bar)
    dlina_g = T_ + consumption[with_.strand] * (0.55 + 0.45 * rng.random(with_.nr))
    mesto_g = spot[with_.strand] + (rng.random(with_.nr) - 0.5) * (length[with_.strand] - dlina_g)
    return _window_along(s[:, None], (mesto_g - 0.5 * dlina_g)[None, :], (mesto_g + 0.5 * dlina_g)[None, :], 1.5)


_NO_HAIR = 1e3   # K-14b: the threshold of the touch of a crest in the gap between the tufts (`strands._tufts`): the pressure does not reach it


def _from_lower(threshold, with_):
    """The thresholds of the touch of the crests (N, nr) — from the lowest one at this step of the path (it touches at a pressure of 0.04). K-14b: in
    the gap between the tufts there is no hair — nothing touches the canvas there, whatever the pressure."""
    if with_.exists is not None:
        threshold = threshold + _NO_HAIR * (1.0 - with_.exists)[None, :]
    return threshold - threshold.min(axis=1, keepdims=True) + 0.04


def _touch_ridges(threshold, with_, k_, path, p, p_r, flat, lies, ss):
    """The touch of the crests (N, nr) and their reserve — the pressure of a crest above the threshold of touch. At the tip the brush touches by the thresholds
    `threshold` and the pressure `p_r`; flat (`lies` — where the hand holds it with the whole width) the place of a strand gives no threshold, and the difference
    of the lengths shows only at the canvas itself. K-14b-2: a jab with a brush of tufts — the imprints of the tufts (`_imprint_tufts`)."""
    touch_map = clamp((reserve := p_r[:, None] - threshold) / _SOFTNESS, 0.0, 1.0)
    touch_map = touch_map * touch_map * (3.0 - 2.0 * touch_map)
    if flat > 0:
        threshold_pl = _from_lower(with_.threshold[None, :] * _LENGTHS_FLAT, with_)
        touch_pl = clamp((p[:, None] - threshold_pl) / _SOFTNESS, 0.0, 1.0)
        touch_map = touch_map + (touch_pl * touch_pl * (3.0 - 2.0 * touch_pl) - touch_map) * lies[:, None]
        reserve = reserve + (p[:, None] - threshold_pl - reserve) * lies[:, None]
    if with_.exists is not None and path['on_spot']:
        touch_map = touch_map * _imprint_tufts(with_, path, reserve, thickness_jab(k_), ss)
    return touch_map, reserve


class _Tuft:
    """N-2: a round brush set on a place (`_threshold_tuft`) — what its circle of the tuft changes in the laying of a pass."""

    def __init__(self, tuft_ridges, dashes, burden):
        self.tuft_ridges, self._dashes, self.burden = tuft_ridges, dashes, burden

    @staticmethod
    def for_(threshold, with_, k_, path, W, sharp, ss):
        """The threshold of the touch and the tuft of a jab of a round one; at a stroke and at a flat one — the threshold as it was and None."""
        return _threshold_tuft(with_, k_, path, W, sharp, ss) if path['on_spot'] and k_.shape == 'round_' else (threshold, None)

    @staticmethod
    def open_(sticky, leaving):
        """A tuft pressed on a place is opened — the strands do not gather to the axes, do not go aside, the side is not pressed in."""
        return np.ones_like(sticky), np.zeros_like(leaving), None

    def dashes(self, bor):
        """At a jab the groove — a dash of its own hair, and not a line across the whole spot."""
        if bor is None:
            return bor
        deeper = bor[0] * self._dashes
        deeper[:, [0, -1]] = bor[0][:, [0, -1]]   # the outermost hairs lead the edge, as before
        return (deeper,) + tuple(bor[1:])

    @staticmethod
    def even_map(uneven):
        """Debt f: the reserve of a crest along the stroke (`groove.uneven_supply`) — a property of the strand that goes over the canvas for the whole stroke; at a jab
        the rows of the tuft go along the imprint — different hairs, and their uneven burden is already a field over the circle (`burden`). The reserve of a crest a jab
        does not need: a poor crest laid a slit across the whole point (a narrow round of 5–6 px — a ring or a "letter" with a hole down to the ground)."""
        return np.ones_like(uneven)

    def mask(self, mask):
        """Beyond the circle of the tuft there are no hairs; the burden — a field over the circle."""
        return mask * self.tuft_ridges * self.burden


def _leaving_short(leaving, path, p, W):
    """N-2: a short stroke — the brush was set and pulled: the friction takes a strand aside while it is dragged, and not from the first
    touch (otherwise the neighbouring strands stood apart by half a pixel or a pixel, and along the stroke there went a slit to the ground,
    3 out of 30); from `_SHORT[0]` widths — as it was, bit for bit."""
    if (shorter := _short_stroke_t(path, W)) > 0:
        leaving = leaving * (1.0 - shorter * np.exp(-np.maximum(path['s'] - path['s'][int(np.argmax(p > 0.02))], 0.0) / W))[:, None]
    return leaving


def _short_stroke_t(path, W):
    """N-2: how short the stroke is (`path._short`): 1 — not longer than `_SHORT[1]` widths, 0 — from `_SHORT[0]`
    (there everything is as it was, bit for bit); a jab — not a stroke (0)."""
    if path['on_spot']:
        return 0.0
    return float(clamp((CH_._SHORT[0] * W - path['L']) / ((CH_._SHORT[0] - CH_._SHORT[1]) * W), 0.0, 1.0))


def _pointed(W, sharp=1.0):
    """Item 10: how far the brush is a narrow one with a sharp tip: 1 up to 12 px, by 16 px it dies away (wider — as it was).
    Item 12: `sharp` — the property of the brush `Brush.sharp`: 0 — bristle in the ferrule, and a narrow one lies flat with the whole width."""
    return float(clamp((CH_._SHARP[0] - W) / CH_._SHARP[1], 0.0, 1.0)) * sharp


def _belly(W, round_, p_r=None):
    """Item 10: the pressure from which the trace of a narrow brush in one paint goes with the whole width. A flat and a round one up to 6 px —
    `_TREMOR[4]`; the tuft of a round brush opens to the belly earlier, the thicker it is (by 9 px — at `_ROUND[0]`), further its
    holds the ferrule: the trace of a round 9–12 px at the pressure of the sheet comes out the named width, and not at two thirds.
    With `p_r` — another answer: the pressure (N,) by which the pile parts (at a round one — in the count of the early belly, not above 0.85)."""
    full_coef = CH_._TREMOR[4] - (CH_._TREMOR[4] - CH_._ROUND[0]) * float(clamp((W - CH_._ROUND[1]) / CH_._ROUND[2], 0.0, 1.0)) * bool(round_)
    if p_r is None:
        return full_coef
    return np.maximum(p_r, np.minimum(p_r * CH_._TREMOR[4] / full_coef, 0.85)) if round_ else p_r


def _burden_belly(with_, W, alive):
    """Item 10: a round narrow brush in one paint, opened to the belly (`_belly`: from 6 px, by 9 px — wholly), lays with the
    edge of the trace the side of the belly, and the paint at a round brush is in the belly: the outermost crests carry not `0.55` of the middle, as at a
    tuft on the tip, but `_ROUND[3]`. Otherwise at a trace of 9–12 px the film at the edges, as soon as the reserve is touched, is thinner than the visible one, and the body
    comes out narrower than the named one (a round 12 — as a round 9). The answer — the burden of the crests (nr,), on the mean 1."""
    share = alive * float(clamp((W - CH_._ROUND[1]) / CH_._ROUND[2], 0.0, 1.0))
    if share <= 0:
        return with_.load_side
    dome = np.sqrt(clamp(1.0 - with_.dist * with_.dist, 0.0, 1.0))
    a = 0.55 + (CH_._ROUND[3] - 0.55) * share
    load_side = with_.load_side * (a + (1.0 - a) * dome) / (0.55 + 0.45 * dome)
    return load_side / np.average(load_side, weights=with_.halfwidth)


def _settle(gap_map, with_, alive, p, ds, W, rng):
    """Item 10: the slit between the strands of a narrow brush in one paint (`Gap`, corrected here: the model of the narrow brush).
    Where the brush has sat as a drop, the paint holds the strands together, the slit is closed; the drop is drawn together by the stroke over `_DROP_NAR[9]` of the width:
    the root of the trace of a flat 9–12 px does not part into two teeth. Further on the pile is gathered into the tip and the strands now part, now
    come together by themselves — the slit is open in pieces of `_SLIT_NAR[0..1]` of the width of the stroke and closed between them (its own stream of the chance);
    with a film across an open slit the paint at a narrow brush does not stand up: the bridges `Gap.seeped` every 5–14 px
    read as a "ladder" between two strands (a round 9 px over the dry)."""
    u_posadki = alive * np.exp(-np.cumsum(ds * (p > 0.03)) / (CH_._DROP_NAR[9] * W))
    SHCH_ = CH_._SLIT_NAR
    n = gap_map.seam_open.shape[1]
    z = clamp((_noise(rng, len(p), n, 0.5 * (SHCH_[0] + SHCH_[1]) * max(W, SHCH_[2]) / ds) - SHCH_[3]) / SHCH_[4] + 0.5, 0.0, 1.0)
    diverged = 1.0 - alive * (1.0 - z * z * (3.0 - 2.0 * z))   # (N, the slits and the sides)
    gap_map.numb = gap_map.numb * (1.0 - alive)
    seam_open = gap_map.seam_open * diverged * (1.0 - u_posadki)[:, None]
   # the edges at an open slit lay thinner — the same count as in `Gap`, with the new `opened`
    pr_m, ns, opening = with_.strand[with_.ridge_center], with_.ns, max(CH_._MERGE_GAP[2], 1e-6)
    u_p = clamp(1.0 - (gap_map.is_right[pr_m] - with_.u) / opening, 0.0, 1.0)
    u_l = clamp(1.0 - (with_.u - gap_map.lev[pr_m]) / opening, 0.0, 1.0)
    shch_p, shch_l = np.where(pr_m < ns - 1, pr_m, ns), np.where(pr_m > 0, pr_m - 1, ns - 1)
    gap_map.seam_open = seam_open
    gap_map.thinner = clamp(1.0 - seam_open[:, shch_p] * u_p[None, :] - seam_open[:, shch_l] * u_l[None, :], 0.0, 1.0)


def _point(with_, W, p_r, dist, palette_knife, alive=False, round_=False, sharp=1.0, merged=0.0):
    """The threshold of the touch of the crests (N, nr) and the multiplier of the width of the trace (N,) — with the sharp tip of a narrow brush (item 10).
    The pile of a narrow brush is gathered into the tip: the strands are of one length and leave the canvas crest by crest from the edges to the middle, and not as a strand
    all at once (the tip of a blade of grass 9–12 px came out as a ledge); at a weak pressure the trace converges to the axis, and not goes as two or three
    needles at half the width; the gathering of the pile narrows it, and not the crests going one by one. A wide brush — as it was."""
    resp_ = 0.0 if palette_knife else _pointed(W, sharp)
    if resp_ <= 0 and merged <= 0:
        return _A_PRESSURE * dist ** 1.15 + with_.threshold[None, :], 1.0
    avg = np.bincount(with_.strand, weights=with_.threshold, minlength=with_.ns) / np.maximum(np.bincount(with_.strand, minlength=with_.ns), 1)
    if resp_ <= 0:   # item 16: the fluid paint has stuck the strands of the brush together on the edge (`_axis_lift`) — a short strand does not leave earlier than its neighbours
        return _A_PRESSURE * dist ** 1.15 + (with_.threshold - merged * (avg - avg.min())[with_.strand])[None, :], 1.0
    z = clamp(p_r / CH_._SHARP[3], 0.0, 1.0)
    convergence = (1.0 - z) ** 2
    if alive:
   # a brush in one paint: the tip is soft, the trace widens with the pressure over the whole stroke, and not only at the very exit —
   # the width of the blade of grass goes with the hand (otherwise the body of the trace — a band by a ruler, a "wire")
        convergence = (1.0 - clamp(p_r / _belly(W, round_), 0.0, 1.0)) ** CH_._TREMOR[3]
    return (_A_PRESSURE * (1.0 - resp_ * CH_._SHARP[5]) * dist ** 1.15 + (with_.threshold - resp_ * CH_._SHARP[2] * avg[with_.strand])[None, :],
            1.0 - resp_ * (1.0 - CH_._SHARP[4]) * convergence)


def _tremor(rng, p, W, ds, thick, no, sharp=1.0):
    """Item 10: a narrow brush with thin paint the hand holds in the air, the tip is soft — the pressure along the stroke now and then weakens
    (it does not go above the given one); with it go the width of the trace (`_pointed`) and the giving back of the paint. Only a brush in one paint; thick
    paint holds the pile by the ferrule, a wide brush and a set — as it was (its own stream of the chance, the former ones are not shifted).
    The answer: how far the brush is alive (0 — no), the pressure and the pressure of the hand as it came (by it the entry is measured, `_LANDING`)."""
    alive = 0.0 if (no or len(p) < 3) else _pointed(W, sharp) * (1.0 - thick)
    if alive <= 0:
        return 0.0, p, p
    noise = _noise(np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0]), len(p), 1, max(CH_._TREMOR[1] * W, CH_._TREMOR[2]) / ds)[:, 0]
   # the drop of the landing: a full brush sits down as a drop and touches the canvas through it — where it has sat, the trace lies as under
   # the pressure, however light the hand, and goes to the pressure of the hand over a width or two of the stroke (the return stroke starts with a spot)
    K_ = CH_._DROP_NAR
    drop = min(K_[0], K_[7] * float(p.max())) * np.exp(-np.cumsum(ds * (p > 0.03)) / max(K_[1] * W, K_[2])) * clamp(p / 0.03, 0.0, 1.0)
   # a brush sat as a drop does not gather back into the tip while the hand is still gathering pressure: the trace goes from the spot of the landing
   # into the body without a catch (at a brush of 6–9 px the drop went away before the hand gathered the pressure — a "match")
    retains = K_[8] * np.maximum.accumulate(drop) * (np.arange(len(p)) <= int(np.argmax(p)))
    return alive, np.maximum(p * (1.0 - alive * CH_._TREMOR[0] * clamp(noise + 0.5, 0.0, 2.0)), alive * np.maximum(drop, retains)), p


def _wider_point(W):
    """Item 10: how far a narrow brush is wider than the tip `_DROP_NAR[10]` px (0 — the tip, 1 — twice wider and more): a tip of 3 px
    lays as it was (over the wet it does not sink), at a brush wider the paint towards the end of the stroke comes out of the reserve more sparingly and the film thins."""
    return float(clamp(W / CH_._DROP_NAR[10] - 1.0, 0.0, 1.0))


def _full(W, charge, full_level, belly_vol=0.0):
    """Item 10 (v3.17): how far the tip of a narrow brush is fed (nr,): 1 while there is more than `_DROP_NAR[13]` of what is loaded in the belly — the paint
    is drawn to the tip from the belly, and a short touch of a full brush (a stroke of 2–5 widths) lays it to the end; further — by the remainder
    in the power `_DROP_NAR[5]`: a long stroke grows poor. (The power of the remainder went from the first pixel: a touch of the width of the brush lost
    a seventh of the paint, of three widths — more than a third.) A tip of 3 px (`_wider_point` = 0) — by the remainder, as it was.
    3b (v3.31): `belly` — how far a round brush is opened to the belly (`_open`). It lays with the belly itself: a part
    of the reserve from which the tip is fed is already on the canvas, and the fed phase is shorter — the threshold goes to 1 by the share `_DROP_NAR[14]`:
    the trace of 9–12 px over the dry grows poor towards the end of a long stroke, and does not hold the film up to the tip (the coverage of the end against the beginning was
    0.73–0.78 at a threshold of 0.75)."""
    sh_ = _wider_point(W)
    threshold = CH_._DROP_NAR[13] + (1.0 - CH_._DROP_NAR[13]) * CH_._DROP_NAR[14] * belly_vol
    return clamp(charge / (full_level * (1.0 - (1.0 - threshold) * sh_)), 0.0, 1.0) ** (1.0 + (CH_._DROP_NAR[5] - 1.0) * sh_)


def _open(k_, W, alive):
    """3b: the share by which a round narrow brush is opened to the belly (0 — a flat one and a tuft up to `_ROUND[1]` px, 1 — from 9 px;
    the same as in `_burden_belly`)."""
    return alive * float(clamp((W - CH_._ROUND[1]) / CH_._ROUND[2], 0.0, 1.0)) * (k_.shape == 'round_')


def _full_gives(alive, W, p):
    """Item 10 (v3.17): a fed tip gives the paint itself — the drop wets the canvas, however light the hand, as at bristle
    (the root of the pressure); steeper after the pressure (`_DROP_NAR[4]`) the paint goes when the belly empties and it has to be squeezed out.
    The answer — the exponent (Nc,): the giving of a crest is divided by exp(the exponent · the fedness) (`_full_gives`). Otherwise a light touch of a full
    brush (a pressure of 0.45) laid a film at 0.56 of the full instead of 0.75 — the light touches of the copy grew dull."""
    return CH_._DROP_NAR[4] * alive * _wider_point(W) * np.log(clamp(p, 0.03, None) / 0.8)


def _narrow_paint(alive, W, p=None, charge=None, full_level=None, belly_vol=0.0):
    """Item 10, the paint of a narrow brush in one paint (alive > 0; otherwise — as it was, bit for bit). By what is given:
    p — the giving by the pressure: a soft tip gives paint with the pressure steeper than the bristle of a wide one (the tone goes with the hand);
    charge — how much of its own paint goes from the reserve into the drop: at a narrow brush — as the reserve goes (the film thins along
    the stroke gradually, and does not hold to the last quarter of the reserve);
    neither one nor the other — how many times shorter the reserve is: the film of a narrow brush is thicker than the law of the width (`_HALF_FILM`), and the reserve
    of a tip wider than `_DROP_NAR[10]` px does not grow in px of the stroke."""
    if p is not None:
        return np.sqrt(p / 0.8) if alive <= 0 else (p / 0.8) ** (0.5 + CH_._DROP_NAR[4] * alive)
    if charge is not None:
        was = np.minimum(charge * 2.5, 1.0)
   # the remainder of the reserve — against what the crest started with (`full`), and not against the mean load: the load wanders by ±20 %,
   # and in the cube a poorly loaded brush laid a third of the film from the first pixel — a trace of 9–12 px came out narrower than the named one
   # item 10 (v3.17): the paint is drawn to the tip from the belly, and while there is more than `_DROP_NAR[13]` of what is loaded in the belly, the tip is fed —
   # a short touch of a full brush (a stroke of 2–5 widths) lays the paint to the end; a long stroke grows poor (the cube of the remainder went
   # from the first pixel: a touch of the width of the brush lost a seventh of the paint, of three widths — more than a third)
        return was if alive <= 0 else was + alive * (_full(W, charge, full_level, belly_vol) - was)
    if alive <= 0:
        return 1.0
   # the reserve of the tip does not grow in px of the stroke with the width (`_DROP_NAR[10]`): a trace of 9–12 px thins towards the end of the stroke like a trace of 3 px,
   # and does not hold the film up to the tip (over the dry it read as a sticker)
    Wo = min(W, CH_._DROP_NAR[10])
    return 1.0 - alive * (1.0 - min(Wo / CH_._HALF_FILM, 1.0) ** CH_._DROP_NAR[6] * (Wo / W) ** 0.5)


def _strands_paints(paints, layout, with_, Nc, step_k, rng, W):
    """Item 10: several paints on a narrow brush with a sharp end (a trace up to 12 px). The pile is gathered into the tip, and the paints lie on
    it not in bands by a ruler but in strands: the border of two paints goes by the pile and wanders along the stroke by `_THREE_NAR[0]` of the width
    (σ; the wavelength `_THREE_NAR[1]` widths, not shorter than `_THREE_NAR[2]` px) — the band is now wider, now narrower, in places dies away, and
    the neighbouring paints meet. A crest through which the border goes carries both paints by the share of its width.
    The answer: the shares of the paints on the crests (Nc, nr, n), summing to 1; the order of the paints across the brush — as in `_layout`."""
    n = len(paints)
    shares = np.array([d_ for _, d_ in paints])
    order_ = rng.permutation(n) if layout == 'bands' else np.arange(n)[::-1]
    T_ = CH_._THREE_NAR
    borders = np.cumsum(shares[order_])[:-1][None, :] + T_[0] * _noise(rng, Nc, n - 1, max(T_[1] * W, T_[2]) / step_k) \
        + T_[3] * rng.standard_normal(n - 1)[None, :]
    borders = np.sort(clamp(borders, 0.0, 1.0), axis=1)
    edges = np.concatenate([np.zeros((Nc, 1)), borders, np.ones((Nc, 1))], axis=1)            # (Nc, n + 1)
    lev, is_right = (with_.center - with_.halfwidth) / W + 0.5, (with_.center + with_.halfwidth) / W + 0.5
    common_arr = clamp(np.minimum(is_right[None, :, None], edges[:, None, 1:]) - np.maximum(lev[None, :, None], edges[:, None, :-1]), 0.0, None)
    weight = np.zeros((Nc, with_.nr, n))
    weight[:, :, order_] = common_arr / np.maximum(common_arr.sum(axis=2, keepdims=True), 1e-9)
    return weight


def _narrow_pick(rng, paints, palette_knife, W, layout, thick, sharp=1.0):
    """Item 10: the own stream of the chance of a narrow brush (the strands, the slit, the paints; the former streams are not shifted) and whether it is a narrow set —
    several paints on a brush with a sharp end (up to 12 px): the same narrow brush as in one paint (the form of the trace, the drop,
    the reserve, the slit), the paints lie in strands of the pile (`_strands_paints`). Only thin paint (thick = 0): a thick set, also at a narrow
    brush, — as it was (item 2v–2d: it is held by `test_narrow_brush_and_side_bands`), as well as the set of a wide brush."""
    return (np.random.default_rng(np.random.SeedSequence(rng.bit_generator.seed_seq.entropy, spawn_key=(41,))),
            len(paints) > 1 and not palette_knife and thick <= 0.0 and _pointed(W, sharp) >= 1.0 and layout in ('bands', 'row'))


def _strands_narrow(with_, leaving, alive, rng, N, W, ds, round_):
    """Item 10: the pile of a narrow brush is gathered into the tip — a strand does not go away from a strand for the whole stroke (a noise of 260 px over a stroke of a hundred —
    a constant shift up to 1.5 px: at a trace of 9 px there came out a rail-like slit for the whole stroke and an overlap on the other side); the strands
    part and come together over a length of 2–4 widths, by shares of a pixel. At a round one — and the burden of the belly (`_burden_belly`, in `soft.burden`).
    The answer — the going aside of the strands (N, ns)."""
    if alive <= 0:
        return leaving
    if round_:
        with_.load_side = _burden_belly(with_, W, alive)
    SHCH_ = CH_._SLIT_NAR
    return leaving * (1.0 - alive) + alive * SHCH_[5] * _noise(rng, N, with_.ns, 0.5 * (SHCH_[0] + SHCH_[1]) * max(W, SHCH_[2]) / ds)


def _share_drop(coef_drop, k, step_k, W, passed):
    """Item 10, a narrow set: the neighbouring crests are shared by the drop on the tip — the paints mix in places (in place).
    The stroke mixes them: a brush that has sat carries the paints as it has loaded them, the strands rub against each other when they are dragged — to the full
    force by `_THREE_NAR[5]` widths of the path from the touch (v3.17: a short light touch in 2–3 paints grew dull from the first
    width of the stroke — a light strand shared with a dark neighbour before it had even moved)."""
    d = (coef_drop[1:] - coef_drop[:-1]) * ((CH_._THREE_NAR[4] * step_k / W) * float(clamp(passed / (CH_._THREE_NAR[5] * W), 0.0, 1.0))
                                          * np.minimum(k[:-1], k[1:])[:, None])
    coef_drop[:-1] += d
    coef_drop[1:] -= d


def _ferrule(rvet, charge, capacity, step):
    """v3.23: the charge of the crests after a step of the transfer — at a half-empty brush the paint of the reserve spreads over the neighbours (`grain.Tears.shares`)."""
    return charge if rvet is None else rvet.shares(charge, capacity, step)


def _v_oboime(charge, charge0, capacity, width, step):
    """Debt f: the pile of live paint (`brush_load`) in one ferrule — the paint of the reserve spreads over the neighbouring crests, as at a sparingly
    loaded one (`Tears.shares`, the same share `_BREAKTHROUGH[9]` of the difference per px of the path): a pressed crest gives and grows empty, the neighbour
    unpressed feeds it with its own, and the whole brush grows empty, and not the middle (there were "rails": the edges that do not touch or touch
    weaker held the paint, the middle grew empty — two threads at the edges and an empty middle). What is levelled is the fullness of a crest — the share
    of its full reserve (`charge / charge0`: a full brush holds it in the pile evenly per unit of the width), and not the charge in the units of the
    stroke; the volume of the paint of a crest — the charge · the capacity · the width of the crest, its sum over the brush does not change."""
    if len(charge) < 2:
        return charge
    volume, full_level = capacity * width, charge0 * capacity * width
    share = charge / np.maximum(charge0, 1e-30)
    stream = min(CH_._BREAKTHROUGH[9] * step, 0.33) * (share[:-1] - share[1:]) * np.minimum(full_level[:-1], full_level[1:])
    paint = charge * volume
    paint[:-1] -= stream
    paint[1:] += stream
    return np.maximum(paint, 0.0) / np.maximum(volume, 1e-30)


def _dry(k_, load):
    """Item 10, instrument 2: the brush is loaded half-empty — the load 'dry' (not a palette knife)."""
    return (k_.load if load is None else load) == 'dry' and k_.shape != 'palette_knife'


class _Breakthrough:
    """Item 17, the field of a pass `supply` (in the journal "reserve"): the dry break-off. The brush is loaded sparingly — the paint in the pile for `supply` widths
    of the brush of the stroke, and the tip is fed from the pile in the measure of what is left in it (at a full brush the tip is fed while in the reserve
    there is a quarter of what is loaded, and the reserve lasts for a dozen widths: over a stroke of 3–5 widths it does not run out). The drop on the tip
    thins along the whole stroke; a crest lays while the drop is above the threshold — every hair has its own threshold: a bump of lying
    paint and the grains of the canvas are nearer, a hollow farther, on a rich strand there is more paint (`grain.along_grain`). The beginning of the stroke is
    dense, further the trace breaks into islands along the stroke, towards the end they are rarer and narrower. What has landed, has gone from the reserve: a broken
    trace spends paint more slowly than a solid one, the tail of the stroke is long."""
    __slots__ = ('widths',)

    def __init__(self, widths):
        self.widths = float(widths)

    def charge(self, rng, nr):
        """The charge of the crests (nr,): what is loaded is what is said — from pass to pass the whole brush does not wander."""
        z = np.exp(0.10 * rng.standard_normal(nr))
        return CH_._BREAKTHROUGH[0] * z / z.mean()

    def supply(self, with_, W):
        """How many px of the stroke a unit of the charge of a crest lasts (nr,): the reserve wanders from strand to strand, in sum over the brush — one."""
        z_ = np.sqrt(with_.supply)
        return self.widths * CH_._BREAKTHROUGH[2] * W * z_ / np.average(z_, weights=with_.halfwidth)

    @staticmethod
    def evener(uneven, halfwidth):
        """The reserve of the crests along the stroke (Nc, nr): the paint in the brush is loaded as it is said — the crests are richer and poorer around
        the mean over the brush, the whole brush at once does not grow richer or poorer from place to place."""
        return uneven + 1.0 - (uneven * halfwidth).sum(axis=1, keepdims=True) / halfwidth.sum()

    @staticmethod
    def shares(charge, capacity, step):
        """The pile in one ferrule: the paint of the reserve spreads over the neighbouring crests (the share `_BREAKTHROUGH[9]` of the difference per px of the path) — the brush
        grows empty whole, and not crest by crest in rails; the sum charge·capacity does not change."""
        if len(charge) < 2:
            return charge
        stream = min(CH_._BREAKTHROUGH[9] * step, 0.33) * (charge[:-1] - charge[1:]) * np.minimum(capacity[:-1], capacity[1:])
        paint = charge * capacity
        paint[:-1] -= stream
        paint[1:] += stream
        return paint / capacity

    @staticmethod
    def kapli(drop, coef_drop, full_brush, step):
        """The paint on the tips is common too: from a poor strand that does not reach the canvas it passes to the neighbouring
        the tips that lay (the share `_BREAKTHROUGH[12]` of the difference per px of the path), and it carries its own colour. Otherwise the paint of the poor strands
        stays on the brush, and the rich ones grow empty — the trace dies at once. The answer: the drop and its colour (nr,), (nr, 24)."""
        if len(drop) < 2:
            return drop, coef_drop
        stream = min(CH_._BREAKTHROUGH[12] * step, 0.33) * (drop[:-1] / full_brush[:-1] - drop[1:] / full_brush[1:]) * np.minimum(full_brush[:-1], full_brush[1:])
        to_right, left_dir = np.maximum(stream, 0.0), np.maximum(-stream, 0.0)
        new_drop = drop.copy()
        new_drop[:-1] += left_dir - to_right
        new_drop[1:] += to_right - left_dir
        ks = coef_drop * (drop - np.append(to_right, 0.0) - np.insert(left_dir, 0, 0.0))[:, None]
        ks[1:] += coef_drop[:-1] * to_right[:, None]
        ks[:-1] += coef_drop[1:] * left_dir[:, None]
        return new_drop, np.where((new_drop > 1e-12)[:, None], ks / np.maximum(new_drop, 1e-12)[:, None], coef_drop)

    @staticmethod
    def serves(left, drop_share):
        """How much of its own paint goes from the pile onto the tip (nr,): in the measure of the remainder of the reserve; a full tip does not overflow."""
        return clamp(left, 0.0, 1.0) ** CH_._BREAKTHROUGH[1] * clamp(2.2 - 1.2 * drop_share, 0.0, 1.0)


def _breakthrough(supply, no):
    """Item 17: `_Breakthrough` or None (there is no field; a palette knife, a wiped and a half-empty brush — as they were)."""
    if supply is None or no:
        return None
    if not float(supply) > 0.0:
        raise ValueError('supply: above zero — for how many widths of the brush the paint lasts')
    return _Breakthrough(supply)


def _axis_lift(with_, merged):
    """Item 16: the place from which the threshold of the touch of a crest starts at a brush on the edge. At bristle this is the axis of the strand: the strand leaves the
    canvas all at once, and the side of the passing trace goes in ledges of the width of a strand (6–10 px). Fluid paint (the field `even_const`) floods
    the pile and sticks the strands into one ferrule: the crests leave one by one, each by its place — the side of the wedge is smooth. `merged` — 0–1:
    the share of the fluidity at a stroke on the edge; 0 — as it was (the same array)."""
    return with_.axis_strands[with_.strand] + (with_.center - with_.axis_strands[with_.strand]) * merged if merged > 0 else with_.axis_strands[with_.strand]


def _stood(k_, palette_knife, flat, speed_smooth):
    """Item 16: a flat brush on the edge that has been stopped. The strands lag along the stroke while they are dragged (the friction at each
    is its own); the hand brakes and stands — the pile straightens, the tips converge to the line of the brush, and the brush comes off all at once:
    the end of the trace — an end face of the width that was touching, and not a tail of strands over 20–30 px. Whether the brush is stopped — by the speed
    of the hand at the end of the stroke (`_END[0]`: only a "stop" ends so; a lift, a tear-off, a flick go faster);
    the pile straightens over the whole braking path, and not in the last pixels: a tip catching up with the brush in a jerk would tear the trace.
    Flat, the strands are held by the ferrule (`_FERRULE`) — there as it was. The answer — the multiplier of the lag of the strands (N,) or 1.0."""
    if palette_knife or k_.shape != 'flat' or flat >= 1.0 or speed_smooth[-1] >= CH_._END[0]:
        return 1.0
    z = clamp((CH_._END[1] - speed_smooth) / (CH_._END[1] - CH_._END[2]), 0.0, 1.0) * (np.arange(len(speed_smooth)) >= int(np.argmax(speed_smooth)))
    return 1.0 - CH_._END[3] * (1.0 - flat) * z * z * (3.0 - 2.0 * z)


def _leaves(p, share, fast):
    """How far the hand is lifted (N,), 0…1: after the greatest pressure, when the pressure has fallen below `_ENDS[5]` of what is loaded
    (the body of a stroke breathes with the pressure by a tenth — that is not a lift); a torn-off brush (`fast`) is not lifted."""
    return (np.arange(len(p)) > int(np.argmax(p))) * clamp((CH_._ENDS[5] - share) / CH_._ENDS[6], 0.0, 1.0) * (1.0 - fast)


def _melts(with_, comes_off, raised, comes_off_hand, rec, p_r, touch_map, thick):
    """Item 18b: the tail of a stroke from which the hand comes off. A crest — a bunch of hairs of different lengths. While the hand takes the pressure off
    (`comes_off_hand`), they leave the canvas not all at once but one by one, over `_TAIL[0]` of the pressure from the first to the last:
    the crest lays paint ever narrower (a share of the hairs is touching) and ever thinner (a weakly pressed hair gives less,
    `_TAIL[2]`) — the strand ends in a thread, and not in an end face. The longest hairs straighten after the hand: their threshold
    of touch (and the addition of the outermost hairs of a strand, `_leaves`) goes to zero together with the pressure (`raised`, the power
    `_TAIL[1]`), and the last one holds until the hand has taken the pressure off altogether — the trace reaches the end of the pressure, and does not
    break off at the threshold. The far crests leave as before: the brush gathers to the tip. The film dies away at
    every crest in its own place, by its threshold; there are no random numbers. Outside the coming off of the hand — everything as it was, bit for bit.
    The answer: the touch of the crests (N, nr); the coming off (N, nr) — the share of the hairs of a crest on the canvas, by it its trace narrows; how much
    paint a hair gives against the body (N, nr); where the tail is (N, 1)."""
    u, v = raised[:, None], comes_off_hand[:, None]
    k_nulyu = (1.0 - u) ** CH_._TAIL[1]
    above = p_r[:, None] - rec - 0.04   # the threshold of a crest above the longest one (it has 0.04): the brush gathers to the tip as before
    dolya_v = clamp((p_r[:, None] - above - (0.04 + comes_off[0]) * k_nulyu) / ((_SOFTNESS + CH_._TAIL[0] * v) * k_nulyu + 1e-9), 0.0, 1.0)
    u = v   # the tail — the whole coming off of the hand
    became = dolya_v * dolya_v * (3.0 - 2.0 * dolya_v)
    kas_h = np.where(u > 0, np.maximum(touch_map, became), touch_map)
    full_ridge = np.maximum(kas_h ** (1.0 - 0.75 * thick), 1e-6)   # so a crest is filled in the body (`filled`)
   # the trace of a crest is never narrower than one sample of the profile: a thread thinner than it lays so many times less paint, and does not disappear
    thread = np.full(with_.nr, np.inf); np.minimum.at(thread, with_.ridge_center, with_.x); thread = clamp((thread + 0.1) / 1.2, 0.0, 1.0)[None, :]
    return kas_h, np.minimum(np.where(became > 0, np.maximum(became, thread), 0.0) / full_ridge, 1.0), np.where(u > 0, (1.0 - u * (1.0 - dolya_v ** CH_._TAIL[2])) * np.minimum(became / thread, 1.0), 1.0), u > 0


def _comes_off(k_, with_, palette_knife, clean, W, p, share, fast, merged, sharp):
    """Item 18: how a strand leaves the canvas when the hand is lifted. A strand — a bunch: its outermost hairs leave first, and
    the trace of the strand narrows to its axis and dies away, and is not cut off across the whole strand (a ladder of the passing stroke). The last,
    the longest hairs touch the canvas until the hand has taken the pressure off altogether: the threshold and the width of the transition of the touch go to zero
    together with the pressure. A brush is set in the same way: a strand touches first with its axis and opens up while the hand gathers pressure.
    A torn-off brush (`fast`) and fluid paint that has stuck the strands together (`merged`) — as it was. The answer: (the addition to the threshold
    (N, nr), the floor of the threshold (N,), the softness (N,)) or None — not bristle of a flat brush, a brush already `_SHARP[0]` px, a wiped one; it is not called
    for a soft brush and non-covering paint (it flows down by itself) — their ends are as they were."""
    if palette_knife or clean or k_.shape != 'flat' or W < CH_._SHARP[0]:
        return None
    force = 1.0 - merged
    if force <= 0:
        return None
    N = len(p)
    leaves = _leaves(p, share, fast) * force
    lev = np.full(with_.ns, np.inf); is_right = np.full(with_.ns, -np.inf)
    np.minimum.at(lev, with_.strand, with_.center - with_.halfwidth); np.maximum.at(is_right, with_.strand, with_.center + with_.halfwidth)
    from_axes = clamp(np.abs(with_.center - with_.axis_strands[with_.strand]) / np.maximum(0.5 * (is_right - lev)[with_.strand], 0.5), 0.0, 1.0)
    z = 1.0 - leaves * (1.0 - clamp(share / CH_._ENDS[1], 0.0, 1.0))
    picked_at = int(np.argmax(p >= CH_._ENDS[4] * float(p.max())))
    enters = clamp(1.0 - p / (CH_._ENDS[4] * float(p.max())), 0.0, 1.0) * (np.arange(N) <= picked_at) * force
    return CH_._ENDS[0] * from_axes[None, :] * np.maximum(leaves, enters)[:, None], CH_._ENDS[2] + (1.0 - CH_._ENDS[2]) * z, CH_._ENDS[3] + (1.0 - CH_._ENDS[3]) * z


def _ends(k_, with_, s, p, rec, reserve, lies, W, thick, flat, speed_smooth, share, fast, merged, palette_knife, clean, seed, even_const=0.0):
    """Item 18: the ends of the trace by a multiplier of the laying. How much paint the brush has given and what it has left is counted as before
    (the body of the stroke does not change); here — only where at the ends of the stroke a hair lies on the canvas: the coming off of the strands (`_comes_off`: by
    the reserve of the pressure `zap` of a crest on the edge; flat the strands are held by the ferrule, and the stroke comes off as before — by the corners) and the spot of
    touch (`_landing_spot`).
    The answer: the coming off of the strands by the crests (N, nr) — it narrows the trace of a crest to its axis (a crest comes off by the tip, and does not die away over
    the whole width); the ends of the spot (they are laid by `_lay`); how far the brush is stopped under the pressure. (None, None, 0.0) — as they were."""
    comes_off = _comes_off(k_, with_, palette_knife, clean, W, p, share, fast, merged, None)
    if comes_off is None:
        if merged >= 1.0 and _comes_off(k_, with_, palette_knife, clean, W, p, share, fast, 0.0, None) is not None:
   # D1, row 6 (debt 16): the fluid paint has stuck the strands on the edge — apart they do not come off, but the pressed pile
   # lies as a spot of touch, as at `merged` a little below 1: the end — a spot (an oval by the pressure of the crests), and not a cut-off of the path
            return (np.ones((len(p), with_.nr)),) + _blot(with_, s, p, reserve, W, thick, flat, speed_smooth, merged / max(1.0 - flat, 1e-6) if flat < 1.0 else 0.0, even_const)
        return None, None, 0.0
    was, became = clamp(rec / _SOFTNESS, 0.0, 1.0), clamp((rec + 0.04 * (1.0 - comes_off[1][:, None]) - comes_off[0]) / (_SOFTNESS * comes_off[2][:, None]), 0.0, 1.0)
    was, became = was * was * (3.0 - 2.0 * was), became * became * (3.0 - 2.0 * became)
    dolya_k = np.where(was > 1e-6, np.minimum(became / np.maximum(was, 1e-6), 1.0), 1.0)
    return (1.0 + (dolya_k - 1.0) * (1.0 - flat) * (1.0 - lies[:, None]),) + _blot(with_, s, p, reserve, W, thick, flat, speed_smooth, merged / max(1.0 - flat, 1e-6) if flat < 1.0 else 0.0, even_const)


def _tail(k_, with_, p, p_r, rec, lies, W, thick, flat, speed_smooth, share, fast, merged, palette_knife, clean, dry, shod_g, touch_map, retains=None):
    """Item 18b: the tail of a passing stroke over the ends of item 18 (`_melts`). The tail stretches while the brush goes: a stopped brush
    (`_END`) is lifted in place, its end — a spot and an end face, as they were; torn-off, fluid, narrow with a sharp tip
    (item 10) and dry (item 17: there a hair lays the tail) — as they were. The tail on the edge goes by the share `1 − flat`; at a brush flat (item 18v,
    `holds` — `_holds`) the tail — by the thinning of the film (`_Film`): the crests lay to the end of the pressure. The answer: the coming off of the strands (N, nr), the touch at the laying
    (N, nr), `_Film` — how much paint a hair gives — or None."""
    comes_off = None if shod_g is None or dry else _comes_off(k_, with_, palette_knife, clean, W, p, share, fast, merged, None)
    force = 1.0 - _pointed(W, k_.point)
    if comes_off is None or force <= 0:
        return shod_g, touch_map, None
    if retains is not None:
        touch_map = _Film.touch(with_, p, touch_map, retains)
    goes = (np.arange(len(p)) > int(np.argmax(p))) * clamp((speed_smooth - CH_._END[2]) / (2.0 * CH_._END[0] - CH_._END[2]), 0.0, 1.0) * (1.0 - fast) * (1.0 - merged) * (1.0 - lies) * force * (1.0 - flat)
    kas_h, melts, thin_factor, tail = _melts(with_, comes_off, goes * (1.0 - clamp(share / CH_._ENDS[5], 0.0, 1.0)), goes * clamp((CH_._TAIL[3] - share) / CH_._TAIL[4], 0.0, 1.0), rec, p_r, touch_map, thick)
    return np.where(tail, melts, shod_g), kas_h, _Film(thin_factor, retains, share, thick)


def _width_share(k_, p, torn, lies, belly, shod_o, retains=None):
    """The width of the trace in shares of the width of the brush (N,): at a usual pressure 0.85 the trace — the width of the brush; a pressed brush
    parts in a fan wider; at a weak pressure the pile gathers to the axis (a torn-off brush leaves flat). Item 18v, `holds`
    (`_holds`): while the hand comes off a brush lying flat on the move, the ferrule holds the pile to the width — it does not gather to the axis and
    the brush does not stand up on the tip."""
    assembly = np.maximum(clamp(p / 0.15, 0.0, 1.0), torn)
    if retains is not None:
        assembly, lies = np.maximum(assembly, retains * CH_._FILM[9]), np.maximum(lies, retains * CH_._FILM[9])
    spread = k_.flattening + max(_FLAT - k_.flattening, 0.0) * lies
    return (spread + (1.0 - spread) * (belly / 0.85) ** 0.6 * (1.0 + 0.9 * clamp(p - 0.85, 0.0, 0.15))) * (0.3 + 0.7 * assembly * assembly * (3.0 - 2.0 * assembly)) * shod_o


def _holds(k_, p, W, flat, speed_smooth, share, torn, even_const, no):
    """Item 18v: how far the hand comes off a brush lying flat (N,), 0…1, or None — there is no flat tail. The hand takes the
    pressure off on the move (below `_FILM[0]` of what is loaded, to the full force — another `_FILM[1]` lower): the ferrule goes over the canvas
    as it went, the pile straightens after the hand, and the crests stay on the canvas with the whole width until the pressure is taken off altogether, —
    the brush does not stand on the tip and does not narrow the trace with corners (`strands._landing`), it lays an ever thinner film
    (`_Film`). A stopped one (`_END`), torn-off, fluid (`even_const`), narrow with a sharp tip, and with `no` — a palette knife,
    a wiped one, a dry one, a sparingly loaded one, a soft one and a non-covering one — as they were."""
    if no or flat <= 0 or even_const > 0 or k_.shape != 'flat' or W < CH_._SHARP[0] or _pointed(W, k_.point) >= 1.0:
        return None
    convergence = np.arange(len(p)) > int(np.argmax(p))
   # item 18g: a torn-off and a flicked-off brush lays no flat tail at all — the pile has no time to straighten after the hand. The gesture
   # is one for the whole coming off: the pressure is broken off anywhere at all (`torn` — a break-off down to a share of the thickness) or the hand speeds up at the coming off
   # against the movement of the body (`_FILM[13]`, wholly — another `[14]`), — the brush leaves as it left without a tail
    body = speed_smooth[share >= 0.97]
    acceleration = clamp((float(speed_smooth[convergence].max(initial=0.0)) / max(float(np.median(body)) if len(body) else 1.0, 1e-6) - CH_._FILM[13]) / CH_._FILM[14], 0.0, 1.0)
    force = (1.0 - float(torn[convergence].max(initial=0.0))) * (1.0 - acceleration * acceleration * (3.0 - 2.0 * acceleration))
    goes = convergence * clamp((speed_smooth - CH_._END[2]) / (2.0 * CH_._END[0] - CH_._END[2]), 0.0, 1.0) * force * (1.0 - _pointed(W, k_.point)) * flat
    z = clamp((CH_._FILM[0] - share) / CH_._FILM[1], 0.0, 1.0)
    return goes * z * z * (3.0 - 2.0 * z) if goes.any() else None


class _Film:
    """Item 18v: the tail of a brush flat — by the thinning of the film, and not by the narrowing of a strand. While the hand comes off (`_holds`), a crest lies
    on the canvas, but pressed ever weaker and giving ever less paint. Item 18d: the film first thins and lightens, to the ground
    it comes off only at the end and where there is no paint on a hair (`thinner`): the thickness goes to zero smoothly, without a threshold. The unevenness —
    from the reserve of a crest (`groove.uneven_supply`) and the relief under the brush; by the grain of the canvas it is torn also by `grain.along_grain`.
    The crest does not draw together to the axis. There are no random numbers here. `edge` — what a hair gives in the tail on the edge (`_melts`) or None."""
    __slots__ = ('rib', 'retains', 'pressure', 'degree', 'softly')

    def __init__(self, rib, retains, share, thick):
        self.rib, self.retains = rib, retains
        self.pressure = None if retains is None else clamp(share / CH_._FILM[0], 0.0, 1.0)   # the pressure in shares of the one from which the hand comes off
        self.degree = CH_._FILM[2] + (CH_._FILM[17] - CH_._FILM[2]) * _Film.thick(thick)   # a weakly pressed hair leaves a smudge of one thickness, however much paint it carries: a thick film thins against its body more steeply
        self.softly = CH_._FILM[5] + (CH_._FILM[18] - CH_._FILM[5]) * _Film.thick(thick)   # a thick film hardly tears to the ground: in a poor place it is thinner and paler

    @staticmethod
    def thick(thick):
        """How far the paint holds the pile by the ferrule in the tail too (0…1): to the full measure — an impasto one, up to a thickness of `_FILM[12]`
        (a load of about 0.6) — no: its strands gather to their axes, and the film thins only at the end of the pressure."""
        return float(clamp((thick - CH_._FILM[12]) / (1.0 - CH_._FILM[12]), 0.0, 1.0))

    @staticmethod
    def touch(with_, p, touch_map, retains):
        """The touch of the crests at the laying (N, nr): while the hand comes off, a crest lies as it lay flat — it leaves by its own
        length (`_LENGTHS_FLAT`), when the pressure is taken off almost altogether."""
        threshold = with_.threshold * _LENGTHS_FLAT
        z = clamp((p[:, None] - (threshold - threshold.min())[None, :] * CH_._FILM[6] - CH_._FILM[7]) / CH_._FILM[8], 0.0, 1.0)
        return touch_map + (np.maximum(z * z * (3.0 - 2.0 * z), touch_map) - touch_map) * retains[:, None]

    @staticmethod
    def strands(sticky, retains):
        """The gathering of the strands to their axes (N, ns): thick paint holds the strands together — while the hand comes off, a strand does not
        draw into a tongue (`holds` — with a share of the thickness: thin paint does not hold the strands, they gather as before)."""
        return 1.0 - (1.0 - sticky) * (1.0 - CH_._FILM[10] * retains)[:, None]

    def thinner(self, with_, uneven, density, i0, i1, f0, f1, step_k, under):
        """The multiplier of the thickness of the film by the samples of the profile (N, nm) or 1.0. Item 18d: the thickness = the pressure^`degree` · z^`_FILM[11]`,
        z = (the reserve of a hair − the level) / `softly` + 1 within 0…1. The level grows with the pressure taken off — `_FILM[4]`·taken^`[3]` — and with
        the path gone under the passing-off pressure (to the full force — over `[19]` widths of the brush: the tip of the pile gives its paint not all at once;
        a quickly taken-off brush does not have time to tear the film). While the level is below the reserve by `softly`, the film is whole; further it
        thins (the power `[11]`: a wide band of a thin pale film) and only at z = 0 comes off to the ground — the edge is soft.
        The reserve — by the place of a hair between the axes of the neighbouring crests, a fine unevenness (against the mean over the width of the brush along
        the stroke) weighs `[15]` times more: the spots go both across the stroke and along it. `under(j)` — the relief of the lying paint under the sample (in
        thicknesses of the film) or None (the grain of the canvas and the relief by a hair at a dry brush and with the field "ridges" are counted by
        `grain.along_grain`), the weight `[16]` grows with the pressure taken off."""
        g_, W = with_.ridge_center, with_.W
        m = 1.0 if self.rib is None else self.rib[:, g_]
        if self.retains is None:
            return m
        zh_ = np.nonzero(self.retains > 0)[0]
        if not len(zh_):
            return m
        v, t = self.retains[zh_, None], self.pressure[zh_, None]
        removed = 1.0 - t
        q = uneven * density
        n = max(int(round(W / step_k)), 2)
        cumsum = np.cumsum(cover(q, ((n // 2 + 1, n - n // 2 - 1), (0, 0)), edge=True), axis=0)
        q = q + CH_._FILM[15] * (q - (cumsum[n:] - cumsum[:-n]) / n)   # the reserve of a crest in this place of the stroke (Nc, nr)
        q = q[i0[zh_]] * f0[zh_] + q[i1[zh_]] * f1[zh_]
   # a clot of paint lies on the hairs of a crest and of its neighbour: between the axes of the crests the reserve — by the place of a hair
        j = clamp(np.searchsorted(with_.center, with_.u) - 1, 0, with_.nr - 2)
        w = clamp((with_.u - with_.center[j]) / np.maximum(with_.center[j + 1] - with_.center[j], 1e-6), 0.0, 1.0)
        q = q[:, j] * (1.0 - w) + q[:, j + 1] * w
        if under is not None:
            q = q + CH_._FILM[16] * removed * under(zh_)
        path = (i0[zh_] + f1[zh_].reshape(-1)) * step_k
        z = clamp((q - CH_._FILM[4] * removed ** CH_._FILM[3] * clamp((path - path[0]) / (W * CH_._FILM[19]), 0.0, 1.0)[:, None]) / self.softly + 1.0, 0.0, 1.0)
        thin_factor = np.ones((len(self.retains), len(g_)))
        thin_factor[zh_] = 1.0 - v * (1.0 - t ** self.degree * (z * z * z if CH_._FILM[11] == 3.0 else z ** CH_._FILM[11]))   # the cube — by multiplication: a power with a fractional exponent takes three times longer
        return m * thin_factor


def _reached(stood, flat, speed_smooth):
    """Item 18: a flat brush stopped under the pressure reaches the last point of the path. While the brush is dragged, the pile is
    bent back and the tips lag behind the ferrule; the hand brakes and presses — the bent pile lies on the canvas with the whole length from
    the tip to the ferrule, and the trace ends where the brush has stood, and not where the lagging tips have reached.
    A lifted and a torn-off brush lay no pile (`stood` = 0) — its end as it was; on the edge `_stood` does the same.
    The answer — the multiplier of the lag of the strands (N,) or 1.0."""
    if stood <= 0 or flat <= 0:
        return 1.0
    z = clamp((CH_._END[1] - speed_smooth) / (CH_._END[1] - CH_._END[2]), 0.0, 1.0) * (np.arange(len(speed_smooth)) >= int(np.argmax(speed_smooth)))
    return 1.0 - CH_._END[3] * stood * flat * z * z * (3.0 - 2.0 * z)


def _rank(a):
    """The place of a number in its own row from −1 (the greatest) to 1 (the least); a row of equal numbers — zeros."""
    if len(a) < 2 or float(np.ptp(a)) <= 0:
        return np.zeros(len(a))
    return 1.0 - 2.0 * np.argsort(np.argsort(a, kind='stable'), kind='stable') / (len(a) - 1.0)


def _strands_blots(with_, thick, flat, merged, even_const=0.0):
    """Item 18a: how the strands differ in the spot of touch. There are no random numbers here — all from what the brush is loaded with:
    a strand with a lower threshold of touch is longer and lies farther, a crest inside a strand — by its own threshold; at a half-empty
    brush a crest lies also by its own lag in the strand (at the landing and at the stop — in different directions). A loaded
    brush flat the paint floods, and the edge is even; on the edge the tips of the strands hold the paint apart, and in the edge of the landing
    the strands read (`_BLOT[15]`); fluid paint (`merged`) sticks the strands together. The answer: the multipliers of the excess of the pressure of a crest — the landing (nr,), the stop (nr,); at the stop of a loaded brush — the force with which the strands lie apart (`_BLOT[16]`), and the rank of the strand (nr,)."""
    avg = np.bincount(with_.strand, weights=with_.threshold, minlength=with_.ns) / np.maximum(np.bincount(with_.strand, minlength=with_.ns), 1)
    strand, ridge_center = _rank(avg)[with_.strand], 0.5 * _rank(with_.threshold - avg[with_.strand])
    own = _rank(with_.lag_gr)
    dry_flag = 1.0 - CH_._BLOT[6] * thick
    settled = 1.0 - CH_._BLOT[6] * thick * (1.0 - CH_._BLOT[15] * (1.0 - flat * flat) * (1.0 - merged) ** 2)
   # D1, row 5: and a stopped loaded brush holds the strands apart — the edge of the stop goes by the strands, and not as an even
   # oval, which the raster cuts in equal steps: a longer strand lies farther than the oval, a shorter one — nearer (by how much —
   # `apart` by the rank of the strand; the middle of the sample is set by `_blot`: the area of the spot is the same); fluid paint (`even_const`) sticks the strands together, and flat too
    apart = CH_._BLOT[4] * CH_._BLOT[6] * thick * CH_._BLOT[16] * (1.0 - even_const) ** 2
    return (1.0 + CH_._BLOT[4] * (settled * strand + dry_flag * ridge_center)) * (1.0 + CH_._BLOT[5] * dry_flag * own), (1.0 + CH_._BLOT[4] * dry_flag * (strand + ridge_center)) * (1.0 - CH_._BLOT[5] * dry_flag * own), (apart, strand)


def _landing_spot(s, ia, window, reserve, where, lags):
    """Item 18a: from where the spot of the landing is measured when the hand gathers pressure along the stroke. The crests touch the canvas one by one,
    each by its own threshold, and later than the edge of the spot would lie from the first hair that has touched: the beginning of the trace came out
    as a fan of strands, and fluid paint drew the fan into a straight cut. The brush has sat where its pile already lies as a spot:
    the edge of the spot goes by the touch of the crest that has touched last of all. At a fast entry all touch at once, and
    the place is the former one. The answer — a place on the path, px."""
    oblique = reserve[window][:, where] > 0
    later = (s[window][np.argmax(oblique, axis=0)] - s[ia] - lags[where])[oblique.any(axis=0)]
    return float(s[ia]) + (max(float(later.max()), 0.0) if len(later) else 0.0)


def _fan(with_, s, p, reserve, ia, window, pm, force, strand):
    """D1b, row 3: the landing of a loaded brush on the edge — a fan by the pressure of the hand. A brush that is being set touches the
    canvas first with the middle: the clot of paint on the tips holds it as a hill, and the pile parts to the width as the hand
    presses on: from the first touch to 85 % of the loaded pressure — by the share of a half-width `(the share of the path of the pressure)^_BLOT[17]`;
    the pile that has lain lies.
    A crest lies when the opening has reached its place on the brush; a long strand (a lower threshold) — earlier, a short one —
    later (`_BLOT[18]` by the rank of the strand): the edge of the landing — a fan of strands. The length of the landing — the path over which the hand gathers
    pressure: a blow sets the brush at once, a slow gathering — with a long tongue. The answer: by how many px a crest lags (nr,)
    behind the first point of touch."""
    r = p[window] / max(pm, 1e-6)
    sh_ = np.maximum.accumulate(clamp((r - r[ia]) / max(0.85 - r[ia], 1e-6), 0.0, 1.0) ** CH_._BLOT[17])
    needed = clamp(np.abs(with_.center / with_.half_width) * force * (1.0 - CH_._BLOT[18] * strand), 0.0, 1.0)
    i = np.minimum(np.searchsorted(sh_, needed, side='left'), len(sh_) - 1)
    oblique = reserve[window] > 0   # and not earlier than the crest has touched by its own threshold
    self = np.where(oblique.any(axis=0), s[window][np.argmax(oblique, axis=0)], s[window][-1])
    return np.maximum(np.maximum(s[window][i], self) - s[ia], 0.0)


def _blot(with_, s, p, reserve, W, thick, flat, speed_smooth, merged, even_const=0.0):
    """Item 18: the ends of the trace — a spot of touch of the bent pile, and not a cut-off of the path. A pressed hair lies on the canvas not as a point:
    the more pressure a crest has above the threshold of touch, the longer it has lain along the stroke (the length — by the excess of the pressure).
    At the middle of the touch the excess is greatest, to the edges it dies away (on the edge — a dome of thresholds, flat — a dome of the lengths of the pile
    at the corners of the ferrule): the spot of a brush that has been set and that has been stopped under the pressure — an oval, and the ends of the trace are round.
    The middle of the spot reaches the first and the last point of the path, the edges lag. A loaded brush the paint floods, and the spot
    is solid; at a half-empty hard one every strand lies in its own way — the edge of the landing is ragged, by the fingers of the strands
    (`_strands_blots`). A lifted brush (the pressure taken off at the end) leaves no spot: its end — the coming off of the strands. The answer: the ends —
    at each (0 — the landing, 1 — the stop; a place on the path; by how many px the edge lags at a crest (nr,) and at a place on
    the brush (nm,)) — `_lay` lays them on the canvas; how far the brush is stopped under the pressure (0…1)."""
    N, nr = reserve.shape
    exists = np.nonzero((p > 0.02) & (reserve > 0).any(axis=1))[0]   # the ends of the trace — where the pile has touched and where it has left: the hand gathers pressure not from the first point of the path
    if not len(exists):
        return [], 0.0
    ia, ib = int(exists[0]), int(exists[-1])
    stroke_t = float(s[ib] - s[ia])
    end_points, stood = [], 0.0
    if stroke_t < 2.0:
        return end_points, stood
    t = with_.center / with_.half_width
    strands = _strands_blots(with_, thick, flat, merged, even_const)
    picked_len = max(float(s[int(np.argmax(p >= 0.85 * float(p.max())))] - s[ia]), 0.0)   # item 18a: the hand gathers pressure along the stroke — the brush sits down over this whole length
    for end, window in ((0, s <= s[ia] + min(max(0.5 * W, picked_len), stroke_t / 3.0)), (1, s >= s[ib] - min(CH_._BLOT[3] * W, stroke_t / 4.0))):
        pm = float(p[window].max())
        e = reserve[window].max(axis=0) - (CH_._BLOT[2] * flat + CH_._BLOT[12] * thick * (1.0 - flat)) * pm * t * t   # on the edge: the clot of paint on the tips of a loaded brush — a hill towards the middle, the corners touch later
        where = np.nonzero(e > 0)[0]
        if not len(where):
            continue
        halfwidth = 0.5 * float((with_.center + with_.halfwidth)[where].max() - (with_.center - with_.halfwidth)[where].min())
   # whether the brush is under the pressure at this end: a lifted one leaves no spot by the hand, a torn-off one leaves it
        if end == 0:
   # a blow: the hand has gathered the pressure over the first three pixels — the brush has lain at once, the end face flat (a plate, item 2d);
   # a brush that is being set (an entry from `_BLOT[9]` px) sits down as a spot
            entry = float(s[int(np.argmax(p >= 0.85 * pm))] - s[ia])
            force = float(clamp((entry - CH_._BLOT[8]) / (CH_._BLOT[9] - CH_._BLOT[8]), 0.0, 1.0))
        else:
   # a spot is left by a brush that has been stopped under the pressure ("the stop": the speed of the hand at the end below `_END[0]`);
   # a torn-off one ends with a break-off, a lifted and stopped one at the dying of the pressure (a wedge, item 16) — with the coming off of the strands and an end face
            z = float(clamp((pm / max(float(p.max()), 1e-6) - CH_._BLOT[10]) / CH_._BLOT[11], 0.0, 1.0))
            force = z * z * (3.0 - 2.0 * z) * (speed_smooth[-1] < CH_._END[0])
        z = float(clamp((pm - CH_._BLOT[13]) / CH_._BLOT[14], 0.0, 1.0))   # a light hand does not bend the pile: the brush touches with the tips, the end face as it was (item 2a)
        if end == 1: stood = force * z * z * (3.0 - 2.0 * z)
        len_ = min((CH_._BLOT[0] - (CH_._BLOT[0] - CH_._BLOT[1]) * flat) * halfwidth, 0.3 * stroke_t) * force * z * z * (3.0 - 2.0 * z)
        if len_ < 0.5:
            continue
        e = clamp(e * strands[end], 0.0, None)
        oval = lambda c=None: len_ * (1.0 - clamp(e * (1.0 if c is None else 1.0 + strands[2][0] * (strands[2][1] - c)) / max(float(e[where].max()), 1e-6), 0.0, 1.0) ** CH_._BLOT[7])
        lags = even_map = oval()
        if end == 0 and thick * (1.0 - flat) > 0.0:
            lags = even_map = np.maximum(lags, _fan(with_, s, p, reserve, ia, window, pm, thick * (1.0 - flat), strands[2][1]))
        if end == 1 and strands[2][0] > 0.0:
   # D1, row 5: the strands apart around such a middle of the rank at which the area of the spot is the same as at an even oval
   # (the edge on the mean in the same place: the paint at the end of the stroke is the same) — by dividing in half, without random numbers
            lo, hi = 0.0, 1.0
            for _ in range(24):
                c = 0.5 * (lo + hi)
                lo, hi = (c, hi) if float(((oval(c) - even_map) * with_.halfwidth).sum()) < 0.0 else (lo, c)
            lags = oval(0.5 * (lo + hi))
   # a loaded brush the paint floods between the crests: the edge of the spot goes by the place on the brush, and not in the steps of the crests
        along_spot = lambda resp_: resp_[with_.ridge_center] + thick * (np.interp(with_.u, with_.center, resp_) - resp_[with_.ridge_center])
        end_points.append((end, _landing_spot(s, ia, window, reserve, where, lags) if end == 0 else float(s[ib]), lags, along_spot(lags)))
        if lags is not even_map:   # D1, row 5: an even oval of the same stop — by it the paint of the overflow is measured (`_ridge_end`): the strands apart move the edge, and the paint of a strand is the same
            end_points[-1] += (even_map, along_spot(even_map))
    return end_points, stood


def _as_blot(mask, out, spot_mask, spot_mask0, s, W):
    """Item 18: the spot of touch at the ends (`_lay`) — by a multiplier of the laying (N, nm). D1, row 5: if the edge of the stop goes
    by the strands (`spot_mask0` — the same spot as an even oval), a strand has as much paint as at the oval: a strand that has stood
    earlier lays its own on a shorter end more thickly, the one that has gone farther — thinner (in the window of the end of the stroke)."""
    if spot_mask is None:
        return mask
    various = np.nonzero((spot_mask != spot_mask0).any(axis=1))[0] if spot_mask0 is not None else []
    if len(various):
        ok = s >= s[various[0]] - CH_._BLOT[3] * W
        was_would, became = (out[ok] * mask[ok] * spot_mask0[ok]).sum(axis=0), (out[ok] * mask[ok] * spot_mask[ok]).sum(axis=0)
        mask[ok] *= np.where(became > 0.0, was_would / np.maximum(became, 1e-300), 1.0)[None, :]
    return mask * spot_mask


def _along_oval(bulge, as_oval):
    """D1, row 5: the paint of the overflow by the places on the brush (N, nm) — as much as there is at an even oval of the stop
    (`as_oval`, (N, nm) or None): the strands apart move the edge, and do not take away the overflow."""
    return bulge if as_oval is None else bulge * (as_oval.sum(axis=0) / np.maximum(bulge.sum(axis=0), 1e-300))[None, :] * (bulge.sum(axis=0) > 0)


def _along(offset, drags, ferrule, limit):
    """How far the tip of a crest lies ahead of the brush along the stroke (N, nr), px (at a lagging strand — less than zero); thick
    paint at a brush flat holds the strands by the ferrule — not farther than `limit`."""
    vd = offset[None, :] * drags[:, None]
    return vd + (limit * np.tanh(vd / limit) - vd) * ferrule if ferrule > 0 else vd


def _along_hair(lag, fin, drags, ferrule, limit):
    """How far the tips lie ahead of the brush along the pile (N, len(torn)), px: the lag of a strand (`tows` — (N,), with the
    tilt of the brush) and the place of the tip; thick paint at a brush flat holds the strands by the ferrule — not farther than `limit`."""
    vd = lag[None, :] * drags[:, None] + fin[None, :]
    if ferrule > 0:
        vd = vd + (limit * np.tanh(vd / limit) - vd) * ferrule
    return vd


def _ahead(k_, with_, path, p, W, flat, thick, palette_knife, speed_smooth):
    """K8b: how far the tip of a crest lies ahead of the brush along the stroke (N, nr), px, — by the same count as `on_canvas` in
    `put_stroke` (the lag of a strand is gathered over the first width of the path from the touch), without the stop at the end: the landing needs
    only the entry. The answer: this and how far the brush is already dragged (N,), 0…1."""
    touched_at = path['s'][int(np.argmax(p > 0.02))]
    drags = (1.0 - np.exp(-np.maximum(path['s'] - touched_at, 0.0) / W)) * _stood(k_, palette_knife, flat, speed_smooth)
    ferrule = 0.0 if (palette_knife or k_.shape == 'round_') else flat * thick
    vdol_k = 1.0 + 2.0 * np.sin(np.radians(clamp(path['tilt_val'], 0, 85)))
    return _along(with_.lag + (_LAG_GR[0] + _LAG_GR[1] * W) * ferrule * with_.lag_gr, vdol_k * drags, ferrule, _FERRULE * W), drags


def _lay(end_points, with_, s, offset, drags, ferrule, limit):
    """Item 18: the spot of touch (`_blot`) on the canvas. The tips of the strands lag behind the brush along the stroke (`lags_r`, `tows`), and
    the place of a crest on the canvas is not the place of the brush on the path: the edge of the spot is measured from the first and the last point of the path by the
    canvas, to where the tip has lain. The answer: whether the crest lies (N, nr) and the place on the brush (N, nm); (None, None) — the ends as they were."""
    if end_points is None:
        return None, None
    vd = _along(offset, drags, ferrule, limit)
    lies, lezhit_m = np.ones(vd.shape), np.ones((len(s), len(with_.u)))
    for end, s0, lags, along_spot in (q[:4] for q in end_points):
        for komu, lag, back_idx in ((lies, lags, -vd), (lezhit_m, along_spot, -vd[:, with_.ridge_center])):   # vd — forward along the stroke, at a lagging strand it is less than zero
            z = clamp((((s - s0)[:, None] - back_idx) if end == 0 else ((s0 - s)[:, None] + back_idx)) / 1.5 - lag[None, :] / 1.5 + 0.5, 0.0, 1.0)
            komu *= z * z * (3.0 - 2.0 * z)
    return lies, lezhit_m


def _bulge(s, p, speed_smooth, W, thick):
    """Item 18: the overflow at the stop. A loaded brush drives before itself a roll of paint squeezed out of the pile; when it is
    stopped (the speed of the hand at the end of the stroke below `_END[0]` — that is how a "stop" ends), the roll stays where
    the brush has stood: over the length `_NAPLYV[1]` of the width at the end there is more paint than in the body, and it lies over the spot of touch
    (`_blot`). The roll is gathered by the whole stroke, and not by the tip: it does not grow poor together with the drop. Thin paint does not hold a roll.
    The answer: how many thicknesses of the full film lie above the trace (N,)."""
    if thick <= 0 or speed_smooth[-1] >= CH_._END[0]:
        return np.zeros(len(p))
    exists = np.nonzero(p > 0.02)[0]
    z = clamp(1.0 - (s[exists[-1]] - s) / max(min(CH_._NAPLYV[1] * W, 0.35 * float(s[exists[-1]] - s[exists[0]])), 1e-6), 0.0, 1.0)
    return CH_._NAPLYV[0] * thick * z * z * (3.0 - 2.0 * z) * (p > 0.02)


def _shut(rim, window, flank):
    """D1, row 4: the plait of the roll — solid along the outer edge of the trace: a slit in the outermost strand shorter than the window (2·`window` + 1
    steps of the path, `_ROLLER[10]` of the width of the brush) it covers over its dashes, and does not dive into every one. The edge is "closed" along
    the stroke: the outermost in the window, then the innermost in the window; where the trace narrows for long (a lifted strand, a rounded
    stop, the coming off), the closed edge — the edge itself, the plait does not go past the trace. `rim` — the number of the outermost sample by the
    rows of the path (at a row without a trace — the middle of the brush), `flank` — 0 or 1."""
    e_ = rim * (1 if flank == 0 else -1)   # less — outwards
    for f in (np.min, np.max):
        e_ = f(np.lib.stride_tricks.sliding_window_view(cover(e_, window, edge=True), 2 * window + 1), axis=1)
    return e_ * (1.0 if flank == 0 else -1.0)


def _roller_sides(D, with_, k_, p, width_share, Out, Hg, uneven, i0, i1, f0, f1, ds, W, thick, no):
    """Item 19: the roll along the sides. A pressed loaded brush squeezes paint out of the pile to the edges; it lies as a crest at the
    edge of the trace on both sides: a steep slope outwards, a gentle one — to the body (item 19a: a roll about 0.12 of the width of the brush wide, the top at the edge itself). The paint is taken from the body: as much as has landed in the crests,
    so much has not landed under the pile (`D` — the paint by the samples of the profile, (N, nm); the sum is the same). The share — with the thickness and the pressure (`_ROLLER[1..2]`: above 0.6 — in the same place where a thick brush lays a thinner layer, `layer_from_pressure`; a light hand and the coming off do not squeeze), at
    an emptying brush it dies away; thin paint (thick = 0) holds no crest. Every side has its own share — by the reserve of its
    outermost strand (`groove.uneven_supply`); what is squeezed out does not lie in the same place but over the length `_ROLLER[3]` of the width of the stroke: the crest
    goes now higher, now lower and not by a ruler — by the edge of the trace as it has landed (a pressed-in strand, a ragged edge, the coming off).
    There are no random numbers. A narrow one with a sharp tip, a round one, a palette knife, and with `no` — a soft one, a wiped one, a dry one, a sparingly
    loaded one, a non-covering one and a fluid one — as they were (the same array)."""
    V_ = CH_._ROLLER
    force = 0.0 if no or k_.shape != 'flat' else thick * (1.0 - _pointed(W, k_.point)) * V_[0] * float(clamp((100.0 / W) ** 0.5, 1.0, 1.12))   # the edge of the pile squeezes it out: at a narrow brush its share is bigger (item 19a: not by much — the body is not thinner than 0.7 of the former)
    if force <= 0 or with_.nm < 8 or with_.nr < 3:
        return D
    full_share = clamp(((Out / Hg[None, :]).mean(axis=1) - V_[8]) / V_[9], 0.0, 1.0)
    presses = clamp((p - V_[1]) / V_[2], 0.0, 1.2) * (full_share[i0] * f0[:, 0] + full_share[i1] * f1[:, 0])
    row = D.sum(axis=1)
    live = (row > 0) & (presses > 0)
    if not live.any():
        return D
    threshold, m = (0.25 * row / np.maximum(np.count_nonzero(D, axis=1), 1))[:, None], with_.nm // 2   # the edge of the trace — the outermost sample where the paint is not less than a quarter of the mean over the row; it is looked for from its own side to the middle
    rim = np.argmax(D[:, :m] > threshold, axis=1), with_.nm - 1 - np.argmax(D[:, :with_.nm - m - 1:-1] > threshold, axis=1)
    step = (W / with_.nm) * width_share   # px between the samples (N,)
    n = max(int(round(V_[3] * W / ds)), 1)
    kernel = np.hanning(n + 2)[1:-1]; kernel = kernel / kernel.sum()
    body = 0.25 * float(np.median((row / np.maximum(np.count_nonzero(D, axis=1), 1))[live]))   # D1, row 4: the edge for the closing — where the paint is not less than a quarter of the mean over the body of the stroke: a dying row (a rounded stop, the coming off) does not carry it outwards
    kromka_t, full_level = (np.argmax(D[:, :m] > body, axis=1), with_.nm - 1 - np.argmax(D[:, :with_.nm - m - 1:-1] > body, axis=1)), ((D[:, :m] > body).any(axis=1), (D[:, with_.nm - m:] > body).any(axis=1))
    okno_kr = max(int(round(0.5 * V_[10] * W / ds)), 1) if V_[10] > 0 else None   # D1, row 4: the half-window of the closing of the edge, in steps of the path
    spot, steep_val, breadth = max(V_[5] * W, 1.0), max(V_[6] * W, 0.6), max(V_[7] * W, 1.0)
    zh_ = np.nonzero(live)[0]   # the crest is counted only in the band at the edge: farther than 3 of its widths there is no paint
    k = np.arange(-1, min(int(np.ceil((spot + 3.0 * breadth) / (0.5 * W / with_.nm))) + 2, with_.nm))[None, :]   # with a margin for the gathered pile; it does not depend on the stroke
    share, ridges = np.zeros(len(p)), []
    for flank, gr in ((0, 0), (1, with_.nr - 1)):
        supply = uneven[:, gr] / max(float(uneven[:, gr].mean()), 1e-6)
        supply = clamp(supply[i0] * f0[:, 0] + supply[i1] * f1[:, 0], 0.0, 2.0) ** V_[4]
        part = 0.5 * force * presses * supply * live   # the share of the paint of a row — into this side: as much as has landed in the crest, so much has not landed under the pile
        share += part
        lay = np.convolve(part * row, kernel)   # what is squeezed out lies behind, over the length of the memory of the crest
        lay, behind_end = lay[:len(p)][zh_], float(lay[len(p):].sum())
        lay[-min(len(zh_), n):] += behind_end / min(len(zh_), n)   # what the brush has not had time to leave stays at the end of the trace
   # the crest — a roll of paint along the side: after every tooth of a ragged edge it does not jump, it goes along it smoothly
        e_ = rim[flank] if okno_kr is None else _shut(np.where(live & full_level[flank], kromka_t[flank], m if flank == 0 else with_.nm - 1 - m), okno_kr, flank)
        kr = (np.convolve(e_ * live, kernel, 'same') / np.maximum(np.convolve(live * 1.0, kernel, 'same'), 1e-9))[zh_]
        jj = (np.floor(kr).astype(np.intp)[:, None] + k) if flank == 0 else (np.ceil(kr).astype(np.intp)[:, None] - k)   # the samples from the edge inwards (well, K)
        d = ((jj - kr[:, None]) if flank == 0 else (kr[:, None] - jj)) * step[zh_, None] - spot
        good = (jj >= 0) & (jj < with_.nm)
        jj = np.where(good, jj, 0)
   # after every tooth of the ragged edge the crest does not jump; with `_ROLLER[10]` (D1, row 4) it lies also into the slit of the outermost
   # strand, and the outermost sample takes it by the share by which its band lies inside the edge
        edge = (d > -spot - 0.5 * step[zh_, None]) * (D[zh_[:, None], jj] > 0) if okno_kr is None else clamp((d + spot) / step[zh_, None] + 1.0, 0.0, 1.0)
        weight = np.where(d < 0, np.exp(-(d / steep_val) ** 2), np.exp(-(d / breadth) ** 2)) * edge * good
        ridges.append((jj, weight * (lay / np.maximum(weight.sum(axis=1), 1e-9))[:, None]))
    D *= (1.0 - np.minimum(share, 0.5))[:, None]
    for jj, ridge_center in ridges:
        np.add.at(D, (zh_[:, None], jj), ridge_center)   # outside the trace the weight is zero, and their place is common: to add, not to assign
    return D


def _window(a, ri, rj):
    """The mean over a rectangle (2ri+1)×(2rj+1) through the accumulated sums. Beyond the edge — zero."""
    if ri > 0:
        k = 2 * ri + 1
        c = np.cumsum(cover(a, ((ri + 1, ri), (0, 0))), axis=0)
        a = (c[k:] - c[:-k]) / k
    if rj > 0:
        k = 2 * rj + 1
        c = np.cumsum(cover(a, ((0, 0), (rj + 1, rj))), axis=1)
        a = (c[:, k:] - c[:, :-k]) / k
    return a


def _column(V, x, y, W):
    """Item 21: how many thicknesses of the body (`_body`, in the square of the end of the stroke with a margin; x, y — where the body of the trace has ended) the
    highest place of the fresh film of a pass stands at. The threshold "is there a clot" — `_COM[9]`."""
    r = int(np.ceil(1.5 * CH_._COM[5] * W))
    p_ = V[max(int(y) - r, 0):int(y) + r + 2:2, max(int(x) - r, 0):int(x) + r + 2:2]   # every other pixel: this is only the threshold
    p_ = p_[p_ > 0.0]
    return float(V.max() / _body(p_)) if len(p_) else 0.0


def _clump_zone(com, D, Xl, Yl, u, bh, bw, W, V):
    """Item 21: where the brush, leaving the canvas, has left a clot — the pixels of the rectangle of the pass (the mask): the last `_COM[5]` of the width
    of the trace (by the canvas, from the place where its body has ended, and everything beyond) and the rows of the path where a clot of the break-off has landed (`com`,
    (N, nm)). The body of the stroke does not enter the zone. The strands — the traces of the hairs themselves (`Xl`, `Yl` — where a hair went at every step,
    `u` — its place across the brush, px): at a curved end a strand bends together with the groove. The answer: None or (y0, x0, the mask,
    the strand, the path) — the window of the end of the stroke in the rectangle of the pass, the zone in it and for every pixel of the window — the number of the strand (-1 — a hair
    has not gone here) and the path along it, px (zero — where the body of the trace has ended)."""
    paints = D.sum(axis=1) + com.sum(axis=1)
    if not paints.any():
        return None
    posl = int(np.nonzero(paints >= 0.25 * np.median(paints[paints > 0.0]))[0][-1])   # where the body of the trace ends: further — only the whiskers of the strands
    clots = com.any(axis=1)
    if _column(V, Xl[posl].mean(), Yl[posl].mean(), W) <= CH_._COM[9]:
        return None   # there is no column at the end (the brush has lifted): there is nothing to settle, there is no count
    xm, ym = Xl.mean(axis=1), Yl.mean(axis=1)
    until = np.hypot(xm - xm[posl], ym - ym[posl])   # by the canvas, not by the path: at a flick the strands lag and lie shorter than the path
    rows = (clots | (np.arange(len(paints)) > posl) | (until <= CH_._COM[5] * W)) & (paints > 0.0)
    iy, ix, r = np.rint(Yl[rows]).astype(np.intp), np.rint(Xl[rows]).astype(np.intp), int(np.ceil(CH_._COM[5] * W))
    y0, y1 = max(min(int(iy.min()) - 2, int(ym[posl]) - r), 0), min(max(int(iy.max()) + 3, int(ym[posl]) + r + 2), bh)   # the window of the end of the stroke: the count goes only in it
    x0, x1 = max(min(int(ix.min()) - 2, int(xm[posl]) - r), 0), min(max(int(ix.max()) + 3, int(xm[posl]) + r + 2), bw)
    if y1 <= y0 or x1 <= x0:
        return None
    h, w = y1 - y0, x1 - x0
    zone = np.zeros((h, w), dtype=bool)
    zone[clamp(iy - y0, 0, h - 1), clamp(ix - x0, 0, w - 1)] = True
    zone = (_neighbours(_neighbours(zone * 1.0)) > 0.0) | ((np.arange(x0, x1)[None, :] - xm[posl]) ** 2 + (np.arange(y0, y1)[:, None] - ym[posl]) ** 2 <= (CH_._COM[5] * W) ** 2)   # a sample lies with its kernel into a pixel beyond
   # the strands of the window: a hair paints the pixels with its own number and its own path
    owns = np.nonzero(rows | (until <= 1.25 * CH_._COM[5] * W))[0]   # the rows of the path at the zone: by them the thickness of a strand next to the clot is measured too
    with_ = int(owns[0])   # the path of a hair is accumulated in a row — from the first such row
    through = max(int(max(len(u) - 1, 1) / max(u.max() - u.min(), 1e-6) + 1e-6), 1)   # the hairs are denser than a pixel — every such one is taken: the step across is not wider than 1 px, the gaps are closed by the neighbours
    Xo, Yo, u = Xl[with_:, ::through], Yl[with_:, ::through], u[::through]
    path = np.concatenate([np.zeros((1, Xo.shape[1])), np.cumsum(np.hypot(np.diff(Xo, axis=0), np.diff(Yo, axis=0)), axis=0)])
    back_idx = np.nonzero(until[:posl + 1] <= 0.5 * CH_._COM[5] * W)[0][0]
    length = float(until[back_idx])
    forward = 0.0 if length <= 1.0 else ((Xl[posl, ::through] - xm[posl]) * (xm[posl] - xm[back_idx]) + (Yl[posl, ::through] - ym[posl]) * (ym[posl] - ym[back_idx])) / length
    path = path - path[max(posl - with_, 0)][None, :] + forward   # the zero of the path — across the stroke at the end of the body: on a straight stroke the path is x
    if len(owns) < len(Xo):
        Xo, Yo, path = Xo[owns - with_], Yo[owns - with_], path[owns - with_]
    jy, jx = np.rint(Yo).astype(np.intp) - y0, np.rint(Xo).astype(np.intp) - x0
    here = (jy >= 0) & (jy < h) & (jx >= 0) & (jx < w)
    where = jy[here] * w + jx[here]
    S = np.stack([np.bincount(where, weights=q, minlength=h * w) for q in (None, np.broadcast_to(u[None, :], Xo.shape)[here], path[here])], axis=-1).reshape(h, w, 3)   # how many samples have landed in a pixel, the sum of their places across the brush and of the paths
    holes = S[..., 0] == 0.0   # between the samples: the strand and the path — from the neighbours
    if holes.any():
        S = np.where(holes[..., None], _neighbours(S), S)
    exists = S[..., 0] > 0.0
    divide = np.where(exists, S[..., 0], 1.0)
    strand = np.where(exists, np.rint(S[..., 1] / divide - u.min()), -1.0).astype(np.intp)
    return y0, x0, zone, strand, S[..., 2] / divide


def _accumulated(a, axis):
    """The accumulated sum along an axis with a zero in front — for `_sum_along`."""
    c = np.zeros(a.shape[:axis] + (a.shape[axis] + 1,) + a.shape[axis + 1:])
    np.cumsum(a, axis=axis, out=c[(slice(None),) * axis + (slice(1, None),)])
    return c


def _sum_along(c, k0, k1, axis):
    """The sum of the neighbours from k0 to k1 (shifts, inclusively) along an axis of an array by its accumulated sum `c` (`_accumulated`). Beyond the edge — zero."""
    n = c.shape[axis] - 1
    i = np.arange(n)
    return np.take(c, clamp(i + k1 + 1, 0, n), axis=axis) - np.take(c, clamp(i + k0, 0, n), axis=axis)


def _mean(a, R):
    """The mean over a square (2R+1)², beyond the edge — zero. `a` — (h, w)."""
    return _sum_along(_accumulated(_sum_along(_accumulated(a, 0), -R, R, 0), 1), -R, R, 1) / (2 * R + 1) ** 2


def _neighbours(a):
    """The sum over a 3×3 square (beyond the edge — zero) over the two first axes: a count by slices, without accumulated sums."""
    b = np.zeros((a.shape[0] + 2, a.shape[1] + 2) + a.shape[2:])
    b[1:-1, 1:-1] = a
    b = b[:-2] + b[1:-1] + b[2:]
    return b[:, :-2] + b[:, 1:-1] + b[:, 2:]


def _body(V):
    """The thickness of the body of a stroke: the median of the film by the paint (half of the paint lies thinner), the clot is cut off at three medians by
    pixels — a thin haze at the edge and the clot itself do not shift it."""
    p_ = V[V > 0.0]
    p_ = np.sort(np.minimum(p_, 3.0 * np.median(p_)))
    c = np.cumsum(p_)
    return float(p_[np.searchsorted(c, 0.5 * c[-1])])


def _settled(V, color, W, zone, one=False):
    """Item 21: a clot of paint at the end of a stroke settles. Thick paint does not stand as a column: where the fresh film at the end of the stroke (`zone`,
    `_clump_zone`) has landed as a clot (above `_COM[8]` thicknesses of the body: the roll of the stop — `_ridge_end`, the clot of the tear-off and of the break-off — `Com`,
    the paint of the strands gathered at the end), the clot flows down as a gentle roll around the place where it has landed. The count goes by the strands — the traces of
    the hairs (`_clump_zone`: every pixel has the number of a strand and the path along it; at a curved end a strand bends with the groove): everything
    that at the clot is above `_COM[6]` thicknesses of its own strand (the grooves of the strands go through the roll) lies
    along the strand as a roll with a smooth fall from the place of the clot — `_COM[2]` thicknesses of the body per width of the brush: the crest where the clot has stood,
    to the body the height goes without a step. Sideways the paint spreads only over the neighbouring strands of its own band of the set (not farther
    than `_COM[12]` of the width of the brush; what has no place there — twice and four times farther): the clot does not paint another band. Above `_COM[0]`
    thicknesses of the body (by the film without grooves — the mean over `_COM[3]` of the width of the brush; a crest of a groove — not above `_COM[10]` of that)
    the roll does not grow — a big clot lies wider; a thin film does not hold a clot — the layer on it is not thicker than `_COM[1]` of its thicknesses,
    on the haze at the edge (thinner than `_COM[7]` of the body), on the bare ground and out of the zone of the end the paint does not flow. What has not found a place —
    stays in its own strand. The paint is the same amount (the sum is the same), the colour goes with the paint. The body is measured at the end of the stroke (the window of the zone
    with a margin of half of `_COM[5]` of the width). The count — one pass: the height of the roll of a strand is found by dividing in half (`_COM[4]`
    times). There are no random numbers. The answer: V, the colour (the same arrays, if there is no clot)."""
    K_ = CH_._COM
    if zone is None:
        return V, color
    V0, cvet0, (zy, zx, mask, P, Q), field = V, color, zone, int(round(0.5 * K_[5] * W))
    h, w = mask.shape
    oy, ox = max(zy - field, 0), max(zx - field, 0)   # the count — in the window of the end of the stroke with a margin: the body is measured next to the end, the beginning of a long stroke does not change the end
    V = V0[oy:zy + h + field, ox:zx + w + field]
    about = V[V > 0.0]
    if not len(about):
        return V0, cvet0
    body = _body(about)
    v, v_pryadi = V0[zy:zy + h, zx:zx + w], P >= 0
    mask = mask & v_pryadi
    com = mask & (v > K_[8] * body)
    if not com.any():   # the clot — what stands as a column; the crests of the grooves and the side roll at the end of the stroke — not a clot
        return V0, cvet0
    c_ = None if one else cvet0[zy:zy + h, zx:zx + w]   # a stroke in one paint does not change the colour — the clot lies with the paint of its own film
    n, p = int(P.max()) + 1, np.where(v_pryadi, P, 0)

    def along_strands(a, where=None):
        """The sum over the pixels of every strand."""
        return np.bincount(P[v_pryadi] if where is None else p[where], weights=a[v_pryadi] if where is None else a[where], minlength=n)

    r = max(int(round(K_[3] * W)), 2)
    u_koma = _mean(com * 1.0, r) > 0.5 / (2 * r + 1) ** 2
    even_const = (v >= K_[7] * body) & ~u_koma & v_pryadi
    count = along_strands(even_const * 1.0)
    strand = np.where(count > 0, along_strands(v * even_const) / np.maximum(count, 1), body)   # the thickness of a strand at the end of the stroke without a clot: a groove — a strand thinner, a crest — thicker
    base = (K_[6] * np.minimum(strand, body))[p]
    above = mask & u_koma & (v > base)   # the clot settles, and what is above the base close to it
    film = np.where(above, base, v)
    Sl = v - film   # the clot: what is above the base of its own strand
    smoothly = _mean(film, r)
    Me = clamp(np.minimum(K_[0] * body - smoothly - K_[10] * (film - smoothly), K_[1] * smoothly), 0.0, None) * (mask & (v >= K_[7] * body))   # that much of a roll the film holds here
    E, holds, where = along_strands(Sl, above), along_strands(Me), along_strands(Sl * Q, above)   # the clot of a strand: how much paint, how much place, where it lies (with the weight of the paint)
    spot = Me > 0.0
    pm, qm, me = p[spot], Q[spot], Me[spot]   # the pixels where the roll will lie: the strand, the path, how much it holds
    if c_ is None:
        kr, band = np.zeros((n, 0)), np.zeros(n, dtype=np.intp)
    else:
        kr = np.stack([along_strands(c_[..., k] * Sl, above) for k in range(3)], axis=1)   # the paint of the clot of a strand by channels
        tone = np.stack([np.bincount(pm, weights=c_[..., k][spot], minlength=n) for k in range(3)], axis=1) / np.maximum(np.bincount(pm, minlength=n), 1)[:, None]   # the colour of the film of a strand where the roll will lie
        band = np.cumsum(np.concatenate([[0], np.abs(np.diff(tone, axis=0)).max(axis=1) > K_[11]]))   # the band of the set: neighbouring strands of one paint

    def aside(what, receiver, rb):
        """The paint of the strands spreads evenly over the strands of its own band of the set, not farther than rb; with nowhere to go — it stays in its own."""
        rb = min(rb, n - 1)   # at a narrow brush there are fewer strands than steps aside
        how_much, cuts = np.zeros(n), [(slice(max(d, 0), n - max(-d, 0)), slice(max(-d, 0), n - max(d, 0))) for d in range(-rb, rb + 1)]
        for but_, b_ in cuts:   # strand b gives to strand a
            how_much[b_] += receiver[but_] & (band[but_] == band[b_])
        result = [q * (how_much == 0.0).reshape((n,) + (1,) * (q.ndim - 1)) for q in what]
        for but_, b_ in cuts:
            share = (receiver[but_] & (band[but_] == band[b_])) / np.maximum(how_much[b_], 1.0)
            for q, r_ in zip(what, result):
                r_[but_] += q[b_] * share.reshape((-1,) + (1,) * (q.ndim - 1))
        return result

    Hm, c = K_[0] * body, K_[13] * body

    def wedge(A, from2, top):
        """The roll of a strand: the height falls from the place of the clot in an even slope, the sole is rounded (there is no break at the body), not above the place (`top`)."""
        z = np.maximum(A - from2, 0.0)
        return np.minimum(np.where(z < c, z * z / (2.0 * c), z - 0.5 * c), top)

    ridge, ost, rb = np.zeros(len(pm)), E, max(int(round(K_[12] * W)), 1)
    E, goes = np.zeros(n), (ost, where, kr)
    where, kr = np.zeros(n), np.zeros(kr.shape)
    for circle in range(3):   # sideways: first to the neighbouring strands; what has no place in them — farther
        e2, g2, k2 = aside(goes, holds > E, rb << circle)
        E, where, kr = E + e2, where + g2, kr + k2
        exists = (E > 0.0)[pm]
        pe = pm[exists]
        from2 = np.abs(qm[exists] - (where / np.maximum(E, 1e-300))[pe]) * (K_[2] * body / W)   # the fall of the roll from the place of the clot
        top = np.maximum(me[exists] - K_[14] * from2, 0.0)   # that much does the place hold: the ceiling falls from the place of the clot
        lo, hi = np.zeros(n), np.full(n, Hm + c + (from2.max() if len(from2) else 0.0))
        for _ in range(int(K_[4])):   # the height of the roll of a strand — by dividing in half
            A = 0.5 * (lo + hi)
            little = np.bincount(pe, weights=wedge(A[pe], from2, top), minlength=n) < E
            lo, hi = np.where(little, A, lo), np.where(little, hi, A)
        kl = wedge(hi[pe], from2, top)
        s = np.bincount(pe, weights=kl, minlength=n)
        ridge[exists] = kl * np.minimum(E / np.maximum(s, 1e-300), 1.0)[pe]
        ost = np.where(E - s > 1e-6 * body, E - s, 0.0)
        if not ost.any() or circle == 2:
            break
        share = ost / np.maximum(E, 1e-300)   # the excess goes farther sideways with its share of the paint
        goes = (ost, where * share, kr * share[:, None])
        E, where, kr = E - ost, where - goes[1], kr - goes[2]
    lay = np.bincount(pm, weights=ridge, minlength=n)
    ridge *= (E / np.maximum(lay, 1e-300))[pm]   # exactly the volume of the clot; what has not found a place — by the same roll above
    layer = np.zeros((h, w))
    layer[spot] = ridge
    empty = ((lay <= 0.0) & (E > 0.0))[p] & above   # strands with no place at all: the clot stays where it has landed
    if empty.any():
        layer[empty] = (Sl * (E / np.maximum(along_strands(Sl, above), 1e-300))[p])[empty]
    touched_map = (layer > 0.0) | above
    V0 = V0.copy()
    V0[zy:zy + h, zx:zx + w] = np.where(touched_map, film + layer, v)
    if c_ is not None:
        cn2 = (c_ * film[..., None] + (kr / np.maximum(E, 1e-300)[:, None])[p] * layer[..., None]) / np.maximum(film + layer, 1e-12)[..., None]
        cvet0 = cvet0.copy()
        cvet0[zy:zy + h, zx:zx + w] = np.where(touched_map[..., None], cn2, c_)
    return V0, cvet0


def _ridge_end(bulge, end_points, with_, s, vd, wid, ds, W):
    """Item 19: the overflow at the stop is read by the light. The paint in the overflow is the same amount (`_bulge`), but it lies not as a gentle
    hill over half the width of the brush but as a roll across the stroke at the edge of the stop: the brush drove a roll before itself and left it
    where it stood. `overflow` — the paint of the overflow by the samples of the profile, as it would lie as a hill, (N, nm). At every place on the
    brush all its paint gathers to the edge of the spot of touch (`_blot`: the edge — an oval, the roll goes by it): the crest at
    `_RIDGE_END[0]` of the width from the edge, outwards — steeply (`[2]` of this length), to the body — gently. The volume for every place on the brush is the same."""
    end = [q for q in (end_points or []) if q[0] == 1]
    if not end or not bulge.any():
        return bulge
    _, s0, _, along_spot = end[0][:4]
    l = max(CH_._RIDGE_END[0] * W, CH_._RIDGE_END[1])
    zh_ = np.nonzero(bulge.any(axis=1))[0]   # the rows of the path where there is an overflow
    d = ((s0 - s[zh_])[:, None] - vd[zh_][:, with_.ridge_center] - along_spot[None, :]) / l - 1.0   # from the crest of the roll inwards, in its lengths
    weight = np.exp(-(d / np.where(d < 0, CH_._RIDGE_END[2], 1.0)) ** 2) * (bulge[zh_] > 0)
    ridge = np.zeros(bulge.shape)
    ridge[zh_] = weight * (bulge.sum(axis=0) / np.maximum(weight.sum(axis=0), 1e-9))[None, :]
    return ridge


def _all(xs, ys, weights, X, Y, D, ii, jj):
    """D1b, row 7: the tip of a crest lays paint over the whole path it has gone in a step. A sample of a pass — a point at the end of
    the step of the path; at the body of a stroke the step is 0.5 px, and the points merge. When the tips catch up with a stopped brush (`_reached`,
    `_stood`), a tip in a step goes 1–1.6 px over the canvas, and the points lay in cross rows — a ladder at the edges
    of the end face. A sample whose tip has gone farther than `_ALL[0]` px from the place at the previous step (X, Y — the places of the tips (N, nm),
    D — the paint, ii, jj — its own samples) is divided evenly among the samples over `_ALL[1]` px back along the passed segment;
    it itself stays in its place (len(ii) of the first samples — its own, the ones written after them with the film of the slits and the roll — are not touched). The new samples — into the end: where there is nothing to divide,
    the fields are added in the former order, bit for bit."""
    before = np.maximum(ii - 1, 0); walked = (ii > 0) & (D[before, jj] > 0.0)   # from where the tip has come in a step
    n0, dx, dy = len(ii), np.where(walked, along_counts(X, ii, jj) - X[before, jj], 0.0), np.where(walked, along_counts(Y, ii, jj) - Y[before, jj], 0.0)
    k = np.where(np.hypot(dx, dy) > CH_._ALL[0], np.ceil(np.hypot(dx, dy) / CH_._ALL[1]), 1.0)
    if (k <= 1.0).all():
        return xs, ys, weights
    ki = k.astype(np.intp)
    who = np.repeat(np.arange(n0), ki - 1)
    t = (np.arange(len(who)) - np.repeat(np.cumsum(ki - 1) - (ki - 1), ki - 1) + 1.0) / k[who]
    share = np.concatenate([1.0 / k, np.ones(len(xs) - n0)])
    return (np.concatenate([xs, xs[who] - dx[who] * t]), np.concatenate([ys, ys[who] - dy[who] * t]),
            [np.concatenate([w * share, w[who] / k[who]]) for w in weights])


def _empty(why, what, X=None, Y=None):
    """v4, 1b: where a pass has ended without a trace — into the dict `why` (`put_stroke`); X, Y — the places of the tips: the rectangle
    of the trace of the brush. The answer — None (a pass without a trace)."""
    if why is not None:
        why['what'] = what
        if X is not None:
            why['trace'] = (int(np.floor(X.min())), int(np.floor(Y.min())), int(np.ceil(X.max())) + 1, int(np.ceil(Y.max())) + 1)
    return None


def _streams(seed):
    """The streams of the chance of a pass from its seed, in the former order: the main one; its own (the former passes are the same); item 2v — the set of paints, the angles;
    item 2g — the side, the end face, the edge; item 2d — the landing of the brush, the narrow brush; item 4 — the grooves, the cut of the end."""
    rng = np.random.default_rng(seed)
    return (rng,) + tuple(np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0]) for _ in range(5))


def _seams(numbers0, with_, rng_b, thick, paint_frac, pick, p_k, step_k, W):
    """The joints of unmixed thick paints on the brush (taken out of `put_stroke` as it was): (the numbers of the crests at the joint, the slit,
    the half-width of the slit px), and the share of the drop that a pressed brush gives to its neighbour per step of the transfer (Nc,)."""
    styk0 = np.nonzero(numbers0[:-1] != numbers0[1:])[0]
    slit = clamp(rng_b.random(len(styk0)) * 1.7 - 0.6, 0.0, 1.0) * thick   # every joint has its own; a third have none
    half_slits = 0.7 + 1.1 * rng_b.random(len(styk0))                               # px
    if pick:
   # item 2g: the slit does not eat a narrow band — it is not wider than a sixth of the smaller of the two bands at the joint
   # (at a band of 6–7 px squeezed by two slits only a thread of paint was left)
        shir_p = np.array([2.0 * with_.halfwidth[numbers0 == q].sum() for q in range(paint_frac)])
        half_slits = np.minimum(half_slits, np.maximum(0.17 * np.minimum(shir_p[numbers0[styk0]], shir_p[numbers0[styk0 + 1]]), 0.7))
    return (styk0, slit, half_slits), thick * clamp((p_k - 0.55) / 0.3, 0.0, 1.0) * (step_k / (1.5 * W))   # the share of the drop to the neighbour per step


def _full_brush(k_, H, Hg, supply_px, drop0, with_, W, alive, sparingly, rvet):
    """D-1-2: how much paint is in a full brush — the volume per unit of the width of a crest: (in the pile, on the tip (nr,)). It does not
    depend on the stroke: without a random load of the crests (`charge0`), without their uneven reserve and load (`soft.supply`, `soft.burden`) and by
    the thickness of the film of the brush itself, and not of the load of the stroke. The shares of `Loaded` — shares of this volume: the same full brush — the same
    paint, by whatever stroke it is laid (a share was multiplied by the capacity of the stroke with its random load: a soft 6 mm over a stroke
    of 40 mm held 7197, over a stroke of 240 mm — 3701, and the paint was taken out of nothing). H, Hg — the film of the stroke and of its crests, supply_px —
    for how many px a unit of the charge of a crest lasts, drop0 — the drop with which a fresh brush sits down (nr,)."""
    Hk = k_.thickness_film(); Hk = Hk if Hk > 0.0 else H
    if sparingly is not None:
        hair = CH_._BREAKTHROUGH[0] * sparingly.widths * CH_._BREAKTHROUGH[2] * W
    elif rvet is not None and rvet.dry:
        hair = _OVERLOAD * rvet.charge * k_.supply * 32.0 * CH_._DRY[7]
    else:
        hair = _OVERLOAD * (1.0 if rvet is None else rvet.charge) * k_.supply * W * (32.0 * CH_._MM / W) ** 0.5 * _narrow_paint(alive, W)
    return Hk * hair, drop0 * (Hk / np.maximum(Hg, 1e-12))


def _from_load(brush_load, spot, full_brush_all, drop0, capacity):
    """D-1: a stroke starts with what is on the brush: in the pile — the share of the paint of a full brush (`_full_brush`) by the place of a crest
    across the brush (`spot` — the number of the basket, (nr,)), on the tip — the share of its drop. While the brush is in the air, the paint from the pile
    comes to the tip: the drop is filled up to what the tip of this crest with such a reserve holds (`drop0`; a full one —
    while there is more than `_LOAD[0]` of the full in the pile), and as much leaves the pile (the capacity (nr,) — the volume of a unit of the charge of a
    crest, in the same units as the drop). The answer: (the charge, the charge of a full brush, the drop) — the charge in the units of this stroke,
    the volume the same (D-1-2)."""
    vors0, konchik0 = full_brush_all
    supply = brush_load.supply[spot]
    hair, drop = vors0 * supply, konchik0 * brush_load.drop[spot]
    topup = np.minimum(np.maximum(drop0 * clamp(supply / CH_._LOAD[0], 0.0, 1.0) - drop, 0.0), hair)
    capacity = np.maximum(capacity, 1e-12)
    return (hair - topup) / capacity, vors0 / capacity, drop + topup


def _into_load(spot, supply, drop, weight=None):
    """D-1: what is left in the pile and on the tips after a stroke — by the places across the brush (`_BASKETS`), as `Brush._remember`:
    the reserve, the drop (nr,) — shares of the paint of a full brush (`_full_brush`; on the tip of a crest loaded more thickly — even above 1);
    an empty place takes from the nearest one. The answer: (the reserve, the drop) by the baskets."""
    if weight is not None:   # K-14b: a brush of tufts — there is no hair in a gap: the remainder is counted by the tufts (otherwise an untouched "reserve" of the gaps would hold the brush full)
        exists = np.bincount(spot, weight, _BASKETS)
        near = np.abs(np.arange(_BASKETS)[:, None] - np.nonzero(exists)[0][None, :]).argmin(axis=1)
        return tuple((np.bincount(spot, a * weight, _BASKETS)[exists > 0] / exists[exists > 0])[near] for a in (clamp(supply, 0.0, 1.0), clamp(drop, 0.0, 2.0)))
    exists = np.bincount(spot, None, _BASKETS).astype(np.float64)
    near = np.abs(np.arange(_BASKETS)[:, None] - np.nonzero(exists)[0][None, :]).argmin(axis=1)
    return tuple((np.bincount(spot, a, _BASKETS)[exists > 0] / exists[exists > 0])[near] for a in (clamp(supply, 0.0, 1.0), clamp(drop, 0.0, 2.0)))


def _level(ho, wo, conv, Co, Ao, wo_podv, touches, palette_knife, clean, along_hair):
    """The brush levels the relief under itself — only the wet (F-3): dried paint is hard and stands under the pile. 5a: a wiped
    brush (`clean`) levels the relief without adding paint; Z-1: the remainder of the volume — by the lying wet paint, and not by the empty
    place of the layer. "Palette knife", the first row: the wet driven onto a neighbouring place stays wet — in the record of the layer; the stroke itself
    counts the mobile one (`wo_podv`) as before it: its picking and its edges have already been counted by the former one. `along_hair` —
    `soft.along_hair`. The answer: the thickness, the wetness, the grip and the colour of the layer under the stroke."""
    even_map = _box(_box(ho, 8), 8)
    to_even = even_map * along_hair - ho
    force, stands_dry = (0.95, 0.0) if palette_knife else _levels_wet(ho, wo_podv, even_map, to_even)
    h_after = ho + M_.even_const(clean, to_even * (touches * force), touches * (1.0 - stands_dry), ho * wo_podv, lambda a: _box(_box(a, 8), 8))
    return (h_after,) + _carries_wetness(ho, h_after, wo, conv, Co, Ao, clean)


def thickness_tuft(k_):
    """D-7: the thickness of the tuft of a flat brush, px of the canvas: the field `tuft_mm` (mm; at a canvas without `px_on_mm` — 8 px/mm); None —
    by the width of the brush: the ferrule of a bristle flat is squeezed to `_TUFT[0]` of the width, not thinner than `_TUFT[1]` and not thicker than `_TUFT[2]` mm.
    Zeros — there is no thickness (as before D-7); a round one and a palette knife have none of it."""
    if k_.shape != 'flat':
        return 0.0
    mm = 8.0 * CH_._MM
    if k_.tuft_mm is None:
        return float(min(clamp(CH_._TUFT[0] * float(k_.width), CH_._TUFT[1] * mm, CH_._TUFT[2] * mm), float(k_.width)))
    return max(float(k_.tuft_mm), 0.0) * mm


def thickness_jab(k_):
    """K-14b-2: how much a brush of tufts (`Brush.gaps` > 0) set on a place lays with its own thickness, px along the
    brush: a tuft of the thickness usual for its width (`thickness_tuft` without `tuft_mm`) — as much as a flat one of the same
    width (`_JAB[0]` of the width: the ferrule is the same, the pile is the same, only it stands in clumps); thinner or thicker — by as many times;
    a fan in one row (`tuft_mm` 0) — 0: its imprint — one spending of the tips."""
    T_ = thickness_tuft(k_)
    if T_ <= 0.0:
        return 0.0
    normal = float(min(clamp(CH_._TUFT[0] * float(k_.width), CH_._TUFT[1] * 8.0 * CH_._MM, CH_._TUFT[2] * 8.0 * CH_._MM), float(k_.width)))
    return CH_._JAB[0] * float(k_.width) * T_ / normal


def _edge(path, k_, touch):
    """D-7: a flat one with the thickness of the tuft, taken not flat (`touch` < 1), — the same brush turned in the fingers edge-on to the
    stroke by (1 − touch)·90°: across the stroke goes its thickness, the pile lies along the stroke (the azimuth — the stroke, if the hand has not given
    its own), it touches the canvas as flat. A touch on a place (a jab) — the imprint of the tuft, the brush stands with the whole end face — `touch` at a jab 1.
    The answer: (the path, the touch, the thickness of the tuft px)."""
    T_ = thickness_tuft(k_)
    k0 = float(clamp(k_.touch if touch is None else touch, 0.0, 1.0)) if k_.shape == 'flat' else 1.0
    if T_ <= 0.0 or k0 >= 1.0:
        return path, touch, T_
    if path['on_spot']:
        return path, 1.0, T_   # a jab: the tuft stands on the canvas with the whole end face, however it is held — the imprint is one, where it looks — `angle`
    path = dict(path, angle=path['angle'] + (1.0 - k0) * np.pi / 2, azimuth=path['stroke_t'] if path['azimuth'] is None else path['azimuth'])
    return path, 1.0, T_


def _rows_tuft(T_, with_, rng, p, path, angle, W):
    """D-7: the hairs lie in the thickness of the tuft in rows, and not in one line: each has its own place across the thickness, v ∈ ±T/2
    (one per layer of the thickness — the tuft is packed evenly; its own stream: the former ones are not shifted). Under pressure and a tilt the tuft
    is flattened into the thickness (`_TUFT[3:6]`). What goes into the trace — the share of the thickness across the stroke — sin(the angle of the brush − the stroke), and only
    where the rows do not go footprint for footprint after the back row: out of the diameter of the trace W·|cos| + T·|sin| the thickness accounts for
    T·|sin|; while this share is small (`_TUFT[6]`), the groove is cut by the back row — flat and on an arc, where the brush has lagged behind the stroke,
    the trace is as it was bit for bit; by the share `_TUFT[7]` the rows lay each its own trace — on the edge the whole thickness. The answer: (the places
    of the hairs u, their v px, the share across the stroke (N,), the unit across the stroke x, y (N,)) or None — there is no thickness."""
    if T_ <= 0.0:
        return None
    ss = rng.bit_generator.seed_seq
    rng_t = np.random.default_rng(np.random.SeedSequence(ss.entropy, spawn_key=tuple(ss.spawn_key) + (7701,)))
    wider = (CH_._TUFT[3] + CH_._TUFT[4] * clamp(p / 0.85, 0.0, 1.2)) * (1.0 + CH_._TUFT[5] * np.sin(np.radians(clamp(path['tilt_val'], 0, 85))))
    v = ((rng_t.permutation(with_.nm) + rng_t.random(with_.nm)) / with_.nm - 0.5) * T_
    sn, cs = np.sin(angle - path['stroke_t']), np.cos(angle - path['stroke_t'])
    own_paint = T_ * np.abs(sn) / np.maximum(W * np.abs(cs) + T_ * np.abs(sn), 1e-9)
    own_paint = clamp((own_paint - CH_._TUFT[6]) / (CH_._TUFT[7] - CH_._TUFT[6]), 0.0, 1.0)
    own_paint = own_paint * own_paint * (3.0 - 2.0 * own_paint)
    if not own_paint.any():
        return None
    return with_.u, v, sn * own_paint * wider, -np.sin(path['stroke_t']), np.cos(path['stroke_t'])


def put_stroke(layer, points, paints, k_, seed, opacity=1.0, layout='bands', load=None,
                   lower=(), touch=None, window=None, before_record=None, measure=None, grain=None, turbidity=1.0, under=(), skip=None, bands=None, neighbouring=(), along_ridges=None, even_const=None, even_low=((), 0.0), supply=None, recoil=None, fibres=None, hand=False, why=None, thinner=0.0, brush_load=None, lines=None):
    """To count a pass and to write it into a layer.

    paints — a list of (linear RGB (3,), the share). below — the layers under this one, with the wet paint of which
    the pass mixes too (by default — only its own layer). window (item 9) — (x0, y0, the width, the height) of the canvas, if the layer is a section with the corner (x0, y0). grain (item 5b) — `Canvas._grain_under`: the relief of the ground under the pass, or None — the ground is smooth. bands (item 13) — (the width of the band of the set, the length of a piece of paint in it), px of the canvas, either — None: as it was. turbidity, under, skip (item 10, instrument 3) — the kind of paint (`paint.Paint`; 1 — covering, as it was), the layers under this one (their relief) and the function that gives the array of the skip of a layer. thinner (G-1) — 0–1: at non-covering paint `even_const` goes too (the load, the turbidity, even_const and the supply of fluid paint are given by `paint.thin`). supply (item 17) — for how many widths of the brush the paint lasts (the dry break-off, `_breakthrough`); None — as at the brush. before_write (11b) — it is called before the writing with the rectangle of the canvas outside which the pass writes into no layer. The answer — the written rectangle of the canvas (x0, y0, x1, y1) or None. why (v4, 1b) — a dict: at an answer of None there is written into it where the pass has ended without a trace (`"what"`: `outside` — the trace of the brush is all beyond the edge, `"trace"` — its rectangle (x0, y0, x1, y1) in px of the canvas; `pressure 0` — not one crest has touched; `clean` — a load of 0 and there is no wet under the brush; `empty` — there were touches, no paint has landed); it does not affect the pixels. measure (v4, 3g, K-1) — a function: it is called after the writing with the dict of the fields of the trace for the answer of the pass (`Answer`); it does not affect the pixels. brush_load (D-1) — the live paint of the brush (`tool.Loaded`) or None: the stroke starts with its reserve and its drop, what is left — in `k._spent`."""
    rng, rng_b, rng_v, rng_g, rng_d, rng_e = _streams(seed)
    ox, oy, SH_, V_ = window if window is not None else (0, 0, layer.coverage.shape[1], layer.coverage.shape[0])
    path = _path(points, k_, rng)
    path, touch, T_puchka = _edge(path, k_, touch)   # D-7: a flat one of the tuft has a thickness; `touch` < 1 — the brush is turned edge-on to the stroke
    x, y, p, speed_smooth, angle, ds, N, L = path['x'], path['y'], path['p'], path['speed_smooth'], path['angle'], path['ds'], path['N'], path['L']
    W = float(k_.width)
    supply_fields = W * 0.9 + 2 * _FIELD
    if (x.max() < -supply_fields or y.max() < -supply_fields or x.min() > SH_ + supply_fields
            or y.min() > V_ + supply_fields or p.max() <= 0.0):
        return _empty(why, 'pressure 0' if p.max() <= 0.0 else 'outside')
    palette_knife = k_.shape == 'palette_knife'
    with_ = _composition(k_, rng)
    nr, ns, nm = with_.nr, with_.ns, with_.nm
    H, clean = M_.clean(k_, load)   # the thickness of the film of a full pass; item 10, instrument 5 (5a): a load of 0 — the brush is wiped, there is no paint of its own (`soft.clean`)
    even_const = float(even_const) if even_const and (turbidity >= 1.0 or thinner) and not clean and not _dry(k_, load) else 0.0; sparingly = _breakthrough(supply, palette_knife or clean or _dry(k_, load))   # item 15: fluid covering paint; item 17: the paint loaded for `supply` widths of the brush
    mt = scale_thickness(W)
    thick = float(clamp((H / mt - 0.35) / 0.5, 0.0, 1.0))   # 0 — thin paint, 1 — impasto
    tau = _TAU * mt / max(k_.hiding, 1e-3)
    sharp = float(k_.point); rng_uz, narrow_pick = _narrow_pick(rng, paints, palette_knife, W, layout, thick, sharp)   # item 10; item 12: bristle in the ferrule (`sharp` 0) knows no sharp tip and no narrow one
    alive, p, p_hand = _tremor(rng, p, W, ds, thick, palette_knife or (len(paints) != 1 and not narrow_pick) or _dry(k_, load), sharp)   # item 10: the pressure of a narrow brush wanders; a half-empty one does not sit down as a drop
    if path['on_spot'] and k_.shape == 'round_':
        p = p_hand   # touch-2: the hand does not lead a brush set on a place over the canvas — there is no tremor of the stroke, and the drop of the landing sits down with the same spot as the tuft: the pressure along the chord (`path._imprint_tuft`) stays as given, otherwise the drop held all the crests over the whole length of the imprint and a narrow round one set a plate
   # thick unmixed paints on the brush (item 2v): loaded from the palette next to each other and not mixed
    pick, soft_n = len(paints) > 1 and thick > 0 and not palette_knife and layout in ('bands', 'row') and not narrow_pick, Soft.for_(k_, with_, rng, p, ds, N, W, M_.wet_under(k_, layer, x, y, angle, with_.center, ox, oy, tau), recoil)   # item 10, instrument 4: a soft brush (`Brush.border`); at bristle — None, and everything as it was; 4b: over the wet film of a neighbouring pass a short hair reaches
    kraski_r = paints
    if pick:
   # the shares from the call — on the mean: from the palette the brush loads each time a little in its own way, up to ±30 %
   # (a narrow brush — less: it has three or four crests per band, and the band would disappear wholly)
        d_ = np.array([d_ for _, d_ in paints]) * np.exp(clamp(_SHARES * min(W / 40.0, 1.0) * rng_v.standard_normal(len(paints)), -0.3, 0.3))
        kraski_r = [(c, q / d_.sum()) for (c, _), q in zip(paints, d_)]

   # --- the touch of the crests
   # how much of the brush touches the canvas is decided not by the pressure but by how the brush is set: flat — with the whole width
   # and at a light hand too; on the edge — narrowly, and the width grows with the pressure. The pressure decides how far it rubs
    flat = float(clamp(k_.touch if touch is None else touch, 0.0, 1.0)) if k_.shape == 'flat' else 0.0
   # a brush set flat lies with the whole width while the hand holds its pressure, however light it is;
   # when the hand is lifted (the pressure falls against what was gathered in this pass), the brush stands up on the tip:
   # the far and short strands leave first, the trace narrows — as at a brush on the edge
    share_pressure = p / np.maximum(np.maximum.accumulate(p), 1e-6)
    lies = clamp((share_pressure - 0.5) / 0.4, 0.0, 1.0)
    lies = lies * lies * (3.0 - 2.0 * lies)
   # a torn-off brush has no time to stand up on the tip: the pressure has gone faster than over a width of the brush of the stroke, —
   # it leaves the canvas flat, all at once, and the trace ends with a break-off, and not with a wedge
    falloff = np.maximum(-np.gradient(p, ds), 0.0) * W / np.maximum(np.maximum.accumulate(p), 1e-6)
    fast = clamp((falloff - 0.7) / 0.6, 0.0, 1.0)
    fast = fast * fast * (3.0 - 2.0 * fast)
    naib = 0.0
    for i in range(N):   # a break-off once begun holds to the end of this fall
        naib = max(naib, fast[i]) if share_pressure[i] < 0.97 else fast[i]
        fast[i] = naib
    torn, fast = fast, fast * thick   # thin paint does not hold the ferrule: its end is the former one
    lies = flat * np.maximum(lies, fast)                       # (N,)
    p_r = p + (0.85 * share_pressure ** 1.1 - p) * flat   # the pressure "on the tip": a share of its full one
    if k_.shape == 'round_':
        center = np.zeros(N)
        dist = np.broadcast_to(with_.dist[None, :], (N, nr))
    elif palette_knife:
        center = np.zeros(N)
        heel_angle = rng.uniform(-1, 1)
        dist = np.broadcast_to(((0.5 + 0.5 * heel_angle * with_.center / with_.half_width) * 0.25)[None, :], (N, nr))
    else:
   # the brush does not stand exactly on the middle; the place of the first touch does not crawl along the pass: the hand does not roll the brush
        e0, e1 = rng.uniform(-0.7, 0.7, 2)
        center = np.full(N, e0)
   # the threshold goes more from the place of the strand than from the place of a crest: a strand tears off almost at once, the tail — as a strand, and not as a needle
        spot = M_.spot_lift(k_, clean, with_.center, ((0.35 + 0.65 * _pointed(W, sharp)) * with_.center + 0.65 * (1.0 - _pointed(W, sharp)) * _axis_lift(with_, even_const * (1.0 - flat)))) / with_.half_width   # 5a-2: a wiped soft tuft leaves the canvas as a dome, and not as the strands of a ferrule
        dist = np.abs(spot[None, :] - center[:, None]) / (1.0 + np.abs(center))[:, None]
    threshold, shod_o = _point(with_, W, p_r, dist, palette_knife, alive > 0, k_.shape == 'round_', sharp, even_const * (1.0 - flat))   # item 10: at a narrow brush — a sharp tip
    if thick > 0 and not palette_knife:
   # 4b: at a slow lift a crest full of thick paint holds to the canvas longer than its neighbour — the ends of the crests
   # stand at random, and not as a ladder from the edge to the middle
        leaves = (np.arange(N) > int(np.argmax(p))) & (share_pressure < 0.97)
        rng_zh = np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0])   # its own stream: the former ones are not shifted
        threshold = threshold + (_LIFT_GR * thick * (rng_zh.random(nr) - 0.5))[None, :] * leaves[:, None]
    threshold = _from_lower(threshold, with_)
    threshold, tuft = _Tuft.for_(threshold, with_, k_, path, W, sharp, rng.bit_generator.seed_seq)   # N-2: at a jab of a round one the spot of touch — the circle of the tuft, and not a stack of strands
    touch_map, reserve = _touch_ridges(threshold, with_, k_, path, p, p_r, flat, lies, rng.bit_generator.seed_seq)   # (N, nr); the reserve: the pressure of a crest above the threshold of touch (6a-2: the tear-off over the wet)
   # the landing and the lift of the brush (item 2d): a flat brush that is set flat first touches with the middle of the ferrule,
   # the corners stand up when the pressure is gathered and the bristle is dragged; at a lift the corners leave first. A brush rarely stands evenly:
   # one side stands up earlier than the other. A blow with a short entry sets the brush at once — the end face is flat
    landing_map = retains = None
    if flat > 0 and nr > 2 and soft_n is None:   # a soft tuft does not stand up by the ferrule: its entry is a dome and the pressure of a hair (`soft.py`)
        posadka_g, landing_map = _landing(with_, path, p, rng_d, W, rng_e, thick, p_hand if alive > 0 else None, retains := _holds(k_, p, W, flat, speed_smooth, share_pressure, torn, even_const, palette_knife or clean or sparingly is not None or _dry(k_, load) or turbidity < 1.0), hand, _ahead(k_, with_, path, p, W, flat, thick, palette_knife, speed_smooth) if reveals_hand(p, hand) else None)   # item 18v; K8.1: `hand` — the width of the landing by the pressure itself; K8b — and where the tip has lain
        if landing_map is not None:
            touch_map = touch_map * (1.0 + (posadka_g - 1.0) * flat)
    shod_g, end_points, stood = _ends(k_, with_, path['s'], p, p_r[:, None] - threshold, reserve, lies, W, thick, flat, speed_smooth, share_pressure, fast, even_const * (1.0 - flat), palette_knife, clean, seed, even_const) if soft_n is None and turbidity >= 1.0 else (None, None, 0.0)   # item 18: the ends of the trace — the spot of touch and the coming off of the strands; the multipliers of the laying, the transfer of paint the former one
    ugol_m, touch_map = None, (touch_map if soft_n is None else soft_n.touch_fn(touch_map, reserve)); shod_g, kas_u, tonko_g = _tail(k_, with_, p, p_r, p_r[:, None] - threshold, lies, W, thick, flat, speed_smooth, share_pressure, fast, even_const * (1.0 - flat), palette_knife, clean, _dry(k_, load) or sparingly is not None, shod_g, touch_map, retains if landing_map is not None else None)   # item 18b: the touch at the laying — with the tail of the passing stroke; the transfer of paint goes by `kas`, as before   # a soft brush: a short hair of the edge reaches the canvas weaker or does not reach
    if lines is not None: return _lines_tufts(lines, with_, kas_u, reserve, ds)   # K-14b: a dry count — only where which tuft touches the canvas; the canvas and the brush are not touched
    tip = np.zeros(nr)
   # a thick brush flat (item 2g): the side, the end face, the corners, the thin place. Item 2d: a brush in one paint lives in the same way — the thicker
   # the paint, the fuller (an impasto one — wholly, down to a load of 0.55 — as before); the mixing at the edge — only at a set
    one_thick = len(paints) == 1 and not palette_knife
    lives = 1.0 if pick else (float(clamp((thick - 0.4) / 0.4, 0.0, 1.0)) if one_thick else 0.0)
    thick_brush = lives > 0 and flat > 0 and nr > 4
    if thick_brush:
   # the corners of the entry are rounded (item 2v, 2g): at the very edge there is less paint, and the brush comes to the canvas with the middle —
   # the outermost one and a half or two pixels of the trace stand up 1–4 px later; it is counted by the place on the brush, and not by a crest:
   # at every blow both corners, the middle of the end face is not touched
        krai_sl = np.full(2, with_.half_width - _CORE / 2)   # where the trace ends: the left and the right edge
        for kr, st in ((0, 0), (nr - 1, 1)):
            if 2.0 * with_.halfwidth[kr] < 2.0:   # an outermost crest already narrower than two pixels lays no paint
                krai_sl[st] -= 2.0 * with_.halfwidth[kr]
        st_m = (with_.u > 0).astype(np.intp)
        ot_kr = krai_sl[st_m] - np.abs(with_.u)
        zad_m = rng_g.uniform(*_ANGLE[:2], 2)[st_m] * clamp((_ANGLE[3] - ot_kr) / (_ANGLE[3] - _ANGLE[2]), 0.0, 1.0) \
            * thick * lives * flat * float(clamp(W / 24.0, 1.0, 1.7)) ** 0.4   # at a wide brush the layer is thicker and the corner swims
        passed = path['s'] - path['s'][int(np.argmax(p > 0.02))]
        z = clamp(passed[:, None] - zad_m[None, :] + 0.5, 0.0, 1.0)
        ugol_m = np.where(zad_m[None, :] > 0.05, z * z * (3.0 - 2.0 * z), 1.0)       # (N, nm)
   # the end face — the tips of the bristle, and not a ruler (item 2g): the crests stand along the stroke unevenly by 1–2 px even before
   # they have been dragged
   # (a tip does not stick out forward from the end face: most stand in a row, a part lags; at the corners — their own delay)
        tip = _TIP * (1.0 if pick else 1.0 + 0.25 * float(clamp((W - 24.0) / 16.0, 0.0, 1.0))) * thick * lives * flat * clamp(rng_g.uniform(-2.0, 1.0, nr), 0.0, None) ** 0.7 \
            * (with_.half_width - np.abs(with_.center) > 2.5)
    if k_.fan > 0 and not palette_knife: tip = tip - float(k_.fan) * W * (1.0 - clamp(with_.dist, 0.0, 1.0) ** 2)   # K-14b: the pile in a fan — the tips stand in an arc: the middle of the brush is longer than the edges and drags behind the brush farther back
    if not touch_map.any():
        return _empty(why, 'pressure')

   # --- the place of the crests and the samples of the profile on the canvas
    ax, ay, tx, ty = -np.sin(angle), np.cos(angle), np.cos(angle), np.sin(angle)   # the wide axis of the brush; along the stroke
   # at a usual pressure 0.85 the trace — the width of the brush; a pressed brush parts in a fan wider
   # "a touch and a short stroke": a round brush set on a place (`path._imprint_tuft`) is opened by the pressure of the hand over
   # the whole imprint — only the spot of touch goes along its length (the threshold of the crests), and the pile does not go sideways after it: otherwise the outermost
   # strands drew arcs from the axis to the edge and back ("whiskers" instead of a spot)
    p_wid, p_shir_r, shod_sh = (np.full(N, p.max()), np.full(N, p_r.max()), (np.full(N, shod_o[int(np.argmax(p))]) if isinstance(shod_o, np.ndarray) else shod_o)) if path['on_spot'] and k_.shape == 'round_' else (p, p_r, shod_o)
    width_share0 = width_share = _width_share(k_, p_wid, fast * flat, lies, _belly(W, alive > 0 and k_.shape == 'round_', p_shir_r), shod_sh)
    if retains is not None: width_share = _width_share(k_, p_wid, fast * flat, lies, _belly(W, alive > 0 and k_.shape == 'round_', p_shir_r), shod_sh, retains)   # item 18v: the hand comes off a brush lying flat — the pile does not gather to the axis
    axis = center * with_.half_width
    sides = None
    if palette_knife:
        width_share = np.ones(N)
        sticky = np.ones((N, ns))
        leaving = np.zeros((N, ns))
    else:
   # the strands: at a weak pressure they gather to their axis (the gaps open), at a strong one they close up;
   # they breathe slowly and go sideways along the path — not more than a pixel per hundred
        breathes = _noise(rng, N, ns, 140.0 / ds)
   # a full brush flat: thick paint holds the strands together, only an emptying one opens the gaps
        sticky = 1.0 - with_.sticks[None, :] * (1.0 - 0.85 * thick * lies)[:, None] \
            * clamp(1.15 - (p_shir_r[:, None] / 0.85) ** 1.5 + 0.22 * breathes, 0.0, 1.0)
   # the edge of the pass goes after the outermost strands: an outermost strand is free on one side, the friction on the canvas
   # now presses it to its neighbour (the paint lies more thickly there), now lets it go — by a pixel or two over a length
   # of a width of the brush. The brush stands in its place, the side goes only with the stroke; every side lives its own way
        s_hodom = 1.0 - np.exp(-np.maximum(path['s'] - path['s'][int(np.argmax(p > 0.02))], 0.0) / (0.3 * W))
   # thin paint holds the edge with a dry trace and gaps, as before; a pressed-in strand is visible at a thick one
        span = _SIDE * (_SIDE_PICK if pick else 1.0 + (_SIDE_ONE - 1.0) * lives * float(clamp((W - 16.0) / 8.0, 0.0, 1.0))) * thick * (0.6 + 2.0 * with_.sticks[[0, ns - 1]] / max(k_.clumps, 1e-3) * min(k_.clumps, 1.0))
   # outwards the brush does not go past its line: it is widest where it has stood
        sides = clamp(_noise(rng_b, N, 2, float(clamp(0.45 * W, 7.0, 26.0)) / ds) + _SIDE_SHIFT, 0.0, None) \
            * span[None, :] * ((s_hodom ** 2 if pick else s_hodom) * (1.0 - fast))[:, None]   # a torn-off brush leaves flat, with the whole width
   # (at a set in several paints the side wanders more, but at the very entry the brush still stands with the whole width: otherwise
   # the outermost row of the trace at the entry disappeared and began later)
        leaving = _leaving_short(_noise(rng, N, ns, 260.0 / ds) * 0.5, path, p, W)
        sticky, leaving = M_.tuft(soft_n, sticky, _strands_narrow(with_, leaving, alive, rng_uz, N, W, ds, k_.shape == 'round_'))   # item 10; 4a-2: a soft hair on a strand with slits does not part
        if tuft is not None: sticky, leaving, sides = tuft.open_(sticky, leaving)
    drift = None
    if pick:
   # the strands inside a thick brush converge and part as the outermost one at the side: the border of a strand goes sideways
   # by 1–3 px over a length of the width of the brush, smoothly; the crests between the borders part and squeeze
   # (the crosswise place — a smooth function of the place on the brush: the strands do not cross); the edges of the brush in place
        nodes = (with_.center + with_.halfwidth)[np.nonzero(with_.strand[1:] != with_.strand[:-1])[0]]
        nodes = nodes[np.abs(nodes) < with_.half_width - 2.0]
        if len(nodes):
            support = np.concatenate([[-with_.half_width], nodes, [with_.half_width]])
            K = len(support)
            pos = np.broadcast_to(support, (N, K)).copy()
            pos[:, 1:-1] += _noise(rng_v, N, K - 2, 0.8 * W / ds) * (_DRIFT * thick * min(W / 40.0, 1.0)) * s_hodom[:, None]
            gap = np.diff(support)
            for q in range(1, K - 1):
                pos[:, q] = clamp(pos[:, q], pos[:, q - 1] + 0.65 * gap[q - 1], pos[:, q - 1] + 1.5 * gap[q - 1])
            for q in range(K - 2, 0, -1):
                pos[:, q] = clamp(pos[:, q], pos[:, q + 1] - 1.5 * gap[q], pos[:, q + 1] - 0.65 * gap[q])
            drift = (support, pos - support[None, :])
   # the trace of a thick brush breathes in width by 5–10 %: a band of a constant width is a stamp
   # (at the entry and at the tear-off — no: there the width is held by the end face, and a narrowing would read as a rounded corner)
        from_ends = clamp(np.minimum(path['s'] - path['s'][int(np.argmax(p > 0.02))], path['L'] - path['s']) / W - 0.5, 0.0, 1.0)
   # (item 2g: only inwards — the brush is widest where it has stood; otherwise at the side a row grew that the entry does not have)
        width_share = width_share * (1.0 - 1.6 * _BREATHES * clamp(-_noise(rng_v, N, 1, W / ds)[:, 0], 0.0, None) * from_ends)
    vdol_k = 1.0 + 2.0 * np.sin(np.radians(clamp(path['tilt_val'], 0, 85)))
    if path['azimuth'] is not None:
        qx, qy = np.cos(path['azimuth']), np.sin(path['azimuth'])
    else:
        qx, qy = tx, ty

   # the brush stands on the canvas with an even end face: the strands part along the stroke only when they have been dragged
   # (the friction at each is its own) — the lag is gathered over the first width of the path from the touch
    touched_at = path['s'][int(np.argmax(p > 0.02))]
    drags = (1.0 - np.exp(-np.maximum(path['s'] - touched_at, 0.0) / W)) * _stood(k_, palette_knife, flat, speed_smooth) * _reached(stood, flat, speed_smooth)   # item 16: a brush stopped on the edge stands up
    if palette_knife or k_.shape == 'round_':
        drags = np.ones(N)
    if path['on_spot'] and k_.shape == 'round_':
        drags = np.zeros(N)   # "a touch and a short stroke": a brush set on a place has not been dragged — the strands have not parted along the stroke
   # thick paint at a brush flat holds the strands by the ferrule: along the stroke they part not farther than its share of the width —
   # the break-off of a torn-off brush is not longer than a third of the width, but every strand has its own place in it
    ferrule = 0.0 if (palette_knife or k_.shape == 'round_') else flat * thick
    limit = _FERRULE * W

    if sides is not None:
   # the outermost strand is pressed to its inner border — to its neighbour; at a brush of one or two strands — to the middle; 11g: and not farther than it — otherwise a narrow strand turned inside out and laid negative paint (the colour of the layer 10⁸, README)
        yakor_l, yakor_p = min(float((with_.center + with_.halfwidth)[with_.strand == 0].max()), 0.0), max(float((with_.center - with_.halfwidth)[with_.strand == ns - 1].min()), 0.0)
        sides = np.minimum(sides, np.array([yakor_l + with_.half_width, with_.half_width - yakor_p])[None, :])

    vdol_h = lambda lag, fin: _along_hair(lag, fin, vdol_k * drags, ferrule, limit)   # noqa: E731
    row_v = _rows_tuft(T_puchka, with_, rng, p, path, angle, W)   # D-7: the place of a hair in the thickness of the tuft
    def on_canvas(u, strand, lag, fin, was=False):
        """The crosswise places u (their strands, their lags, the places of the tips) -> the coordinates (N, len(u))."""
        os_p = with_.axis_strands[strand]
        flank = os_p[None, :] + (u - os_p)[None, :] * (lipn0 if was else sticky)[:, strand]
        if drift is not None:
            support, sdv = drift
            j = clamp(np.searchsorted(support, u) - 1, 0, len(support) - 2)
            t = clamp((u - support[j]) / (support[j + 1] - support[j]), 0.0, 1.0)
            flank = flank + sdv[:, j] * (1.0 - t)[None, :] + sdv[:, j + 1] * t[None, :]
        flank = axis[:, None] + (flank - axis[:, None]) * (width_share0 if was else width_share)[:, None] + leaving[:, strand]
        if sides is not None:
            flank = flank + sides[:, :1] * clamp((yakor_l - u) / (yakor_l + with_.half_width), 0.0, 1.0)[None, :] \
                - sides[:, 1:] * clamp((u - yakor_p) / (with_.half_width - yakor_p), 0.0, 1.0)[None, :]
        vd = vdol_h(lag, fin)   # the lag along the pile; the bridge takes the same one (`Gap.in_raster`)
        if row_v is not None:
            pop = row_v[1][clamp(np.searchsorted(row_v[0], u), 0, len(row_v[0]) - 1)][None, :] * row_v[2][:, None]
            return M_.behind_brush(soft_n, x[:, None] + flank * ax[:, None] + pop * row_v[3][:, None], y[:, None] + flank * ay[:, None] + pop * row_v[4][:, None], vd, qx, qy)
        return M_.behind_brush(soft_n, x[:, None] + flank * ax[:, None], y[:, None] + flank * ay[:, None], vd, qx, qy)   # K5: with "load_along" the tip goes after its own root

    pryad_m = with_.strand[with_.ridge_center]
   # at a thick brush flat the crests inside a strand tear off the canvas each in its own place
    offset = with_.lag + (_LAG_GR[0] + _LAG_GR[1] * W) * ferrule * with_.lag_gr
    (pyatno_g, spot_mask), (pyatno_g0, spot_mask0) = (_lay(q, with_, path['s'], offset, vdol_k * drags, ferrule, limit) for q in (end_points, [q[:2] + q[4:] if len(q) > 4 else q for q in end_points] if end_points and any(len(q) > 4 for q in end_points) else None))   # item 18: the spot of touch at the ends — by the canvas; D1, row 5: and the same as an even oval (the measure of the paint of the end of the stroke), if the edge of the stop goes by the strands
    gap_map, lipn0, sticky = M_.without_slits(soft_n, Gap(np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0]), with_, sticky, leaving, 1.0 if (palette_knife or tuft is not None) else thick, N, ds, W)), sticky, (sticky if retains is None else _Film.strands(sticky, retains * _Film.thick(thick)))   # 6a, its own stream; 4a-2: at a soft brush there are no slits between the strands; item 18v: while the hand comes off, the strands of thick paint do not gather to their axes (the slits are counted as they were)
    if reveals_hand(p, hand) and isinstance(gap_map, Gap): gap_map.both_edges = True   # K8b: the film of the slit — from both strands
    X, Y = spread_fn(soft_n, *on_canvas(with_.u, pryad_m, offset[with_.ridge_center], tip[with_.ridge_center]), ax, ay, with_.ridge_center)   # a soft brush: the outermost hair leads sideways
    if alive > 0 and gap_map.exists: _settle(gap_map, with_, alive, p, ds, W, rng_uz)   # item 10: at the landing the slit is closed, further the strands part and come together
   # --- the rectangle of the pass (with the margins), cut by the canvas with a margin
    field = _FIELD + (0 if palette_knife else int(np.ceil(CH_._MERGE_RIDGE[1] + CH_._MERGE_RIDGE[2] * W)))   # 6a: beyond the edge of the trace — a place for a roll of wet paint
    bx0, by0 = max(int(np.floor(X.min())) - field, -_BEHIND_EDGE), max(int(np.floor(Y.min())) - field, -_BEHIND_EDGE)
    bx1 = min(int(np.ceil(X.max())) + field + 1, SH_ + _BEHIND_EDGE)
    by1 = min(int(np.ceil(Y.max())) + field + 1, V_ + _BEHIND_EDGE)
    bw, bh = bx1 - bx0, by1 - by0; (why if why is not None else {})['frame'] = M_.with_axis(k_, (bx0, by0, bx1, by1), x, y)   # 2b: outside it a pass neither reads nor writes the canvas (`Canvas.rectangle_stroke`, `cores.py`)
    if bw < 3 or bh < 3:
        return _empty(why, 'outside', X, Y)
    cx0, cy0, cx1, cy1 = max(bx0, ox), max(by0, oy), min(bx1, ox + layer.coverage.shape[1]), min(by1, oy + layer.coverage.shape[0])
    if cx1 <= cx0 or cy1 <= cy0:
        return _empty(why, 'outside', X, Y)
    local, hol = (slice(cy0 - by0, cy1 - by0), slice(cx0 - bx0, cx1 - bx0)), (slice(cy0 - oy, cy1 - oy), slice(cx0 - ox, cx1 - ox))
    if before_record is not None: before_record((cx0, cy0, cx1, cy1))   # 11b: the snapshot of the canvas copies what lies here

    def take(arr, three=False):
        a = np.zeros((bh, bw, 3) if three else (bh, bw))
        a[local] = arr[hol]
        return a

    ho, Ao, wo = take(layer.thickness), take(layer.coverage), take(layer.wetness)
    conv = clamp(take(layer.grip), 0.0, 1.0)
    is_paint = bool(Ao.any() or ho.any())   # F-1: a film of a turbidity of 0 lays a thickness without coverage — that is lying paint too
    Co = take(layer.color, True) if is_paint else None
    if palette_knife:   # "palette knife": the knife is not pile, its count is its own (`knife.py`)
        return _knife(layer, path, k_, W, H, clean, mt, tau, paints, touch, grain, under, take, ho, Ao, wo, conv, Co, local, hol, (bx0, by0, bw, bh), (cx0, cy0, cx1, cy1), opacity, turbidity, skip, measure, why, X, Y)
   # the wet paint with which a pass mixes: its own, and if it was asked — that of the lower layers too;
   # a set film is mobile only in part
    wo_podv = wo * (1.0 - _GRIP * conv)
    wet_h = ho * wo_podv
    wet_h, wet_c, low_side = _wet_below(lower, take, wet_h, Co)
    est_syroe = bool(wet_h.max() > 1e-4)

   # --- the transfer of paint over the crests, step 2 px
    ic = np.arange(0, N, _TAPE_STEP)
    Nc = len(ic)
    step_k = _TAPE_STEP * ds
    v0 = 2.0
    from_speed = ((1.0 + 1.0 / v0) / (1.0 + speed_smooth[ic] / v0)) ** (0.35 + 0.5 * k_.viscosity)
    stands = clamp(0.25 / speed_smooth[ic] - 0.5, 0.0, 6.0)   # the brush almost stands: the paint runs down into the place
   # the pressure at a full thick brush: a light hand leaves the paint thicker, in a roll; a firm one presses the layer
   # thinner, and squeezes the excess to the sides (the pressure does not change the width of the trace — that goes with the touch)
    layer_from_pressure = 1.0 + thick * clamp(_LAYER_PRESSURE * (0.6 - p[ic]), -0.28, 0.30)
   # thin paint leaves a hair the more readily, the stronger it is pressed; thick paint comes off the brush by itself,
   # and the pressure only crushes it
    recoil = (_narrow_paint(alive, W, p=p[ic]) * (1.0 - thick) + 0.85 * layer_from_pressure * thick) * from_speed * (1.0 + 0.35 * stands) * (0.0 if clean else 1.0)   # 5a: from a wiped pile nothing comes to the tip
   # the reserve is measured in widths of the stroke, whatever the pressure: over a light stroke of a full brush it lasts the same
    consumption = np.sqrt(p[ic] / 0.8) * from_speed * (1.0 + 0.35 * stands)
    kas_k = touch_map[ic]
    Xg, Yg = spread_fn(soft_n, *on_canvas(with_.center, with_.strand, offset, tip), ax, ay)
    Xg, Yg = Xg[ic] - bx0, Yg[ic] - by0
    ixg, iyg = np.floor(Xg).astype(np.intp), np.floor(Yg).astype(np.intp)
    inside = (ixg >= 0) & (ixg < bw) & (iyg >= 0) & (iyg < bh)
    ixg, iyg = np.where(inside, ixg, 0), np.where(inside, iyg, 0)
    uneven, density = M_.supply(soft_n, *uneven_supply(with_, k_, rng, Nc, step_k, W, palette_knife, _dry(k_, load)))   # the reserve of the crests along the stroke (`groove.py`); 4a-2: at a soft hair a clot of the reserve lies on several neighbouring hairs
    if tuft is not None and not _dry(k_, load): uneven = tuft.even_map(uneven)   # Debt f: at a jab different hairs go along the imprint — the reserve of a crest along the stroke does not lie as a slit across the point
    steepness = 1.0 / (0.16 if palette_knife else 0.30)
    dobavka0 = np.broadcast_to(-(0.14 + k_.dryness + 0.10 * speed_smooth[ic] / (speed_smooth[ic] + v0))[:, None], (Nc, nr))
   # the relief of the lying paint: a half-dry brush catches the crests and skips the hollows
    tone_drop = clamp((ho - _blur(ho, 3)) / mt, -0.6, 0.6) if is_paint else None
    relief = np.where(inside, tone_drop[iyg, ixg], 0.0) * 1.1 if is_paint and not (_dry(k_, load) or along_ridges) else np.zeros((Nc, nr))   # at a half-empty brush (and with the field "ridges", item 13) the relief of the lying paint — by a hair (`grain.along_grain`)
    rvet, tone_drop, uneven = along_grain(grain, _dry(k_, load), rng, with_, X, Y, (bx0, by0, bx1, by1), ho, mt, H, p, ic, ds, steepness, tone_drop, uneven, along_ridges, lambda: [(ho, wo_podv)] + [(take(ns.thickness), take(ns.wetness)) for ns in neighbouring], sparingly is not None, fibres); uneven = sparingly.evener(uneven, with_.halfwidth) if sparingly is not None else uneven   # item 13: the relief of the paint of the neighbouring layers; item 5b and item 10, instrument 2: the grain of the canvas and the load 'dry' (`grain.py`)
    bor = M_.grooves(soft_n, grooves(with_, k_, path, p, touch_map, thick, rng_e, X - bx0, Y - by0, tone_drop))   # the life of the grooves along the stroke (item 4); 4a-2: the groove of a soft hair is shallower
    if tuft is not None: bor = tuft.dashes(bor)
   # the picking of wet paint: the share grows with the thickness and the wetness of the lying paint and with the pressure
    takes = v_syrom = None
    from_edges = (1.0 - with_.dist) * W / 2   # px from a crest to the edge of the brush
    if est_syroe and k_.pick_share > 0:
        wet_film = np.where(inside, wet_h[iyg, ixg], 0.0)
        if wet_film.max() > 1e-4:
            share = clamp(k_.pick_share * 1.7 * CH_._MERGE_PULLS[1] * (0.4 + 0.6 * p[ic])[:, None] * wet_film / (wet_film + 0.05 * mt), 0.0, 0.92)
            takes = share * wet_film   # the thickness that a crest takes off under itself
            ks_canvas = to_ks(wet_c[iyg, ixg])                  # (Nc, nr, 24)
            if not palette_knife:
   # the edge over wet paint: the outermost crests give almost none of their own paint, but shift
   # the lying one — the grooves go over the neighbour, the colour passes in teeth. The depth of the transition wanders along the path
   # the depth — in shares of the width (2–15 px at a brush of 16): otherwise a wide brush rubs in weaker than a narrow one
                deep = (2.0 + 13.0 * clamp(0.55 + 0.7 * _noise(rng, Nc, ns, 70.0 / step_k)[:, with_.strand]
                                              + 0.25 * rng.standard_normal(nr)[None, :], 0.0, 1.0)) * max(W / 16.0, 1.0) * Jets.rim(thick)
                at_tape_edge = clamp((deep * _narrow(W) - from_edges[None, :]) / (3.0 * _narrow(W)) + 0.5, 0.0, 1.0)   # item 10: at a narrow brush the edge is finer together with the width
                v_syrom = 1.0 - at_tape_edge * clamp(wet_film / (0.06 * mt), 0.0, 1.0)
   # the rubbing in: the pressure corrected by the speed (a fast hand touches for a shorter time, a standing one presses longer)
    nazhim_vt = p[ic] * (0.8 + 0.4 / (1.0 + speed_smooth[ic] / v0))
    u_kraya_vt = 1.0 - 0.3 * clamp((1.5 - from_edges) / 1.5, 0.0, 1.0)   # at the very edge of the brush the pad is thinner
    along_wet, along_canvas, fuller = np.zeros(nr), np.zeros(nr), (1.0 if clean or k_.picked_up(load) * mt < H * (1.0 + 1e-9) else k_.picked_up(load) * mt / H)   # how much a crest has already gone over the wet and touching the canvas, px; item 13v: the pad — by how far the brush is loaded (`Brush.loaded`), and not by the film it lays: at a narrow brush with thick paint the film is thinner, and it is loaded as full
    Rub, exchange = (np.ones((Nc, nr)), M_.Exchange.for_(soft_n, CH_._MERGE_RIDGE[3] * mt / max(H, 1e-9), Nc, nr, mt, ic, wet_film, ks_canvas, step_k, W, clean)) if takes is not None else (None, None)   # 4v-2: an almost empty soft brush in a thick wet layer exchanges paint with it
    ridge = Ridge(Nc, with_, CH_._MERGE_RIDGE[3] * mt / max(H, 1e-9), W / step_k) if takes is not None and not palette_knife else None
    jets = Jets.for_(rng, with_, bor, N, ds, W, thick, ridge, ic)
    edge = None if jets is None else Edge.for_(is_paint, rng, with_, N, Nc, ds, W, thick, step_k, kas_k, wet_film / mt, share_pressure, reserve, ic)   # 6a-2: the edges over the wet (its own stream of the chance)
   # the paints of the crests
    shares_gr = _strands_paints(kraski_r, layout, with_, Nc, step_k, rng_uz, W) if narrow_pick else None   # item 10: the paints in strands of the pile
    indexes = shares_gr.argmax(axis=2) if narrow_pick else _layout(kraski_r, layout, with_, Nc, step_k, rng, thick if layout in ('bands', 'row') else 0.0, bands[0] if pick and bands else None)
    tone_gr = with_.tone
    if pick:
   # the paints of the set are taken from the palette clean: the tone of a strand wanders less than at a mixed mixture (its mottling —
   # from the undermixing), and does not go beyond ±8 % — otherwise a third of the band came out in another paint than was asked
        lt = 0.6 * np.log(with_.tone)
        avg = lt.mean(axis=1, keepdims=True)
        tone_gr = np.exp(lt + clamp(avg, -0.08, 0.08) - avg)
    ks_paints = np.stack([to_ks(clamp(c[None, :] * tone_gr, 0.0, 1.0)) for c, _ in paints])   # (n, nr, 24)
    one, gr = len(paints) == 1, np.arange(nr)
   # unmixed thick paints on the brush: the bands lie each on its own strands. At the joint of two paints the brush is
   # loaded poorer (they were dipped separately) — under a hair of the joint the groove is wider and deeper, in places down to the lying layer:
   # a dark slit between the bands. The paints mix only at the joint and only when the brush is pressed
    seams, flowed = _seams(indexes[0], with_, rng_b, thick, len(paints), pick, p[ic], step_k, W) if not one and thick > 0 and not palette_knife and nr > 1 else (None, None)
    ks_own = ks_paints[0] if one else (np.einsum('cnq,qnk->cnk', shares_gr, ks_paints) if narrow_pick else None)   # a narrow set: (Nc, nr, 24) — what a crest carries from the reserve
    vein_share = thin_factor = along_spot = None   # a vein and a thin place in a part of a crest (item 2d)
    if pick and nr > 2:
        vein_share, ks_veins, break_, thin_factor, along_spot = _pick(indexes[0], with_, path, ic, p, rng_v, W, len(paints),
                                                          [d_ for _, d_ in paints], rng_d, *((bands[1], np.cumsum(consumption * kas_k.max(axis=1)) * step_k) if bands else ()))
        ks_veins = ks_paints[ks_veins, gr]                     # (nr, 24)
    sc_k = path['s'][ic] - path['s'][int(np.argmax(p > 0.02))]   # px of the path from the touch, at the step of the transfer
   # the side alive (item 2g): the outermost crest is rarer and poorer in paint — its trace tears, the edge retreats and comes back
    krai_rvet = 1.0 - lives * (1.0 - _edge_ridge(with_, sc_k, rng_g, W, *((1.0, 1.0) if pick else _EDGE_ONE[2:]), narrow_band=pick and W < 20.0)) if thick_brush else None
    edge_spots = None
    if thick_brush and not pick:
   # a thin place as a dash — also at one paint (item 2d): rarer than at a set — one paint is loaded evener
        thin_factor = 1.0 - _HATCHLINE[2] * lives * _hatchline(with_, sc_k, rng_g, W, _HATCHLINE_ONE) * (1.0 - _short_stroke_t(path, W))   # N-2: a short stroke is laid by a fed brush — the reserve of a crest has not had time to empty (a dash of 9–15 px over a stroke of half the width lay as a slit across the trace)
   # at one paint the outermost strand tears not with the whole crest but with the outermost 2–3 px of the trace (the edge retreats and
   # comes back; the rest of the crest lays) — it is counted by the place on the brush, at the laying
        edge_spots = (krai_rvet, clamp((rng_g.uniform(*_EDGE_ONE[:2], 2)[st_m] * float(clamp((W - 8.0) / 16.0, 0.3, 1.0)) - ot_kr) / 0.6 + 0.5, 0.0, 1.0))
        krai_rvet = None
    elif thick_brush and pick and W < 20.0:
   # a narrow brush in several paints (item 2d): the outermost crest is a fifth of the brush, it does not tear wholly;
   # the edge retreats by 1.3–2.3 px, as at one paint
        edge_spots = (krai_rvet, clamp((rng_d.uniform(*_EDGE_NARROW, 2)[st_m] - ot_kr) / 0.6 + 0.5, 0.0, 1.0))
        krai_rvet = None
   # a blow is bound to the lying paint (item 2g): where the brush has gone with a pressure from 0.5, the pad of its own paint at the edge is pressed out,
   # and the outermost crest (2–3 px of the side) lays a mixture with the lying one — in pieces, not as a rim: one side of the blow is lost
   # more often than the other. At the tear-off the tips that reached the lying one drag it into the end of the blow. Up to 0.45 the edge is clean
    catches = None
    Cv_kr = None
    if takes is not None and thick_brush and pick:
        force = clamp((p[ic] - _RIM[0]) / _RIM[1], 0.0, 1.0)
        if force.any():
            st_g = (with_.center > 0).astype(np.intp)
            lost = rng_g.permutation([0.35, -0.25])   # one side reaches the lying paint more often
            pieces = clamp((_noise(rng_g, Nc, 2, float(clamp(0.45 * W, 8.0, 22.0)) / step_k) + lost[None, :]) / 0.2 + 0.5, 0.0, 1.0)
            pieces = pieces * pieces * (3.0 - 2.0 * pieces)
            u_otryva = clamp(1.0 - (float(sc_k[-1]) - sc_k) / (0.3 * W), 0.0, 1.0) ** 2 * float(force.max())
            wet_amount = clamp(wet_film / (0.06 * mt), 0.0, 1.0)
   # the mixture at the edge is counted by the place on the brush (the outermost 3 px of the trace), and not by a crest: the crest is wider
            ceplyaet_kr = _RIM[2] * thick * force[:, None] * pieces[:, st_g] * wet_amount
            catches = _RIM[2] * thick * 0.8 * u_otryva[:, None] * rng_g.random(nr)[None, :] ** 1.5 * wet_amount
            Cv_kr = np.empty((Nc, nr, 2 * BANDS))
    Hg = H * with_.load_side   # the thickness of the film by the crests
    lambda_ = max(k_.carry * W, 4.0)
    merge = 1.0 - np.exp(-step_k / lambda_)
   # the drop of a fed brush; at the edges the brush holds less
    full_brush = Hg * lambda_ * (1.0 if palette_knife else CH_.carry_at_edge(from_edges)); full_brush = full_brush * float(clamp(CH_._BREAKTHROUGH[10] * sparingly.widths, CH_._BREAKTHROUGH[11], 1.0)) if sparingly is not None else full_brush   # item 17: at a sparingly loaded brush there is less paint on the tip too — it sits down densely, and it does not last long
    drop = full_brush * (1.0 + alive * CH_._DROP_NAR[3]) if rvet is None else rvet.drop(full_brush)   # item 10: a narrow brush sits down as a drop; the load 'dry' — with what is left
    coef_drop = (ks_own[0] if narrow_pick else ks_paints[indexes[0], gr]).copy()
    if k_._left is not None:
   # a dirty brush: on the tips there is what was picked up by the former pass
        spot = clamp(((with_.center / W + 0.5) * _BASKETS).astype(np.intp), 0, _BASKETS - 1)
        ks_ost, dolya_ost = k_._left
        g = (0.85 * dolya_ost[spot])[:, None]
        coef_drop = coef_drop * (1.0 - g) + ks_ost[spot] * g
    charge = charge0 = _OVERLOAD * np.exp(0.10 * rng.standard_normal(nr) + 0.18 * rng.standard_normal() * (rvet is None or not rvet.dry)) * (1.0 if rvet is None else rvet.charge); charge = charge0 = sparingly.charge(np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(171,))), nr) if sparingly is not None else charge0   # a half-empty brush is squeezed out: it is loaded as much as is said; item 17: its own stream of the chance
    supply_px = sparingly.supply(with_, W) if sparingly is not None else k_.supply * (with_.supply * W * (32.0 * CH_._MM / W) ** 0.5 * _narrow_paint(alive, W) if rvet is None or not rvet.dry else rvet.supply(with_.supply, with_.halfwidth) * 32.0 * CH_._DRY[7])   # a half-empty brush is loaded with the tip: on a crest the paint is even at a narrow and a wide one
    mesto_g, drop0 = clamp(((with_.center / W + 0.5) * _BASKETS).astype(np.intp), 0, _BASKETS - 1), drop; zhk = None if brush_load is None or clean else _full_brush(k_, H, Hg, supply_px, drop, with_, W, alive, sparingly, rvet); charge, charge0, drop = (charge, charge0, drop) if zhk is None else _from_load(brush_load, mesto_g, zhk, drop, Hg * supply_px)   # D-1: live paint — the stroke starts with the remainder; D-1-2: in the volume of a full brush, and not in the shares of the random load of the stroke
   # the break-off: the brush leaves the canvas under pressure — the drop stays as a clot
    dp = np.gradient(p, ds)[ic]
    breakthrough = np.maximum(clamp(-dp / 0.06 - 0.35, 0.0, 1.0), fast[ic]) * (0.25 + 0.75 * k_.viscosity)
    dkas = np.diff(kas_k, axis=0, prepend=kas_k[:1])
    dkas[-1] -= kas_k[-1]   # a torn-off pass: the tear-off at the last point
    leaves = np.maximum(-dkas, 0.0)
    if p[-1] > 0.05:
        breakthrough = breakthrough.copy()
        breakthrough[-1] = max(breakthrough[-1], 0.25 + 0.75 * k_.viscosity)

    Out, light, belly_vol = np.empty((Nc, nr)), (_full_gives(alive, W, p[ic]) if alive > 0 else None), _open(k_, W, alive)   # the thickness that a crest lays (per unit of touch)
    Full = np.empty((Nc, nr))   # how far a crest lays solidly (0 — a gap)
    Clot, (Napl, Napl0) = np.zeros((Nc, nr)), ((None if g is None else _bulge(path['s'], p, speed_smooth, W, thick)[ic][:, None] * (kas_k * g[ic]) ** 3 * (Hg * step_k)[None, :]) for g in (pyatno_g, pyatno_g0))   # a clot at the tear-off: the volume per unit of width; item 18: and the overflow of a stopped loaded brush (item 19: `_ridge_end` lays it); D1, row 5: `Napl0` — the overflow at an even oval: that much paint a strand has left
    Col, rep = np.empty((Nc, nr, 2 * BANDS)), M_.released_fn(soft_n, ic)
    for c in range(Nc):
        k = kas_k[c]; ko = k * rep[c]   # K5: a released brush ("load_along") does not spend the paint of the pile — the feed, the spending of the reserve and the coming off of the drop go by the same giving
   # its own paint from the reserve into the drop
   # while the tip is full of the picked-up paint, its own from the reserve does not go
        exists = _narrow_paint(alive, W, charge=charge, full_level=charge0, belly_vol=belly_vol) * clamp(2.2 - 1.2 * drop / full_brush, 0.0, 1.0) if rvet is None or not rvet.dry else rvet.serves(drop / full_brush, charge / charge0, Hg * (recoil[c] * step_k) * k / full_brush, step_k); exists = sparingly.serves(charge / charge0, drop / full_brush) if sparingly is not None else exists   # item 10, instrument 2: the pile of a half-empty brush does not fill the drop; item 17: the tip is fed in the measure of the remainder of the reserve
        if takes is not None:
   # the tip goes over the pad of its own paint: it reaches the lying one when the pressure has pressed it through
   # the pad is counted from what is loaded and from the path in widths, and not from the drop: the drop of a narrow and of a wide
   # brush empties differently (at a narrow one almost all the crests are outermost), and the threshold went beyond the width
            pad = Hg * fuller * (_PAD_0 - _PAD_STROKE_T * clamp(along_canvas / (5.0 * max(W, CH_._SHARP[0])), 0.0, 1.0)) / (0.9 * mt)
   # one ferrule holds the hairs: the brush lies on its paint whole, a poor strand — on the pad of its neighbours
            shared = float((pad * k).sum() / max(k.sum(), 1e-6))
            pad = clamp((0.25 * pad + 0.75 * shared) * u_kraya_vt, 0.0, 1.2)
            porog_vt = M_.rubs(soft_n, _THRESHOLD_RUB + _PAD * pad - _STROKE_T_RUB * clamp(along_wet / (10.0 * max(W, CH_._SHARP[0])), 0.0, 1.0), _PAD * pad, wet_film[c] / mt)   # item 10: the stroke presses the pad of a narrow brush out over the same px as at a brush of 16; 4v: a full soft brush lies with its own paint into the lying wet layer, and under a light hand too
            vt = clamp((nazhim_vt[c] - porog_vt) / _SOFT_RUB, 0.0, 1.0)
            vt = vt * vt * (3.0 - 2.0 * vt)
            Rub[c] = vt
            along_wet += step_k * k * (wet_film[c] > 0.02 * mt)
            along_canvas += step_k * k
            takes[c] *= rep[c] * (vt if edge is None else vt * edge.takes[c])   # K5: a released brush does not take either; 6a-2: a tip that has sat into the wet does not take it at once
            if v_syrom is not None:
                exists = exists * (1.0 - (1.0 - v_syrom[c]) * vt)
        own_paint = Hg * (recoil[c] * step_k) * ko * exists * (np.exp(-light[c] * _full(W, charge, charge0, belly_vol)) if alive > 0 else 1.0)   # item 10: a fed tip gives paint even under a light hand
        if krai_rvet is not None:
            own_paint = own_paint * krai_rvet[c]   # a poor crest at the edge: where it does not lay, it does not pick up either
        if zhk is not None and rvet is None: own_paint = own_paint * clamp(charge / np.maximum(charge0 * CH_._LOAD[0], 1e-12), 0.0, 1.0)   # Debt f: the tip is fed from the pile in the measure of the remainder — by the same law as it is filled in the air (`_from_load`): full while there is more than `_LOAD[0]` of the full in the pile, further — less; otherwise the pile, which is shared over the whole brush (`_v_oboime`), gave to the bottom at once and the outcome broke off
        if zhk is not None: own_paint = np.minimum(own_paint, charge * (Hg * supply_px))   # D-1-2: from the pile onto the tip — not more than there is in the pile
        ks_s = M_.Exchange.feed(exchange, c, ks_own if one else (ks_own[c] if narrow_pick else ks_paints[indexes[c], gr]), coef_drop, k * step_k, own_paint)   # 4v-3: into a tuft flooded with lying paint it is that paint which comes to the tip
        charge = _ferrule(rvet, np.maximum(charge - ((consumption[c] * step_k) * ko * exists * M_.Exchange.consumption(exchange) / supply_px if zhk is None else own_paint / np.maximum(Hg * supply_px, 1e-12)), 0.0), Hg * supply_px, step_k); charge = _Breakthrough.shares(charge, Hg * supply_px, step_k) if sparingly is not None else _v_oboime(charge, charge0, Hg * supply_px, 2.0 * with_.halfwidth * (1.0 if with_.exists is None else with_.exists), step_k) if zhk is not None and rvet is None else charge   # v3.23: at a half-empty brush the paint of the reserve spreads over the neighbouring crests; Debt f: and at a live one — the pile in one ferrule (`_v_oboime`), the brush grows empty whole, and not in the middle (rails)
        if takes is not None:
            takes[c] /= np.inf if clean else 1.0 + 0.3 * drop / full_brush   # a fed brush takes a little less; 5a: a wiped one carries nothing off the canvas — it only exchanges paint with the layer (`Exchange`)
            if jets is not None:   # 6a-1: in the jet the lying paint remains; as a burden — how much will go into the jets; in the reserve — the picked-up too
                takes[c], ks_s = jets.holds(c, takes[c], ridge.burden, Hg * step_k), ridge.burden.from_supply(own_paint, ks_s, Hg * supply_px * charge)
            foreign_side = takes[c] * k * step_k
            new_drop = drop + own_paint + foreign_side
            if ridge is not None:   # 6a (`merging.py`): the extra picked-up — in a roll beyond the edge; a part — as a burden on the tip
                new_drop, foreign_side = ridge.flow(c, new_drop, full_brush, foreign_side, ks_canvas[c], None if jets is None else jets.spot)
            ks_new = (coef_drop * drop[:, None] + ks_s * own_paint[:, None]
                        + ks_canvas[c] * foreign_side[:, None]) / np.maximum(new_drop, 1e-12)[:, None]
        else:
            new_drop = drop + own_paint
            ks_new = (coef_drop * drop[:, None] + ks_s * own_paint[:, None]) / np.maximum(new_drop, 1e-12)[:, None]
   # an empty tip does not change paint: otherwise at a crest that has gone away it counted as "none" (white),
   # and the end of a narrow blow ended with a white dot
        coef_drop = np.where((new_drop > 1e-9)[:, None], ks_new, coef_drop)
        drop, coef_drop = M_.shares(soft_n, new_drop, *((coef_drop, full_brush) if exchange is None else exchange.step(c, wet_film[c], p[ic[c]], k * step_k, new_drop, coef_drop, ks_canvas[c], full_brush, own_paint))); drop, coef_drop = sparingly.kapli(drop, coef_drop, full_brush, step_k) if sparingly is not None else (drop, coef_drop)   # 4a-2: neighbouring soft hairs share the drop; 4v-2: in a wet layer — the lying one too
        if narrow_pick and nr > 1: _share_drop(coef_drop, k, step_k, W, sc_k[c])
        if seams is not None and flowed[c] > 0:
   # a pressed brush: neighbouring crests of different paints share the drop — the edge of the bands is rubbed in over a crest or two
            l_ = np.nonzero(indexes[c][:-1] != indexes[c][1:])[0]
            if len(l_):
                g = flowed[c] * np.minimum(k[l_], k[l_ + 1])[:, None]
                a, b = coef_drop[l_].copy(), coef_drop[l_ + 1].copy()
                coef_drop[l_] = a + (b - a) * g
                coef_drop[l_ + 1] = b + (a - b) * g
   # a dry brush: while the drop is full, it lays solidly; emptying — only where the reserve is thicker
   # a full thick brush lays solidly: an uneven reserve and the relief of the lying paint tear the trace
   # only when the reserve is running out
        tears = 1.0 - 0.8 * thick * clamp(charge / 0.6, 0.0, 1.0)
        m = (drop / full_brush) * (1.0 + (uneven[c] - 1.0) * tears)
        m += dobavka0[c] * (1.0 - alive * _wider_point(W) * CH_._DROP_NAR[12]) + relief[c] * tears   # item 10: a soft tip, emptying, skips later
        m = clamp(m * steepness, 0.0, 1.0) if rvet is None else rvet.ridge_center(c, m, tears, drop / full_brush)   # item 5b: the crest lays on the bumps of the threads under it
        if vein_share is not None:
            m = m * break_[c]   # the reserve of the band has run out or the strand has torn off
        if krai_rvet is not None:
            m = m * krai_rvet[c]
        Full[c] = m = m * 0.0 if clean else m if brush_load is None else m * clamp(drop / (CH_._LOAD[2] * full_brush), 0.0, 1.0)   # 5a: a wiped brush lays no film of its own; D-1: and a crest with an empty tip (a half-empty brush over the grain was fed by the bumps of the ground even without paint)
   # emptying, a crest lays not thinner but narrower and rarer: a dry trace — sharp lines, and not a haze (item 10: at a narrow brush in one paint the floor of the thickness is lower, `_DROP_NAR[11]`: the film thins towards the end of the stroke, otherwise the trace over the dry is a sticker)
        Out[c] = Hg * clamp(drop / full_brush, 0.45 * (1.0 - alive * _wider_point(W) * CH_._DROP_NAR[11]), 1.6) * (density[c] * layer_from_pressure[c]) * (1.0 if rvet is None else rvet.thicker)
        if thin_factor is not None:
            Out[c] *= thin_factor[c]
        leaves_now = Out[c] * (step_k * ko * m)
        if zhk is not None and rvet is None:   # D-1-2: the trace lays on the canvas more than comes off the tip (`filled` below: the touch and the root of the fedness, and not their product) — a tearing trace took paint out of nothing; at live paint the pile gives the difference, and an empty pile — the tip
            past = Out[c] * (step_k * rep[c] * k ** (1.0 - 0.75 * thick) * np.sqrt(m)) - leaves_now; from_hair = np.minimum(past, charge * (Hg * supply_px)); charge, leaves_now = np.maximum(charge - from_hair / np.maximum(Hg * supply_px, 1e-12), 0.0), leaves_now + (past - from_hair)   # R-1: the pile empties to zero, not lower — at an almost empty crest the rounding gave a charge of −1e-49, with it a negative drop and a weight of the burden in the jet, and a division by it — a colour of 1e221 (a white rectangle)
        leaves_now = np.minimum(leaves_now, drop)
        Col[c] = coef_drop
        if ridge is not None and ridge.burden is not None:   # 6a: what is picked up comes off the tip first (thin paint over the wet — into the jets, 6a-1)
            Col[c], leaves_now = ridge.step_off(c, leaves_now, coef_drop, jets, Rub[c] * clamp(wet_film[c] / (0.06 * mt), 0.0, 1.0))
        drop, coef_drop = (drop - leaves_now, coef_drop) if jets is None else ridge.burden.into_drop(drop - leaves_now, coef_drop)   # 6a-1: the burden that has not gone into the jets is mixed into the drop
        if breakthrough[c] > 0 and not clean:
            sg = drop * (leaves[c] * breakthrough[c]) * (1.0 if rvet is None else rvet.hangs(drop / full_brush))   # on a half-empty tip the drop does not hang
            Clot[c] += sg
            drop = drop - sg * rep[c]
        if vein_share is not None:
   # a vein: a crest carries over its own paint a stroke of the neighbouring one — it lays it without mixing it into the drop
            g = vein_share[c][:, None]
            Col[c] = Col[c] * (1.0 - g) + ks_veins * g
        if catches is not None:
            g = catches[c][:, None]
            Col[c] = Col[c] * (1.0 - g) + ks_canvas[c] * g
            g = ceplyaet_kr[c][:, None]
            Cv_kr[c] = Col[c] * (1.0 - g) + ks_canvas[c] * g
   # what is left on the tips — into the memory of the brush (the next pass will start with this)
    k_._picked = 0.0 if clean else float(((Hg * supply_px * charge0 + Hg * lambda_ * CH_.carry_at_edge(from_edges)) * 2.0 * with_.halfwidth * (1.0 if with_.exists is None else with_.exists)).sum()); M_.Exchange.remember(exchange, k_, with_.center / W, coef_drop); M_.Exchange.balance(exchange, k_, Hg * supply_px, charge0, charge, Hg * lambda_ * CH_.carry_at_edge(from_edges), 2.0 * with_.halfwidth)   # 4v-4: the balance of the paint of the brush

    if zhk is not None: k_._consumption = _into_load(mesto_g, charge / np.maximum(charge0, 1e-12), drop / np.maximum(zhk[1], 1e-12), with_.exists)   # D-1: the next stroke will start with this; D-1-2: the decrease of the pile — the volume that has come to the tip
   # --- from the step of the transfer to the step of the path (linearly) and to the sample of the profile
    if_ = np.arange(N) / _TAPE_STEP
    i0 = np.minimum(if_.astype(np.intp), Nc - 1)
    i1 = np.minimum(i0 + 1, Nc - 1)
    f1 = (if_ - i0)[:, None]
    f0 = 1.0 - f1
    valik_m = np.ones(nm)
    if thick > 0 and not palette_knife and k_.roller > 0:
   # squeezes the paint to one side: to the outer side of the arc, and on a straight stroke — where the brush is tilted
        curvature = float(np.mean(np.gradient(path['stroke_t'], ds)))
        sign = -np.sign(curvature) if abs(curvature) * W > 0.05 else (1.0 if rng.random() < 0.5 else -1.0)
        to_edges = (W / 2 - sign * with_.u)
        valik_m = 1.0 + k_.roller * 1.6 * thick * np.exp(-to_edges / 1.6)
    elif palette_knife:
        to_edges = W / 2 - np.abs(with_.u)
        valik_m = 1.0 + k_.roller * 2.0 * np.exp(-to_edges / 1.5)
    if thick > 0 and not palette_knife and k_.roller > 0:
   # what is pressed out goes into the roll — to the same side (there is no outline on two sides)
        squeezed = thick * clamp(_LAYER_PRESSURE * (p - 0.3), 0.0, 0.5)
        valik_m = valik_m[None, :] + squeezed[:, None] * (2.0 * k_.roller * np.exp(-to_edges / 1.6))[None, :]
    else:
        valik_m = valik_m[None, :]
    g_ = with_.ridge_center
    saturated = (Full[i0] * f0 + Full[i1] * f1)
   # (N, nm): a crest narrows when it barely touches or empties; thick paint touches the canvas earlier than
   # a hair — a barely touched full brush lays a crest almost over the whole width, and not a grey haze
    filled = ((kas_u ** (1.0 - 0.75 * thick) * np.sqrt(saturated))[:, g_] if rvet is None else rvet.filled(kas_u ** (1.0 - 0.75 * thick), Full, i0, i1, f0, f1, g_)) * (1.0 if shod_g is None else shod_g[:, g_])   # item 5b: by the samples of the profile
    mask = M_.mask(soft_n, (kas_u ** (1.0 - 0.75 * thick))[:, g_], filled, with_.x, lambda: clamp((filled * 1.2 - with_.x[None, :]) * 10.0, 0.0, 1.0) if rvet is None else rvet.ridge(filled, with_.x) if not rvet.dry else rvet.hair_single(filled, (kas_u ** (1.0 - 0.75 * thick))[:, g_], with_.x, X, Y, ds, p, drags, W))   # the spot of touch at the ends is multiplied below, after `out`; item 18: the spot of touch at the ends — at the laying, the transfer of paint in the body the former one; item 10, instrument 2: at a half-empty brush a hair lays, and not a crest; 4a-2: a poor soft crest lays thinner, not narrower
    out = (Out[i0] * f0 + Out[i1] * f1)[:, g_]
    mask = _as_blot(mask, out, spot_mask, spot_mask0, path['s'], W)
    if tuft is not None: mask = tuft.mask(mask)
    if with_.exists is not None: mask = mask * with_.exists[g_][None, :]   # K-14b: where there is no hair, no paint lies
    wid = W / nm; put_m = M_.along_path(soft_n, X, Y, with_.u, ds)   # K5, "load_along": the area of the trace of a sample — by the path of a hair; without the field — 1
   # a light brush does not press the groove to the bottom: the depth of the grooves goes with the pressure
    finely = clamp(0.45 + 0.65 * p / 0.85, 0.0, 1.0)[:, None]
    profile = profile_grooves(with_, bor, finely)
   # the trace is laid with its kernel into a pixel beyond: for it to come out the width of the brush, the very edge of the brush lays no paint
   # (at a thick one: the thin film at the edge dies away by itself)
    krai_m = np.ones(nm) if palette_knife else 1.0 - thick * (1.0 - clamp((W / 2 - _CORE / 2 - np.abs(with_.u)) / 0.5 + 0.5, 0.0, 1.0))
    if thick > 0 and not palette_knife and nr > 2:
   # an outermost crest already two pixels wide carries no thick paint: beyond the groove of the outermost hair there is no outline thread
        for kr in (0, nr - 1):
            if 2.0 * with_.halfwidth[kr] < 2.0:
                krai_m = krai_m * (1.0 - thick * (g_ == kr))
    if ugol_m is not None:
        mask = mask * ugol_m
    if landing_map is not None:
        mask = mask * (1.0 + ((landing_map if rvet is None or not rvet.dry else rvet.randomly(landing_map, p, ds, W)) - 1.0) * flat)   # v3.21: at a half-empty brush the landing and the lift — by a hair
    if edge_spots is not None:
        rvet_m = 1.0 - (1.0 - (edge_spots[0][i0] * f0 + edge_spots[0][i1] * f1)[:, g_]) * edge_spots[1][None, :]
        mask = mask * rvet_m
    D = out * mask * profile * (valik_m * (wid * ds)) * krai_m[None, :] * (1.0 if tonko_g is None else tonko_g.thinner(with_, uneven, density, i0, i1, f0, f1, step_k, None if tone_drop is None or rvet is not None else lambda zh_: tone_drop[clamp(np.floor(Y[zh_] - by0).astype(np.intp), 0, tone_drop.shape[0] - 1), clamp(np.floor(X[zh_] - bx0).astype(np.intp), 0, tone_drop.shape[1] - 1)])) * (shod_o[:, None] if alive > 0 else 1.0) * (1.0 if soft_n is None else soft_n.lays[:, g_] * put_m) * (1.0 if rvet is None else rvet.s_grebnya())   # item 13: the crest of the lying paint takes more off the hair of a half-empty brush; a soft brush: a weakly pressed hair leaves a thinner film; item 10: pile gathered to the axis lays paint over its width, and not more thickly
   # a groove in colour (item 5, 5v): the tone goes with the live depth of the groove — at thin paint. An impasto one covers with the body, its crest and bottom are of one tone
    ton_bor = (groove_tone(with_, bor, profile, D / (H * wid * ds), 1.0 - np.exp(-D / (tau * wid * ds)), k_.spread_tone * (1.0 - thick), ds)
               if bor is not None and thick < 1.0 else None)
    if along_spot is not None:
        D = D * (1.0 - _HATCHLINE[2] * (along_spot[2][i0] * f0 + along_spot[2][i1] * f1))
    if seams is not None:
        for ks_lat, shch_, half in zip(*seams):
            if shch_ > 0:
                t = clamp(np.abs(with_.u - (with_.center[ks_lat] + with_.halfwidth[ks_lat])) / half, 0.0, 1.0)
                D = D * (1.0 - min(1.7 * shch_, 1.0) * (1.0 - t ** 4))[None, :]
    if sides is not None:
   # a pressed-in strand does not store paint: what has not landed has stayed on the brush — there is no outline on two sides
        D = D * (1.0 - (sides[:, :1] / (yakor_l + with_.half_width)) * (with_.u < yakor_l)[None, :]
                 - (sides[:, 1:] / (with_.half_width - yakor_p)) * (with_.u > yakor_p)[None, :])
    D = _roller_sides(gap_map.open_seam(D, with_, wid, tau * ds, None if rvet is None else rvet.touched_flag), with_, k_, p, width_share, Out, Hg, uneven, i0, i1, f0, f1, ds, W, thick, soft_n is not None or clean or sparingly is not None or _dry(k_, load) or turbidity < 1.0)   # item 19: the roll along the sides (fluid paint levels it itself, `_runny`)
    clot = Clot[i0][:, g_] * (wid / _TAPE_STEP) * (1.0 if spot_mask is None else spot_mask)   # the clot — evenly over the steps of its segment
    if Napl is not None and Napl.any(): clot = clot + _ridge_end(_along_oval(Napl[i0][:, g_] * (wid / _TAPE_STEP) * spot_mask, None if spot_mask0 is None else Napl0[i0][:, g_] * (wid / _TAPE_STEP) * spot_mask0), end_points, with_, path['s'], _along(offset, vdol_k * drags, ferrule, limit), wid, ds, W)   # item 19: the overflow — as a roll at the edge of the stop
    if clot.any():
        D += M_.release_val(soft_n, clot) * (0.6 + 0.4 * with_.profile)[None, :]   # K5: the clot and the overflow come off the brush with the same giving
    Xl, Yl = X - bx0, Y - by0
    koma_net = not CH_._COM_ON or clean or sparingly is not None or _dry(k_, load) or rvet is not None or k_.dryness > 0 or palette_knife or (soft_n is not None and (soft_n.recoil is not None or (thick <= 0.0 and est_syroe)))   # item 21, D1: the clot settles also at non-covering paint (the skip is counted below by the settled film — it goes with the paint), and at a soft brush; a half-empty brush carries no clot — its relief is the trace over the grain; a palette knife — as it was. A soft brush with thin paint over the wet (Dv105): thickly it lays not its own paint but the taken-off wet — in veins along the strands, tens of thicknesses of its film, in the middle of a short stroke; that does not set a column over the wet layer, and the settling would lead the lying paint out of the spot (a halo: the tone of the core 0.925 → 0.891); K5, "load_along": the hand releases the brush along the stroke — there is no clot at the end, and the thickest place of a stroke that lies on itself (a spiral) is not the end
    ii, jj = np.nonzero((D > 0.0) | (kas_u[:, g_] > 0.0))
    if len(ii) == 0 or (clean and takes is None):   # 5a: a wiped brush over the dry and over the bare ground changes nothing
        return _empty(why, 'clean' if clean else 'empty')
    xs, ys = along_counts(Xl, ii, jj), along_counts(Yl, ii, jj)
    d = along_counts(D, ii, jj)
    cveta = from_ks(Col)                                         # (Nc, nr, 3)
    if thin_factor is not None and pick:
   # the paint of the set is not mixed along the hair either: the tone of a crest wanders smoothly along the stroke (without points: the thin place — in `_strands_paints`)
        cveta = clamp(cveta * np.exp(_TONE_STROKE_T * _noise(rng_v, Nc, nr, max(0.4 * W, 8.0) / step_k))[:, :, None], 0.0, 1.0)
    c_ = along_ridge(cveta, i0, g_, ii, jj) * f0[ii] + along_ridge(cveta, i1, g_, ii, jj) * f1[ii]
    if ton_bor is not None:
        c_ = clamp(c_ * along_counts(ton_bor, ii, jj), 0.0, 1.0)
    if along_spot is not None:
   # a vein in a part of a crest: over its own paint a crest carries a thread of the neighbouring one
        g = (along_spot[0][i0[ii], jj] * f0[ii, 0] + along_spot[0][i1[ii], jj] * f1[ii, 0])[:, None]
        c_zhil = np.stack([clamp(c[None, :] * tone_gr, 0.0, 1.0) for c, _ in paints])[along_spot[1][jj], g_[jj]]
        c_ = c_ * (1.0 - g) + c_zhil * g
    if catches is not None:
        zone = clamp((_RIM[3] - ot_kr) / 0.8, 0.0, 1.0)[jj][:, None]   # the outermost 3 px of the trace
        cveta_kr = from_ks(Cv_kr)
        c_ = c_ * (1.0 - zone) + (along_ridge(cveta_kr, i0, g_, ii, jj) * f0[ii] + along_ridge(cveta_kr, i1, g_, ii, jj) * f1[ii]) * zone
    kasanie_m = clamp((kas_u[:, g_] * 1.2 - with_.x[None, :]) * 4.0, 0.0, 1.0) * krai_m[None, :] * (1.0 if spot_mask is None else spot_mask * shod_g[:, g_])
    if with_.exists is not None: kasanie_m = kasanie_m * with_.exists[g_][None, :]   # K-14b: and nothing touches the lying paint there
    if ugol_m is not None:
        kasanie_m = kasanie_m * ugol_m
    if landing_map is not None:
        kasanie_m = kasanie_m * (1.0 + (landing_map - 1.0) * flat)
    if edge_spots is not None:
        kasanie_m = kasanie_m * rvet_m
    kasanie_m = M_.release_val(soft_n, kasanie_m)[ii, jj]; pl_m = wid * ds if np.ndim(put_m) == 0 else (wid * ds) * along_counts(put_m, ii, jj)   # K5: both the touch and the taking of the wet — over the same area
    d, c_, edge, krai_v, obm_m = M_.Exchange.v_sled(exchange, c_, lambda: (lambda chh: along_ridge(chh, i0, g_, ii, jj) * f0[ii] + along_ridge(chh, i1, g_, ii, jj) * f1[ii])(from_ks(ks_canvas)), (d, c_, None, []) if jets is None else jets.v_plenku(d, c_, i0, i1, f0, f1, g_, ii, jj, None if edge is None else edge.k_plenke(kasanie_m, Rub, _pointed(W, k_.point))), i0, i1, f0, f1, g_, ii, jj, kasanie_m * pl_m * M_.stroke_t_hair(soft_n, clean, profile, ii, jj))   # G-3: what is ruffled by a wiped soft hair lies by its grooves; 6a-1: in the jet there is no own paint; 6a-2: at the entry, the sides and the tear-off over the wet its own film is exchanged with the lying one (`Edge`)
    weights = [d, d * c_[:, 0], d * c_[:, 1], d * c_[:, 2], kasanie_m * pl_m]
    if takes is not None:
        removed = between_steps(takes, i0, i1, f0, f1, g_, ii, jj) * kasanie_m * with_.removal[jj] * pl_m
        weights.append((removed if jets is None else jets.removed(removed, i0, i1, f0, f1, g_, ii, jj, edge)) + obm_m)   # in the jet the lying paint is not taken off, the burden lies in its place; at the side the taking — by the burden of a hair
        weights += [between_steps(Rub, i0, i1, f0, f1, g_, ii, jj) * kasanie_m * pl_m] + krai_v + M_.plough(soft_n, clean, kasanie_m * pl_m * M_.stroke_t_hair(soft_n, clean, profile, ii, jj))   # G-3: the field of the grooves of a wiped soft hair — last
    if ridge is not None:
        xs, ys, weights = ridge.v_rastr(xs, ys, weights, with_, W, on_canvas, offset, i0, bx0, by0)
    xs, ys, weights = gap_map.v_rastr(xs, ys, weights, with_, D, on_canvas, offset, tip, cveta, i0, ax, ay, width_share, bx0, by0, None if retains is None else width_share0, vdol_h, qx * ax + qy * ay); xs, ys, weights = _all(xs, ys, weights, X, Y, D, ii, jj)   # D1b, row 7: the trace of the tip is solid
    fields = _splashes2(xs, ys, bw, bh, weights)
    V, eps = (fields[0] if rvet is None else rvet.reached_mask(fields[0])), 1e-9   # K6: into a hollow under a light hand the paint does not lie
    c_nov = np.stack(fields[1:4], axis=-1) / np.maximum(fields[0], eps)[..., None]
    touch = clamp(fields[4], 0.0, 1.0)
   # the rubbing in by pixels: where the brush has not reached the lying paint, it is not touched
    rubbing = clamp(fields[6] / np.maximum(fields[4], 1e-6), 0.0, 1.0) if takes is not None else None
    touches = touch if rubbing is None else touch * rubbing

   # --- the wet paint under the pass: a part is taken by the brush (it is already in the drops), a part is kneaded in place
    def coverage_from(h):
        return 1.0 - np.exp(-np.maximum(h, 0.0) / tau)

   # in a bare place the paint that has not gathered into a film (barely visible pixels farther than 2 px from the painted one)
   # does not stay: beyond the edge the coverage falls to zero not farther than 2 px
    if soft_n is None: V = np.where(_ryadom_s_plenkoi(coverage_from(V) >= 0.25) | (Ao > 0.02), V, 0.0)   # at a soft brush the thin film of the edge is the trace
    V, c_nov = (V, c_nov) if koma_net else _settled(V, c_nov, W, _clump_zone(clot, D, Xl, Yl, with_.u, bh, bw, W, V), one)   # item 21: the clot at the end of the stroke settles by the film of its trace
    V_r = _relief_film(V, thick, bor)   # the relief of the film; V — its pigment: it paints and covers

    if turbidity < 1.0 and thick < 1.0 and not _dry(k_, load):
        V = V_r = _sag(V, c_nov, ho + sum(take(ns.thickness) for ns in under), 1.0 - thick)   # item 10, instrument 3: a thick and a half-empty brush do not flow
    ho_ish = ho   # v4, 5d-2: the surface of the wet under the stroke before it
    if even_const: V, V_r, ushlo_ch = _runny(V, c_nov, W, even_const, tau, sum(take(ns.thickness) for ns in even_low[0]) * even_low[1], ho * wo_podv * (Ao > 0.5) if is_paint else None, Co, touch, None if layer.runny is None else take(layer.runny), [c for c, _ in paints] if pick else None); ho = ho if ushlo_ch is None else ho - ushlo_ch   # K4: the lying fluid film has given paint into the seam; nearby — the wet paint of its own layer that covers (a thickness without coverage — flowed relief, not a film)
    if is_paint: ho, wo, conv, Co = _level(ho, wo, conv, Co, Ao, wo_podv, touches, palette_knife, clean, M_.along_hair(soft_n, clean, fields, fields[4]))   # the brush levels the wet relief under itself (F-3, 5a, Z-1)
    kneaded_in = None
    if takes is not None:
        ask = fields[5]
        available = wet_h if not low_side else ho * wo_podv
        remove = np.minimum(ask, available * 0.9)
        left_requests = ask - remove
        was = coverage_from(ho)
        h_before = ho
        ho, V, V_r = M_.reduced(clean, ho, ho - remove if jets is None else jets.level(ho - remove, jets.under_brush(touches) * wo_podv, _blur), remove, ask, V, V_r, touches * wo_podv)   # 6a-1: the jet is not a crest
        if clean: wo, conv, Co = _carries_wetness(h_before, ho, wo, conv, Co, Ao, True)   # Z-1: the remainder of the volume, driven by a wiped brush over the wet paint under itself, carries the colour of the place it has left
   # where the wet film has been taken off to the bottom — in the groove what is under it opens
        Ao = Ao * clamp(coverage_from(ho) / np.maximum(was, 1e-6), 0.0, 1.0) ** 0.7
        for ns, hn, sn, cn in low_side:
            more = np.minimum(left_requests, sn * 0.9)
            left_requests = left_requests - more
            ns.thickness[hol] = (hn - more)[local]
    V, V_r = (V, V_r) if takes is None else M_.Exchange.ne_iz_nichego(exchange, clean, left_requests, fields[0], V, V_r); c_nov, ho = (c_nov, ho) if edge is None or clean else edge.on_spot(fields[7], V, ho, wo_podv, c_nov, Co)   # 6a-2: the edges over the wet — the lying paint in place; v4, 2a: what could not be taken off the lying paint has not landed in the trace
    if even_const and is_paint: ho = ho - np.minimum(ho * wo, V_r) * (even_const * clamp(V_r / np.maximum(V_r.max(), eps) * 4.0, 0.0, 1.0))   # item 15: the lying wet paint of its own layer a fluid stroke displaces — a second stroke overlapping lies level with the first; v4, 5d: by the film `V_r`, not by the pigment
    V_r = _rim(V_r, thinner, np.maximum(ho_ish - ho, 0.0) * wo if is_paint else None)   # v4, 5v: the edge of the film falls over a length in mm; 5d-2: the film fills the decrease of the wet under the stroke up to the level
    if est_syroe and is_paint:
        kneaded_in = np.minimum(ho, 0.3 * mt) * wo_podv * (0.10 + 0.4 * k_.pick_share) * touches
    if layer.skip is not None: _gap_behind_thickness(layer.skip, hol, local, take(layer.thickness), ho)   # item 10, instrument 3 (3a-2)
    M, c_verh = _mix_in(V, kneaded_in, c_nov, Co, eps)
   # --- the thickness paints: a thin film shows through, a thick one covers
    alpha = coverage_from(M if turbidity >= 1.0 else _covers(M, tau, turbidity)) * opacity
    Co_syr = Co   # F-1: the colour of the lying paint before the showing through — the film without coverage is painted with it
    if turbidity < 1.0: Co = _on_gap(skip(), hol, local, c_verh, M * opacity, turbidity, Co)   # item 10, instrument 3

   # --- the writing into the layer
    A_new = alpha + Ao * (1.0 - alpha)
    if even_const and not _dry(k_, load):   # F-2: a fluid film flows into the hollows of the dry lying paint — of its own layer and of the layers below
        below_h, suh_r = None, np.zeros((bh, bw))
        for ns in even_low[0]:   # as `Canvas.relief` will add them: under the paint of the layer above the lower one is weakened
            t_n = take(ns.thickness)
            below_h = t_n if below_h is None else below_h * (1.0 - (1.0 - even_low[1]) * take(ns.coverage)) + t_n
            suh_r = np.where(t_n > eps, 1.0 - take(ns.wetness), suh_r)
        if is_paint: suh_r = np.where(ho_ish > eps, 1.0 - wo, suh_r)   # by the thickness before the stroke: the brush levelled it beyond the edge of the lying paint too
        if (suh_r > 1e-3).any():   # there is no dry under the stroke (bare ground, wet) — as it was
            V_r = _close_seam(V_r, ho if below_h is None else ho + below_h * (1.0 - (1.0 - even_low[1]) * A_new), suh_r, even_const, thinner)
    if is_paint:
        C_new = (Co * (Ao * (1.0 - alpha))[..., None] + c_verh * alpha[..., None]) / np.maximum(A_new, eps)[..., None]
        h_new = ho + V_r
        w_new = np.where(h_new > eps, (wo * ho + V_r) / np.maximum(h_new, eps), 0.0)
        if even_const: h_new = _merged(h_new, w_new, V, even_const)   # item 15
   # fresh paint is not set: the grip of the layer is diluted by its thickness; where the film under the stroke has become thinner, it does not become more set than a crust (1) (Nt-1)
        layer.grip[hol] = clamp(np.where(h_new > eps, conv * ho / np.maximum(h_new, eps), 0.0), 0.0, 1.0)[local]
    else:
        C_new = np.where((alpha > 0)[..., None], c_verh, 0.0)
        h_new = V_r
        w_new = (V_r > eps) * 1.0
    layer.color[hol] = _color_without_coverage(C_new, A_new, h_new, Co_syr, ho, c_verh, V_r, eps)[local]
    layer.coverage[hol] = A_new[local]
    layer.thickness[hol] = np.maximum(h_new[local], 0.0); layer.wetness[hol] = clamp(w_new[local], 0.0, 1.0)
    if even_const or layer.runny is not None: _trace_runny(layer, hol, even_const, np.maximum(touch, V > 0.0)[local], alpha[local])   # K4
    if measure is not None: measure(dict(alpha=alpha[local], touch=touch[local], laid=float(V[local].sum()), wet_data=wet_h[local] if est_syroe else None, removed=float((ask - left_requests)[local].sum()) if takes is not None else 0.0, x=x, y=y, W=W, angle=(cx0, cy0)))   # 3g (K-1): the fields of the trace — to the answer of the pass (`Answer`); the layer and the brush are already written, here it is only reading; taken off — from its own layer and the lower ones
    return (cx0, cy0, cx1, cy1)
