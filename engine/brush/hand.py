"""Mn-2: the shape of the track of one pass — in numbers in widths of its brush: the entry, the convergence, the ends, the
strands, the bend.

A transfer of `archive/analyzer/hand.py` (step 2c-5) onto a pass of a picture: there the mask of the pass is ready (a scan on
white), here its edge is looked for in the snapshot (`trace`). All the lengths — in widths of the brush W (the median of the
width of a section at the middle of the pass), so a pass of 3 mm of a picture of 655 mm and a pass of 1 mm of the same
picture called 250 mm — are the same numbers. There are no millimetres here.

1. `trace` — how much paint of the pass is in every px of the snapshot, 0–1: the share on the segment "the paint of the
   neighbour — the paint of the pass", both paints taken beside this px. The edge of the pass — the level 0.5 — stands more
   exactly than a px. Only a band at the edge is solved; what is inside and what is outside the sorting knows.
2. `measure` — the axis along the middles of the sections of the body, beyond it — along the tangent; a tail bent aside — along
   the arc to the tip (`_arc`): along the tangent it would be measured across itself. The track is straightened along the axis;
   over the straightened one: the width along the course where it gains and loses 0,8 of the body (the entry and the
   convergence), the bluntness of the tip, the edge of the end and its tornness, the strands, the bend.

Where the hand went cannot be learned from the picture: the entry is the end with more solid paint, the convergence — the one
where it is in strands, narrower or sharper."""
import math

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

STEP = 1.0 / 24.0       # W: the step of the straightening
MIDDLE = 0.6         # W — the median of the width over the middle 60 % of the length (the ends do not enter the body)
BODY = 0.8             # the entry and the convergence — where the width is less than 0.8 of the body
WIDER = 1.25            # a section at an end wider than the median by more — not the body but a tail bent along the section
DEEP = 0.5           # W: the arc of the tail starts inside the body — the tangent there is clean
BEND_PX = 0.25        # px: more exactly the edge on a noisy snapshot is not seen
BEND, BEND_EXPLICIT = 0.03, 0.07  # W: the edge of the tail went outwards by so much — bent, if the end is not straight; by so much — bent. Clean ones: a
#                        slanting section up to 0.04, a wedge of 1.6 W bent by 40° — 0.04–0.12 (from 8 px)
SMOOTH = 0.1         # W: the window of the width along the course — a tooth of a strand does not break the body
LONG = 5.0          # W: longer — the axis by a polynomial of degree 3, shorter — of degree 2
ZONE_END = 0.6       # W: the edge of the end is looked for from the tip inwards for the length of the end + so much
EVEN = 0.2          # W: the tornness — the deviation of the edge of the end from itself smoothed by this window
SLIT = 0.05            # W: a slit across the course wider than this divides the strands
BLUNTNESS = 0.25         # W: the bluntness — the mean width over such a piece from the tip, counting from the section (a slanting section is a section too)
BEVEL = 1.5             # a tangent: a slanting section no steeper than this (56°); steeper — that is already a convergence as a wedge
PROCESS = 1.25        # px: a spur thinner than this — a tooth of the raster, it does not bend the course
ZONE_ENTRY = 1.5       # W: the entry — the end where there is more paint over such a piece (strands and a convergence up to 1.5 W long)
FRONT = 0.15           # W: the tip — the middle of the track farthest from the body, with such a tolerance
BETTER = 0.75          # the arc is accepted if the middle of the track went away from it by so many times less than from the tangent
SPUR = 0.25           # W: a spur thinner than half of this (1 px at 8 px) does not change the bluntness
STRANDS = 0.3            # W: the strands are counted from the tip inwards for max(so much, the length of the end), not farther than 1.5 W
COUNTS = 24          # px per W: a pass twice as large and more is measured by cells of k×k px
EDGE_OUTWARD, EDGE_INWARDS = 0.35, 0.2   # W: the band at the border of the sorting where the snapshot decides the edge
CONTRAST = 5.0         # units of the sorting: the paints at the sides nearer — there is no edge in the snapshot, it is as in the sorting


def _paint_nearby(lab, where, σ):
    """The paint of the pixels `where`, as it is seen from every place: the mean with the weight of a gaussian `σ`; far from
    all of them — the nearest one."""
    in_ = ndimage.gaussian_filter(where.astype(np.float64), σ, mode='constant')
    k_ = np.stack([ndimage.gaussian_filter(lab[..., j] * where, σ, mode='constant') for j in range(3)], -1)
    well = in_ > 1e-4
    k_ = k_ / np.maximum(in_, 1e-12)[..., None]
    if not well.all() and where.any():
        iy, ix = ndimage.distance_transform_edt(~where, return_distances=False, return_indices=True)
        k_ = np.where(well[..., None], k_, lab[iy, ix])
    return k_


def trace(lab, mask, width):
    """The share of the paint of the pass in every px, 0–1. `lab` — the snapshot in units of the sorting, `mask` — the region of
    the sorting, `width` px."""
    yes = ndimage.distance_transform_edt(mask)
    no = ndimage.distance_transform_edt(~mask)
    inside = yes > EDGE_INWARDS * width
    outside = no > EDGE_OUTWARD * width
    if inside.sum() < 4 or not outside.any():
        return mask.astype(np.float64)
    own = _paint_nearby(lab, inside, max(0.5 * width, 1.0))
    foreign = _paint_nearby(lab, outside, max(0.2 * width, 0.7))
    d = own - foreign
    dd = (d * d).sum(-1)
    share = np.clip(((lab - foreign) * d).sum(-1) / np.maximum(dd, 1e-9), 0.0, 1.0)
    share = np.where(dd >= CONTRAST ** 2, share, mask)
    share[inside] = 1.0
    share[outside] = 0.0
    return share


def _piece(but_):
    """The largest connected piece of the track (strands that went away up to a share of 0.5 — with it); the rest —
    neighbours."""
    marks, n = ndimage.label(but_ > 0.5, np.ones((3, 3)))
    if n <= 1:
        return but_
    k_ = 1 + int(np.argmax(ndimage.sum(but_, marks, range(1, n + 1))))
    iy, ix = ndimage.distance_transform_edt(marks == 0, return_distances=False, return_indices=True)
    return np.where(marks[iy, ix] == k_, but_, 0.0)


def _between(a, share):
    """A percentile of an ordered series, as in `np.percentile`."""
    m_ = share * (len(a) - 1)
    i = min(int(m_), len(a) - 2)
    return a[i] + (m_ - i) * (a[i + 1] - a[i])


def _axis(yx, W0, gl, pop):
    c_ = yx.mean(0)
    s, t = (yx - c_) @ gl, (yx - c_) @ pop
    L = s.max() - s.min()
    deg = 3 if L > LONG * W0 else 2
    n = int(np.clip(L / (0.25 * W0), 6, 80))
    k_ = np.clip(((s - s.min()) / max(L, 1e-9) * n).astype(int), 0, n - 1)
    sec = []
    for i in range(n):
        tt = t[k_ == i]
        if len(tt) >= 2:
            tt = np.sort(tt)
            lo, hi = _between(tt, 0.02), _between(tt, 0.98)
            sec.append((s.min() + (i + 0.5) * L / n, 0.5 * (lo + hi), hi - lo, math.sqrt(len(tt))))
    sec = np.array(sec).reshape(-1, 4)
    # the middles of the sections of an end cut aslant go to its corner: the axis of the body — along the body, beyond it —
    # along the tangent or `_arc`. A section much wider than the body right at the end — a tail bent along the section: it
    # does not enter the body
    body = np.zeros(len(sec), bool)
    if len(sec):
        m_ = np.median(sec[:, 2])
        body = sec[:, 2] >= BODY * m_
        nar = np.flatnonzero(body & (sec[:, 2] <= WIDER * m_))
        if len(nar):
            body[:nar[0]] = False
            body[nar[-1] + 1:] = False
    if body.sum() > deg + 1:
        sec = sec[body]
    if len(sec) <= deg + 1:
        return c_, np.zeros(1), s.min(), s.max(), s.min(), s.max()
    return c_, np.polyfit(sec[:, 0], sec[:, 1], deg, w=sec[:, 3]), s.min(), s.max(), sec[0, 0], sec[-1, 0]


def _arc(yx, b_, h, W0):
    """The continuation of the axis beyond the body: `b_` — a point of the axis inside the end of the body, `h` — the course at
    it (outwards). A course with a constant bend — an arc from `b_` along the tangent `h` through the tip (the farthest from
    `b_` beyond the body); the points with the step `STEP` and beyond the tip by 0.75 W."""
    d = yx - b_
    d = d[d @ h > 0]
    if not len(d):
        return None
    r_ = np.linalg.norm(d, axis=1)
    e = d[r_ >= r_.max() - max(FRONT * W0, 0.75)].mean(0)
    n = np.array([-h[1], h[0]])
    x, y = float(e @ h), float(e @ n)
    α = math.atan2(y, x)                                         # the chord to the tangent; the whole arc is bent by 2α
    if abs(α) < 1e-3:
        return None
    R = math.hypot(x, y) / (2 * math.sin(α))
    φ = np.arange(0.0, 1.0, STEP * W0 / (2 * α * R)) * 2 * α
    t_ = math.cos(2 * α) * h + math.sin(2 * α) * n
    return np.r_[b_ + np.outer(R * np.sin(φ), h) + np.outer(R * (1 - np.cos(φ)), n),
                 b_ + e + np.outer(np.arange(0, int(0.75 / STEP)) * STEP * W0, t_)]


def _straighten(but_, yx, axis, W0, bent=(False, False)):
    c_, coef, s0, s1, s0, s1, gl, pop = axis
    step = STEP * W0
    ss = np.arange(s0 - 0.75 * W0, s1 + 0.75 * W0, step / 4)
    ss = np.clip(ss, s0, s1)                                     # beyond the body the axis — along the tangent
    pr = np.polyval(np.polyder(coef), ss) if len(coef) > 1 else 0.0 * ss
    tchk = c_ + np.outer(ss, gl) + np.outer(np.polyval(coef, ss) + pr * (ss - ss), pop)
    parts, from2, until = [], 0, len(tchk)
    for end in (0, 1):                                         # a bent tail: instead of the tangent — an arc to the tip
        if not bent[end]:
            continue
        s_ = max(s1 - DEEP * W0, 0.5 * (s0 + s1)) if end else min(s0 + DEEP * W0, 0.5 * (s0 + s1))
        i = int(np.clip(np.searchsorted(ss, s_), 1, len(ss) - 2))
        h = tchk[i + 1] - tchk[i - 1]
        h = (h if end else -h) / max(float(np.linalg.norm(h)), 1e-9)
        d_ = _arc(yx, tchk[i], h, W0)
        if d_ is not None:
            parts.append((end, d_))
            from2, until = (from2, i) if end else (i + 1, until)
    tchk = np.concatenate([d_[::-1] for k_, d_ in parts if not k_] + [tchk[from2:until]] + [d_ for k_, d_ in parts if k_])
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(tchk, axis=0), axis=1))]
    u = np.arange(0.0, arc[-1], step)
    axes = np.stack([np.interp(u, arc, tchk[:, 0]), np.interp(u, arc, tchk[:, 1])], 1)
    touch_map = np.gradient(axes, axis=0)
    touch_map /= np.maximum(np.linalg.norm(touch_map, axis=1, keepdims=True), 1e-9)
    norm = np.stack([-touch_map[:, 1], touch_map[:, 0]], 1)
    v = np.arange(-1.6 * W0, 1.6 * W0 + step / 2, step)
    Y = axes[None, :, 0] + v[:, None] * norm[None, :, 0]
    X = axes[None, :, 1] + v[:, None] * norm[None, :, 1]
    grey = ndimage.map_coordinates(but_, [Y, X], order=1, cval=0.0)
    out = grey > 0.5
    if parts:                                                    # the sections of a bent axis cross: a px — at the nearest point of the axis
        vv, uu = np.nonzero(out & (np.abs(v) > 0.5 * W0)[:, None])
        out[vv, uu] = cKDTree(axes).query(np.stack([Y[vv, uu], X[vv, uu]], 1))[0] >= np.abs(v[vv]) - 0.1 * W0
    return out, grey, axes, norm, step, np.stack([Y, X], -1)


def _circle(d):
    n = max(1, int(round(d)) // 2)
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    return y * y + x * x <= max(0.25 * d * d, 1.0)


def _bent(grey, top, low_side, tip, inwards, edge, W, journal_rows):
    """How much the tail at the tip is bent, W: by how much the edge of one side, having gone inwards from the body or not, goes
    outwards where the opposite one goes inwards. At a slanting section the long edge is straight, at a wedge both go
    inwards: they have 0."""
    st = np.arange(edge + inwards * int(W), tip - inwards, -inwards)  # from the body (W deep) to the tip
    st = st[(st >= 0) & (st < len(top))]
    st = st[low_side[st] >= top[st]]
    if len(st) < 2:
        return 0.0
    # the edges more exactly than the step: the level 0.5 between the neighbouring rows
    in_, n_ = np.clip(top[st], 1, None), np.clip(low_side[st], None, grey.shape[0] - 2)
    in_ = in_ - np.clip((grey[in_, st] - 0.5) / np.maximum(grey[in_, st] - grey[in_ - 1, st], 1e-6), 0.0, 1.0)
    n_ = n_ + np.clip((grey[n_, st] - 0.5) / np.maximum(grey[n_, st] - grey[n_ + 1, st], 1e-6), 0.0, 1.0)
    at_ = np.abs(st - edge) <= 0.5 * W
    v0, n0 = (np.median(in_[at_]), np.median(n_[at_])) if at_.any() else journal_rows
    resp_ = 0.0
    for own_paint, foreign_side in ((n_ - n0, in_ - v0), (v0 - in_, n0 - n_)):
        outward = own_paint - np.minimum(np.minimum.accumulate(own_paint), 0.0)
        resp_ = max(resp_, float(np.minimum(outward, foreign_side).max()) / W)
    return resp_


def _past_middles(top, low_side, end, W, row):
    """How much the middle of the track over the last W of the course goes away from the middle of the body, W."""
    st = end[0] + end[1] * np.arange(max(1, int(round(W))))
    st = st[(st >= 0) & (st < len(top))]
    st = st[low_side[st] >= top[st]]
    return float(np.abs(0.5 * (top[st] + low_side[st]) - 0.5 * (row[0] + row[1])).mean() / W) if len(st) else 0.0


def _strands(columns, slit):
    """The strands in every column: the bands of paint between which the slit is not narrower than `slit`."""
    t_ = columns.T
    d_ = np.diff(np.pad(t_.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    (kn, start_idx), (_, kon) = np.nonzero(d_ == 1), np.nonzero(d_ == -1)
    divides = (kn[1:] == kn[:-1]) & (start_idx[1:] - kon[:-1] >= slit)
    return t_.any(1) + np.bincount(kn[1:][divides], minlength=len(t_))


def _end(out, tip, inwards, length, W, journal_rows):
    """The edge of the end — where in every row of the body, from the tip inwards, there is paint for the first time; the
    numbers in W."""
    deep = int(round((length + ZONE_END) * W))
    st = tip + inwards * np.arange(deep)
    st = st[(st >= 0) & (st < out.shape[1])]
    k_ = out[journal_rows[0]:journal_rows[1] + 1][:, st]
    e = np.where(k_.any(1), k_.argmax(1), len(st)) / W
    if len(e) < 3:
        return {'tornness': 0.0, 'bevel': 0.0, 'bluntness': 0.0}
    v = (np.arange(len(e)) - 0.5 * (len(e) - 1)) / W
    n_ = float(np.clip((v @ (e - e.mean())) / (v @ v), -BEVEL, BEVEL))
    ost = e - n_ * v
    smooth_mask = ndimage.uniform_filter1d(ost, max(3, int(round(EVEN * W)) | 1), mode='nearest')
    stroke_t = ndimage.median_filter(ost, int(round(SPUR * W)) | 1, mode='nearest')   # a spur is not the tip
    until = np.clip((BLUNTNESS - (stroke_t - stroke_t.min())) / BLUNTNESS, 0.0, 1.0)   # the mean width of the tip down to the depth `BLUNTNESS` from the section
    return {'tornness': float(np.sqrt(np.mean((ost - smooth_mask) ** 2))), 'bevel': float(np.degrees(np.arctan(abs(n_)))),
            'bluntness': float(until.sum() / W)}


def _on_paint(yx, out, axes, norm, step, u, inwards, W):
    """The tip: the middle of the paint in the last 0.1 W of the course — in the nearest px of the track."""
    st = u + inwards * np.arange(max(1, int(round(0.1 * W))))
    st = st[(st >= 0) & (st < out.shape[1])]
    vv, i = np.nonzero(out[:, st])
    v = (vv - (out.shape[0] - 1) / 2) * step
    t_ = (axes[st[i]] + v[:, None] * norm[st[i]]).mean(0)
    return tuple((yx[np.argmin(((yx - t_) ** 2).sum(1))] - 1.0).tolist())


def measure(but_, width):
    """The shape of a track: `but_` — the share of paint 0–1 (or a mask), `width` — the approximate width, px. The answer — a
    dict: 'W' px, 'length_to_width', 'entry', 'convergence' — {'length', 'bluntness', 'tornness', 'bevel', 'strands',
    'solidity', 'fullness' — the mean width of the last W of the course, 'paints' — the paint over the last
    `ZONE_ENTRY` W²}, 'width_spread', 'solidity', 'curvature', 'rotation'. Less than 12 px of paint — None."""
    but_ = np.asarray(but_, np.float64)
    but_ = _piece(np.pad(but_, 1))
    if (but_ > 0.5).sum() < 12:
        return None
    W0 = max(float(width), 2.0)
    yx = np.argwhere(but_ > 0.5).astype(np.float64)
    with_, in_ = np.linalg.eigh(np.cov(yx.T))
    axis = _axis(yx, W0, in_[:, 1], in_[:, 0]) + (in_[:, 1], in_[:, 0])
    bent, yx_, past, pass_ = None, yx, None, 1
    while True:
        out, grey, axes, norm, step, spot = _straighten(but_, yx, axis, W0, bent or (False, False))
        u_ = np.flatnonzero(out.any(0))
        if len(u_) < 6:
            return None
        u0, u1 = int(u_[0]), int(u_[-1])
        exists = out.any(0)
        top, low_side = out.argmax(0), np.where(exists, out.shape[0] - 1 - out[::-1].argmax(0), -1)
        wid = np.where(exists, low_side - top + 1, 0).astype(np.float64)
        all_ = np.where(exists, out.sum(0) / np.maximum(wid, 1.0), 0.0)
        n = u1 - u0 + 1
        field = int(0.5 * (1 - MIDDLE) * n)
        W = max(float(np.median(wid[u0 + field:u1 + 1 - field])), 4.0)
        smooth_arr = ndimage.uniform_filter1d(wid, max(1, int(round(SMOOTH * W))), mode='constant')
        body = np.flatnonzero(smooth_arr[u0:u1 + 1] >= BODY * W) + u0
        t0, t1 = (int(body[0]), int(body[-1])) if len(body) else (u0 + field, u1 - field)
        t_ = np.arange(t0, t1 + 1)
        t_ = t_[exists[t_]]
        rows = []
        for edge in (t0, t1):                                    # the body at this end: the brush could take the track away from the axis
            at_ = t_[np.abs(t_ - edge) <= max(W, 3)]
            rows.append((int(np.median(top[at_])), int(np.median(low_side[at_]))))
        ends_u = ((u0, 1), (u1, -1))
        now = [_past_middles(top, low_side, at_, W, row) for at_, row in zip(ends_u, rows)]
        if bent is not None:                                   # the arc is right if it goes by the middle of the track, — not to the corner of a straight end
            right = tuple(z_ and s_ < BETTER * m_ for z_, s_, m_ in zip(bent, now, past))
            if right == bent or pass_ > 2:
                break
            bent, pass_ = right, pass_ + 1
            if not any(bent):
                out, grey, axes, norm, step, top, low_side, exists, wid, all_, n, W, t0, t1, t_, rows, u0, u1 = straight_stroke_t
                break
            continue
        past = now
        straight_stroke_t = out, grey, axes, norm, step, top, low_side, exists, wid, all_, n, W, t0, t1, t_, rows, u0, u1
        end_faces = [_end(out, *sh_, W, row) for sh_, row in zip(((u0, 1, (t0 - u0) / W), (u1, -1, (u1 - t1) / W)), rows)]
        thick = ndimage.binary_opening(out, _circle(PROCESS / step))  # a spur in px does not bend the course
        has_mask = np.flatnonzero(thick.any(0))
        if len(has_mask) < 6:
            break
        v_, n0 = thick.argmax(0), np.where(thick.any(0), thick.shape[0] - 1 - thick[::-1].argmax(0), -1)
        outward = [_bent(grey, v_, n0, has_mask[0], 1, t0, W, rows[0]), _bent(grey, v_, n0, has_mask[-1], -1, t1, W, rows[1])]
        yx = spot[thick]
        bent = tuple(n_ > BEND_EXPLICIT or (n_ > max(BEND, BEND_PX / (W * step)) and t_meas['bluntness'] < STRAIGHT) for n_, t_meas in zip(outward, end_faces))
        if not any(bent):
            break
    end_points = []
    for tip, inwards, length, row in ((u0, 1, (t0 - u0) / W, rows[0]), (u1, -1, (u1 - t1) / W, rows[1])):
        k_ = end_faces[inwards < 0] if not bent or not any(bent) else _end(out, tip, inwards, length, W, row)
        zone = tip + inwards * np.arange(max(1, int(round(min(1.5, max(STRANDS, length)) * W))))
        zone = zone[(zone >= 0) & (zone < len(wid)) & (exists[np.clip(zone, 0, len(wid) - 1)])]
        k_['strands'] = int(np.percentile(_strands(out[:, zone], max(1, int(round(SLIT * W)))), 90))
        k_['solidity'] = float(all_[zone].mean())
        k_['length'] = float(length)
        st = tip + inwards * np.arange(max(1, int(round(W))))
        k_['fullness'] = float(np.minimum(wid[st[(st >= 0) & (st < len(wid))]], W).sum() / W / len(st))
        st = tip + inwards * np.arange(max(1, int(round(ZONE_ENTRY * W))))
        k_['paints'] = float(np.minimum(out[:, st[(st >= 0) & (st < len(wid))]].sum(0), W).sum() / W ** 2)
        end_points.append(k_)
    # the entry — where there is more solid paint over the last 1.5 W: a brush, going away, comes off long, sharp, in strands
    a, b = end_points
    straight = a['paints'] * a['solidity'] >= b['paints'] * b['solidity']
    tch = axes[u0:u1 + 1]
    h_ = tch[-1] - tch[0]
    len_ = max(float(np.linalg.norm(h_)), 1e-9)
    ends_px = (u0, u1) if straight else (u1, u0)
    return {'W': W * step, 'length_to_width': n / W, 'entry': a if straight else b, 'convergence': b if straight else a,
            'width_spread': float(np.std(wid[t_]) / W), 'solidity': float(all_[t_].mean()),
            'curvature': float(np.abs((tch - tch[0]) @ np.array([-h_[1], h_[0]]) / len_).max() / len_),
            'rotation': float(np.degrees(np.arccos(np.clip(norm[u0] @ norm[u1], -1.0, 1.0)))),
            'end_points': [_on_paint(yx_, out, axes, norm, step, u, 1 if u == u0 else -1, W) for u in ends_px]}


# ---------------------------------------------------------------- the words

VISIBLE = 5.0            # px: narrower — the ends are not told apart (a narrowing by 1 W — less than two limits of the snapshot)
VISIBLE_END = 12.0     # px: narrower — a torn end from a narrowed one, a straight one from a round one cannot be told apart (a tooth of 1/4 W — 3 px, the limit of the snapshot)
NARROWED, STRAIGHT = 0.4, 0.7      # the bluntness: a wedge 0.1–0.3, a semicircle 0.5–0.65, a section 0.7–1
HALF = 0.5         # the fullness (the mean width of the last W of the course): a wedge of 1.5 W — 0.33, a section of 45° — 0.5, a semicircle — 0.9
SOLID = 0.9         # a narrow one (the fullness less than a half) with slits less than a tenth — a solid tail, not a torn end
TORN = 0.08          # W: the tornness of even ends (a section, a semicircle, a wedge) with the raster and noise — up to 0.07
SHORT = 1.5          # the length to the width: shorter — the ends cannot be named


def narrowed(k_):
    """The end is narrowed: the tip is sharp, or the last width of the course is half empty (a long tail with a blunt tip); a
    slanting section — no."""
    return k_['bluntness'] < NARROWED or (k_['fullness'] < HALF and k_['bluntness'] < STRAIGHT)


def end_face(k_, W):
    """The name of an end: 'torn', 'narrowed' (by a wedge or with bevelled corners), 'round', 'straight_line'; for a pass
    narrower than `VISIBLE_END` px — only 'narrowed' or 'blunt'; narrower than `VISIBLE` — None."""
    if W < VISIBLE:
        return None
    if W < VISIBLE_END:
        return 'narrowed' if narrowed(k_) else 'blunt'
    if k_['tornness'] > TORN and k_['strands'] >= 2 and not (k_['fullness'] < HALF and k_['solidity'] > SOLID):
        return 'torn'
    return 'narrowed' if narrowed(k_) else 'round' if k_['bluntness'] < STRAIGHT else 'straight_line'


def words(z_):
    """The shape of one pass as a string."""
    ch_ = lambda v, n=1: f'{v:.{n}f}'.replace('.', ',')
    if z_['length_to_width'] < SHORT or z_['W'] < VISIBLE:
        return (f'a dab {ch_(z_["length_to_width"])} widths' if z_['W'] >= VISIBLE else f'{ch_(z_["W"])} px wide') + ' — the ends are not told apart'
    t_ = [end_face(z_[and_], z_['W']) for and_ in ('entry', 'convergence')]
    k_ = [f'{and_} {t_[i]} (bluntness {ch_(z_[and_]["bluntness"], 2)}), {ch_(z_[and_]["length"])} widths' + (f', strands {z_[and_]["strands"]}' if z_['W'] >= VISIBLE_END and z_[and_]['strands'] > 1 else '')
         + (f', a slanting section of {ch_(z_[and_]["bevel"], 0)}°' if t_[i] == 'straight_line' and z_[and_]['bevel'] >= 20 else '')
         for i, and_ in enumerate(('entry', 'convergence'))]
    return f'length {ch_(z_["length_to_width"])} widths; {k_[0]}; {k_[1]}; a bend of {ch_(z_["curvature"], 2)} of the length'
