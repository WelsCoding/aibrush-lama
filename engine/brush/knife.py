"""The palette knife (task v4.86): the knife — a hard smooth edge, not pile.

The count goes by the pixels of the canvas in the order in which the edge of the knife reaches them: a band of a pass 1 px
wide (`rows`) — a stretch of the edge divided across into spots about 1 px wide. There are no random numbers.

- **Support.** The knife does not crumple what is hard. Hard — the grain of the ground, the layers below and the dried
  share of the paint of its own layer; the wet (movable) share lies on it. The edge stands on the peaks of the hard under
  itself (the mean of the upper 15 % along the edge, the highest over the length of the sole `_KNIFE[17]` mm along the
  course), sags to the local relief no more than `_KNIFE[6]` and stands over the support by a gap: the gap — the thickness of
  the film of the knife (`load`; at a knife without paint — `_KNIFE[0]`) × the factor of the pressure (`_gap`): 0.7 — one,
  weaker — thicker, a pressure of 1 — only the trace `_KNIFE[1]`.
- **The cut.** The wet above the edge the knife takes off: at a pressure up to `_KNIFE[9]` it goes into the ridge before the
  edge (the knife drags the paint along the course), above — onto the plane of the knife and off the canvas (to cut).
- **The ridge** before the edge — the paint at the place of the edge: the volume, the colour (K-M), the wetness and the
  grip. Out of it the paint lies where it is empty under the edge: no deeper than `reached` — the gap and what the pressure
  pressed (`_KNIFE[4]`, `_KNIFE[5]`): a weak pressure seats the paint on the peaks, a strong one takes it off the peaks and
  leaves it in the hollows. The ridge feeds the supply of the knife (`load`) while there is one. Along the edge the ridge
  spreads (`_KNIFE[10]`), off the ends of the edge it is pressed out — the bead at the side of the pass (`_KNIFE[11]`). Where
  the knife is lifted, the ridge stays on the canvas as a clod. The bead and the clod stand at a slope `_KNIFE[13]`.
- **The film under the edge** mixes with the ridge (`_KNIFE[12]`): the colour of one place the knife drags into the
  neighbouring one.
- **The rib** (`touch` 0): an edge `_KNIFE[14]` mm wide — the same rules, the track — a line with beads.
- **A knife with paint lying flat** (H-1): the paint on the knife lies in a hill (`_KNIFE[20]`) — at the ends of the edge
  there is less of it; the blade is bent away from the canvas towards the ends, the pressure straightens it (`_KNIFE[27]`,
  `_KNIFE[28]`). The ridge sits on the canvas where it, pressed by the pressure (`_KNIFE[24]`), reaches the canvas
  (`_KNIFE[21]`): the knife sits down with its middle, the track spreads to a width with the pressure; the edge of the track
  — where the paint is enough to reach the canvas: over a hollow of the grain a thin ridge hangs, on a thread it sits down.
  The supply — in bands by the places of the edge: at the ends it runs out sooner. `touch` in the answer — where the ridge
  reached the canvas. A knife without paint is counted as it was.
- **The body of the pass, the start and the tail** (H-1-2). An unpressed hill stands under the blade by itself and with its
  top reaches the canvas from the first touch (further it settles under the pressure): the track begins where the knife
  touched the canvas and not where it is pressed. A place of the edge where the paint on the knife runs out holds the ridge
  thinner (as the whole knife does — `_KNIFE[19]`) and not as a break: the edge of an emptying knife comes off without
  ledges. The edge of the paint under the knife — the outermost places of the edge whose ridge stands on the canvas (under a
  weak pressure it is closer to the middle than the end of the blade). From under it the paste is pressed out to the side by
  the pressure and the gap over the canvas (`_KNIFE[23]`) and gathers into a clod: the clod holds on to the side of the knife
  and rides with it; the canvas wipes the paint off it with the peaks of the threads (`_KNIFE[25]`; over a hollow the clod
  does not touch the bottom) — the bead at the side tears by the grain; a clod that has outgrown what the knife holds
  (`_KNIFE[30]`; on a high thread — sooner) stays on the canvas entirely, stretches behind the knife for three of its sizes
  and stands at the slope of a clod — the edge bulges; on the knife its share stays `_KNIFE[31]`. The bead stands at a slope
  `_KNIFE[26]`.

A pass without paint does not change the volume of the paint in the layer (except the cut onto the knife at a pressure above
`_KNIFE[9]`); the paint shifted carries the wetness and the grip of the place it came from.
"""
import numpy as np

from .fast import clamp
from .paint import to_ks, from_ks, BANDS
from .numbers import _GRIP
from . import numbers as CH_


def _gap(p):
    """The factor of the gap under the edge from the pressure (N,): 1 at `_KNIFE[2]`, 0 at a pressure of 1, no more than
    `_KNIFE[3]`."""
    return clamp((np.maximum(1.0 - p, 0.0) / (1.0 - CH_._KNIFE[2])) ** 1.2, 0.0, CH_._KNIFE[3])


def _step(a):
    a = clamp(a, 0.0, 1.0)
    return a * a * (3.0 - 2.0 * a)


def _slope(ob, x, y, nx, ny, slope, bw, bh, fields, limit):
    """The paint pressed out beyond the edge stands at a slope: the volume `ob` (n,) from the point (x, y) towards (nx, ny) lies
    as a triangle sqrt(2·ob/slope) long (a section per 1 px of the edge; no longer than `limit` px — the frame of the pass),
    by samples every 0.5 px. `fields` — (n, k) the quantities per unit of volume. The answer: the field of the volume
    (bh, bw) and the fields of the quantities × the volume (bh, bw, k)."""
    V, E = np.zeros(bh * bw), np.zeros((bh * bw, fields.shape[1]))
    exists = ob > 1e-12
    if not exists.any():
        return V.reshape(bh, bw), E.reshape(bh, bw, -1)
    ob, x, y, nx, ny, fields = ob[exists], x[exists], y[exists], nx[exists], ny[exists], fields[exists]
    length = clamp(np.sqrt(2.0 * ob / slope), 1.0, max(limit, 1.0))
    K = int(np.ceil(float(length.max()) / 0.5)) + 1
    r = (np.arange(K) + 0.5) * 0.5
    weight = np.maximum(1.0 - r[None, :] / length[:, None], 0.0)
    weight = weight / np.maximum(weight.sum(axis=1, keepdims=True), 1e-12) * ob[:, None]
    ix = np.floor(x[:, None] + nx[:, None] * r[None, :]).astype(np.intp)
    iy = np.floor(y[:, None] + ny[:, None] * r[None, :]).astype(np.intp)
    ok = (ix >= 0) & (ix < bw) & (iy >= 0) & (iy < bh) & (weight > 0.0)
    q = (iy * bw + ix)[ok]
    V += np.bincount(q, weights=weight[ok], minlength=bh * bw)
    for k in range(fields.shape[1]):
        E[:, k] += np.bincount(q, weights=(weight * fields[:, k:k + 1])[ok], minlength=bh * bw)
    return V.reshape(bh, bw), E.reshape(bh, bw, -1)


def _smooth(a):
    """[1 2 1]/4 on both axes, the volume the same (it does not go beyond the edge of the frame)."""
    for axis in (0, 1):
        b = 0.5 * a
        with_ = [slice(None)] * a.ndim
        l_, p_ = list(with_), list(with_)
        l_[axis], p_[axis] = slice(1, None), slice(None, -1)
        b[tuple(l_)] += 0.25 * a[tuple(p_)]
        b[tuple(p_)] += 0.25 * a[tuple(l_)]
        k0, k1 = list(with_), list(with_)
        k0[axis], k1[axis] = slice(0, 1), slice(-1, None)
        b[tuple(k0)] += 0.25 * a[tuple(k0)]
        b[tuple(k1)] += 0.25 * a[tuple(k1)]
        a = b
    return a


def stroke_t_knife(path, W, H, clean, mt, paints, touch, hard_low, ho, wo, conv, Co, frame, widths=5.0, field=7.0):
    """A pass of the knife in the frame of the pass — `_stroke_t` (the arguments and the answer — there). The frame of the
    pass is cut short at the edge of the canvas, while the knife spends paint and carries the ridge also where it went for it:
    the count goes in the frame of the whole track (beyond the frame of the pass — bare smooth ground), the answer — a cutout
    of the frame of the pass. So a pass from the edge of the canvas is the same as on a large canvas. A track larger than
    `_KNIFE[18]` areas of the frame (and 4 million px) is counted in the frame of the pass as it is."""
    bx0, by0, bw, bh = frame
    x, y = path['x'], path['y']
    r = W / 2 + field + 2.0
    vx0, vy0 = min(bx0, int(np.floor(x.min() - r))), min(by0, int(np.floor(y.min() - r)))
    vx1, vy1 = max(bx0 + bw, int(np.ceil(x.max() + r)) + 1), max(by0 + bh, int(np.ceil(y.max() + r)) + 1)
    vw, vh = vx1 - vx0, vy1 - vy0
    if (vw, vh) == (bw, bh) or (vw * vh > CH_._KNIFE[18] * bw * bh and vw * vh > 4_000_000):
        return _stroke_t(path, W, H, clean, mt, paints, touch, hard_low, ho, wo, conv, Co, frame, widths, field)
    cutout = (slice(by0 - vy0, by0 - vy0 + bh), slice(bx0 - vx0, bx0 - vx0 + bw))

    def wider(a):
        if a is None:
            return None
        b = np.zeros((vh, vw) + a.shape[2:])
        b[cutout] = a
        return b

    r_ = _stroke_t(path, W, H, clean, mt, paints, touch, wider(hard_low), wider(ho), wider(wo), wider(conv), wider(Co), (vx0, vy0, vw, vh), widths, field)
    if r_ is None:
        return None
    return {k: (v[cutout] if isinstance(v, np.ndarray) else v) for k, v in r_.items()}


def _stroke_t(path, W, H, clean, mt, paints, touch, hard_low, ho, wo, conv, Co, frame, widths=5.0, field=7.0):
    """A pass of the knife in the frame of the pass (bx0, by0, bw, bh). `path` — `path._path`; H — the thickness of the film of
    the knife (h), `clean` — a knife without paint; `mt` — the scale of the thickness; `paints` — [(linear RGB, share)];
    `touch` — 1 lying flat, 0 the rib; `widths` — how many widths of the knife the paint is picked for (`Knife.supply`);
    `field` — beyond so many px from the edge the bead and the clod do not go; `hard_low` (bh, bw) — the grain of the ground
    and the layers below; `ho`, `wo`, `sch_o` (bh, bw), `Co` (bh, bw, 3) or None — the paint of its own layer lying there.

    The answer — None (the knife did not touch the canvas) or a dict: `h`, `w`, `sch` — the paint lying there after the cut
    (before the new one); `V`, `c_`, `wV`, `schV` — what lay from the ridge (the thickness, the colour, the wetness, the
    grip); `mixed` — the share of the colour of the ridge in the film left and `c_meshano` — its colour; `touch` (bh, bw) —
    where the edge went; `removed` — the volume cut off the place; `on_knife` — the volume that went off the canvas onto the
    knife; `wet_data` — the movable paint before the pass."""
    bx0, by0, bw, bh = frame
    N_ = CH_._KNIFE
    mm = CH_._MM
    x, y, p, angle, N = path['x'], path['y'], path['p'], path['angle'], path['N']
    ax, ay, tx, ty = -np.sin(angle), np.cos(angle), np.cos(angle), np.sin(angle)
    flat = float(clamp(1.0 if touch is None else touch, 0.0, 1.0))
    We = max(W * flat + N_[14] * 8.0 * mm * (1.0 - flat), 1.0)
    nb = max(1, int(round(We)))
    wid = We / nb
    # --- which pixel when and by which place of the edge was passed (the first touch)
    nu = max(2, int(np.ceil(We / 0.5)))
    uu = (np.arange(nu) + 0.5) * (We / nu) - We / 2
    ix = np.floor(x[:, None] + uu[None, :] * ax[:, None] - bx0).astype(np.intp)
    iy = np.floor(y[:, None] + uu[None, :] * ay[:, None] - by0).astype(np.intp)
    ok = (ix >= 0) & (ix < bw) & (iy >= 0) & (iy < bh) & (p >= N_[7])[:, None]
    if not ok.any():
        return None
    q = (iy * bw + ix)[ok]
    step = np.broadcast_to(np.arange(N)[:, None], (N, nu))[ok]
    first_idx = np.full(bh * bw, N, dtype=np.intp)
    np.minimum.at(first_idx, q, step)
    px = np.nonzero(first_idx < N)[0]
    ryad_p = first_idx[px] // 2
    order_ = np.argsort(ryad_p, kind='stable')
    px, ryad_p = px[order_], ryad_p[order_]
    mp_ = first_idx[px]                                           # the share of a pixel under the edge: at the side of the pass — a part (by the place of its centre across the edge)
    u_c = (px % bw + 0.5 + bx0 - x[mp_]) * ax[mp_] + (px // bw + 0.5 + by0 - y[mp_]) * ay[mp_]
    covered = clamp(We / 2 - np.abs(u_c) + 0.5, 0.0, 1.0)
    spot = clamp(np.floor((u_c + We / 2) / wid).astype(np.intp), 0, nb - 1)
    rows, start = np.unique(ryad_p, return_index=True)
    end_points = np.append(start[1:], len(px))
    n = len(px)

    # --- the hard and the wet
    w_podv = (wo * (1.0 - _GRIP * clamp(conv, 0.0, 1.0))).ravel()
    h_pl, w_pl, sch_pl = ho.ravel(), wo.ravel(), clamp(conv, 0.0, 1.0).ravel()
    wet_field = h_pl * w_podv
    T = (hard_low.ravel() + h_pl - wet_field)[px]
    wet = wet_field[px]
    est_syroe = bool(wet.max() > 1e-4) if n else False
    if clean and not est_syroe:
        return None
    K = 2 * BANDS
    ks_lezh = to_ks(Co.reshape(-1, 3)[px]) if Co is not None else np.zeros((n, K))
    w_lezh, sh_lezh = w_pl[px], sch_pl[px]

    # --- the knife: the gap, the supply, the ridge
    He = N_[0] * mt if clean else H
    trace = N_[1] * mt
    ridge_full = N_[8] * He * (8.0 * mm * N_[15]) * wid          # the volume of the ridge per place of the edge: a film of `_KNIFE[8]` thicknesses over a length of `_KNIFE[15]` mm
    length_ridge = 8.0 * mm * N_[15]
    E = np.zeros((nb, K + 3))                                 # the ridge: the volume, the wetness·volume, the grip·volume, K-M·volume
    supply = np.zeros(nb)
    ks_supply = np.zeros((nb, K))
    zapas0 = max(float(H * float(N_[16]) * float(widths) * W * wid), 1e-12)
    hill = np.ones(nb)                                       # the paint on the knife — in a hill: at the sides of the edge there is less of it
    if not clean:
        t_k = (np.arange(nb) + 0.5) / nb * 2.0 - 1.0
        hill = 1.0 - N_[20] * flat * t_k * t_k             # at the rib there is no hill: the paint — on the rib itself
        hill /= hill.mean()
        supply[:] = zapas0 * hill
        shares = np.array([max(float(d_), 0.0) for _, d_ in paints], dtype=np.float64)
        border = np.cumsum(shares / max(shares.sum(), 1e-12))
        whose = np.minimum(np.searchsorted(border, (np.arange(nb) + 0.5) / nb), len(paints) - 1)
        ks_supply = np.stack([to_ks(np.asarray(c, dtype=np.float64)[None, :])[0] for c, _ in paints])[whose]
    slope = N_[13] * mt / mm
    reached_pressure = N_[4] * mt * clamp((p - N_[5]) / (1.0 - N_[5]) / 0.857, 0.0, 1.0) ** 2   # 0.857: the full reach — at a pressure of 0.9
    on_plane = _step((p - N_[9]) / 0.1)
    contact = _step(p / 0.1)                                # barely touching, the knife lays and cuts by a share
    gap = He * _gap(p)                                     # under the edge — the film of the knife; cutting the wet, the knife leaves a trace too

    cut = np.zeros(n)
    landed = np.zeros(n)
    ks_landed = np.zeros((n, K))
    w_landed, sch_landed = np.zeros(n), np.zeros(n)
    mixed = np.zeros(n)
    ks_mixed = np.zeros((n, K))
    on_knife = 0.0
    nR = int(rows[-1]) + 1
    flank = np.zeros((2, nR, 6))                                # the bead at the ends of the edge: the volume, w·volume, sch·volume, RGB·volume
    taken_supply = 0.0
    sela_posl = np.zeros(nb)
    bead, share_beads, thrown = np.zeros((2, 6)), 1.0 / max(N_[25] * 8.0 * mm, 1.0), np.zeros(nb, dtype=bool)
    stood = np.ones((len(rows), nb), dtype=bool)             # where the ridge of a knife with paint reached the canvas: there the knife touched the canvas
    bulge = np.zeros(nb) if clean else N_[27] * He * flat * clamp((np.abs(t_k) - N_[28]) / (1.0 - N_[28]), 0.0, 1.0) ** 2
    clods = []                                               # (the step of the path, the ridge of the places of the edge left there as a clod)
    p0 = 0.0 if clean else N_[21] * N_[3] / (N_[8] * float(hill.max()))   # an unpressed knife: the hill stands under the blade by itself and with its top just reaches the canvas
    shod_b = [[], []]                                        # (the row, the clod 6) left at the side entirely
    B_before = N_[30] * He * (8.0 * mm) ** 2                    # the clod at the side that the side of the blade still holds
    Tv = None if clean else hard_low.ravel() + h_pl - wet_field     # the hard: against it, beyond the edge of the paint, the clod at the side is wiped off
    edge_u = np.full((2, nR), np.nan)                        # where across the edge the edge of the paint under the knife went (a knife with paint)
    edges = None
    # the support: the knife lies on the peaks of the hard not only along the edge but also by its sole along the course
    # (`_KNIFE[17]` mm) — the edge does not fall into a groove across the course
    z_row = np.empty(len(rows))
    for n_r, (i0, i1) in enumerate(zip(start, end_points)):
        Tb = T[i0:i1]
        k = max(1, int(0.15 * len(Tb)))
        z_row[n_r] = float(np.partition(Tb, len(Tb) - k)[len(Tb) - k:].mean())
    halfsole = max(1, int(round(0.5 * N_[17] * 8.0 * mm)))
    z_support = z_row.copy()
    for shift in range(1, halfsole + 1):
        z_support[shift:] = np.maximum(z_support[shift:], z_row[:-shift])
        z_support[:-shift] = np.maximum(z_support[:-shift], z_row[shift:])
    if len(z_support) > 2:                                        # the knife climbs onto the support and comes off it gently — over the same length
        kernel = np.ones(2 * halfsole + 1) / (2 * halfsole + 1)
        z_support = np.convolve(np.pad(z_support, halfsole, mode='edge'), kernel, mode='valid')
    n_r = -1
    for b, i0, i1 in zip(rows, start, end_points):
        m = min(2 * int(b), N - 1)
        j = spot[i0:i1]
        pb = float(p[m])
        pressed = flat * max(min(pb / N_[24], 1.0), p0 * (1.0 + min(pb / N_[24], 1.0))) + (1.0 - flat)                 # under a weak pressure the hill of paint is not pressed down to the canvas: its middle touches
        if not clean:                                        # the supply of the knife feeds the ridge
            ur = clamp(supply / (N_[19] * zapas0 * hill), 0.0, 1.0) ** 0.7   # a place of the edge where the paint on the knife runs out holds the ridge thinner — not as a break
            reached_would = (N_[8] * He * hill * ur) * pressed >= N_[21] * (gap[m] + bulge * (1.0 - pb))   # the ridge sits where, full, it is pressed down to the canvas
            stood[n_r + 1] = reached_would | (sela_posl > 0.2)
            iya = np.nonzero(stood[n_r + 1])[0]                # the edge of the paint under the knife — the outermost places of the edge whose ridge stands on the canvas
            edges = (int(iya[0]), int(iya[-1])) if len(iya) else None
            need = np.minimum(np.maximum(ridge_full * hill * ur - E[:, 0], 0.0), supply) * (reached_would | (sela_posl > 0.2))   # the ridge that already stands on the canvas is fed while the knife has not dropped it
            if need.any():
                supply -= need
                E[:, 0] += need
                E[:, 1] += need
                E[:, 3:] += ks_supply * need[:, None]
                taken_supply += float(need.sum())
        Tb, sb = T[i0:i1], wet[i0:i1]
        sela = np.zeros(nb)
        n_r += 1
        z0 = float(z_support[n_r])
        Tm = np.full(nb, -np.inf)
        np.maximum.at(Tm, j, Tb)
        if nb > 2:
            Tm = np.maximum(Tm, np.maximum(np.concatenate([Tm[1:], Tm[-1:]]), np.concatenate([Tm[:1], Tm[:-1]])))
        saturated = np.ones(nb) if clean else np.full(nb, float(clamp(supply.sum() / (N_[19] * zapas0 * nb), 0.0, 1.0)) ** 0.7)    # an emptying knife lays thinner: the gap is held by the paint on the knife
        zazor_r = (gap[m] + bulge * (1.0 - pb)) * saturated       # the blade is bent away from the canvas towards the ends of the edge; the pressure straightens it
        rim = (np.maximum(Tm, z0 - N_[6] * mt * pb) + zazor_r)[j]
        # the cut of the wet above the edge
        dolya_p = covered[i0:i1] * contact[m]
        excess = clamp(Tb + sb - rim - trace, 0.0, sb) * dolya_p
        if excess.any():
            cut[i0:i1] = excess
            v_val = excess * (1.0 - on_plane[m])
            on_knife += float((excess - v_val).sum())
            sb = sb - excess
            if v_val.any():
                np.add.at(E, j, np.concatenate([v_val[:, None], (v_val * w_lezh[i0:i1])[:, None], (v_val * sh_lezh[i0:i1])[:, None],
                                                ks_lezh[i0:i1] * v_val[:, None]], axis=1))
        ob = E[:, 0]
        is_ridge = ob > 1e-12
        col_ridge = E[:, 3:] / np.where(is_ridge, ob, 1.0)[:, None]
        # the wet film left under the edge mixes with the ridge (the volume of both is the same)
        if is_ridge.any() and sb.any():
            share = N_[12] * clamp(ob / max(ridge_full, 1e-12), 0.0, 1.0)[j] * contact[m] * (sb > 1e-9)
            exchange = share * np.minimum(sb, ob[j] / np.maximum(np.bincount(j, minlength=nb)[j], 1))
            if exchange.any():
                mixed[i0:i1] = exchange / np.maximum(h_pl[px[i0:i1]] - excess, 1e-12)
                ks_mixed[i0:i1] = col_ridge[j]
                np.add.at(E, (j, slice(3, None)), (ks_lezh[i0:i1] - col_ridge[j]) * exchange[:, None])
                col_ridge = E[:, 3:] / np.where(is_ridge, ob, 1.0)[:, None]
        # the ridge lies into the empty under the edge — no deeper than the reach
        depth = rim - Tb - sb
        reached = (zazor_r + reached_pressure[m])[j]
        ask = np.maximum(depth, 0.0) * clamp(1.0 - (depth - reached) / max(0.2 * gap[m], 1e-9), 0.0, 1.0) * dolya_p   # deeper than the reach the paint from the edge does not reach the bottom: the hollow is empty
        if ask.any() and is_ridge.any():
            film = (ob * min(1.0 / (length_ridge * wid), 1.0))[j]   # the paint of the ridge at this place — as a film over the length of the ridge
            lays = np.minimum(ask, film * dolya_p)       # off the ridge onto a px of the canvas no more than its share comes: an emptying knife lays thinner and not as a break
            if not clean:
                # the paint sits where the ridge reaches the canvas: a thin ridge touches only the peaks (the gap over them is
                # small), over a hollow it hangs — the edge of an emptying knife tears by the grain and does not pale in an
                # even band
                lays = lays * _step((film / np.maximum(depth, 1e-12) - N_[21]) / (1.0 - N_[21])) * (reached_would | (sela_posl > 0.2))[j]
            all_total = np.bincount(j, weights=lays, minlength=nb)
            dam = np.minimum(all_total, ob)
            lays = lays * (dam / np.maximum(all_total, 1e-12))[j]
            landed[i0:i1] = lays
            sela = np.bincount(j, weights=lays, minlength=nb) / np.maximum(zazor_r * wid, 1e-12)   # where the edge does not lay paint (it hangs over a hollow), it does not press it out beyond the end either
            ks_landed[i0:i1] = col_ridge[j]
            w_ridge, sch_ridge = (E[:, 1] / np.where(is_ridge, ob, 1.0)), (E[:, 2] / np.where(is_ridge, ob, 1.0))
            w_landed[i0:i1], sch_landed[i0:i1] = w_ridge[j], sch_ridge[j]
            E *= (1.0 - dam / np.where(is_ridge, ob, 1.0))[:, None]
        if not clean:                                        # a place of the edge that laid paint and stopped reaching the canvas (the knife
            sela_posl = 0.7 * sela_posl + 0.3 * np.minimum(sela, 1.0)   # is lifted) leaves its ridge on the canvas as a clod
            porog_k = 0.7 * N_[21] * (gap[m] + bulge * (1.0 - pb))
            thrown = (E[:, 0] > 1e-12) & (((sela_posl > 0.2) & ((N_[8] * He * hill * ur) * pressed < porog_k)) | ((E[:, 0] * pressed / (length_ridge * wid) < porog_k) & (supply < 0.02 * zapas0 * hill) & reached_would))
            if thrown.any():
                clods.append((m, np.where(thrown[:, None], E, 0.0)))
                E[thrown] = 0.0
                sela_posl[thrown] = 0.0
        # the ridge spreads along the edge and is pressed out beyond its ends
        if nb > 1 and clean:
            stream = N_[10] * (E[:-1] - E[1:])
            E[:-1] -= stream
            E[1:] += stream
        elif nb > 1:                                          # the paste flows along the edge while the difference is above its yield limit, and the more
            various = E[:-1] - E[1:]                              # lively the stronger the pressure
            a = np.abs(various[:, :1])
            stream = min(N_[29] * (pb / N_[2]) ** 2, 0.45) * np.maximum(a - N_[22] * ridge_full, 0.0) / np.maximum(a, 1e-30) * various
            E[:-1] -= stream
            E[1:] += stream
        for side, edge in ((0, 0), (1, nb - 1)):
            if clean:
                excess_ridge = max(float(E[edge, 0]) - 0.75 * ridge_full, 0.0)
                d_ = N_[11] * excess_ridge / float(E[edge, 0]) if excess_ridge > 0.0 else 0.0
                if excess_ridge > 0.0:
                    ushlo = E[edge] * d_
                    E[edge] -= ushlo
                    flank[side, int(b), :3] += ushlo[:3]
                    flank[side, int(b), 3:] += from_ks((ushlo[3:] / max(ushlo[0], 1e-30))[None, :])[0] * ushlo[0]
                continue
            if edges is not None:
                # from under the edge of the paint the paste goes to the side by the gap: the flow — as the cube of the gap over the
                # canvas at the edge (over a thread the gap is small — it hardly flows, over a hollow it flows) and the square
                # of the pressure
                edge = edges[side]
                u_k = (edge + side) * wid - We / 2
                edge_u[side, int(b)] = u_k
                kr = j == edge
                zz = float(np.mean(np.maximum(depth[kr], 0.0))) / max(float(gap[m]), 1e-12) if kr.any() else 0.0
                excess_ridge = float(E[edge, 0]) * min(zz, 2.0) ** 3 * float(min(sela[edge], 1.0))
                d_ = min(N_[23] * (pb / N_[2]) ** 2 * excess_ridge / max(float(E[edge, 0]), 1e-30), 0.9)
                if excess_ridge > 0.0:
                    ushlo = E[edge] * d_
                    E[edge] -= ushlo
                    bead[side, :3] += ushlo[:3]
                    bead[side, 3:] += from_ks((ushlo[3:] / max(ushlo[0], 1e-30))[None, :])[0] * ushlo[0]
            if bead[side, 0] > 1e-15:
                # what is pressed out to the side — a lump of paste: it holds on to the side of the knife and rides with it over the
                # canvas. The canvas wipes the paint off it with the peaks of the threads (over a hollow the clod does not
                # touch the bottom) — the bead at the side tears by the grain; a clod that has outgrown what the knife holds
                # stays on the canvas entirely and stretches behind the knife, — the edge bulges
                if edges is None or n_r == len(rows) - 1:
                    shod_b[side].append((int(b), bead[side].copy()))
                    bead[side] = 0.0
                else:
                    sign = 2.0 * side - 1.0
                    qx = min(max(int(np.floor(x[m] + (u_k + sign) * ax[m] - bx0)), 0), bw - 1)
                    qy = min(max(int(np.floor(y[m] + (u_k + sign) * ay[m] - by0)), 0), bh - 1)
                    thread = float(clamp(1.0 - (z0 - Tv[qy * bw + qx]) / (N_[6] * mt), 0.0, 1.0))
                    sled_b = bead[side] * (share_beads * thread)
                    flank[side, int(b)] += sled_b
                    bead[side] -= sled_b
                    if bead[side, 0] * thread * thread > B_before:
                        shod_b[side].append((int(b), bead[side] * (1.0 - N_[31])))
                        bead[side] *= N_[31]

    V = np.zeros(bh * bw)
    V[px] = landed
    # --- the beads at the sides of the pass: at a slope outwards from the end of the edge
    mb = np.minimum(2 * np.arange(nR), N - 1)
    Vv, Ev = np.zeros((bh, bw)), np.zeros((bh, bw, 5))
    inwards = min(mm, We / 8)                                  # the bead stands on the edge of the film: the slope begins a little inside the edge (at the rib — right at the edge)
    for side, sign in ((0, -1.0), (1, 1.0)):
        ob = flank[side, :, 0]
        u_b = sign * (We / 2 - inwards)                         # where the bead stands outwards from: at a knife without paint — the end of the edge
        if not clean:                                        # at a knife with paint — the edge of the paint under it (where there was none — as in the neighbouring row)
            u_b = edge_u[side]
            is_u = np.nonzero(~np.isnan(u_b))[0]
            u_b = (u_b[is_u[np.searchsorted(is_u, np.arange(nR)).clip(0, len(is_u) - 1)]] if len(is_u) else np.full(nR, sign * We / 2)) - sign * inwards
        v, e = _slope(ob, x[mb] + u_b * ax[mb] - bx0, y[mb] + u_b * ay[mb] - by0, sign * ax[mb], sign * ay[mb],
                      slope if clean else slope * N_[26], bw, bh, flank[side, :, 1:] / np.maximum(ob, 1e-30)[:, None], field)
        Vv, Ev = Vv + v, Ev + e
        if shod_b[side]:                                   # the clods: each lies over the length of its size, at the slope of a clod
            kom_b = np.zeros((nR, 6))
            for ryad_k, B in shod_b[side]:
                size_pre = (float(B[0]) / slope) ** (1.0 / 3.0)       # the clod stretches behind the knife: thick where it sat and fading along the course over three of its sizes
                ryady_k = ryad_k + np.arange(-max(1, int(round(0.5 * size_pre))), max(2, int(round(3.0 * size_pre))) + 1)
                weight = np.maximum(1.0 - np.where(ryady_k < ryad_k, (ryad_k - ryady_k) / (0.5 * size_pre + 1.0), (ryady_k - ryad_k) / (3.0 * size_pre + 1.0)) ** 2, 0.0) ** 2
                ok_k = (ryady_k >= 0) & (ryady_k < nR)
                kom_b[ryady_k[ok_k]] += (weight / weight.sum())[ok_k, None] * B[None, :]
            ob = kom_b[:, 0]
            v, e = _slope(ob, x[mb] + u_b * ax[mb] - bx0, y[mb] + u_b * ay[mb] - by0, sign * ax[mb], sign * ay[mb],
                          slope, bw, bh, kom_b[:, 1:] / np.maximum(ob, 1e-30)[:, None], field)
            Vv, Ev = Vv + v, Ev + e
    # --- the clod: where the knife is lifted, the ridge stays on the canvas
    on_canvas = np.ones(nb, dtype=bool) if clean else sela_posl > 0.2      # the ridge of the places that did not touch the canvas, and the beads at the sides, a knife with paint carried away on itself
    carried = 0.0 if clean else float(E[~on_canvas, 0].sum() + bead[:, 0].sum())
    clods.append((min(2 * int(rows[-1]) + 1, N - 1), E * on_canvas[:, None]))
    uk = (np.arange(nb) + 0.5) * wid - We / 2
    share_frac = max(1, int(round(wid / 0.5)))
    uklon_k = slope if clean else 2.0 * ridge_full * float(hill.max()) / wid / field ** 2 / share_frac   # the clod — the ridge as it stood before the edge: where there is more of it, there it is longer
    for mk, Ek in clods:
        if Ek[:, 0].sum() <= 1e-12:
            continue
        ob = Ek[:, 0] / wid
        fields = np.concatenate([Ek[:, 1:3], from_ks(Ek[:, 3:] / np.maximum(Ek[:, :1], 1e-30)) * Ek[:, :1]], axis=1) / np.maximum(Ek[:, :1], 1e-30)
        for dolya_m in ((np.arange(share_frac) + 0.5) / share_frac - 0.5):
            v, e = _slope(ob * wid / share_frac, x[mk] + (uk + dolya_m * wid) * ax[mk] - bx0, y[mk] + (uk + dolya_m * wid) * ay[mk] - by0,
                          np.full(nb, tx[mk]), np.full(nb, ty[mk]), uklon_k, bw, bh, fields, field)
            Vv, Ev = Vv + v, Ev + e
    if Vv.any():
        for _ in range(max(1, int(round(mm * mm)))):            # the slope sags over a length in mm and not in px
            Vv, Ev = _smooth(Vv), _smooth(Ev)
        if not clean:                                        # the paste stands with a blunt edge: thinner than the trace of the knife it does not spread — the foot of the slope is gathered into it
            thin_factor = Vv < trace
            if thin_factor.any() and (~thin_factor).any():
                k = float(Vv.sum()) / max(float(Vv[~thin_factor].sum()), 1e-30)
                Ev = np.where(thin_factor[:, :, None], 0.0, Ev * k)
                Vv = np.where(thin_factor, 0.0, Vv * k)
    # --- the fields of the answer
    h1 = h_pl.copy()
    h1[px] -= cut
    share_wet = np.ones(bh * bw)                               # what is left of the wet share: only the movable was cut
    share_wet[px] = np.where(wet > 1e-12, 1.0 - cut / np.maximum(wet, 1e-12), 1.0)
    w1 = np.where(h1 > 1e-12, w_pl * h_pl * share_wet / np.maximum(h1, 1e-12), 0.0)
    sh1 = np.where(h1 > 1e-12, sch_pl, 0.0)
    c_ = np.zeros((bh * bw, 3))
    c_[px] = from_ks(ks_landed)
    wV, shV = np.zeros(bh * bw), np.zeros(bh * bw)
    wV[px], shV[px] = w_landed, sch_landed
    Vv_pl, Ev_pl = Vv.ravel(), Ev.reshape(-1, 5)
    all_area = V + Vv_pl
    exists = all_area > 1e-12
    znam = np.where(exists, all_area, 1.0)
    c_ = (c_ * V[:, None] + Ev_pl[:, 2:]) / znam[:, None]
    wV = (wV * V + Ev_pl[:, 0]) / znam
    shV = (shV * V + Ev_pl[:, 1]) / znam
    dolya_m = np.zeros(bh * bw)
    c_m = np.zeros((bh * bw, 3))
    dolya_m[px] = clamp(mixed, 0.0, 1.0)
    c_m[px] = from_ks(ks_mixed)
    touch_map = np.zeros(bh * bw)
    touch_map[px] = contact[np.minimum(2 * ryad_p, N - 1)] * covered * stood[np.searchsorted(rows, ryad_p), spot]
    kind = lambda a: a.reshape(bh, bw)   # noqa: E731
    return dict(h=kind(h1), w=kind(clamp(w1, 0.0, 1.0)), sch=kind(clamp(sh1, 0.0, 1.0)), V=kind(all_area), c_=c_.reshape(bh, bw, 3), wV=kind(wV), shV=kind(shV),
                mixed=kind(dolya_m), c_meshano=c_m.reshape(bh, bw, 3), touch=kind(touch_map), removed=float(cut.sum()), on_knife=on_knife,
                wet_data=kind(wet_field) if est_syroe else None, supply=float(supply.sum()) + carried)
