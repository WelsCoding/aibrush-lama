"""The picking of paint: the layout of the paints over the ridges, an uneven picking, veins, thin places."""
import numpy as np

from .fast import clamp

from .numbers import _VEIN_SPOTS, _HATCHLINE
from .path import _window
from .strands import _window_along, _noise

MIXED_IN = 'mixed'     # Nt-5: the layout of the picking — the paints are mixed on the brush before the pass, every hair carries the mixture by shares


def mix_in(paints):
    """Nt-5, the layout 'mixed_in': the paints of the picking, stirred on the brush, -> one paint (a list of one pair, share 1).
    The colour — the mixture of the pigments by shares with the same count as `paint.mix` (Kubelka — Munk: the K and S of the
    paints add up by shares); for two paints — exactly `mix(a, b, share_b)`. The look — by shares, as at a picking
    (`tool._with_look`: the turbidity — the mean by shares). A medium (`paint.MEDIUM`, without pigment) does not go into the
    colour — it dilutes: the colour — the mixture of the rest by their shares, the turbidity lower by its share; a picking of
    mediums alone — a medium."""
    from .paint import to_ks, from_ks
    if len(paints) <= 1:
        return paints
    medium = getattr(paints, 'without_pigment', None) or (False,) * len(paints)
    shares = np.array([0.0 if m_ else d_ for (_, d_), m_ in zip(paints, medium)], dtype=np.float64)
    if shares.sum() <= 0.0:                                # mediums alone: a colourless film, as one medium
        color, shares = np.asarray(paints[0][0], np.float64), None
    else:
        shares = shares / shares.sum()
        ks = sum(d_ * to_ks(np.asarray(c, np.float64)) for (c, _), d_ in zip(paints, shares))
        color = from_ks(ks)
    if hasattr(paints, 'turbidity'):                       # a non-covering one in the picking: the same mean turbidity (`_with_look`)
        result = type(paints)([(color, 1.0)])
        result.turbidity = paints.turbidity
        if shares is None:
            result.medium = True
        return result
    return [(color, 1.0)]


def _layout(paints, layout, with_, Nc, ds_k, rng, thick=0.0, width_bands=None):
    """Which paint on which ridge at every point of the path: the numbers (Nc, nr).

    `thick` — how thick the paint is (0..1): a thick one does not crawl from ridge to ridge over the brush, the border of
    the bands stands on its own hair for the whole pass; at a thin one it drifts along the course."""
    n = len(paints)
    nr = with_.nr
    if n == 1:
        return np.zeros((Nc, nr), dtype=np.intp)
    shares = np.array([d_ for _, d_ in paints])
    W = with_.W
    if layout == 'mixture':
        # the hairs carry a random one of the paints by shares; neighbours more often the same
        indexes = np.empty(nr, dtype=np.intp)
        indexes[0] = rng.choice(n, p=shares)
        for k in range(1, nr):
            indexes[k] = indexes[k - 1] if rng.random() < 0.55 else rng.choice(n, p=shares)
        return np.broadcast_to(indexes, (Nc, nr))
    if layout == 'tip':
        # the first paint — over the whole brush; the rest are picked at an angle: only from one edge
        sign = 1.0 if rng.random() < 0.5 else -1.0
        spot = (sign * with_.center / W + 0.5)                    # 0 — 'that' edge, 1 — the far one
        edge = np.cumsum(shares[:0:-1])[::-1] if n > 1 else np.zeros(0)
        stroke_t = _noise(rng, Nc, n - 1, 90.0 / ds_k) * 0.035
        borders = np.concatenate([edge[None, :] + stroke_t + 0.03 * rng.standard_normal(n - 1)[None, :],
                                  np.zeros((Nc, 1))], axis=1)   # they decrease: [share 2..n, share 3..n, ..., 0]
        indexes = np.zeros((Nc, nr), dtype=np.intp)
        for q in range(1, n):
            indexes[spot[None, :] < borders[:, q - 1:q]] = q
        return indexes
    if layout not in ('bands', 'row'):
        raise ValueError(f"layout: 'bands', 'row', 'mix', 'tip' or {MIXED_IN!r}")
    # bands across the brush: in a random order ('bands') or in a given one, left to right along the course ('row');
    # the borders are uneven and drift along the pass
    if width_bands:
        # p. 13: the brush is not picked once with each paint but finely — the paints lie on the pile in strips of a given
        # width (px of the canvas), alternating; the width of a strip wanders, at a paint with a smaller share the strips
        # are narrower. The border stands on its own ridge for the whole pass (thick paint does not crawl over the pile);
        # the strip tears along the course — in `_pick` (`piece`)
        indexes = np.empty(nr, dtype=np.intp)
        q = int(rng.choice(n, p=shares / shares.sum())) if layout == 'bands' else n - 1
        edge = -W / 2
        until = edge + width_bands * n * shares[q] / shares.sum() * float(np.exp(0.35 * rng.standard_normal())) * rng.uniform(0.3, 1.0)
        for k in np.argsort(with_.center):
            while with_.center[k] > until:
                q = (q + (1 + int(rng.integers(0, n - 1)) if layout == 'bands' and n > 2 else 1)) % n if layout == 'bands' else (q - 1) % n
                until += max(width_bands * n * shares[q] / shares.sum() * float(np.exp(0.35 * rng.standard_normal())), 1.0)
            indexes[k] = q
        return np.broadcast_to(indexes, (Nc, nr))
    order_ = rng.permutation(n) if layout == 'bands' else np.arange(n)[::-1]
    borders = np.cumsum(shares[order_])[:-1]
    borders = borders[None, :] + _noise(rng, Nc, n - 1, 110.0 / ds_k) * (0.05 * (1.0 - thick)) \
        + 0.03 * rng.standard_normal(n - 1)[None, :]
    spot = with_.center / W + 0.5 + 0.02 * rng.standard_normal(nr)
    band = (spot[None, :, None] > borders[:, None, :]).sum(axis=2)
    return order_[band]


def _convergence_along(sc, a, b, rim):
    """K7b: the share of the pass sc where the paint of a strand is not there — from a to b (b = inf — to the end of the pass),
    with a convergence over the length `rim` (px) at each edge, with its middle where the cut would have been. The
    difference of two smooth steps: the area — exactly b − a, and a break shorter than the rim does not reach the full
    neighbouring paint but thins. a, b — numbers or per ridge (nr,): the answer (Nc, nr)."""
    h = 0.5 * max(float(rim), 1e-6)
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    s = np.asarray(sc, dtype=np.float64).reshape((-1,) + (1,) * max(a.ndim, b.ndim))

    def grade(x):                                           # a smooth step 0→1 on [−h, h]
        t = clamp((x + h) / (2.0 * h), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    return grade(s - a) - grade(s - b)


def _hatchline(with_, sc, rng, W, threshold, inside_k=None):
    """A thin place of a ridge (p. 2g): the supply empties and comes back over a length of 0.35 of the width (not shorter than
    9 px) — a hatch along the course, 0..1 by (Nc, nr). A full brush covers right at the entry: the first 3–6 px have no
    thin place. The outermost ridges — separately (`_edge_ridge`)."""
    Nc = len(sc)
    step_k = max(float(sc[1] - sc[0]), 1e-3) if Nc > 1 else 2.0
    if inside_k is None:
        inside_k = with_.dist * W / 2 < W / 2 - 3.0
    hatchline = clamp((_noise(rng, Nc, with_.nr, max(0.35 * W, 9.0) / step_k) - threshold) / _HATCHLINE[1], 0.0, 1.0)
    return hatchline * hatchline * (3.0 - 2.0 * hatchline) * inside_k[None, :] * clamp((sc - 3.0) / 3.0, 0.0, 1.0)[:, None]


def _pick(band, with_, path, ic, p, rng, W, n, shares, rng_d, piece=None, consumption=None):
    """How thick unmixed paints are picked on the brush (version 3, p. 2v). The paints are taken from the palette nearby and
    are not stirred: at the strands of one band the supply differs, a narrow band runs out before the jab or tears (its
    place is taken by the neighbouring paint or by a groove down to the layer lying there); in the strands there are ridges
    of the neighbouring paint — veins; the layer of a ridge along the course is now thicker, now thinner. On an arc the layer
    is thinner outside and tears sooner, thicker inside. P. 2g: the vein — in the main band (the paint with the largest
    share in the call, from 45 %) and already at the entry; the thin place — a hatch. `shares` — the shares of the paints from
    the call.

    `band` — the number of the paint on every ridge at the start of the pass. The answer, all (Nc, nr) except the neighbour:
    `vein_share` — how much the ridge lays the neighbouring paint instead of its own; `neighbour_idx` — its number (nr,);
    `break_` — 1 where the ridge lays, 0 — where its paint has run out and a groove is under it; `thin_factor` — the factor
    of the layer. K7b: a strand ends not with a cut across the course but with a convergence: the paint on the hair becomes
    less over the same length over which the emptying layer thins (the end of the supply — 0.5 of the width, a break — the
    edge `thins`, 0.3 of the width; a clump — 0.3 of its length), and the neighbouring paint (or the groove) comes in as its
    own melts away. The convergence stands with its middle where the cut was: there is as much neighbouring paint in the
    piece, every ridge has its own edge — by its supply."""
    nr, ns = with_.nr, with_.ns
    Nc = len(ic)
    s0 = path['s'][int(np.argmax(p > 0.02))]
    sc = path['s'][ic] - s0                                   # px of the path from the touch
    L = max(float(sc[-1]), 1.0)
    step_k = max(float(sc[1] - sc[0]), 1e-3) if Nc > 1 else 2.0
    # the neighbouring paints to the left and to the right: the vein — more often the nearer one
    lev = np.full(nr, -1)
    is_right = np.full(nr, -1)
    len_ = np.full(nr, 1e9)
    dp = np.full(nr, 1e9)
    for r in range(nr):
        i = np.nonzero(band[:r] != band[r])[0]
        if len(i):
            lev[r], len_[r] = band[i[-1]], with_.center[r] - with_.center[i[-1]]
        i = np.nonzero(band[r + 1:] != band[r])[0]
        if len(i):
            is_right[r], dp[r] = band[r + 1 + i[0]], with_.center[r + 1 + i[0]] - with_.center[r]
    vl = np.where(lev >= 0, np.exp(-len_ / (0.3 * W)), 0.0)
    vp = np.where(is_right >= 0, np.exp(-dp / (0.3 * W)), 0.0)
    neighbour_idx = np.where(rng.random(nr) * (vl + vp) < vl, lev, is_right)
    neighbour_idx = np.where(neighbour_idx >= 0, neighbour_idx, band)
    width_half = np.array([2.0 * with_.halfwidth[band == q].sum() for q in range(n)]) / W
    narrow_band = width_half[band] < 0.15
    # the arc: + — the inner side (the ridge is shifted towards the centre of the turn)
    ds = path['ds']
    kr = _window(np.gradient(path['stroke_t'], ds), int(0.5 * W / ds))
    kr_sr = float(np.mean(kr[p > 0.1])) if (p > 0.1).any() else 0.0
    inwards = kr[ic][:, None] * with_.center[None, :]
    # the layer of a ridge along the course: the supply lies unevenly on the strands
    # at the entry the brush is full and covers; the unevenness of the supply shows when the paint comes off the ridges
    convergence = (0.6 + 0.4 * clamp(sc / (3.0 * W), 0.0, 1.0))[:, None]
    thin_factor = 1.0 + convergence * (0.40 * _noise(rng, Nc, ns, W / step_k)[:, with_.strand] + 0.28 * _noise(rng, Nc, nr, 0.4 * W / step_k))
    thin_factor *= clamp(1.0 + 1.0 * inwards, 0.55, 1.45)
    # how far the paint of a band lasts at every strand, px
    u = rng.random(ns)[with_.strand]
    length = np.where(narrow_band, W * (0.6 + 1.6 * u), W * (3.0 + 6.0 * u)) * np.exp(0.15 * rng.standard_normal(nr))
    length *= clamp(1.0 + 2.5 * kr_sr * with_.center, 0.35, 1.3)
    # K7b: the own paint of a ridge comes off over the same length over which the emptying layer thins (0.5 of the width), with its middle at the end of the supply
    skip = _convergence_along(sc, length, np.inf, 0.5 * W)
    thin_factor *= clamp((length[None, :] - sc[:, None]) / (0.5 * W), 0.3, 1.0)     # emptying, the layer is thinner
    # a strand tears: a narrow band anywhere, a wide one — once the fullness at the entry is gone (more than a width of the pass)
    thins = np.zeros((Nc, nr))
    for q in range(ns):
        owns = np.nonzero(with_.strand == q)[0]
        narrow_any = narrow_band[owns].any()
        s_kakogo = 0.15 * L if narrow_any else max(0.15 * L, 1.2 * W)
        if s_kakogo >= 0.8 * L:
            continue
        for _ in range(rng.poisson((0.8 * L - s_kakogo) / (2.0 * W) * (0.7 if narrow_any else 0.3))):
            a = rng.uniform(s_kakogo, 0.8 * L)
            b = min(a + W * rng.uniform(0.15, 0.6), L - 0.3 * W)
            for r in owns:                                    # the ridges of a strand tear not by a ruler
                ar, br = a + rng.normal(0.0, 0.12 * W), b + rng.normal(0.0, 0.12 * W)
                skip[:, r] = np.maximum(skip[:, r], _convergence_along(sc, ar, br, 0.3 * W))   # K7b: it comes off at the edge `thins`
                thins[:, r] = np.maximum(thins[:, r], _window_along(sc, ar - 0.35 * W, br + 0.15 * W, 0.3 * W))
    thin_factor *= 1.0 - 0.75 * thins                              # towards a break the layer is thinner: the lying layer shows through it
    # where there is no paint: at some strands the neighbouring band takes the place, at others a groove opens
    groove = (rng.random(ns) < 0.4)[with_.strand]
    break_ = 1.0 - skip * groove[None, :]
    vein_share = skip * (~groove)[None, :]
    if piece:
        # p. 13b: at a brush picked in clumps the supply of a strand does not run out all at once for the whole rest of the
        # pass (a thread of the neighbouring paint or a groove to the end of the jab) but in clumps: beyond their length the
        # clumps of the strand are smaller and rarer (below)
        break_, vein_share = np.ones((Nc, nr)), np.zeros((Nc, nr))
        # p. 13: the paint of a band lies on the pile in clumps and not as an even layer over the whole length of the hair: a
        # clump has come down onto the canvas — the ridge lays what is under it (the paint picked earlier — the
        # neighbouring one) or nothing (a groove down to the layer lying there) until the next one comes along the hair.
        # The clump — on all the ridges of its band (p. 13b), every ridge has its own edge: the piece of paint in the track
        # is torn. The length of a piece `piece` (px of the canvas) — on average, at a usual pressure: the clump comes off
        # by the paint given away (`consumption` — what the brush gave away by a step, px of the path of a usual hand), a
        # light hand drags it longer
        stroke_t = sc if consumption is None else consumption
        Lh = max(float(stroke_t[-1]), 1.0)
        rim = 0.3 * piece                                  # K7b: a clump comes off over a third of its length and not as a cut
        r = 0
        while r < nr:
            # p. 13b: a clump sits over the whole width of its band — on all its ridges in a row
            together = 1
            while r + together < nr and band[r + together] == band[r]:
                together += 1
            # the clumps of a band along the hair: the start and the length of each; the length — how much paint is in the clump (on average `piece`)
            clumps = []
            a = -piece * rng.uniform(0.0, 1.5)
            enough = float(np.interp(float(np.mean(length[r:r + together])), sc, stroke_t))   # where the supply of the band is running out
            while a < Lh:
                little = float(clamp((a - enough) / (4.0 * piece), 0.0, 1.0))
                exists = piece * float(np.exp(0.5 * rng.standard_normal())) * (1.0 - 0.45 * little)
                clumps.append((a, exists, rng.random() < 0.5))
                a += exists + piece * rng.uniform(0.25, 1.1) * float(np.exp(0.4 * rng.standard_normal())) * (1.0 + 0.8 * little)
            # the edge of a clump is its own at every ridge, in front and behind: the clump — a drop, shorter towards the sides of
            # the band, it lies on the pile askew, and every ridge carries its own share — more or less than its neighbour;
            # the outermost ridge does not get every clump
            nk = len(clumps)
            across = (with_.center[r:r + together] - with_.center[r:r + together].mean()) / max(with_.halfwidth[r:r + together].sum(), 1e-6)   # −1…1
            shorter = 0.5 * (1.0 - np.sqrt(clamp(1.0 - 0.8 * across ** 2, 0.0, 1.0)))[None, :] * np.array([e_ for _, e_, _ in clumps])[:, None]
            askew = rng.normal(0.0, 0.18 * piece, (nk, 2, 1)) * across[None, None, :]
            before = shorter + askew[:, 0] + rng.normal(0.0, 0.10 * piece, (nk, together))
            rear = -shorter + askew[:, 1] + rng.normal(0.0, 0.10 * piece, (nk, together))
            past = np.zeros((nk, together), dtype=bool)
            if together > 2:
                past[:, [0, -1]] = rng.random((nk, 2)) < 0.2
            for i, j in enumerate(range(r, r + together)):
                end_before = -1e9
                for k, (a, exists, slit) in enumerate(clumps):
                    if past[k, i]:
                        continue
                    start_idx = a + before[k, i]
                    kon = max(a + exists + rear[k, i], start_idx + 0.35 * piece)
                    if start_idx - end_before > 0.0 and end_before > -1e8:
                        w = _convergence_along(stroke_t, end_before, start_idx, rim)
                        if slit:
                            break_[:, j] = break_[:, j] * (1.0 - w)
                        else:
                            vein_share[:, j] = np.maximum(vein_share[:, j], w)
                    end_before = max(kon, end_before)
                if end_before > -1e8 and end_before < Lh:
                    w = _convergence_along(stroke_t, end_before, np.inf, rim)
                    if clumps[-1][2]:
                        break_[:, j] = break_[:, j] * (1.0 - w)
                    else:
                        vein_share[:, j] = np.maximum(vein_share[:, j], w)
            r += together
    # veins (p. 2g): the paint on the brush is not stirred already before the touch — a ridge of the neighbouring paint lays
    # it from the first pixel and not when its own has come off. At some strands there is almost no admixture, at others up
    # to half the ridges. A vein stretches along the course (not shorter than four of its widths), the start and the end
    # fade out — over a quarter of its length (K7b: not 3 px); then the ridge is its own again
    # in a band of three ridges a foreign ridge or a thin place — already a break of the band (it is counted above)
    ridges = np.array([np.count_nonzero(band == q) for q in range(n)])[band]
    wide = ridges >= 3
    inside_k = (with_.dist * W / 2 < W / 2 - 3.0) & wide        # not right at the edge of the brush: the edge — in `_edge_ridge`
    # the veins — in the main band (the paint of which there is most in the call and not less than 45 % of the brush): it is
    # picked over the previous paints and they have stayed in it. A vein — into a ridge (up to 3.6 px), not right at the
    # edge of the brush
    main = (band == int(np.argmax(shares))) & (max(shares) >= 0.45)
    good = (neighbour_idx != band) & (2.0 * with_.halfwidth <= 3.6) & inside_k & main
    # the paints are picked next to each other: there is more of the foreign one at the border of the bands, towards the
    # middle of a wide band — less (on the second or third ridge from it; the border ridge itself foreign — that is already
    # a step of the border)
    to_gr = np.minimum(len_, dp)
    u_granicy = np.where(to_gr < 3.5, 0.04, np.exp(-np.maximum(to_gr - 7.0, 0.0) / (0.12 * W)))
    neighbour_idx = np.where(len_ < dp, lev, is_right)
    neighbour_idx = np.where(neighbour_idx >= 0, neighbour_idx, band)
    # at some strands there is almost no admixture, at others up to half the ridges; which ridges — the place at the border decides
    admixture = 0.6 * rng.random(ns) ** 1.5
    how_much = sum(int(np.floor(admixture[q] * np.count_nonzero((with_.strand == q) & good) + rng.random())) for q in range(ns))
    owns = np.nonzero(good)[0]
    veins = []
    if len(owns):
        weight = u_granicy[owns] / u_granicy[owns].sum()
        # in the main band there is always a foreign ridge: a clean band cannot be picked from a palette
        n_pr = min(how_much, len(owns))
        veins = [int(r) for r in rng.choice(owns, size=max(n_pr, 1), replace=False, p=weight)]
        if piece:
            veins = []                                         # p. 13b: the foreign paint in a band is carried by clumps, it does not go as a thread for the whole pass
    else:
        n_pr = 0
    for i, r in enumerate(veins):
        sh_ = 2.0 * with_.halfwidth[r]
        # the ridge picked the foreign paint before the touch: the vein more often goes from the entry itself
        s_vhoda = i >= n_pr or rng.random() < 0.65
        a = -rng.uniform(0.0, 0.2 * W) if s_vhoda else rng.uniform(0.0, 0.9 * W)
        while a < L:
            dl_zh = max(4.0 * sh_, W * (rng.uniform(0.6, 1.4) if s_vhoda else rng.uniform(0.3, 1.0)))
            vein_share[:, r] = np.maximum(vein_share[:, r], _convergence_along(sc, a, a + dl_zh, 0.25 * dl_zh))   # K7b: the foreign one on the ridge ends with a convergence
            a += dl_zh + W * rng.uniform(0.6, 2.5)
            s_vhoda = False
    # a thin place (p. 2g): the supply of a ridge empties and comes back over a length of the pass and not in one pixel — the
    # layer comes off almost to nothing as a hatch along the course, and the lying layer shows through it. The outermost
    # ridges — separately (`_edge_ridge`)
    thin_factor = clamp(thin_factor, 0.08, 1.5) * (1.0 - _HATCHLINE[2] * _hatchline(with_, sc, rng, W, _HATCHLINE[0], inside_k))
    return clamp(vein_share, 0.0, 1.0), neighbour_idx, break_, thin_factor, None if piece else _veins_along_spot(band, with_, sc, rng_d, W, n, main, wide)


def _veins_along_spot(band, with_, sc, rng, W, n, main, wide):
    """A vein and a thin place in a part of a ridge (version 3, p. 2d). At a narrow brush there are two or three ridges to a
    band, and a whole foreign ridge — already a break of the band; in a side band of a wide brush the same. Here the vein of
    the neighbouring paint takes 1.2–2.6 px across (a part of a ridge), goes along the course as at a wide brush (more often
    from the entry itself) and lies in the third of the band nearest to the neighbour, not right against the border; the thin
    place — a hatch 1–1.8 px across. Bands wider than 5 px are taken, except the main band of a wide brush (its veins — with a
    whole ridge, in `_pick`); the outermost 2 px of the brush — the business of `_edge_ridge`. The answer: (the vein (Nc, nm),
    its paint number (nm,), the thin place (Nc, nm)) or None."""
    Nc, nm = len(sc), with_.nm
    L = max(float(sc[-1]), 1.0)
    vein_map = np.zeros((Nc, nm))
    whose = np.zeros(nm, dtype=np.intp)
    thin_map = np.zeros((Nc, nm))
    exists = False

    def across(u0, sh_):
        z = clamp((with_.u - u0) / 0.5 + 0.5, 0.0, 1.0) * clamp((u0 + sh_ - with_.u) / 0.5 + 0.5, 0.0, 1.0)
        return z * z * (3.0 - 2.0 * z)

    for q in range(n):
        owns = np.nonzero(band == q)[0]
        if len(owns) == 0:
            continue
        lev, is_right = float((with_.center - with_.halfwidth)[owns[0]]), float((with_.center + with_.halfwidth)[owns[-1]])
        a, b = max(lev, -W / 2 + 2.0), min(is_right, W / 2 - 2.0)
        if is_right - lev <= 5.0 or b - a < 2.5:
            continue
        if main[owns].any() and wide[owns].all() and len(owns) >= 4:
            continue                                          # the main band of a wide brush: the veins with a whole ridge
        neighbour_list = [(int(band[owns[0] - 1]), -1)] if owns[0] > 0 else []
        neighbour_list += [(int(band[owns[-1] + 1]), 1)] if owns[-1] < len(band) - 1 else []
        if neighbour_list and (main[owns].any() or rng.random() < _VEIN_SPOTS[0]):
            kr, side = neighbour_list[int(rng.integers(len(neighbour_list)))]
            sh_ = float(clamp(rng.uniform(0.15, 0.25) * (is_right - lev), 1.0, 2.6))
            indent = rng.uniform(1.0, max(0.4 * (b - a) - sh_, 1.0 + 1e-6))
            u0 = (lev + indent) if side < 0 else (is_right - indent - sh_)
            u0 = float(clamp(u0, a, max(b - sh_, a)))
            window_u = across(u0, sh_)
            # in the main band the vein more often goes from the entry itself (as at a wide brush), in a side one — shorter and less often from the entry
            s_vhoda = rng.random() < (0.65 if main[owns].any() else 0.3)
            x = -rng.uniform(0.0, 0.2 * W) if s_vhoda else rng.uniform(0.0, 0.9 * W)
            while x < L:
                len_ = max(4.0 * sh_, W * (rng.uniform(0.6, 1.4) if s_vhoda and main[owns].any() else rng.uniform(0.3, 0.9)))
                vein_map = np.maximum(vein_map, _convergence_along(sc, x, x + len_, 0.25 * len_)[:, None] * window_u[None, :])   # K7b: with a convergence
                x += len_ + W * rng.uniform(0.6, 2.5)
                s_vhoda = False
            whose[window_u > 0] = kr
            exists = True
        if not (wide[owns].all() and len(owns) >= 3):
            # a thin place: at a band of two or three ridges — a part of a ridge across and a part of the pass
            x = rng.uniform(4.0, 4.0 + _VEIN_SPOTS[1] * W)
            while x < L:
                sh_ = rng.uniform(1.0, 1.8)
                len_ = max(0.35 * W, 6.0) * rng.uniform(0.7, 1.5)
                u0 = rng.uniform(a, max(b - sh_, a + 1e-6))
                thin_map = np.maximum(thin_map, _window_along(sc, x, x + len_, 2.0)[:, None] * across(u0, sh_)[None, :])
                x += len_ + rng.uniform(0.5, 1.0) * _VEIN_SPOTS[1] * W
                exists = True
    return (vein_map, whose, thin_map) if exists else None
