"""The strands and the contour: the composition of the brush (the leads, the ridges, the strands), the noise, the edge of
the track, the landing and the lift."""
import numpy as np

from .fast import clamp

from . import numbers as CH_
from .numbers import _GAP_MIN, _HALF_GROOVE, _ACROSS, _LANDING, _OPEN, _OPEN_SCATTER, _CUT


# --------------------------------------------------------------------------- the noise
def _noise(rng, n, m, scale):
    """Smooth non-periodic noise (n, m): random knots every ~`scale` samples, every column has its own phase and its own
    step of knots. The mean is 0, the scatter ~1."""
    scale = max(float(scale), 1.0)
    steps = scale * (0.75 + 0.5 * rng.random(m))
    k = int(n / (scale * 0.75)) + 3
    nodes = rng.standard_normal((k, m))
    t = np.arange(n)[:, None] / steps[None, :] + rng.random(m)[None, :]
    i = t.astype(np.intp)
    f = t - i
    f = f * f * (3.0 - 2.0 * f)
    columns = np.arange(m)[None, :]
    return nodes[i, columns] * (1.0 - f) + nodes[i + 1, columns] * f


# ------------------------------------------------------------------ the composition of the brush
class _Composition:
    """The brush for one pass: the leading hairs, the ridges between them, the strands, the sampling of the profile."""
    __slots__ = ('nr', 'ns', 'nm', 'center', 'halfwidth', 'strand', 'axis_strands', 'load_side', 'supply', 'threshold',
                 'dist', 'lag', 'sticks', 'u', 'ridge_center', 'x', 'profile', 'removal', 'half_width',
                 'tone', 'W', 'lag_gr', 'led', 'd_led', 'dno_v', 'halfb', 'presses', 'edge_prof', 'exists')


def _tufts(k_, rng, W, step, mm):
    """K-14b: the pile in tufts (`Brush.tufts` > 0) — a fan brush and a ragged one. A tuft — several ridges of pile in a row
    (`tuft_ridges` on average; the step of the ridges — as at a solid brush), after it a gap: there is no hair there. Into
    the gaps goes the share `tufts` of the width of the brush; the tufts and the gaps are uneven — the gap wanders the more
    strongly the more the brush lives in clumps (`clumps`: at a fan brush the pile is laid evenly, at a ragged one it sticks
    out anyhow). A tuft — a strand of the brush: it has its own length, load, supply, tone, stiffness and lag, the gap is
    divided between the neighbouring strands in half. The answer: the places of the leading hairs (the borders of the ridges
    without the edges of the brush), whether a ridge is empty (nr,), the strand of a ridge (nr,)."""
    g = float(clamp(k_.tufts, 0.0, 0.9))
    in_ = max(float(k_.tuft_ridges), 1.0)
    sigma = k_.irregularity_step
    sigma_p = 0.25 + 0.6 * float(clamp(k_.clumps, 0.0, 1.0))
    gap_avg = in_ * step * g / (1.0 - g)
    widths, empty, strand = [], [], []
    first_idx = max(gap_avg, 1.5 * mm) * rng.random()            # the brush does not land with a tuft right at the edge
    if first_idx >= 1.0 * mm:
        widths.append(first_idx); empty.append(True); strand.append(0)
    total, j = sum(widths), 0
    while total < W:
        n = max(1, int(round(in_ * np.exp(0.45 * rng.standard_normal()))))
        gaps = clamp(step * np.exp(sigma * rng.standard_normal(n) - 0.5 * sigma * sigma), _GAP_MIN, 2.2 * step)
        pr = float(clamp(gap_avg * np.exp(sigma_p * rng.standard_normal() - 0.5 * sigma_p * sigma_p), 1.5 * mm, max(3.0 * gap_avg, 1.5 * mm)))
        widths += list(gaps) + [0.5 * pr, 0.5 * pr]
        empty += [False] * n + [True, True]
        strand += [j] * (n + 1) + [j + 1]
        total += float(gaps.sum()) + pr
        j += 1
    edges = np.cumsum(widths)
    nr = int(np.searchsorted(edges, W - 0.9 * mm)) + 1             # the last ridge ends with the edge of the brush
    empty, strand = np.array(empty[:nr]), np.array(strand[:nr], dtype=np.intp)
    if nr > 1 and empty[-1] and strand[-1] != strand[-2]:
        strand[-1] = strand[-2]                                    # a strand out of one gap is not there
    return edges[:nr - 1] - W / 2, empty, strand


def _composition(k_, rng):
    W = float(k_.width)
    mm = CH_._MM                     # D-8a: px below — px of the canvas at 8 px/mm (`mm.in_mm`)
    with_ = _Composition()
    with_.W = W
    with_.half_width = W / 2
    palette_knife = k_.shape == 'palette_knife'
    # --- the leading hairs: the step of the grooves
    if palette_knife:
        step = 3.0
        leading = np.arange(step, W - step * 0.5, step) - W / 2
    else:
        step = float(clamp(k_.step, 1.5 * mm, max(1.5 * mm, W / 2.5)))
        sigma = k_.irregularity_step
        m = int(W / step * 2.0) + 8
        gaps = clamp(step * np.exp(sigma * rng.standard_normal(m) - 0.5 * sigma * sigma), _GAP_MIN, 2.2 * step)
        pos = np.cumsum(gaps) - gaps[0] * rng.random() * 0.8 + 0.6 * mm
        leading = pos[pos < W - 0.9 * mm] - W / 2
    tufts = None
    if not palette_knife and k_.tufts > 0:
        leading, *tufts = _tufts(k_, rng, W, step, mm)
    borders = np.concatenate([[-W / 2], leading, [W / 2]])
    with_.center = 0.5 * (borders[1:] + borders[:-1])
    with_.halfwidth = 0.5 * (borders[1:] - borders[:-1])
    nr = len(with_.center)
    with_.nr = nr
    # --- the strands: neighbouring ridges by 3–7
    width_strands = max(5.0 * mm, W * (0.30 - 0.12 * k_.clumps))
    strand = np.zeros(nr, dtype=np.intp)
    i, number = 0, 0
    while i < nr and tufts is None:
        k = max(1, int(round(width_strands / step * np.exp(0.35 * rng.standard_normal()))))
        strand[i:i + k] = number
        i += k
        number += 1
    ns = number
    with_.exists = None
    if tufts is not None:                                         # K-14b: a tuft — a strand; in a gap there is no hair
        strand, ns, with_.exists = tufts[1], int(tufts[1][-1]) + 1, 1.0 - tufts[0]
    with_.ns, with_.strand = ns, strand
    weight = with_.halfwidth
    with_.axis_strands = np.bincount(strand, weights=with_.center * weight, minlength=ns) / np.bincount(strand, weights=weight, minlength=ns)
    force = 0.0 if palette_knife else k_.clumps
    # the load: a strand has picked more or less, a ridge inside a strand — a little in its own way
    load_side = np.exp(0.30 * force * rng.standard_normal(ns))[strand] * np.exp(0.14 * rng.standard_normal(nr))
    rad = np.abs(with_.center) / (W / 2)
    if not palette_knife:
        load_side *= 1.0 - 0.35 * rad ** 6                         # towards the edges the brush carries less: there is no outline
    if k_.shape == 'round_':
        load_side *= 0.55 + 0.45 * np.sqrt(clamp(1.0 - rad * rad, 0.0, 1.0))
    with_.load_side = load_side / np.average(load_side, weights=with_.halfwidth)
    with_.supply = np.exp(0.40 * force * rng.standard_normal(ns))[strand] * np.exp(0.25 * rng.standard_normal(nr))
    # the length: a short strand touches later and tears off sooner; inside a strand — a small scatter
    shortness = (rng.random(ns) ** 1.2)[strand] * (0.25 + 0.75 * force) + 0.14 * rng.random(nr) ** 1.5
    with_.threshold = k_.spread_lengths * shortness
    with_.dist = rad
    # the lag of a strand along the course: the brush is not a ruler, the strands stand anyhow
    otst_pr = (rng.standard_normal(ns) * (0.07 + 0.22 * force) * W)[strand]
    with_.lag_gr = rng.standard_normal(nr)                       # the place of a ridge along the course inside a strand, in shares of the scatter
    lag = otst_pr + (0.6 * mm + 0.02 * W) * with_.lag_gr
    with_.lag = lag - 0.08 * W
    with_.sticks = (0.08 + 0.32 * rng.random(ns)) * force         # how much a strand gathers to its axis under a weak pressure
    if palette_knife:
        with_.threshold = np.zeros(nr)
        with_.lag = np.zeros(nr)
        with_.lag_gr = np.zeros(nr)
        with_.supply = np.exp(0.10 * rng.standard_normal(nr))
    # the tone: under-mixed paint — a strand and a ridge have their own shift of lightness and a little of colour
    # p. 12: the bands of under-mixing on the palette are wider than a narrow brush — the bristle in the ferrule (`point` < 1)
    # at 16 px already picks paint of one tone, and its two or three strands diverge more weakly (the cube of the width: at
    # 12 px — 0.42 of the previous). Otherwise every pass of a short series was divided into a dark and a light half, and a
    # series in one paint read as a palisade. Wider than 16 px and the point — as it was
    t_ = k_.spread_tone * (1.0 - (1.0 - k_.point) * (1.0 - min(k_.width / 16.0, 1.0) ** 3))
    lightness = 0.09 * rng.standard_normal(ns)[strand] + 0.085 * rng.standard_normal(nr)
    tint = 0.028 * rng.standard_normal((ns, 3))[strand] + 0.020 * rng.standard_normal((nr, 3))
    with_.tone = np.exp(t_ * (lightness[:, None] + tint))
    # 11a: the mean of the tone over the brush (the weight — how much a ridge carries). At a brush of 5–7 ridges it wanders from
    # pass to pass by 7 % (σ), up to 17 %, red of itself: the pass comes out lighter and more ginger than both the paint and
    # the underlayer. `brush_tone=0` — the under-mixing only divides the picked paint between the ridges, the mean over the
    # brush — the paint itself; 1 (the default) — as it was, bit for bit
    if k_.tone_brushes != 1.0:
        with_.tone = with_.tone / np.average(with_.tone, axis=0, weights=with_.load_side * with_.halfwidth)[None, :] ** (1.0 - k_.tone_brushes)
    # --- the sampling of the profile across the brush
    nm = max(3, int(round(W / _ACROSS)))
    u = (np.arange(nm) + 0.5) * (W / nm) - W / 2
    ridge_center = clamp(np.searchsorted(leading, u), 0, nr - 1)
    with_.nm, with_.u, with_.ridge_center = nm, u, ridge_center
    with_.x = clamp(np.abs(u - with_.center[ridge_center]) / with_.halfwidth[ridge_center], 0.0, 1.0)
    with_.led = None                                              # there are no grooves: a palette knife or a brush of one ridge
    if palette_knife or len(leading) == 0:
        with_.profile = np.ones(nm)
        with_.removal = np.ones(nm)
    else:
        # under the tip of a lead — a groove: the bottom the lower the harder it presses
        near = clamp(np.searchsorted(leading, u), 1, len(leading) - 1) if len(leading) > 1 else np.zeros(nm, np.intp)
        if len(leading) > 1:
            left = leading[near - 1]
            right = leading[near]
            j = np.where(np.abs(u - left) < np.abs(u - right), near - 1, near)
        else:
            j = near
        d = np.abs(u - leading[j])
        presses = np.exp(0.6 * k_.spread_stiffness * rng.standard_normal(len(leading)))
        if tufts is not None:                                     # K-14b: a tuft is harder or softer than its neighbour whole — its hairs press together
            presses = presses * np.exp(0.5 * k_.spread_stiffness * rng.standard_normal(ns))[strand[:len(leading)]]
        depth = (0.80 + 0.20 * k_.viscosity) / (1.0 + 0.06 * (max(int(k_.rows), 1) - 1))
        bottom = clamp(1.0 - depth * presses, 0.06, 0.9)[j]
        half_groove = _HALF_GROOVE + 0.35 * mm * rng.random(len(leading))
        t = clamp(d / half_groove[j], 0.0, 1.0)
        with_.profile = bottom + (1.0 - bottom) * t * t * (3.0 - 2.0 * t)
        with_.removal = 1.35 - 0.7 * t                               # the tip takes the wet paint off more strongly than the sides
        # towards the very edge of the brush the film comes off to nothing: the outermost ridge must not outline the pass
        with_.edge_prof = 0.45 + 0.55 * clamp((W / 2 - np.abs(u)) / (1.3 * mm), 0.0, 1.0)
        with_.profile = with_.profile * with_.edge_prof
        # for the living groove (p. 4, `groove.py`): whose hair is at a place, how far, the bottom and the half-width of its groove
        with_.led, with_.d_led, with_.halfb, with_.presses = j, d, half_groove, presses
        with_.dno_v = clamp(1.0 - depth * presses, 0.06, 0.9)
    return with_


def _window_along(sc, a, b, rim=1.5):
    """A smooth window 0..1 along the path: from a to b, with the edges over `rim` px."""
    l = clamp((sc - a) / rim + 0.5, 0.0, 1.0)
    r = clamp((b - sc) / rim + 0.5, 0.0, 1.0)
    return l * l * (3.0 - 2.0 * l) * r * r * (3.0 - 2.0 * r)


def _edge_ridge(with_, sc, rng, W, longer=1.0, more_often=1.0, narrow_band=False):
    """A living side (version 3, p. 2g). The outermost strands of the brush are rarer and poorer in paint: the track of the
    outermost ridge tears, the edge retreats inwards by its width (1–3 px) and comes back; sometimes the neighbouring one
    comes off with it. At the entry the brush is full — the first third of the width of the pass the edge holds. The answer
    (Nc, nr): 1 — the ridge lays, 0 — it does not."""
    Nc, nr = len(sc), with_.nr
    retains = np.ones((Nc, nr))
    L = float(sc[-1])
    for row in (np.arange(nr), np.arange(nr)[::-1]):
        i = 1 if 2.0 * with_.halfwidth[row[0]] < 2.0 else 0             # a ridge narrower than two pixels lays no thick paint
        r1, r2 = row[i], row[i + 1]
        s = W * rng.uniform(0.3, 0.6)
        if narrow_band:
            s += rng.uniform(0.0, 1.2 * W)                    # at a narrow brush the sides tear not in one place
        while s < L:
            len_ = W * rng.uniform(0.12, 0.32) * longer
            if narrow_band:
                # a narrow brush in several paints (p. 2d): a strand that came off the canvas comes back no sooner than over 5–9 px
                len_ = max(len_, rng.uniform(4.0, 7.0) * min((20.0 - W) / 4.0, 1.0))
            retains[:, r1] = np.minimum(retains[:, r1], 1.0 - _window_along(sc, s, s + len_, 3.0))
            if rng.random() < 0.4:
                retains[:, r2] = np.minimum(retains[:, r2], 1.0 - _window_along(sc, s + len_ * rng.uniform(0.15, 0.4), s + len_ * rng.uniform(0.6, 0.85), 3.0))
            s += len_ + W * rng.uniform(0.3, 0.8) / more_often
    return retains


def reveals_hand(p, hand):
    """K8b: the hand opens the brush — the pressure is led by the hand ("pressure_along") and somewhere along the pass was
    below `_OPEN` (the brush touched with not the whole width). Otherwise the landing — as without the field."""
    return bool(hand) and bool(((np.maximum.accumulate(p) < _OPEN) & (p > 0.02)).any())


def _lay_on_spot(z, s, forward, drags, shorter):
    """K8b: the touch z (N, n) of a place or a ridge of the brush that are laid on the canvas by the opening under the
    pressure. The tip of a strand lags behind the brush (`forward`, (N, n), px along the course: ahead — more than zero),
    because it is dragged over the canvas; a hair that has not touched yet nobody dragged — it lies where the brush stands
    and only then lags. A hair shorter than its neighbours (`shorter`, (n,), px) a bent dragged brush brings to the canvas
    that much later as it is already dragged (`drags`, (N,)); at the first touch the brush stands straight — there all of
    them stand together. The answer — the same touch, standing that much earlier or later along the path so that the tip
    lies where the opening reached it, and still later by its own length. The lift — as it was."""
    growth = np.maximum.accumulate(z, axis=0)
    exists = growth > 0.5
    became = z.copy()
    for m in np.nonzero(exists.any(axis=0))[0]:
        i = int(np.argmax(exists[:, m]))
        d = 0.0
        for _ in range(3):                         # the tip lay at s_i: the place stood where s + forward(s) = s_i
            j = int(clamp(np.searchsorted(s, s[i] - d), 0, len(s) - 1))
            d = float(forward[j, m])
        d -= shorter[m] * float(drags[i])
        r = np.interp(s + d, s, growth[:, m])
        became[:, m] = np.where(growth[:, m] > 1e-9, r * z[:, m] / np.maximum(growth[:, m], 1e-9), r)
    return became


def _landing(with_, path, p, rng, W, rng_k=None, thick=0.0, p_hand=None, retains=None, hand=False, forward=None):
    """The landing and the lift of a flat brush lying flat (version 3, p. 2d): what part of the width touches the canvas
    while the pressure is being picked up and while it is being taken off. The brush lands with the middle of the ferrule —
    from a half to four fifths of the width, one side before the other (how — from the seed); the corners land when the
    pressure is picked up and the bristle has been dragged over `_LANDING[2..3]` of the width: it widens with the course.
    The strands land not by a ruler: every one has its own delay. An entry shorter than a fifth of the width — a strike:
    the brush lies down at once, the end face flat. On the lift the corners go first, in the same order; a torn-off brush
    (`fast`) comes off flat. While the hand holds the pressure picked up, the brush lies with the whole width. The end
    (p. 4, `rng_k`): the brush leaves the canvas with a heel — the cut of thick paint goes at an angle to the course and a
    little in an arc (`_cut`); on a slow lift a ridge holds on to the canvas in its own way, and the ends of the ridges
    stand anyhow. The answer: (N, nr) — whether a ridge touches, (N, nm) — whether a place on the brush touches;
    (None, None) — the brush lay down at once and came off at once."""
    s = path['s']
    ds = path['ds']
    i0 = int(np.argmax(p > 0.02))
    growth = np.gradient(p, ds)
    # p. 10 (`p_hand`): at a narrow brush in one paint the pressure at the landing is held by the drop (`laying._tremor`), and
    # the entry is measured by the hand — otherwise the drop read as the pressure picked up, every entry came out as a
    # 'strike', and the root of the track was cut straight
    pv = p if p_hand is None else p_hand
    rost_v = growth if p_hand is None else np.gradient(pv, ds)
    stands = np.nonzero((rost_v[i0:] * W < 0.15 * pv[i0:]) & (pv[i0:] > 0.02))[0]
    i1 = i0 + int(stands[0]) if len(stands) else len(p) - 1          # the pressure is picked up
    if path['L'] < CH_._SHORT[0] * W and not path['on_spot']:
        # N-2: a short pass (`path._short`) — the hand sets the brush down and `'stop'` presses it further to the end of the
        # pass: the growth of the pressure did not die down, the pressure at the very end read as picked up, the entry — in
        # half a pass, and the angle of the brush did not stand up (a track of 0.54–0.8 of the width at 5 of 30). The
        # pressure is picked up where the growth has fallen fourfold against the fastest at the entry
        faster = np.maximum.accumulate(rost_v[i0:])
        knee = np.nonzero((rost_v[i0:] < 0.25 * faster) & (pv[i0:] > 0.02) & (np.arange(len(p) - i0) > 0))[0]
        if len(knee):
            i1 = min(i1, i0 + int(knee[0]))
    # the length of the entry: the path over which the hand picked up 85 % of the pressure (further the pressure of the body only breathes)
    entry = float(s[int(np.argmax(pv >= 0.85 * pv[i1]))]) - (0.0 if p_hand is None else float(s[i0]))
    soft, sharp = max(0.26 * W, 3.8), max(0.15 * W, 2.8)
    strike = float(clamp((soft - entry) / (soft - sharp), 0.0, 1.0))
    strike = strike * strike * (3.0 - 2.0 * strike)
    w0 = rng.uniform(_LANDING[0], _LANDING[1])
    heel_angle = rng.uniform(-1.0, 1.0) * _LANDING[4]
    c0 = clamp(np.array([w0 + heel_angle, w0 - heel_angle]), 0.2, 1.0)        # the share of the half-width that stood at once: on the left and on the right
    stroke_t = W * rng.uniform(_LANDING[2], _LANDING[3])
    delay = _LANDING[5] * rng.random(with_.ns)[with_.strand] + _LANDING[6] * rng.random(with_.nr)
    reveals = reveals_hand(p, hand)
    if reveals:
        # K8b: the brush is opened by the pressure — the opening reaches a place from the middle to the edge, one for the whole
        # ferrule; neither a strand nor a ridge waits beyond it for its turn by the pressure (a delay by the pressure let the
        # outermost strand before the inner one, and it stood later as a bar over its whole width). The hairs are shorter or
        # longer than their neighbours, and the edge of a strand comes in with teeth, — that is along the path
        # (`_lay_on_spot`, `_OPEN_SCATTER`)
        delay = np.zeros(with_.nr)
    g = np.ones(len(p))
    heel = np.ones(len(p))
    if strike < 1.0:
        # (p. 10: a brush landed as a drop is picked against the pressure of the drop and not of the hand — the spot of the return is not a needle)
        t = np.where(np.arange(len(p)) <= i1, p / max(float(p[i1] if p_hand is None else min(p[i1], p[i0:i1 + 1].min())), 1e-6), 1.0)
        pick = clamp((t - 0.1) / 0.85, 0.0, 1.0)
        softly = np.minimum(pick, clamp((s - s[i0]) / stroke_t, 0.0, 1.0))
        g = strike + (1.0 - strike) * softly
        # the very first touch — a spot at the middle: it spreads to its share of the width while the first half of the pressure
        # is being picked up (the front of the track is round and not cut off)
        z = clamp((t - 0.1) / _LANDING[9], 0.0, 1.0)
        heel = strike + (1.0 - strike) * (_LANDING[8] + (1.0 - _LANDING[8]) * z * (2.0 - z))
        if p_hand is not None:
            # p. 10: a narrow brush — with a sharp point: landed as a drop, it touches with the point first, and the spot spreads to
            # its share of the width while the brush has been dragged over a third or a half of the width (by the pressure of
            # the drop it stood at once: at a brush landed with one side over the whole half-width the root of the track of
            # 12 px came out as a straight cut, as a bar)
            z = clamp((s - s[i0]) / (W * (0.3 + 0.2 * abs(heel_angle) / _LANDING[4])), 0.0, 1.0)
            heel = strike + (1.0 - strike) * (0.35 + 0.65 * z * (2.0 - z))     # the point in the drop — a spot of a third of its share of the width, not a needle
    if hand:
        # K8.1: the pressure is led by the hand ("pressure_along") — the width of the touch grows with the pressure itself and
        # not with the share of what is picked up: a weakly set brush touches with the middle of the ferrule and opens while
        # it is pressed, into a share of the width by the share of the pressure from `_OPEN`, up to the whole width; once
        # opened, it does not narrow along the pass (the lift below takes it off). A strike with a weak hand — narrow too
        t_r = np.maximum.accumulate(p) / _OPEN
        g = np.minimum(g, clamp(t_r, 0.0, 1.0))
        heel = np.minimum(heel, clamp(t_r, _LANDING[8], 1.0))
    share = p / np.maximum(np.maximum.accumulate(p), 1e-6)
    # a torn-off brush (the pressure has gone faster than over a third of the width of the pass) comes off flat: the corners have not time to go first
    falloff = np.maximum(-growth, 0.0) * W / np.maximum(np.maximum.accumulate(p), 1e-6)
    breakthrough = clamp((falloff - _LANDING[10]) / (_LANDING[11] - _LANDING[10]), 0.0, 1.0)
    naib = 0.0
    for i in range(len(p)):
        naib = max(naib, breakthrough[i]) if share[i] < 0.97 else breakthrough[i]
        breakthrough[i] = naib
    g = np.minimum(g, np.maximum(clamp((share - 0.12) / 0.78, 0.0, 1.0), breakthrough))
    srez_g = srez_m = None
    randomly = np.zeros(with_.nr)
    if rng_k is not None:
        srez_g, srez_m = _cut(with_, s, p, rng_k, W, thick, heel_angle)
        # a ridge full of paint sticks to the canvas longer than its neighbour; a poor one goes sooner — not as a stair from the corner to the middle
        randomly = _CUT[4] * (rng_k.random(with_.ns)[with_.strand] - 0.5 + 0.8 * (rng_k.random(with_.nr) - 0.5))
    if g.min() >= 1.0 and heel.min() >= 1.0:
        return srez_g, srez_m
    leaves = (np.arange(len(p)) > int(np.argmax(p))) & (share < 0.97)        # the hand takes the pressure off

    def touches_flag(spot, side, rear, shift):
        g_m = clamp((g[:, None] - rear[None, :]) / (1.0 - rear[None, :]), 0.0, 1.0)
        # the corners land last: the edge of the touch goes towards the edge of the brush first slowly, at the end quickly
        # (K8b: a brush that the hand opens opens into a share of the width by the share of the pressure — the edge of the
        # touch goes towards the edge of the brush evenly, without a jerk at the end: a jerk laid the outermost strand at once)
        g_m = g_m if reveals else g_m ** _LANDING[7]
        until = with_.half_width * (c0[side][None, :] * heel[:, None] + (1.0 - c0[side][None, :]) * g_m) + 1.0 * g_m
        to_open = until
        until = until + with_.half_width * shift[None, :] * (leaves * (1.0 - breakthrough) * (1.0 - g))[:, None]
        if reveals:
            # K8b: a brush not pressed down to the whole width comes off anyhow on the lift, but it does not lie wider than it was
            # opened (otherwise the unpressed edge stood as a bar when the hand was already taken off)
            until = np.minimum(until, np.maximum.accumulate(to_open, axis=0))
        z = clamp((until - spot[None, :]) / 0.8 + 0.5, 0.0, 1.0)
        return z * z * (3.0 - 2.0 * z)

    along_ridges = touches_flag(np.maximum(np.abs(with_.center) - with_.halfwidth, 0.0), (with_.center > 0).astype(np.intp), delay, randomly)
    if retains is not None:
        # p. 18v (`laying._holds`): the hand comes off the brush along the pass — the corners do not go first on the laying, the
        # brush lies with the whole width to the end of the pressure; the transfer of the paint (by ridges) — as it was
        # K8b: a brush that is opened by the pressure lies with the width to which it was opened and not the whole one: the
        # unpressed edges do not lie at once when the hand lets it go (they stood as a bar on the lift later than the
        # neighbouring strand)
        g = g + ((np.maximum.accumulate(g) if reveals else 1.0) - g) * retains * leaves
    along_spots = touches_flag(np.abs(with_.u), (with_.u > 0).astype(np.intp), delay[with_.ridge_center], randomly[with_.ridge_center])
    if reveals and forward is not None:
        # K8b: the hairs of the ferrule are not of one length: a ridge has its own, a hair in it — one more (its own stream, from the seed)
        rng_v = np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0])
        koroche_g = _OPEN_SCATTER[0] * W * rng_v.random(with_.nr)
        koroche_m = koroche_g[with_.ridge_center] + _OPEN_SCATTER[1] * W * rng_v.random(with_.nm) ** 2
        vd, drags = forward
        along_ridges = _lay_on_spot(along_ridges, s, vd, drags, koroche_g)
        along_spots = _lay_on_spot(along_spots, s, vd[:, with_.ridge_center], drags, koroche_m)
    if srez_g is not None:
        along_ridges, along_spots = along_ridges * srez_g, along_spots * srez_m
    return along_ridges, along_spots


def _cut(with_, s, p, rng, W, thick, heel_angle):
    """The cut of the end of a strike (version 3, p. 4). The brush leaves the canvas not evenly: one side tears off before
    the other (more often the one that landed later — the hand keeps the same heel), the middle of the ferrule lags or
    leads. The end of the track of a thick brush — a line at an angle to the course and a little in an arc, its own at
    every strike, and not a cross cut in the shape of a D. Thin paint does not hold the ferrule — its end is the previous
    one. The answer: (N, nr) and (N, nm) — whether a ridge and a place still lie; (None, None) — no cut is needed."""
    if thick <= 0.0:
        return None, None
    exists = np.nonzero(p > 0.02)[0]
    if not len(exists):                                          # R-1: the hand pressed nowhere above 0.02 — the brush did not land, there is nothing to cut (there was: an IndexError, the pass fell without words)
        return None, None
    s_k = float(s[exists[-1]])                                   # where the brush left the canvas
    stroke_t = s_k - float(s[exists[0]])
    side = -np.sign(heel_angle) if rng.random() < 0.7 else np.sign(heel_angle)     # the side that landed later goes sooner
    bevel = min(W * rng.uniform(_CUT[0], _CUT[1]), _CUT[3] * stroke_t) * thick * (side if side != 0 else 1.0)
    arc = min(W * rng.uniform(-_CUT[2], _CUT[2]), _CUT[3] * stroke_t) * thick

    after = np.arange(len(p)) >= int(np.argmax(p))
    half = np.nonzero(after & (p <= 0.5 * float(p.max())))[0]
    convergence = _CUT[5] * (s_k - float(s[half[0]])) if len(half) else 0.0
    t_ = np.array([-1.0, 0.0, 1.0])
    naib = (np.abs(bevel) * 0.5 * (1.0 + np.sign(bevel) * t_) + arc * (1.0 - t_ * t_))
    naib = float(naib.max() - naib.min())

    def lies(u):
        t = u / with_.half_width                                  # -1..1 across the brush
        earlier = np.abs(bevel) * 0.5 * (1.0 + np.sign(bevel) * t) + arc * (1.0 - t * t)
        earlier = earlier - earlier.min()                        # the brush lies furthest of all to the end of the pass
        # 4b: the bevel is counted from the place where the hand took off half the pressure and not from the last point of the
        # path: otherwise it hid in the coming off of the pressure, and the end read as the previous end face. The side
        # that lies to the end is not touched
        earlier = earlier + convergence * earlier / max(float(naib), 1e-6)
        z = clamp(s_k - earlier[None, :] - s[:, None] + 1.5, 0.0, 1.0)     # where the brush lies to the end the cut touches nothing
        return z * z * (3.0 - 2.0 * z)

    return lies(with_.center), lies(with_.u)
