"""K8.4: the removal of wet paint along a pass — the rag and the scraper; K-14a: the stylus (in the journal — a row with the
field "tool").

The rag — a clump of cloth: pressed, it touches the film with the tops of the threads and of the folds, and the hollows
between them do not reach the paint. A thread and a fold are dragged together with the clump, so each leaves a band along the
pass: where the touch was more often over a trip, more paint is taken off. The wet is soaked up by the cloth until the cloth
is saturated: towards the end of a long pass it takes off weaker. The pigment that has entered the ground is not taken by the
cloth — a thin tone stays in its place.

The scraper — a hard edge across the pass: where it has gone, the wet paint is taken off to the ground. What is taken piles
up in a bank before the edge; the bank is squeezed out past its ends — a roll of paint lies at the edges of the track, on the
lift-off the rest of the bank stays as a clot. A dry and a set layer are touched by neither: only the wet share of the film is
taken off, the unset one.

The stylus (K-14a) — the round hard end of a brush handle: a hemisphere of the diameter `width`. It does not take the paint
off but pushes it apart: all the wet that is above its surface goes from under it to the sides and lies in rolls at the sides
of the groove (the volume on the canvas is the same). The section of the groove — the arc of the end: at the hard it arrives
as one line in the middle, towards the sides the film is thicker. The hard — the ground with its grain, dry and set paint —
does not let it through: the end goes over the tops of the hard, in the pits under it the paint stays. The pressure — the
gap: under a weak hand a film remains between the end and the hard (a groove in the paint), under a strong one the end sits
down on the hard."""
import numpy as np

from .fast import clamp

from .paint import to_ks, from_ks
from .grain import Grain
from .strands import _noise
from .numbers import _TAU, _REMOVAL, _SCRAPER, _SHADOW

# K-14a — the numbers of the stylus (`stylus`). They lie here and not in `numbers.py`: they do not touch a pass of a
# brush, and `numbers.py` enters the hash of the physics of the calibration tables (`calibration._PHYSICS`) — a new row there
# would make the tables foreign without a reason
_STYLUS = (0.8, 0.1, 0.03, 0.6, 0.02, 0.01)   # the pressure from which the end sits down on the hard (the film under it tears); the gap between the end and the hard, h, at

TOOLS = ('rag', 'scraper', 'stylus')


def _step(points, step=1.0):
    """The points (x, y, pressure, …) -> a path through `step` px: (x, y, pressure), the pressure straight between the points."""
    t_ = np.asarray(points, dtype=np.float64)
    if t_.ndim != 2 or t_.shape[1] < 3:
        raise ValueError('removal: the points — (x, y, pressure, …)')
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(t_[:, :2], axis=0).T))])
    if s[-1] <= 0:
        return t_[:1, :3].copy(), np.array([[1.0, 0.0]])
    n = max(2, int(np.ceil(s[-1] / step)) + 1)
    u = np.linspace(0.0, s[-1], n)
    xy = np.column_stack([np.interp(u, s, t_[:, 0]), np.interp(u, s, t_[:, 1]), np.interp(u, s, clamp(t_[:, 2], 0.0, 1.0))])
    d = np.gradient(xy[:, :2], axis=0)
    d /= np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
    return xy, d


def _wet_film(with_, where, remaining):
    """How much of the film of a layer may be taken off (h): the wet share, not set, above `remaining` — the pigment that
    has entered the ground (the cloth does not take it, the edge of the scraper over the ground leaves less of it)."""
    h = with_.thickness[where]
    # an oil film is taken off wholly while the wetness is not below `_REMOVAL[6]`; a drying one — by its own wet share
    return np.maximum(h * clamp(with_.wetness[where] / _REMOVAL[6], 0.0, 1.0) * (1.0 - clamp(with_.grip[where], 0.0, 1.0)) - remaining, 0.0)


def _remove(with_, where, remove):
    """To take the thickness `take` (h) of wet paint out of a layer: the film is thinner, the coverage — by the remaining thickness."""
    h = with_.thickness[where]
    h2 = np.maximum(h - remove, 0.0)
    was = 1.0 - np.exp(-h / _TAU)
    became = 1.0 - np.exp(-h2 / _TAU)
    with_.coverage[where] = with_.coverage[where] * clamp(became / np.maximum(was, 1e-9), 0.0, 1.0) ** 0.7
    wet_amount = np.maximum(h * with_.wetness[where] - remove, 0.0)
    with_.wetness[where] = np.where(h2 > 1e-9, clamp(wet_amount / np.maximum(h2, 1e-9), 0.0, 1.0), 0.0)
    with_.thickness[where] = h2


def _put(with_, where, dh, ks):
    """To put the thickness dh (h) of wet paint of the colour ks (K/S) into a layer: a mixture with what lies by the thickness."""
    h = with_.thickness[where]
    h2 = h + dh
    share = dh / np.maximum(h2, 1e-9)
    was = to_ks(with_.color[where].astype(np.float64))
    color = np.where((with_.coverage[where] > 1e-4)[..., None], from_ks(was * (1.0 - share[..., None]) + ks * share[..., None]),
                    from_ks(np.broadcast_to(ks, was.shape)))
    with_.color[where] = np.where((dh > 0)[..., None], color, with_.color[where])
    with_.coverage[where] = np.maximum(with_.coverage[where], 1.0 - np.exp(-h2 / _TAU))
    with_.wetness[where] = np.where(h2 > 1e-9, (h * with_.wetness[where] + dh) / np.maximum(h2, 1e-9), with_.wetness[where])
    with_.grip[where] = clamp(np.where(h2 > 1e-9, with_.grip[where] * h / np.maximum(h2, 1e-9), with_.grip[where]), 0.0, 1.0)
    with_.thickness[where] = h2


def _fabric(R, rng, step):
    """A clump of cloth in its frame (2R+1, 2R+1): the height of the tops of the threads and of the folds 0..1."""
    k_ = 2 * R + 1
    z_ = Grain(step, 1.0, int(rng.integers(1 << 30)))
    x0, y0 = (int(v) for v in rng.integers(0, 4096, 2))
    threads = z_.height(x0, y0, x0 + k_, y0 + k_).astype(np.float64)
    # the folds of crumpled cloth: smooth crests of 1–3 mm, their own height at every place of the clump
    folds = _noise(rng, k_, k_, max(R / 2.0, 3.0))
    folds = 0.5 * (folds + _noise(rng, k_, k_, max(R / 2.0, 3.0)).T)
    folds = (folds - folds.min()) / max(float(np.ptp(folds)), 1e-9)
    return _REMOVAL[1] * threads + (1.0 - _REMOVAL[1]) * folds


def _under_clump(t_, R2, dx, dy, d):
    """The height of the cloth under the pixels (dx, dy — px from the middle of the clump) at a clump that is dragged along
    `d`: the folds and the threads stand along the pass (cloth drawn over a canvas folds along the pull), the row of the cloth
    — across the pass. The cloth `t` (2·R2+1 with a margin of 1 px); between the knots — along a straight line."""
    along, across = dx * d[0] + dy * d[1], -dx * d[1] + dy * d[0]
    r, c = clamp(R2 + 1 + across, 0.0, 2 * R2 + 1.999), clamp(R2 + 1 + along, 0.0, 2 * R2 + 1.999)
    r0, c0 = np.floor(r).astype(np.intp), np.floor(c).astype(np.intp)
    ar, ac = r - r0, c - c0
    return (1 - ar) * ((1 - ac) * t_[r0, c0] + ac * t_[r0, c0 + 1]) + ar * ((1 - ac) * t_[r0 + 1, c0] + ac * t_[r0 + 1, c0 + 1])


def rag(canvas, points, width, seed, layers):
    """To take the wet paint off with a rag along the path `points` (x, y, pressure, …); `width` — the diameter of the clump,
    px.
    The clump is soft: pressed, it crumples, and the spot of the touch grows with the pressure (the radius — as the cube root
    of the pressure, from `_REMOVAL[9]` — the whole clump); the pressure over the spot — as a hump, at the edge of the spot the
    tops barely touch. Wet oil sticks to the cloth at a light touch too: where the top of a thread or of a fold has touched the
    film, the paint goes away; the hollows between the tops do not reach the film — every top drags a band along the pass."""
    path, dd = _step(points)
    rng = np.random.default_rng([int(seed), 811])
    R = max(2, int(round(width / 2.0)))
    R2 = int(np.ceil(1.42 * R)) + 1                      # the cloth with a margin: the clump is turned along the pass
    fabric = np.pad(_fabric(R2, rng, max(2.0, _REMOVAL[2] * canvas.px_on_mm / 8.0 if canvas.px_on_mm else _REMOVAL[2])), 1, mode='edge')
    k = np.arange(-R, R + 1, dtype=np.float64)
    # the trip of the clump through a pixel lasts ~2R steps: the take per step — a share, so that the whole trip takes `_REMOVAL[3]` in the logarithm
    # per every softness of the touch by which the top of the cloth has entered the film
    behind_step = _REMOVAL[3] / (2.0 * R)
    capacity = _REMOVAL[4] * (2 * R + 1) ** 2
    absorbed = 0.0
    for (x, y, p), d in zip(path, dd):
        if p <= 0.0:
            continue
        ix, iy = int(round(x)) - canvas.x0, int(round(y)) - canvas.y0
        # K8b: the clump is dragged along the pass — the folds and the threads of the cloth lie along the pull, and each leads
        # its own band at any angle of the pass (the cloth in the frame of the canvas was crossed obliquely by an oblique pass:
        # every pixel gathered both the tops and the hollows — a haze); the clump stands in its own share of a pixel, not on the
        # grid
        dy, dx = k[:, None] - (y - canvas.y0 - iy), k[None, :] - (x - canvas.x0 - ix)
        top = _under_clump(fabric, R2, dx, dy, d)
        r2 = (dx * dx + dy * dy) / max(R, 1) ** 2
        ya, yb, xa, xb = iy - R, iy + R + 1, ix - R, ix + R + 1
        ca, cb, da, db = max(ya, 0), min(yb, canvas.height), max(xa, 0), min(xb, canvas.width)
        if ca >= cb or da >= db:
            continue
        where = (slice(ca, cb), slice(da, db))
        frame = (slice(ca - ya, cb - ya), slice(da - xa, db - xa))
        press = np.sqrt(clamp(1.0 - r2[frame] / min(p / _REMOVAL[9], 1.0) ** (2.0 / 3.0), 0.0, 1.0))
        # K8b: the top of the cloth pressed deeper into the film presses on it stronger and takes off more; a hollow that has
        # barely touched the film — less (the touch does not saturate at the tops: at a pressed clump the whole middle touches,
        # and an even take over the whole spot gave a milky band without the bands of the cloth)
        touch = clamp((top[frame] - (1.0 - (_REMOVAL[7] + _REMOVAL[8] * p) * press)) / _REMOVAL[5], 0.0, None)
        force = behind_step * max(0.0, 1.0 - absorbed / capacity)
        if force <= 0:
            break
        share = 1.0 - np.exp(-force * touch)
        for with_ in layers:
            remove = _wet_film(with_, where, _REMOVAL[0]) * share
            if remove.any():
                absorbed += float(remove.sum())
                _remove(with_, where, remove)


def _window(canvas, x, y, d, m_):
    """A window of the canvas of radius m px at the point (x, y) of the pass d: the slices, the coordinates along and across the pass; None — outside the canvas."""
    ix, iy = int(round(x)) - canvas.x0, int(round(y)) - canvas.y0
    ca, cb, da, db = max(iy - m_, 0), min(iy + m_ + 1, canvas.height), max(ix - m_, 0), min(ix + m_ + 1, canvas.width)
    if ca >= cb or da >= db:
        return None
    Y, X = np.mgrid[ca:cb, da:db].astype(np.float64)
    dx, dy = X + canvas.x0 - x, Y + canvas.y0 - y
    return (slice(ca, cb), slice(da, db)), dx * d[0] + dy * d[1], -dx * d[1] + dy * d[0]


def _hump(t, s):
    """The section of a hump of oil of half-width s (px) along t (px from its middle): 1 - (t/s)², outside — 0."""
    return clamp(1.0 - (t / np.maximum(s, 1e-6)) ** 2, 0.0, 1.0)


def _along_neighbour(along, across, path, d, i, j, shift):
    """Dl-2b: the coordinate along the pass from the rim of the step j at the pixels of the window of the step i (`along`,
    `across` — from the rim of the step i); there is no step j (the end of the path) — `along + shift`, as on a straight one."""
    if j < 0 or j >= len(path):
        return along + shift
    dx = along * d[i, 0] - across * d[i, 1] + (path[i, 0] - path[j, 0])
    dy = along * d[i, 1] + across * d[i, 0] + (path[i, 1] - path[j, 1])
    return dx * d[j, 0] + dy * d[j, 1]


def _from_path(along, across, path, d, i, j):
    """Dl-2v: the distance from the pixels of the window of the step i to the path of the middle of the rim at half a step
    from the step i to the step j (a segment from the point of the step i to the middle between i and j). A pixel that the rim
    passes on this half lies, at the moment of the passage, on it at this distance from its middle (± a quarter of a step) —
    further than the half-width the rim does not reach it, however it turns. None — there is no step j (the end of the
    path)."""
    if j < 0 or j >= len(path):
        return None
    ex, ey = 0.5 * (path[j, 0] - path[i, 0]), 0.5 * (path[j, 1] - path[i, 1])
    qx = along * d[i, 0] - across * d[i, 1]
    qy = along * d[i, 1] + across * d[i, 0]
    t = clamp((qx * ex + qy * ey) / max(ex * ex + ey * ey, 1e-18), 0.0, 1.0)
    return np.hypot(qx - t * ex, qy - t * ey)


def _share_across(from_path, W2):
    """Dl-2v: the share of a pixel that the rim of half-width W2 reaches from the path of its middle — `from_path` px from the
    centre of the pixel to the path (`_from_path`). A pixel — a square of 1 px: the half nearer the path is 0,5 px closer than
    the centre, and the path is taken over the whole half of a step, though at the moment of the passage of the pixel the
    middle of the rim is at one point of it, — that is why the share is 0,5 px wider than `across_share` in `scraper`: on a
    straight and on an arc not less than it (the border — the same share under the rim of the step), on a turn it cuts only
    the pixels further than the half-width. None — 1 (the end of the path)."""
    return 1.0 if from_path is None else clamp(W2 + 1.0 - from_path, 0.0, 1.0)


def _overlap(but_, b_):
    """The overlap of the band [a, b] (b ≥ a, px from the middle of the pixel along the pass) with the pixel [−0,5; 0,5]."""
    return clamp(np.minimum(b_, 0.5) - np.maximum(but_, -0.5), 0.0, 1.0)


def _turnaround(path, d):
    """Dl-2g: the direction of the pass at the step of an exact turnaround. Where the path returns over itself exactly
    backwards (180°) and the vertex has fallen on a step of the path, the mean difference of the neighbouring points
    (`_step`) — zero: there is no direction, at all the pixels of the window of the step `along` and `across` — zero, and the
    step took off the whole window (a frame up to ~29 px around the track), and what was taken went into a bank that had
    nowhere to lie (the paint disappeared). The rim is held across the pass: at a turn by an angle a little more or a little
    less than 180° at the vertex it stands along the path — turned by a quarter of a turn. At exactly 180° the same limit is
    taken — the direction of the step across the coming pass, (dy, −dx): as at a turn by 180,01°. Zero — the mean difference
    is less than a millionth of a step; where it is more, the direction is the same, bit for bit."""
    if len(path) < 3:
        return d
    g_ = np.gradient(path[:, :2], axis=0)
    step = float(np.hypot(*np.diff(path[:, :2], axis=0).T).mean())
    zero = np.nonzero(np.hypot(g_[:, 0], g_[:, 1]) < 1e-6 * step)[0]
    zero = zero[(zero > 0) & (zero < len(path) - 1)]
    if not len(zero):
        return d
    d = d.copy()
    came = path[zero, :2] - path[zero - 1, :2]
    came /= np.maximum(np.hypot(came[:, 0], came[:, 1]), 1e-12)[:, None]
    d[zero] = np.column_stack([came[:, 1], -came[:, 0]])
    return d


def scraper(canvas, points, width, seed, layers):
    """To take the wet paint off with a scraper along the path `points`: an edge of the width `width` px across the pass.

    What is taken piles up in a bank before the edge where it has been taken: the bank — by sections at the places of the edge
    (1 px), each with its own volume and its own paints. The bank spreads along the edge from the high to the low and slides
    towards one end (the edge is not held evenly). Oil is a paste with a yield point: at the end of the edge the bank flows out
    only when its section is above the yield point, — a bank that has taken off little is not squeezed out at all; drying oil
    (a bank drier than the point of the jelly) does not flow at all. What is squeezed out lies as a roll with a hump of the
    steepness the oil holds: the half-width — from the volume of the portion (more — wider and higher), the paints — in bands
    by the places of the bank they came from: the extreme one at the end lies further. On the lift-off the bank stays as a
    clot: every place — a cap by its own volume.

    Dl-2: the rim takes off by the coverage of a pixel by the pass — how much of the area of the pixel the rim has gone over
    per trip (per step — a band of a step of the path across the pass, at the edges of the rim — the share of the pixel under
    it), and not by the product of the shares of the steps: a pixel gone over wholly is taken off to the ground, wherever the
    pass lies relative to the grid of px (a pass not on a whole px and an oblique one left a film: the shares of the steps do
    not converge to zero). Taken off by the end of the trip — the share of the coverage multiplied by the press of the rim.
    A trip — the steps in a row while the rim touches the pixel: having come back to it later, the rim takes off anew.
    Dl-2b: the band of a step at the place of the pixel — from the middle line of the rims of the steps i−1, i to the middle
    line of i, i+1 (at the neighbour the border is the same), and not a band of a step of the path at the middle of the rim:
    on an arc and at the vertex of a polyline the outer edge of the rim goes over more than a step of the path per step — the
    bands close without gaps, the whole rim takes off to the ground.
    Dl-2v: the middle line is a straight line, and the rim is a segment: half of the band of a step takes off a pixel only
    within the half-width of the rim from the path of its middle on this half of the step — on a sharp turn and on a pass
    back and forth the rim does not take off ahead of the vertex, where it was not; the track ends at the vertex by a
    rounding to the half-width of the rim.
    Dl-2g: at the step of an exact turnaround (back and forth exactly by 180°) the direction of the pass — across the coming
    one (`_turnaround`): without it the step took off the whole window and lost what was taken. The journal of the physics of
    Dl-2 (`canvas._turnaround_previous`, set by the replay) counts this step by the former count, bit for bit.
    The journal of the former physics (`canvas._scraper_previous`, set by the replay) — by the former count, bit for bit."""
    path, d = _step(points, 0.5)
    along_coverage = not getattr(canvas, '_scraper_previous', False)
    if along_coverage and not getattr(canvas, '_scraper_turnaround_previous', False):
        d = _turnaround(path, d)
    rng = np.random.default_rng([int(seed), 812])
    W2 = width / 2.0
    nb = max(2, int(np.ceil(width)))
    shb = width / nb                                         # the width of a place of the bank along the edge, px
    heel_angle = float(clamp(_SCRAPER[0] * rng.standard_normal(), -0.45, 0.45))
    κ, limit, spread, flow, gel = _SCRAPER[2], _SCRAPER[3] * shb, _SCRAPER[4], _SCRAPER[5], _SCRAPER[7]
    s_max = max(1.0, _SCRAPER[6] * width)
    L = len(layers)
    ridge = np.zeros((L, nb))                                  # the volume of the bank by the layers and the places of the edge, h·px²
    ridge_ks = np.zeros((L, nb, 24))                           # K/S · the volume
    val_vl = np.zeros(nb)                                    # the wetness · the volume (all the layers)
    m_ = int(np.ceil(W2 + 2.0 * s_max + 2.0))
    if along_coverage:
        # the coverage of the pixels by the trip — in the frame of the pass; the step of the path (`_step` — not longer than 0,5 px), at a point — 1 px
        h = float(np.hypot(*np.diff(path[:, :2], axis=0).T).mean()) if len(path) > 1 else 0.0
        h = h if h > 1e-9 else 1.0
        ra, rb = int(np.floor(path[:, 1].min())) - canvas.y0 - m_, int(np.ceil(path[:, 1].max())) - canvas.y0 + m_ + 1
        rv, rg = int(np.floor(path[:, 0].min())) - canvas.x0 - m_, int(np.ceil(path[:, 0].max())) - canvas.x0 + m_ + 1
        ra, rv = max(ra, 0), max(rv, 0)
        rb, rg = max(min(rb, canvas.height), ra), max(min(rg, canvas.width), rv)
        covered = np.zeros((rb - ra, rg - rv))
        last = np.full((rb - ra, rg - rv), -(1 << 30), dtype=np.int64)
    for i, (x, y, p) in enumerate(path):
        if p <= 0.02:
            continue
        resp_ = _window(canvas, x, y, d[i], m_)
        if resp_ is None:
            continue
        where, along, across = resp_
        step_along = clamp(1.0 - np.abs(along) / 0.75, 0.0, 1.0)
        across_share = clamp(W2 + 0.5 - np.abs(across), 0.0, 1.0)
        press = min(p / 0.3, 1.0)
        if along_coverage:
            # per step the rim goes over a band of the pixel: the share of the pixel under it — the overlap of the band with the pixel along the pass,
            # across — the share under the rim at its ends; per trip the shares add up into the coverage
            # (an even pass — exactly 1). Taken off by the step — the press · the coverage of what lay at the start of the trip: the share of the
            # remaining wet that this step takes off — 1 − (1 − press·c₂)/(1 − press·c₁)
            lg = (slice(where[0].start - ra, where[0].stop - ra), slice(where[1].start - rv, where[1].stop - rv))
            # Dl-2b: the band of a step — between the middles of the rim at the steps i−1, i and i, i+1 at the place of the pixel itself: the border
            # with the neighbouring step — the middle line (a_i + a_j)/2 = 0 (a_j — along from the rim of the step j), at the neighbour the same; the bands
            # close without gaps both on an arc and at the vertex of a polyline (the outer edge goes over more than h per step). On a straight —
            # a band of h, as it was
            until = _along_neighbour(along, across, path, d, i, i - 1, h)
            after = _along_neighbour(along, across, path, d, i, i + 1, -h)
            g1, g2 = -0.5 * (until + along), -0.5 * (along + after)   # the borders of the band from the middle of the pixel
            # Dl-2v: the middle line — the line of the rim in the middle between the steps, and the rim itself — a segment of the width W, not a straight one:
            # the band of a step — two halves, from the rim of the step to the middle line with each neighbour, and a half takes off the pixel
            # only within the half-width of the path of the middle of the rim on this half of the step (`_from_path`). On a sharp
            # turn the middle line goes past the vertex, but a pixel ahead of the vertex is far from the path — the rim did not
            # touch it. The share across — the lesser of the share under the rim of the step and under the rim on the half, not their product:
            # on a straight it is the same share under the rim
            lev, is_right = np.minimum(g1, g2), np.maximum(g1, g2)
            gk = clamp(-along, lev, is_right)                        # the rim of the step (the turned-over band — outside it)
            to_share = _share_across(_from_path(along, across, path, d, i, i - 1), W2)
            after_share = _share_across(_from_path(along, across, path, d, i, i + 1), W2)
            straight = g1 <= g2
            outside = (-along < lev) | (-along > is_right)
            both_sides = np.minimum(to_share, after_share)
            dolya_lev = np.where(outside, both_sides, np.where(straight, to_share, after_share))
            share_right = np.where(outside, both_sides, np.where(straight, after_share, to_share))
            dc = _overlap(lev, gk) * np.minimum(dolya_lev, across_share) + _overlap(gk, is_right) * np.minimum(share_right, across_share)
            exists = dc > 0
            c1 = np.where(i - last[lg] > 2, 0.0, covered[lg])        # the rim has gone and come back — a new trip
            c2 = np.minimum(c1 + dc, 1.0)
            rim = np.where(exists, clamp(1.0 - (1.0 - press * c2) / np.maximum(1.0 - press * c1, 1e-12), 0.0, 1.0), 0.0)
            covered[lg] = np.where(exists, c2, c1)
            last[lg] = np.where(exists, i, last[lg])
        else:
            # the former (before Dl-2): the rim — a band of a step of the path, across — up to the ends with a soft edge of 1 px; per step
            # it takes off the share of what lies
            rim = step_along * across_share * press
            exists = rim > 0
        spot = clamp(((across + W2) / shb).astype(np.int64), 0, nb - 1)
        for k, with_ in enumerate(layers):
            remove = _wet_film(with_, where, _SCRAPER[1]) * rim
            if not remove.any():
                continue
            ks = to_ks(with_.color[where][exists].astype(np.float64)) * remove[exists][:, None]
            ridge[k] += np.bincount(spot[exists], remove[exists], nb)
            val_vl[:] += np.bincount(spot[exists], (remove * with_.wetness[where])[exists], nb)
            for q in range(24):
                ridge_ks[k, :, q] += np.bincount(spot[exists], ks[:, q], nb)
            _remove(with_, where, remove)
        T = ridge.sum(0)
        if T.max() <= 0:
            continue
        # the bank spreads along the edge from the high section to the low and slides by the heel; it is carried by what lies in the place
        stream = spread * (T[:-1] - T[1:]) + heel_angle * np.where(heel_angle > 0, T[:-1], T[1:])     # from the place j to j+1 (minus — back)
        stream = clamp(stream, -0.45 * T[1:], 0.45 * T[:-1])
        from_left = clamp(stream, 0, None) / np.maximum(T[:-1], 1e-12)
        from_right = clamp(-stream, 0, None) / np.maximum(T[1:], 1e-12)
        for m0 in (ridge, ridge_ks, val_vl[None]):
            but_ = m0[:, :-1] * (from_left[:, None] if m0.ndim == 3 else from_left)
            b_ = m0[:, 1:] * (from_right[:, None] if m0.ndim == 3 else from_right)
            m0[:, :-1] += b_ - but_
            m0[:, 1:] += but_ - b_
        # at the end of the edge the bank holds while the section is not above the yield point; above it the oil flows past the end — the
        # faster the more it exceeds (a Bingham paste). Drying oil thickens: the yield point grows as the square of the inverse
        # share of the wetness of the bank above the point of the jelly `_SCRAPER[7]`; a bank of oil set to the jelly does not flow at all —
        # it goes as a sticky clot before the rim up to the lift-off. The end is fed by what the rim has taken off at it: where there was
        # more paint, more flows
        for side, j0, step_j in ((0, 0, 1), (1, nb - 1, -1)):
            Tk = ridge[:, j0].sum()
            vl = float(val_vl[j0] / max(Tk, 1e-12))
            txt = (vl - gel) / (1.0 - gel)
            if txt <= 0.0 or Tk <= limit / txt ** 2:
                continue
            before = limit / txt ** 2
            if Tk <= before:
                continue
            # the overhanging flows: at every place from the end inwards — the share of the excess while there is an excess
            portions = []
            for j in range(j0, j0 + step_j * nb, step_j):
                Tj = ridge[:, j].sum()
                if Tj <= before:
                    break
                share = flow * (1.0 - before / Tj)
                portions.append((ridge[:, j] * share, ridge_ks[:, j] * share))
                ridge[:, j] *= 1.0 - share
                ridge_ks[:, j] *= 1.0 - share
                val_vl[j] *= 1.0 - share
            V = sum(float(p_[0].sum()) for p_ in portions)
            # the roll — a hump of the steepness κ: the area of the section A = V / the step of the path -> the half-width s = sqrt(3A / (4κ)); it lies
            # from the end of the rim outwards
            s = min(np.sqrt(3.0 * (V / 0.5) / (4.0 * κ)), s_max)
            t = (across if side == 1 else -across) - W2         # px past the end of the rim
            shape = _hump(t - s, s) * step_along
            total = float(shape.sum())
            if V <= 0 or total <= 0:
                continue
            # the bands: the share of the volume of the roll from the outer edge inwards — in the order of the portions
            order_ = np.argsort(-t, axis=None)
            accum = np.empty(shape.size)
            accum[order_] = np.cumsum(shape.ravel()[order_]) / total
            accum = accum.reshape(shape.shape)
            border = 0.0
            for volume, ks in portions:
                dolya_p = float(volume.sum()) / V
                if dolya_p <= 0:
                    continue
                weight = shape * ((accum > border - 1e-9) & (accum <= border + dolya_p + 1e-9))
                border += dolya_p
                sv = float(weight.sum())
                if sv <= 0:
                    weight, sv = shape, total
                for k, with_ in enumerate(layers):
                    if volume[k] > 0:
                        _put(with_, where, weight / sv * volume[k], ks[k] / volume[k])
    # on the lift-off the bank stays at the rim: every place of the bank settles as a cap of the same steepness κ (the radius — by its own
    # volume) before the rim; the caps merge into a clot, at the ends of the rim it is round, like oil that has run down
    if ridge.sum() > 0:
        live_ones = np.nonzero(path[:, 2] > 0.02)[0]
        i = int(live_ones[-1]) if len(live_ones) else len(path) - 1
        T = ridge.sum(0)
        s = np.minimum((2.0 * T / (np.pi * κ)) ** (1.0 / 3.0), s_max)
        resp_ = _window(canvas, path[i, 0], path[i, 1], d[i], int(np.ceil(W2 + 2.0 * s.max() + 2.0)))
        if resp_ is not None:
            where, along, across = resp_
            for jm in np.nonzero(T > 0)[0]:
                weight = _hump(np.hypot(along - s[jm], across - (-W2 + (jm + 0.5) * shb)), s[jm])
                sv = float(weight.sum())
                if sv <= 0:
                    continue
                for k, with_ in enumerate(layers):
                    if ridge[k, jm] > 0:
                        _put(with_, where, weight / sv * ridge[k, jm], ridge_ks[k, jm] / ridge[k, jm])


def _put_in_frame(with_, where, dh, ks):
    """`_put` only in the frame of the pixels where the paint lies (dh > 0): the result is the same, the count — over a small piece."""
    ys, xs = np.nonzero(dh > 0)
    if not len(ys):
        return
    ya, yb, xa, xb = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    _put(with_, (slice(where[0].start + ya, where[0].start + yb), slice(where[1].start + xa, where[1].start + xb)), dh[ya:yb, xa:xb], ks)


class Scratched:
    """The answer of `c.remove(…, 'stylus')`: `rectangle` (x0, y0, x1, y1) of the pass with the rolls; `length` — px of the path where the end
    went in the paint; `to_bottom` — the share of this length where no wet has remained under the middle of the end (the lower layer or the
    ground is open); `remaining` — the wet film under the middle of the end after the trip, mm (the median along the pass; 0 — the bottom is open);
    `on_hard` — the share of this length where the pressure has sat the end down on the hard (under it the film is — paint in the pits of the
    hard: the grain, the relief of a dry layer);
    `width` — the diameter of the groove at the surface of the paint, px (the median along the pass); `deeper` — the deepest
    groove, mm; `shifted` — the volume of the pushed-aside paint, h·px² (it has stayed on the canvas in the rolls), `mm3` — the same in mm³;
    `why` — a word if the end has not touched the paint."""
    __slots__ = ('rectangle', 'length', 'to_bottom', 'remaining', 'on_hard', 'width', 'deeper', 'shifted', 'mm3', 'why')

    def __init__(self, **fields):
        for name in self.__slots__:
            setattr(self, name, fields.get(name))

    def __bool__(self):
        return bool(self.shifted)

    def __repr__(self):
        if not self.shifted:
            return f'Scratched(nothing: {self.why})'
        return (f'Scratched(groove {self.length:.0f} px, {self.width:.1f} px wide, to the bottom {self.to_bottom:.0%} of the path'
                + ('' if self.remaining <= 0.004 else f' (the end went over the tops of the hard — the grain, the relief of the dry: in the pits under it a film {self.remaining:.2f} mm)'
                   if self.on_hard > 0.5 else f' (under the end a film has remained {self.remaining:.2f} mm: to the hard — a pressure from {_STYLUS[0]:g})') + ', '
                f'deepest {self.deeper:.2f} mm, pushed aside {self.shifted:.1f} h·px² ({self.mm3:.3f} mm³) — in the rolls)')


def stylus(canvas, points, width, layers, all_items=None):
    """To scratch the wet paint with the end of the stylus along the path `points` (x, y, pressure, …): `width` — the diameter of the end, px.

    The end — a hemisphere of the radius R = width / 2: its surface above the lowest point — R − √(R² − r²). The lowest point stands
    above the hard (the ground with its grain, dry and set paint, the paint of the layers that are not removed) by the gap of the pressure:
    the paint is a paste, and it is squeezed out from under the end that comes together with the hard the harder the thinner the gap and the wider the end
    (the gap — as the radius of the end per the pressure); from the pressure `_STYLUS[0]` the film tears — the end has sat down on the hard, on its tops
    under the whole hemisphere. All the wet above the surface of the end — a bank before it, by the places across the pass. The round forehead of the bank
    does not hold: a place of the bank at t from the axis goes to the side by step · t / √(a² − t²) (a — the radius of the touch at the surface of the paint),
    at the axis — runs down to the neighbours. What has reached the side lies behind it as a roll with a hump of the steepness the oil holds
    (as at the scraper): where there was more paint, the groove is wider and the roll higher. On the lift-off the rest of the bank — as a clot before the end.
    The volume of the paint on the canvas does not change: what has gone from the groove lies in the rolls and the clot (except what has gone past the edge of the canvas).
    Dl-2d: at the step of an exact turnaround (back and forth exactly by 180°, the vertex on a step of the path) the direction of the pass before the smoothing —
    across the coming one (`_turnaround`, as at the scraper with Dl-2g): without it the direction smoothed by the window at the vertex — zero, the end
    pushed aside the whole window of the step (a frame up to ~28 px around the track) and the paint disappeared. The journal of the physics before Dl-2d
    (`canvas._stylus_turnaround_previous`, set by the replay) counts this step by the former count, bit for bit."""
    path, d = _step(points, 0.5)
    pm = float(canvas.px_on_mm or 8.0)
    if not getattr(canvas, '_stylus_turnaround_previous', False):
        d = _turnaround(path, d)
    # the pass — a polyline by the points: the direction (where the sides of the end look) is led by the mean over the length in the diameter of the end —
    # at the vertex of the polyline the roll does not tear with a tooth; the end itself goes by the points
    window = 2 * max(2, int(round(width))) + 1
    if len(d) > 2:
        dp = np.pad(d, ((window // 2, window // 2), (0, 0)), mode='edge')
        d = np.column_stack([np.convolve(dp[:, q], np.ones(window) / window, mode='valid') for q in (0, 1)])
        d /= np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
    hih = _SHADOW[0] * pm / 8.0                                # px of the height in one unit of h
    R = width / 2.0
    nb = max(2, int(np.ceil(width)))
    shb = width / nb
    tj = -R + (np.arange(nb) + 0.5) * shb                     # the places of the bank across the pass, px from the axis
    κ, spread = _SCRAPER[2] * 8.0 / pm, _SCRAPER[4]          # the slope of the oil — h per px of a canvas of 8 px/mm: at its own px — by the scale
    s_max = _STYLUS[3] * width + 0.5 * pm                  # the roll is not wider than this past the side of the end, px
    tt = (np.arange(int(np.ceil((R + s_max) / 0.25))) + 0.5) * 0.25
    end_points = np.linspace(0.0, R + s_max, 96)
    all_items = layers if all_items is None else all_items
    L = len(all_items)
    ridge, ridge_ks = np.zeros((L, nb)), np.zeros((L, nb, 24))
    m_ = int(np.ceil(R + s_max + 2.0))
    a_side = [min(R, 1.0), min(R, 1.0)]                       # the radius of the touch on the left and on the right, px
    length = bottom = hard = shifted = deeper = 0.0
    widths, film = [], []
    x0 = y0 = np.inf
    x1 = y1 = -np.inf
    last = None

    def com(i):
        """The rest of the bank — as a clot before the end: every place settles as a cap of the steepness κ by its own volume."""
        T = ridge.sum(0)
        if T.sum() <= 0:
            return
        s = np.minimum((2.0 * T / (np.pi * κ)) ** (1.0 / 3.0), s_max)
        resp_ = _window(canvas, path[i, 0], path[i, 1], d[i], int(np.ceil(R + 2.0 * s.max() + 2.0)))
        if resp_ is not None:
            where, along, across = resp_
            a = max(a_side)
            for j in np.nonzero(T > 0)[0]:
                weight = _hump(np.hypot(along - (np.sqrt(max(a * a - tj[j] ** 2, 0.0)) + s[j]), across - tj[j]), s[j])
                sv = float(weight.sum())
                if sv <= 0:
                    continue
                for k, with_ in enumerate(all_items):
                    if ridge[k, j] > 0:
                        _put_in_frame(with_, where, weight / sv * ridge[k, j], ridge_ks[k, j] / ridge[k, j])
        ridge[:] = 0.0
        ridge_ks[:] = 0.0

    for i, (x, y, p) in enumerate(path):
        if p <= _STYLUS[4]:
            if last is not None:                        # the end is lifted: the bank has remained where it went
                com(last)
                last = None
            continue
        resp_ = _window(canvas, x, y, d[i], m_)
        if resp_ is None:
            continue
        where, along, across = resp_
        r2 = along * along + across * across
        under = r2 < R * R
        if not under.any():
            continue
        arc = np.where(under, (R - np.sqrt(np.maximum(R * R - r2, 0.0))) / hih, np.inf)
        # from the top down: the wet of a layer the end pushes aside while there is no hard above it — the dry share of the layer above or of a foreign layer
        h = [np.asarray(with_.thickness[where], np.float64) for with_ in all_items]
        open_ = np.ones(r2.shape, bool)
        wet = []
        for k, with_ in enumerate(all_items):
            w = _wet_film(with_, where, 0.0) * open_ if any(with_ is q for q in layers) else np.zeros(r2.shape)
            wet.append(w)
            open_ &= (h[k] - w) <= _STYLUS[5]
        taken = sum(wet)
        S = sum(h)
        grain = getattr(canvas, '_grain', None)
        if grain is not None:
            S = S + canvas._height_grain(where[0].start, where[0].stop, where[1].start, where[1].stop)
        F = S - taken                                      # the hard: the ground with its grain and all that the end does not take
        if not (taken[under] > 0).any():
            continue
        gap = 0.0 if p >= _STYLUS[0] else _STYLUS[1] * (R / pm / 0.5) * (_STYLUS[0] / p - 1.0)
        z0 = float((F - arc)[under].max()) + gap
        # on the hard without paint under it (the ground) there remains the tone of the pigment that has entered the ground — as under the scraper; dry
        # paint does not soak: from it the end pushes aside everything
        tone = np.where(S - taken - (0.0 if grain is None else S - sum(h)) > 1e-4, 0.0, _SCRAPER[1])
        # a film thinner than the grain of the pigment the hard end above the hard does not leave: it wipes it clean (the rim of the groove is sharp)
        above = z0 + arc
        above = np.where(above - F < _STYLUS[2], F, above)
        excess = np.where(under, np.minimum(np.maximum(S - above, 0.0), np.maximum(taken - tone, 0.0)), 0.0)
        exists = excess > 0
        if not exists.any():
            continue
        first_idx = last is None
        last = i
        length += 0.5
        hard += 0.5 * (p >= _STYLUS[0])
        iy, ix = np.unravel_index(np.argmin(r2), r2.shape)
        film.append(float(taken[iy, ix] - excess[iy, ix]))
        if film[-1] <= tone[iy, ix] + 1e-6:
            bottom += 0.5
        shifted += float(excess.sum())
        deeper = max(deeper, float(excess.max()))
        for side, sign in ((0, -1.0), (1, 1.0)):
            # the radius of the touch — by the paint the forehead enters (ahead of the axis): behind — its own roll at the side
            on_side = exists & (sign * across > 0) & ((along > 2.0) | first_idx)
            if on_side.any():
                a = float(min(np.abs(across[on_side]).max() + 0.5, R))
                a_side[side] = a if first_idx else 0.5 * (a_side[side] + a)
        widths.append(a_side[0] + a_side[1])
        spot = clamp(((across + R) / shb).astype(np.int64), 0, nb - 1)
        left = excess.copy()
        for k, with_ in enumerate(all_items):
            remove = np.minimum(left, wet[k])
            if not (remove > 0).any():
                continue
            left = left - remove
            here = remove > 0
            ks = to_ks(with_.color[where][here].astype(np.float64)) * remove[here][:, None]
            ridge[k] += np.bincount(spot[here], remove[here], nb)
            for q in range(24):
                ridge_ks[k, :, q] += np.bincount(spot[here], ks[:, q], nb)
            if with_.skip is not None:                         # a non-covering film is thinner — lighter (as under the knife)
                share = np.where(h[k] > 1e-6, clamp((h[k] - remove) / np.maximum(h[k], 1e-6), 0.0, 1.0), 1.0)
                with_.skip[where] = np.power(np.asarray(with_.skip[where], np.float64), share[..., None]).astype(np.float32)
            _remove(with_, where, remove)
        # the bank at the axis runs down to the neighbouring places (from the high section to the low)
        T = ridge.sum(0)
        stream = clamp(spread * (T[:-1] - T[1:]), -0.45 * T[1:], 0.45 * T[:-1])
        from_left = clamp(stream, 0, None) / np.maximum(T[:-1], 1e-12)
        from_right = clamp(-stream, 0, None) / np.maximum(T[1:], 1e-12)
        for m0 in (ridge, ridge_ks):
            but_ = m0[:, :-1] * (from_left[:, None] if m0.ndim == 3 else from_left)
            b_ = m0[:, 1:] * (from_right[:, None] if m0.ndim == 3 else from_right)
            m0[:, :-1] += b_ - but_
            m0[:, 1:] += but_ - b_
        # the round forehead drives the bank to the sides: a place at t from the axis goes per step by step · |t| / √(a² − t²); past the radius of the touch
        # the forehead does not hold it at all — everything goes past the side
        step_along = clamp(1.0 - np.abs(along) / 1.5, 0.0, 1.0)   # on the outer side of the arc the steps diverge: the band is wider than a step
        for side, sign in ((0, -1.0), (1, 1.0)):
            a = a_side[side]
            spots = [j for j in (range(nb // 2 - 1, -1, -1) if side == 0 else range(nb - nb // 2, nb))]
            if nb % 2 and side == 1:
                spots = [nb // 2] + spots                     # the place on the axis (an odd number of places) — to the right side
            ushlo, ushlo_ks = np.zeros(L), np.zeros((L, 24))
            for j in spots:                                   # from the axis to the side: what has come from a neighbour goes further by the same step
                ridge[:, j] += ushlo
                ridge_ks[:, j] += ushlo_ks
                t = abs(tj[j])
                share = 1.0 if t >= a else min(0.5 * t / (np.sqrt(a * a - t * t) * shb + 1e-9), 1.0)
                ushlo, ushlo_ks = ridge[:, j] * share, ridge_ks[:, j] * share
                ridge[:, j] -= ushlo
                ridge_ks[:, j] -= ushlo_ks
            V = float(ushlo.sum())
            if V <= 0:
                continue
            # the roll is pressed to the side of the end: from within it is held by the round side (the gap under it above the paint — c(t)), from without —
            # the slope that holds the oil (κ, h per px); the section A = V / the step of the path — how far the slope has reached, t_k, by the area
            c = np.where(tt < R, (R - np.sqrt(np.maximum(R * R - tt * tt, 0.0)) - (R - np.sqrt(max(R * R - a * a, 0.0)))) / hih, np.inf)
            c = np.where(tt >= a, c, 0.0)
            area = (clamp(np.minimum(c[None, :], κ * (end_points[:, None] - tt[None, :])), 0.0, None)).sum(1) * (tt[1] - tt[0])
            t_k = float(np.interp(V / 0.5, area, end_points))
            t = sign * across
            tc = clamp(t, 0.0, R)
            gap_map = np.where(t < R, (R - np.sqrt(R * R - tc * tc) - (R - np.sqrt(max(R * R - a * a, 0.0)))) / hih, np.inf)
            shape = clamp(np.minimum(gap_map, κ * (t_k - t)), 0.0, None) * (t >= a) * step_along
            total = float(shape.sum())
            if total <= 0:                                    # the roll has gone past the edge of the canvas — and the paint with it
                continue
            for k, with_ in enumerate(all_items):
                if ushlo[k] > 0:
                    _put_in_frame(with_, where, shape / total * ushlo[k], ushlo_ks[k] / ushlo[k])
        x0, y0 = min(x0, x - m_), min(y0, y - m_)
        x1, y1 = max(x1, x + m_ + 1), max(y1, y + m_ + 1)
    if last is not None:
        com(last)
    if shifted <= 0:
        live_ones = path[:, 2] > _STYLUS[4]
        return Scratched(rectangle=None, length=0.0, to_bottom=0.0, remaining=None, on_hard=0.0, width=0.0, deeper=0.0, shifted=0.0, mm3=0.0,
                           why=('a pressure of 0 all along the pass: the end above the canvas' if not live_ones.any() else
                                   'under the end there is no wet paint or the pressure is weak: the end has gone above it (the gap — by the pressure, '
                                   f'the end sits down on the hard from a pressure of {_STYLUS[0]:g}); the dry and the set the stylus does not take'))
    return Scratched(rectangle=(int(np.floor(x0)), int(np.floor(y0)), int(np.ceil(x1)), int(np.ceil(y1))),
                       length=length, to_bottom=bottom / max(length, 1e-9), remaining=float(np.median(film)) * _SHADOW[0] / 8.0, on_hard=hard / max(length, 1e-9),
                       width=float(np.median(widths)),
                       deeper=deeper * _SHADOW[0] / 8.0, shifted=shifted, mm3=shifted * (_SHADOW[0] / 8.0) / (pm * pm), why=None)


def remove(canvas, points, tool, width, seed, layer=None):
    """To take the wet paint off along the pass (K8.4). tool — 'rag', 'scraper' or 'stylus' (K-14a: it does not take the paint
    off but pushes it aside into rolls; the answer — `Scratched`); layer — the name of a layer or None (all)."""
    if tool not in TOOLS:
        raise ValueError(f'removal: the tool — {", ".join(TOOLS)}, not {tool!r}')
    if not width > 0:
        raise ValueError('removal: the width — above zero')
    layers = [with_ for name, with_ in canvas.layers.items() if layer is None or name == layer][::-1]     # from the top down
    if not layers:
        return
    canvas._to_records(None)
    if tool == 'stylus':                              # a foreign layer (at `layer=`) for the end — the hard
        return stylus(canvas, points, float(width), layers, list(canvas.layers.values())[::-1])
    (rag if tool == 'rag' else scraper)(canvas, points, float(width), seed, layers)
