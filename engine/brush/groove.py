"""The living groove (version 3, item 4): the depth and the filling of the groove change along the course, its place — does
not.

A groove — the track of the tip of a leading hair. It comes out as an even ribbon when the hair presses equally all the way
and carries equally. Here every leading hair has its own life along the course, and all of it — from the brush and from what
lies on the canvas, not as noise over the picture:

  the supply at the tip   the paint at the tip runs out and is renewed from the supply higher up the hair. Under a full tip
                  the paint flows behind the hair — the groove is shallow and narrow; under an empty one the hair scrapes —
                  deep and wide, at a stiff hair down to the bottom of its own film. The spending goes with the pressure and
                  the touch, so the count is not in px of the path but in the paint spent (`_supply_tip`);
  slipping past   a hair catches, bends and tears forward: for 1.5–4.5 px it does not touch the canvas (the groove is
                  closed at this place — a short break), and having landed leaves a drop — a light point under the light.
                  More often in rich paint and under a light hand; on the ridge of the paint lying there — always (`_skip`);
  sticking together        neighbouring hairs stick together and part: the ridge between them sags, two grooves read as one
                  wide one. Pressed bristle parts — under pressure there is no sticking (`_sticking`).

`put_stroke` calls `uneven_supply` (the supply of the ridges, carried over from the laying as it was), `grooves` (once per
pass) and `profile_grooves` (the cross profile of the film at every step of the path). The numbers — `numbers.py`, the block
"item 4".
"""
import numpy as np

from .fast import clamp, cover

from .numbers import (_GROOVE_DEEP, _GROOVE_RIDGE, _GROOVE_LIVE, _GROOVE_SUPPLY, _GROOVE_DROP, _GROOVE_FINE, _GROOVE_LIFT, _GROOVE_SKIP, _GROOVE_STRAND,
                    _GROOVE_STICK, _GROOVE_TONE, _GROOVE_TONE_WEIGHT, _GROOVE_WIDER, _DRY)
from .strands import _noise


def uneven_supply(with_, k_, rng, Nc, step_k, W, palette_knife, half_empty=False):
    """An uneven supply of the ridges: the noise is stretched along the course and is its own at every ridge — a dry brush tears
    in lines. The answer: `uneven` (Nc, nr) — the supply of a ridge along the course; `density` (Nc, nr) — the ridge is now
    richer, now thinner: the paint on a hair lies unevenly."""
    nr, ns = with_.nr, with_.ns
    if palette_knife:
        nk = max(3, int(W / 9.0) + 2)
        base = _noise(rng, Nc, nk, 60.0 / step_k) * 0.38 + _noise(rng, Nc, nk, 20.0 / step_k) * 0.28
        t = (with_.center / W + 0.5) * (nk - 1)
        i0 = clamp(t.astype(np.intp), 0, nk - 2)
        f = t - i0
        f = f * f * (3 - 2 * f)
        uneven = 1.0 + base[:, i0] * (1 - f)[None, :] + base[:, i0 + 1] * f[None, :]
        return uneven, np.ones((Nc, nr))
    uneven = (1.0 + 0.30 * _noise(rng, Nc, nr, 170.0 / step_k) + 0.26 * _noise(rng, Nc, nr, 55.0 / step_k)
              + 0.14 * _noise(rng, Nc, nr, 16.0 / step_k)
              + 0.20 * k_.clumps * _noise(rng, Nc, ns, 90.0 / step_k)[:, with_.strand])
    if k_.irregularity_supply != 1.0:      # C8.3: a soft long hair (a liner) holds the paint along the course more evenly than bristle
        uneven = 1.0 + (uneven - 1.0) * float(k_.irregularity_supply)
    density = clamp(1.0 + 0.16 * _noise(rng, Nc, nr, 38.0 / step_k) + 0.12 * _noise(rng, Nc, nr, 9.0 / step_k), 0.4, 1.7)
    if half_empty:
        # p. 10, tool 2: on half-empty pile the paint lies in clumps of a few hairs, not as a thread along every ridge —
        # the break of the track comes out as a spot of a different size, stretched along the course, not as a slit-rail
        # over the whole course
        rng_s = np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0])

        def clumps(length, passes):
            sh_ = _noise(rng_s, Nc, nr, max(length, 2.0 * step_k) / step_k)
            for _ in range(passes):
                q = cover(sh_, ((0, 0), (1, 1)), edge=True)
                sh_ = 0.25 * q[:, :-2] + 0.5 * q[:, 1:-1] + 0.25 * q[:, 2:]
            return sh_ / max(float(sh_.std()), 1e-6)

        uneven = (1.0 + _DRY[3] * clumps(0.9 * W, 2 * _DRY[6]) + _DRY[4] * clumps(0.3 * W, _DRY[6]) + _DRY[5] * clumps(5.0, 0)
                  + 0.20 * k_.clumps * _noise(rng_s, Nc, ns, 90.0 / step_k)[:, with_.strand])
    return uneven, density


def _segments(q, lengths):
    """The count q (N, n), growing along the course, is cut at every column into segments of its own length (K, n). The
    answer: the number of the segment (N, n) and how much has been gone from its start (in units of q)."""
    K, n = lengths.shape
    end_points = np.cumsum(lengths, axis=0)
    large = float(max(end_points[-1].max(), q.max())) * 2.0 + 1.0
    shift = np.arange(n) * large
    k = np.searchsorted((end_points + shift[None, :]).T.ravel(), (q + shift[None, :]).ravel()).reshape(q.shape) - np.arange(n) * K
    k = clamp(k, 0, K - 1)
    columns = np.arange(n)[None, :]
    start_val = np.where(k > 0, end_points[np.maximum(k - 1, 0), columns], 0.0)
    return k, q - start_val


def _supply_tip(with_, rashod_v, ds, jerky, jerky_avg, fine, rng):
    """The fullness of the tip of every leading hair along the course, 0..1 (N, nv). A tip empties while it lays and is filled
    from the supply higher up the hair; how long it lasts and to what share it empties — its own at every time. Thin paint
    under a pressed brush runs onto the tip smoothly, rich paint under a light hand comes off in a clump — at once. Half of
    the supply is common to the hairs of a strand (`_GROOVE_STRAND`): the strand is picked as one clump."""
    N, nv = rashod_v.shape
    enough = (_GROOVE_SUPPLY[0] + (_GROOVE_SUPPLY[1] - _GROOVE_SUPPLY[0]) * jerky) * fine         # (N,) px
    fills = _GROOVE_SUPPLY[5] + (_GROOVE_SUPPLY[6] - _GROOVE_SUPPLY[5]) * jerky_avg

    def wave(consumption, supply):
        n = consumption.shape[1]
        q = np.cumsum(consumption / enough[:, None], axis=0) * ds / supply[None, :] ** 0.5   # in "supplies at the tip"
        K = int(q.max() * 3.2) + 4
        lengths = np.exp(clamp(_GROOVE_SUPPLY[2] * rng.standard_normal((K, n)), -1.0, 1.0))
        until = rng.uniform(_GROOVE_SUPPLY[3], _GROOVE_SUPPLY[4], (K, n))
        k, from_start = _segments(q + lengths[0] * rng.uniform(0.0, 1.0, n), lengths)      # the tips come onto the canvas differently
        columns = np.arange(n)[None, :]
        t = clamp(from_start / lengths[k, columns], 0.0, 1.0)
        was = np.where(k > 0, until[np.maximum(k - 1, 0), columns], until[K - 1, columns])
        z = clamp(t / fills, 0.0, 1.0)
        grows = was + (1.0 - was) * z * z * (3.0 - 2.0 * z)
        falls = 1.0 - (1.0 - until[k, columns]) * clamp((t - fills) / (1.0 - fills), 0.0, 1.0)
        return np.where(t < fills, grows, falls)

    own = wave(rashod_v, 0.5 * (with_.supply[:-1] + with_.supply[1:]))
    pryad_v = with_.strand[:-1]
    rashod_p = np.stack([rashod_v[:, pryad_v == q].mean(axis=1) if (pryad_v == q).any() else np.zeros(N) for q in range(with_.ns)], axis=1)
    common = wave(rashod_p, np.ones(with_.ns))[:, pryad_v]
    return _GROOVE_STRAND * common + (1.0 - _GROOVE_STRAND) * own


def _skip(with_, rashod_v, ds, jerky, fine, rng, on_ridge):
    """The slipping past of a hair (N, nv): 1 — the hair is in the air, there is no groove under it; and the drop (N, nv) it
    leaves. A hair catches the more often the richer the paint and the lighter the hand (a pressed hair goes more evenly); a
    stiff one — more often than a soft one. On the ridge of the paint lying there (`on_ridge`, N×nv, 0..1) the hair always
    takes off. Every slipping is its own (4b): the hair leaves the canvas not at once — the groove shallows and narrows over
    0.6–2.2 px and returns the same way, so a break has no wall across the course (under an oblique light the walls of
    neighbouring grooves added up into hatching in one direction). The drop — now before the break (the paint the hair
    gathered by catching), now behind it (it came off the hair when it sat down), now there is none; the size is its own at
    every one. `fine` — the fineness of the grain: with thin paint the break is shorter and the drop smaller."""
    N, nv = rashod_v.shape
    frequency = np.maximum(_GROOVE_SKIP[0] / 100.0 * jerky ** _GROOVE_SKIP[1], 1e-6)                     # (N,) times per px
    q = np.cumsum(frequency[:, None] * (rashod_v > 0.05) * clamp(with_.presses, 0.6, 1.6)[None, :], axis=0) * ds
    K = int(q.max() * 2.5) + 4
    lengths = np.exp(clamp(0.7 * rng.standard_normal((K, nv)), -1.5, 1.5) - 0.245)
    lengths[0] *= rng.uniform(0.2, 1.0, nv)
    k, from_start = _segments(q, lengths)
    px = from_start / frequency[:, None]                                                 # px of the path from the start of the segment
    columns = np.arange(nv)[None, :]

    def own_part(from2, until):
        return rng.uniform(from2, until, (K, nv))[k, columns]

    length = own_part(_GROOVE_SKIP[2], _GROOVE_SKIP[3]) * fine
    up = own_part(_GROOVE_LIFT[0], _GROOVE_LIFT[1]) * fine
    down = own_part(_GROOVE_LIFT[0], _GROOVE_LIFT[1]) * fine
    z = clamp(px / up, 0.0, 1.0) * clamp((length + down - px) / down, 0.0, 1.0)
    # the hair does not always leave the canvas entirely: more often the groove only shallows
    v_vozduhe = (k > 0) * z * z * (3.0 - 2.0 * z) * own_part(_GROOVE_LIFT[5], 1.0)
    # the drop: every slipping has its own — before the break, behind it, or none
    lot = own_part(0.0, 1.0)
    size = own_part(0.0, 1.0) ** 1.5 * 2.5 * fine
    blot = own_part(_GROOVE_DROP[0], _GROOVE_DROP[1]) * fine                                 # the length of the drop, px
    slope = _GROOVE_DROP[2] * fine                               # gentle slopes: a clump, not a step with a shadow
    before = clamp(px / slope, 0.0, 1.0) * clamp((blot - px) / slope, 0.0, 1.0)
    behind = clamp((px - length - 0.5 * down) / slope, 0.0, 1.0) * clamp((length + 0.5 * down + blot - px) / slope, 0.0, 1.0)
    before, behind = before * before * (3.0 - 2.0 * before), behind * behind * (3.0 - 2.0 * behind)
    settled = (k > 0) * size * np.where(lot < _GROOVE_LIFT[2], before, np.where(lot < _GROOVE_LIFT[3], behind, 0.0))
    if on_ridge is not None:
        # the ridge of the paint lying there lifts the hair; it stretches in the air a couple of px beyond the ridge
        tail = max(int(round(_GROOVE_RIDGE[1] / ds)), 1)
        pulls = on_ridge.copy()
        for i in range(1, tail + 1):
            pulls[i:] = np.maximum(pulls[i:], on_ridge[:-i] * (1.0 - i / (tail + 1.0)))
        v_vozduhe = np.maximum(v_vozduhe, pulls)
    return v_vozduhe, settled * _GROOVE_SKIP[4]


def _sticking(with_, k_, jerky, N, ds, W, rng):
    """The sticking together of neighbouring hairs (N, nr): 1 — two hairs at the sides of a ridge stuck together, the ridge
    between them sagged. The hairs of one strand stick together, in rich paint under a light hand; pressed bristle parts.
    The outermost ridges are not touched."""
    threshold = _GROOVE_STICK[0] + _GROOVE_STICK[1] * (1.0 - jerky) + 0.6 * (1.0 - min(k_.clumps / 0.6, 1.0))
    stuck = clamp((_noise(rng, N, with_.nr, _GROOVE_STICK[2] * W / ds) - threshold[:, None]) / 0.3, 0.0, 1.0)
    inside = np.zeros(with_.nr)
    inside[1:-1] = (with_.strand[1:-1] == with_.strand[:-2]) & (with_.strand[1:-1] == with_.strand[2:])
    stuck = stuck * inside[None, :]
    stuck[:, 1:] *= 1.0 - (stuck[:, :-1] > stuck[:, 1:])          # two neighbouring ridges do not sag at once
    return stuck * stuck * (3.0 - 2.0 * stuck)


def grooves(with_, k_, path, p, touch_map, thick, rng, X, Y, tone_drop):
    """The life of the grooves of one pass. `touch_map` — the touch of the ridges (N, nr); X, Y — the places of the samples of
    the profile in the rectangle of the pass (N, nm); `tone_drop` — the relief of the paint lying there in thicknesses of
    the film (or None). The answer: None (the brush has no grooves) or (deeper, wider, drop, stuck): the first three —
    (N, nv) by the leading hairs, `stuck` — (N, nr) by the ridges."""
    if with_.led is None or with_.nr < 3:
        return None
    ds, N = path['ds'], len(p)
    kas_v = np.minimum(touch_map[:, :-1], touch_map[:, 1:])                # the hair stands between two ridges
    rashod_v = np.sqrt(clamp(p, 0.0, None) / 0.8)[:, None] * kas_v
    # the liveliness: thin paint under a pressed brush gives an even groove with a smooth change of depth;
    # rich paint under a light hand — a torn one: clumps, slips past, stuck hairs
    hard = clamp((p - 0.3) / 0.55, 0.0, 1.0)
    jerky = (_GROOVE_LIVE[0] + (1.0 - _GROOVE_LIVE[0]) * thick) * (1.0 - _GROOVE_LIVE[1] * hard * (1.0 - _GROOVE_LIVE[2] * thick))
    weight = rashod_v.sum(axis=1)
    jerky_avg = float((jerky * weight).sum() / max(weight.sum(), 1e-9))
    # the fineness of the grain (4b): thin paint lives as rich paint does, but finer — there is less of it at the tip, the
    # supply runs out sooner, the break is shorter, the drop smaller
    fine = _GROOVE_FINE + (1.0 - _GROOVE_FINE) * thick
    fullness = _supply_tip(with_, rashod_v, ds, jerky, jerky_avg, fine, rng)
    on_ridge = None
    if tone_drop is not None:
        nv = with_.nr - 1
        m = np.array([int(np.argmin(np.where(with_.led == v, with_.d_led, np.inf))) for v in range(nv)])   # the sample at a hair
        ix, iy = np.floor(X[:, m]).astype(np.intp), np.floor(Y[:, m]).astype(np.intp)
        good = (ix >= 0) & (ix < tone_drop.shape[1]) & (iy >= 0) & (iy < tone_drop.shape[0])
        above = np.where(good, tone_drop[np.where(good, iy, 0), np.where(good, ix, 0)], 0.0)
        on_ridge = clamp((above - _GROOVE_RIDGE[0]) / _GROOVE_RIDGE[0], 0.0, 1.0) * jerky[:, None] ** 0.5
    v_vozduhe, drop = _skip(with_, rashod_v, ds, jerky, fine, rng, on_ridge)
    stuck = _sticking(with_, k_, jerky, N, ds, with_.W, rng)
    # the depth: under a full tip shallow, under an empty one deep; a stiff hair scrapes harder with an empty tip than a soft one
    empty = 1.0 - fullness
    small = (_GROOVE_DEEP[0] + (_GROOVE_DEEP[1] - _GROOVE_DEEP[0]) * jerky)[:, None]
    deep = (_GROOVE_DEEP[2] + (_GROOVE_DEEP[3] - _GROOVE_DEEP[2]) * jerky)[:, None] * clamp(with_.presses, 0.75, 1.25)[None, :]
    deeper = small + (deep - small) * empty
    wider = _GROOVE_WIDER[0] + ((_GROOVE_WIDER[1] + (_GROOVE_WIDER[2] - _GROOVE_WIDER[1]) * jerky)[:, None] - _GROOVE_WIDER[0]) * empty
    deeper = deeper * (1.0 - v_vozduhe)
    wider = wider * (1.0 - _GROOVE_LIFT[4] * v_vozduhe)            # leaving the canvas, the hair touches it ever narrower
    # the outermost hairs live as before: the edge of the track is led by the side and the edge (`strands.py`, `_edge`), not by a groove
    for v in (0, -1):
        deeper[:, v], wider[:, v], drop[:, v] = 1.0, 1.0, 0.0
    return deeper, wider, drop, stuck


def profile_grooves(with_, bor, finely):
    """The cross profile of the film at every step of the path (N, nm): 1 — a ridge, less — a groove. `finely` (N, 1) — a light
    brush does not press the groove to the bottom. Without `bor` — the former even profile."""
    if bor is None:
        return 1.0 - (1.0 - with_.profile[None, :]) * finely
    deeper, wider, drop, stuck = bor
    j = with_.led
    t = clamp(with_.d_led[None, :] / (with_.halfb[None, :] * wider)[:, j], 0.0, 1.0)
    wall = 1.0 - t * t * (3.0 - 2.0 * t)                     # 1 — under the tip of a hair, 0 — on a ridge
    depth = clamp((1.0 - with_.dno_v)[None, :] * deeper, 0.0, 1.0 - _GROOVE_DEEP[4])[:, j]
    base = 1.0 - depth * wall
    # stuck hairs: the ridge between them sags to the bottom of their grooves
    sagged = stuck[:, with_.ridge_center] * _GROOVE_STICK[3]
    base = base * (1.0 - sagged) + np.minimum(base, 1.0 - depth) * sagged
    profile = 1.0 - (1.0 - base * with_.edge_prof[None, :]) * finely
    # the drop is wider than the groove: a clump lies on the sides of the neighbouring ridges too — a point, not a dash in the groove
    t = clamp(with_.d_led[None, :] / (with_.halfb[None, :] * _GROOVE_LIFT[6])[:, j], 0.0, 1.0)
    return profile + (drop[:, j] * (1.0 - t * t * (3.0 - 2.0 * t))) * with_.edge_prof[None, :]


def groove_tone(with_, bor, profile, mass, visible, undermix, ds):
    """The groove in colour (version 3, items 5 and 5c): the tone follows the living depth of the groove (N, nm, 3), a factor to
    the colour of the ridge. The paint on the brush is not mixed through (`undermix` — the `spread_tone` of the brush): its
    dense light part comes off a full tip, the fluid dark one stays where the hair scrapes with an empty one. The dark is of
    two kinds: a place of two or three hairs where the tips are empty (a spot the length of the supply at the tip, not a
    ribbon over the whole course), and the bottom of a deep groove (a thin line that tears where the tip has filled). `bor` —
    the life of the grooves (`grooves`), `profile` (N, nm) — their cross profile; `mass` and `visible` (N, nm) — what the
    pass lays and its coverage: the mean colour of every section of the pass does not change to the eye (the tone does not
    darken the thin end of a pass and thin films entirely)."""
    if with_.led is None or bor is None or undermix <= 0.0:
        return None
    scrapes = bor[0]
    for _ in range(_GROOVE_TONE_WEIGHT[0]):
        q = cover(scrapes, ((0, 0), (1, 1)), edge=True)
        scrapes = 0.25 * q[:, :-2] + 0.5 * q[:, 1:-1] + 0.25 * q[:, 2:]
    # the spot is not longer than the supply at the tip: the slow part (the hair empties over the whole course, the period of
    # the supply) is subtracted — otherwise under the light a period stands along a long pass (`test_no_period_along_stroke`)
    L = int(_GROOVE_TONE_WEIGHT[2] / ds) | 1
    q = np.cumsum(cover(scrapes, ((L // 2 + 1, L // 2), (0, 0)), edge=True), axis=0)
    scrapes = scrapes - (q[L:] - q[:-L]) / L
    dark = _GROOVE_TONE[0] * scrapes[:, with_.led] + _GROOVE_TONE[1] * clamp(1.0 - profile - _GROOVE_TONE[2], 0.0, 1.0)
    weight = mass ** _GROOVE_TONE_WEIGHT[1] * visible ** (1.0 - _GROOVE_TONE_WEIGHT[1])
    mean = (dark * weight).sum(axis=1, keepdims=True) / np.maximum(weight.sum(axis=1, keepdims=True), 1e-9)
    shift = -undermix * clamp(dark - mean, -_GROOVE_TONE[3], _GROOVE_TONE[3])
    return np.exp(shift[:, :, None] * np.array(_GROOVE_TONE[4])[None, None, :])
