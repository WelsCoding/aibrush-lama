"""The path and the gestures: the points of the hand -> a spline -> an equal step; the pressure, the speed, the angle of the
brush."""
import hashlib

import numpy as np

from .fast import clamp, cover

from .numbers import _STEP_PATH, _TAPE_STEP, _JAB, _JAB_CONSUMPTION, _JAB_CIRCLE, _JAB_TUFT, _JAB_SHARP, _A_PRESSURE, _SHORT, _SHARP


# ------------------------------------------------------- the compact line (A-3)
class Stroke_t(np.ndarray):
    """The points of the core from `gesture`, `path_with_pressure`, `jab` — a usual array that remembers what it was built from:
    the control points, the end, the pressure, the entry, the size, the seed or the state of the generator. The journal of the
    canvas then writes the line "ctrl" (the control points) and not hundreds of points "core": the replay builds the same
    points from it bit for bit. The points were corrected (in place or by a new array) — the memory is no good, and the
    journal writes "core", as before."""

    def __array_finalize__(self, obj):
        self.stroke_t = None          # a slice, a copy and any arithmetic — already other points

    def line(self):
        """The fields of the journal line instead of "core", or None — the points are no longer the ones they were built from."""
        stroke_t = getattr(self, 'stroke_t', None)
        if stroke_t is None or _imprint(self) != stroke_t[1]:
            return None
        return dict(stroke_t[0])


def _imprint(a):
    a = np.ascontiguousarray(a, dtype=np.float64)
    return (a.shape, hashlib.blake2b(a.tobytes(), digest_size=16).digest())


def _rng_and_row(rng, seed):
    """The rng and the seed of a call -> (the generator, the fields of the journal line by which the replay takes the same one).
    The seed — as in a replay of a line with "seed": `default_rng([seed, 7])`; the PCG64 generator — its state before the call
    ("path_rng")."""
    if seed is not None:
        if rng is not None:
            raise ValueError('path: an rng or a seed — one of the two')
        return np.random.default_rng([int(seed), 7]), {'path_seed': int(seed)}
    if rng is None:
        return np.random.default_rng(0), {'path_rng': None}
    bg = getattr(rng, 'bit_generator', None)
    if isinstance(bg, np.random.PCG64):
        with_ = bg.state
        return rng, {'path_rng': [with_['state']['state'], with_['state']['inc'], with_['has_uint32'], with_['uinteger']]}
    return rng, None                 # another generator: there will be no "ctrl" line, the journal writes "core"


def generator_hoda(field):
    """A replay: the "path_rng" of a line -> a PCG64 generator in the same state (None — `default_rng(0)`, as without an rng)."""
    if field is None:
        return np.random.default_rng(0)
    g_ = np.random.Generator(np.random.PCG64())
    g_.bit_generator.state = {'bit_generator': 'PCG64', 'state': {'state': int(field[0]), 'inc': int(field[1])},
                             'has_uint32': int(field[2]), 'uinteger': int(field[3])}
    return g_


def _s_hodom(points, fields):
    t_ = np.ascontiguousarray(points, dtype=np.float64).view(Stroke_t)
    t_.stroke_t = None if fields is None else (fields, _imprint(t_))
    return t_


# -------------------------------------------------------------------------- the path
def _hermite(t, P, tt):
    n = len(t)
    m = np.empty_like(P)
    if n > 2:
        m[1:-1] = (P[2:] - P[:-2]) / (t[2:] - t[:-2])[:, None]
    m[0] = (P[1] - P[0]) / (t[1] - t[0])
    m[-1] = (P[-1] - P[-2]) / (t[-1] - t[-2])
    i = clamp(np.searchsorted(t, tt, side='right') - 1, 0, n - 2)
    h = (t[i + 1] - t[i])[:, None]
    s = ((tt - t[i]) / h[:, 0])[:, None]
    s2, s3 = s * s, s * s * s
    return ((2 * s3 - 3 * s2 + 1) * P[i] + (s3 - 2 * s2 + s) * h * m[i]
            + (-2 * s3 + 3 * s2) * P[i + 1] + (s3 - s2) * h * m[i + 1])


def _window(a, half_width):
    """Smoothing by a Hann window, the edges hold on to the outermost values."""
    k = int(half_width)
    if k < 1 or len(a) < 3:
        return a
    w = np.hanning(2 * k + 3)[1:-1]
    w /= w.sum()
    return np.convolve(cover(a, k, edge=True), w, mode='valid')


def _axial(ctrl, step=2.0):
    """The control points -> a dense polyline along the spline and the length of the arc at its points."""
    P = np.asarray(ctrl, dtype=np.float64)[:, :2]
    if len(P) > 1:
        P = P[np.concatenate([[True], np.hypot(*np.diff(P, axis=0).T) > 1e-6])]
    if len(P) == 1:
        return P, np.zeros(1)
    chords = np.hypot(*np.diff(P, axis=0).T)
    t = np.concatenate([[0.0], np.cumsum(np.sqrt(chords))])
    n = max(8, int(chords.sum() / step) + 2)
    Q = _hermite(t, P, np.linspace(0.0, t[-1], n))
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(Q, axis=0).T))])
    return Q, s


def _short(L, W, length, own_paint, share):
    """The entry or the convergence of a short pass ("a touch and a short pass"). The lengths of the entry and the convergence of
    the pressure were taken from a long pass and on a short one ate it up entirely (0.32 and 0.5 of the length): the pressure
    reached the named one at a single point, the corners of a flat brush did not sit down (`strands._seating`: the entry
    longer than the "dab"), and a pass a brush-width long came out three quarters of the width, a spindle. A short pass the
    hand lays otherwise: it sets the brush, pulls and takes it off. A pass no longer than `_SHORT[1]` widths — the entry and
    the convergence by `share` of the width of the brush (`_SHORT[2]` and `[3]`); up to `_SHORT[0]` widths — smoothly to the
    former ones; from them and further — as it was, bit for bit. `own_paint` — the length was given by the call (`entry=`,
    `convergence=`): it stays."""
    W = float(W)
    if own_paint or W <= 0 or L >= _SHORT[0] * W:
        return length
    k_ = min((_SHORT[0] - L / W) / (_SHORT[0] - _SHORT[1]), 1.0)
    return length + (min(length, share * W) - length) * k_ * k_


def path_with_pressure(ctrl, size, rng=None, pressure=0.85, speed=1.0, entry=None, convergence=None, seed=None):
    """From the control points [[x, y], ...] — the points (x, y, pressure, dt_ms) with the pressure "entry — body —
    convergence".

    size — the width of the brush, px: the lengths of the entry and the convergence are taken from it if they are not given.
    A given entry and convergence are taken as they are (a short convergence — a quick break-off).
    seed (A-3) — instead of an rng: the same points that the replay builds from the line {"ctrl", "size", "seed": seed}.
    With a seed or with a numpy generator (`default_rng`) the journal of the canvas writes the pass as the line "ctrl" (the
    control points) and not as the points of the core."""
    rng, fields = _rng_and_row(rng, seed)
    fields = _polya_hoda(ctrl, size, pressure, entry, None, fields) if speed == 1.0 and convergence is None else None
    return _s_hodom(_path_with_pressure(ctrl, size, rng, pressure, speed, entry, convergence), fields)


def _polya_hoda(ctrl, size, pressure, entry, end, fields):
    """The fields of the "ctrl" line — the ones by which the replay calls `gesture` / `path_with_pressure` (`brush/replay.py`)."""
    if fields is None:
        return None
    P = np.asarray(ctrl, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] < 2 or not (np.hypot(*np.diff(P[:, :2], axis=0).T) > 1e-6).any():
        return None                  # in place: the replay lays a dab by one point (`jab`), not this path
    d_ = {'ctrl': P[:, :2].tolist(), 'size': float(size)}
    if end is not None:
        d_['end'] = end
    if float(pressure) != 0.85:
        d_['pressure'] = float(pressure)
    if entry is not None:
        d_['entry'] = float(entry)
    d_.update(fields)
    return d_


def _path_with_pressure(ctrl, size, rng, pressure=0.85, speed=1.0, entry=None, convergence=None):
    Q, s = _axial(ctrl)
    if len(Q) == 1:
        return np.array([[Q[0, 0], Q[0, 1], pressure, 30.0]])
    L = s[-1]
    entry_len = max((0.5 + 1.2 * rng.random()) * size, 6.0) if entry is None else float(entry)
    sch = max((1.4 + 1.8 * rng.random()) * size, 14.0) if convergence is None else float(convergence)
    entry_len = _short(L, size, min(entry_len, 0.32 * L), entry is not None, _SHORT[2])
    sch = _short(L, size, min(sch, 0.5 * L), convergence is not None, _SHORT[3])
    a = clamp(s / max(entry_len, 1e-6), 0.0, 1.0)
    b = clamp((L - s) / max(sch, 1e-6), 0.0, 1.0)
    a = a * a * (3 - 2 * a)
    b = b ** 1.2
    body = 1.0 + 0.07 * np.sin(s / max(L, 1.0) * (2.0 + 3.0 * rng.random()) + 6.28 * rng.random())
    p = clamp(pressure * a * b * body, 0.0, 1.0)
    v = speed * (0.55 + 0.45 * np.minimum(a, b))          # at the entry and the convergence the hand is slower
    dt = np.concatenate([[0.0], np.diff(s) / v[1:]])
    return np.column_stack([Q[:, 0], Q[:, 1], p, dt])


GESTURES = ('lift', 'lift_off', 'stop', 'swiping')


def gesture(ctrl, size, kind='lift', rng=None, pressure=0.85, speed=1.0, entry=None, seed=None):
    """The points of a pass with one of four ends. The end is given by a gesture of the hand, not by the shape of the track:

    'lift'      — the brush is slowly lifted on the move: the pressure comes off over two to four widths;
    'lift_off'  — the brush is broken off: the pressure falls over a quarter of the width, the hand quickens;
    'stop'      — the brush is stopped, pressed and lifted in place;
    'swiping'   — the end is taken aside in an arc, quickening and letting go.
    seed (A-3) — instead of an rng: the same points that the replay builds from the line {"ctrl", "size", "end": kind, "seed":
    seed}. With a seed or with a numpy generator the journal of the canvas writes the pass as the line "ctrl" and not as the
    points of the core."""
    if kind not in GESTURES:
        raise ValueError(f'gesture: one of {GESTURES}')
    rng, fields = _rng_and_row(rng, seed)
    fields = _polya_hoda(ctrl, size, pressure, entry, kind, fields) if speed == 1.0 else None
    return _s_hodom(_gesture(ctrl, size, kind, rng, pressure, speed, entry), fields)


def _gesture(ctrl, size, kind, rng, pressure=0.85, speed=1.0, entry=None):
    W = float(size)
    if kind == 'swiping':
        P = np.asarray(ctrl, dtype=np.float64)[:, :2]
        d_ = P[-1] - P[-2]
        d_ /= max(np.hypot(*d_), 1e-9)
        flank = np.array([-d_[1], d_[0]]) * (1.0 if rng.random() < 0.5 else -1.0)
        r = (0.9 + 0.6 * rng.random()) * W
        ctrl = np.vstack([P, P[-1] + d_ * 0.75 * r + flank * 0.3 * r, P[-1] + d_ * 1.05 * r + flank * 1.05 * r])
    Q, s = _axial(ctrl, step=1.0)
    L = s[-1]
    entry_len = max((0.5 + 1.2 * rng.random()) * W, 6.0) if entry is None else float(entry)
    a = clamp(s / max(_short(L, W, min(entry_len, 0.32 * L), entry is not None, _SHORT[2]), 1e-6), 0.0, 1.0)
    a = a * a * (3 - 2 * a)
    body = 1.0 + 0.07 * np.sin(s / max(L, 1.0) * (2.0 + 3.0 * rng.random()) + 6.28 * rng.random())
    d = L - s                                               # to the end of the path
    v = np.full(len(s), float(speed))
    if kind == 'lift':
        sch = _short(L, W, min((2.0 + 2.0 * rng.random()) * W, 0.5 * L), False, _SHORT[3])
        b = clamp(d / sch, 0.0, 1.0) ** 1.2
        v *= 0.6 + 0.4 * clamp(d / sch, 0, 1)
    elif kind == 'lift_off':
        sch = max(0.25 * W, 3.0)
        b = clamp(d / sch, 0.0, 1.0)
        v *= 1.0 + 1.5 * (1.0 - clamp(d / (1.5 * W), 0, 1))
    elif kind == 'stop':
        brake = min(0.6 * W, 0.4 * L)
        b = clamp(d / 2.0, 0.0, 1.0)                      # the rise over the last two px
        pressed = 1.0 + 0.3 * (1.0 - clamp(d / brake, 0, 1)) ** 2
        b = b * pressed
        v *= 0.06 + 0.94 * clamp(d / brake, 0, 1) ** 1.5
    else:
        sch = min(1.6 * r, 0.5 * L)
        b = clamp(d / sch, 0.0, 1.0) ** 1.1
        v *= 1.0 + 2.0 * (1.0 - clamp(d / sch, 0, 1))
    p = clamp(pressure * a * b * body, 0.0, 1.0)
    dt = np.concatenate([[0.0], np.diff(s) / v[1:]])
    return np.column_stack([Q[:, 0], Q[:, 1], p, dt])


def profile_pressure(profile, where='pressure_along'):
    """To check the profile of the pressure along the course — [[the share of the path, the factor], …]: the shares 0–1 strictly
    ascending, the factors not less than 0. The answer — an array (n, 2) or None (there is no profile). A bad one — a
    ValueError with `where` at the beginning."""
    if profile is None:
        return None
    try:
        p_ = np.asarray(profile, dtype=np.float64)
    except (TypeError, ValueError):
        p_ = None
    if p_ is None or p_.ndim != 2 or p_.shape[1] != 2 or len(p_) < 1 or not np.isfinite(p_).all():
        raise ValueError(f'{where}: it must be a list of pairs [the share of the path, the factor]')
    if (p_[:, 0] < 0).any() or (p_[:, 0] > 1).any():
        raise ValueError(f'{where}: the share of the path is outside 0–1')
    if (np.diff(p_[:, 0]) <= 0).any():
        raise ValueError(f'{where}: the shares of the path are not ascending')
    if (p_[:, 1] < 0).any():
        raise ValueError(f'{where}: the factor of the pressure is less than 0')
    return p_


def pressure_along(points, profile):
    """The pressure along the course (p. 11d, the journal field "pressure_along"): the pressure of the points of a pass
    (x, y, pressure, …) is multiplied by the profile [(the share of the path, the factor), …] over the share of the path gone
    (the length of the polyline of the points), between the nodes linearly (np.interp). The count is the same as in the
    analyzer (`fit.along`). There is no profile, the points have no pressure or there are fewer than two points — the points
    as they were (the same object). The profile is checked (`profile_pressure`).
    Ht-2: the points from `gesture` / `path_with_pressure` (with a seed or a numpy generator) remember what they were built
    from even after a profile: the journal of the canvas writes such a pass by the control points and the field
    "pressure_along" and not by hundreds of points "core"; the replay builds the same points from them bit for bit. A profile
    with zeros (the brush above the canvas: the replay cuts the pass into pieces, `sections_touches`) and a profile over a
    profile — the points without the memory, the journal writes "core", as before."""
    p_ = profile_pressure(profile)
    t_ = np.array(points, np.float64)
    if p_ is None or t_.ndim != 2 or t_.shape[1] < 3 or len(t_) < 2:
        return points
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(t_[:, :2], axis=0).T))])
    t_[:, 2] *= np.interp(s / max(s[-1], 1e-9), p_[:, 0], p_[:, 1])
    stroke_t = points.line() if isinstance(points, Stroke_t) else None
    if stroke_t is None or 'pressure_along' in stroke_t or (p_[:, 1] == 0).any():
        return t_
    stroke_t['pressure_along'] = p_.tolist()
    return _s_hodom(t_, stroke_t)


def sections_touches(points, profile):
    """A lift-off along the course (p. 11f, the journal field "pressure_along"): where the factor of the profile is 0 — the brush
    is above the canvas. The answer — a list of pieces of points (x, y, pressure, dt_ms, …): each from a lift-off to a
    lift-off, the pressure at the ends of a piece that stand at a zero of the profile — 0, the time at the place of the
    lift-off — by the course of the hand. There are no zeros in the profile (or there are fewer than two points) — None: the
    pass is one, as it was. The points — already with the profile (`pressure_along`); the places of the zeros are taken from
    the profile itself and not from the points: a zero at a single node, between the points of the path, lifts off too."""
    p_ = profile_pressure(profile)
    t_ = np.asarray(points, np.float64)
    if p_ is None or t_.ndim != 2 or t_.shape[1] < 3 or len(t_) < 2 or not (p_[:, 1] == 0).any():
        return None
    # the zero stretches of the profile by the share of the path: [a, b] (a == b — a zero at a single node); beyond the outermost nodes — their factor
    zeros = []
    i = 0
    while i < len(p_):
        if p_[i, 1] == 0:
            j = i
            while j + 1 < len(p_) and p_[j + 1, 1] == 0:
                j += 1
            a = 0.0 if i == 0 else p_[i, 0]
            b = 1.0 if j == len(p_) - 1 else p_[j, 0]
            zeros.append((a, b))
            i = j + 1
        else:
            i += 1
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(t_[:, :2], axis=0).T))])
    d_ = s / max(s[-1], 1e-9)
    time_ = np.cumsum(t_[:, 3]) if t_.shape[1] >= 4 else None
    pieces = []
    start_val = 0.0
    for a, b in [*zeros, (1.0, 1.0)]:
        if a > start_val:
            inside = (d_ > start_val) & (d_ < a)
            def point(share):
                return np.array([np.interp(share, d_, t_[:, k]) for k in range(t_.shape[1])])
            piece = np.vstack([point(start_val), t_[inside], point(a)])
            if start_val > 0:
                piece[0, 2] = 0.0                    # the brush comes in again from zero
            if a < 1.0:
                piece[-1, 2] = 0.0                   # and goes to zero at the lift-off
            if time_ is not None:
                t_kuska = np.interp(np.concatenate([[start_val], d_[inside], [a]]), d_, time_)
                piece[:, 3] = np.concatenate([[t_[0, 3] if start_val == 0 else 0.0], np.diff(t_kuska)])
            if (piece[:, 2] > 0).any():
                pieces.append(piece)
        start_val = max(start_val, b)
    return pieces


def jab(x, y, pressure=0.85, angle=None, ms=30.0):
    """A dab — a touch in place (Z-10): the points of the core of one point, the same that the replay lays from the line
    `{"ctrl": [[x, y]], "pressure": pressure, "angle": angle}`. `angle` — the direction of the brush, degrees from the x axis
    (y downwards), the wide side of a flat brush across it; None — the brush stands as it stands (the same as
    `[(x, y, pressure, ms)]`). Without a pressure and an angle a dab is simply `[(x, y)]`, as `{"ctrl": [[x, y]]}` and
    `{"points": [[x, y]]}`: the pressure is built by the core."""
    fields = None
    if float(ms) == 30.0:            # the journal: the line {"ctrl": [[x, y]], "pressure", "angle"} — the replay lays this dab
        fields = {'ctrl': [[float(x), float(y)]]}
        if float(pressure) != 0.85:
            fields['pressure'] = float(pressure)
        if angle is not None:
            fields['angle'] = float(angle)
    if angle is None:
        return _s_hodom([[float(x), float(y), float(pressure), float(ms)]], fields)
    at_ = float(angle)
    return _s_hodom([[float(x), float(y), float(pressure), float(ms), 0.0, np.radians(at_), at_ + 90.0]], fields)


def polyline(points, step=0.5):
    """C2, the raw points of the hand: the path as it is. The points (x, y, pressure[, dt_ms, tilt °, azimuth rad, rotation °]) —
    the same, but every segment longer than `step` px is cut into equal parts no longer than it: the pressure and the angles
    — linearly between the points (the azimuth and the rotation — by the shortest arc, as the core reads them), the time of
    a segment is divided equally. The core (`_path`) leads a spline along its points; by points half a pixel apart it goes
    along the polyline itself, and the angle of the hand stays an angle and not an arc. The points are already no farther
    apart than the step (and one point) — the same ones (the same object). A point repeated in place stays: the brush
    standing still. There is no entry and convergence of the pressure here: the ones the hand gave."""
    t_ = np.asarray(points, dtype=np.float64)
    if t_.ndim != 2 or t_.shape[1] < 3 or len(t_) == 0:
        raise ValueError('polyline: a list of points (x, y, pressure, ...) is needed')
    if not np.isfinite(t_).all():
        raise ValueError('polyline: there are non-numbers')
    if len(t_) == 1:
        return points
    chords = np.hypot(*np.diff(t_[:, :2], axis=0).T)
    m = np.maximum(np.ceil(chords / float(step) - 1e-9), 1.0)
    if (m == 1).all():
        return points
    if m.sum() > 4_000_000:
        raise ValueError('polyline: the path is longer than 2 million px')
    m = m.astype(np.int64)
    t_ = t_.copy()
    if t_.shape[1] >= 6:
        t_[:, 5] = np.unwrap(t_[:, 5])
    if t_.shape[1] >= 7:
        t_[:, 6] = np.degrees(np.unwrap(np.radians(t_[:, 6])))
    start_idx = np.concatenate([[0], np.cumsum(m)])
    i = np.repeat(np.arange(len(m)), m)                       # the segment of a new point
    j = np.arange(start_idx[-1]) - start_idx[i] + 1                       # its number in the segment, 1…m
    fresh = t_[i] + (t_[i + 1] - t_[i]) * (j / m[i])[:, None]
    fresh[j == m[i]] = t_[1:]                                    # the points of the hand themselves, without rounding
    if t_.shape[1] >= 4:
        fresh[:, 3] = t_[i + 1, 3] / m[i]
    return np.vstack([t_[:1], fresh])


def supply_fringe(W):
    """H-2: how many times the path of a dab of a round brush is longer than the circle of its tuft — so that the fringe of the
    tips (`_JAB_TUFT[2]`, three σ) has where to lie, and the end of the path does not cut the circle straight. A narrow brush
    up to 16 px — without the reserve: its fringe is less than a pixel, while the drop of the seating lies on the whole
    length of the path (with the reserve a spot of 8–10 px came out 13–25 % longer than the width); by 24 px — the full one."""
    return 1.0 + 3.0 * _JAB_TUFT[2] * float(clamp((float(W) - 16.0) / 8.0, 0.0, 1.0))


def _imprint_tuft(point, k_, along):
    """The path of a dab: a brush set in place leaves the imprint of its tuft — the tips go over its length along the course of
    the brush. A flat one (both soft and narrow): the tuft sits with its whole edge at once and goes away at once — the
    pressure over the whole length of the imprint is the one the hand gave (the entry is shorter than the "dab" of
    `strands._seating`: the corners of the ferrule sit down at once); the length — the thickness of the tuft and the spending
    of the tips under pressure (`_JAB[0]`, `_JAB_CONSUMPTION`). A round one: the spot of touch grows from the tip to the
    belly while the brush is pressed; the pressure over the whole imprint is the one the hand gave, and the hair of the tuft
    that touches is the one that reaches the canvas at its own distance from the axis of the tuft in the circle of the
    section (H-2, `laying._tuft_threshold`); the length — the width of the track at this pressure (`laying._spread`: the
    flattening of the brush). The answer — the points of the core (n, as many columns as the point), the pressure at the ends
    0."""
    W, pressure = float(k_.width), float(clamp(point[2], 0.0, 1.0))
    sharp = float(clamp((_SHARP[0] - W) / _SHARP[1], 0.0, 1.0)) * float(getattr(k_, 'point', 1.0))   # as `laying._sharp`: a narrow brush with a sharp tip
    if k_.shape == 'round_':
        spread = float(getattr(k_, 'flattening', 0.4))
        wider = spread + (1.0 - spread) * (pressure / 0.85) ** 0.6 * (1.0 + 0.9 * float(clamp(pressure - 0.85, 0.0, 0.15)))
        # touch-2: at a narrow brush with a sharp tip the threshold of the outermost ridges is lower (`laying._point`, `_SHARP[5]`)
        # — the pressure along the chord is counted from it too, otherwise all the ridges stood over the whole length of the
        # imprint and the spot came out a bar
        A_ = _A_PRESSURE * (1.0 - _SHARP[5] * sharp)
        reaches = min(max((pressure - 0.04) / A_, 0.0) ** (1.0 / 1.15), 1.0)
        length = max(_JAB_CIRCLE[0] * reaches * wider * W, 1.6) * supply_fringe(W)   # H-2: with a reserve for the fringe — the circle of the tuft does not cut the end of the path
    else:
        # + 1 px: the pressure sits down and goes away over the outermost half pixels of the path. Touch-2: at a narrow brush
        # with a sharp tip — shorter by `_JAB_SHARP` px: its pile is gathered, the tips sit down at once (with a whole pixel
        # the imprint of a narrow flat of 12 px came out a square of 9 × 10 px, and the angle of the dab could not be read
        # from the spot; without it — shorter than 0.6 of the width, C8.2)
        length = max((_JAB[0] + _JAB_CONSUMPTION * pressure) * W + 1.0 - _JAB_SHARP * sharp, 1.6)
        if getattr(k_, 'tufts', 0.0) > 0:
            # C-14b: a brush of tufts (a fan, a ragged one) — the thickness of the imprint comes from the thickness of its tuft
            # (`laying.thickness_jab`, C-14b-2: a tuft of an usual thickness — as a flat one of the same width; at a fan in
            # one row, `tuft_mm` 0, — 0: the imprint is one spending of the tips under pressure)
            from .laying import thickness_jab
            length = max(thickness_jab(k_) + _JAB_CONSUMPTION * pressure * W + 1.0, 1.6)
    n = max(int(np.ceil(length / _STEP_PATH)) + 1, 5)
    share = np.linspace(-1.0, 1.0, n)
    p = np.full(n, pressure)   # H-2: a round one — the pressure of the hand over the whole imprint; the spot of touch — the circle of the tuft (`laying._tuft_threshold`)
    p[0] = p[-1] = 0.0
    t_ = np.repeat(np.asarray(point, dtype=np.float64)[None, :], n, axis=0)
    t_[:, :2] += 0.5 * length * share[:, None] * along[None, :]
    t_[:, 2] = p
    t_[:, 3] = 30.0 / n
    return t_


def _path(points, k_, rng):
    t_ = np.asarray(points, dtype=np.float64)
    if t_.ndim != 2 or t_.shape[1] < 2 or len(t_) == 0:
        raise ValueError('the points of a pass: a list (x, y, pressure, dt_ms, ...) is needed')
    if not np.isfinite(t_).all():
        raise ValueError('the points of a pass: there are non-numbers')
    if t_.shape[1] == 2:
        t_ = _path_with_pressure(t_, k_.width, rng)
    if t_.shape[1] == 3:
        t_ = np.column_stack([t_, np.zeros(len(t_))])
    steps = np.hypot(np.diff(t_[:, 0]), np.diff(t_[:, 1]))
    # standing still: the time of a repeated point goes to the next step, the pressure taken is the greatest
    hold = np.concatenate([[True], steps > 1e-6])
    if not hold.all():
        t_ = t_.copy()
        number = np.cumsum(hold) - 1
        time_ = np.bincount(number, weights=t_[:, 3])
        pressures = np.zeros(number[-1] + 1)
        np.maximum.at(pressures, number, t_[:, 2])
        t_ = t_[hold]
        t_[:, 3] = time_
        t_[:, 2] = pressures
    is_rotation = t_.shape[1] >= 7
    on_spot = len(t_) == 1
    if on_spot:
        # a touch in place — the imprint of the tuft: a row of tips goes over its length along the course of the brush (p. 10,
        # C8.2), at a brush of any width ("a touch and a short pass": wider than 16 px the imprint came to nothing, and a
        # round 22 px set a stroke of 21×7 px)
        angle = np.radians(t_[0, 6]) - np.pi / 2 if is_rotation else rng.uniform(0, 2 * np.pi)
        t_ = _imprint_tuft(t_[0], k_, np.array([np.cos(angle), np.sin(angle)]))
    P = t_[:, :2]
    chords = np.hypot(*np.diff(P, axis=0).T)
    t = np.concatenate([[0.0], np.cumsum(np.sqrt(chords))])
    n = max(16, int(chords.sum() * 4.0) + 1)
    tt = np.linspace(0.0, t[-1], n)
    Q = _hermite(t, P, tt)
    S = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(Q, axis=0).T))])
    L = float(S[-1])
    N = max(3, int(np.ceil(L / _STEP_PATH - 1e-6)) + 1)       # 1e-6: a length of exactly one step must not depend on rounding
    N += (-(N - 1)) % _TAPE_STEP                                    # the number of steps is a multiple of the step of the transfer
    s = np.linspace(0.0, L, N)
    ds = L / (N - 1)
    x = np.interp(s, S, Q[:, 0])
    y = np.interp(s, S, Q[:, 1])
    S_nodes = np.interp(t, tt, S)
    p = clamp(_window(np.interp(s, S_nodes, t_[:, 2]), int(1.0 / ds)), 0.0, 1.0)
    time_ = np.cumsum(np.concatenate([[0.0], np.maximum(t_[1:, 3], 0.0)]))
    if time_[-1] > 0:
        dtds = np.gradient(np.interp(s, S_nodes, time_), ds)
        speed_smooth = _window(1.0 / np.maximum(dtds, 0.02), int(3.0 / ds))
    else:
        speed_smooth = np.ones(N)
    speed_smooth = clamp(speed_smooth, 0.02, 50.0)
    dx = _window(np.gradient(x, ds), int(1.5 / ds))
    dy = _window(np.gradient(y, ds), int(1.5 / ds))
    stroke_t = np.unwrap(np.arctan2(dy, dx))
    tilt_val = np.interp(s, S_nodes, t_[:, 4]) if t_.shape[1] >= 5 else np.zeros(N)
    azimuth = np.interp(s, S_nodes, np.unwrap(t_[:, 5])) if t_.shape[1] >= 6 else None
    if is_rotation:
        angle = np.interp(s, S_nodes, np.unwrap(np.radians(t_[:, 6]))) - np.pi / 2
        if np.cos(angle[0] - stroke_t[0]) < 0:
            angle = angle + np.pi
    elif k_.shape == 'round_':
        angle = stroke_t
    else:
        # a flat brush turns after the course with a lag
        lambda_ = max(k_.lag * k_.width, 1e-3)
        share = 1.0 - np.exp(-ds / lambda_)
        hod_sp = stroke_t.tolist()
        at_ = hod_sp[min(len(hod_sp) - 1, int(2.0 / ds))]
        angle = []
        for f_ in hod_sp:
            at_ += (f_ - at_) * share
            angle.append(at_)
        angle = np.array(angle)
    return dict(x=x, y=y, p=p, speed_smooth=speed_smooth, angle=angle, stroke_t=stroke_t, tilt_val=tilt_val, azimuth=azimuth,
                ds=ds, L=L, s=s, N=N, on_spot=on_spot)
