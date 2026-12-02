"""The grain of the canvas (version 3, item 5b): the relief of the ground — the linen weave of the threads.

Not a picture and not a texture on top: a height map counted from the threads. The warp thread goes from top to bottom, the
weft thread — from left to right; at every crossing one lies over the other, every other time. The threads are not by a
ruler: the step wanders (a thread is now closer to its neighbour, now further), each has its own thickness, and along a
thread it varies (the thickenings of the yarn). The ground has not filled the hollows to the end: the bumps of the threads
and the pits between them have remained.

`Grain.height(x0, y0, x1, y1)` — the height of the ground in the units of the thickness h (0 — the bottom of a pit,
`depth` — the top of the thickest thread) in a rectangle of the canvas. It is counted from the coordinates of the canvas: at
a piece and at the whole canvas — one and the same.
Who uses it: `Canvas.relief` (the light by the grain), `laying.put_stroke` (a half-empty brush lays on the bumps, a hair
slips over the crest of a thread — by the same way as over the crest of the laid paint). The numbers — `numbers._GRAIN`.
"""
import numpy as np

from .fast import clamp

from .numbers import _FIBRES, _GRAIN, _OVERLOAD, _BREAKTHROUGH, _DRY, _DRY_RIDGE
from .strands import _noise

_THREADS = 4096     # the properties of the threads repeat every so many threads (a canvas of 2,5 m at a step of 0,6 mm)


class Grain:
    __slots__ = ('step', 'depth', 'seed', '_waves', '_threads')

    def __init__(self, step_px, depth, seed=0):
        """step_px — the step of a thread in px; depth — in the units of h (the top of a thread above the bottom of a pit)."""
        self.step, self.depth, self.seed = float(step_px), float(depth), int(seed)
        if self.step < 2.0:
            raise ValueError(f'grain: the step of a thread {self.step:.2f} px — finer than 2 px there is none on a canvas')
        rng = np.random.default_rng([5_061, self.seed])
        # the step wanders: across the threads — by 7–30 steps, along a thread — by 40–120 (a thread is almost straight)
        self._waves = [(rng.uniform(7.0, 30.0, 4), rng.uniform(40.0, 120.0, 4), rng.uniform(0.0, 6.2832, (2, 4)))
                       for _ in range(2)]
        # each thread has its own thickness; along a thread — the thickenings of the yarn: their own wavelength and phase
        self._threads = [(np.exp(_GRAIN[2] * clamp(rng.standard_normal(_THREADS), -2.0, 2.0)), rng.uniform(6.0, 22.0, _THREADS),
                       rng.uniform(0.0, 6.2832, _THREADS), rng.uniform(-1.0, 1.0, _THREADS)) for _ in range(2)]

    def height(self, x0, y0, x1, y1):
        """The height of the ground (y1 - y0, x1 - x0), float32, the units of h."""
        x = (np.arange(x0, x1, dtype=np.float64) + 0.5)[None, :] / self.step
        y = (np.arange(y0, y1, dtype=np.float64) + 0.5)[:, None] / self.step
        spot = []
        for (across, along, phases), (a, b) in zip(self._waves, ((x, y), (y, x))):
            shift = 0.0
            for k in range(4):
                shift = shift + np.sin(6.2832 * a / across[k] + phases[0, k]) * np.sin(6.2832 * b / along[k] + phases[1, k] + 1.3 * k)
            spot.append(a + _GRAIN[3] * shift)
        U, V = spot
        iu, iv = np.floor(U).astype(np.intp), np.floor(V).astype(np.intp)
        fu, fv = U - iu - 0.5, V - iv - 0.5
        above = np.where((iu + iv) % 2 == 0, 1.0, -1.0)      # the warp over the weft — every other time
        z = None
        for (thick, wave, phase, weight), i, across, along, length, sign in (
                (self._threads[0], iu % _THREADS, fu, fv, V, above), (self._threads[1], iv % _THREADS, fv, fu, U, -above)):
            t_ = thick[i] * (1.0 + _GRAIN[4] * weight[i] * np.sin(6.2832 * length / wave[i] + phase[i]))
            t = clamp(np.abs(across) / (0.5 * clamp(_GRAIN[5] * t_, 0.5, 1.0)), 0.0, 1.0)
            thread = np.cos(1.5708 * t) ** 2 * t_ * (0.5 + 0.5 * sign * np.cos(3.1416 * along))
            z = thread if z is None else np.maximum(z, thread)
        return (clamp(z / (1.0 + 2.0 * _GRAIN[2]), 0.0, 1.0) * self.depth).astype(np.float32)

    def filled_area(self, height, thickness):
        """The grain under the laid paint: a thin film goes along the threads, a thick one floods the pits. height and thickness — h."""
        return height * np.exp(-thickness / (_GRAIN[6] * self.depth))


def _blur(a, raz):
    """A blur [1 2 1]/4 on both axes, once per pass; beyond the edge — the extreme value."""
    for _ in range(raz):
        q = np.pad(a, 1, mode='edge')
        a = 0.25 * q[:-2, 1:-1] + 0.5 * q[1:-1, 1:-1] + 0.25 * q[2:, 1:-1]
        q = np.pad(a, 1, mode='edge')
        a = 0.25 * q[1:-1, :-2] + 0.5 * q[1:-1, 1:-1] + 0.25 * q[1:-1, 2:]
    return a


def _blur0(a, raz):
    """As `laying._blur`: [1 2 1]/4 on both axes, beyond the edge — zero."""
    for _ in range(raz):
        q = np.pad(a, 1)
        a = 0.25 * q[:-2, 1:-1] + 0.5 * q[1:-1, 1:-1] + 0.25 * q[2:, 1:-1]
        q = np.pad(a, 1)
        a = 0.25 * q[1:-1, :-2] + 0.5 * q[1:-1, 1:-1] + 0.25 * q[1:-1, 2:]
    return a


def _tops(hr, mt):
    """K6, the second finish: how far the pile of a light hand reaches over the laid relief hr — over the canvas, not along
    the path of a hair. A top — a place not lower than its surroundings: the tip of a hair is not thinner than one and a half
    pixels (the height under it — the mean, `_DRY_RIDGE[10]` passes of [1 2 1]/4), it lies on what is around (the mean at
    ±5 px, `[7]` passes) and lays where the height under it is not lower than this mean by `[8]` of the local spread of the
    relief (four σ of the height around; not finer than the `[12]` film); the transition 'reaches — does not reach' — `[14]`
    of the spread. Before, the top was the highest crest at ±8 px of the path: of two or three crests in the window the
    paint was taken by one, which one — it changed from hair to hair, and the piece on the crest was cut across. Now every
    crest that is higher than its surroundings — a top, along its whole length. Over an even place (the spread finer than the
    `[12]` film) the pile lies everywhere. The answer: reaches (≤ 1; below zero — does not reach, the deeper the less) and
    the top (0–1)."""
    G_ = _DRY_RIDGE
    around = _blur(hr, int(G_[7]))
    span = 4.0 * np.sqrt(_blur((hr - around) ** 2, 2 * int(G_[7])))       # from a hollow to the top — four σ
    share = clamp(((_blur(hr, int(G_[10])) - around) / np.maximum(span, G_[12] * mt) - G_[8]) / G_[14], -8.0, 1.0)
    even_const = clamp(2.0 - span / (G_[12] * mt), 0.0, 1.0)
    return share + even_const * (1.0 - share), clamp(share, 0.0, 1.0) * (1.0 - even_const)


def _pulls(a, falloff):
    """The relief under a hair along the pass (N, nm): a hair does not leave a bump like a cliff — it drags the paint past the bump."""
    slope = falloff * np.arange(len(a))[:, None]
    return np.maximum.accumulate(a + slope, axis=0) - slope


def _threads(a):
    """A hair — a thread of 1–1,5 px: the neighbouring samples of the profile (N, nm) go together; the spread — a unit."""
    q = np.pad(a, ((0, 0), (1, 1)), mode='edge')
    a = 0.25 * q[:, :-2] + 0.5 * q[:, 1:-1] + 0.25 * q[:, 2:]
    return a / max(float(a.std()), 1e-6)


class _Strands:
    """The pile of a half-empty brush is stuck together by the paint into strands of different thickness (v3.22): the
    neighbouring hairs in a strand — of one length, with one paint, they stand up and go away together; the strand reaches the
    ground or does not reach it wholly. A strand converges to the tip: the hairs at its edge are shorter than the middle —
    between the strands there is a gap, and the wider the less they reach.
    `number` (nm,) — the strand of a sample of the profile, `count` — how many of them, `edge` (nm,) — the place in the
    strand: 0 — the middle, 1 — the edge."""
    __slots__ = ('number', 'count', 'edge')

    def __init__(self, rng, nm, step, wider=1.0):
        widths = np.maximum(wider * _DRY[25] * (nm * step / 24.0) ** 0.5 * np.exp(_DRY[26] * rng.standard_normal(nm + 1)), 1.5) / step     # in the samples of the profile
        edges = np.cumsum(widths) - rng.random() * widths[0]
        i = np.arange(nm) + 0.5
        self.number = np.searchsorted(edges, i)
        self.count = int(self.number[-1]) + 1
        self.edge = clamp(np.abs(i - (edges[self.number] - 0.5 * widths[self.number])) / (0.5 * widths[self.number]), 0.0, 1.0)

    def owns(self, rng, n=1, scale=None):
        """The property of a strand by the samples (n, nm), the spread ~1: one per strand; the scale — wanders along the pass (in the counts of the path)."""
        v = rng.standard_normal((1, self.count)) if scale is None else _noise(rng, n, self.count, scale)
        return v[:, self.number]


class Tears:
    """What tears the track of a crest finer than the crest itself — by the samples of the profile (N, nm), in the shares of a
    full drop: the bumps and the pits of the threads of the ground (item 5b) and, at a half-empty brush, the paint on single
    hairs (item 10, instrument 2). The law is the same as at the relief of the laid paint in `put_stroke`: a crest lays where
    the drop with the addition is above the threshold."""

    def __init__(self, along_samples, ic, with_, steepness, dry, rng, strand_clumps=None, on_hair=None):
        self.strand_clumps = strand_clumps
        # v3.24: on_pile (N, nm) — that part of by_samples that comes from the paint on the hairs of a half-empty brush: its drop does not flood
        self.ms, self.ks, self.rvetsya_s = on_hair, (None if on_hair is None else on_hair[ic]), (None if on_hair is None else np.zeros((len(ic), with_.nr)))
        self.m_, self.k_, self.g_, self.nr, self.steepness, self.dry, self.rng = along_samples, along_samples[ic], with_.ridge_center, with_.nr, steepness, dry, rng
        self.count = np.maximum(np.bincount(with_.ridge_center, minlength=with_.nr), 1)
        self.until, self.tears, self.lays = (np.empty((len(ic), with_.nr)) for _ in range(3))
        self.along_ridges, self.on_ridge, self.breakthrough, self.fibres, self.thicker, self.top, self.middle, self.reaches, self.touched_flag = False, None, False, 0.0, 1.0, None, None, None, None
        self.charge = _DRY[2] / _OVERLOAD if dry else 1.0      # a half-empty brush is not loaded full

    def drop(self, full_brush):
        """The drop on the tips when the brush has sat down: at a full brush — full, at a half-empty one — what is left, at a crest its own."""
        if not self.dry:
            return full_brush.copy()
        picked = np.exp(0.25 * self.rng.standard_normal(self.nr))
        if self.middle is not None:
            picked = picked ** _FIBRES[13] * self.middle      # K6: a combed brush is loaded evener, and more — by the middle of the ferrule
        self.picked = _DRY[1] * picked / picked.mean()     # the brush is loaded once: the crests are richer and poorer around its mean
        return full_brush * self.picked

    def serves(self, drop_share, left, behind_step, step):
        """A half-empty brush: how much paint goes from the pile onto the tip (nr,). The pile is squeezed — it does not pour
        the drop: the tip is wet no more than the pile itself, and only what has been laid is served. At the touch-down the
        brush is no richer than in the pass; it empties by what it has laid, not by the distance gone. left — the charge of a
        crest in the shares of the loaded."""
        # v3.28: to a rare crest the paint goes along the wetted hairs evenly (`by_grain`) — its tip dries later: when in the
        # pile there remains the share `_DRY[39]` of the one from which its neighbours dry
        target = self.picked * np.minimum(left / (_DRY[17] * (1.0 if self.jerks is None else np.where(self.jerks < 1.0, _DRY[39], 1.0))), 1.0)      # the tip dries
        # v3.24: per step of the transfer the pile serves not more than the tip lacks (per_step — how much it would serve, in
        # the shares of the full drop). At a brush of 12 px the drop is small against the step, and its serving overflowed it:
        # the tip of a half-empty brush went with a full drop — the first 50–110 px of the pass were laid with a band of a
        # full brush ('the slab', the test of the Acceptance 71)
        # v3.24: the paint goes from the squeezed pile onto the tip not at once: per px of the path — the share `_DRY[33]` of
        # what the tip lacks. A crest that lays solidly gives faster than the pile serves — its tip dries to the gaps within
        # the first px, and not when the stock of the whole brush is empty; a crest that lays in strands — the pile has time
        # to feed it. step — px of the path
        return clamp((target - drop_share) * min(_DRY[33] * step, 1.0) / np.maximum(behind_step, 0.08), 0.0, 1.0) * (left > 0.0)

    def feeds(self, uneven):
        """v3.28: the stock of the crests along the pass (Nc, nr, around a unit) at a half-empty brush: to a rare crest the
        paint comes without jerks — the lumps of its stock are weaker, `_DRY[37]` of the former (which crests — `by_grain`)."""
        return uneven if self.jerks is None else 1.0 + (uneven - 1.0) * self.jerks[None, :]

    @staticmethod
    def supply(along_ridges, halfwidth):
        """v3.23: the stock of a half-empty brush. The brush is squeezed against the palette whole: the paint in it is loaded
        as much as is said — from strand to strand the stock wanders, but in sum over the brush it is one. Otherwise at a brush
        of four strands the whole stock wandered from pass to pass twice over, and a pass where the canvas got rich strands
        did not thin out towards its end."""
        return along_ridges / np.average(along_ridges, weights=halfwidth)

    def shares(self, charge, capacity, step):
        """v3.23: the pile in one ferrule — the paint spreads over the neighbouring crests, and not over the whole brush at
        once: what a neighbour has given, it has lost. A crest that lays solidly empties itself and pulls from the near ones;
        its spending does not reach the far edge of a wide brush. charge (nr,) — in the shares of the stock, capacity (nr,) —
        how much paint is in the full stock of a crest, step — px of the path; the sum charge·capacity does not change."""
        if not self.dry or len(charge) < 2:
            return charge
        stream = min(_DRY[32] * step, 0.33) * (charge[:-1] - charge[1:]) * np.minimum(capacity[:-1], capacity[1:])
        paint = charge * capacity
        paint[:-1] -= stream
        paint[1:] += stream
        return paint / capacity

    def ridge_center(self, c, m, tears, drop_share):
        """The step of the transfer c: m (nr,) — the satiety of a crest up to the threshold; the answer — the share of the width of a crest that lays paint."""
        dry_state, tears = tears, tears * (1.0 if self.along_ridges else clamp(_GRAIN[8] - drop_share, _GRAIN[9], 1.0))       # a full drop runs into a pit too; item 13, "ridges": a light hand does not press the drop into a hollow
        self.until[c], self.tears[c] = m, tears
        additive = self.k_[c] * tears[self.g_]
        if self.ks is not None:
            # v3.24: into a pit of the ground the drop runs, but it does not fill an empty strand: the paint on the pile is its
            # own at every strand, and a rich crest lays with the same strands with gaps, not with a band (the slab at the
            # start of a pass of 12 px)
            self.rvetsya_s[c] = dry_state - tears
            additive = additive + self.ks[c] * self.rvetsya_s[c][self.g_]
        self.lays[c] = np.bincount(self.g_, clamp((m[self.g_] + additive) * self.steepness, 0.0, 1.0), self.nr) / self.count
        return self.lays[c].copy()

    def s_grebnya(self):
        """Item 13: how many times thicker the sample of the profile (N, nm) lays at a half-empty brush on the crest of the laid paint."""
        return 1.0 if self.on_ridge is None else 1.0 + _DRY_RIDGE[0] * self.on_ridge

    def hangs(self, drop_share):
        """A clot at the lift-off: a drop does not hang on a half-empty tip — the paint stays in the pile."""
        return clamp((drop_share - _DRY[14]) / max(1.0 - _DRY[14], 1e-6), 0.0, 1.0) if self.dry else 1.0

    def hair_single(self, filled, touch_values, x, X, Y, ds, p, curvature, W):
        """A half-empty brush: what the sample of the profile (N, nm) lays — a hair, not a crest whole. The crest touches the
        canvas as before (touch_m, x — the place of the sample in the crest); a hair lays paint while it goes along the canvas:
        where the tip stands (the touchdown — the pile is not dragged yet), the layer does not pile up.
        v3.21: hairs of different length. A brush that has sat down under a light hand stands on the tips of the longest — not
        all reach the ground; the others lie down when the pile is dragged and bent (the bend (N,): 0 — the brush has only sat
        down, 1 — it has been dragged by a width; it is counted against the length of the pile `_DRY[24]`) or when the hand is
        pressed (p). A hair at the threshold touches now and then: along the pass it is held now by its neighbour, now by a
        bump of paint. The print of a brush that has sat down and its lifting are torn like the body of a pass: the rim of the
        touchdown and of the lift-off — by the hair."""
        goes = clamp(np.hypot(np.gradient(X, axis=0), np.gradient(Y, axis=0)) / ds, 0.0, 1.0)
        S_ = _DRY
        # v3.22: the length — at a strand, not at a hair: the neighbours in a strand reach the ground together; towards the edge of a strand the hairs are shorter
        p_ = self.strand_clumps
        length = S_[27] * p_.owns(self.rng) + S_[28] * (p_.edge ** 2 - 0.4)[None, :] + S_[29] * _threads(self.rng.standard_normal((1, x.shape[0])))
        # the hand holds the brush by its own pile: the mean and the spread of the lengths are the brush's own, however many strands came out
        self.length = (length - length.mean()) / max(float(length.std()), 1e-6)          # shorter than the mean — above zero
        u_poroga = (S_[20] + self.fibres * (_FIBRES[2] - S_[20])) / ds      # K6: a combed pile goes evenly — a hair at the threshold touches and goes away over the length of the track, not now and then
        undershoot = S_[19] * (0.8 * self.length + 0.6 * (S_[27] * p_.owns(self.rng, len(p), u_poroga)
                                                     + S_[29] * _threads(_noise(self.rng, len(p), x.shape[0], u_poroga))))
        curvature = 1.0 - (1.0 - curvature) ** (W / S_[24])                # the pile bends the pass along the length of the pile, not along the width of the brush
        z = clamp((p[:, None] * (1.0 + S_[21] * curvature[:, None]) - S_[18] - undershoot) / S_[22] + 0.5, 0.0, 1.0)
        return clamp((touch_values * 1.2 - x[None, :]) * 10.0, 0.0, 1.0) * filled * goes * (z * z * (3.0 - 2.0 * z))

    def randomly(self, landing_map, p, ds, W):
        """The touchdown and the lifting of a flat brush (`strands._landing`, (N, nm)) by the hair: a short hair stands up later
        than its neighbour and goes away earlier — by a share of the width of the pass; the rim of the touchdown is not a line
        by the ferrule."""
        k = np.rint(_DRY[23] * W * clamp(0.5 + 0.5 * self.length[0], 0.0, 1.5) / ds).astype(np.intp)
        i = np.arange(len(p))[:, None]
        i = np.where(i <= int(np.argmax(p)), i - k[None, :], i + k[None, :])
        return landing_map[clamp(i, 0, len(p) - 1), np.arange(len(k))[None, :]]

    def filled(self, touch_map, Full, i0, i1, f0, f1, g_):
        """After the transfer: how full the sample of the profile is (N, nm) — the paint on a bump of a thread and on a full
        hair, a pit and an empty hair under the same crest are skipped. Satiated — what the crests have laid (with the breaks
        of the load and of the edge)."""
        mul = Full / np.maximum(self.lays, 1e-9)
        additive = self.m_ * (self.tears[i0] * f0 + self.tears[i1] * f1)[:, g_]
        if self.ms is not None:
            additive = additive + self.ms * (self.rvetsya_s[i0] * f0 + self.rvetsya_s[i1] * f1)[:, g_]
        saturated = clamp(((self.until[i0] * f0 + self.until[i1] * f1)[:, g_] + additive) * self.steepness * (_DRY[34] + self.fibres * (_FIBRES[9] - _DRY[34]) if self.dry else 1.0), 0.0, 1.0)
        if self.dry:
            # a half-empty brush: a hair lays as much as the paint on it above the threshold, — the tone in a blot goes from
            # the dense to the thin, the blot starts and ends at every hair in its own place (the crest whole does not go out)
            # v3.26: the thickness grows with the paint of a hair flatly (`_DRY[34]`), and does not saturate at the threshold
            # itself: the tone in a snippet and along the pass wanders, there is no flat band of one tone
            saturated = clamp((saturated - _DRY[15]) / (1.0 - _DRY[15]), 0.0, 1.0)      # a hair leaves no haze under the threshold
            return saturated * (2.0 - saturated) * clamp(mul[i0] * f0 + mul[i1] * f1, 0.0, 1.0)[:, g_]
        response = touch_map[:, g_] * np.sqrt(saturated * clamp(mul[i0] * f0 + mul[i1] * f1, 0.0, 1.0)[:, g_])
        if self.top is not None:
            # K6, "ridges": the top of a laid crest is raised to the pile — it is caught by those hairs of the crest of the
            # brush too that do not reach an even place under a light hand: the piece on the crest is solid, the brush does not
            # cut it with the bands of its strands
            self.touched_flag = np.where(touch_map[:, g_] > 0.0, self.top * clamp(4.0 * saturated, 0.0, 1.0), 0.0)
            response = np.maximum(response, self.touched_flag)
        return response

    def ridge(self, filled, x):
        """The share of the sample of the profile (N, nm) that lays, at a brush with paint: a poor crest of the brush lays with
        its middle (x — the place of the sample in the crest). K6, "ridges": the top of a laid crest is caught by every hair
        that has passed over it — and at the edge of the crest of the brush too: the piece on the top is solid along the whole
        length of the top, and not in dashes by the middles of the strands of the brush."""
        mask = clamp((filled * 1.2 - x[None, :]) * 10.0, 0.0, 1.0)
        return mask if self.top is None else np.maximum(mask, clamp(self.touched_flag * _DRY_RIDGE[11], 0.0, 1.0))

    def reached_mask(self, V):
        """K6, "ridges": the film of the track on the canvas (the frame of a pass) — only where the pile of a light hand reaches (`_tops`)."""
        return V if self.reaches is None else V * self.reaches


def at_edge(u, W, apart=False):
    """K6: 0 — the middle of the ferrule, 1 — the very edge. A brush has two edges, and they are measured differently.
    Where there is less paint — `_FIBRES[5]` of the width of the brush on each side: the brush is squeezed against the palette,
    and the middle of the ferrule holds paint at a brush of any width.
    Where the pile parts (apart) — the same share at a brush of 48 px, and with the width it goes with its root, like the
    fibre itself (`_FIBRES[10]`): the fibres at this edge of a narrow brush are as many as at a wide one — a brush of 24 px
    tears the edge with three or four fibres, and not with one rim. But in the middle of the ferrule, where the paint holds,
    the pile is closed and does not part, however many fibres the edge has counted: it begins to part past the middle, at the
    width of one fibre. Without this at a brush of 24 px the whole width was the edge, and the middle of the pass came out
    hollow (the second finish of K6)."""
    from_middles = np.abs(u) - (0.5 - _FIBRES[5]) * W
    if not apart:
        return clamp(from_middles / (_FIBRES[5] * W), 0.0, 1.0)
    fibre = _FIBRES[10] * (W / 48.0) ** 0.5
    zone = min(_FIBRES[5] * 48.0 * (W / 48.0) ** 0.5, 0.5 * W)
    return clamp((np.abs(u) - (0.5 * W - zone)) / zone, 0.0, 1.0) * clamp(from_middles / fibre, 0.0, 1.0)


def _fibres(f, hairs, short, rng, with_, n, ds):
    """K6, the field "fibers" (f, 0–1): the paint on the pile of a half-empty brush is combed along the hair. The brush is
    squeezed against the palette and drawn: in the middle of the ferrule the pile is closed and holds the paint — the body of
    the pass is dense; towards the edges of the brush the pile parts, and there is less paint on it — there single strands and
    hairs lay. On a hair the paint lies not in short clots but in a long track (`_FIBRES[2]` px and longer): a hair lays a
    thread while there is paint on it, and ends in its own place — the gaps between the threads are stretched along the pass.
    Short clots remain the share `_FIBRES[0]`. Its own stream of chance: without the field the pile is the same."""
    V_ = _FIBRES
    rng = np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0])
    k = max(int(round(V_[10] * (with_.W / 48.0) ** 0.5 * with_.nm / with_.W)), 1)       # a fibre — a bundle of hairs in `_FIBRES[10]` px at a brush of 48 px, it goes with the root of the width, like a strand

    def tufts(a):
        q = np.cumsum(np.pad(a, ((0, 0), (k, k - 1)), mode='wrap'), axis=1)
        a = (q[:, k:] - q[:, :-k])[:, :a.shape[1]]
        return a / max(float(a.std()), 1e-6)
    track = tufts(_noise(rng, n, with_.nm, V_[2] / ds))
    own = tufts(rng.standard_normal((1, with_.nm)))
    apart = at_edge(with_.u, with_.W, True)[None, :]
    body = V_[3] - (V_[3] + V_[4]) * at_edge(with_.u, with_.W)[None, :] ** V_[6]
    return hairs - f * (1.0 - V_[0]) * short + f * (V_[1] * (1.0 + V_[14] * apart) * track + V_[7] * own * (V_[8] + (1.0 - V_[8]) * apart) + body - V_[16] * _without_hair(rng, with_))


def _without_hair(rng, with_):
    """K6, the third finish: where between the parted fibres there is no pile — by the samples of the profile (1, nm): 1 — a
    slit, less than zero — a fibre that has gathered the paint. At the edge of the ferrule the pile parts not one by one: the
    paint pulls the hairs into fibres, and between the fibres there remains a place where there is no pile at all — the paint
    does not lie there, however much of it the neighbours carry. Without this two neighbouring fibres with paint merged into a
    band, and the edge of a brush of 24 px went as a rim.
    A fibre stands in its cell: the width of the cell — the fibre `_FIBRES[10]` and the slit at it, it wanders from cell to
    cell. In the middle of the ferrule (where the paint holds, `_at_the_edge`) the pile is closed: at a cell that catches the
    middle at least with its side there is no slit. Past the middle the slit opens at the width of one fibre up to the share of
    the cell `_FIBRES[15]`: the pile is either closed or parted. The pulled hairs carry their paint into the fibre: it is
    richer by `_FIBRES[17]` of the full drop per unit of the empty share — past the solid body of a pass separate threads lay,
    and not a rim."""
    V_ = _FIBRES
    fibre = V_[10] * (with_.W / 48.0) ** 0.5
    widths = fibre / (1.0 - V_[15]) * np.exp(0.25 * rng.standard_normal(int(2.0 * with_.W / fibre) + 4))
    edges = np.cumsum(widths) - rng.random() * widths[0] - 0.5 * with_.W
    i = np.minimum(np.searchsorted(edges, with_.u), len(edges) - 1)
    axis = edges[i] - 0.5 * widths[i]
    empty = V_[15] * clamp((np.abs(axis) - 0.5 * widths[i] - (0.5 - V_[5]) * with_.W) / fibre, 0.0, 1.0)     # one per fibre
    from_sides = (0.5 * widths[i] * (1.0 - empty) - np.abs(with_.u - axis)) / (with_.W / with_.nm)      # in the samples of the profile: less than zero — a slit
    slit = clamp(0.5 - from_sides, 0.0, 1.0) * clamp(empty * widths[i] / (with_.W / with_.nm), 0.0, 1.0)      # a slit narrower than a sample — its share; a closed pile — without a slit
    return (slit - V_[17] / V_[16] * empty)[None, :]


def along_grain(grain, half_empty, rng, with_, X, Y, frame, ho, mt, H, p, ic, ds, steepness, tone_drop, uneven, along_ridges=None, neighbouring=None, breakthrough=False, fibres=None):
    """For `put_stroke`: (Tears or None, drop, uneven — the stock of the crests along the pass, at a half-empty brush with
    evenly fed crests, `Tears.feeds`). grain — `Canvas._grain_under` or None; frame — the rectangle of the pass on the canvas;
    ho — the thickness of the paint of its own layer in it; drop — the relief of the laid paint in the thicknesses of the film
    (or None): the grain is added to it — a hair slips over the crest of a thread as over the crest of paint (`groove._skip`)."""
    m_ = jerks = on_ridge = top = reaches = None
    sticky = hr = None
    if (half_empty or along_ridges or breakthrough) and neighbouring is not None:
        # item 13: a half-empty brush (and a brush with paint at "ridges") goes by the relief of all the laid paint — of other layers too
        layers = neighbouring()                                     # (the thickness, the wetness) of its own layer and of the rest
        hr = sum(h for h, _ in layers)
        if float(hr.max()) > 1e-6:
            sticky = sum(h * w for h, w in layers) / np.maximum(hr, 1e-9)
            if float((hr - layers[0][0]).max()) > 1e-6:
                tone_drop = clamp((hr - _blur0(hr, 3)) / mt, -0.6, 0.6)
    if half_empty and tone_drop is not None:
        # item 10, instrument 2: a half-empty brush catches the crests of the laid paint and lets the hollows through — by the
        # hair and by the step of the path, and not by the crest of the brush at the step of the transfer (grooves of 2–3 px
        # are not told apart at a step of the transfer of 2 px)
        ix = clamp(np.floor(X - frame[0]).astype(np.intp), 0, tone_drop.shape[1] - 1)
        iy = clamp(np.floor(Y - frame[1]).astype(np.intp), 0, tone_drop.shape[0] - 1)
        m_ = _pulls(tone_drop[iy, ix] * _DRY[16], 0.6 * _DRY[16] * ds / _GRAIN[10])
        # item 13: the crest of wet laid paint takes the paint off a hair — on a crest the layer is thicker, in a piece; into a hollow the hair does not reach
        on_ridge = clamp(_pulls(tone_drop[iy, ix], 0.6 * ds / _GRAIN[10]) / 0.6, 0.0, 1.0) * sticky[iy, ix]   # wet paint is sticky: it pulls from the hair; a dry crest only catches, as it was
    elif along_ridges and tone_drop is not None:
        # item 13, the field "ridges": a brush with paint goes by a light hand along the crests of the laid paint — a hair does
        # not reach into a hollow, the lighter the hand; a pressed brush covers the hollows too, as without the field
        ix = clamp(np.floor(X - frame[0]).astype(np.intp), 0, tone_drop.shape[1] - 1)
        iy = clamp(np.floor(Y - frame[1]).astype(np.intp), 0, tone_drop.shape[0] - 1)
        # the pile lies on the crests around: where the laid paint is uneven, the hair does not reach the places level with the mean either
        light = float(along_ridges) * clamp((_DRY_RIDGE[2] - p) / _DRY_RIDGE[3], 0.0, 1.0)
        hangs = _DRY_RIDGE[5] * clamp(_blur(np.abs(tone_drop), 6) / _DRY_RIDGE[6], 0.0, 1.0)
        m_ = _pulls(tone_drop[iy, ix], 0.6 * ds / _DRY_RIDGE[4]) - hangs[iy, ix] * light[:, None]
        if hr is not None:
            # K6: the hair of a light hand lies on the tops of the crests on its way (at `_DRY_RIDGE[7]` px) and does not sag
            # between them: it leaves the paint on the tops, lower it does not reach — the groove between the crests is empty, and
            # not drawn over with a film with holes. The top of a wet crest takes the paint off the hair in a piece (as at a half-empty one)
            G_ = _DRY_RIDGE
            # the second finish of K6: a top — a place not lower than its surroundings, by the canvas (`_tops`); the threshold is one for all the strands
            until, top = _tops(hr, mt)
            m_ = _pulls(np.minimum(until[iy, ix], G_[13]), 0.6 * ds / G_[4]) * light[:, None] + m_ * (1.0 - light[:, None])
            top = top[iy, ix] * light[:, None]
            # where the pile does not reach, the paint does not lie from the neighbouring count of the track either: the hollow beside a top is empty. The hand is
            # heavier — the pile reaches lower (the threshold goes down), a pressed brush covers everything, as without the field
            hand, trace = np.zeros(hr.shape), np.zeros(hr.shape)
            hand[iy, ix], trace[iy, ix] = light[:, None], 1.0
            hand = _blur(hand, 2) / np.maximum(_blur(trace, 2), 1e-6)
            reaches = clamp(until + (1.0 - hand) / np.maximum(hand, 1e-6), 0.0, 1.0)
            on_ridge = top * sticky[iy, ix] * _DRY_RIDGE[9]
        m_ = m_ * (1.1 + (_DRY_RIDGE[1] - 1.1) * light)[:, None]
    elif breakthrough and tone_drop is not None:
        # item 17: a brush whose paint is running out lays on the crests of the laid paint (of any layers) and lets the hollows through —
        # by the hair and by the step of the path; while the drop is full it covers the hollows too (the threshold — `Tears.crest`)
        ix = clamp(np.floor(X - frame[0]).astype(np.intp), 0, tone_drop.shape[1] - 1)
        iy = clamp(np.floor(Y - frame[1]).astype(np.intp), 0, tone_drop.shape[0] - 1)
        m_ = _pulls(tone_drop[iy, ix] * _BREAKTHROUGH[3], 0.6 * _BREAKTHROUGH[3] * ds / _GRAIN[10])
    if grain is not None:
        g, depth, filled_area = grain(*frame)
        g = filled_area(g, ho)
        g = g - _blur(g, 6)                                # a bump and a pit — against the mean around
        if float(np.abs(g).max()) > 1e-4 * depth:
            tone_drop = clamp(g / mt, -0.6, 0.6) + (0.0 if tone_drop is None else tone_drop)
            ix = clamp(np.floor(X - frame[0]).astype(np.intp), 0, g.shape[1] - 1)
            iy = clamp(np.floor(Y - frame[1]).astype(np.intp), 0, g.shape[0] - 1)
            # in the shares of the depth of the grain: a light hand does not reach the pits; a film thicker than the grain floods the pits
            # a hair over the grain goes as a line: it does not leave a bump of a thread like a cliff — it drags the paint past the bump, in a pit the layer is
            # thinner or a gap (at a poor hair), on the next bump denser again
            under = _pulls(g[iy, ix], depth * ds / _GRAIN[10]) * (_GRAIN[7] / depth * min(depth / max(H, 1e-9), 1.0) * clamp(_GRAIN[1] - p, 0.3, 1.0))[:, None]
            m_ = under if m_ is None else m_ + under
    rng_s = np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0]) if half_empty else None
    if half_empty:
        # on a half-empty pile the paint holds on single hairs — one lays, its neighbour is already empty; the pressure squeezes it
        # out of the pile: a middle hand covers denser than a light one
        # v3.22: the paint sticks the hairs together into strands — it is common to a strand, from hair to hair within a strand it wanders weaker
        # v3.26: the paint lies on the pile in short clots (`_DRY[10]` px) more at a hair than at a strand (`[30]`, `[31]`),
        # the constant share of a hair is small (`[8]`): the sides of a snippet are not straight, a long pass — a grain of short dashes along the pass
        strand_clumps = _Strands(rng_s, with_.nm, with_.W / with_.nm)
        a, b = _DRY[30], _DRY[31]
        owns = a * strand_clumps.owns(rng_s) + b * rng_s.standard_normal((1, with_.nm))
        # v3.28: a rare crest the pile feeds evenly — the paint goes to its tip along the wetted hairs of the middle of the crest as a film,
        # and not in clots: the stock of such a crest does not jump along the pass (`Tears.feeds`), its tip dries later than its neighbours
        # (`Tears.serves`), and on the hairs of its middle (`_DRY[38]` px from the axis of the crest) there are no short clots — a hair lays
        # a thin thread while the crest has enough paint; the side hairs of the crest get less paint (`_DRY[40]`).
        # Evenly the pile feeds a crest out of `1/_DRY[36]` (at a brush of 24 px — one or two, sometimes not one); at the edge of the brush (closer than
        # `_DRY[41]` px) the pile sticks out apart — those crests it does not feed evenly. The paint lies as an even track when the pile
        # has been dragged and combed (over the length of the pile `_DRY[24]`): a brush that has sat down and a short touch lay in clots still.
        # Its own counter of chance: the rest of the pile is the same as without the threads
        rng_n = np.random.default_rng(rng_s.bit_generator.seed_seq.spawn(1)[0])
        even_map = (rng_n.random(with_.nr) < _DRY[36]) & (np.abs(with_.center) < 0.5 * with_.W - _DRY[41])
        jerks = np.where(even_map, _DRY[37], 1.0)
        ches = (1.0 - np.exp(-ds * np.arange(len(p)) / _DRY[24]))[:, None]
        u_osi = clamp((_DRY[38] - with_.x * with_.halfwidth[with_.ridge_center]) / 0.5 + 0.5, 0.0, 1.0)[None, :]
        ryvki_m = 1.0 - ches * (1.0 - jerks[with_.ridge_center])[None, :] * u_osi
        past = -_DRY[40] * ches * even_map[with_.ridge_center][None, :] * (1.0 - u_osi)
        clumps = ryvki_m * _DRY[9] * (a * strand_clumps.owns(rng_s, len(p), _DRY[10] / ds) + b * _threads(_noise(rng_s, len(p), with_.nm, _DRY[10] / ds))) / np.hypot(a, b)
        hairs = (_DRY[8] * (owns - owns.mean()) / max(float(owns.std()), 1e-6)
                   + clumps
                   + _DRY[12] * (a * strand_clumps.owns(rng_s, len(p), _DRY[13] / ds) + b * _threads(_noise(rng_s, len(p), with_.nm, _DRY[13] / ds))) / np.hypot(a, b)
                   + (_DRY[11] * (p - 0.45))[:, None]
                   + _DRY[35] + past)       # v3.26: more hairs carry the paint — the coverage is taken by the number of places, and not by the thickness
        if fibres:
            hairs = _fibres(float(fibres), hairs, clumps, rng_n, with_, len(p), ds)
        m_ = hairs if m_ is None else m_ + hairs
    if breakthrough:
        # item 17: the paint lies on the pile in clots — a strand of a few hairs (`_Strands`) carries it now more, now less,
        # over the length `_BREAKTHROUGH[5]` of the width of the brush and shorter (`_BREAKTHROUGH[7]`); while the tip is full this is not seen, at the end of the stock
        # a rich strand lays still, a poor one no more: the track falls apart into islands along the pass as wide as a strand or two
        rng_k = np.random.default_rng(np.random.SeedSequence(rng.bit_generator.seed_seq.entropy, spawn_key=(17,)))
        strand_clumps = _Strands(rng_k, with_.nm, with_.W / with_.nm, _BREAKTHROUGH[8])
        clumps = (_BREAKTHROUGH[4] * strand_clumps.owns(rng_k, len(p), max(_BREAKTHROUGH[5] * with_.W, 8.0) / ds)
                 + _BREAKTHROUGH[6] * strand_clumps.owns(rng_k, len(p), max(_BREAKTHROUGH[7] * with_.W, 4.0) / ds))
        clumps -= clumps.mean(axis=1, keepdims=True)           # the brush is loaded once: rich and poor strands — around its mean
        m_ = clumps if m_ is None else m_ + clumps
    if m_ is None:
        return None, tone_drop, uneven
    if breakthrough:
        rvet = Tears(m_, ic, with_, steepness, False, None)
        rvet.jerks, rvet.along_ridges, rvet.breakthrough = None, True, True
        return rvet, tone_drop, uneven
    rvet = Tears(m_, ic, with_, steepness, half_empty, rng_s, strand_clumps if half_empty else None, hairs if half_empty else None)
    rvet.jerks, rvet.on_ridge, rvet.along_ridges = jerks, on_ridge, bool(along_ridges) and not half_empty
    rvet.top = top
    rvet.reaches = reaches
    rvet.fibres = float(fibres) if fibres and half_empty else 0.0
    rvet.thicker = 1.0 + rvet.fibres * (_FIBRES[11] - 1.0)
    if rvet.fibres:
        u_kraya = at_edge(with_.center, with_.W)
        rvet.middle = 1.0 + rvet.fibres * _FIBRES[12] * (0.5 - u_kraya)
    return rvet, tone_drop, rvet.feeds(uneven)
