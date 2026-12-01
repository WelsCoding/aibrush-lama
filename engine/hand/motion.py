"""The movement of the hand (block 10 'the hand-module', Rm-1; grown out of the trials of the engine 258–263, Den
26.11 22:59 +04: 'it has to be smarter and more interesting'). A separate module: the engine (`brush/`) does not call it,
there is no physics of a pass here — only the path of the tip.

The hand gets not a path but an INTENTION: the goals (where to come), the bend of a pass, where to touch. It builds the
movement itself:

1. The throws. A pass — a chain of ballistic throws to the goals; each has a log-normal bell of the speed (the kinematic
   theory of the fast movements of a human). The next throw begins without waiting for the end of the former one: the
   more fluent the hand, the more the overlap — the corners round and cut themselves, the form changes with the tempo.
2. The body. A throw is made by a lever around the support: a 'straight' one comes out as an arc, the end is pulled where
   the lever finds it convenient; the support stands while the hand reaches, then it is moved — the series goes in
   batches.
3. The eye. A slow pass — not one throw but a chain of approaches of ~0.3 s; each aims anew from the place where the hand
   turned out to be. The unevenness of a line — from these corrections and not from an added tremble. The error of a
   throw grows with the speed: a quick pass is clean but misses; a slow one is exact but wavy.
4. The brush in the hand. The pressure — not an envelope: the landing and the lift are tied to the throw (a fluent hand
   lands and lifts on the move, a diligent one stands, presses, leads, stops), a pass 'towards oneself' is heavier than a
   pass 'away from oneself', at speed it is lighter. A flat brush is held by the hand of the hand: it turns after the pass
   only by a part — the band is now wide, now narrow.

At the output — the pieces of the touch: the points of the core (x, y, the pressure, dt_ms, the tilt°, the azimuth rad,
the turn°), mm."""
import math
from statistics import NormalDist

import numpy as np
from scipy.special import erf as _erf

DT = 0.002          # s
_Z = NormalDist().inv_cdf
_Q = 2.05           # a throw 'lasts' between the quantiles of 2 % and 98 %


def _angle(v):
    return math.atan2(v[1], v[0])


def _unit(a):
    return np.array([math.cos(a), math.sin(a)])


def _turn(v, a):
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


class Human:
    """What is constant at a hand: from which side the support is, how the bell is skewed, where it is heavier, how it holds the brush."""

    def __init__(self, seed, lefty=None):
        r = np.random.default_rng([seed, 258])
        self.seed = seed
        self.lefty = (r.random() < 0.15) if lefty is None else lefty
        ψ = math.radians(50 + 25 * r.random())                 # the support to the right and below the tip (y downwards)
        self.ψ = math.pi - ψ if self.lefty else ψ
        self.σ = 0.22 + 0.20 * r.random()                      # the skew of the bell of the speed
        self.kD = 0.03 + 0.04 * r.random()                     # the scatter of the length of a throw (per unit of fluency)
        self.kθ = math.radians(1.5 + 2.5 * r.random())         # the scatter of the direction
        self.slope = math.radians(12 * r.random() - 6)          # all the passes are slightly turned — what is the hand's own
        self.span = 0.85 + 0.27 * r.random()                 # an undershoot or an overshoot — what is the hand's own
        self.body = 0.5 + 0.5 * r.random()                     # how much a pass is an arc of the lever
        self.lever = 0.8 + 0.5 * r.random()
        self.approach = 0.22 + 0.12 * r.random()                 # s — one approach of a slow pass
        self.k_sebe = self.ψ + math.radians(30 * r.random() - 15)
        self.heaviness = 0.10 + 0.40 * r.random()                # by how much a pass towards oneself is heavier
        self.lightness = 0.10 + 0.25 * r.random()               # by how much lighter at speed
        self.pressure = 0.72 + 0.16 * r.random()
        self.grip = math.radians(40 * r.random() - 20)         # the flat one in the hand stands not exactly to the pass — by this much
        self.watches = 0.3 + 0.5 * r.random()                   # the share of the turning of the brush after the pass
        self.tempo = 0.45 + 0.45 * r.random()                   # its own fluency when the tempo is not set

    def line(self):
        return (f'the seed {self.seed}, {"lefty" if self.lefty else "right-handed"}, the support '
                f'{math.degrees(self.ψ):.0f}°, the bell σ {self.σ:.2f}, the slope {math.degrees(self.slope):+.1f}°, '
                f'the reach {self.span:.2f}, towards oneself heavier by {self.heaviness:.2f}, the brush follows '
                f'{self.watches:.2f}')


class Hand:
    def __init__(self, human, fluency, seed=0):
        self.ch_ = human
        self.b = float(human.tempo if fluency is None else fluency)
        self.r = np.random.default_rng([human.seed, seed, 7])
        self.home = None
        self.R = None
        self.where = None          # where the hand stayed after the last gesture (mm)
        self.kind = 1.0           # how much the tempo changes the form: the cutting of corners, the landing and the lift on the move (0 — not at all)
    def _duration(self, D):
        b = self.b
        return (0.15 + 0.80 * (1 - b) ** 1.6) * (max(D, 2.0) / 30.0) ** 0.35

    # ------------------------------------------------------------------ the time of a throw
    def _support(self, points):
        """The support stands while the pass is within reach; otherwise the hand is moved under the new pass."""
        P = np.asarray(points, float)
        span = float(np.max(np.hypot(*(P - P[0]).T))) if len(P) > 1 else 0.0
        R = float(np.clip(3.5 * span, 60.0, 400.0)) * self.ch_.lever
        if self.home is not None and abs(R - self.R) < 0.3 * self.R:
            if np.max(np.hypot(*(P - self.home).T)) < 0.7 * self.R:
                return False
        self.home = P[0] + self.r.standard_normal(2) * 1.5
        self.R = R
        self.C = self.home + R * _unit(self.ch_.ψ + math.radians(8) * self.r.standard_normal())
        return True

    def _convenient_end(self, A, B):
        """Where the tip will come if the pass of the same length is made by one lever around the support; the angle of the arc."""
        u = self.C - A
        R = max(np.hypot(*u), 1e-6)
        ψ = _angle(u)
        d = B - A
        D = np.hypot(*d)
        a = _angle(d) - ψ
        Δ = -(D / R) * math.sin(a)
        rr = _turn(A - self.C, Δ) * (1 - D * math.cos(a) / R)
        return self.C + rr, Δ

    # ------------------------------------------------------------------ the plan of the throws
    def gesture(self, strokes):
        """strokes: [{'points': [(x, y), …], 'curvature': [° per segment], 'accent': [0–1 per goal]}, …] — mm.
        Between the passes the hand goes through the air itself. The answer: the pieces of the touch, a list of
        arrays (x, y, the pressure, dt_ms, the tilt°, the azimuth rad, the turn°), and the air — the whole path of
        the tip (t, x, y, the pressure) for the scheme."""
        ch_, b, r = self.ch_, self.b, self.r
        throws = []           # (on, T, μ, σ, D, θmid, Δ)
        touches = []          # (t_down, t_up, the accents [(t, the force)])
        pause_support = []
        first = np.asarray(strokes[0]['points'][0], float)
        # the hand comes to the first point from the side of the support
        self._support(strokes[0]['points'])
        start = first + 14.0 * _unit(ch_.ψ + 0.4 * r.standard_normal()) if self.where is None else np.array(self.where, float)
        plan = start.copy()         # where the hand thinks it is
        fact = start.copy()         # where it really is (the sum of the throws)
        t_on = 0.0
        overlap = 0.42 * b * self.kind

        def throw(target, curvature, on, weight_eyes, v_vozduhe=False):
            nonlocal plan, fact
            believe = weight_eyes * fact + (1 - weight_eyes) * plan
            target_convenient, DELTAtelo = self._convenient_end(believe, target)
            if not v_vozduhe:
                cel_e = target + (0.05 + 0.30 * b) * ch_.body * (target_convenient - target)
            else:
                cel_e = target
            d = cel_e - believe
            D = np.hypot(*d)
            if D < 1e-6:
                plan = target.copy()
                return None
            T = self._duration(D)
            noise = 0.35 + b
            D2 = D * (ch_.span ** b) * (1 + ch_.kD * noise * r.standard_normal())
            θ = _angle(d) + ch_.slope * b + ch_.kθ * (0.9 + 0.5 * b) * r.standard_normal()
            Δ = math.radians(curvature) + 0.6 * DELTAtelo * ch_.body * (0.5 + 0.5 * b)
            half = Δ / 2
            Dd = D2 * (half / math.sin(half) if abs(half) > 1e-4 else 1.0)
            emu = T / (math.exp(_Q * ch_.σ) - math.exp(-_Q * ch_.σ))
            μ = math.log(emu)
            t0 = on - math.exp(μ - _Q * ch_.σ)
            throws.append((t0, μ, ch_.σ, Dd, θ, Δ, on, T))
            fact = fact + D2 * _unit(θ)
            plan = target.copy()
            return len(throws) - 1

        def t_sq(k, q):
            t0, μ, σ = throws[k][:3]
            return t0 + math.exp(μ + σ * _Z(q))

        for i, stroke_t in enumerate(strokes):
            P = [np.asarray(p, float) for p in stroke_t['points']]
            bends = list(stroke_t.get('curvature') or [0.0] * (len(P) - 1))
            accents = list(stroke_t.get('accent') or [0.0] * len(P))
            # a fluent hand aims past the corner (an imaginary goal): the overlap of the throws will cut the corner, and the track will come almost into it
            V = [p.copy() for p in P]
            for j in range(1, len(P) - 1):
                a, c = P[j] - P[j - 1], P[j + 1] - P[j]
                la, lc = np.hypot(*a), np.hypot(*c)
                V[j] = P[j] + 0.75 * overlap * 0.22 * 0.5 * (la + lc) * (_turn(a / la, math.radians(bends[j - 1]) / 2)
                                                                     - _turn(c / lc, -math.radians(bends[j]) / 2))
            # --- through the air to the start of the pass
            if i > 0 and self._support(stroke_t['points']):
                t_on += 0.10 + 0.25 * (1 - b) + 0.05 * r.random()
            k = throw(P[0], 0.0, t_on, 0.9 - 0.3 * b, v_vozduhe=True)
            if k is not None:
                T, Dv = throws[k][7], throws[k][3]              # from afar the hand first comes, then it lands
                t_on += T * (1 - overlap * float(np.clip(12.0 / Dv, 0.1, 1.0)))
                if np.hypot(*(P[0] - fact)) > 0.6:             # the eye brings the tip into place: a short second throw
                    k2 = throw(P[0], 0.0, t_on - 0.25 * T, 1.0 - 0.25 * b, v_vozduhe=True)
                    if k2 is not None:
                        t_on = max(t_on, t_on - 0.25 * T + throws[k2][7] * (1 - 0.6 * overlap))
                t_on += (1 - b) ** 2 * 0.12 * (0.5 + r.random())
            first_idx = last = None
            acc = []
            # --- the pass itself
            for j in range(1, len(P)):
                D = np.hypot(*(P[j] - P[j - 1]))
                T = self._duration(D)
                n = max(1, int(round(T / (ch_.approach * (1 + 1.2 * b)))))
                bend = bends[j - 1]
                for m in range(n):
                    target = V[j] if m == n - 1 else _on_arc(P[j - 1], P[j], bend, (m + 1) / n)
                    k = throw(target, bend / n, t_on, 0.9 - 0.4 * b)
                    if k is None:
                        continue
                    if first_idx is None:
                        first_idx = k
                    last = k
                    Tk = throws[k][7]
                    angle_targets = m == n - 1 and j < len(P) - 1
                    if angle_targets:                              # a goal-corner: a fluent hand cuts it, a diligent one stands at it
                        t_on += Tk * (1 - overlap * (1 - 0.7 * accents[j])) + (1 - b) ** 2 * 0.10 * (0.5 + r.random())
                    else:
                        t_on += Tk * (1 - (0.42 if m < n - 1 else overlap))
                if accents[j] > 0 and last is not None:
                    acc.append((t_sq(last, 0.9), accents[j]))
            if first_idx is None:
                continue
            if accents[0] > 0:
                acc.append((t_sq(first_idx, 0.05), accents[0]))
            stands = (1 - b) ** 2 * 0.10
            t_down = t_sq(first_idx, 0.004 + 0.07 * b ** 1.5 * self.kind) - stands * (0.6 + 0.8 * r.random())
            t_up = t_sq(last, 0.996 - 0.09 * b ** 1.5 * self.kind) + stands * (0.6 + 0.8 * r.random())
            touches.append((t_down, t_up, acc, throws[first_idx][7], throws[last][7],
                            _angle(P[1] - P[0]) - math.radians(bends[0]) / 2))
            t_on = max(t_on, t_up - 0.5 * b * 0.1) + (1 - b) * 0.08

        self.miss = float(np.hypot(*(fact - P[-1])))      # by how much the hand came past the last goal
        t_kon = max(br[0] + math.exp(br[1] + 3.2 * br[2]) for br in throws) + 0.15
        t = np.arange(min(-0.2, touches[0][0] - 0.1), t_kon, DT)
        v = np.zeros((len(t), 2))
        for t0, μ, σ, D, θ, Δ, on, T in throws:
            τ = np.maximum(t - t0, 1e-9)
            z = (np.log(τ) - μ) / σ
            Λ = np.exp(-0.5 * z * z) / (σ * math.sqrt(2 * math.pi) * τ)
            Λ[t <= t0] = 0.0
            F = 0.5 * (1 + _erf(z / math.sqrt(2)))
            F[t <= t0] = 0.0
            φ = θ + Δ * (F - 0.5)
            v[:, 0] += D * Λ * np.cos(φ)
            v[:, 1] += D * Λ * np.sin(φ)
        xy = start + np.cumsum(v, 0) * DT
        self.where = xy[-1].copy()
        speed_smooth = np.hypot(*v.T)

        # ------------------------------------------------------------------ the brush in the hand: the pressure, the tilt, the turn
        vref = 120.0
        touches_flag = np.zeros(len(t))
        accent = np.ones(len(t))
        for t_down, t_up, acc, Tp, Tk, _ in touches:
            tauv = min(0.03 + 0.05 * (1 - b) * r.random(), 0.18 * Tp)     # a short throw — and the landing is shorter
            taus = min(0.04 + 0.05 * r.random(), 0.25 * Tk)
            a = np.clip((t - t_down) / tauv, 0, 1)
            c = np.clip((t_up - t) / taus, 0, 1)
            touches_flag = np.maximum(touches_flag, (a * a * (3 - 2 * a)) * (c * c * (3 - 2 * c)))
            if b < 0.5:                                        # a diligent hand, having stood, presses down
                accent += 0.25 * (1 - 2 * b) * np.exp(-0.5 * ((t - t_down - tauv) / 0.05) ** 2)
            for ta, force in acc:
                accent += 0.5 * force * np.exp(-0.5 * ((t - ta) / 0.06) ** 2)
        stroke_t_angle = np.arctan2(v[:, 1], v[:, 0])
        goes = speed_smooth / (speed_smooth + 15.0)
        pressure = ch_.pressure * (1 + ch_.heaviness * np.cos(stroke_t_angle - ch_.k_sebe) * goes)
        pressure *= 1 - ch_.lightness * np.clip(speed_smooth / (2.5 * vref), 0, 1) * 0.8
        pressure *= accent
        kernel = np.exp(-0.5 * (np.arange(-30, 31) * DT / 0.012) ** 2)
        pressure = np.convolve(pressure, kernel / kernel.sum(), 'same')
        pressure = np.clip(pressure * touches_flag, 0, 1)
        # the direction of the pass, smoothed and without jumps where the hand almost stands
        ux = np.convolve(v[:, 0], kernel / kernel.sum(), 'same')
        uy = np.convolve(v[:, 1], kernel / kernel.sum(), 'same')
        # the brush at the touch: towards the start of the pass the hand sets it along the pass (with its own error); the
        # strands trail after the pass with a lag; the hand turns a flat brush after the pass only by a part — on a turn
        # the band narrows or widens
        dir_ = np.arctan2(uy, ux)
        brush_angle = dir_.copy()
        for t_down, t_up, _, _, _, θ0 in touches:
            idx = np.nonzero((t >= t_down - 0.06) & (t <= t_up + 0.06))[0]
            if not len(idx):
                continue
            txt = θ0
            for i in idx:
                if math.hypot(ux[i], uy[i]) > 4.0 and t[i] >= t_down:
                    target = math.atan2(uy[i], ux[i])
                    txt += ((target - txt + math.pi) % (2 * math.pi) - math.pi) * min(1.0, DT / 0.03)
                dir_[i] = txt
            stands_so = θ0 + ch_.grip + math.radians(5) * r.standard_normal()
            brush_angle[idx] = stands_so + ch_.watches * (dir_[idx] - θ0)
        tilt_val = 12 + 28 * np.clip(speed_smooth / (2 * vref), 0, 1)
        dt = np.full(len(t), DT * 1000)
        all_items = np.column_stack([xy, pressure, dt, tilt_val, dir_, np.degrees(brush_angle) + 90.0])

        pieces = []
        on = pressure > 0.02
        i = 0
        while i < len(t):
            if not on[i]:
                i += 1
                continue
            j = i
            while j < len(t) and on[j]:
                j += 1
            a, c = max(i - 1, 0), min(j + 1, len(t))
            if c - a >= 4:
                pieces.append(all_items[a:c].copy())
            i = j
        return pieces, np.column_stack([t, xy, pressure])


def _on_arc(A, B, curvature, share):
    """A point on the arc from A to B with the tangent turned by `curvature`° (0 — a straight line)."""
    Δ = math.radians(curvature)
    if abs(Δ) < 1e-4:
        return A + (B - A) * share
    chord = B - A
    L = np.hypot(*chord)
    R = L / (2 * math.sin(Δ / 2))
    θ0 = _angle(chord) - Δ / 2                   # the tangent at the start
    C = A + R * _unit(θ0 + math.pi / 2)
    return C + _turn(A - C, Δ * share)


def intention(strokes, step=1.0):
    """The intention as it is — polylines by the goals and the arcs (mm), for the cell 'without the hand'."""
    out = []
    for stroke_t in strokes:
        P = [np.asarray(p, float) for p in stroke_t['points']]
        bend = list(stroke_t.get('curvature') or [0.0] * (len(P) - 1))
        Q = [P[0]]
        for j in range(1, len(P)):
            n = max(2, int(np.hypot(*(P[j] - P[j - 1])) * (1 + abs(bend[j - 1]) / 90) / step))
            Q += [_on_arc(P[j - 1], P[j], bend[j - 1], (m + 1) / n) for m in range(n)]
        out.append(np.array(Q))
    return out


def to_points(piece, px_mm):
    """A piece of a touch (mm) -> the points of the core in px; points nearer than 0.4 px merge (the time adds up, the pressure — the larger one)."""
    P = np.array(piece, float)
    P[:, :2] *= px_mm
    out = [P[0].tolist()]
    for q in P[1:]:
        if math.hypot(q[0] - out[-1][0], q[1] - out[-1][1]) < 0.4:
            out[-1][3] += q[3]
            out[-1][2] = max(out[-1][2], q[2])
            continue
        out.append(q.tolist())
    return out
