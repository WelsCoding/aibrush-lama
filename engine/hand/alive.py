"""A hand with a live state (Den 26.11 23:18 +04: 'and + a dependence on something else … the second, with a chance
to order, but not up to 100 % … an apple.. 5 times in a row'). Block 10 'the hand-module', Rm-1: the module is separate,
the engine does not call it.

There is no seed of a pass. There is a human (what is constant) and a state that goes from pass to pass and from picture
to picture:

  the time    — the warm-up (the first passes are stiff), the fatigue (accumulates with the path and the pressure, goes
                away at a pause), the attention (wanders slowly by itself, as at a human);
  the canvas  — what really lay down: a miss past the goal, a dry torn track, paint run out;
  the task    — the tolerance of a goal and the length of a pass (an exact place — slowly), the role of a pass, whether
                the gesture is familiar (a repeat is bolder);
  the luck    — the confidence grows from the hits and falls from the misses; after a miss the hand is more careful;
  the paint   — a fed brush goes bolder and heavier, a hungry one presses itself down; when to go to the palette the hand
                decides;
  the pose    — far from the convenient place the hand is less exact.

The hand chooses the tempo itself; an order ('faster', 'slower') it carries out by a part — how much depends on the
state."""
import copy
import math

import numpy as np

from .motion import Hand, to_points  # noqa: F401


class State:
    def __init__(self, human, grain):
        self.r = np.random.default_rng([human.seed, grain, 259])
        self.warmup = 0.15
        self.fatigue = 0.0
        self.attention = 0.0            # −1…1, wanders by itself — the sum of three waves: over a dozen, a hundred and a thousand passes
        self.waves = [0.0, 0.0, 0.0]
        self.boredom = 0.0               # grows at the same passes in a row, is knocked off by a change of the gesture and by a miss
        self.courage = 0.0               # grows at a series of hits: the hand risks until it misses
        self.day = 0.0                # the mood of a session: its own at every sitting down
        self.session = 1
        self.s_nachala_seansa = 0
        self.confidence = 0.55
        self.acquaintance = 0                # how many times in a row the same gesture
        self.previous = None
        self.slope = 0.0               # the slow drift of the habits of the hand
        self.span = 0.0
        self.after_miss = 0.0
        self.after_refill = 0.0
        self.stroke_count = 0

    def step_time(self, path_mm, pressure):
        r = self.r
        self.warmup += (1 - self.warmup) * 0.05
        self.fatigue = min(1.0, self.fatigue + path_mm * (0.4 + pressure) * 0.00004)
        for i, (retains, push) in enumerate([(0.88, 0.22), (0.988, 0.085), (0.9988, 0.030)]):
            self.waves[i] = retains * self.waves[i] + push * r.standard_normal()
        self.attention = float(np.clip(sum(self.waves) + self.day - self.boredom, -1.5, 1.5))
        self.s_nachala_seansa += 1
        self.slope = 0.96 * self.slope + math.radians(0.8) * r.standard_normal()
        self.span = 0.96 * self.span + 0.012 * r.standard_normal()
        self.after_miss *= 0.6
        self.after_refill *= 0.4
        self.stroke_count += 1

    def pause(self, force=1.0):
        """It went away from the canvas: the fatigue recedes, the warm-up is partly lost, the attention is shaken up."""
        self.fatigue *= 1 - 0.55 * force
        self.warmup *= 1 - 0.35 * force
        self.waves[0] = 0.6 * self.r.standard_normal()
        self.boredom *= 1 - 0.8 * force
        self.acquaintance = 0

    def novyi_seans(self):
        """The hand went away for long and came back: fresh, cooled, with another mood."""
        self.fatigue *= 0.1
        self.warmup = 0.2
        self.day = 0.22 * float(self.r.standard_normal())
        self.waves[0] = self.waves[1] = 0.0
        self.boredom = self.courage = 0.0
        self.acquaintance = 0
        self.session += 1
        self.s_nachala_seansa = 0

    def snapshot(self):
        return dict(warmup=self.warmup, fatigue=self.fatigue, attention=self.attention,
                    confidence=self.confidence, boredom=self.boredom, courage=self.courage, session=self.session)


class Drift:
    """The memory of the eye about where the passes have already gone on the canvas (Rm-2). A human lays a pass not by the
    ruler of the canvas but towards what already lies: if the former passes of this place lay half a millimetre to the
    left of the intended one, the next one aims there too. That is why the common drift of a pass (the mean of its
    drift) is taken by a part `share` from the drift of the passes already lying under it, and only the rest is its own;
    the form of a pass (an arc, a cut corner, an undershoot) stays its own. Without this the neighbouring passes go
    apart, and the lower layer shows through the gaps between them. The grid — cells of `cell` mm; the first pass of a
    place sets its drift itself."""

    def __init__(self, cell=5.0, share=0.7, memory=0.3):
        self.cell, self.share, self.memory, self.field = float(cell), float(share), float(memory), {}

    def __call__(self, points, own):
        """points — the path of a pass, mm (n, 2); `own` — the mean drift of the pass, mm (dx, dy). The answer — the mean
        drift with the correction of the eye."""
        boxes = set(map(tuple, np.floor(np.asarray(points, float)[:, :2] / self.cell).astype(int).tolist()))
        were = [self.field[ya] for ya in boxes if ya in self.field]
        own = np.asarray(own, float)
        if were:
            own = self.share * np.mean(were, axis=0) + (1 - self.share) * own
        for ya in boxes:
            was = self.field.get(ya)
            self.field[ya] = own if was is None else (1 - self.memory) * was + self.memory * own
        return own


class Livehand:
    def __init__(self, human, grain=0, force=1.0):
        self.ch0 = human
        self.force = float(force)      # how much the hand is seen: 0 — the path almost as intended, 1 — in full force
        self.with_ = State(human, grain)
        self.hand = Hand(human, human.tempo, seed=grain)
        self.hand.r = self.with_.r                       # one stream of chance for the whole life of the hand: the seed does not come back
        self.journal = []
        self.drag = Drift()                           # where the passes have already gone on the canvas — the eye aims at what lies there

    # ------------------------------------------------------------------ the choice of the tempo
    def tempo(self, stroke_t, paint, order=None):
        with_, ch_ = self.with_, self.ch0
        P = np.asarray(stroke_t['points'], float)
        D = float(np.sum(np.hypot(*np.diff(P, axis=0).T))) if len(P) > 1 else 1.0
        tolerance = float(stroke_t.get('tolerance', 3.0))
        difficulty = math.log2(D / tolerance + 1.0)                    # the longer the pass and the narrower the goal, the slower
        gesture = stroke_t.get('role')                                      # the same subject with the same brush — the same gesture
        with_.acquaintance = with_.acquaintance + 1 if gesture == with_.previous else 0
        if gesture == with_.previous:
            with_.boredom = min(1.0, with_.boredom + 0.006)                    # the same thing in a row — the hand goes on the automatic
        else:
            with_.boredom *= 0.55
        with_.previous = gesture
        interest = float(stroke_t.get('interest', 0.5))                   # an important place — the hand is collected, a background — free
        b = (ch_.tempo + 0.22 * (with_.warmup - 0.6) + 0.35 * (with_.confidence - 0.6) - 0.25 * with_.fatigue
             + 0.10 * with_.attention - 0.13 * (difficulty - 2.3) + 0.035 * min(with_.acquaintance, 6)
             - 0.30 * with_.after_miss + 0.10 * with_.after_refill
             + 0.12 * with_.boredom + 0.15 * with_.courage - 0.22 * (interest - 0.5))
        if paint is not None and paint < 0.25:
            b -= 0.10                                              # one cannot swing wide with a hungry brush
        own = float(np.clip(b, 0.03, 0.97))
        if order is None:
            return own, own, None
        listens = float(np.clip(0.72 - 0.25 * with_.fatigue + 0.08 * with_.attention + 0.10 * (with_.confidence - 0.6), 0.35, 0.88))
        return float(np.clip(own + listens * (order - own), 0.03, 0.97)), own, listens

    # ------------------------------------------------------------------ one pass
    def stroke_t(self, stroke_t, paint=None, order=None, brake=0.0, exacter=1.0, easier=1.0):
        """The answer: the pieces of the touch (mm) and a record about the pass. `paint` — how much is left on the brush
        (0–1) or None."""
        with_, ch0 = self.with_, self.ch0
        b, own, listens = self.tempo(stroke_t, paint, order)
        b = float(np.clip(b - brake, 0.03, 0.97))
        ch_ = copy.copy(ch0)
        pose = 0.0
        if self.hand.home is not None:
            pose = float(np.clip(np.hypot(*(np.asarray(stroke_t['points'][0], float) - self.hand.home)) / max(self.hand.R, 1.0), 0, 1.5))
        interest = float(stroke_t.get('interest', 0.5))
        noise = ((1.35 - 0.5 * with_.warmup) * (1 + 0.8 * with_.fatigue) * (1 - 0.15 * with_.attention) * (1 + 0.35 * pose)
               * (1 + 0.6 * with_.boredom) * (1 + 0.5 * with_.courage) * (1.3 - 0.6 * interest))
        k = self.force
        ch_.kD, ch_.kθ = ch0.kD * noise * exacter * k, ch0.kθ * noise * exacter * k
        ch_.slope = (ch0.slope + with_.slope) * k
        ch_.span = 1.0 + (ch0.span + with_.span - 1.0) * k
        ch_.body = ch0.body * k
        ch_.heaviness, ch_.lightness = ch0.heaviness * (0.4 + 0.6 * k), ch0.lightness * (0.4 + 0.6 * k)
        ch_.grip = ch0.grip * k
        ch_.watches = 1.0 - (1.0 - ch0.watches) * k
        heavy = 1 + 0.12 * with_.fatigue + 0.10 * with_.after_refill
        if paint is not None:
            heavy *= 1 + 0.18 * max(0.0, 0.35 - paint) / 0.35       # a hungry brush is pressed down
        ch_.pressure = min(0.97, ch0.pressure * heavy * easier * float(stroke_t.get('pressure', 1.0)))
        self.hand.ch_, self.hand.b = ch_, b
        self.hand.kind = math.sqrt(max(k, 0.0))                     # at a small force the tempo hardly changes the form of a pass
        pieces, path = self.hand.gesture([stroke_t])
        target = np.asarray(stroke_t['points'][-1], float)
        if pieces:
            end = pieces[-1][-1, :2]
            start_val = pieces[0][0, :2]
            L = float(sum(np.sum(np.hypot(*np.diff(k_[:, :2], axis=0).T)) for k_ in pieces))
            p = float(np.mean(np.concatenate([k_[:, 2] for k_ in pieces])))
        else:
            end = start_val = target
            L, p = 0.0, 0.0
        miss = self.hand.miss                                   # the hand itself came past the goal (a lift on the move is not a miss)
        with_.fatigue = min(1.0, with_.fatigue + 0.00012 * interest)        # being collected tires one even without a path
        rec = dict(b=b, own=own, listens=listens, miss=miss, tolerance=float(stroke_t.get('tolerance', 3.0)), interest=interest,
                   role=stroke_t.get('role'), path=L, pressure=p, **with_.snapshot())
        self.journal.append(rec)
        with_.step_time(L, p)
        return pieces, rec

    def estimate(self, stroke_t, paint=None):
        """Its own tempo for this pass without beginning it (the hand decides whether to merge the passes or split them)."""
        zn, pr = self.with_.acquaintance, self.with_.previous
        own = self.tempo(stroke_t, paint)[1]
        self.with_.acquaintance, self.with_.previous = zn, pr
        return own

    def phrase(self):
        """How many passes in a row until a look at the whole: an enthusiastic and confident hand drags longer."""
        return int(np.clip(round(4.5 + 1.5 * (self.with_.confidence - 0.6) * 4 - 1.0 * self.with_.attention + self.with_.r.standard_normal()), 3, 7))

    def moved_away(self):
        """A look at the whole between the phrases: a short breather, the attention collects itself."""
        self.with_.fatigue *= 0.97
        self.with_.attention = 0.7 * self.with_.attention + 0.25
        self.with_.acquaintance = max(0, self.with_.acquaintance - 2)

    # ------------------------------------------------------------------ what the hand learned from the canvas
    def saw(self, rec, closed=None, remaining=None, picked_up=False):
        """After a pass the eye sees the track: whether it hit, whether the paint lay down. From this — the confidence and
        the next pass."""
        with_ = self.with_
        # the luck — against its own usual: the hand judges a pass by how it comes out now, and not by a ruler
        ob = getattr(with_, 'usual_miss', None)
        ob = rec['miss'] if ob is None else ob
        bad = rec['miss'] > max(2.0 * ob, 0.05) or rec['miss'] > rec['tolerance']
        luck = 1.0 - min(rec['miss'] / max(2.5 * ob, 0.05), 1.0)
        with_.usual_miss = 0.97 * ob + 0.03 * rec['miss']
        if closed is not None and closed < 0.45:
            luck *= 0.6                                           # the track came out torn
        with_.confidence += 0.22 * (luck - with_.confidence)
        rec['bad'] = bad
        if bad:
            with_.after_miss = 1.0
            with_.courage = 0.0                                          # a miss sobers one up and wakes one up
            with_.boredom *= 0.3
        elif with_.confidence > 0.55:
            with_.courage = min(1.0, with_.courage + 0.008)
        if picked_up:
            with_.after_refill = 1.0
        rec.update(luck=luck, closed=closed, remaining=remaining, picked_up=picked_up)

    def time_step_away(self):
        """The hand decides itself to end the session: it is tired (the threshold is its own at the day) and has worked at
        least a hundred passes."""
        with_ = self.with_
        return with_.s_nachala_seansa > 300 and with_.fatigue > 0.5 + 0.5 * with_.day + 0.1 * with_.attention

    def threshold_refill(self):
        """When to go to the palette — it is its own at the hand and by the state: an attentive one picks up earlier, an
        enthusiastic one drags it dry."""
        return float(np.clip(0.26 + 0.10 * self.with_.attention - 0.10 * self.with_.acquaintance / 6 + 0.08 * self.with_.fatigue, 0.08, 0.5))
