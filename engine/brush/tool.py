"""The brush as a tool: the preset, the load, the paint picked up; the parsing of a colour from a call."""
import json
import os
from dataclasses import dataclass, fields, asdict

import numpy as np

from .fast import clamp



from .numbers import _HALF_FILM, _DRY
from . import numbers as CH_

LOADS = {'wipe_down': 0.10, 'normal': 0.28, 'impasto_paint': 0.90, 'dry': _DRY[0]}   # 'dry' (p. 10, tool 2) — a half-empty brush: `laying`, `numbers._DRY`


def scale_thickness(width):
    """A narrow brush carries less: the thickness of the film goes as the width to the power 0.8 (1 at 40 px). For a brush
    narrower than `_HALF_FILM` px (p. 10) the film no longer thins: a thin brush lays paint with its tip, its layer is
    that of a brush of this width, otherwise a trace of 3–6 px over wet drowns in the paint that lies there."""
    return (max(float(width), _HALF_FILM) / (40.0 * CH_._MM)) ** 0.8      # D-8: 40 px and the floor — px of a canvas of 8 px/mm (`mm.in_mm`)


def _after_strokes(k_, field):
    """The field of the brush the stroke writes: if the strokes of this brush are still being computed on cores — compute them first."""
    d_ = k_.__dict__
    waits = d_.get('_waits_cores')
    if waits is not None:
        waits.k_kisti(k_)
    return d_.get(field + '·')


def wet_field(k_, field):
    """The same field as it lies, without computing the strokes on cores (a mark of a stroke of the queue may stand in it) — for `cores.py` and the journal."""
    return k_.__dict__.get(field + '·')


@dataclass
class Brush:
    name: str = 'brush'
    shape: str = 'flat'            # 'flat' | 'round' | 'palette_knife'
    width: float = 32.0              # px, the width of the trace at full pressure
    load: object = 'normal'      # 'wipe_down' | 'normal' | 'impasto_paint' or a number: the thickness of the film at a width of 40 px
    thickness: float = 1.0              # a multiplier to the thickness from the load (left from version 1)
    step: float = 2.5                  # px between the leading hairs (the step of the grooves), on average
    irregularity_step: float = 0.46     # the spread of the step (log-normal); 0 — a comb
    rows: int = 3                     # rows of pile: more — finer grooves (the back rows smooth them out)
    spread_lengths: float = 0.34        # by what share of the pressure a short strand touches later than a long one
    spread_stiffness: float = 0.45   # the spread of the pressure of the tips: the depth of the grooves differs because of it
    supply: float = 14.0               # for how many widths of the brush the paint lasts
    viscosity: float = 0.6             # 0..1: the depth of the grooves, the clot on the lift, the drop of the yield with speed
    pick_share: float = 0.5               # 0..1: what share of the wet paint under it a hair picks up
    hiding: float = 1.0         # >1 — it covers with a thinner layer
    lag: float = 0.55          # the turn of a flat brush lags by this many widths of the path
    flattening: float = 0.5       # the share of the width of the trace at zero pressure
    clumps: float = 0.6               # 0..1: how far the strands live apart (tufts, tails of different length)
    spread_tone: float = 1.0         # paint not mixed through: 1 — neighbouring strands diverge by 3–6 levels of lightness
    tone_brushes: float = 0.0            # 11a/11b: 0 (the default) — the mean tone over the brush equals the paint picked up; 1 — the whole portion is also lighter or darker than what was picked up (σ 7 %, up to 17 %), ask for it explicitly
    dryness: float = 0.0              # the shift of the threshold of the dry brush: 0 — loaded, 0.3 — half-dry
    roller: float = 0.6                # a roller on one side of an impasto stroke and a clot on the lift
    carry: float = 1.0                # for how many widths the brush carries the paint it picked up
    vagrants: float = 0.0              # (not used in version 2; kept so that the old presets read)
    touch: float = 1.0              # a flat brush: 1 — flat (the whole width even at a light pressure), 0 — on the edge/at a corner
    width_mm: object = None          # p. 9: the width in mm — then `width` is taken from it by the px_on_mm of the canvas; None — in px
    step_mm: object = None             # p. 9: the step of the leading hairs in mm; None — `step` in px (not scaled)
    point: float = 1.0               # p. 12: a narrow brush (up to 12 px, fading out by 16 px) is gathered into a sharp tip: the trace follows the pressure, the ends as a wedge (a blade of grass, a line); 0 — bristles in a ferrule: even a narrow one lies flat with itswhole width, a series of overlapping passes comes together into a mass (the preset `flat`)
    irregularity_supply: float = 1.0    # K8.3: how unevenly the paint on a hair lies along the pass (`groove.uneven_supply`): bristle — 1; the soft long hair of a liner picks it up evenly — the trace does not tear and does not thin over a hundred px
    border: float = 0.0                # p. 10, tool 4: a soft brush — the share of the width on each side where the hair towards the rim of the tuft is shorter, sparser and poorer in paint (`soft.py`); 0 — bristle, as before
    tuft_mm: object = None           # D-7: the thickness of the tuft of a flat brush, mm: on the edge (`touch` 0) the trace is a stripe of this thickness; None — by the width of the brush (`laying.thickness_tuft`: 0.225 of the width, 0.5–3 mm); 0 — no thickness (as before D-7)
    tufts: float = 0.0             # K-14b: the share of the width of the brush without hair (0–0.9): the pile stands in tufts with nothing between them — the pass lays not a stripe but the lines of the tufts, each with its own length, load and stiffness (a fan brush, a ragged one); 0 — solid pile, as before
    tuft_ridges: float = 1.0              # K-14b: how many ridges of pile per tuft on average (works with `tufts`): 1 — a tuft of one ridge, a line as wide as `step`; 4 — a clump of an old brush
    fan: float = 0.0                 # K-14b: the pile is spread as a fan — the tips stand in an arc: the middle of the brush protrudes beyond the edges by this share of the width (a fan brush — 0.15–0.25); the start and the end of the trace and the print of a dab go in an arc; 0 — the tips in a line, as before

    def __setattr__(self, name, v):
        """The edit of a field of the brush (`b.spread_tone = 0.3`) — of a known one only: a typo is an error with the nearest
        name (E-7), not a new attribute that neither the stroke nor the journal sees. Own things (`_left`, `_paint`…) —
        with an underscore."""
        if not name.startswith('_') and name not in _FIELDS_BRUSHES:
            raise AttributeError(f'brush: {hint(name, _FIELDS_BRUSHES)} (the fields — `python -m brush.reference brush`)')
        object.__setattr__(self, name, v)

    # 2b: what a stroke leaves in the brush (picked up, loaded, the balance). A stroke on cores (`cores.py`) is computed
    # after the call: reading such a field first computes the strokes of this brush — from outside the brush is always
    # the same as on a single core
    _left = property(lambda self: _after_strokes(self, '_left'), lambda self, v: self.__dict__.__setitem__('_left·', v))
    _picked = property(lambda self: _after_strokes(self, '_picked'), lambda self, v: self.__dict__.__setitem__('_loaded·', v))
    _balance = property(lambda self: _after_strokes(self, '_balance'), lambda self, v: self.__dict__.__setitem__('_balance·', v))

    def __post_init__(self):
        self._left = None          # what is left on the tips after the last stroke: (K/S by spots, whether there is any)
        self._paint = None           # the paint picked up: (a list of (linear RGB, a share), the layout)
        self._pick = None            # how it was picked up: (the colour of the call, the layout, the same `_paint` object) — for the journal (A-1)

    # ---------------------------------------------------------------- files
    @classmethod
    def from_file(cls, path, **replacements):
        if not os.path.exists(path):
            nearby = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), path)
            if os.path.exists(nearby):
                path = nearby
        with open(path, encoding='utf-8') as f:
            d_ = json.load(f)
        d_.update(replacements)
        return cls.from_dict(d_)

    @classmethod
    def from_dict(cls, d_):
        names = {f.name for f in fields(cls)}
        excess = set(d_) - names
        if excess:
            raise ValueError('unknown parameters of the brush: ' + '; '.join(hint(l_, names) for l_ in sorted(excess)))
        return cls(**d_)

    def v_fail(self, path):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)

    def with_(self, **replacements):
        """A copy of the brush with other parameters. The copy is clean: the picked-up paint does not go over."""
        d_ = asdict(self)
        d_.update(replacements)
        return type(self).from_dict(d_)

    # ------------------------------------------------------- the paint on the brush
    def wipe(self):
        """Wipe the brush on a rag: the next stroke will start with clean paint (there is nothing picked up on the tips). For a
        brush with live paint (D-1, `pick(color, amount)`) the rag takes the paint too: all of it from the tips, most of
        it out of the pile (`numbers._LOAD`): the next pass is poor, a wipe-down."""
        self._left = None
        self.__dict__['_wipes'] = self.__dict__.get('_wipes', 0) + 1     # for the journal: wiped after a pass (Nt-4, the tail of Nt-3)
        kr = self._paint
        if isinstance(kr, Loaded):
            self._change(kr.after('wipe', kr.supply * CH_._LOAD[1], kr.drop * 0.0))
        return self

    def wash(self):
        """D-1: rinse the brush — clean and empty: neither picked up nor picked; a stroke without colour — after `pick`."""
        self._left = self._paint = self._pick = None
        self._washed = True              # for the journal: the next picking of live paint — after the rinse (the line "rinse")
        return self

    def pick(self, color, amount=None, layout='bands'):
        """Take paint (sRGB 0..255 or a list [(rgb, a share), ...]) over what is left on the tips. A stroke without colour
        (`color=None`) paints with what was picked.

        `amount` (D-1) — how much paint was taken, in shares of a full brush: 1 — the brush is full, 0.5 — half. A full
        brush is the same volume of paint however the pass lays it (D-1-2; a fresh brush of a pass with a colour in the
        call is picked with the random of the pass — around the same volume). With an amount the paint on the brush is
        live: a pass without colour spends it, the next one starts from the remainder — the brush empties pass by pass,
        the trace grows poorer and tears; how much is left — `b.remaining` and the field `remaining` of the response of a
        stroke. None — as before: the brush is full on every pass. The name of a mix of the palette — `c.pick(b, 'name',
        …)`."""
        from .paint import to_linear
        if isinstance(amount, str):       # the former call `pick(colour, 'mix')`: the second argument was the layout
            amount, layout = None, amount
        pair = (parse_color(color, to_linear), layout)
        if amount is not None:
            q = float(amount)
            if not 0.0 < q <= 1.0:
                raise ValueError(f'pick: the amount {amount} — a share of a full brush, more than 0 and no more than 1 (None — the brush is full on every pass)')
            pair = Loaded(pair, np.full(CH_._BASKETS, q), np.full(CH_._BASKETS, min(q / CH_._LOAD[0], 1.0)),
                            ((('rinse',),) if self.__dict__.get('_washed') and self._left is None else ()) + (('load', q),))
        self.__dict__.pop('_washed', None)
        self._paint = pair
        self._pick = (color, layout, self._paint)
        return self

    @property
    def remaining(self):
        """D-1: how much of the paint picked is left in the pile, in shares of a full brush (0–1); None — the paint is not live
        (`pick` without an amount: the brush is full on every pass) or nothing was picked."""
        kr = self._paint
        return round(float(kr.supply.mean()), 4) if isinstance(kr, Loaded) else None

    def _change(self, new_drop):
        """D-1: what is on the brush became other (a pass spent it, a rag took it) — the picking stays the same picking."""
        if self._pick is not None and self._pick[2] is self._paint:
            self._pick = (self._pick[0], self._pick[1], new_drop)
        self._paint = new_drop

    def _remember(self, spots, coef_drop):
        """What is left on the tips — into the memory of the brush (the next stroke will start with it). `spots` — the place of
        a ridge across the brush in shares of the width (−0.5…0.5), `coef_drop` — the K/S of the drops of the ridges.
        Carried over from `laying.py` as it was."""
        from .numbers import _BASKETS
        spot = clamp(((spots + 0.5) * _BASKETS).astype(np.intp), 0, _BASKETS - 1)
        coef_drop = np.asarray(coef_drop, np.float64)       # E-3: `np.bincount` — the same sums in the same order as `np.add.at`
        C = coef_drop.shape[1]
        ks_ost = np.bincount((spot[:, None] * C + np.arange(C)).ravel(), coef_drop.ravel(), _BASKETS * C).reshape(_BASKETS, C)
        est_ost = np.bincount(spot, None, _BASKETS).astype(np.float64)
        empty = est_ost == 0
        if empty.any():
            near = np.abs(np.arange(_BASKETS)[:, None] - np.nonzero(~empty)[0][None, :]).argmin(axis=1)
            ks_ost[empty] = ks_ost[~empty][near[empty]]
            est_ost[empty] = est_ost[~empty][near[empty]]
        self._left = (ks_ost / est_ost[:, None], np.ones(_BASKETS))

    def copy(self):
        """A copy with what is on the brush (picked up, picked): a stroke with the copy does not soil this brush (a test, processes)."""
        import copy
        n_ = self.with_()
        n_._left = copy.deepcopy(self._left)
        n_._paint = copy.deepcopy(self._paint)
        if self._pick is not None and self._pick[2] is self._paint:
            n_._pick = (self._pick[0], self._pick[1], n_._paint)
        return n_

    def v_pikselyah(self, px_on_mm):
        """The brush in canvas px at a scale of px_on_mm (p. 9). Without sizes in mm — itself; otherwise — a copy with `width`
        and `step` in px and with the same on the tips (what the copy picks up, `Canvas.stroke` brings back here)."""
        if self.width_mm is None and self.step_mm is None:
            return self
        if px_on_mm is None:
            raise ValueError('a brush in mm: the canvas has no px_on_mm set')
        z_ = {'width_mm': None, 'step_mm': None}
        if self.width_mm is not None:
            z_['width'] = float(self.width_mm) * float(px_on_mm)
        if self.step_mm is not None:
            z_['step'] = float(self.step_mm) * float(px_on_mm)
        n_ = self.with_(**z_)
        n_._left, n_._paint = self._left, self._paint      # D-1: and the live paint — the same (`Loaded`)
        return n_

    def dirty(self):
        return self._left is not None

    def thickness_film(self, load=None):
        """The thickness of the film of a full stroke with this brush, in units of h."""
        n_ = self.load if load is None else load
        if isinstance(n_, str):
            if n_ not in LOADS:
                raise ValueError(f'the load: {sorted(LOADS)} or a number, not {n_!r}')
            n_ = LOADS[n_]
        # p. 10: the floor of the film — for thin paint (no thicker than "normal"); the impasto of a narrow brush goes by the width, as before
        along_width = (max(float(self.width), CH_._MM) / (40.0 * CH_._MM)) ** 0.8
        return float(self.thickness) * max(float(n_) * along_width, min(float(n_), LOADS['normal']) * scale_thickness(self.width))

    def picked_up(self, load=None):
        """P. 13c: how full the brush is — the load itself as a number (with the multiplier `thickness`). For a brush from
        `_HALF_FILM` px and for thin paint (down to "normal") this is the same as the film in shares of
        `scale_thickness`; for thick paint on the brush it is already more: a narrow brush lays a thinner film, yet it is
        as full as a wide one."""
        n_ = self.load if load is None else load
        return float(self.thickness) * float(LOADS[n_] if isinstance(n_, str) else n_)


_FIELDS_BRUSHES = frozenset(f.name for f in fields(Brush))


def hint(name, known):
    """E-7: "there is no field lvel, could it be level?" — the nearest known name, if there is one."""
    import difflib
    b_ = difflib.get_close_matches(str(name), sorted(known), n=1, cutoff=0.6)
    return f'there is no field {name}' + (f', could it be {b_[0]}?' if b_ else '')


def _number(v):
    return isinstance(v, (int, float, np.integer, np.floating))


def parse_color(color, to_linear):
    """One paint (r, g, b) or a list [(rgb, a share), ...] -> a list of (linear RGB (3,), a share), the shares summing to 1."""
    c_ = list(color)
    if len(c_) == 0:
        raise ValueError('color: empty')
    if _number(c_[0]):
        if len(c_) != 3:
            raise ValueError('color: three numbers are needed (r, g, b) or a list [(rgb, a share), ...]')
        paints = _with_kind([(np.asarray(to_linear(c_), dtype=np.float64), 1.0)], [getattr(color, 'turbidity', 1.0)])
        if getattr(color, 'kind', None) == 'medium':
            paints.medium = True          # F-2: a film without pigment — it has no mix of strands (`Canvas._put`)
        return paints
    paints, turbid, medium = [], [], []
    for src in c_:
        eh = list(src)
        if len(eh) == 2 and not _number(eh[0]):
            rgb, share = eh
        elif len(eh) == 4:
            rgb, share = eh[:3], eh[3]
        elif len(eh) == 3:
            rgb, share = src, 1.0         # the debt Nt-5: paint without a share — itself (a `Paint` with a kind), not a list of numbers
        else:
            raise ValueError('color: an element of the list — (rgb, a share), [r, g, b, a share] or [r, g, b]')
        if float(share) > 0:
            paints.append((np.asarray(to_linear(list(rgb)), dtype=np.float64), float(share)))
            turbid.append(getattr(rgb, 'turbidity', 1.0))
            medium.append(getattr(rgb, 'kind', None) == 'medium')
    if not paints:
        raise ValueError('color: all the shares are zero')
    total = sum(d_ for _, d_ in paints)
    paints = _with_kind([(c, d_ / total) for c, d_ in paints], turbid)
    if any(medium):
        paints.without_pigment = tuple(medium)  # Nt-5: a medium in the picking — `palette.mix` takes it as a thinner, not as white paint
    return paints


class Loaded(tuple):
    """D-1: the live paint on the brush — the same pair (the paints, the layout) as `Brush._paint`, and how much of it: the
    supply — the paint in the pile by spots across the brush (`_BASKETS` spots), the drop — on the tips; both — in
    shares of the volume of a full brush (`laying._full_brush`: it does not depend on the pass and its random, D-1-2). A
    pass without colour starts from them and leaves new ones (`laying._from_load`, `_into_load`). `deeds` — what was done
    to the brush after the last pass (for the journal): ('load', the amount), ('wipe',); `from_` — from which load they
    were started."""

    def __new__(cls, pair, supply=None, drop=None, deeds=(), from2=None):
        resp_ = tuple.__new__(cls, pair)
        if supply is not None:
            resp_.supply, resp_.drop, resp_.deeds, resp_.from2 = np.asarray(supply, np.float64), np.asarray(drop, np.float64), tuple(deeds), from2
        return resp_

    def after(self, case, supply, drop):
        """The same paint with another amount. `deed` None — a pass (the deeds from a clean slate), otherwise — the name of a deed of the brush."""
        if case is None:
            return Loaded(tuple(self), supply, drop)
        return Loaded(tuple(self), supply, drop, self.deeds + ((case,),), self.from2 if self.deeds else self)

    def __deepcopy__(self, memo):
        import copy
        return Loaded(copy.deepcopy(tuple(self), memo), self.supply.copy(), self.drop.copy(), self.deeds, None)


class _Paints(list):
    """The paints of the picking with a kind (p. 10, tool 3): `turbidity` — averaged by the shares (the picking on the brush mixes into one film)."""


def _with_kind(paints, turbid):
    if all(m >= 1.0 for m in turbid):
        return paints                       # the covering ones — as before, a simple list
    k_ = _Paints(paints)
    k_.turbidity = float(sum(m * d_ for m, (_, d_) in zip(turbid, paints)))
    return k_
