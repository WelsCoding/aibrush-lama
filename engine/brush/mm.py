"""D-8: the physics in mm. The numbers of the stroke (`numbers.py`) and of light (`light.py`) that carry a size in px
are tuned for a canvas of `NATIVE` px/mm (8). On a canvas with another `px_on_mm` the stroke and the picture are
counted with those numbers recounted into its px: a length — × k, a frequency per px — / k, the smoothing passes
[1 2 1]/4 (their radius goes as the root of the count) — × k², where k = px_on_mm / `NATIVE`. The thickness of the film
takes the width of the brush in px of the native canvas (`numbers._MM`): a 10 mm brush lays the same film at 4, 8 and
16 px/mm. A canvas without `px_on_mm` and a canvas of 8 px/mm — k = 1: nothing is recounted, everything is as before,
bit for bit.

`in_mm(px_on_mm)` — for the time of a stroke or of a picture: the numbers are recounted in every module of `brush` that
took them, and afterwards back. What is recounted is `LAWS`; what is not there (numbers straight in the code, the
discreteness of a hair finer than a pixel) keeps its px (README, "The physics in mm")."""
import sys
from contextlib import contextmanager

from . import numbers as CH_

NATIVE = 8.0

# the name of a number -> ((indices, or None for the number itself), the power of k). The indices are the places in a tuple that carries a length in px.
LAWS = {
    # the thickness of the film — `numbers._MM` (the width of the brush in px of the native canvas); here — the groove under a hair, the supply at the tip,
    # the slipping past of a hair
    '_GAP_MIN': (None, 1), '_HALF_GROOVE': (None, 1),
    '_GROOVE_LIFT': ((0, 1), 1), '_GROOVE_DROP': ((0, 1, 2), 1), '_GROOVE_SUPPLY': ((0, 1), 1),
    '_GROOVE_SKIP': ((2, 3), 1), '_GROOVE_RIDGE': ((1,), 1), '_GROOVE_TONE_WEIGHT': ((2,), 1),
    # the light of the relief: px of height per unit of h
    'HEIGHT_RELIEF': (None, 1),
    # G-2: the spill of light above white onto the neighbours — σ in px
    'FLOW': (None, 1),
}
# Measured and not taken (stand D-8, `checks/` at Acceptance): the edge and the side of a thick brush (`_SIDE`, `_ANGLE`, `_EDGE_*` —
# under 0.2 L), the merging (`_MERGE_*` — a pass of 16 px/mm is further from 8, not closer), the passes of thin paint (`_KIND`,
# `_EVEN_SEAM` — no difference), the thresholds of a narrow brush (`_HALF_FILM`, `_SHARP`, `_JAB`, `_TREMOR`, `_ROUND`, `_SLIT_NAR`,
# `_THREE_NAR`: the ½ brush is better by 0.1–0.3 L, and a narrow 8 px brush at ×3 onto dry comes out 14 L darker — its physics keeps px in the code too).
# D-8a: the px straight in the make-up of the brush (`strands._composition`: the smallest step of the pile, the place of the first leading hair, the supply at the side, the addition
# of a groove, the slope towards the side, the lag of a ridge, the smallest strand) take the multiplier `numbers._MM` right there.
FREQUENCY = {'_GROOVE_SKIP': (0,)}                          # once per 100 px — / k
PASSES = {'_GROOVE_TONE_WEIGHT': (0,)}   # the passes [1 2 1]/4 — × k², whole numbers, at least 1


def _k(px_on_mm):
    return 1.0 if px_on_mm is None else float(px_on_mm) / NATIVE


def _recount(v, spots, f):
    if spots is None:
        return f(v)
    v = list(v)
    for i in spots:
        v[i] = f(v[i])
    return tuple(v)


def _new(k):
    """{name: the new value} for a canvas with the multiplier k."""
    from . import light
    was = {and_: getattr(CH_, and_) if hasattr(CH_, and_) else getattr(light, and_) for and_ in set(LAWS) | set(FREQUENCY) | set(PASSES)}
    n_ = dict(was)
    for and_, (spots, st) in LAWS.items():
        n_[and_] = _recount(n_[and_], spots, lambda v: v * k ** st)
    for and_, spots in FREQUENCY.items():
        n_[and_] = _recount(n_[and_], spots, lambda v: v / k)
    for and_, spots in PASSES.items():
        n_[and_] = _recount(n_[and_], spots, lambda v: max(1, int(round(v * k * k))))
    return was, n_


_DICTS = [-1, []]          # E-3: (how many modules are in sys.modules, the dicts of the modules of `brush`) — not to walk every module on every stroke


def _dicts():
    if _DICTS[0] != len(sys.modules):
        _DICTS[1] = [m_.__dict__ for imya_m, m_ in list(sys.modules.items())
                       if m_ is not None and (imya_m == 'brush' or imya_m.startswith('brush.'))]
        _DICTS[0] = len(sys.modules)
    return _DICTS[1]


def _replace(was, n_):
    """The numbers in every module of `brush` that holds them (under its own name, with the same value)."""
    for d_ in _dicts():
        for and_, v in n_.items():
            if and_ in d_ and d_[and_] is was[and_]:
                d_[and_] = v


_NEW = {}


def _new_remembering(k):
    """`_new(k)` — once per k (E-3), as long as the previous numbers are the same objects."""
    from . import light
    was = {and_: getattr(CH_, and_) if hasattr(CH_, and_) else getattr(light, and_) for and_ in set(LAWS) | set(FREQUENCY) | set(PASSES)}
    z_ = _NEW.get(k)
    if z_ is None or any(z_[0][and_] is not v for and_, v in was.items()):
        z_ = _NEW[k] = _new(k)
    return z_


@contextmanager
def in_mm(px_on_mm):
    """For the time of the block the numbers of the physics belong to a canvas of `px_on_mm` (k = px_on_mm / 8); at k = 1 it touches nothing."""
    k = _k(px_on_mm)
    if k == 1.0 or getattr(CH_, '_MM', 1.0) != 1.0:      # the native scale, or already recounted (a nested call)
        yield
        return
    was, n_ = _new_remembering(k)
    _replace(was, n_)
    CH_._MM = k
    try:
        yield
    finally:
        CH_._MM = 1.0
        _replace(n_, was)
