"""Z-2 (V-6): the limit of lightness — what L a field of rows of paint over an underlayer will give and where its ceiling
is, before laying down. The count — a living bench: the field is laid on its own canvas with this very brush, paint and
over the same underlayer, 16 times.

Where the limit comes from (a measurement of the Engine 228 change). White (255, 255, 251) with a soft 6 mm at a load of
0.5 over dried cream gives L 249–250 and not 254.6, and three passes are no lighter. The coverage here is 0.997–1.0: the
underlayer is almost invisible. The lightness is eaten by the tone of the strands: the paint on the brush is under-mixed
(`Brush.spread_tone`), the tone of a strand — a factor to the colour of the paint, on average about 1, and lighter than
white a strand cannot be. Dark strands darken, light ones are clipped by white, and the mean comes out below the paint. With
`spread_tone=0` the same rows give 254.5, with 0.2 — 252.9. A new pass also lays strands of its own tone, so passes do not
raise the ceiling. A dark paint runs into the opposite: the light underlayer shows through the gaps.

The bench (Z-2b, the change of Engine 230; in mm — the same at any `px_on_mm`). The ground (200, 190, 170); the underlayer —
a layer laid flat 12.5 mm wide at a load of 0.6 in the colour of the underlayer, its passes — their own at every seed: the
relief of the underlayer steers the pass (a palette knife 4 mm with white over grey — a σ of the field of 2.7 L over one
underlayer and 9 L over different ones). Dry it is dried, the field goes into the layer above it and dries after every pass;
wet the field goes into its own layer. The field — rows (`_geometry`: not fewer than 7, at a narrow brush more) of straight
passes with the gesture 'lift' every quarter of the width of the brush, a pass — 40 mm or 6.67 widths; the measurement — the
mean lightness of the window in the middle of the field, as at `h.mean`, without light and with the light of the relief.

Seeds. The forecast — the mean of 16 fields of the seeds `SEEDS` (their own at the bench: the underlayer and the passes are
each one's own). The limit and the order `L=` — a sweep of the loads `LOADS` and of 1–3 passes with three seeds
`SEEDS_SEARCH`, the point found is counted anew with the seeds `SEEDS`, and that second count goes into the answer: the best
of noisy ones is overrated by itself. The passes — out of one run of the field.

The underlayer is kept in the memory of the process (`_UNDERLAYER`, no more than `MEMORY_MB`): one per seed, for all loads
and calls. A dry dark underlayer (a linear colour not above `REPAINT`) is not laid anew but repainted out of a grey L 180:
the geometry of a layer does not depend on the colour, the colour of the layer — the linear colour of the paint by the tone
of the strands (checked against laying down: down to thousandths of L). A light one cannot be repainted — light strands are
clipped by white before the rows mix (the repaint lies by up to 2.4 L), it is laid in its own colour.

The count goes in processes (`PROCESSES`, no more than the cores and `KIST_CORES`); out of a child process of the pool — in
it itself. The count only: the canvas, the brush and the journal of the model are not touched.
"""
import math
import os
import pickle
import warnings
from collections import OrderedDict
from dataclasses import asdict

import numpy as np

from . import calibration as cal

# ----------------------------------------------------------------- the bench
PX_ON_MM = 8.0                 # px/mm of the bench, if its own is not given; the lengths below — in px at 8 px/mm
GROUND = (200, 190, 170)
UNDER_WIDTH = 100               # px: the flat of the underlayer (12.5 mm)
UNDER_PAINT = 180.0             # L of the grey base underlayer for the repaint
REPAINT = 0.4               # a linear colour of the underlayer not above this — by repainting the base (sRGB up to 168), above — by laying down
STEP = 0.25                     # the step of the rows of the field, a share of the width of the brush
ROWS = 7                      # rows of the field at a brush 6 mm and wider
LENGTH = 320                    # px: a pass not shorter than this (40 mm); at a brush wider than 6 mm — 6.67 widths (the gesture 'lift' comes off over 2–4 widths)
FIELD_X = (0.25, 0.75)          # the window of the measurement along the pass — shares of the length of the pass
PASSES = 3                   # passes in the sweep of the limit and the order
PROHODOV_NAIB = 8              # passes in a call — no more than this
LOADS = (0.1, 0.15, 0.2, 0.28, 0.4, 0.6, 0.9)      # the loads of the sweep of the limit and the order
SEEDS = tuple(range(41001, 41017))                     # 16 fields of the forecast and the answer
SEEDS_SEARCH = tuple(range(42001, 42004))              # the sweep of the limit and the order
PROCESSES = 10
CANVAS_MP = 6.0                 # the canvas of the field no more than this, Mp
MEMORY_MB = 400                # underlayers in the memory of the process no more than this


def _grey(L):
    return (float(L),) * 3


def _geometry(W, px=PX_ON_MM):
    """(rows, the half-window across in px, the length of the pass in px) of the field with a brush W px at px/mm."""
    m_ = float(px) / PX_ON_MM
    h = max(0.5 * W, min(16.0 * m_, 3.0 * W))
    rows = max(ROWS, int(math.ceil(2.0 * (h + STEP * W) / (STEP * W))) + 1)
    return rows, h, max(float(LENGTH) * m_, 6.67 * W)


def _sizes(W, px=PX_ON_MM):
    """(the width, the height, the window, the rows, y0, the length) of the canvas of the field with a brush W px."""
    m_ = float(px) / PX_ON_MM
    rows, h, length = _geometry(W, px)
    y0 = 30.0 * m_ + W / 2
    yc = y0 + (rows - 1) * STEP * W / 2
    SH_, V_ = int(length + 80 * m_), int(2 * y0 + (rows - 1) * STEP * W)
    window = (int(40 * m_ + FIELD_X[0] * length), int(round(yc - h)), int(40 * m_ + FIELD_X[1] * length), int(round(yc + h)))
    return SH_, V_, window, rows, y0, length


def _canvas(W, under, wet, seed, px=PX_ON_MM):
    """The canvas of the field with a brush W px over the underlayer `under` (L or sRGB), its passes — their own at the seed.
    The answer: (the canvas, the window, the rows, y0, the length)."""
    from .canvas import Canvas
    from .brush import Brush
    from .path import gesture
    m_ = float(px) / PX_ON_MM
    SH_, V_, window, rows, y0, length = _sizes(W, px)
    h_ = Canvas(SH_, V_, ground=GROUND, px_on_mm=float(px), cores=1, hints=False, measure=False)
    shp = UNDER_WIDTH * m_
    pl = Brush.from_file(os.path.join(cal._PRESETS, 'flat.json'), width=shp)
    col = tuple(float(v) for v in under) if isinstance(under, (tuple, list, np.ndarray)) else _grey(under)
    step = 50 * m_
    for i in range(int(math.ceil((V_ + step) / step))):
        y = i * step
        h_.stroke(gesture([[-40 * m_, y], [SH_ + 40 * m_, y]], shp, 'stop', seed=seed * 100 + i, pressure=0.7), col, pl.with_(),
               layer='under', load=0.6)
    if not wet:
        h_.dry(1.0)
    return h_, window, rows, y0, length


def _rows(h_, k_, W, rows, y0, length, paint, load, pressure, seed, pass_, layer, px=PX_ON_MM):
    """One pass of the field: `rows` passes of the brush with the paint (L, sRGB or `Paint`)."""
    from .path import gesture
    from .paint import Paint
    m_ = float(px) / PX_ON_MM
    if isinstance(paint, Paint):
        col = paint
    else:
        col = tuple(float(v) for v in paint) if isinstance(paint, (tuple, list, np.ndarray)) else _grey(paint)
    for j in range(rows):
        with_ = seed * 1000 + 100 * pass_ + j
        y = y0 + j * STEP * W
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            h_.stroke(gesture([[40 * m_, y], [40 * m_ + length, y]], W, 'lift', seed=with_, pressure=float(pressure)), col, k_.with_(),
                   layer=layer, load=float(load), seed=with_)


def field(preset, width_mm, load, pressure, paint, underlayer, seed, passes=1, wet=False):
    """One living field of the bench with the brush of a preset at 8 px/mm, the underlayer laid down in its own colour:
    (L, L with light) of the window after `passes` passes (dry each dries, wet — one after another into the layer of the
    underlayer). For checking from outside."""
    from .brush import Brush
    W = float(width_mm) * PX_ON_MM
    k_ = Brush.from_file(os.path.join(cal._PRESETS, preset + '.json'), width=W)
    h_, window, rows, y0, length = _canvas(W, underlayer, wet, seed)
    for p_ in range(int(passes)):
        _rows(h_, k_, W, rows, y0, length, paint, load, pressure, seed, p_, 'under' if wet else 'top')
        if not wet:
            h_.dry(1.0, layer='top')
    return h_.mean(window)['L'], h_.mean(window, light=True)['L']


# ----------------------------------------------------------------- underlayers in memory
_UNDERLAYER = OrderedDict()      # (width, height, px, wet, colour or None — the base, the seed) -> the canvas with the underlayer, pickle
_MEASURES = OrderedDict()        # (the key of the point, the load, the seeds, the passes) -> the measurement
_MEASUREMENTS = 256


def _repaint(col):
    """Whether a dry underlayer of sRGB `col` can be repainted out of the base: not a single strand will reach white."""
    from .paint import to_linear
    return float(np.max(to_linear(np.asarray(col, np.float64)))) <= REPAINT


def _key_underlayer(W, px, col, wet, seed):
    SH_, V_ = _sizes(W, px)[:2]
    base = (not wet) and _repaint(col)
    return (SH_, V_, float(px), bool(wet), None if base else tuple(float(v) for v in col), int(seed))


def _underlayer_piece(z_):
    W, px, col, wet, seed = z_
    key = _key_underlayer(W, px, col, wet, seed)
    h_ = _canvas(W, UNDER_PAINT if key[4] is None else key[4], wet, seed, px)[0]
    return key, pickle.dumps(h_, protocol=pickle.HIGHEST_PROTOCOL)


def _remember(key, b_):
    _UNDERLAYER[key] = b_
    _UNDERLAYER.move_to_end(key)


def _tight(needed):
    """Throw out old underlayers beyond `MEMORY_MB` (the ones this count needs stay)."""
    all_total = sum(len(b_) for b_ in _UNDERLAYER.values())
    for key in list(_UNDERLAYER):
        if all_total <= MEMORY_MB * 1e6:
            break
        if key not in needed:
            all_total -= len(_UNDERLAYER.pop(key))


def _take_underlayer(W, px, col, wet, seed):
    """Its own canvas with an underlayer of the colour `col` (sRGB) of the seed — out of memory; the base is repainted."""
    from .paint import to_linear
    key = _key_underlayer(W, px, col, wet, seed)
    h_ = pickle.loads(_UNDERLAYER[key])
    if key[4] is None:
        sp = h_.layers['under']
        k = np.asarray(to_linear(np.asarray(col, np.float64)), np.float64) / float(to_linear(UNDER_PAINT))
        sp.color[...] = (np.asarray(sp.color, np.float64) * k).astype(np.float32)
    return h_


def _field_piece(z_):
    """The field of a seed: {'L', 'Ls' — [pass], 'tone', 'coverage', 'thickness' — [pass] (wet — nan)}."""
    from .eye import lightness
    from .paint import from_linear
    brush, W, px, paint, under, wet, load, pressure, passes, seed = z_
    h_ = _take_underlayer(W, px, under, wet, seed)
    window, rows, y0, length = _sizes(W, px)[2:]
    x0, a, x1, b = window
    resp_ = {p_: np.full(passes, np.nan) for p_ in ('L', 'Ls', 'tone', 'coverage', 'thickness')}
    for p_ in range(passes):
        _rows(h_, brush, W, rows, y0, length, paint, load, pressure, seed, p_, 'under' if wet else 'top', px)
        if not wet:
            h_.dry(1.0, layer='top')
            sv = h_.layers['top']
            cov = np.asarray(sv.coverage[a:b, x0:x1], np.float64)
            Ls = lightness(np.clip(from_linear(np.asarray(sv.color[a:b, x0:x1], np.float64)) * 255.0, 0.0, 255.0))
            resp_['coverage'][p_] = float(cov.mean())
            resp_['thickness'][p_] = float(np.asarray(sv.thickness[a:b, x0:x1], np.float64).mean())
            resp_['tone'][p_] = float((Ls * cov).sum() / cov.sum()) if cov.sum() > 0 else np.nan
        resp_['L'][p_] = h_.mean(window)['L']
        resp_['Ls'][p_] = h_.mean(window, light=True)['L']
    return resp_


def _processes(n):
    from . import cores
    if n < 2 or not cores.can():
        return 1
    return max(1, min(PROCESSES, cores.number_cores(None), n))


def _at_once(f_, zz):
    """`f_` over a list of tasks — in processes (fork: the underlayers are visible to the children out of memory), the order
    of the answers — as of the tasks."""
    zz = list(zz)
    n = _processes(len(zz))
    if n > 1:
        import multiprocessing as mp
        try:
            cont = mp.get_context('fork')
        except ValueError:
            cont = None
        if cont is not None:
            with cont.Pool(n) as pool:
                return pool.map(f_, zz, chunksize=1)
    return [f_(z_) for z_ in zz]


class _Point:
    """The brush, the paint, the underlayer, the pressure, wet — everything except the load and the passes: the count of
    fields with memory."""

    def __init__(self, brush, W, px, paint, under, wet, pressure):
        self.brush, self.W, self.px, self.paint, self.under, self.wet, self.pressure = brush, W, px, paint, under, wet, pressure
        self.key = pickle.dumps((sorted(asdict(brush).items()), W, px, tuple(paint), getattr(paint, 'kind', None),
                                  under, wet, pressure))

    def measures(self, pairs, passes):
        """{(the load, the seeds): the measurement} for the pairs (the load, the seeds), not shorter than `passes` passes."""
        r_ = self.measures_at_once([(n_, ss, passes) for n_, ss in dict.fromkeys(pairs)])
        return {(n_, ss): z_ for (n_, ss, _), z_ in r_.items()}

    def _ready(self, n_, ss, passes):
        for p_ in range(passes, PROHODOV_NAIB + 1):          # a count with a larger number of passes does too: the passes go one after another
            z_ = _MEASURES.get((self.key, n_, ss, p_))
            if z_ is not None:
                return z_
        return None

    def measures_at_once(self, triples):
        """{(the load, the seeds, the passes): {'L', 'Ls', 'tone', 'coverage', 'thickness' — [seed][pass]}}; what is not in
        memory is counted in one go into the processes."""
        triples = list(dict.fromkeys(triples))
        no = [t_ for t_ in triples if self._ready(*t_) is None]
        if no:
            seeds = sorted({with_ for _, ss, _ in no for with_ in ss})
            keys = {with_: _key_underlayer(self.W, self.px, self.under, self.wet, with_) for with_ in seeds}
            lay = [(self.W, self.px, self.under, self.wet, with_) for with_ in seeds if keys[with_] not in _UNDERLAYER]
            for key, b_ in _at_once(_underlayer_piece, lay):
                _remember(key, b_)
            for with_ in seeds:
                _UNDERLAYER.move_to_end(keys[with_])
            _tight(set(keys.values()))
            zz = [(self.brush, self.W, self.px, self.paint, self.under, self.wet, n_, self.pressure, p_, with_)
                  for n_, ss, p_ in no for with_ in ss]
            rr = iter(_at_once(_field_piece, zz))
            for n_, ss, p_ in no:
                kk = [next(rr) for _ in ss]
                _MEASURES[(self.key, n_, ss, p_)] = {q: np.array([k_[q] for k_ in kk]) for q in kk[0]}
            while len(_MEASURES) > _MEASUREMENTS:
                _MEASURES.popitem(last=False)
        return {t_: self._ready(*t_) for t_ in triples}


# ----------------------------------------------------------------- the call
def _L(color, who):
    """(L, sRGB) of a colour (sRGB 0–255, `Paint`, `color(L, C, h)`) or of a number L (grey)."""
    from .eye import lightness
    if isinstance(color, (int, float, np.floating)) and not isinstance(color, bool):
        if not 0.0 <= float(color) <= 255.0:
            raise ValueError(f'limit_lightness: {who} L {float(color):g} — lightness 0–255')
        c_ = np.asarray(_grey(color), np.float64)
    else:
        try:
            c_ = np.asarray(tuple(color), np.float64)
        except (TypeError, ValueError):
            c_ = np.zeros(0)
        if c_.shape != (3,) or not np.all(np.isfinite(c_)) or c_.min() < 0.0 or c_.max() > 255.0:
            raise ValueError(f'limit_lightness: {who}={color!r} — needs sRGB (r, g, b) 0–255 or a lightness L as a number')
    return float(lightness(c_)), tuple(float(v) for v in c_)


def _sign(Lk, Lp):
    """+1 — the paint is lighter than the underlayer (the limit from above), −1 — darker (the limit from below)."""
    return 1.0 if Lk >= Lp else -1.0


def limit_lightness(brush, color, underlayer, load=None, pressure=0.6, passes=1, wet=False, L=None, light=False,
                    px_on_mm=None, limit=False):
    """Z-2 (V-6): what a field of dense rows of the paint `color` with this brush over an underlayer will give — before
    laying down, with a living bench.

    `brush` — any, as it is (by a copy): the width in mm (`width_mm`) or in px at `px_on_mm` (8 without one). `color` —
    sRGB (r, g, b), `Paint` (with a look) or the lightness L as a number; `underlayer` — sRGB or L. `load` — the load of
    the passes (a number larger than 0 and up to 1 or a name; without it — the load of the brush); `pressure` — the hand
    (`gesture`, 0.05–1); `passes` — 1–8: dry each over the dried previous one, wet — one after another; `wet` — the
    underlayer is wet, the pass goes into its layer. `light` — L with the light of the relief (`h.mean(…, light=True)`),
    otherwise without.

    Three calls. The forecast (without `L` and `limit`) — 16 fields of the bench at this point. `limit=True` — the forecast
    and the limit: a sweep of the loads `LOADS` and of 1–3 passes with three seeds, the point found anew — with the 16 seeds
    of the answer. `L=` — the order: the load (out of `LOADS`) and the number of passes that give it most cheaply (fewer
    passes, then a smaller load), the answer — the count of this point with 16 seeds; an unreachable one — a `ValueError`
    with the nearest reachable one.

    The answer — a dict: 'L' (the mean of 16 fields of the bench), 'sigma_field' (the scatter of one field by seed),
    'forecast_error' (sigma_field / 4 — that much the mean itself is not known to), 'sigma' (both together: that much one
    field departs from 'L'), 'seed_count', 'load', 'passes', 'paint_L', 'underlay_L', 'by_passes' (L after 1…`passes`
    passes), 'cause' (how much it leads away from the paint: dry — 'strand_tone' and 'underlayer', wet — 'mixed with the wet
    underlayer'; with `light=True` — also 'the light of the relief'), 'tone' (L of the layer of the pass without the
    underlayer), 'coverage', 'thickness' (of the layer of the pass; wet — None), 'words'; with `limit=True` — also 'limit'
    (lighter at a light paint, darker at a dark one did not come out), 'limit_load', 'limit_passes', 'limit_error'. The same
    arguments — the same answer.

    The bench does not count (a `ValueError`): a load of 0 and above 1, a pressure outside 0.05–1, passes outside 1–8, a
    canvas of the field larger than `CANVAS_MP` Mp (a wide brush at a large `px_on_mm`)."""
    from .tool import LOADS as NAMES
    from .brush import Brush
    from .paint import Paint
    if not isinstance(brush, Brush):
        raise ValueError(f'limit_lightness: a brush is needed (`Brush.from_file(…, width=…)`), not {brush!r}')
    px = float(px_on_mm or PX_ON_MM)
    if not px > 0.0:
        raise ValueError(f'limit_lightness: px_on_mm {px:g} — larger than 0')
    W = float(brush.width_mm) * px if brush.width_mm is not None else float(brush.width)
    SH_, V_ = _sizes(W, px)[:2]
    if SH_ * V_ > CANVAS_MP * 1e6:
        raise ValueError(f'limit_lightness: the bench does not count a field with a brush of {W / px:g} mm at {px:g} px/mm — '
                         f'the canvas of the field {SH_ * V_ / 1e6:.1f} Mp, the ceiling {CANVAS_MP:g}; a smaller '
                         f'`px_on_mm` — the same field in mm')
    pressure = float(pressure)
    if not 0.05 <= pressure <= 1.0:
        raise ValueError(f'limit_lightness: the pressure {pressure:g} — from 0.05 to 1; the nearest — {min(max(pressure, 0.05), 1.0):g}')
    (Lk, c_k), (Lp, c_p) = _L(color, 'color'), _L(underlayer, 'underlayer')
    paint = color if isinstance(color, Paint) else Paint(c_k)
    wet = bool(wet)
    passes = int(passes)
    if not 1 <= passes <= PROHODOV_NAIB:
        raise ValueError(f'limit_lightness: {passes} passes — the bench counts 1–{PROHODOV_NAIB}')
    if L is not None and load is not None:
        raise ValueError('limit_lightness: with the order L= do not give the load — it is what is being picked')

    def count(n_):
        v = float(NAMES[n_]) if isinstance(n_, str) and n_ in NAMES else n_
        if isinstance(v, (str, bool)) or not 0.0 < float(v) <= 1.0:
            raise ValueError(f'limit_lightness: the load {n_!r} — a number larger than 0 and up to 1 or a name '
                             f'({", ".join(NAMES)}); with a wiped brush (0) the field is not laid')
        return float(v)

    n0 = None if L is not None else count(brush.load if load is None else load)
    key = 'Ls' if light else 'L'
    zn = _sign(Lk, Lp)
    t_ = _Point(brush.with_(), W, px, paint, c_p, wet, pressure)
    var = [(n_, p_) for n_ in LOADS for p_ in range(1, PASSES + 1)]

    def exactly(n_, p_):
        """The point with the seeds of the answer: the measurement [seed][pass] not shorter than n passes."""
        return t_.measures([(n_, SEEDS)], p_)[(n_, SEEDS)]

    def mean(n_, p_):
        return float(exactly(n_, p_)[key][:, p_ - 1].mean())

    def sweep():
        """The loads and the passes with the seeds of the sweep (at once — the fields of their own point with the seeds of the
        answer): ({the point: L}, the best one)."""
        owns = [(n0, SEEDS, passes)] if n0 is not None else []
        lock = t_.measures_at_once([(n_, SEEDS_SEARCH, PASSES) for n_ in LOADS] + owns)
        val = {(n_, p_): float(lock[(n_, SEEDS_SEARCH, PASSES)][key][:, p_ - 1].mean()) for n_, p_ in var}
        return val, max(var, key=lambda in_: (zn * val[in_], -in_[1], -in_[0]))

    def otvet_dlya(n_, p_):
        z_ = exactly(n_, p_)
        k = p_ - 1
        v = z_[key][:, k]
        Lb, Ls = float(z_['L'][:, k].mean()), float(z_['Ls'][:, k].mean())
        sigmap = float(v.std(ddof=1))
        err = sigmap / math.sqrt(len(v))
        if wet:
            Lt = cov = thick = None
            cause = {'mixed with the wet underlayer': round(Lb - Lk, 2)}
        else:
            Lt, cov, thick = (float(np.nanmean(z_[q][:, k])) for q in ('tone', 'coverage', 'thickness'))
            cause = {'strand_tone': round(Lt - Lk, 2), 'underlayer': round(Lb - Lt, 2)}
        if light:
            cause['the light of the relief'] = round(Ls - Lb, 2)
        return {'L': round(float(v.mean()), 2), 'sigma': round(math.hypot(sigmap, err), 2), 'sigma_field': round(sigmap, 2),
                'forecast_error': round(err, 2), 'seed_count': len(v), 'load': n_, 'passes': p_,
                'paint_L': round(Lk, 2), 'underlay_L': round(Lp, 2), 'tone': None if Lt is None else round(Lt, 2),
                'coverage': None if cov is None else round(cov, 4), 'thickness': None if thick is None else round(thick, 4),
                'by_passes': [round(float(u), 2) for u in z_[key][:, :p_].mean(axis=0)], 'cause': cause}

    rt = float(brush.spread_tone)

    def words(d_):
        main = max(d_['cause'], key=lambda k_: abs(d_['cause'][k_]))
        return (f'that will give L {d_["L"]:.1f} ±{d_["sigma"]:.1f} (load {d_["load"]:g}, passes {d_["passes"]}): one field '
                f'wanders by {d_["sigma_field"]:.1f}, the mean itself of {d_["seed_count"]} fields of the bench is known to '
                f'{d_["forecast_error"]:.1f}; ' +
                (f'the limit {d_["limit"]:.1f} ±{d_["limit_error"]:.1f} by a load of {d_["limit_load"]:g}, passes '
                 f'{d_["limit_passes"]}; ' if 'limit' in d_ else '') +
                f'paint L {Lk:.1f}; most of all it leads away {main} ({d_["cause"][main]:+.1f} L)' +
                (f' — spread_tone {rt:g}: under-mixed paint, strands are never lighter than white'
                 if main == 'strand_tone' and zn > 0 else '') +
                ('' if 'limit' in d_ else '; where the ceiling is — `limit=True`'))

    def s_predelom(d_, best):
        """The limit — the point found anew with the seeds of the answer; the own point of the call, if it came out further
        than it."""
        pr = mean(*best)
        if zn * (d_['L'] - pr) > 0.0:
            best, pr = (d_['load'], d_['passes']), d_['L']
        err = float(exactly(*best)[key][:, best[1] - 1].std(ddof=1)) / math.sqrt(len(SEEDS))
        d_.update({'limit': round(pr, 2), 'limit_load': best[0], 'limit_passes': best[1],
                  'limit_error': round(err, 2)})
        return d_

    if L is None:
        if limit:
            _, best = sweep()
            d_ = s_predelom(otvet_dlya(n0, passes), best)
        else:
            d_ = otvet_dlya(n0, passes)
        d_['words'] = words(d_)
        return d_
    target = float(L)
    val, best = sweep()
    # cheaper: fewer passes, then a smaller load; the point of the sweep is counted anew with the seeds of the answer and must take the order
    good = sorted((in_ for in_ in var if zn * (val[in_] - target) >= 0.0), key=lambda in_: (in_[1], in_[0]))
    choice = None
    for in_ in good[:2]:
        if zn * (mean(*in_) - target) >= 0.0:
            choice = in_
            break
    if choice is None:
        pr_L = mean(*best)
        if zn * (pr_L - target) >= 0.0:
            choice = best
    if choice is None:
        pr_osh = float(exactly(*best)[key][:, best[1] - 1].std(ddof=1)) / math.sqrt(len(SEEDS))
        advice = ''
        if zn > 0 and rt > 0.0 and pr_L < Lk - 0.5:
            # the same point with paint without the under-mixing — with the seeds of the sweep: how much the tone of the strands eats
            even = _Point(brush.with_(spread_tone=0.0), W, px, paint, c_p, wet, pressure)
            L0 = float(even.measures([(best[0], SEEDS_SEARCH)], best[1])[(best[0], SEEDS_SEARCH)][key][:, best[1] - 1].mean())
            if L0 - pr_L > 0.5:
                if target < L0:
                    advice = (f'; closer to the paint — with an evener paint: about `brush.with_(spread_tone='
                             f'{rt * (L0 - target) / (L0 - pr_L):.2f})` (with a spread_tone of {rt:g} the tone of the '
                             f'strands eats {L0 - pr_L:.1f} L, with 0 it will give about {L0:.1f})')
                else:
                    advice = (f'; the tone of the strands eats {L0 - pr_L:.1f} L, but with paint without the under-mixing '
                             f'(`spread_tone=0`) it will give about {L0:.1f}')
        where = (f'the brush «{brush.name}» {W / px:g} mm, a pressure of {pressure:g}, paint L {Lk:.1f}, underlayer L '
               f'{Lp:.1f} {"wet" if wet else "dry"}{", with light" if light else ""}')
        raise ValueError(f'limit_lightness: L {target:g} is unreachable — {where}: {"largest" if zn > 0 else "smallest"} '
                         f'{pr_L:.1f} ±{pr_osh:.1f} by a load of {best[0]:g}, passes {best[1]}{advice}')
    d_ = otvet_dlya(*choice)
    if limit:
        s_predelom(d_, best)
    d_['words'] = words(d_)
    return d_
