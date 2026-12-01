"""B-3: a series of rows as a number — `plan_coverage`: how many passes of parallel rows and what load will give a coverage.

A series — parallel straight rows with one brush at a step of `step_rows` (a share of the width of the brush
`Brush.width`, px); a pass — all the rows of the field once; the next pass — the same rows anew (over wet paint in a row or
over the dried previous one). The coverage — 1 − the gap of the ground (`c.gap`) in the middle of the field, without the
outermost rows.

The law of accumulation (a measurement of live series, the change of the Engine 186). The gap through the paint at a point —
the product of the gaps of the passes that lay into it (so `c.gap` counts the light through the layers and the films), and
passes with different seeds are independent of each other. So the optical depth of a series D = −ln of the gap at a point —
the sum of the depths of the rows: D(y) = Σ_k D₁(y − k·step), where D₁(u) — the cross profile of the depth of a single pass.
The coverage of the field — 1 − the mean exp(−D) across. Three corrections taken by a node of the table: `removal` — a row,
lying onto a wet neighbouring row of its pass, takes away a share of its depth under itself (a transparent one at a load of
0.2 — up to 0.5; a negative one — a sag into the gaps of the neighbour that added); `over` — by how many times deeper a pass
lies over the dried paint of the previous passes (a covering one at a small load — up to 1.2: it catches the relief);
`over_wet` — the same over wet paint (a rich transparent one — 0.6–0.8: it takes the previous pass away).

The profile and the removal — the table `rows.json` beside the module: the preset × the width × the load (14 nodes) × the
pressure × the kind × the thinner (the nodes 0, 1 — in the file, 0.3, 0.5, 0.7 — one file per node, `calibration`) → the
profile of the depth D₁(u) (u — the distance from the axis of the pass in widths of the brush, `U`) and `removal`; between the
nodes — by log of the width, the pressure and log of the load. A node — the mean of three seeds (a brush narrower than 2.5 mm
— of eight) of a pass of 45 mm with dark blue paint (70, 80, 110) over the ground (166, 146, 129) at 8 px/mm; the removal — a
pair of passes over wet paint with a shift of half a width against one pass, the over — a second pass into the same place
over dry and over wet paint. A non-covering paint of another colour: the depth of the profile — by as many times more or less
as the depth of a single pass with this colour against the dark blue one by the table of a single pass (`calibration`).
A recount — `python3 -m brush.rows --recompute [--processes 16]` (~1.5 h on 10 processes); the hash — the hash of the physics
of the table of a single pass and the code of the measure of a node of this module.

Only a count: the canvas, the brush and the journal are not touched, nothing is laid.
"""
import inspect
import json
import math
import os
import sys
import textwrap
import warnings

import numpy as np

from . import calibration as cal

FILE = os.path.join(cal._PACKAGE, 'rows.json')

# ----------------------------------------------------------------- the bench of a node
U = tuple(round(-1.2 + 0.025 * i, 3) for i in range(97))        # across, in widths of the brush from the axis of the pass
SEEDS = (1, 2, 3)
SEEDS_NARROW = tuple(range(1, 9))
WIDTHS_MM = {'flat': (2.0, 4.0, 9.0, 18.0), 'soft': (1.0, 2.0, 5.0, 15.0), 'flat_narrow': (0.75, 1.5, 2.5),
             'round_': (1.0, 2.0, 3.5, 7.0), 'dry': (2.0, 6.0, 12.0), 'liner': (0.25, 0.5), 'palette_knife': (2.0, 5.5, 8.0)}
LOADS = (0.002, 0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.45, 0.65, 0.9)   # a covering one sets in at 0.02–0.05 — the nodes are denser there
PRESSURES = (0.3, 0.6, 0.8)
STEP = (0.4, 1.2)               # the step of the rows, shares of the width of the brush
PASSES = 8                   # the plan offers no more passes
SDVIG = 0.5                    # the pair of passes of a node for the removal over wet paint: the second one lower by half a width of the brush
FIELDS = ('profile', 'removal', 'over', 'over_wet')
_HALF_D = 1e-4                  # the depth of the band below which the pass did not lie — there is no removal


def _canvas(sh_):
    from .canvas import Canvas
    h = max(200, int(2 * 1.3 * sh_ + SDVIG * sh_) + 40)
    return Canvas(400, h, ground=cal.GROUND, px_on_mm=cal.PX_ON_MM, cores=1, hints=False), h


def _strokes(preset, width_mm, load, pressure, kind, thinner, seed, raz, shift=0.0, over=False):
    """`raz` passes over wet paint (the seeds seed, seed + 1000, …), every next one lower by `shift` widths of the brush, on a
    clean canvas of its own: (the gap by the rows — the profile along the y axis, the y axis of the first pass, the width of
    the track of the first pass, the gap of the over). over — then one more pass (seed + 2000) into the same place: 'dry_state'
    — over the dried first one, 'wet_amount' — over wet paint; its gap by the rows — the fourth (otherwise None)."""
    from .brush import Brush, path_with_pressure
    from .paint import Paint
    from .gap import map_
    sh_ = float(width_mm) * cal.PX_ON_MM
    h_, h = _canvas(sh_)
    k_ = Brush.from_file(os.path.join(cal._PRESETS, preset + '.json'), width=sh_)
    yc = h // 2
    w = None
    for r in range(raz):
        with_ = seed + 1000 * r
        yr = yc + r * shift * sh_
        points = path_with_pressure([(cal.STROKE_T[0], yr), (cal.STROKE_T[1], yr)], sh_, pressure=float(pressure), entry=sh_ / 2, convergence=sh_ / 2, seed=with_)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            resp_ = h_.stroke(points, Paint(cal.COLOR, kind), k_, layer='node', seed=with_, load=float(load),
                       thinner=float(thinner) if thinner else None)
        if w is None:
            w = (resp_.width if resp_ else 0.0) or sh_
    frame = (cal.WINDOW[0], 0, cal.WINDOW[1], h)
    t_ = np.asarray(map_(h_, frame)[0], np.float64).mean(axis=1) if 'node' in h_.layers else np.ones(h)
    if not over:
        return t_, yc, w, None
    if over == 'dry_state':
        h_.dry(1.0)
    points = path_with_pressure([(cal.STROKE_T[0], yc), (cal.STROKE_T[1], yc)], sh_, pressure=float(pressure), entry=sh_ / 2, convergence=sh_ / 2, seed=seed + 2000)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        h_.stroke(points, Paint(cal.COLOR, kind), k_, layer='node', seed=seed + 2000, load=float(load),
               thinner=float(thinner) if thinner else None)
    return t_, yc, w, (np.asarray(map_(h_, frame)[0], np.float64).mean(axis=1) if 'node' in h_.layers else np.ones(h))


def measure_node(preset, width_mm, load, pressure, kind, thinner):
    """The cross profile of the depth of a pass D₁(u) = −ln of the gap by `U` and the `removal` — a dict; 'depth' — the depth of
    the band of one pass (for a check). The removal — from a pair of passes over wet paint with a shift of `SDVIG` of the
    width (as the neighbouring rows of a series): the depth of the pair D₂(y) = D₁(y)·(1 − removal·f(y − shift)) +
    D₁(y − shift), the removal — by least squares over the place where the second pass lay onto the first. A negative one — a
    wet pass did not take away but added (the paint sagged into the gaps of the first)."""
    sh_ = float(width_mm) * cal.PX_ON_MM
    seeds = SEEDS_NARROW if float(width_mm) < cal.NARROW_MM else SEEDS
    one, two, three, four, ww = [], [], [], [], []
    for with_ in seeds:
        t1, yc, w, t3 = _strokes(preset, width_mm, load, pressure, kind, thinner, with_, 1, over='dry_state')
        t1b, _, _, t4 = _strokes(preset, width_mm, load, pressure, kind, thinner, with_ + 300, 1, over='wet_amount')
        one.append(t1b), four.append(t4)
        t2 = _strokes(preset, width_mm, load, pressure, kind, thinner, with_ + 500, 2, SDVIG)[0]
        one.append(t1), two.append(t2), three.append(t3), ww.append(w)
    t1, t2, t3, t4 = (np.mean(but_, axis=0) for but_ in (one, two, three, four))
    y = np.arange(len(t1)) - yc
    band = np.abs(y) <= cal.ACROSS / 2 * float(np.mean(ww))
    D1 = -math.log(max(float(t1[band].mean()), 1e-9))
    D = -np.log(np.clip(np.interp(np.asarray(U) * sh_, y, t1, left=1.0, right=1.0), 1e-9, 1.0))
    if D1 < _HALF_D:
        return {'profile': [round(float(v), 5) for v in D], 'removal': 0.0, 'over': 1.0, 'over_wet': 1.0,
                'depth': round(D1, 5)}
    Dy = -np.log(np.clip(t1, 1e-9, 1.0))
    Dsdv = np.interp(y - SDVIG * sh_, y, Dy, left=0.0, right=0.0)
    D2 = -np.log(np.clip(t2, 1e-9, 1.0))
    weight = np.clip(Dsdv / D1, 0.0, 1.0) * Dy                  # where the second pass lay onto the first
    znam = float((weight * weight).sum())
    removal = float((weight * (Dy + Dsdv - D2)).sum() / znam) if znam > 1e-12 else 0.0
    D3 = -math.log(max(float(t3[band].mean()), 1e-9))
    over = float(np.clip((D3 - D1) / D1, 0.3, 3.0))         # the depth of a pass over the dried first one against the depth over the ground
    return {'profile': [round(float(v), 5) for v in D], 'removal': round(float(np.clip(removal, -1.0, 0.9)), 4),
            'over': round(over, 4), 'over_wet': round(float(np.clip((-math.log(max(float(t4[band].mean()), 1e-9)) - D1) / D1,
                                                                          0.3, 3.0)), 4),
            'depth': round(D1, 5)}


def _node(z_):
    return measure_node(*z_)


def _tasks():
    for preset, shh in WIDTHS_MM.items():
        for kind in cal.KINDS:
            for r_ in cal.THINNERS:
                for sh_ in shh:
                    for nj in PRESSURES:
                        for n_ in LOADS:
                            yield (preset, sh_, n_, nj, kind, r_)


def hash_():
    """The hash of the physics of a single pass (`calibration.hash_physics`) and of the code of the measure of a node with the
    axes — 16 characters."""
    import hashlib
    h = hashlib.sha256(cal.hash_physics().encode())
    for f_ in (_canvas, _strokes, measure_node, _node):
        h.update(cal._code_without_words(textwrap.dedent(inspect.getsource(f_)), without_import=True).encode())
    h.update(json.dumps([U, SEEDS, SEEDS_NARROW, WIDTHS_MM, LOADS, PRESSURES, _HALF_D, SDVIG], ensure_ascii=False).encode())
    return h.hexdigest()[:16]


def recompute(processes=16, file_name=FILE, print_=print):
    import multiprocessing as mp
    import time
    processes = max(1, min(16, int(processes)))
    h_ = hash_()                       # before the count: the source of the module edited during the count will not break the hash
    tasks = list(_tasks())
    t = time.time()
    with mp.get_context('fork').Pool(processes) as pool:
        numbers = pool.map(_node, tasks, chunksize=4)
    sec = time.time() - t
    by = dict(zip(tasks, numbers))
    presets = {}
    for preset, shh in WIDTHS_MM.items():
        d_ = {'widths_mm': list(shh)}
        for field in FIELDS:          # [kind][thinner][width][pressure][load]
            d_[field] = [[[[[by[(preset, sh_, n_, nj, kind, r_)][field] for n_ in LOADS] for nj in PRESSURES] for sh_ in shh]
                        for r_ in cal.THINNERS] for kind in cal.KINDS]
        presets[preset] = d_
    t_ = {'hash_': h_, 'node_count': len(tasks), 'seconds': round(sec, 1), 'processes': processes, 'U': list(U),
         'loads': list(LOADS), 'pressures': list(PRESSURES), 'presets': presets}
    cal.write_parts(t_, file_name, FIELDS)
    print_(f'rows: {len(tasks)} nodes in {sec:.0f} s on {processes} processes → {file_name}')
    _TABLE.clear()
    return sec


# ----------------------------------------------------------------- reading
_TABLE = {}


def table(file_name=FILE):
    if file_name not in _TABLE:
        if not os.path.exists(file_name):
            raise FileNotFoundError(f'plan_coverage: there is no table {file_name} — python3 -m brush.rows --recompute')
        t_ = cal.read_parts(file_name, lambda t_: FIELDS)
        if t_.get('hash_') != hash_():
            warnings.warn(f'plan_coverage: the table of the rows was taken from another physics (hash {t_.get("hash_")}, the core '
                          f'{hash_()}) — python3 -m brush.rows --recompute', stacklevel=3)
        _TABLE[file_name] = t_
    return _TABLE[file_name]


def _node_of(t_, preset, sh_, pressure, load, iv, r_):
    """The profile and the removal at a point — by an interpolation over log of the width, the pressure, log of the load (outside
    the axes — along the edge) and the thinner."""
    parts = [(w, _thinner_node(t_, preset, sh_, pressure, load, iv, ir)) for ir, w in cal.weights_thinner(t_, r_)]
    return [sum(w * ch_[k] for w, ch_ in parts) for k in range(len(FIELDS))]


def _thinner_node(t_, preset, sh_, pressure, load, iv, ir):
    """The same at the node of a thinner number ir."""
    pr = t_['presets'][preset]
    shh = pr['widths_mm']
    i, a = cal._index(shh, min(max(sh_, shh[0]), shh[-1]), True)
    j, b = cal._index(PRESSURES, min(max(pressure, PRESSURES[0]), PRESSURES[-1]), False)
    k, c = cal._index(LOADS, min(max(load, LOADS[0]), LOADS[-1]), True)
    i1, j1, k1 = min(i + 1, len(shh) - 1), min(j + 1, len(PRESSURES) - 1), min(k + 1, len(LOADS) - 1)
    out = []
    for field in FIELDS:
        m_ = pr[field][iv, ir]
        v = 0.0
        for ii, wa in ((i, 1 - a), (i1, a)):
            for jj, wb in ((j, 1 - b), (j1, b)):
                for kk, wc in ((k, 1 - c), (k1, c)):
                    v = v + wa * wb * wc * m_[ii, jj, kk]
        out.append(v)
    return out


def _series(profile, removal, over, step, passes, drying, over_wet=None):
    """The coverage of the middle of the field after every pass: a 1D count of the depth across the rows (the grid — 1/40 of the
    width of the brush). profile — the depth of a single pass by `U`; the removal goes by the share of the depth of the new
    pass to its middle (0–1); over — by how many times deeper a pass lies onto the paint of the previous passes (in full
    force where their depth is not less than the depth of one pass, less — by a share)."""
    f = np.asarray(profile, np.float64)
    seredina_hoda = float(f[np.abs(np.asarray(U)) <= 0.3].mean())
    touch = np.clip(f / seredina_hoda, 0.0, 1.0) if seredina_hoda > 1e-9 else np.zeros_like(f)
    n = int(round(1.0 / 0.025))
    d = step * n                                           # the step of the rows in the readings of the grid
    half = (len(f) - 1) // 2
    rows = int(math.ceil((2 * half + 4 * n) / d)) + 4
    L = int(rows * d + 2 * half + 2)
    axes = [half + 1 + k * d for k in range(rows)]
    x = np.arange(L, dtype=np.float64)
    uu = np.arange(-half, half + 1)
    sl = [(np.interp(x - resp_, uu, f, left=0.0, right=0.0), np.interp(x - resp_, uu, touch, left=0.0, right=0.0)) for resp_ in axes]
    dry_state, wet_amount = np.zeros(L), np.zeros(L)
    middle = (x >= axes[rows // 2 - 1]) & (x < axes[rows // 2 - 1] + d)    # one period in the middle of the field
    result = []
    for p in range(passes):
        g_ = over if drying or over_wet is None else over_wet     # a pass over the dried or the wet previous one
        for s, k_ in sl:
            wet_amount = wet_amount * (1.0 - removal * k_) + s * (1.0 + (g_ - 1.0) * np.minimum(dry_state / max(seredina_hoda, 1e-9), 1.0)) \
                if p else wet_amount * (1.0 - removal * k_) + s
        result.append(float(1.0 - np.exp(-(dry_state + wet_amount)[middle]).mean()))
        # the next pass takes away only from the rows of its own pass: both over dry and over wet paint (live series over wet
        # paint, 2–3 passes — within 0.05 of this count; a removal from the previous passes too understated them to 0.15)
        dry_state, wet_amount = dry_state + wet_amount, np.zeros(L)
    return result


def plan_coverage(brush, coverage, step_rows=0.8, drying=False, pressure=0.6, kind=None, thinner=None, color=None,
                  px_on_mm=None, passes=None):
    """B-3: how many passes of a series of parallel rows and what load will give `coverage` (1 − the gap of the ground, as in
    `c.gap`, in the middle of the field without the outermost rows) — by the table of the profiles of a pass and the law of
    accumulation (the module).

    step_rows — the distance between the axes of the rows in shares of the width of the brush (`Brush.width`), 0.4–1.2;
    drying — False: all the passes in a row over wet paint, True: every next one over the dried previous one (`c.dry(1.0)`
    between the passes); passes — the number of passes (None — the least at which the coverage is reachable, up to 8). The
    brush, the pressure, the kind, the thinner, the colour, px_on_mm — as in `load_for` (a non-covering paint needs
    `color=`).

    The answer — a dict: 'passes', 'load' (for every pass), 'coverage' (a list: after every pass), 'spread' (σ of the
    coverage of the field over the seed, an estimate), 'step_px' (the step of the rows on the canvas), 'single_pass' (the
    coverage of one pass with this load — `along_table`). The unreachable, what is outside the table and a step outside 0.4–1.2 —
    a `ValueError` with the nearest reachable. It lays nothing."""
    target = float(coverage)
    if not 0.0 < target < 1.0:
        raise ValueError(f'plan_coverage: the coverage {target:g} — from 0 to 1, not including')
    step = float(step_rows)
    if not STEP[0] - 1e-9 <= step <= STEP[1] + 1e-9:
        raise ValueError(f'plan_coverage: step_rows {step:g} is outside {STEP[0]:g}…{STEP[1]:g} of the width of the brush — the nearest '
                         f'{min(max(step, STEP[0]), STEP[1]):g}; farther apart than 1.2 the rows do not close up (bands of ground), '
                         'closer than 0.4 — the law was not taken')
    if passes is not None and not (1 <= int(passes) <= PASSES):
        raise ValueError(f'plan_coverage: the passes {passes} — from 1 to {PASSES}')
    t_ = table()
    tk_ = cal.table()
    preset, sh_ = cal._preset_brushes(brush, px_on_mm)
    if preset not in t_['presets']:
        raise ValueError(f'plan_coverage: for "{preset}" the rows were not taken — by a test')
    iv, r_ = cal._kind(cal._kind_paints(kind, color)), cal._thinner(thinner)
    s = cal._color(color)
    if (iv or r_) and s is None:
        raise ValueError(cal.NEEDED_COLOR.format(who='plan_coverage', where=cal._what_behind_paint(iv, r_)))
    depth = bool(iv or r_)
    kr, sigmak = cal._coverage(tk_, preset, sh_, pressure, iv, r_, s)
    kr = np.maximum.accumulate(np.asarray(kr, np.float64))
    if depth:      # the profiles were taken with the dark blue paint of the node: the depth of the paint of the colour — by as many times as at a single pass
        kr_uzla = np.maximum.accumulate(np.asarray(cal._coverage(tk_, preset, sh_, pressure, iv, r_, cal._color(cal.COLOR))[0], np.float64))

    def one(n_):
        return cal._along_load(kr, n_, depth=depth), cal._along_load(sigmak, n_)

    def _D(c):
        return -math.log(max(1.0 - c, 1e-9))

    def series(n_, P, c=None):
        prof, sn, pv, pvs = _node_of(t_, preset, sh_, pressure, n_, iv, r_)
        k = 1.0
        if depth or c is not None:
            c0 = cal._along_load(kr_uzla, n_, depth=True) if depth else one(n_)[0]
            k = _D(one(n_)[0] if c is None else c) / _D(c0) if _D(c0) > 1e-9 else 1.0
        return _series(prof * k, sn, pv, step, P, drying, pvs)

    grid = np.exp(np.linspace(math.log(cal.LOADS[0]), math.log(cal.LOADS[-1]), 61))
    where = f'"{preset}" {sh_:g} mm, pressure {pressure:g}, {cal.KINDS[iv]}, thinner {r_:g}, step {step:g}, ' + \
          ('over dry paint' if drying else 'over wet paint')
    if (iv or r_) and color is not None:
        where += ', colour ({:g}, {:g}, {:g})'.format(*tuple(color)[:3])
    PP = [int(passes)] if passes is not None else list(range(1, PASSES + 1))
    for P in PP:
        curve = np.maximum.accumulate(np.array([series(n_, P)[-1] for n_ in grid]))
        if curve[-1] + 1e-9 < target:
            if P == PP[-1]:
                raise ValueError(f'plan_coverage: the coverage {target:g} is unreachable — {where}: {P} '
                                 f'{"pass" if P == 1 else "passes"} at a load of {cal.LOADS[-1]:g} give '
                                 f'{curve[-1]:.3f}; more — closer rows, more passes, denser or darker paint')
            continue
        if curve[0] > target + 1e-9:
            raise ValueError(f'plan_coverage: the coverage {target:g} is unreachable — {where}: {P} '
                             f'{"pass" if P == 1 else "passes"} at a load of {cal.LOADS[0]:g} already give '
                             f'{curve[0]:.3f}; less — farther rows (a step up to 1.2) or more transparent paint')
        k = int(np.argmax(curve >= target - 1e-12))
        lo, hi = (grid[k - 1], grid[k]) if k else (grid[0], grid[0])
        for _ in range(30 if k else 0):                       # by halving in log of the load
            m = math.sqrt(lo * hi)
            lo, hi = (m, hi) if series(m, P)[-1] < target else (lo, m)
        n_ = round(float(hi), 5)
        row = series(n_, P)
        c, σ = one(n_)
        # σ of the field: a shift of a single pass by its σ, divided by the root of the number of independent passes at a point
        up = series(n_, P, c=min(c + σ, 0.999))[-1]
        spread = abs(up - row[-1]) / math.sqrt(max(1.0, P / step))
        return {'passes': P, 'load': n_, 'coverage': [round(v, 4) for v in row], 'spread': round(spread, 4),
                'step_px': round(step * sh_ * float(px_on_mm or cal.PX_ON_MM), 1),
                'single_pass': round(c, 4)}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='python3 -m brush.rows', description=__doc__.split('\n')[0])
    ap.add_argument('--recompute', action='store_true')
    ap.add_argument('--processes', type=int, default=16)
    but_ = ap.parse_args(argv)
    if but_.recompute:
        recompute(but_.processes)
    else:
        t_ = table()
        print(f'rows: hash {t_["hash_"]}, core {hash_()}, nodes {t_["node_count"]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
