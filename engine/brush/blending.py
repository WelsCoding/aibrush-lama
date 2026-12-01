"""V-4 (K-17 of the balance): the blending over wet in numbers — `blend_for`: what the track of one pass over paint lying
wet will become (the colour of the body of the track, the share of the tone of the lying paint in it, `r.wet_data`,
`r.color`) before laying down, and the load (and, if needed, the pressure) for an order of a share.

Why not a table (a measurement of the Engine 188 change). The colour of a track over wet does not follow one number: the
brush picks the lying paint (a K/S mixture), lays its grooves and strands with the tone of the strands, mixes in place and
covers the lying paint with its coverage — every pixel of the track is its own mixture, while `h.mean` takes the mean L by
pixels. One share of the K/S mixture per node, taken with one pair of paints, is wrong by up to 30 L on another pair of the
same pass (light over dark and dark over light — shares of 0.04 and 0.36 of one pass); a family of a pixel 'the K/S
mixture, the lying paint, the ground', fitted over 8 pairs of paints pixel by pixel, — by up to 4.5 L on a transparent
one. A colour outside the table is not held by paint. That is why the count — the pass itself on its own bench: the canvas
of the bench in memory, not the canvas of the model; a pass 0.07 s, 24 seeds and the underpainting — 2–3 s; an order of a
share — 8–40 s.

The bench (in mm — the same at any `px_on_mm`; at 8 px/mm — 600×400): clean ground (166, 146, 129), smooth; the
underpainting — a wet fill of 50×25 mm in one covering paint `lies`, `flat` 5 mm, `even_const=1`, a pressure of 0.6, rows
along the short side with a step of 3.25 mm (the seeds `SEEDS_FILL`); its thickness — by the load of the fill
(`underpainting=`) or by a wet thickness (`thickness=`, the units of `Layer.thickness`; the load of the fill for it — by the
curve of the thickness of the fill). Over it — a pass of `path_with_pressure` straight (45 mm or `length=` 10–200 mm: over
wet the brush gets dirty along the course — the body of a long pass is darker and closer to the lying paint) across the rows
with the brush of the model (by its copy: the memory of the brush is not touched), the seeds `SEEDS` 101–124 (not 1–12 —
those are of the live check).

The measure — the body of the track: the middle half of the length of the pass, the middle half of the width of the track
(`r.width`), without light. The colour — as at `h.mean` (L — the mean L of the grey scale by pixels, C and h — out of the
mean a, b OKLab). The share of the tone of the lying paint — where the colour of the body of the track fell on the segment
'the paint of the pass → the lying paint' in OKLab (a projection; 0 — the paint of the pass alone, 1 — the tone of the
lying paint; at a transparent one the showing through of the lying paint also comes in here). The lying paint — the colour
of the fill of the bench in the same window before the pass.

The count only: the canvas, the brush and the journal of the model are not touched.
"""
import math
import warnings

import numpy as np

GROUND = (166, 146, 129)
PX = 8.0                                   # px/mm of the bench by default
LENGTH = 45.0                               # the pass of the bench by default, mm (`length=`: 10–200)
LENGTHS = (10.0, 200.0)
FIELDS_MM = (15.0, 12.5)                     # from the edge of the bench to the pass and to the fill, mm
HEIGHT_MM = 50.0                           # the bench: (the length + 30) × 50 mm; the fill — from 12.5 mm off the edges (at 45 mm —
                                           # 600×400 and 400×200 px at 8 px/mm)
ROWS_MM = (5.0, 3.25, 1.25)                # the width of the `flat` of the fill, the step of the rows, the entry and the convergence
SEEDS = tuple(range(101, 125))              # the seeds of the forecast: in a steep place one pass wanders by 5–15 L
SEEDS_SEARCH = SEEDS[:8]                     # the seeds of the sweep of the load for an order of a share (the result — with all of `SEEDS`)
SEEDS_FILL = 1000                        # the seed of a row of the fill — 1000 + the number of the row
FILL_LOADS = (0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0)   # the curve of the thickness of the fill (under `thickness=`)
LOADS = (0.03, 1.0)                     # the limits of the load of the pass
LOAD_GRID = tuple(float(v) for v in np.round(np.exp(np.linspace(math.log(0.03), 0.0, 11)), 4))
PRESSURES = (0.35, 0.5, 0.65, 0.8)            # the sweep of the pressure for an order of a share, if the pressure is not given (the nearest to 0.6 — first)
PRESSURE = 0.6

LAYER_LIES = 'underpainting'                 # the layer of the fill of the bench
STROKE_LAYER = 'stroke_t'                         # the layer of the pass of the bench, when the pass does not go into the layer of the lying paint (above it)
LAYER_LOW = 'low_side'                          # V-4-3: the lower fill of the bench, when there is wet both in the layer of the pass and under it
LAYOUT = ('own', 'below', 'over', 'two')   # the pass into the layer of the lying paint; into the layer above with
                                           # `mix_below`; into the layer above without blending; into the layer of the
                                           # lying paint with `mix_below` over a second wet fill
SEEDS_FILL_TOP = 2000                   # 'two': the seed of a row of the upper fill — 2000 + the number of the row
WET = 1e-4                                # a wet thickness below which there is no wet
_FILL = {}                              # (rgb, the load, px) -> the canvas of the bench with the fill (the memory of the process)
_THICKNESS = {}                              # px -> {how: the curve (the load of the fill, the thickness)}
AS_FILL = ('even_const', 'in_rows', 'twice')   # the fills of the bench by thickness: `even_const=1`; without `even_const`; two passes
UNEVEN = 0.2                              # V-4-3: σ/mean of the wet thickness of the layer of the place above — a layer with grooves (rows without
                                           # `even_const`: 0.35–0.45; rows `even_const=1`: 0.07–0.09) — the fill of the bench with 'in_rows'


def _px(v, px):
    return float(v) * px


def _stand_geometry(len_):
    """The bench for a pass `len_` mm long: (the width of the bench, (x0, y0, x1, y1) of the fill, (x from, x to) of the
    pass), mm."""
    sh_ = float(len_) + 2 * FIELDS_MM[0]
    z_ = FIELDS_MM[1]
    return sh_, (z_, z_, sh_ - z_, HEIGHT_MM - z_), (FIELDS_MM[0], FIELDS_MM[0] + float(len_))


def _canvas(px, len_=LENGTH):
    from .canvas import Canvas
    return Canvas(int(round(_stand_geometry(len_)[0] * px)), int(round(HEIGHT_MM * px)), ground=GROUND, px_on_mm=px, cores=1,
                 hints=False)


def _rows(h_, rgb, load, px, seed, len_, how, layer):
    """The rows of the fill of the bench onto the canvas `h_` (it lays onto `h_`!): `flat` 5 mm, a pressure of 0.6, the
    seeds `seed` + the number of the row."""
    from .brush import Brush
    from .path import path_with_pressure
    from .paint import Paint
    from . import calibration as cal
    import os
    sh_, step, entry = (_px(v, px) for v in ROWS_MM)
    k_ = Brush.from_file(os.path.join(cal._PRESETS, 'flat.json'), width=sh_)
    x0, y0, x1, y1 = (_px(v, px) for v in _stand_geometry(len_)[1])
    i = 0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for pass_ in range(2 if how == 'twice' else 1):
            x = x0 + sh_ / 4 + pass_ * step / 2
            while x <= x1 - sh_ / 4 + 1e-6:
                t_ = path_with_pressure([(x, y0), (x, y1)], sh_, pressure=0.6, entry=entry, convergence=entry, seed=seed + i)
                h_.stroke(t_, Paint(rgb, 'opaque'), k_, layer=layer, seed=seed + i,
                        load=float(load), **({'even_const': 1.0} if how == 'even_const' else {}))
                x, i = x + step, i + 1


def _key(lies, load, how):
    return tuple(round(float(v), 3) for v in tuple(lies)[:3]), round(float(load), 4), str(how)


def _to_memory(key, build):
    import copy
    if key not in _FILL:
        h_ = build()
        if len(_FILL) >= 24:
            _FILL.pop(next(iter(_FILL)))
        _FILL[key] = h_
    return copy.deepcopy(_FILL[key])


def fill(lies, load, px=PX, seed=SEEDS_FILL, len_=LENGTH, how='even_const'):
    """The canvas of the bench with a wet underpainting in the layer `LAYER_LIES`: the paint `lies` (sRGB), the load of the
    fill `load`, the seed of a row — `seed` + the number of the row, the bench for a pass `len_` mm long; `how` —
    'even_const': rows with `even_const=1` (a wet thickness up to 0.75), 'in_rows': without `even_const`, as a usual
    underpainting (up to 1.05), 'twice': two passes with rows without `even_const`, the second shifted by half a step (a
    thick underpainting). Out of the memory of the process — by a copy (the canvas in memory is not changed)."""
    rgb, n_, k_ = _key(lies, load, how)
    key = (rgb, n_, float(px), int(seed), round(float(len_), 2), k_)

    def build():
        h_ = _canvas(px, len_)
        _rows(h_, rgb, float(load), px, int(seed), len_, k_, LAYER_LIES)      # the load — as given (the key — the rounded one)
        return h_
    return _to_memory(key, build)


def fill_two(low_side, top, px=PX, len_=LENGTH):
    """V-4-3: the bench with wet in two layers — `low_side` and `top` = (rgb, the load of the fill, how): the lower fill in
    the layer `LAYER_LOW` (the seeds `SEEDS_FILL`), wet over it — the upper one in `LAYER_LIES` (the seeds
    `SEEDS_FILL_TOP`, without blending with the lower one: rows without `mix_below`). A pass 'two' — into `LAYER_LIES` with
    `mix_below=True`. By a copy out of the memory of the process."""
    n_, in_ = _key(*low_side), _key(*top)
    key = ('two', n_, in_, float(px), round(float(len_), 2))

    def build():
        h_ = _canvas(px, len_)
        _rows(h_, n_[0], float(low_side[1]), px, SEEDS_FILL, len_, n_[2], LAYER_LOW)
        _rows(h_, in_[0], float(top[1]), px, SEEDS_FILL_TOP, len_, in_[2], LAYER_LIES)
        return h_
    return _to_memory(key, build)


def wet_thickness(h_, region):
    """The mean wet thickness of paint in the rectangle (x0, y0, x1, y1): the sum over the layers of the thickness ×
    wetness × (1 − 0.85 × grip) — what the brush can take (`laying`, the wet paint under a pass); the units of
    `Layer.thickness`."""
    from .numbers import _GRIP
    where = h_._region(region)
    all_total = None
    for with_ in h_.layers.values():
        h = np.asarray(with_.thickness[where], np.float64) * np.asarray(with_.wetness[where], np.float64)
        h = h * (1.0 - _GRIP * np.clip(np.asarray(with_.grip[where], np.float64), 0.0, 1.0))
        all_total = h if all_total is None else all_total + h
    return 0.0 if all_total is None or all_total.size == 0 else float(all_total.mean())


def _stroke_window(px, w, len_=LENGTH):
    yc = HEIGHT_MM * px / 2
    a, b = (_px(v, px) for v in _stand_geometry(len_)[2])
    len_ = b - a
    return (int(round(a + len_ / 4)), int(round(yc - w / 4)), int(round(b - len_ / 4)), int(round(yc + w / 4)) + 1)


def thickness_fill(load, px=PX, how='even_const'):
    """The wet thickness of the underpainting of the bench (the load of the fill) in the window of the measure of a pass."""
    h_ = fill((128, 128, 128), load, px, how=how)
    w = ROWS_MM[0] * px
    return wet_thickness(h_, _stroke_window(px, w))


def _curves(px):
    if px not in _THICKNESS:
        _THICKNESS[px] = {how: [(n_, thickness_fill(n_, px, how)) for n_ in FILL_LOADS] for how in AS_FILL}
    return _THICKNESS[px]


def _low_stand(px):
    """The thinnest wet fill of the bench (rows `even_const=1`, a load of 0.1)."""
    return _curves(px)[AS_FILL[0]][0][1]


def _load_fill(thickness, px, uneven=False):
    """(the load of the fill, how) for a wet thickness: up to the top of the rows `even_const=1` (0.75 at a load of 1) — by
    them (the numbers of V-4 are the same), thicker — by rows without `even_const` (up to 1.05: a usual underpainting of a
    flat 5 mm at a load of 1), thicker still — by two passes with rows (`AS_FILL`)."""
    kr = _curves(px)
    low_side, top = kr[AS_FILL[0]][0][1], kr[AS_FILL[-1]][-1][1]
    if not (low_side - 1e-9 <= thickness <= top + 1e-9):
        near = float(np.clip(thickness, low_side, top))
        raz = ', '.join(f'{k_} up to {kr[k_][-1][1]:.3g}' for k_ in AS_FILL)
        raise ValueError(f'blend_for: the wet thickness of the lying paint {thickness:.3g} is outside the bench — the fill '
                         f'gives {low_side:.3g}…{top:.3g} ({raz}; loads {FILL_LOADS[0]:g}…{FILL_LOADS[-1]:g}); the nearest — '
                         f'{near:.3g}')
    for how in AS_FILL[1:] if uneven else AS_FILL:      # V-4-3: a layer with grooves — without `even_const`
        hh = [h for _, h in kr[how]]
        if uneven and how == AS_FILL[1] and thickness < hh[0]:
            return float(np.interp(thickness, [h for _, h in kr[AS_FILL[0]]], [n_ for n_, _ in kr[AS_FILL[0]]])), AS_FILL[0]
        if thickness <= hh[-1] + 1e-9 or how == AS_FILL[-1]:
            return float(np.interp(thickness, hh, [n_ for n_, _ in kr[how]])), how


def _lab(h_, window):
    """The means by the pixels of the window: (L of the grey scale, L, a, b OKLab)."""
    from .eye import _kind, _frame, oklab, _L
    lab = oklab(_kind(h_, _frame(h_, window), False)).reshape(-1, 3)
    return float(_L(lab[:, 0]).mean()), lab.mean(axis=0)


def share_tone(lab_trace, lab_paint, lab_lies):
    """Where the colour of the track is on the segment 'the paint of the pass → the lying paint' in OKLab: 0 — the paint,
    1 — the lying paint (a projection, not clipped)."""
    d = np.asarray(lab_lies, np.float64) - np.asarray(lab_paint, np.float64)
    n = float(d @ d)
    if n < 1e-10:
        return float('nan')
    return float((np.asarray(lab_trace, np.float64) - lab_paint) @ d / n)


def zamer_hoda(h_, brush, paint, load, pressure, seed, thinner=None, even_const=None, px=PX, len_=LENGTH, layout='own'):
    """One pass of the bench over the canvas of the bench `h_` (it lays onto `h_`!): {'L', 'lab', 'window', 'response'} —
    the measure of the body of the track and the answer of the pass. The layout: 'own' — the pass into the layer of the
    fill, 'below' — into the layer above it with `mix_below=True`, 'over' — into the layer above it without blending,
    'two' — into the layer of the upper fill (`fill_two`) with `mix_below=True`. It also measures the live one in the test
    of the point."""
    from .path import path_with_pressure
    sh_ = float(brush.width)
    yc = HEIGHT_MM * px / 2
    a, b = (_px(v, px) for v in _stand_geometry(len_)[2])
    t_ = path_with_pressure([(a, yc), (b, yc)], sh_, pressure=float(pressure), entry=sh_ / 2, convergence=sh_ / 2, seed=seed)
    d_ = {}
    if thinner:
        d_['thinner'] = float(thinner)
    if even_const:
        d_['even_const'] = float(even_const)
    if layout in ('below', 'two'):
        d_['mix_below'] = True
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        resp_ = h_.stroke(t_, paint, brush.copy(), layer=LAYER_LIES if layout in ('own', 'two') else STROKE_LAYER, seed=seed,
                    load=load, **d_)
    w = (resp_.width if resp_ is not None and resp_.width else 0) or sh_
    window = _stroke_window(px, w, len_)
    L, lab = _lab(h_, window)
    return {'L': L, 'lab': lab, 'window': window, 'response': resp_}


def _mean_color(Ls, labs):
    from .eye import color, hex_
    L = float(np.mean(Ls))
    a, b = float(np.mean([v[1] for v in labs])), float(np.mean([v[2] for v in labs]))
    C = math.hypot(a, b)
    h = math.degrees(math.atan2(b, a)) % 360.0 if C >= 1e-6 else 0.0
    rgb = color(L, C, h)
    return {'L': round(L, 2), 'C': round(C, 4), 'h': round(h, 1), 'rgb': rgb, 'hex': hex_(rgb)}


def _response_mean(responses):
    from .eye import color, hex_
    col = [resp_.color for resp_ in responses if resp_ is not None and resp_.color is not None]
    if col:
        L = float(np.mean([c['L'] for c in col]))
        a = float(np.mean([c['C'] * math.cos(math.radians(c['h'])) for c in col]))
        b = float(np.mean([c['C'] * math.sin(math.radians(c['h'])) for c in col]))
        C = math.hypot(a, b)
        h = math.degrees(math.atan2(b, a)) % 360.0 if C >= 1e-6 else 0.0
        rgb = color(L, C, h)
        cvet_o = {'L': round(L, 2), 'C': round(C, 4), 'h': round(h, 1), 'rgb': rgb, 'hex': hex_(rgb)}
    else:
        cvet_o = None
    wet = {k_: round(float(np.mean([resp_.wet_data[k_] for resp_ in responses if resp_ is not None])), 3)
           for k_ in ('on_wet', 'picked', 'to_applied')}
    return {'color': cvet_o, 'wet_data': wet}


def _paint(color, kind):
    from .paint import Paint
    from . import calibration as cal
    if color is None:
        raise ValueError('blend_for: color=… is needed — the paint of the pass: (r, g, b), `Paint` or `color(L, C, h)`')
    cal._color(color)
    return Paint(tuple(int(round(float(v))) for v in tuple(color)[:3]), cal._kind_paints(kind, color))


def _forecast(brush, paint, lies_rgb, fill_of, load, pressure, thinner, even_const, px, len_, seeds=SEEDS, layout='own'):
    from .eye import oklab
    if layout == 'two':
        base = fill_two(fill_of[0], fill_of[1], px, len_)
    else:
        load_fill, kak_z = fill_of
        base = fill(lies_rgb, load_fill, px, len_=len_, how=kak_z)
    w0 = ROWS_MM[0] * px
    Ll, lab_l = _lab(base, _stroke_window(px, max(float(brush.width), 1.0), len_))
    lab_k = oklab(np.asarray(tuple(paint)[:3], np.float64))
    with_ = base.snapshot()
    Ls, labs, shares, responses = [], [], [], []
    for seed in seeds:
        z_ = zamer_hoda(base, brush, paint, load, pressure, seed, thinner, even_const, px, len_, layout)
        Ls.append(z_['L'])
        labs.append(z_['lab'])
        shares.append(share_tone(z_['lab'], lab_k, lab_l))
        responses.append(z_['response'])
        base.rollback(with_)
    result = _mean_color(Ls, labs)
    result.update(share=round(float(np.mean(shares)), 3), spread_L=round(float(np.std(Ls)), 2),
                spread_shares=round(float(np.std(shares)), 3), seed_count=len(seeds))
    result['response'] = _response_mean(responses)
    if layout == 'two':
        sl = _wet_of_layers(fill_two(fill_of[0], fill_of[1], px, len_), _stroke_window(px, w0, len_))
        result['lies'] = {'rgb': tuple(int(v) for v in lies_rgb), 'L': round(Ll, 2), 'length_mm': float(len_),
                         'thickness': round(sl[LAYER_LOW][0] + sl[LAYER_LIES][0], 4),
                         'two': [{'layer': and_, 'rgb': tuple(int(v) for v in z_[0]), 'load_fill': round(float(z_[1]), 3),
                                  'fill': z_[2], 'thickness': round(sl[and_][0], 4)}
                                 for and_, z_ in ((LAYER_LOW, fill_of[0]), (LAYER_LIES, fill_of[1]))]}
        return result
    result['lies'] = {'rgb': tuple(int(v) for v in lies_rgb), 'L': round(Ll, 2), 'load_fill': round(load_fill, 3),
                     'thickness': round(wet_thickness(fill(lies_rgb, load_fill, px, len_=len_, how=kak_z),
                                                    _stroke_window(px, w0, len_)), 4),
                     'length_mm': float(len_)}
    if kak_z != 'even_const':
        result['lies']['fill'] = kak_z
    return result


def _load(load):
    from .tool import LOADS as NAMES
    if isinstance(load, str):
        if load not in NAMES or load == 'dry':
            raise ValueError(f'blend_for: the load {load!r} — as a number or {", ".join(k_ for k_ in NAMES if k_ != "dry")}')
        return float(NAMES[load])
    n_ = float(load)
    if not (LOADS[0] - 1e-9 <= n_ <= LOADS[1] + 1e-9):
        near = min(max(n_, LOADS[0]), LOADS[1])
        raise ValueError(f'blend_for: the load {n_:g} is outside the bench — {LOADS[0]:g}…{LOADS[1]:g}; the nearest — {near:g}')
    return n_


def _irregularity(h_, region, layer):
    """V-4-3: σ/mean of the wet thickness of a layer in the region — the grooves of the rows (0 — even)."""
    where = h_._region(region)
    with_ = h_.layers[layer]
    h = np.asarray(with_.thickness[where], np.float64) * np.asarray(with_.wetness[where], np.float64)
    return float(h.std() / h.mean()) if h.size and h.mean() > 1e-9 else 0.0


def _wet_of_layers(h_, region):
    """The wet thickness of the place by layers: the name -> (wet, the whole thickness) — as `wet_thickness`, layer by
    layer."""
    from .numbers import _GRIP
    where = h_._region(region)
    result = {}
    for and_, with_ in h_.layers.items():
        t_ = np.asarray(with_.thickness[where], np.float64)
        h = t_ * np.asarray(with_.wetness[where], np.float64) * (1.0 - _GRIP * np.clip(np.asarray(with_.grip[where], np.float64), 0.0, 1.0))
        result[and_] = (float(h.mean()) if h.size else 0.0, float(t_.mean()) if t_.size else 0.0)
    return result


def _colors_of_layers(h_, spot, layer):
    """V-4-3: (sRGB of the paint of the layer `layer` at the place — the mean of its colour by coverage, sRGB of what is
    under it — the ground and the layers below, as the eye sees them without light), 0–255."""
    from .paint import from_linear
    where = h_._region(spot)
    names = list(h_.layers)
    k_ = np.empty(np.asarray(h_.layers[names[0]].coverage[where]).shape + (3,), np.float64)
    k_[:] = h_.ground
    for and_ in names[:names.index(layer)]:
        with_ = h_.layers[and_]
        a = np.asarray(with_.coverage[where], np.float64)[..., None]
        if with_.skip is not None:
            k_ *= np.asarray(with_.skip[where], np.float64)
        k_ += (np.asarray(with_.color[where], np.float64) - k_) * a
    with_ = h_.layers[layer]
    a = np.asarray(with_.coverage[where], np.float64)[..., None]
    own = (np.asarray(with_.color[where], np.float64) * a).reshape(-1, 3).sum(0) / max(float(a.sum()), 1e-9)
    v8 = lambda lin: tuple(int(round(v)) for v in np.clip(from_linear(lin) * 255.0, 0, 255))
    return v8(own), v8(k_.reshape(-1, 3).mean(0))


def _layout_canvas(h_, spot, layer, mix_below):
    """The layers of the place against the layer of the pass — as `h.stroke(…, layer=layer, mix_below=…)` will see them:
    the pass blends with the wet paint of its own layer, with `mix_below` — also with that of the layers under it. The
    answer: (the layout of the bench, the wet thickness it blends with (or — for 'over' — the wet under the pass),
    {'stroke_t', 'mix_below', 'mixes', 'not_mixes', 'above'}, a word or None)."""
    by = _wet_of_layers(h_, spot)
    names = list(by)
    if layer in names:
        below, above = names[:names.index(layer)], names[names.index(layer) + 1:]
    else:
        below, above = names, []                     # there is no such layer — the pass will make it on top
    own = by.get(layer, (0.0, 0.0))[0]
    under = sum(by[and_][0] for and_ in below)
    layers = {'stroke_t': layer, 'mix_below': bool(mix_below),
            'mixes': [and_ for and_ in ([layer] if layer in by else []) + (below if mix_below else []) if by[and_][0] > WET],
            'not_mixes': [and_ for and_ in ([] if mix_below else below) if by[and_][0] > WET],
            'above': [and_ for and_ in above if by[and_][1] > WET]}
    words = []
    if layers['above']:
        words.append(f'above the layer {layer!r} paint of the layers {", ".join(map(repr, layers["above"]))} lies at the '
                     'place — on the canvas the track will be under it (the forecast — the colour of the track itself, '
                     'without it)')
    mixes = own + (under if mix_below else 0.0)
    if mix_below and own > WET and under > WET:     # V-4-3: the bench in two layers — the lying paint of its own over that of the lower ones
        if len(layers['mixes']) > 2:
            words.append(f'wet in {len(layers["mixes"])} layers — the bench lays two: its own and everything under it in one fill '
                         '(the colour — as it shows under the layer of the pass)')
        return 'two', (own, under), layers, ('; '.join(words) or None)
    if mixes > WET:
        layout = 'own' if own >= (under if mix_below else 0.0) else 'below'
        return layout, mixes, layers, ('; '.join(words) or None)
    if under > WET:
        words.insert(0, f'the pass will lie on top: there is no wet in the layer {layer!r}, and the wet under it (the layers '
                        f'{", ".join(map(repr, layers["not_mixes"]))}) the pass does not take — mix_below=True or the layer '
                        'of the lying paint is needed; the share — the showing through and the uncovered, not blending')
        return 'over', under, layers, '; '.join(words)
    raise ValueError(f'blend_for: there is no wet paint at the place {tuple(spot)} (thickness × wetness ≈ 0) — over dry '
                     'there is no blending: the track will lie on top (`load_for`, `r.color`)')


def _lies(lies, canvas, thickness, underpainting, px, layer=None, mix_below=False, lies_in=None):
    """(rgb of the lying paint, (the load of the fill of the bench, how), the layout, the layers, the word)."""
    if (thickness is not None) and (underpainting is not None):
        raise ValueError('blend_for: the thickness of the lying paint — one of the two: thickness= (wet, as '
                         '`Layer.thickness`) or underpainting= (the load of the fill)')
    try:
        t_ = tuple(float(v) for v in tuple(lies))
    except (TypeError, ValueError):
        t_ = ()
    sloi_h = 'base' if layer is None else str(layer)
    if len(t_) == 4:                                  # a place of the canvas of the model
        if canvas is None:
            raise ValueError('blend_for: lies=(x0, y0, x1, y1) — a place of the canvas: give canvas=h too')
        if lies_in is not None:
            raise ValueError('blend_for: lies_in= — only without a canvas; with canvas= the layers of the place are taken from the canvas')
        rgb = tuple(canvas.mean(t_, light=False)['rgb'])
        layout, wet_amount, layers, word = _layout_canvas(canvas, t_, sloi_h, mix_below)
        if layout == 'two':
            if thickness is not None or underpainting is not None:
                raise ValueError('blend_for: the wet of the place is in two layers (the layer of the pass and under it, mix_below) — '
                                 'the thicknesses are taken from the canvas layer by layer; do not give thickness= or '
                                 'underpainting=')
            low_side = _low_stand(px)
            if min(wet_amount) >= low_side:
                own_rgb, under_rgb = _colors_of_layers(canvas, t_, sloi_h)
                names = list(canvas.layers)
                pod_n = [and_ for and_ in names[:names.index(sloi_h)] if and_ in layers['mixes']]
                nr_under = any(_irregularity(canvas, t_, and_) > UNEVEN for and_ in pod_n)
                nr_own = _irregularity(canvas, t_, sloi_h) > UNEVEN
                if nr_under or nr_own:
                    word = '; '.join([with_ for with_ in (word,) if with_] + [
                        f'the forecast is off by up to 10 L: the wet is in two layers with grooves (σ/mean of the thickness > {UNEVEN:g}) — '
                        'the bench lays both with its own rows across the pass and does not repeat the grooves of the place '
                        '(at the trials — 1–10 L, more at a thick layer of the pass with grooves along the course); over '
                        'even wet — within 2 L; more exactly — h.test'])
                layers['layout'] = layout
                return rgb, ((under_rgb,) + _load_fill(wet_amount[1], px, nr_under),
                             (own_rgb,) + _load_fill(wet_amount[0], px, nr_own)), layout, layers, word
            little = sloi_h if wet_amount[0] < low_side else 'under it'
            layout = 'own' if wet_amount[0] >= wet_amount[1] else 'below'
            word = '; '.join([with_ for with_ in (word,) if with_] + [
                f'the wet is in two layers, but {"in the layer " + repr(little) if little == sloi_h else little} there is little '
                f'of it ({min(wet_amount):.3g} < {low_side:.3g} — thinner than the fill of the bench): the bench lays it all '
                f'({sum(wet_amount):.3g}) in one fill of the colour of the place'])
            thickness = sum(wet_amount)
        elif thickness is None and underpainting is None:
            thickness = wet_amount
    elif len(t_) == 3:
        from . import calibration as cal
        cal._color(t_)
        rgb = tuple(int(round(v)) for v in t_)
        lv = sloi_h if lies_in is None else str(lies_in)
        if lv == sloi_h:
            layout, word = 'own', None
        elif mix_below:
            layout, word = 'below', None
        else:
            layout = 'over'
            word = (f'the pass will lie on top: the lying paint in the layer {lv!r}, the pass — in {sloi_h!r} without mix_below — '
                     'with the wet under it it does not blend; the share — the showing through and the uncovered, not '
                     'blending')
        layers = {'stroke_t': sloi_h, 'mix_below': bool(mix_below), 'mixes': [] if layout == 'over' else [lv],
                'not_mixes': [lv] if layout == 'over' else [], 'above': []}
    else:
        raise ValueError(f'blend_for: lies={lies!r} — the colour of the wet paint (r, g, b) or a place of the canvas (x0, y0, '
                         'x1, y1) with canvas=')
    layers['layout'] = layout
    if underpainting is not None:
        n_ = float(underpainting)
        if not (FILL_LOADS[0] - 1e-9 <= n_ <= FILL_LOADS[-1] + 1e-9):
            near = min(max(n_, FILL_LOADS[0]), FILL_LOADS[-1])
            raise ValueError(f'blend_for: the underpainting {n_:g} is outside the bench — the load of the fill {FILL_LOADS[0]:g}…'
                             f'{FILL_LOADS[-1]:g}; the nearest — {near:g}')
        return rgb, (n_, 'even_const'), layout, layers, word
    if thickness is None:
        raise ValueError('blend_for: how much lies — thickness= (a wet thickness, as `Layer.thickness`; from a place of the '
                         'canvas — of itself) or underpainting= (the load of a fill with rows `flat` 5 mm, `even_const=1`)')
    return rgb, _load_fill(float(thickness), px), layout, layers, word


def _clarify(forecast, target, n_, a, b, nj, step_count=4, exactly=0.02):
    """The root of the sweep (the seeds `SEEDS_SEARCH`) — with all the seeds `SEEDS`: a false position inside the segment
    of the grid [a, b] by the log of the load; in a steep place 8 seeds and 24 diverge by 0.05–0.1 of a share. The
    answer — the forecast at the best point."""
    def in_(x):
        p_ = forecast(round(float(x), 4))
        p_.update(load=round(float(x), 4), pressure=nj)
        return p_
    best = in_(n_)
    if abs(best['share'] - target) <= exactly or a == b:
        return best
    la, lb = math.log(a), math.log(b)
    fa, fb = in_(a)['share'] - target, in_(b)['share'] - target
    for _ in range(step_count):
        if fa * fb > 0:
            break
        x = la + (lb - la) * fa / (fa - fb) if fa != fb else (la + lb) / 2
        p_ = in_(math.exp(x))
        f = p_['share'] - target
        if abs(f) < abs(best['share'] - target):
            best = p_
        if abs(f) <= exactly:
            break
        if f * fa < 0:
            lb, fb = x, f
        else:
            la, fa = x, f
    return best


def blend_for(brush, lies, color=None, share=None, load=None, pressure=None, kind=None, thinner=None, even_const=None,
                 thickness=None, underpainting=None, length=None, canvas=None, px_on_mm=None, layer=None, mix_below=False,
                 lies_in=None):
    """V-4: one pass over paint lying wet in numbers — before laying down.

    `lies` — the wet paint under the pass: a colour (r, g, b) with a thickness (`thickness=` — wet, the units of
    `Layer.thickness`, or `underpainting=` — the load of the fill of the bench 0.1–1) or a place of the canvas (x0, y0, x1,
    y1) with `canvas=h`: the colour — `h.mean` of the place without light, the thickness — the wet paint of the place (the
    sum over the layers of thickness × wetness × (1 − 0.85 × grip)), if not given. `color` — the paint of the pass (sRGB,
    `Paint` — the look comes with it, `color(L, C, h)`), required. The brush — any, as it is (by a copy). `length` — the
    pass, mm.

    With a load — a forecast: {'share' — the share of the tone of the lying paint in the body of the track (0 — the paint
    of the pass, 1 — the lying paint; OKLab), 'L', 'C', 'h', 'rgb', 'hex' — the colour of the body of the track (as
    `h.mean` of the middle half of the pass and of the width), 'spread_L', 'spread_shares' — by seed (one pass wanders that
    much), 'response' — the mean of `r.color` and `r.wet_data` of the pass, 'lies' — the colour, L and the wet thickness of
    the underpainting of the bench, 'load', 'pressure'}. With an order `share=` — the load for it (if the pressure is given
    — at it; if not — first 0.6, then the nearest 0.5, 0.65, 0.35, 0.8) and the forecast at that point; of several loads —
    the largest (it covers more densely). An unreachable one and one outside the bench — a `ValueError` with the nearest.

    The layer (V-4-2) — as at `h.stroke`: `layer=` — the layer of the pass (the default 'base', as at a pass),
    `mix_below=` — to blend also with the wet of the layers under it. The pass takes the wet of its own layer only (with
    `mix_below` — of the lower ones too). With `canvas=` the layers of the place are read from the canvas: the thickness —
    the wet of those layers the pass will blend with; the bench lays the fill into its own layer, the pass — into the same
    layer ('own'), into the layer above it with `mix_below` ('below') or without blending ('over': the wet is only under
    the pass and it does not take it — the forecast of the colour is there, but 'word' and a warning: 'the pass will lie on
    top'). Without a canvas the lying paint — in the layer of the pass, otherwise `lies_in=` — the name of its layer (under
    the layer of the pass). In the answer 'layers': {'stroke_t', 'mix_below', 'mixes', 'not_mixes', 'above', 'layout'};
    'word' — when the forecast is not about blending or a foreign layer lies above the pass.

    The count — the pass on its own bench (`brush/blending.py`): smooth ground (166, 146, 129), the underpainting — a fill
    with rows in one covering paint (a wet thickness of 0.07–0.75 — rows `even_const=1`, up to 1.05 — without `even_const`,
    thicker — two passes), the pass straight across the rows `length=` long (mm, the default 45), 24 seeds. Its own path,
    grain, a transparent or a multilayer underpainting, the lying paint in spots — closer to `h.test`. The count only: the
    canvas of the model, the brush and the journal are not changed."""
    px = float(canvas.px_on_mm) if (canvas is not None and canvas.px_on_mm) else float(px_on_mm or PX)
    paint = _paint(color, kind)
    len_ = LENGTH if length is None else float(length)
    if not (LENGTHS[0] <= len_ <= LENGTHS[1]):
        near = min(max(len_, LENGTHS[0]), LENGTHS[1])
        raise ValueError(f'blend_for: the length of the pass {len_:g} mm — the bench {LENGTHS[0]:g}…{LENGTHS[1]:g} mm; the nearest — {near:g}')
    lies_rgb, nz, rk, layers, word = _lies(lies, canvas, thickness, underpainting, px, layer, mix_below, lies_in)

    def ready(p_):
        p_['layers'] = dict(layers)
        if word:
            p_['word'] = word
            warnings.warn('blend_for: ' + word, stacklevel=3)
        return p_
    if thinner is not None and not (0.0 <= float(thinner) <= 1.0):
        raise ValueError(f'blend_for: the thinner {float(thinner):g} — from 0 to 1')
    if pressure is not None and not (0.05 <= float(pressure) <= 1.0):
        near = min(max(float(pressure), 0.05), 1.0)
        raise ValueError(f'blend_for: the pressure {float(pressure):g} — from 0.05 to 1; the nearest — {near:g}')
    if share is None:
        if load is None:
            raise ValueError('blend_for: give load= (a forecast) or share= (an order)')
        n_ = _load(load)
        nj = PRESSURE if pressure is None else float(pressure)
        p_ = _forecast(brush, paint, lies_rgb, nz, n_, nj, thinner, even_const, px, len_, layout=rk)
        p_.update(load=n_, pressure=nj)
        return ready(p_)
    if load is not None:
        raise ValueError('blend_for: with share= do not give the load — it is what is being picked (the pressure — you may)')
    target = float(share)
    if not (0.0 < target < 1.0):
        raise ValueError(f'blend_for: the share {target:g} — from 0 to 1 (the share of the tone of the lying paint in the track)')
    pressures = (float(pressure),) if pressure is not None else (PRESSURE,) + tuple(sorted(PRESSURES, key=lambda v: abs(v - PRESSURE)))
    grid = LOAD_GRID
    least, naib, where = 2.0, -1.0, None
    for nj in pressures:
        v = np.array([_forecast(brush, paint, lies_rgb, nz, n_, nj, thinner, even_const, px, len_, SEEDS_SEARCH, rk)['share']
                      for n_ in grid]) - target
        if np.all(np.isfinite(v)):
            if least > v.min() + target:
                least = float(v.min() + target)
            if naib < v.max() + target:
                naib = float(v.max() + target)
        roots = []                                   # (the load by the grid, a segment of the grid)
        for i in range(len(grid) - 1):
            if v[i] == 0 or v[i] * v[i + 1] < 0:
                a, b = math.log(grid[i]), math.log(grid[i + 1])
                t = v[i] / (v[i] - v[i + 1]) if v[i] != v[i + 1] else 0.0
                roots.append((math.exp(a + (b - a) * t), (grid[i], grid[i + 1])))
        if v[-1] == 0:
            roots.append((grid[-1], (grid[-1], grid[-1])))
        if roots:
            n_, (a, b) = roots[-1]
            return ready(_clarify(lambda x: _forecast(brush, paint, lies_rgb, nz, x, nj, thinner, even_const, px, len_,
                                                       layout=rk), target, float(n_), a, b, nj))
    if naib < 0:
        raise ValueError('blend_for: the paint of the pass and the lying paint are of one colour — there is no share of the tone')
    near = least if target < least else naib
    than = f'a pressure of {pressures[0]:g}' if len(pressures) == 1 else f'pressures {", ".join(f"{v:g}" for v in pressures)}'
    raise ValueError(f'blend_for: the share {target:g} is unreachable ({than}, a load {grid[0]:g}…{grid[-1]:g}): the '
                     f'pass takes {least:.2f}…{naib:.2f} of the tone of the lying paint; the nearest — {near:.2f}' +
                     ('; less of the lying paint — thicker paint, a lighter hand, dry the lying paint (`h.dry`)'
                      if target < least else
                      '; more of the lying paint — thinner paint and a stronger pressure, a soft brush or the rubbing of a '
                      'wiped one'))
