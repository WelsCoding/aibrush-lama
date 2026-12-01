""""Brush" — an engine of the oil stroke, version 3: it counts every hair and writes the pixels itself."""
from .canvas import Canvas, Layer
from .hints import Hint
from .brush import Brush, path_with_pressure, gesture, pressure_along, sections_touches, polyline, jab, LOADS
from .paint import mix, mix_srgb, Paint, KINDS, MEDIUM
from .eye import color, lch, lightness, hex_, difference_colors
from . import palette as _palette     # M-1: `b.pick('name')` — the error in words (`palette._wrap_pick`)
from .enough import enough as _enough
Brush.enough = _enough    # O-1: `b.enough(…)` — here, not in `tool.py`: a forecast, not physics (the hash of the tables is the same)


def load_for(brush, coverage=None, pressure=0.6, kind=None, thinner=None, thickness=None, px_on_mm=None, color=None,
                length=None):
    """5e, 5e-2 (V-2): the load for the coverage or the thickness of a single pass over dry — by the table; paint that does
    not cover needs `color=`. In detail — `brush.calibration.load_for`, the reference "Calibration of coverage". O-1:
    for a brush with live paint (`b.pick(color, amount)`) the answer — the same number with the fields `.enough_mm` (how
    many mm of the path the remainder will cover with this load and pressure — `b.enough`), `.enough` (the whole answer)
    and, with `length=` (mm of the pass), `.on_stroke_t` (True — it will be enough); the canvas px — `px_on_mm` (8
    without it). For a brush without live paint — the former number, as it was."""
    from .calibration import load_for as n_
    from .enough import with_remainder
    from .hints import function_taken
    function_taken('load_for')
    response = n_(brush, coverage=coverage, pressure=pressure, kind=kind, thinner=thinner, thickness=thickness, px_on_mm=px_on_mm,
              color=color)
    return with_remainder(response, brush, pressure, thinner, px_on_mm, length)


def along_table(brush, load, pressure=0.6, kind=None, thinner=None, px_on_mm=None, color=None):
    """5e, 5e-2 (V-1): what a load will give in a single pass over dry — the coverage, the thickness, the share, the spread —
    by the table; paint that does not cover needs `color=`. In detail — `brush.calibration.along_table`."""
    from .calibration import along_table as p_
    return p_(brush, load, pressure=pressure, kind=kind, thinner=thinner, px_on_mm=px_on_mm, color=color)


def plan_coverage(brush, coverage, step_rows=0.8, drying=False, pressure=0.6, kind=None, thinner=None, color=None,
                  px_on_mm=None, passes=None, length=None):
    """V-3: how many passes of a series of parallel rows and what load will give the coverage — by the table of a single pass
    and the law of accumulation; it lays nothing. In detail — `brush.rows.plan_coverage`, the reference "Calibration of
    coverage". O-1: for a brush with live paint the answer has also 'enough_mm' (the path of the remainder with the load
    of the plan — `b.enough`), 'enough' and, with `length=` (mm of the row), 'rows_to_refill'; the canvas px — `px_on_mm`
    (8 without it). Without live paint — the former answer."""
    from .rows import plan_coverage as p_
    from .enough import with_remainder
    response = p_(brush, coverage, step_rows=step_rows, drying=drying, pressure=pressure, kind=kind, thinner=thinner, color=color,
              px_on_mm=px_on_mm, passes=passes)
    return with_remainder(response, brush, pressure, thinner, px_on_mm, length, plan=True)



def grooves_for(brush, σ=None, load=None, pressure=0.6, kind=None, thinner=None, even_const=None, force=None, color=None,
                light=True, px_on_mm=None):
    """V-5: σ and the spread of the grooves of one pass (`c.grooves`, with light and without) before laying — by the table of
    the texture; with σ= — the load (or `even_const`, a thinner) to order; it lays nothing. In detail —
    `brush.texture.grooves_for`, the reference "Grooves in numbers"."""
    from .texture import grooves_for as b_
    return b_(brush, σ=σ, load=load, pressure=pressure, kind=kind, thinner=thinner, even_const=even_const, force=force,
             color=color, light=light, px_on_mm=px_on_mm)


def blend_for(brush, lies, color=None, share=None, load=None, pressure=None, kind=None, thinner=None, even_const=None,
                 thickness=None, underpainting=None, length=None, canvas=None, px_on_mm=None, layer=None, mix_below=False,
                 lies_in=None):
    """V-4: one pass over wet paint that lies there, in numbers before laying — the share of the tone of what lies in the
    trace, the colour of the body of the trace, `r_.wet_data` and `r_.color`; with `share=` — the load (and the
    pressure) to order; `layer=` and `mix_below=` — as in a stroke (V-4-2); it does not touch the canvas of the model.
    In detail — `brush.blending.blend_for`, the reference "Mixing over wet in numbers"."""
    from .blending import blend_for as with_
    from .hints import function_taken
    function_taken('blend_for')
    return with_(brush, lies, color=color, share=share, load=load, pressure=pressure, kind=kind, thinner=thinner,
             even_const=even_const, thickness=thickness, underpainting=underpainting, length=length, canvas=canvas, px_on_mm=px_on_mm,
             layer=layer, mix_below=mix_below, lies_in=lies_in)


def edge_for(brush, border_mm=None, load=None, pressure=None, along_wet=None, canvas=None, spot=None, layer=None,
             field=True, length=None, px_on_mm=None, thinner=None, color=None):
    """K-5: the edge of one pass (`r_.edge`: the border in mm and px, the tornness, the word) before laying — a forecast with
    the load and the pressure; with `border_mm=` — the load, the pressure and, if need be, the field `border` of the
    brush to order; over dry and over wet; it lays nothing. In detail — `brush.edge.edge_for`, the reference "The edge
    in numbers"."""
    from .edge import edge_for as k_
    return k_(brush, border_mm=border_mm, load=load, pressure=pressure, along_wet=along_wet, canvas=canvas, spot=spot,
             layer=layer, field=field, length=length, px_on_mm=px_on_mm, thinner=thinner, color=color)


def limit_lightness(brush, color, underlayer, load=None, pressure=0.6, passes=1, wet=False, L=None, light=False,
                    px_on_mm=None, limit=False):
    """Z-2 (V-6): L of a field of dense rows of paint with this brush over the underlayer — before laying, on a live bench
    (16 fields: the mean, the spread of the field, the error of the mean); with `limit=True` — also the limit (lighter
    than a light one, darker than a dark one it will not come out); with `L=` — the load and the passes to order or a
    `ValueError` with the nearest. In detail — `brush.limit.limit_lightness`, the references "Calibration of coverage",
    "The limit of lightness"."""
    from .limit import limit_lightness as p_
    return p_(brush, color, underlayer, load=load, pressure=pressure, passes=passes, wet=wet, L=L, light=light,
             px_on_mm=px_on_mm, limit=limit)


__all__ = ['Canvas', 'Layer', 'Hint', 'Brush', 'path_with_pressure', 'gesture', 'pressure_along', 'sections_touches', 'polyline', 'jab', 'LOADS', 'mix', 'mix_srgb', 'Paint', 'MEDIUM', 'KINDS', 'color', 'lch', 'lightness', 'hex_', 'difference_colors', 'load_for', 'along_table', 'plan_coverage', 'grooves_for', 'blend_for', 'edge_for', 'limit_lightness']
