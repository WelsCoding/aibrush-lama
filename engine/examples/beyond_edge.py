"""Blending beyond the edge of the paint of a layer (Z-1): a wiped soft brush goes from the wet blot of its own layer onto the empty place of the layer
and back. A sheet of brush trials, not a piece of a picture.

    python3 examples/beyond_edge.py [folder]   # from the "engine" folder: crops ×4 before and after, the numbers to the window

A canvas of 460×220. The layer "low_side" — light passes of `flat` 100, dried. The layer "blot" — one light paint with `soft` 48,
by standing passes: dense at x 40–110 (a load of 0.4), further the film fades out (0.2 → 0.08 → 0.02, up to x ≈ 215) — an edge
without a seam, as at a second session over the dry. The blending — `soft` 48, `load=0`, the colour `None`, a pressure of 0.45, `'lift'`:
passes every 14 px, the even ones — from the blot beyond the edge (x 70 → 430), the odd ones — from the empty place into the blot (430 → 70).

What there should be (and what `measure` measures): outside the paint of the layer the pass does nothing — the lower layer is the same, in the layer "blot" there
is nothing; in the paint of the layer itself there is no colour darker than itself — the layer has one paint, there is nowhere for a dark one to come from. Before Z-1 it was
otherwise: beyond the edge of the paint a film without colour lay down (grey over the light), and a pass entering the blot from an empty place carried
grey tails into the light.
The import lays nothing: `from examples.beyond_edge import sheet, measure` (from the "engine" folder)."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # the "engine" folder

import numpy as np

from brush import Canvas, Brush, gesture

PRESETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'presets')
GROUND = (166, 146, 129)
LOW, PAINT = (243, 240, 235), (255, 255, 251)
SH_, V_ = 460, 220
OUTSIDE = (320, 20, 440, 200)        # the region where there is no paint of the layer "blot": further than two widths of the brush from the edge of the blot
IN_PAINT = (40, 30, 200, 190)    # the region of the blot with its fading edge


def blot(h_, seed=0):
    """The dried light layer "low_side" and the wet blot of the layer "blot", fading to nothing by x ≈ 215."""
    pl = Brush.from_file(os.path.join(PRESETS, 'flat.json'), width=100)
    for i, y in enumerate(range(20, V_ + 40, 60)):
        h_.stroke(gesture([[-40, y], [SH_ + 40, y]], 100, 'stop', seed=seed + i, pressure=0.7), LOW, pl.with_(), layer='low_side', load=0.6)
    h_.dry(1.0)
    mg = Brush.from_file(os.path.join(PRESETS, 'soft.json'), width=48)
    n = 0
    for x, load_at in ((40, 0.4), (75, 0.4), (110, 0.4), (140, 0.2), (165, 0.08), (190, 0.02)):
        for y0 in (15, 110):
            h_.stroke(gesture([[x, y0], [x, y0 + 95]], 48, 'stop', seed=seed + 100 + n, pressure=0.5), PAINT, mg.with_(), layer='blot', load=load_at)
            n += 1
    return mg


def blend(h_, mg, seed=0):
    """A wiped soft 48 across the edge of the blot: from the paint onto the empty place of the layer and back."""
    for j, y in enumerate(range(30, V_ - 20, 14)):
        a, b = (70, 430) if j % 2 == 0 else (430, 70)
        h_.stroke(gesture([[a, y], [b, y]], 48, 'lift', seed=seed + 300 + j, pressure=0.45), None, mg.with_(), layer='blot', load=0)


def _state(h_):
    """The picture (grey sRGB, without the light) and the fields of the layer "blot" — for the measure."""
    x0, y0, x1, y1 = IN_PAINT
    sl = h_.layers['blot']
    return dict(kind=np.asarray(h_.view(light=False), dtype=np.float64).mean(axis=2),
                color=np.array(sl.color)[y0:y1, x0:x1].mean(axis=2), coverage=np.array(sl.coverage),
                thickness=np.array(sl.thickness))


def measure(until, after):
    """What the blending has done: outside the paint of the layer — the mean |ΔL| of the picture (grey sRGB 0–255), the largest darkening of
    a pixel, the pixels of the layer with a film; in the paint of the layer — the darkest colour of the film that covers (a coverage ≥ 0.3; linear
    light 0–1), before and after, and the pixels with a dark film (a colour below 0.6 at a coverage ≥ 0.01)."""
    x0, y0, x1, y1 = OUTSIDE
    d = (after['kind'] - until['kind'])[y0:y1, x0:x1]
    a0, b0, a1, b1 = IN_PAINT
    def dark(with_):
        A = with_['coverage'][b0:b1, a0:a1]
        return float(with_['color'][A >= 0.3].min()), int(((with_['color'] < 0.6) & (A >= 0.01)).sum())
    return dict(outside_dL=float(np.abs(d).mean()), outside_darker=float(-d.min()),
                outside_film=int((after['thickness'][y0:y1, x0:x1] > 0).sum()),
                color_to=dark(until)[0], color_after=dark(after)[0], dark_to=dark(until)[1], dark_after=dark(after)[1])


def sheet(seed=0, cores=1, journal=None):
    """A canvas with the blot and the blending beyond the edge. The answer — (the canvas, the measure)."""
    h_ = Canvas(SH_, V_, ground=GROUND, px_on_mm=8.0, cores=cores, journal=journal)
    mg = blot(h_, seed)
    until = _state(h_)
    blend(h_, mg, seed)
    return h_, measure(until, _state(h_)), until


if __name__ == '__main__':
    dest = next((a for a in sys.argv[1:] if not a.startswith('--')), '.')
    os.makedirs(dest, exist_ok=True)
    for seed in (0, 1000, 2000):
        h_, m_, _ = sheet(seed)
        print(f"seed {seed}: outside the paint of the layer |ΔL| {m_['outside_dL']:.2f}, the darkest at {m_['outside_darker']:.1f}, the pixels with a film {m_['outside_film']}; "
              f"in the paint: the darkest colour {m_['color_to']:.3f} → {m_['color_after']:.3f}, of the dark film {m_['dark_to']} → {m_['dark_after']} px")
        if seed == 0:
            h_.view((120, 30, 270, 180), 4, light=False, path=os.path.join(dest, 'beyond_edge_x4.png'))
            h_.view((0, 0, SH_, V_), 2, light=False, path=os.path.join(dest, 'beyond_edge.png'))
