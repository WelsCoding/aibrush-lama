"""Scratching with a stylus through the wet (K-14a): a light line in a single movement. A sheet of tool probes, not a
piece of a picture.

    python3 examples/stylus.py [folder]   # from the "engine" folder: a 1:1 sheet and ×4 crops, the numbers to stdout

A canvas of 75×75 mm (600×600 px at 8 px/mm). A light layer is dried, over it a dark wet one (load 0.6, rows
overlapping by half a brush). Six pairs of lines with
`c.remove(points, 'stylus', width=…)`: a tip of 1 and 3 mm, pressure 0.3 / 0.6 / 0.9, a straight line and an arc.

- pressure 0.9 — the tip runs on dry: along the axis of the line the lower layer is open, at the sides rollers of
  pushed-aside paint;
- pressure 0.6 — a film under the tip: the line is darker; 0.3 — a groove in the paint, the lower layer is not visible;
- a 3 mm tip at the same pressure leaves a film three times thicker than 1 mm; its line is wider, and the clean band
  along the axis is narrow: the tip is round;
- the volume of paint on the sheet is the same, the dry layer is untouched.

`measure(c, spots)` — L along the axis of every straight line and L of the lower layer in the same place, the volume of
the layers before and after, the rollers.
Importing lays nothing down: `from examples.stylus import sheet, measure` (from "engine")."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # the "engine" folder

import numpy as np

from brush import Canvas, Brush, gesture

PRESETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'presets')
GROUND = (200, 190, 170)
LIGHT, DARK = (214, 170, 92), (38, 30, 24)
LINES = ((1, 0.3), (1, 0.6), (1, 0.9), (3, 0.3), (3, 0.6), (3, 0.9))      # the tip, mm; the pressure


def _L(picture):
    """The lightness L* of a linear picture."""
    k_ = np.asarray(picture, np.float64)[..., :3]
    Y = 0.2126 * k_[..., 0] + 0.7152 * k_[..., 1] + 0.0722 * k_[..., 2]
    return 116.0 * np.cbrt(np.maximum(Y, 1e-9)) - 16.0


def _volume(h_):
    return sum(float(np.asarray(with_.thickness, np.float64).sum()) for with_ in h_.layers.values())


def sheet(px_on_mm=8.0, load_bottom=0.25):
    """A sheet of probes. Returns (canvas, spots) — `spots` holds the lines, the responses of the stylus and what was there before the scratching (for `measure`)."""
    k = px_on_mm
    h_ = Canvas(int(75 * k), int(75 * k), ground=GROUND, px_on_mm=px_on_mm)
    pl = Brush.from_file(os.path.join(PRESETS, 'flat.json'), width_mm=7.5)
    rows = [(2.5 + 6.9 * i) * k for i in range(12)]
    for i, y in enumerate(rows):
        h_.stroke(gesture([[-5 * k, y], [80 * k, y]], 7.5 * k, 'stop', seed=i, pressure=0.7), LIGHT, pl.with_(), layer='low_side', load=load_bottom)
    h_.dry(1.0)
    spots = {'k': k, 'L_bottom': _L(h_.picture(light=False)),
             'low_side': {p_: np.array(getattr(h_.layers['low_side'], p_)) for p_ in ('thickness', 'color', 'coverage', 'wetness', 'grip')}}
    for i in range(24):                                        # the dark one — in rows overlapping by half a brush: it covers solidly
        y = (1.0 + 3.45 * i) * k
        h_.stroke(gesture([[-5 * k, y + 0.9 * k], [80 * k, y - 0.6 * k]], 7.5 * k, 'stop', seed=100 + i, pressure=0.7), DARK, pl.with_(), layer='top', load=0.6)
    spots['volume_until'] = _volume(h_)
    spots['top_until'] = np.array(h_.layers['top'].thickness)
    spots['L_to'] = _L(h_.picture(light=False))
    spots['straight'], spots['arcs'] = [], []
    u = np.linspace(0.0, np.pi, 40)
    for i, (mm, n_) in enumerate(LINES):
        y = (8 + 10.5 * i) * k
        points = [[7 * k, y, n_], [37 * k, y + 1.5 * k, n_]]
        spots['straight'].append((mm, n_, points, h_.remove(points, 'stylus', width=mm * k)))
        arc = np.column_stack([(55 + 11 * np.cos(u) * (1 if i % 2 else -1)) * k, (y / k - 2 + 4 * np.sin(u)) * k, np.full(len(u), n_)])
        spots['arcs'].append((mm, n_, arc, h_.remove(arc, 'stylus', width=mm * k)))
    return h_, spots


def measure(h_, spots):
    """The numbers of the sheet: 'volume_%' — by what percentage the volume of paint on the sheet changed; 'bottom_intact'
    — the dry layer is intact bit for bit; 'straight' — for each line: (mm, pressure, L along the axis — the median, L
    of the lower layer in the same place, L of the dark one before the scratching, the roller — how many times thicker
    the layer at the sides of the groove is than it lay, the response of the stylus)."""
    k = spots['k']
    L = _L(h_.picture(light=False))
    top = np.asarray(h_.layers['top'].thickness, np.float64)
    response = {'volume_%': 100.0 * (_volume(h_) - spots['volume_until']) / spots['volume_until'],
             'bottom_intact': all(np.array_equal(was, np.asarray(getattr(h_.layers['low_side'], p_))) for p_, was in spots['low_side'].items()),
             'straight': []}
    for mm, n_, ((xa, ya, _), (xb, yb, _)), resp_ in spots['straight']:
        xs = np.arange(int(xa + 5 * k), int(xb - 5 * k))
        ys = np.round(ya + (yb - ya) * (xs - xa) / (xb - xa)).astype(int)
        flank = int(round(resp_.width / 2.0)) + 1 if resp_ else int(mm * k / 2)
        band = [ys + s * (flank + j) for s in (-1, 1) for j in range(max(2, int(0.4 * k)))]
        roller = float(np.mean([top[r, xs].mean() for r in band]) / max(np.mean([spots['top_until'][r, xs].mean() for r in band]), 1e-9))
        response['straight'].append((mm, n_, float(np.median(L[ys, xs])), float(np.median(spots['L_bottom'][ys, xs])),
                                float(np.median(spots['L_to'][ys, xs])), roller, resp_))
    return response


if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else None
    h_, spots = sheet()
    m_ = measure(h_, spots)
    print(f"volume of paint on the sheet: {m_['volume_%']:+.4f} %; the dry lower layer intact: {'yes' if m_['bottom_intact'] else 'NO'}")
    for mm, n_, Lo, Ln, Ld, roller, resp_ in m_['straight']:
        print(f'tip {mm} mm, pressure {n_}: L along the axis {Lo:.1f} (the lower layer {Ln:.1f}, the dark one before {Ld:.1f}); the rollers — the layer at the sides ×{roller:.2f}')
        print('   ', resp_)
    if dest:
        os.makedirs(dest, exist_ok=True)
        k = int(spots['k'])
        h_.view((0, 0, 75 * k, 75 * k), 1, path=os.path.join(dest, 'handle_1x1.png'))
        h_.view((12 * k, 14 * k, 30 * k, 32 * k), 4, path=os.path.join(dest, 'handle_1mm_x4.png'))
        h_.view((12 * k, 45 * k, 30 * k, 63 * k), 4, path=os.path.join(dest, 'handle_3mm_x4.png'))
        h_.view((46 * k, 13 * k, 64 * k, 31 * k), 4, path=os.path.join(dest, 'handle_arcs_x4.png'))
        h_.view((46 * k, 45 * k, 64 * k, 63 * k), 4, path=os.path.join(dest, 'handle_arcs3_x4.png'))
