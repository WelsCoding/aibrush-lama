"""The edge of a flat brush (D-7): the tuft has a thickness — on the edge the track is a solid band 1–2 mm wide. A sheet of
brush trials, not a piece of a picture.

    python3 examples/rib.py [folder]   # from the "engine" folder: a 1:1 sheet and crops ×4, the numbers to the window

A canvas of 75×50 mm (600×400 px at 8 px/mm; at other px/mm — the same mm). `flat` 5 mm:

1. three passes on the edge (`touch=0`) with a pressure of 0.3 / 0.6 / 0.9 — a band 1.1–1.6 mm without slits, wider with the pressure;
2. the same brush flat, the same pass — 5 mm: one brush lays both a plane and a line;
3. a pass with the brush turned in the fingers (`angles_along(points, rotation=…)`, 0 → 90°): flat — and it goes over into the edge;
4. an entry with the pressure: its own points, a pressure of 0.15 → 0.6 over the first 40 % of the pass, without `pressure_along` — the track begins narrow and
   opens up after the pressure;
5. jabs of a flat one of 0.5–1.5 mm (4–12 px) — a print the size of the brush, flat and on the edge the same;
6. the former edge — a brush without thickness (`tuft_mm=0`): the track follows the pressure from a thread to the whole width, with `pressure_along`
   and `pressure_hand=True` — a wedge.

`measure(h)` — the widths of the bands in mm and the slits, the prints of the jabs in shares of the brush, the entry in shares of the width of the body.
The import lays nothing: `from examples.rib import sheet, measure` (from the "engine" folder)."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # the "engine" folder

import numpy as np

from brush import Canvas, Brush, gesture, pressure_along, jab
from brush.replay import angles_along

PRESETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'presets')
GROUND = (200, 190, 170)
PAINT = (60, 50, 70)
PRESSURES = (0.3, 0.6, 0.9)
JABS_MM = (0.5, 0.75, 1.0, 1.5)      # 4, 6, 8, 12 px at 8 px/mm


def _flat(width_mm, **replacements):
    return Brush.from_file(os.path.join(PRESETS, 'flat.json'), width_mm=width_mm, **replacements)


def sheet(seed=0, px_on_mm=8.0):
    """A sheet of trials. The answer: (the canvas, the places) — the places of the trials in px of the canvas, for `measure`."""
    k = px_on_mm                                               # px per mm
    h_ = Canvas(int(75 * k), int(50 * k), ground=GROUND, px_on_mm=px_on_mm)
    W = 5.0 * k
    spots = {'k': k, 'rib': [], 'jabs': []}
    # 1. the edge: a touch of 0, three pressures
    for i, n_ in enumerate(PRESSURES):
        y = (4 + 4 * i) * k
        h_.stroke(gesture([[5 * k, y], [45 * k, y]], W, 'lift', seed=seed + i, pressure=n_), PAINT, _flat(5.0, touch=0), load=0.5)
        spots['rib'].append((y, 14 * k, 32 * k))             # the axis, the body of the pass from x to x
    # 2. the same brush flat
    y = 19 * k
    h_.stroke(gesture([[5 * k, y], [45 * k, y]], W, 'lift', seed=seed + 5, pressure=0.6), PAINT, _flat(5.0), load=0.5)
    spots['flat'] = (y, 14 * k, 32 * k)
    # 3. the brush turned in the fingers: flat -> on the edge
    y = 27 * k
    h_.stroke(angles_along(gesture([[5 * k, y], [45 * k, y]], W, 'lift', seed=seed + 6, pressure=0.6), rotation=[[0, 0], [0.25, 0], [0.7, 90]]),
            PAINT, _flat(5.0), load=0.5)
    spots['rotation'] = (y, 5 * k, 45 * k)
    # 4. an entry with the pressure: its own points, without pressure_along
    y = 35 * k
    s = np.linspace(0.0, 1.0, max(int(40 * k / 3), 40))
    p = np.where(s < 0.4, 0.15 + 0.45 * s / 0.4, 0.6) * np.clip((1.0 - s) / 0.15, 0.0, 1.0)
    h_.stroke(np.column_stack([(5 + 40 * s) * k, np.full(len(s), y), p]), PAINT, _flat(5.0), load=0.5, seed=seed + 7)
    spots['entry'] = (y, 5 * k, 45 * k)
    # 5. jabs of 0.5–1.5 mm: flat (the upper row) and on the edge (the lower one)
    for r, touch_map in enumerate((1, 0)):
        for j, mm in enumerate(JABS_MM):
            x, y = (52 + 6 * j) * k, (5 + 5 * r) * k
            h_.stroke(jab(x, y, pressure=0.85, angle=0), PAINT, _flat(mm, touch=touch_map), load=0.5, seed=seed + 20 + j)
            spots['jabs'].append((x, y, mm, touch_map))
    # 6. the former edge: a brush without the thickness of the tuft — a wedge by the pressure of the hand
    y = 44 * k
    h_.stroke(pressure_along(gesture([[5 * k, y], [45 * k, y]], W, 'lift', seed=seed + 8, pressure=0.9), [[0, 1], [0.45, 0.9], [1, 0.3]]),
            PAINT, _flat(5.0, touch=0, tuft_mm=0), load=0.5, pressure_hand=True)
    spots['wedge'] = (y, 5 * k, 45 * k)
    return h_, spots


def _coverage(h_):
    return np.asarray(next(iter(h_.layers.values())).coverage) > 0.5


def _band(A, y, x0, x1, half_width):
    """The width of the track by columns (px) and the largest slit inside the track (px) over a piece of the pass."""
    body = A[int(y - half_width):int(y + half_width) + 1, int(x0):int(x1)]
    wid, slit = body.sum(axis=0), 0
    for c in range(body.shape[1]):
        exists = np.nonzero(body[:, c])[0]
        if len(exists):
            slit = max(slit, int(exists[-1] - exists[0] + 1 - len(exists)))
    return wid, slit


def measure(h_, spots):
    """The numbers of the sheet: 'rib_mm' — the median width of the band on the edge over the three pressures, 'slit' — the largest slit in them, px,
    'empty' — the share of the columns of the body without a track; 'flat_mm'; 'rotation_mm' — the width at the beginning and at the end of the pass with the turn;
    'entry' — the width 1 mm from the beginning of the track in shares of the width of the body; 'jabs' — [(mm of the brush, the touch, across, along
    in shares of the brush)]; 'wedge_mm' — the width of the wedge of the former edge at a quarter of the pass and at the end."""
    k, A = spots['k'], _coverage(h_)
    response = {'rib_mm': [], 'slit': 0, 'empty': 0.0}
    for y, x0, x1 in spots['rib']:
        wid, slit = _band(A, y, x0, x1, 1.9 * k)
        response['rib_mm'].append(float(np.median(wid)) / k)
        response['slit'] = max(response['slit'], slit)
        response['empty'] = max(response['empty'], float((wid == 0).mean()))
    y, x0, x1 = spots['flat']
    response['flat_mm'] = float(np.median(_band(A, y, x0, x1, 3.9 * k)[0])) / k
    y, x0, x1 = spots['rotation']
    wid = _band(A, y, x0, x1, 3.9 * k)[0]
    response['rotation_mm'] = (float(np.median(wid[int(4 * k):int(8 * k)])) / k, float(np.median(wid[int(30 * k):int(34 * k)])) / k)
    y, x0, x1 = spots['entry']
    wid = _band(A, y, x0, x1, 3.9 * k)[0]
    start_val = int(np.nonzero(wid > 0)[0][0])
    response['entry'] = float(wid[start_val + int(k)]) / max(float(np.median(wid[int(22 * k):int(30 * k)])), 1.0)
    response['jabs'] = []
    for x, y, mm, touch_map in spots['jabs']:
        blot = A[int(y - 2.4 * k):int(y + 2.4 * k), int(x - 2.4 * k):int(x + 2.4 * k)]
        ys, xs = np.nonzero(blot)
        W = mm * k
        response['jabs'].append((mm, touch_map, (ys.max() - ys.min() + 1) / W if len(ys) else 0.0, (xs.max() - xs.min() + 1) / W if len(xs) else 0.0))
    y, x0, x1 = spots['wedge']
    wid = _band(A, y, x0, x1, 3.9 * k)[0]
    response['wedge_mm'] = (float(np.median(wid[int(8 * k):int(12 * k)])) / k, float(np.median(wid[int(30 * k):int(33 * k)])) / k)
    return response


if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else None
    h_, spots = sheet()
    m_ = measure(h_, spots)
    print('the edge, a pressure of 0.3 / 0.6 / 0.9: ' + ' / '.join(f'{v:.2f}' for v in m_['rib_mm']) + f" mm; the slit {m_['slit']} px; flat {m_['flat_mm']:.2f} mm")
    print(f"a turn of 0 → 90°: {m_['rotation_mm'][0]:.2f} → {m_['rotation_mm'][1]:.2f} mm; an entry with the pressure: {m_['entry']:.2f} of the width of the body")
    print('jabs (mm of the brush, the touch: across × along, in the widths of the brush): ' + '; '.join(f'{mm} mm, {touch_map}: {a:.2f} × {b:.2f}' for mm, touch_map, a, b in m_['jabs']))
    print(f"the former edge (tuft_mm=0), the wedge: {m_['wedge_mm'][0]:.2f} → {m_['wedge_mm'][1]:.2f} mm")
    if dest:
        os.makedirs(dest, exist_ok=True)
        k = int(spots['k'])
        h_.view((0, 0, 75 * k, 50 * k), 1, path=os.path.join(dest, 'rib_1x1.png'))
        h_.view((3 * k, 1 * k, 22 * k, 15 * k), 4, path=os.path.join(dest, 'rib_x4.png'))
        h_.view((49 * k, 1 * k, 74 * k, 14 * k), 4, path=os.path.join(dest, 'jabs_x4.png'))
        h_.view((3 * k, 30 * k, 22 * k, 48 * k), 4, path=os.path.join(dest, 'entry_wedge_x4.png'))
