"""An example of using the Brush engine from Python: python3 examples/usage.py [folder for the sheet].
The same through a journal: python -m brush.replay examples/usage.jsonl --out sheet.png (from the "engine" folder).
The description is in README_USAGE.md."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # the "engine" folder that holds the "brush" package

import numpy as np
from brush import Canvas, Brush, Paint, gesture, path_with_pressure, pressure_along

h_ = Canvas(400, 240, ground=(150, 141, 126), px_on_mm=8.0)
rng = np.random.default_rng(1)

# 1. underpainting: a wide flat bristle brush, three overlapping passes, layer "low_side"
flat = Brush.from_file('presets/flat.json', width=48)
for k in range(6):
    y = 24 + 40 * k
    points = gesture([[10, y], [200, y + 4], [390, y]], 48, 'stop', rng, pressure=0.7)
    h_.stroke(points, (70, 92, 84), flat, layer='low_side', seed=10 + k, load='normal')
    flat.wipe()

# 2. a two-paint dab onto the wet, impasto
strike = Brush.from_file('presets/flat.json', width=32)
points = gesture([[60, 70], [150, 60], [230, 80]], 32, 'lift_off', rng, pressure=0.6)
straight = h_.stroke(points, [((232, 226, 205), 0.3), ((188, 132, 52), 0.7)], strike, layer='low_side', seed=21,
               layout='bands', load='impasto_paint')

# 3. dry it and glaze into a layer of its own
h_.dry(1.0)
soft = Brush.from_file('presets/soft.json', width_mm=6)
points = path_with_pressure([[40, 170], [200, 180], [360, 165]], 48, rng, pressure=0.5)
h_.stroke(points, Paint((70, 34, 22), 'glazing'), soft, layer='glaze', seed=31, load='wipe_down')

# 4. a thin line with a pointed brush, the pressure falls towards the end
narrow_band = Brush.from_file('presets/flat_narrow.json', width=6)
points = pressure_along(gesture([[250, 40], [300, 90], [370, 110]], 6, 'lift', rng, pressure=0.8), [[0, 1], [1, 0.4]])
h_.stroke(points, (30, 28, 26), narrow_band, layer='top', seed=41)

dest = sys.argv[1] if len(sys.argv) > 1 else '.'
h_.png(os.path.join(dest, 'sheet.png'), light=True)          # a 16-bit PNG, sRGB
h_.save(os.path.join(dest, 'sheet.npz'))               # the state of the canvas: layers, wetness, thickness
picture = h_.picture(light=False)     # numpy (H, W, 3), linear light 0..1
print('the rectangle the dab was written into:', straight, '· layers bottom to top:', list(h_.layers))
