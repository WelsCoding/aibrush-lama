"""Retouching dried paint: `press` and `soften` on a clean canvas (M-3). A sheet of tool probes, not a piece of a picture.

    python3 examples/fix.py [folder]      # from the "engine" folder; writes fix.png and prints the measures

The canvas is 8 px/mm. Two probes:
1. `cut_ridge` — an impasto stroke is dried; a palette knife flat across it, pressure 1, two passes (`c.press`): the
   ridges under the knife are cut down to the body of the stroke — an even platform with a knife edge, the colour the
   same, what was cut going onto the knife;
2. `soften_border` — two colours side by side are dried: smudging does not take them; `c.soften(1.0, region=…)` — and
   the same smudging with a wiped soft brush knits the border together as if it were wet.
Importing lays nothing down: `from examples.fix import cut_ridge, soften_border` (from "engine")."""
import os
import sys
import warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # the "engine" folder

import numpy as np

from brush import Canvas, Brush, gesture

PRESETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'presets')
GROUND = (150, 141, 126)


def _brush(name, **fields):
    return Brush.from_file(os.path.join(PRESETS, name + '.json'), **fields)


def _canvas():
    h_ = Canvas(400, 200, ground=GROUND, px_on_mm=8.0)
    h_.measure = False
    return h_


def cut_ridge(stroke_count=2, depth=None):
    """Returns (canvas, ridges before, ridges after, [the `Pressed` responses]); ridges are p99 − median of the relief under the knife, h."""
    h_ = _canvas()
    h_.stroke(gesture([[30, 100], [370, 103]], 120, 'stop', seed=50, pressure=0.8), (200, 60, 40), _brush('flat', width=60), load=1.0)
    h_.dry(1.0)
    ridges = lambda: float(np.percentile(h_.relief(70, 130, 180, 220), 99) - np.median(h_.relief(70, 130, 180, 220)))   # noqa: E731
    until = ridges()
    knife = _brush('palette_knife')
    responses = [h_.press(gesture([[200, 30], [205, 170]], 44, 'lift', seed=60 + k, pressure=1.0), knife, depth=depth) for k in range(stroke_count)]
    return h_, until, ridges(), responses


def soften_border(soften=True):
    """Returns (canvas, the largest step of tone per px across the border as a share of the drop): dry ≈ 0.8, softened ≈ 0.2."""
    h_ = _canvas()
    k_ = _brush('flat', width=60)
    h_.stroke(gesture([[30, 70], [370, 70]], 60, 'stop', seed=5, pressure=0.8), (40, 70, 160), k_, load='normal')
    k_.wipe()
    h_.stroke(gesture([[30, 128], [370, 128]], 60, 'stop', seed=6, pressure=0.8), (220, 190, 60), k_, load='normal')
    h_.dry(1.0)
    if soften:
        h_.soften(1.0, region=(100, 60, 300, 140))
    m_ = _brush('soft', width=40)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')                      # smudging onto dry is empty — `Emptystroke`
        for i, x in enumerate(range(120, 290, 14)):
            h_.stroke(gesture([[x, 75 if i % 2 else 125], [x + 6, 125 if i % 2 else 75]], 40, 'lift', seed=20 + i, pressure=0.6), None, m_, load=0)
    L = np.asarray(h_.picture(light=False), float)[80:120, 150:250].mean(axis=(1, 2))
    return h_, float(np.abs(np.diff(L)).max() / abs(L[-1] - L[0]))


if __name__ == '__main__':
    folder = sys.argv[1] if len(sys.argv) > 1 else '.'
    h_, until, after, responses = cut_ridge()
    print(f'press: the ridges under the knife {until:.2f} → {after:.2f} h')
    for resp_ in responses:
        print('  ', resp_)
    h_.png(os.path.join(folder, 'fix.png'))
    for word, wet in (('dry', False), ('soaked', True)):
        print(f'border {word}: the step of tone {soften_border(wet)[1]:.2f} of the drop per px')
