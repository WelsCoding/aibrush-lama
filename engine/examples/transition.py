"""A smooth transition of tone on the wet (U-1): two wet patches of one layer and smudging the seam with a wiped soft
brush. A sheet of brush probes, not a piece of a picture. The measure is `c.transition(…)`: the width of the 10–90 %
fall-off and the largest step of L over 8 px.

    python3 examples/transition.py [folder] [--before]   # from the "engine" folder; --before is the old recipe
                                                        # (short strokes one way)

A 1200×400 canvas. The patches — `flat` 90, load 0.6, rows every 55 px: L 75 on the left, L 90 on the right (C 0.03,
h 250), the seam at x = 600 overlapping by 30 px; the right one is laid right to left, towards the seam, ending the
stroke on the wet left one. The smudging — `soft` 90, `load=0`, no colour (the brush is wiped: it has no paint of its
own, the tuft is flooded with what lies there and carries it), pressure 0.35, `'lift'`, rows every 24 px, six passes
with a 5 px shift; a stroke of 200–500 px, the middle of the stroke within ± 80 px of the seam, each next one the other
way, `b.wipe()` before each. Measure of 18.11, with the seed of the example: a transition of ~240 px, a step of ~1.6 L;
the old recipe (a 120 px stroke one way, `'stop_'`, 4 passes every 12 px) — ~10 px, a step of ~12 L.
Importing lays nothing down: `from examples.transition import blots, blend` (from "engine")."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # the "engine" folder

import numpy as np

from brush import Canvas, Brush, gesture, color

PRESETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'presets')
GROUND = (150, 141, 126)
DARK, LIGHT = color(75, 0.03, 250), color(90, 0.03, 250)
SH_, V_, SEAM = 1200, 400, 600


def blots(h_, layer='sky'):
    """Two wet patches of a flat 90 brush in one layer, the seam at x = SEAM overlapping."""
    k_ = Brush.from_file(os.path.join(PRESETS, 'flat.json'), width=90)
    for i, y in enumerate(range(-10, V_ + 60, 55)):
        for j, (a, b, c_) in enumerate(((-80, SEAM + 30, DARK), (SH_ + 80, SEAM - 30, LIGHT))):
            h_.stroke(gesture([[a, y], [(a + b) / 2, y + 2], [b, y]], 90, 'stop', seed=100 + 10 * i + j, pressure=0.65),
                    c_, k_, layer=layer, seed=100 + 10 * i + j, load=0.6)
            k_.wipe()


def blend(h_, layer='sky', width=90, pressure=0.35, lengths=(200, 500), spread=80, passes=6, step=24,
                end='lift', there_here=True, seed=7000):
    """Smudging the seam at x = SEAM with a wiped soft brush: strokes across the seam, of different lengths and places, back
    and forth. Returns the number of strokes."""
    k_ = Brush.from_file(os.path.join(PRESETS, 'soft.json'), width=width)
    r = np.random.default_rng(seed)                       # the places of the strokes come from the seed of the example; each stroke has its own seed
    n = 0
    for p in range(passes):
        for y in np.arange(-20 + (p * 5) % step, V_ + 20, step):
            k_.wipe()
            d_, c = r.uniform(*lengths), SEAM + r.uniform(-spread, spread)
            a, b = c - d_ / 2, c + d_ / 2
            if there_here and n % 2:
                a, b = b, a
            yy = y + r.uniform(-3, 3)
            h_.stroke(gesture([[a, yy], [b, yy + r.uniform(-4, 4)]], width, end, seed=seed + n, pressure=pressure),
                    None, k_, layer=layer, seed=seed + n, load=0)          # no colour: the brush is wiped
            n += 1
    return n


PREVIOUS = dict(width=48, pressure=0.45, lengths=(120, 120), spread=0, passes=4, step=12, end='stop', there_here=False)


def sheet(previous=False, cores=None, journal=None):
    """A canvas with the patches and the smudging. Returns (canvas, the measure of the seam before the smudging, the measure after)."""
    h_ = Canvas(SH_, V_, ground=GROUND, px_on_mm=8.0, cores=cores, journal=journal)
    blots(h_)
    region = (SEAM - 400, 100, SEAM + 400, 300)          # 200 px along the height — the mean across
    until = h_.transition(region)
    blend(h_, **(PREVIOUS if previous else {}))
    return h_, until, h_.transition(region)


if __name__ == '__main__':
    dest = next((a for a in sys.argv[1:] if not a.startswith('--')), '.')
    os.makedirs(dest, exist_ok=True)
    h_, until, after = sheet('--until' in sys.argv, journal=os.path.join(dest, 'transition.jsonl'))
    for name, m_ in (('blots', until), ('smudge', after)):
        print(f"{name}: L {m_['L_from']} → {m_['L_to']}, the 10–90 % transition {m_['width']} px ({m_['from_10']}–{m_['to_90']}), "
              f"a step of {m_['grade']} L at x {m_['where']}")
    h_.view((SEAM - 300, 0, SEAM + 300, V_), path=os.path.join(dest, 'transition.png'))
