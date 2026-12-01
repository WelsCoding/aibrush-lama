"""Retroactive editing (K-3, A-7) on a clean canvas: 30 strokes on the bottom, 60 on top of them, the bottom of one spot
0.02 warmer — `c.edit` rebuilds only what lies above that spot and next to it. A sheet of tool probes, not a piece of a
picture.

    python3 examples/retroactive.py [folder]      # from the "engine" folder; writes retro_before_after.png and prints
                                                  # the answer of the edit

Importing lays nothing down: `from examples.retroactive import low_and_top, warmer_spot` (from "engine")."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # the "engine" folder

from brush import Canvas, Brush, gesture

PRESETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'presets')
SPOT = (0, 0, 100, 80)           # px: a cell of the upper left — its bottom will turn warmer


def low_and_top(journal, cores=None):
    """A 600×400 canvas, 8 px/mm, with a journal: the bottom — 30 passes of a flat 40 px brush, one per 100×80 cell (6 × 5),
    drying, the top — 60 passes of a flat 24 px brush onto the wet upper layer, two per cell. Returns (canvas, the brush
    of the bottom, the brush of the top)."""
    h_ = Canvas(600, 400, ground=(166, 146, 129), px_on_mm=8.0, journal=journal, cores=cores)
    low_side = Brush.from_file(os.path.join(PRESETS, 'flat.json'), width=40)
    top = Brush.from_file(os.path.join(PRESETS, 'flat.json'), width=24)
    cells = [(100 * i, 80 * j) for j in range(5) for i in range(6)]
    for k, (x, y) in enumerate(cells):
        low_side.wipe()
        h_.stroke(gesture([[x + 22, y + 40], [x + 78, y + 42]], 40, 'stop', seed=k, pressure=0.7), (120 + 2 * k, 140, 170),
                low_side, layer='low_side')
    h_.dry(0.3)
    for k, (x, y) in enumerate(cells * 2):
        top.wipe()
        dy = 30 if k < 30 else 50
        h_.stroke(gesture([[x + 35, y + dy], [x + 65, y + dy + 2]], 24, 'stop', seed=100 + k, pressure=0.7),
                (200, 180 - k, 150), top, layer='top')
    return h_, low_side, top


def warmer_spot(h_, path=None):
    """The bottom of the spot `SPOT` 0.02 warmer (b OKLab): one command, and the canvas after it is already rebuilt."""
    return h_.fix(layer='low_side', region=SPOT, warmer=0.02, path=path)


if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else '.'
    os.makedirs(dest, exist_ok=True)
    h_, *_ = low_and_top(os.path.join(dest, 'retroactive.jsonl'))
    resp_ = warmer_spot(h_, path=os.path.join(dest, 'retro_before_after.png'))
    print(resp_)
    h_.close()
