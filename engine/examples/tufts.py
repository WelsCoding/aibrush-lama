"""A fan and a ragged brush (K-14b): a pass lays not a band but a tuft of lines. A sheet of brush trials, not a piece of a picture.

    python3 examples/tufts.py [folder]   # from the "engine" folder: a 1:1 sheet and crops ×4, the numbers to the window

A canvas of 100×50 mm (800×400 px at 8 px/mm). The left half — dry ground, the right one — a wet layer of ochre. The upper row —
`fan`, the lower one — `ragged`. In every quarter: five jabs (a pressure of 0.4–0.9) and ten identically set
stretches (the same length, tilt, pressure and brush — only the place and the seed differ).

- at the fan brush the pile stands in rare tufts in one row, the tips — in an arc (`slits`, `in_tuft`, `fan`): a stretch — lines
  of different length and thickness, a light hand — only the middle of the fan; a jab — an arc of dashes;
- at the ragged one the pile sticks out in clots of different length and stiffness: a stretch — bands with slits, a jab — spots of clots with the bare ground between them;
- over the wet the lines take the laid paint: the colour of each — its own;
- neighbouring passes with the same call and different seeds — different layouts of the tufts, and not a shift of one picture.

`series(name)` — 30 identically set passes with the brush of a preset over a clean canvas and the mirror of sameness of this series
(`Canvas.sameness`): at a brush of tufts the length, the width and the pressure are counted by the lines of the tufts (in the journal — "lines").
The import lays nothing: `from examples.tufts import sheet, series` (from the "engine" folder)."""
import os
import sys
import tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # the "engine" folder

from brush import Canvas, Brush, gesture, jab

PRESETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'presets')
GROUND = (214, 204, 184)
OCHRE, GREEN = (196, 150, 70), (40, 62, 30)
BRUSHES = ('fan', 'ragged')
PRESSURES = (0.4, 0.55, 0.7, 0.8, 0.9)


def _brush(name, **fields):
    return Brush.from_file(os.path.join(PRESETS, name + '.json'), **fields)


def sheet(journal=None):
    """A sheet of trials. The answer: (the canvas, the places) — in `places` by brush and half ('dry_', 'wet_') the answers of the jabs and the stretches."""
    h_ = Canvas(800, 400, ground=GROUND, px_on_mm=8.0, journal=journal)
    pl = _brush('flat', width_mm=7.5)
    for i in range(8):                                          # the wet layer on the right: the rows overlapping
        y = 28.0 + 50.0 * i
        h_.stroke(gesture([[395, y + 4], [810, y - 3]], 60, 'stop', seed=500 + i, pressure=0.7), OCHRE, pl.with_(), layer='low_side', seed=500 + i, load=0.45)
    spots = {}
    for r, name in enumerate(BRUSHES):
        k_ = _brush(name)
        for h, half in enumerate(('dry', 'wet_data')):
            x0, y0 = 400 * h, 200 * r
            jabs, stretch = [], []
            for j in range(5):
                x = x0 + 40 + 80 * j
                seed = 1000 * r + 100 * h + j
                jabs.append(h_.stroke(jab(x, y0 + 28, PRESSURES[j], angle=-90), GREEN, k_.with_(), layer='top', seed=seed))
                for q in range(2):
                    y = y0 + 122 + 72 * q
                    seed = 1000 * r + 100 * h + 10 + 5 * q + j
                    stretch.append(h_.stroke(gesture([[x - 4, y], [x + 4, y - 56]], k_.width, 'lift', seed=seed, pressure=0.7), GREEN, k_.with_(), layer='top', seed=seed))
            spots[name, half] = {'jabs': jabs, 'stretch': stretch}
    return h_, spots


def series(name, n=30, pressure=0.7, folder=None):
    """n identically set stretches with the brush of a preset over a clean canvas (only the place and the seed differ) and the mirror of this series.
    The answer: (the canvas, `Sameness`)."""
    folder = folder or tempfile.mkdtemp(prefix='tufts_')
    os.makedirs(folder, exist_ok=True)
    h_ = Canvas(800, 400, ground=GROUND, px_on_mm=8.0, journal=os.path.join(folder, f'series_{name}.jsonl'))
    k_ = _brush(name)
    for i in range(n):
        x, y = 44 + 79 * (i % 10), 110 + 125 * (i // 10)
        h_.stroke(gesture([[x - 5, y], [x + 5, y - 70]], k_.width, 'lift', seed=i, pressure=pressure), GREEN, k_.with_(), layer='top', seed=i)
    return h_, h_.sameness()


if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else None
    h_, spots = sheet()
    for (name, half), m_ in spots.items():
        print(f'{name}, {half}: jabs with a track {sum(resp_ is not None for resp_ in m_["jabs"])} of 5, stretches {sum(resp_ is not None for resp_ in m_["stretch"])} of 10')
    series_all = {}
    for name in ('flat_narrow',) + BRUSHES:
        series_all[name] = series(name, folder=dest)
        resp_ = series_all[name][1]
        print(f'a series of 30 identical passes, {name}: the mirror {resp_.score:.3f}; the narrowness {resp_.summary["narrowness"]}; the lines {resp_.summary["lines"]}')
    if dest:
        os.makedirs(dest, exist_ok=True)
        h_.view((0, 0, 800, 400), 1, path=os.path.join(dest, 'tufts_1x1.png'))
        for name, (x0, y0) in (('fan_dry', (0, 0)), ('fan_wet', (400, 0)), ('ragged_dry', (0, 200)), ('ragged_wet', (400, 200))):
            h_.view((x0, y0, x0 + 200, y0 + 200), 4, path=os.path.join(dest, f'tufts_{name}_x4.png'))
            h_.view((x0 + 200, y0, x0 + 400, y0 + 200), 4, path=os.path.join(dest, f'tufts_{name}_x4b_.png'))
        for name, (hs, _) in series_all.items():
            hs.view((0, 0, 800, 400), 1, path=os.path.join(dest, f'series_{name}_1k_1.png'))
            hs.view((0, 20, 240, 200), 4, path=os.path.join(dest, f'series_{name}_x4.png'))
