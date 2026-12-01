"""The palette knife: five probes of the knife on a clean canvas. A sheet of tool probes, not a piece of a picture.

    python3 examples/knife.py [folder]        # from the "engine" folder; writes knife.png and prints the measures

The canvas is 8 px/mm, the knife 5.5 mm (44 px). The probes from left to right:
1. `plane` — the knife with paint on bare ground: a smooth band, rollers at the sides, a clump where the knife was torn
   off;
2. `smear` — the knife without paint (`load=0`, colour `None`) across two wet impasto passes, pressure 0.8: the wet is
   cut down to a thin film and drawn out along the pass, the paint in the layer is the same;
3. `along_dry` — the same passes dried, the knife with paint across them: pressure 0.3 sets the paint down on the tops,
   0.95 leaves it in the hollows;
4. `cut` — the knife without paint at pressure 1 over thick wet: the layer is taken down to the trace, the paint has
   gone onto the knife (`o.onto_knife`);
5. `rib` — `touch=0`: with paint a roller-line, without paint on the wet a groove with rollers.
Importing lays nothing down: `from examples.knife import plane, smear, along_dry, cut, rib` (from "engine")."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # the "engine" folder

import numpy as np

from brush import Canvas, Brush, gesture

PRESETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'presets')
GROUND = (150, 141, 126)
RED, BLUE, LIGHT, OCHRE = (200, 60, 40), (40, 70, 160), (240, 235, 220), (210, 190, 150)


def _knife(**fields):
    return Brush.from_file(os.path.join(PRESETS, 'palette_knife.json'), **fields)


def _canvas(sh_=400, in_=200, px=8.0):
    h_ = Canvas(sh_, in_, ground=GROUND, px_on_mm=px)
    h_.measure = False
    return h_


def _dva_hoda(h_, dry=False):
    """Two impasto passes with a bristle brush — what the knife smears or what it runs over."""
    k_ = Brush.from_file(os.path.join(PRESETS, 'flat.json'), width=40)
    for j, (y, c_) in enumerate(((60, RED), (140, BLUE))):
        h_.stroke(gesture([[30, y], [370, y + 3]], 40, 'stop', seed=30 + j, pressure=0.7), c_, k_, load=0.9)
        k_.wipe()
    if dry:
        h_.dry(1.0)


def plane(load=0.6, pressure=0.7, px=8.0):
    """The knife with paint on bare ground. Returns the canvas."""
    k = px / 8.0
    h_ = _canvas(int(400 * k), int(120 * k), px)
    h_.stroke(gesture([[40 * k, 60 * k], [360 * k, 60 * k]], 44 * k, 'lift', seed=10, pressure=pressure), OCHRE, _knife(width=44 * k), load=load)
    return h_


def smear(pressure=0.8):
    """The knife without paint across two wet impasto passes. Returns the canvas and the thickness of the layer before the knife."""
    h_ = _canvas()
    _dva_hoda(h_)
    until = np.array(h_.layers['base'].thickness[0:200, 0:400], np.float64)
    h_.stroke(gesture([[200, 20], [205, 185]], 44, 'lift', seed=40, pressure=pressure), None, _knife(), load=0)
    return h_, until


def along_dry(pressure=0.5, load=0.3):
    """The knife with paint across two dried impasto passes. Returns the canvas and the thickness of the layer before the knife."""
    h_ = _canvas()
    _dva_hoda(h_, dry=True)
    until = np.array(h_.layers['base'].thickness[0:200, 0:400], np.float64)
    h_.stroke(gesture([[200, 20], [205, 185]], 44, 'stop', seed=40, pressure=pressure), LIGHT, _knife(), load=load)
    return h_, until


def cut(pressure=1.0):
    """The knife without paint at full pressure over a thick wet layer. Returns the canvas, the thickness before, and the response of the knife."""
    h_ = _canvas()
    h_.stroke(gesture([[30, 100], [370, 103]], 120, 'stop', seed=50, pressure=0.8), RED,
            Brush.from_file(os.path.join(PRESETS, 'flat.json'), width=60), load=1.0)
    until = np.array(h_.layers['base'].thickness[0:200, 0:400], np.float64)
    h_.measure = True
    resp_ = h_.stroke(gesture([[120, 30], [280, 170]], 44, 'stop', seed=60, pressure=pressure), None, _knife(), load=0)
    return h_, until, resp_


def rib():
    """The rib of the knife (`touch=0`): with paint on ground and on the wet, without paint on the wet. Returns the canvas and the thickness before the knife."""
    h_ = _canvas()
    h_.stroke(gesture([[30, 100], [370, 103]], 120, 'stop', seed=50, pressure=0.8), RED,
            Brush.from_file(os.path.join(PRESETS, 'flat.json'), width=60), load=1.0)
    until = np.array(h_.layers['base'].thickness[0:200, 0:400], np.float64)
    h_.stroke(gesture([[120, 20], [120, 180]], 44, 'stop', seed=41, pressure=0.6), LIGHT, _knife(), load=0.6, touch=0)
    h_.stroke(gesture([[280, 40], [280, 160]], 44, 'stop', seed=42, pressure=0.8), None, _knife(), load=0, touch=0)
    return h_, until


def _frame(h_):
    k_ = h_.picture(surface='semi_matte')
    return (np.clip(np.where(k_ <= 0.0031308, k_ * 12.92, 1.055 * np.power(np.maximum(k_, 1e-9), 1 / 2.4) - 0.055), 0, 1) * 255 + 0.5).astype(np.uint8)


if __name__ == '__main__':
    from PIL import Image
    dest = sys.argv[1] if len(sys.argv) > 1 else '.'
    frames = []
    h_ = plane()
    h = np.asarray(h_.layers['base'].thickness)
    print(f'plane: the film {np.median(h[40:80, 100:300]):.2f}, the roller at the side {h[30:50, 150].max():.2f}, the clump at the tearing {h[60, 300:390].max():.2f}')
    frames.append(np.pad(_frame(h_), ((40, 40), (0, 0), (0, 0)), constant_values=255))
    h_, until = smear()
    h = np.asarray(h_.layers['base'].thickness)
    print(f'smear: the volume {until.sum():.0f} → {h.sum():.0f}; under the knife on the pass {until[60, 190:215].mean():.2f} → {h[60, 190:215].mean():.2f}; in the slit between the passes {h[100, 190:215].mean():.2f}')
    frames.append(_frame(h_))
    for pressure in (0.3, 0.95):
        h_, until = along_dry(pressure)
        h = np.asarray(h_.layers['base'].thickness)
        print(f'onto dry, pressure {pressure}: covered with new paint on the pass {float(((h - until)[45:75, 185:220] > 0.05).mean()):.2f}; the smallest gain {float((h - until).min()):.3f}')
        frames.append(_frame(h_))
    h_, until, resp_ = cut()
    print(f'cut: the volume {until.sum():.0f} → {np.asarray(h_.layers["base"].thickness).sum():.0f}; {resp_}')
    frames.append(_frame(h_))
    h_, until = rib()
    frames.append(_frame(h_))
    Image.fromarray(np.concatenate([np.pad(k, ((0, 0), (0, 6), (0, 0)), constant_values=255) for k in frames], 1)).save(os.path.join(dest, 'knife.png'))
