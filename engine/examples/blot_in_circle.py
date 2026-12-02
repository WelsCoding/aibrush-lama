"""A blot with a falloff by the circle (5a): a white disc over the wet sky and a blending with a wiped soft brush crosswise —
passes by the radius and arcs by the circle. A sheet of brush trials, not a piece of a picture. The measure — `measure_circle(h, center)`: the profile L(r)
(the median by sectors of 5°), the falloff of 10–90 %, the largest step over 8 px, σ of L by the angle on the circle of the middle of the falloff.

    python3 examples/blot_in_circle.py [folder] [--technique radius|circle|cross] [--scale 0.5]   # from the "engine" folder

A canvas of 1200×1200, 8 px/mm. The sky — `flat` 90, `spread_tone=0.3`, a load of 0.6, the rows every 45 px (every 55 —
slits of the ground, σ by the angle of the sky itself ~4 L). The disc — `soft` 48, white lead (250, 250, 248) with a load of 0.5, chords every
24 px, r 150, over the wet sky. The blending — `soft` 90, `load=0`, without colour, a pressure of 0.35, `'lift'`,
`b.wipe()` before every pass:
  (1) 240 passes by the radius from r ~40 to ~560 (a spread of the ends of ±30 and ±40 px), the angles every 1.5°, every next one — back;
  (2) arcs of a quarter circle by the circles r 80…520 every 24 px, overlapping by a quarter of an arc, every other one — back;
  (3) the same (1) and (2) a second go with their own seeds (the angles and the circles shifted);
  (4) arcs of a half circle by the circles r 100…500 and 115…515 every 30 px.
Without (4) the falloff is the same, and σ by the angle ~2.3 L: short arcs do not spread the tone by the circle. By the radius only — the rays
(σ by the angle ~6 L, the fine ones by the angle — 5.9), by the circle only — there is no falloff (~30 px), the angles and the arcs at random — the blot
in petals (σ ~12 L). The measure of 18.11 (Engine 169), the seed of the example: a falloff of 218 px, σ by the angle 1.6 L, ~1400 passes, ~4 min on
one core.
The import lays nothing: `from examples.blot_in_circle import sky, disk, blend, measure_circle` (from the "engine" folder)."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # the "engine" folder

import numpy as np

from brush import Canvas, Brush, gesture, color
from brush.eye import lightness
from brush.paint import from_linear

PRESETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'presets')
GROUND = (150, 141, 126)
SKY, WHITE = color(72, 0.03, 250), (250, 250, 248)


def _k_(name, w, **fields):
    return Brush.from_file(os.path.join(PRESETS, name + '.json'), width=w, **fields)


def sky(h_, m_=1.0, layer='sky'):
    """The wet sky with a flat 90 in rows every 45 px (m_ — the scale: the px and the widths are multiplied)."""
    k_, w = _k_('flat', 90 * m_, spread_tone=0.3), 90 * m_
    for i, y in enumerate(np.arange(-10 * m_, h_.height + 60 * m_, 45 * m_)):
        h_.stroke(gesture([[-80 * m_, y], [h_.width / 2, y + 2 * m_], [h_.width + 80 * m_, y]], w, 'stop', seed=100 + i,
                     pressure=0.65), SKY, k_, layer=layer, seed=100 + i, load=0.6)
        k_.wipe()


def disk(h_, center, r=150, m_=1.0, layer='sky'):
    """A white disc with a soft 48, in chords every 24 px, over the wet."""
    cx, cy = center
    w = 48 * m_
    k_ = _k_('soft', w)
    for n, y in enumerate(np.arange(cy - r + 0.3 * w, cy + r, 24 * m_)):
        hx = np.sqrt(max(r * r - (y - cy) ** 2, 0.0))
        a, b = (cx - hx, cx + hx) if n % 2 == 0 else (cx + hx, cx - hx)
        h_.stroke(gesture([[a, y], [(a + b) / 2, y + m_], [b, y]], w, 'stop', seed=300 + n, pressure=0.6),
                WHITE, k_, layer=layer, seed=300 + n, load=0.5)
        k_.wipe()


def _radius(h_, k_, w, center, r0, r1, n, seed, layer):
    rng = np.random.default_rng(seed)
    for i in range(n):
        φ = 2 * np.pi * i / n + rng.uniform(-0.01, 0.01)
        a, b = max(0.0, r0 + rng.uniform(-30, 30) * w / 90), r1 + rng.uniform(-40, 40) * w / 90
        if i % 2:
            a, b = b, a
        p = [[center[0] + t * np.cos(φ), center[1] + t * np.sin(φ)] for t in np.linspace(a, b, 4)]
        k_.wipe()
        h_.stroke(gesture(p, w, 'lift', seed=seed + i, pressure=0.35), None, k_, layer=layer, seed=seed + i, load=0)
    return n


def _circle(h_, k_, w, center, r0, r1, step, arc, seed, layer):
    rng = np.random.default_rng(seed)
    i = 0
    for r in np.arange(r0, r1, step):
        φ0 = rng.uniform(0, 2 * np.pi)
        for φa in np.arange(φ0, φ0 + 2 * np.pi - 1e-6, arc * 0.75):
            φ = np.linspace(φa, φa + arc, 12)
            if i % 2:
                φ = φ[::-1]
            rr = r + rng.uniform(-5, 5) * w / 90
            p = [[center[0] + rr * np.cos(t), center[1] + rr * np.sin(t)] for t in φ]
            k_.wipe()
            h_.stroke(gesture(p, w, 'lift', seed=seed + i, pressure=0.35), None, k_, layer=layer, seed=seed + i, load=0)
            i += 1
    return i


def blend(h_, center, m_=1.0, technique='cross', layer='sky'):
    """The blending of the blot by the circle with a wiped soft 90: 'cross' — the recipe (the passes by the radius, arcs of a quarter and of a half circle);
    'radius', 'circle' — one part, for comparison. The answer — how many passes."""
    w = 90 * m_
    k_ = _k_('soft', w)
    R = lambda *a: _radius(h_, k_, w, center, 40 * m_, 560 * m_, 240, *a, layer)
    K = lambda r0, r1, step, arc, seed: _circle(h_, k_, w, center, r0 * m_, r1 * m_, step * m_, arc, seed, layer)
    if technique == 'radius':
        return R(5000)
    if technique == 'circle':
        return K(80, 520, 24, np.pi / 2, 6000)
    return (R(5000) + K(80, 520, 24, np.pi / 2, 6000) + R(5500) + K(90, 530, 24, np.pi / 2, 6500)
            + K(100, 500, 30, np.pi, 6700) + K(115, 515, 30, np.pi, 6900))


def measure_circle(h_, center, r_max=None, light=False):
    """The profile L(r) from the centre — the median by sectors of 5° of the mean L in rings of 1 px; the core — the median of r 5–40, the background —
    the last 10 % of the profile. The falloff of 10–90 % — from the last place to the middle, where the tone is still above 90 % of the way from the background to the core,
    to the first place after the middle below 10 %. The step — the largest difference of the profile over 8 px in the falloff (±16 px). σ by the angle —
    the σ of the mean L of 72 sectors on the ring of the middle ±4 px; 'sigma_fine' — its part with a period shorter than 60° (the rays, the pile),
    'sigma_coarse' — longer (the shape of the blot). The answer — a dict with 'profile' (numpy)."""
    cx, cy = center
    r_max = int(r_max or min(cx, cy, h_.width - cx, h_.height - cy))
    x0, y0 = int(cx - r_max), int(cy - r_max)
    frame = (x0, y0, x0 + 2 * r_max, y0 + 2 * r_max)
    L = lightness(np.clip(from_linear(h_.picture(light=light, region=frame)) * 255.0, 0.0, 255.0)).astype(np.float64)
    yy, xx = np.mgrid[0:L.shape[0], 0:L.shape[1]]
    dx, dy = xx + x0 + 0.5 - cx, yy + y0 + 0.5 - cy
    R = np.hypot(dx, dy)
    A = np.degrees(np.arctan2(dy, dx)) % 360
    ri, ai = R.astype(int), (A // 5).astype(int)
    m = ri < r_max
    cumsum, col = np.zeros((r_max, 72)), np.zeros((r_max, 72))
    np.add.at(cumsum, (ri[m], ai[m]), L[m])
    np.add.at(col, (ri[m], ai[m]), 1)
    sec = np.where(col > 0, cumsum / np.maximum(col, 1), np.nan)
    prof = np.nanmedian(sec, axis=1)
    but_, b_ = float(np.nanmedian(prof[5:40])), float(np.nanmedian(prof[-max(8, r_max // 10):]))
    t = (prof - b_) / (but_ - b_)
    with_ = int(np.nanargmin(np.abs(t[20:] - 0.5))) + 20
    above, below = np.nonzero(t[:with_ + 1] > 0.9)[0], np.nonzero(t[with_:] < 0.1)[0]
    i90 = int(above[-1]) + 1 if len(above) else 0
    i10 = with_ + int(below[0]) if len(below) else r_max
    d = np.abs(prof[8:] - prof[:-8])
    lo, hi = max(0, i90 - 16), min(len(d), i10 + 16)
    st = int(np.nanargmax(d[lo:hi])) + lo
    ring = (R > with_ - 4) & (R < with_ + 4)
    a2 = (A // 2.5).astype(int)
    sek2 = np.array([L[ring & (a2 == k)].mean() for k in range(144)])
    F = np.abs(np.fft.rfft(sek2 - sek2.mean())) / len(sek2) * np.sqrt(2)
    sek5 = np.array([L[ring & (ai == k)].mean() for k in range(72)])
    return {'core': round(but_, 1), 'background': round(b_, 1), 'r_90': i90, 'r_10': i10, 'falloff': i10 - i90, 'middle': with_,
            'grade': round(float(d[st]), 2), 'where': st + 4, 'sigma_angle': round(float(sek5.std()), 2),
            'sigma_coarse': round(float(np.sqrt((F[1:7] ** 2).sum())), 2),
            'sigma_fine': round(float(np.sqrt((F[7:] ** 2).sum())), 2), 'profile': prof}


def sheet(technique='cross', m_=1.0, cores=None, journal=None):
    """The canvas: the sky, the disc r 150, the blending. The answer — (the canvas, the measure of the disc before the blending, the measure after)."""
    h_ = Canvas(int(1200 * m_), int(1200 * m_), ground=GROUND, px_on_mm=8.0 * m_, cores=cores, journal=journal)
    c_ = (600 * m_, 600 * m_)
    sky(h_, m_)
    disk(h_, c_, 150 * m_, m_)
    until = measure_circle(h_, c_)
    blend(h_, c_, m_, technique)
    return h_, until, measure_circle(h_, c_)


if __name__ == '__main__':
    arg = sys.argv[1:]
    def _key(name, default):
        return arg[arg.index(name) + 1] if name in arg else default
    technique, m_ = _key('--technique', 'cross'), float(_key('--scale', 1.0))
    dest = next((a for i, a in enumerate(arg) if not a.startswith('--') and (i == 0 or not arg[i - 1].startswith('--'))), '.')
    os.makedirs(dest, exist_ok=True)
    h_, until, after = sheet(technique, m_, journal=os.path.join(dest, 'blot_by_circle.jsonl'))
    for name, z_ in (('disk', until), (technique, after)):
        print(f"{name}: L {z_['core']} → {z_['background']}, a falloff of 10–90 % {z_['falloff']} px (r {z_['r_90']}–{z_['r_10']}), "
              f"the step {z_['grade']} L at r {z_['where']}, σ by the angle {z_['sigma_angle']} L (the fine {z_['sigma_fine']}, "
              f"the coarse {z_['sigma_coarse']})")
    h_.view(path=os.path.join(dest, 'blot_in_circle.png'))
