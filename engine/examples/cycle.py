"""A working cycle on a clean canvas: a probe → the laying → a crop → the measure → an edit. A sheet of brush trials, not a piece of a picture.
The measure — by the answer of the pass itself (`r = c.stroke(…)`: `r.color`, `r.closed`, `r.tufts`, `r.width`, `r.wet_data`, `r.edge`)
and by the calls of the canvas (`c.grooves`); there is no count of its own by pixels in the example.

    python3 examples/cycle.py [folder] [--small] [--attempt N]   # from the "engine" folder; --small — a sheet half the size (for a test)

A sheet of 640×400 px on a grey ground, four trials, each in a layer of its own:
1. the fill — a flat 100 px, the rows overlapping, the load from the probe; the measure — the slits of the pass (the ground in the grooves) and the grooves σ L;
2. a scale of pressure — a round 32 px, four passes with a pressure of 0.2…0.8; the measure — the width of the track and the L of the pass;
3. wet into wet — light passes across a dark band: over the wet of its own layer and over the dried one in a new layer; the measure — the L of the pass
   and how much of the wet it has picked up;
4. the edge — a soft 48 px with a pressure of 0.35 and 0.85; the measure — the border (from 10 to 50 % of the level of the body of the track across the pass).
One run — one attempt (without a number — the last in ATTEMPTS). After the run to open the crop `cycle_N.png` with the eye,
to decide what is wrong, and to write into ATTEMPTS a row: what I saw → what I change. The number confirms the eye, it does not decide.
In a live session (`python3 -i examples/cycle.py …`) — `c.rollback(snapshot)` and `write_sheet(…)` with a new one.
The import lays nothing: `from examples.cycle import probe, write_sheet, crop, measure` (from the "engine" folder).
The journal is written by the canvas itself: `cycle.jsonl` beside it; `python -m brush.replay cycle.jsonl --out replay.png` — the same pixels.
numpy and Pillow are needed (the crop)."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # the "engine" folder

from brush import Canvas, Brush, gesture

GROUND = (150, 141, 126)
DARK, LIGHT = (52, 60, 78), (226, 220, 200)


# ---------- 1. the probe: which load covers the ground ----------
def probe(ground, loads=(0.24, 0.45, 0.6), width=100):
    """A pass of a flat one for a trial (`Canvas.test`: to lay, to take the answer of the pass, to roll back) — which load covers the ground.
    The answer — the smallest one at which the slits (the places under the brush where no paint has lain) are fewer than 0.5 %."""
    test, k_ = Canvas(500, 200, ground=ground, px_on_mm=8.0), Brush.from_file('presets/flat.json', width=width)
    tufts = {}
    for load_at in loads:
        resp_, _ = test.test(gesture([[40, 100], [250, 102], [460, 100]], width, 'stop', seed=1, pressure=0.65),
                           DARK, k_, seed=1, load=load_at, light=False)    # r — the answer of the pass: what has come out
        tufts[load_at] = 100 * resp_.tufts
        print(f'probe: the load {load_at}: the slits {tufts[load_at]:.2f} %, closed {resp_.closed:.2f}, L {resp_.color["L"]:.0f}')
    return min((n_ for n_, g_ in tufts.items() if g_ < 0.5), default=max(loads))


# ---------- 2. the laying: four trials ----------
def write_sheet(h_, m_, load, spread, even_const=None):
    """A sheet of trials on the canvas `h_`; `m_` — the scale of the sheet (1 or 0.5). The answer — the answers of the passes by trial: {trial: [r, …]}."""
    SH_, resp_ = h_.width, {'fill': [], 'palette_scale': [], 'wet_data': [], 'edge': []}
    h_.mark('fill', stage=1, subject='fill')
    k_ = Brush.from_file('presets/flat.json', width=100 * m_, spread_tone=spread)
    for i, y in enumerate((50, 110)):                       # the rows overlapping by 40 %, the pass beyond the edges of the canvas
        resp_['fill'].append(h_.stroke(gesture([[-80 * m_, y * m_], [SH_ / 2, (y + 3) * m_], [SH_ + 80 * m_, y * m_]], 100 * m_, 'stop', seed=10 + i, pressure=0.65),
                                    DARK, k_, layer='fill', seed=10 + i, load=load, even_const=even_const))

    h_.mark('pressure scale', stage=2, subject='palette_scale')
    k_ = Brush.from_file('presets/round.json', width=32 * m_)
    for i, press in enumerate(PRESSURES):
        x = (20 + 156 * i) * m_
        resp_['palette_scale'].append(h_.stroke(gesture([[x, 210 * m_], [x + 130 * m_, 210 * m_]], 32 * m_, 'stop', seed=20 + i, pressure=press),
                                  LIGHT, k_, layer='palette_scale', seed=20 + i, load=0.6))
        k_.wipe()

    h_.mark('wet into wet', stage=3, subject='wet_data')
    k_ = Brush.from_file('presets/flat.json', width=64 * m_)
    for i, x0 in enumerate((20, 340)):                      # two dark bands in one layer; the right one — dried out
        h_.stroke(gesture([[x0 * m_, 290 * m_], [(x0 + 280) * m_, 290 * m_]], 64 * m_, 'stop', seed=30 + i, pressure=0.65),
                DARK, k_, layer='wet_data', seed=30 + i, load=0.8)
        k_.wipe()
    h_.dry(1.0, region=(int(330 * m_), int(240 * m_), SH_, int(340 * m_)))
    k_ = Brush.from_file('presets/flat.json', width=24 * m_)
    for i, (x, layer) in enumerate(((160, 'wet_data'), (480, 'along_dry'))):   # a light pass across: over the wet — in the same layer
        resp_['wet_data'].append(h_.stroke(gesture([[x * m_, 250 * m_], [x * m_, 330 * m_]], 24 * m_, 'stop', seed=40 + i, pressure=0.75),
                                  LIGHT, k_, layer=layer, seed=40 + i, load=0.3))
        k_.wipe()

    h_.mark('the edge of the soft', stage=4, subject='edge')
    k_ = Brush.from_file('presets/soft.json', width=48 * m_)
    for i, (x0, press) in enumerate(((20, 0.35), (340, 0.85))):
        resp_['edge'].append(h_.stroke(gesture([[x0 * m_, 365 * m_], [(x0 + 280) * m_, 365 * m_]], 48 * m_, 'stop', seed=50 + i, pressure=press),
                                 LIGHT, k_, layer='edge', seed=50 + i, load=0.05))
        k_.wipe()
    return resp_


PRESSURES = (0.2, 0.4, 0.6, 0.8)


# ---------- 3–4. the eye: the crop and the measure ----------
def crop(h_, dest, name):
    """A crop of the sheet with the light, ×2 at a small sheet, a PNG of 8 bits into `dest` — `Canvas.view`."""
    path = os.path.join(dest, name)
    h_.view(scale=2 if h_.width < 400 else 1, path=path)
    return path


def measure(h_, resp_, m_):
    """The numbers of the trials — from the answers of the passes `r` (`write_sheet`) and the measures of the canvas: the fill (the slits of the pass %, the grooves σ L), the scale
    (the width of the track and the L by the pressure), the wet (the L of the pass, the share of the wet picked up), the edge (the border, px)."""
    z_ = {'fill ground %': round(100 * max(but_.tufts for but_ in resp_['fill']), 2),
         'fill texture σ L': round(h_.grooves((int(20 * m_), int(20 * m_), h_.width - int(20 * m_), int(140 * m_)), width=12 * m_)['sigma'], 1)}
    for press, but_ in zip(PRESSURES, resp_['palette_scale']):
        z_[f'scale {press}: width px, L'] = (round(but_.width / m_), round(but_.color['L']))
    for name, but_ in zip(('on_wet', 'onto_dry'), resp_['wet_data']):
        z_[f'wet: L of the pass {name}'] = but_.color['L']
        z_[f'wet: picked up {name}'] = but_.wet_data['picked']
    for press, but_ in zip((0.35, 0.85), resp_['edge']):
        z_[f'edge {press}: border px'] = round(but_.edge['border'] / m_, 1)
    return z_


# The attempts of the sheet: every next one is written after a look at the crop of the previous — what I saw and what I change.
ATTEMPTS = [
    {'spread': 1.0, 'even_const': None, 'saw': '', 'changing': 'brush as it is'},
    {'spread': 1.0, 'even_const': 0.4, 'saw': 'cycle_1.png: grooves in the fill, the ground shines through them in threads',
     'changing': 'an evener fill: level 0.4'},
]   # cycle_2.png: the grooves are gone, there is no ground; the scale, the wet and the edge — as in the first: the edit has touched the fill only

# ---------- the attempt: the laying, the crop, the measure; the edit — by the next row of ATTEMPTS after a look at the crop ----------
if __name__ == '__main__':
    small = '--small' in sys.argv
    dest = next((a for a, until in zip(sys.argv[1:], sys.argv) if not a.startswith('--') and until != '--attempt'), '.')
    os.makedirs(dest, exist_ok=True)
    m_ = 0.5 if small else 1.0
    attempt = int(sys.argv[sys.argv.index('--attempt') + 1]) if '--attempt' in sys.argv else len(ATTEMPTS)
    LOAD = probe(GROUND)

    h_ = Canvas(int(640 * m_), int(400 * m_), ground=GROUND, px_on_mm=8.0, journal=os.path.join(dest, 'cycle.jsonl'))   # the journal is written by itself
    p_ = ATTEMPTS[attempt - 1]
    snapshot = h_.snapshot()                                  # before the piece: a rollback returns the canvas and the journal
    resp_ = write_sheet(h_, m_, LOAD, p_['spread'], p_['even_const'])     # the answers of the passes: what has come out at every pass
    print(resp_['wet_data'][0])                                 # the answer of the pass in words: the colour, closed, the width, the wet, the edge
    print(f'the attempt {attempt} — the crop:', crop(h_, dest, f'cycle_{attempt}.png'), '· the measure:', measure(h_, resp_, m_))
    h_.note({'attempt': attempt, 'saw': p_['saw'], 'changing': p_['changing'], 'measure': measure(h_, resp_, m_)}, stage=4, subject='edge')
    h_.save(os.path.join(dest, 'cycle.npz'))
    print('journal:', h_.journal.path)
