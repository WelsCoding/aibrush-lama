"""K-12, B-9: the mirror of sameness — what is alike in a series of passes and how much their places look like a grid or
like chance.

It only reads the journal (`Canvas(…, journal=)` or a .jsonl file): the canvas, the seeds and the journal are not changed,
there are no random numbers. The zone — the passes of the journal with this "object", "stage" (from the mark above, as at
`brush.replay --object`), "layer", a centre in the region or a list: by the numbers of the rows of the journal or by the
rows themselves (dicts). The passes of a layer removed by "layer_drop" are not counted; removals ("tool") — neither.

What is measured at every pass (by the row of the journal): the length of the path (a polyline by the points of the row
"ctrl" / "points" / "core"), the tilt of the chord start → end (° 0–180: 0 — along x, 90 — along y downwards), the bend
(the length / the chord), the width ("size" or of the brush), the profile of the pressure ("pressure", "end", "entry" of
the row or the pressure of the points "core" by five readings), the brush (the fields of the brush without the name and the
width: brushes made anew with the same fields — one), the colour, the load ("load"), the centre (the middle of the path).
The narrowness of a feature — 1 − ln(n_eff) / ln(min(6, the passes)), where n_eff = exp(entropy) — how many variants a
feature really has: the length and the width — in steps of two, the tilt — by 30°, the load — by 0.1, the rest — as it is.
'One manner with a tremble' — the mean of the narrowness of the length, the tilt, the width, the pressure and the brush,
0–1. This is a mirror, not a ban: what to do with the number the model decides.

Colouring in points (M-12): at every pass — the length of the path / the width and the area of the track (the length ×
the width + a circle of the width: a track of a touch without a path — a circle); in the summary `'stroke_t'` — p10/p50/p90
of the length/width, the share of the passes shorter than `SHORT` of their width, the area p50 (mm² by the px/mm of the
journal, px²). From the share `SHARE_POINTS` in the words — 'N % of the passes are shorter than 1.5 of their
width — it looks like colouring in points and not passes', at the places — in `'narrow'`. It does not go into the score
'one manner'.
"""
import json
import math
import os

import numpy as np

VARIANTS = 6               # the n_eff at which a feature is diverse (the narrowness 0)
THRESHOLD = 0.5                 # from this score the report says 'it looks like one manner' / 'it looks like a grid'
PRIZNAKI = ('length', 'tilt_val', 'width', 'pressure', 'brush')      # the score is out of them
_WITHOUT = ('name', 'width', 'width_mm')                            # the fields of a brush that do not make it another one
SHORT = 1.5              # M-12: a pass shorter than this many of its widths — a 'point'
SHARE_POINTS = 0.3            # M-12: from such a share of points — in the words and at a place (the journals of the bar: 52 % in points, 3 % writing)


# ---------------------------------------------------------------- the journal -> the passes

def _lines(journal):
    if isinstance(journal, (str, os.PathLike)):
        with open(os.path.expanduser(os.fspath(journal)), encoding='utf-8') as f:
            for number, s in enumerate(f, 1):
                yield number, s
    else:
        for number, s in enumerate(journal, 1):
            yield number, (s.decode('utf-8') if isinstance(s, bytes) else s)


class _Reader:
    """The parsing of the journal by rows with memory (the brushes, what is picked, the mark, the wiped ones) —
    `strokes_journal` at once, `Readthrough` — as the file grows."""

    def __init__(self, brushes=None, meta=None):
        self.brushes = {} if brushes is None else brushes
        self.meta = {} if meta is None else meta
        self.picked, self.strokes, self.px_mm, self.clean = {}, [], None, set()
        self.mixes, self.mix_brushes = {}, {}      # M-1: the palette by the rows "palette" and the mix picked by the brush
        self.line_pick = {}                      # debt 2 of Nt-5: the row of the picking of the brush and the field of the colour in it — for 'mixed_in'
        self.txt = {'stage': None, 'object': None}

    def journal_rows(self, pairs):
        from .pick import MIXED_IN
        brushes, picked, txt, clean = self.brushes, self.picked, self.txt, self.clean
        for number, s in pairs:
            s = s.strip()
            if not s or s.startswith('#'):
                continue
            z_ = json.loads(s)
            if 'canvas' in z_:
                self.px_mm = z_.get('px_per_mm')
                self.meta['canvas'], self.meta['px_on_mm'] = tuple(z_['canvas'][:2]), self.px_mm
            if isinstance(z_.get('brush'), str) and ('wipe' in z_ or 'def' in z_) and 'ctrl' not in z_ \
                    and 'points' not in z_ and 'core' not in z_:
                clean.add(z_['brush'])
            if 'mark' in z_:
                txt = self.txt = {p_: z_.get(p_, txt[p_]) for p_ in txt}
            if 'def' in z_ and isinstance(z_.get('brush'), str):
                d_, px_mm = z_['def'], self.px_mm
                sh_ = (d_['width_mm'] * px_mm) if d_.get('width_mm') and px_mm else d_.get('width')
                brushes[z_['brush']] = (json.dumps({k_: v for k_, v in d_.items() if k_ not in _WITHOUT}, sort_keys=True), sh_)
            if 'palette' in z_:
                self.mixes[z_['palette']] = z_.get('color')
                continue
            if 'pick' in z_ and isinstance(z_.get('brush'), str):
                picked[z_['brush']] = z_['pick']
                self.mix_brushes[z_['brush']] = z_.get('swatch')
                self.line_pick[z_['brush']] = (z_, 'pick')
            if isinstance(z_.get('load_brush'), str):          # D-1: the picking of live paint — as "pick"
                picked[z_['load_brush']] = z_.get('color', z_.get('colors'))
                self.mix_brushes[z_['load_brush']] = z_.get('swatch')
                self.line_pick[z_['load_brush']] = (z_, 'color')
            if 'layer_drop' in z_:
                self.strokes = [m_ for m_ in self.strokes if m_['layer'] != z_['layer_drop']]
            wet_rows = z_.get('ctrl', z_.get('points', z_.get('core')))
            if wet_rows is None or 'tool' in z_ or 'mark' in z_:
                continue
            name = z_.get('brush')
            key, sh0 = brushes.get(name, (str(name), None))
            c_ = z_.get('color', z_.get('colors'))
            mix = z_.get('swatch')
            from_where = (z_, 'color')
            if c_ is None:
                c_ = picked.get(name)
                mix = self.mix_brushes.get(name)
                from_where = self.line_pick.get(name)
            if isinstance(mix, str) and self.mixes.get(mix) is not None:
                c_ = self.mixes[mix]                   # an edited mix: the colour — out of the row of the palette, as at a replay
            elif z_.get('layout') == MIXED_IN and from_where is not None and c_ is not None:
                c_ = _color_mixed_in(*from_where) or c_         # debt 2 of Nt-5: the paints are merged on the brush — the colour of the pass is their mixture, not the first one
            if isinstance(mix, list) and any(and_ is None for and_ in mix):
                mix = None                             # a picking where not everything is from the palette — not from the palette
            if c_ is not None and len(c_) and isinstance(c_[0], (list, tuple)):
                c_ = c_[0]
            wiped = name in clean or bool(z_.get('wipe'))
            clean.discard(name)
            self.strokes.append({'number': number, 'record': z_, 'stage': z_.get('stage', txt['stage']),
                               'subject': z_.get('object', txt['object']), 'layer': z_.get('layer', 'base'), 'brush': key,
                               'brush_name': str(name), 'wiped': wiped, 'width': float(z_.get('size') or sh0 or 1.0),
                               'color': None if c_ is None else tuple(float(v) for v in list(c_)[:3]),
                               'mix': (mix if isinstance(mix, str) else None if mix is None
                                         else ' + '.join(sorted(set(mix))))})
        return self.strokes


def _color_mixed_in(z_, field):
    """Debt 2 of Nt-5: the colour of a pass with the layout 'mixed_in' — the mixture of the picking of the row `z_` (the
    field "color" / "colors" or "pick", the look — "paint") with the same count as at the canvas: `tool.parse_color`, then
    `pick.mix_in` (a medium dilutes and does not whiten), sRGB 0–255. One paint — None (the colour of the pass — it
    itself)."""
    from .replay import _color
    from .tool import parse_color
    from .paint import to_linear, from_linear
    from .pick import mix_in
    color = _color(z_, field)
    if color is None or not len(color) or not isinstance(color[0], (list, tuple)):
        return None
    paints = parse_color(color, to_linear)
    if len(paints) < 2:
        return None
    [(lin, _)] = mix_in(paints)
    return [float(v) for v in 255.0 * from_linear(lin)]


def strokes_journal(journal, brushes=None, meta=None):
    """The passes of a journal (a path, rows or bytes) — a list of dicts: 'number' (the row of the journal), 'record' (the
    row itself), 'stage', 'subject', 'layer', 'brush' (the key of the fields of the brush), 'brush_name', 'width', 'color'
    (sRGB of the first paint of the picking or None; at the layout 'mixed_in' — of the mixture of the picking, as the canvas
    lays it), 'wiped' (the brush was wiped or made between its previous own pass and this one). `brushes` — {name: (the
    key, the width in px)} from the start of the journal (for a piece whose brushes were made earlier); it is filled up.
    `meta` — a dict: into it 'canvas' (the width, the height) and 'px_on_mm' out of the row "canvas"."""
    if isinstance(journal, (bytes, bytearray)):
        journal = bytes(journal).decode('utf-8').splitlines()
    return _Reader(brushes, meta).journal_rows(_lines(journal))


class Readthrough:
    """The journal of a sheet that grows as the writing goes (the hint C14): every `strokes()` reads through only the new
    complete rows. The file was rewritten (a restart from a save cut it short, the sheet from the beginning) — the last row
    read is not in place — it is read from the beginning. The features of the passes (`_stroke_features`) are counted
    once."""

    def __init__(self, path):
        self.path = os.fspath(path)
        self._first()

    def _first(self):
        self.reader, self.spot, self.number, self.tail = _Reader(), 0, 0, b''

    def strokes(self):
        with open(self.path, 'rb') as f:
            if self.spot:
                f.seek(self.spot - len(self.tail))
                if f.read(len(self.tail)) != self.tail:
                    self._first()
                    f.seek(0)
            new_val = f.read()
        end = new_val.rfind(b'\n') + 1
        if end:
            journal_rows = new_val[:end].split(b'\n')[:-1]
            n0 = self.number
            self.reader.journal_rows((n0 + i, s.decode('utf-8')) for i, s in enumerate(journal_rows, 1))
            self.number += len(journal_rows)
            self.spot += end
            self.tail = journal_rows[-1][-64:] + b'\n'
        return self.reader.strokes

    @property
    def meta(self):
        return self.reader.meta


def select(strokes, subject=None, stage=None, layer=None, region=None, indexes=None):
    """The passes of a zone: "object", "stage", "layer" (compared as a string; a list — any of), a centre in the region
    (x0, y0, x1, y1), the numbers of the rows of the journal."""
    def yes(v, needed):
        if needed is None:
            return True
        needed = needed if isinstance(needed, (list, tuple, set)) else [needed]
        return str(v) in {str(n_) for n_ in needed}
    indexes = None if indexes is None else set(int(n_) for n_ in indexes)
    response = []
    for m_ in strokes:
        if not (yes(m_['subject'], subject) and yes(m_['stage'], stage) and yes(m_['layer'], layer)):
            continue
        if indexes is not None and m_['number'] not in indexes:
            continue
        if region is not None:
            c = _stroke_features(m_)['center']
            x0, y0, x1, y1 = region
            if not (x0 <= c[0] < x1 and y0 <= c[1] < y1):
                continue
        response.append(m_)
    return response


def _stroke_features(m_):
    p_ = m_.get('_p_')
    if p_ is not None:
        return p_
    z_ = m_['record']
    wet_rows = z_.get('ctrl', z_.get('points', z_.get('core')))
    a = np.asarray([list(q) for q in wet_rows], np.float64)
    a = a.reshape(len(a), -1) if a.size else np.zeros((0, 2))
    t_ = a[:, :2]
    seg = np.hypot(*np.diff(t_, axis=0).T) if len(t_) > 1 else np.zeros(0)
    len_ = float(seg.sum())
    if len_ > 1e-9:
        d = np.concatenate([[0.0], np.cumsum(seg)])
        center = np.array([np.interp(len_ / 2, d, t_[:, 0]), np.interp(len_ / 2, d, t_[:, 1])])
    else:
        center = t_.mean(0) if len(t_) else np.zeros(2)
    chord = t_[-1] - t_[0] if len(t_) > 1 else np.zeros(2)
    h_dl = float(np.hypot(*chord))
    tilt_val = float(np.degrees(np.arctan2(chord[1], chord[0])) % 180.0) if h_dl > 1e-6 else math.nan
    if 'core' in z_ and 'ctrl' not in z_ and a.shape[1] >= 3 and len(a) > 1:
        d = np.concatenate([[0.0], np.cumsum(seg)])
        np_ = np.interp(np.linspace(0, d[-1], 5), d, a[:, 2])
        pressure = 'points ' + ' '.join(f'{v:.1f}' for v in np_)
    else:
        r_ = z_.get('pressure')
        pressure = (f'{float(r_):.2f}' if isinstance(r_, (int, float)) else ('along' if r_ is not None else '—'))
        pressure += f' «{z_["end"]}»' if z_.get('end') else ''
        pressure += f' entry {z_["entry"]}' if z_.get('entry') is not None else ''
    r_ = m_['width'] / 2.0
    frame = ((float(t_[:, 0].min()) - r_, float(t_[:, 1].min()) - r_, float(t_[:, 0].max()) + r_, float(t_[:, 1].max()) + r_)
             if len(t_) else (0.0, 0.0, 0.0, 0.0))
    lines = z_.get('lines') or None                   # K-14b: a pass of a brush of tufts — the lines of the tufts [[the length px, the width px, the pressure], …]
    p_ = {'lines': None if lines is None else np.asarray(lines, np.float64).reshape(len(lines), -1),
         'length': len_, 'tilt_val': tilt_val, 'curvature': len_ / h_dl if h_dl > 1e-6 else math.nan, 'width': m_['width'], 'frame': frame,
         'pressure': pressure, 'load': float(z_['load']) if isinstance(z_.get('load'), (int, float)) else math.nan,
         'center': center}
    m_['_p_'] = p_
    return p_


def _along_lines(p_, field):
    """K-14b: the values of a feature of a series — at a pass of a brush of tufts (`Brush.tufts`, a row with "lines") one
    per line of a tuft (the length of the touch, the width of the tuft), at the rest — one per pass. `field` — 'length' or
    'width'."""
    k = {'length': 0, 'width': 1}[field]
    v = []
    for q in p_:
        if q['lines'] is None:
            v.append(q[field])
        else:
            v.extend(q['lines'][:, k].tolist())
    return v


def _pressure_along_lines(p_):
    """K-14b: the profiles of the pressure of a series; at a line of a tuft — the profile of the pass and its pressure above
    the threshold of the touch of the tuft in steps of 0.1."""
    v = []
    for q in p_:
        if q['lines'] is None:
            v.append(q['pressure'])
        else:
            v.extend(f'{q["pressure"]} · a tuft {n_:.1f}' for n_ in q['lines'][:, 2])
    return v


# ---------------------------------------------------------------- the statistics

def _eff(marks):
    """exp(entropy) of the marks: how many variants there really are."""
    _, n = np.unique(np.asarray(marks), return_counts=True)
    p = n / n.sum()
    return float(math.exp(-(p * np.log(p)).sum()))


def _narrowness(eff, n):
    ref = min(VARIANTS, n)
    if ref <= 1:
        return 1.0
    return float(np.clip(1.0 - math.log(max(eff, 1.0)) / math.log(ref), 0.0, 1.0))


def _continuous(v, baskets):
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    if not v.size:
        return None
    p10, p50, p90 = np.percentile(v, [10, 50, 90])
    avg, σ = float(v.mean()), float(v.std())
    return {'avg': round(avg, 3), 'sigma': round(σ, 3), 'sigma/mean': round(σ / avg, 3) if avg > 1e-9 else None,
            'p10': round(float(p10), 3), 'p50': round(float(p50), 3), 'p90': round(float(p90), 3),
            'eff': round(_eff(baskets(v)), 2), 'n': int(v.size)}


def _angular(v):
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    if not v.size:
        return None
    z = np.exp(2j * np.radians(v)).mean()
    avg = float(np.degrees(np.angle(z)) / 2 % 180.0)
    R = float(abs(z))
    σ = float(np.degrees(math.sqrt(max(-2 * math.log(max(R, 1e-12)), 0.0))) / 2)
    k_ = np.floor(((v + 15.0) % 180.0) / 30.0).astype(int)              # 6 baskets of 30°, 0° — in the middle of the first
    _, n = np.unique(k_, return_counts=True)
    main = sorted(((int(c), int(m)) for c, m in zip(*np.unique(k_, return_counts=True))), key=lambda t: -t[1])
    return {'avg': round(avg, 1), 'sigma': round(σ, 1), 'R': round(R, 3), 'eff': round(_eff(k_), 2), 'n': int(v.size),
            'main': [(c * 30, round(m / v.size, 3)) for c, m in main[:3]]}


def _categories(v):
    # M-11: the count by a dict and not by an array of numpy strings (the width — by the longest string ×4 bytes: the keys
    # of the brushes at 210 thousand passes — 1.3 GB); the order of the values — the same as at np.unique (by the codes),
    # the count and the argsort — the same
    count = {}
    for x in v:
        x = str(x)
        count[x] = count.get(x, 0) + 1
    val = sorted(count)
    n = np.asarray([count[x] for x in val])
    i = np.argsort(-n)
    p = n / n.sum()
    return {'different': int(len(val)), 'frequent': str(val[i[0]]), 'share_frequent': round(float(n[i[0]] / n.sum()), 3),
            'eff': round(float(math.exp(-(p * np.log(p)).sum())), 2), 'n': int(n.sum()),
            'main': [(str(val[j]), round(float(n[j] / n.sum()), 3)) for j in i[:3]]}


def _mixes(strokes):
    """M-1: the mixes of a zone — how many different names of mixes at the passes with paint, the share of the passes not
    from the palette (a colour without the name of a mix), how many such ones and how many different colours they have;
    'first_rows' — (the passes, not from the palette, different) of the first `hints.FORMULA_STROKES` passes with paint, if
    the hint 'a colour by a formula' (C16) sounds over them, otherwise None."""
    from .hints import FORMULA_STROKES, FORMULA_SHARE
    s_kraskoi = [m_ for m_ in strokes if m_['color'] is not None]
    if not s_kraskoi:
        return None
    without = [m_ for m_ in s_kraskoi if m_.get('mix') is None]
    names = set()
    for m_ in s_kraskoi:
        if m_.get('mix') is not None:
            names.update(m_['mix'].split(' + '))
    first_rows = None
    p_ = s_kraskoi[:FORMULA_STROKES]
    if len(p_) >= FORMULA_STROKES:
        pb = [m_ for m_ in p_ if m_.get('mix') is None]
        r_ = len({json.dumps(m_['record'].get('color', m_['record'].get('colors', m_['color']))) for m_ in pb})
        if len(pb) >= FORMULA_SHARE * len(p_) and r_ >= FORMULA_SHARE * len(pb):
            first_rows = (len(p_), len(pb), r_)
    return {'mix_count': len(names), 'not_from_palette': round(len(without) / len(s_kraskoi), 3), 'without_name': len(without),
            'different_without_name': len({m_['color'] for m_ in without}), 'n': len(s_kraskoi), 'first_rows': first_rows}


def _cveta(cveta):
    exists = [c for c in cveta if c is not None]
    if not exists:
        return None
    from .eye import oklab
    a = np.asarray(exists, np.float64)
    even_const = len({tuple(np.round(c, 2)) for c in a})
    lab = oklab(a)
    on_eye = len({tuple(q) for q in np.floor(lab / (0.02, 0.02, 0.02)).astype(int)})    # a step of ~2 L, ΔE OKLab 0.02
    return {'different': even_const, 'by_eye': on_eye, 'n': len(exists)}


# ---------------------------------------------------------------- B-9 the regularity

NEIGHBOURS = 8             # M-11: how many nearest to take from the tree at once; the equal ones further — by a ball


def _neighbours(c):
    """The distance to the nearest neighbour and the vector to it — exactly as a full search (np.hypot, of the equal ones —
    the smaller number), but by a tree (scipy cKDTree): n·log n and the memory for n and not n² (M-11: a journal of 590
    thousand rows asked for 11 GB when searched in pieces). The tree gives candidates, the distance is recounted by the same
    np.hypot; if at the candidates the last one is not further than the nearest (there are more equal ones than were
    taken), — all of them in a ball of that radius."""
    from scipy.spatial import cKDTree
    n = len(c)
    if n < 2:
        return np.full(n, np.inf), np.zeros_like(c)
    k = min(n, NEIGHBOURS + 1)
    jj = cKDTree(c).query(c, k=k)[1]
    owns = np.arange(n)[:, None]
    h = np.hypot(c[:, None, 0] - c[jj, 0], c[:, None, 1] - c[jj, 1])
    h[jj == owns] = np.inf
    d = h.min(1)
    j = np.where(h == d[:, None], jj, n).min(1)
    if k < n:
        little = np.flatnonzero(h[np.arange(n), (np.where(np.isfinite(h), h, -1.0)).argmax(1)] <= d * (1 + 1e-9) + 1e-12)
        zero = little[d[little] == 0]
        if zero.size:                                     # the centres at one point: the neighbour — the smaller number of the same point
            _, gr = np.unique(c, axis=0, return_inverse=True)
            gr = gr.ravel()
            p_ = np.lexsort((np.arange(n), gr))           # by the group, inside — by the number
            start_idx = np.r_[0, np.flatnonzero(np.diff(gr[p_])) + 1]
            first_idx = np.empty(n, int)
            second = np.full(n, n)
            first_idx[gr[p_[start_idx]]] = p_[start_idx]
            more = start_idx[(start_idx + 1 < n) & (np.r_[start_idx[1:], n] > start_idx + 1)]
            second[gr[p_[more]]] = p_[more + 1]
            j[zero] = np.where(first_idx[gr[zero]] == zero, second[gr[zero]], first_idx[gr[zero]])
            little = little[d[little] > 0]
        if little.size:                                     # there are more equal to the nearest than were taken: by a ball
            spheres = cKDTree(c).query_ball_point(c[little], d[little] * (1 + 1e-9) + 1e-9)
            for i, sh_ in zip(little, spheres):
                sh_ = np.asarray([q for q in sh_ if q != i], int)
                hh = np.hypot(c[i, 0] - c[sh_, 0], c[i, 1] - c[sh_, 1])
                d[i] = hh.min()
                j[i] = sh_[hh == d[i]].min()
    return d, c[j] - c


def _area(c):
    """The area of the convex hull of the points (a monotone chain)."""
    p = sorted(set(map(tuple, np.round(c, 6))))
    if len(p) < 3:
        return 0.0
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    low_side, top = [], []
    for q in p:
        while len(low_side) >= 2 and cross(low_side[-2], low_side[-1], q) <= 0:
            low_side.pop()
        low_side.append(q)
    for q in reversed(p):
        while len(top) >= 2 and cross(top[-2], top[-1], q) <= 0:
            top.pop()
        top.append(q)
    resp_ = np.asarray(low_side[:-1] + top[:-1])
    return float(abs(np.dot(resp_[:, 0], np.roll(resp_[:, 1], 1)) - np.dot(resp_[:, 1], np.roll(resp_[:, 0], 1))) / 2)


def _evenness(v):
    """How evenly the values are spread over their range, 0–1: D — Kolmogorov against the uniform one; beyond the noise of
    the sample (0.87/√n — that much the uniform case gives by itself) every 0.25 of D takes off a unit."""
    v = np.sort(np.asarray(v, np.float64)[np.isfinite(v)])
    n = len(v)
    if n < 5 or v[-1] - v[0] < 1e-9:
        return 0.0
    u = (v - v[0]) / (v[-1] - v[0])
    i = np.arange(1, n + 1) / n
    D = float(max(np.abs(i - u).max(), np.abs(u - (i - 1 / n)).max()))
    return float(np.clip(1.0 - max(D - 0.87 / math.sqrt(n), 0.0) / 0.25, 0.0, 1.0))


def regularity_strokes(strokes):
    """B-9: by the centres, the tilts, the lengths and the step (the order of the journal) — whether it looks like a grid
    with a tremble or like a uniform chance. The answer — a dict: 'grid', 'case' 0–1, 'result' — the larger of them,
    'word', and what they are made of:
      'neighbour_sigma_mean' — the scatter of the distances to the nearest neighbour (a grid ~0.1–0.3, chance ~0.5, a
          hand by the shape — higher);
      'grid' — the larger of 'step_repeated' and the mean of two: neighbours at even distances (sigma/mean from 0.35 to
          0.1) and the order (from 0.3 to 0.8) — a hand that covers a place evenly gives sigma/mean ~0.4 and an order
          ~0.3; 'case' — the mean (R about 1, the jumps of the step, the evenness of the places x, y, the evenness of the
          tilt and of the length);
      'R' — Clark–Evans: the mean distance to a neighbour / 0.5·√(the area of the hull / n) (a grid 1.4–2, chance ~1,
          crowded < 1);
      'order_' — |⟨e^{imφ}⟩| of the vectors to the neighbour, the largest by m = 2, 4, 6 (a row, a square, a honeycomb —
          1);
      'step/neighbour' — the median of the step from a pass to the next one by the journal / the mean distance to a
          neighbour (a hand and a row ~1–2, chance — jumps across the whole zone); 'step_repeated' — the share of the
          steps that repeat the previous vector to within 25 %;
      'evenness_x', 'evenness_y', 'evenness_tilt', 'evenness_lengths' — 1 when the values are spread evenly over the
          range (so the uniform chance gives), 0 — when they are knocked together at places."""
    n = len(strokes)
    if n < 5:
        return {'stroke_count': n, 'grid': 0.0, 'case': 0.0, 'result': 0.0, 'word': f'{n} passes — too few for the measure (from 5)'}
    p_ = [_stroke_features(m_) for m_ in strokes]
    c = np.asarray([q['center'] for q in p_])
    d, k_sosedu = _neighbours(c)
    avg_d = float(d.mean())
    cv = float(d.std() / avg_d) if avg_d > 1e-9 else 0.0
    S = _area(c)
    R = avg_d / (0.5 * math.sqrt(S / n)) if S > 1e-9 else 0.0
    φ = np.arctan2(k_sosedu[:, 1], k_sosedu[:, 0])
    order_ = max(float(abs(np.exp(1j * m * φ).mean())) for m in (2, 4, 6))
    step = np.diff(c, axis=0)
    dsh = np.hypot(*step.T)
    step_neighbour = float(np.median(dsh) / avg_d) if avg_d > 1e-9 else 0.0
    replay = np.hypot(*(step[1:] - step[:-1]).T) <= 0.25 * np.maximum(dsh[1:], 1e-9)
    step_repeated = float(replay.mean()) if len(replay) else 0.0
    evenness = {'x': _evenness(c[:, 0]), 'y': _evenness(c[:, 1]),
            'tilt': _evenness([q['tilt_val'] for q in p_]), 'lengths': _evenness([q['length'] for q in p_])}
    if avg_d < 1e-9:                           # all at one point: the grid is degenerate
        grid = 1.0
    else:
        grid = max(step_repeated, float(np.mean([np.clip((0.35 - cv) / 0.25, 0, 1), np.clip((order_ - 0.3) / 0.5, 0, 1)])))
    case = float(np.mean([1.0 - np.clip(abs(R - 1.0) / 0.35, 0, 1), np.clip((step_neighbour - 2.0) / 4.0, 0, 1),
                            (evenness['x'] + evenness['y']) / 2, (evenness['tilt'] + evenness['lengths']) / 2]))
    result = max(grid, case)
    if result < THRESHOLD:
        word = 'the places are neither a grid nor a uniform chance'
    elif grid >= case:
        why = (f'the step to the next one repeats the previous one at {_ch_(100 * step_repeated, 0)} % — rows'
                  if step_repeated >= 0.5 else f'neighbours at even distances (sigma/mean {_ch_(cv)}), the order '
                  f'{_ch_(order_)}')
        word = f'the places look like a grid with a tremble ({_ch_(grid)}): {why}'
    else:
        word = (f'the places look like a uniform chance ({_ch_(case)}): R {_ch_(R)}, the step to the next one — '
                 f'{_ch_(step_neighbour, 1)} of the distance to a neighbour (jumps)')
    return {'stroke_count': n, 'grid': round(grid, 3), 'case': round(case, 3), 'result': round(result, 3), 'word': word,
            'neighbour_mean': round(avg_d, 2), 'neighbour_sigma_mean': round(cv, 3), 'R': round(R, 3), 'order_': round(order_, 3),
            'step/neighbour': round(step_neighbour, 3), 'step_repeated': round(step_repeated, 3),
            **{f'evenness_{k_}': round(v, 3) for k_, v in evenness.items()}}


# ---------------------------------------------------------------- the K-12 report

def _ch_(v, n=2):
    return f'{v:.{n}f}'.replace('.', ',')


class Sameness:
    """The report of the mirror: `score` 0–1 ('one manner with a tremble'), `words` — the line about what is narrow;
    `summary` — the numbers by the features ('length', 'tilt_val', 'curvature', 'width', 'pressure', 'brush', 'cveta',
    'mixes', 'load' and 'narrowness' of each), `regularity` — B-9 (`regularity_strokes`), `stroke_count`, `indexes` —
    the rows of the journal of the zone. `r['length']` — the same as `r.summary['length']`; print(r) — the words."""
    __slots__ = ('score', 'words', 'summary', 'regularity', 'stroke_count', 'indexes', 'zone', 'spots', 'subjects', 'cells',
                 'cell', 'map_', 'canvas_size')

    def __getitem__(self, key):
        return self.summary[key]

    def __repr__(self):
        return self.words


def report(strokes, zone='', sample=None, px_mm=None):
    """The sameness of passes (a list from `strokes_journal` / `select`). `sample` — a `Sameness` of another zone (by the
    measure of the sample, K-4): into the words — by how many times the scatter (n_eff) of the sample is wider at every
    narrow feature. `px_mm` — px/mm of the journal: the area of a pass in mm² (M-12)."""
    resp_ = Sameness()
    resp_.zone, resp_.stroke_count, resp_.indexes = zone, len(strokes), [m_['number'] for m_ in strokes]
    resp_.spots, resp_.subjects, resp_.cells, resp_.cell, resp_.map_ = None, None, None, None, None
    n = len(strokes)
    if n == 0:
        resp_.score, resp_.summary, resp_.regularity = 0.0, {}, regularity_strokes([])
        resp_.words = f'{zone}: there are no passes' if zone else 'there are no passes'
        return resp_
    p_ = [_stroke_features(m_) for m_ in strokes]
    log2 = lambda v: np.floor(np.log2(np.maximum(v, 1e-3))).astype(int)
    with_ = {'length': _continuous(_along_lines(p_, 'length'), log2),
         'tilt_val': _angular([q['tilt_val'] for q in p_]),
         'curvature': _continuous([q['curvature'] for q in p_], lambda v: np.floor(np.log(v) / math.log(1.1)).astype(int)),
         'width': _continuous(_along_lines(p_, 'width'), log2),
         'pressure': _categories(_pressure_along_lines(p_)),
         'brush': _categories([m_['brush'] for m_ in strokes]),
         'cveta': _cveta([m_['color'] for m_ in strokes]),
         'mixes': _mixes(strokes),
         'load': _continuous([q['load'] for q in p_], lambda v: np.floor(v / 0.1).astype(int))}
    narrowness = {k_: (_narrowness(v['eff'], v['n']) if v is not None else None) for k_, v in with_.items() if k_ not in ('cveta', 'mixes')}
    with_['narrowness'] = {k_: (round(v, 3) if v is not None else None) for k_, v in narrowness.items()}
    exists = [narrowness[k_] for k_ in PRIZNAKI if narrowness[k_] is not None]
    resp_.score = round(float(np.mean(exists)) if exists else 0.0, 3)
    with_['stroke_t'] = _stroke_t(p_, px_mm)
    s_liniyami = [len(q['lines']) for q in p_ if q['lines'] is not None]
    with_['lines'] = ({'stroke_count': len(s_liniyami), 'lines': int(sum(s_liniyami)),
                   'per_stroke': tuple(round(float(v), 1) for v in np.percentile(s_liniyami, [10, 50, 90]))} if s_liniyami else None)
    resp_.regularity = regularity_strokes(strokes)
    resp_.summary = with_
    resp_.words = _words(resp_, sample)
    return resp_


def _points(p_):
    """M-12: (the length / the width, the area of the track in px²) of every pass (at a brush of tufts — of every line of a
    tuft) — arrays."""
    len_ = np.asarray(_along_lines(p_, 'length'), np.float64)       # K-14b: at a brush of tufts a pass — the lines of the tufts
    sh_ = np.maximum(np.asarray(_along_lines(p_, 'width'), np.float64), 1e-6)
    return len_ / sh_, len_ * sh_ + math.pi * sh_ * sh_ / 4.0


def _stroke_t(p_, px_mm=None):
    """M-12: the summary `'stroke_t'` — 'length/width' (p10, p50, p90), 'shorter_than_1.5_width' (the share of the passes
    shorter than `SHORT` of their width), 'area_px2' and 'area_mm2' (p50; without the px/mm of the journal — None)."""
    r, pl = _points(p_)
    p10, p50, p90 = (round(float(v), 2) for v in np.percentile(r, [10, 50, 90]))
    a = float(np.median(pl))
    return {'length/width': (p10, p50, p90), 'shorter_than_1.5_width': round(float((r < SHORT).mean()), 3),
            'area_px2': round(a, 1), 'area_mm2': round(a / px_mm ** 2, 3) if px_mm else None}


def word_points(share):
    """M-12: 'N % of the passes are shorter than 1.5 of their width' — to the mirror, the place and the hint in one
    word."""
    return f'{100 * share:.0f} % of the passes are shorter than {_ch_(SHORT, 1)} of their width'


def _words(resp_, sample):
    with_, at_, n = resp_.summary, resp_.summary['narrowness'], resp_.stroke_count
    narrow, wide = [], []

    def raz(k_):
        if sample is None or not with_.get(k_):
            return ''
        if isinstance(sample, Sameness):
            eh, by = (sample.summary[k_] or {}).get('eff') if sample.summary.get(k_) else None, ''
        else:                                              # the measure of the manner of the sample (K-4): by the picture
            m_ = getattr(sample, 'sample', None) or sample
            eh = {'tilt_val': ('directions',), 'length': ('hatchline', 'length'), 'width': ('stroke_width',)}.get(k_)
            if eh is None or not hasattr(m_, 'summary'):
                return ''
            d = m_.summary
            for ch_ in eh:
                d = d.get(ch_, {})
            if d.get('on_half', 0) > 0.5:                 # a hatch already within the first shift of the ruler — not told apart
                return ''
            eh, by = d.get('eff'), ' (the sample — by the picture)'
        if not eh:
            return ''
        k = eh / max(with_[k_]['eff'], 1e-9)
        return f'; the sample has {_ch_(k, 1)} times more variants{by}' if k >= 1.2 else ''
    for k_ in ('pressure', 'brush', 'length', 'tilt_val', 'width', 'load'):
        v = with_.get(k_)
        if v is None or at_.get(k_) is None:
            continue
        if k_ in ('pressure', 'brush'):
            if k_ == 'brush':
                t = 'one brush' if v['different'] == 1 else f'{v["different"]} brushes, the frequent one at {_ch_(100 * v["share_frequent"], 0)} %'
            else:
                t = ', '.join(f'{m_} — {_ch_(100 * d_, 0)} %' for m_, d_ in v['main'][:2])
                t = f'the profile of the pressure {t}'
        elif k_ == 'tilt_val':
            t = 'a tilt of ' + ', '.join(f'{g_}°±15 — {_ch_(100 * d_, 0)} %' for g_, d_ in v['main'][:2] if d_ >= 0.1)
        else:
            unit = {'length': ' px', 'width': ' px', 'load': ''}[k_]
            z_ = 2 if k_ == 'load' else 1
            t = f'{k_} {_ch_(v["p10"], z_)}–{_ch_(v["p90"], z_)}{unit} (sigma/mean {_ch_(v["sigma/mean"] or 0)})'
        t += f', variants {_ch_(v["eff"], 1)}' + raz(k_)
        (narrow if at_[k_] >= 0.6 else wide).append((k_, t))
    if resp_.score >= THRESHOLD:
        head = f'{n} passes — it looks like one manner with a tremble ({_ch_(resp_.score)})'
    else:
        head = f'{n} passes — different manners ({_ch_(resp_.score)})'
    parts = [(resp_.zone + ': ' if resp_.zone else '') + head]
    ln = with_.get('lines')
    if ln:
        parts.append(f'passes of a brush of tufts {ln["stroke_count"]}, lines in them {ln["lines"]} (per pass p50 '
                     f'{_ch_(ln["per_stroke"][1], 0)}) — the length, the width and the pressure of such passes are counted by '
                     'the lines of the tufts')
    h_ = with_.get('stroke_t')
    if h_ and h_['shorter_than_1.5_width'] >= SHARE_POINTS:
        pl = (f'{_ch_(h_["area_mm2"])} mm²' if h_['area_mm2'] is not None else f'{h_["area_px2"]:.0f} px²')
        parts.append(word_points(h_['shorter_than_1.5_width']) + ' — it looks like colouring in points and not passes '
                     f'(the length/width p10–p50–p90 {_ch_(h_["length/width"][0])}–{_ch_(h_["length/width"][1])}–'
                     f'{_ch_(h_["length/width"][2])}, the area of a pass p50 {pl})')
    if narrow:
        parts.append('narrow: ' + '; '.join(t for _, t in narrow))
    if wide:
        parts.append('diverse: ' + ', '.join(k_ for k_, _ in wide))
    c_ = with_.get('cveta')
    if c_:
        t = f'{c_["different"]} different colours, {c_["by_eye"]} by the eye'
        z_ = with_.get('mixes')
        if z_:
            t += f'; {z_["mix_count"]} mixes, not from the palette {_ch_(100 * z_["not_from_palette"], 0)} %'
        if z_ and z_['without_name'] >= 20 and z_['different_without_name'] >= 0.8 * z_['without_name']:
            t += ' — a colour by a formula at every pass and not by mixes (at hand: h.palette_c, h.palette)'
        parts.append(t)
        if z_ and z_.get('first_rows') is not None:
            from .hints import fact_formulas, TOOLS_FORMULAS
            f_ = z_['first_rows']
            parts.append('a hint: ' + fact_formulas(resp_.zone or 'zone', *f_) + ' — at hand: ' + ', '.join(TOOLS_FORMULAS))
    parts.append(resp_.regularity['word'])
    return '. '.join(parts)


# ---------------------------------------------------------------- the mirror with an address (v4, the DECISION OF DEN 18.11 23:33 +04)

CELL_MM = 50.0        # the cell of the places of the sheet, mm (without the px/mm in the journal — CELL_PX)
CELL_PX = 400
SPOT_STROKES = 30        # the passes of the zone in a cell — from that many a place is measured
THRESHOLD_SPOTS = 0.6       # the score of a place from which it is among the 'worst' and in the hint C14
SPOTS = 8                # the worst places — in the words and by numbers on the map
WIPED = 0.9           # the share of passes with a brush wiped before them from which this is in the words (it does not go into the score)
# the narrowness of a feature of a place, 0–1: (the edge − the scatter) / the step, clipped into [0, 1] (the pilots of
# 18.11: the filling of a zone — the background of a portrait 0.80–0.92, an expressionist pavement 0.69–0.80; the hand
# features of the portrait, stage 9 — 0.10)
NARROWNESS_SPOTS = {'brush': (0.5, -0.4), 'load': (0.25, 0.2), 'width': (0.4, 0.3), 'length': (0.6, 0.4),
                'tilt_val': (30.0, 20.0)}


def _cv(v):
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    return float(v.std() / v.mean()) if v.size and v.mean() > 1e-9 else 0.0


def _u_(sign, spread):
    edge, stroke_t = NARROWNESS_SPOTS[sign]
    return float(np.clip((spread - edge) / -stroke_t if stroke_t < 0 else (edge - spread) / stroke_t, 0.0, 1.0))


def measure_spots(strokes):
    """The mirror of a place: the narrowness of the brush (the share of the frequent one), of the load, of the width, of
    the length (sigma/mean), of the tilt (sigma, °) of the passes — 0–1 by `NARROWNESS_SPOTS`; 'score' — their mean;
    'narrow_any' — in words the features with a narrowness from 0.6 and the wiping before a pass (from `WIPED` of the
    passes; it does not go into the score) and the colouring in points (from `SHARE_POINTS` of the passes shorter than
    `SHORT` of their width, M-12; it does not go into the score); 'narrow_by' — the same [(the feature, the narrowness,
    the words)], the narrow ones first; 'numbers' — what they are made of. The load — by a number (sigma/mean) or by a
    word (the share of the frequent one); at passes without a load in the row — not measured."""
    n = len(strokes)
    p_ = [_stroke_features(m_) for m_ in strokes]
    brushes = {}
    for m_ in strokes:
        brushes.setdefault(m_['brush'], []).append(m_.get('brush_name') or '?')
    names = max(brushes.values(), key=len)
    name = max(sorted(set(names)), key=names.count)
    share = len(names) / n
    ng = [m_['record'].get('load') for m_ in strokes]
    exists = [v for v in ng if v is not None]
    sh_ = np.asarray(_along_lines(p_, 'width'))                  # K-14b: at a brush of tufts — by the lines of the tufts
    len_ = np.asarray(_along_lines(p_, 'length'))
    nk = _angular([q['tilt_val'] for q in p_])
    at_, ch_, by = {}, {}, []
    at_['brush'] = _u_('brush', share)
    ch_['brush'] = (name, round(share, 3))
    by.append(('brush', at_['brush'], f'one brush «{name}» — {100 * share:.0f} %'))
    if exists and len(exists) >= 0.9 * n:
        if all(isinstance(v, (int, float)) for v in exists):
            v = np.asarray(exists, np.float64)
            at_['load'] = _u_('load', _cv(v))
            p10, p90 = np.percentile(v, [10, 90])
            ch_['load'] = (round(float(p10), 3), round(float(p90), 3), round(_cv(v), 3))
            by.append(('load', at_['load'], f'a load of {_ch_(p10)}' + ('' if p90 - p10 < 0.005 else f'–{_ch_(p90)}')))
        else:
            with_ = [str(v) for v in exists]
            frequent = max(sorted(set(with_)), key=with_.count)
            d_ = with_.count(frequent) / len(with_)
            at_['load'] = _u_('brush', d_)
            ch_['load'] = (frequent, round(d_, 3))
            by.append(('load', at_['load'], f'a load of «{frequent}» — {100 * d_:.0f} %'))
    for k_, v in (('width', sh_), ('length', len_)):
        at_[k_] = _u_(k_, _cv(v))
        p10, p50, p90 = np.percentile(v, [10, 50, 90])
        ch_[k_] = (round(float(p10), 1), round(float(p50), 1), round(float(p90), 1), round(_cv(v), 3))
        by.append((k_, at_[k_], f'{k_} {p50:.0f} px' if p90 - p10 < 0.5 else f'{k_} {p10:.0f}–{p90:.0f} px'))
    if nk is not None:
        at_['tilt_val'] = _u_('tilt_val', nk['sigma'])
        ch_['tilt_val'] = (nk['avg'], nk['sigma'])
        by.append(('tilt_val', at_['tilt_val'], f'a tilt of {nk["avg"]:.0f}°±{max(nk["sigma"], 0.0):.0f}°'))
    by = [t_ for t_ in by if t_[1] >= 0.6]
    r, _ = _points(p_)
    tch = float((r < SHORT).mean())
    ch_['shorter_than_1.5_width'] = round(tch, 3)
    if tch >= SHARE_POINTS:                               # M-12: it does not go into the score, as the wiping
        by.append(('points', tch, word_points(tch)))
    vt = float(np.mean([bool(m_.get('wiped')) for m_ in strokes]))
    ch_['wiped'] = round(vt, 3)
    if vt >= WIPED:
        by.append(('wiped', vt, 'wiped before every pass' if vt >= 0.995 else f'wiped before {100 * vt:.0f} % of the passes'))
    return {'stroke_count': n, 'score': round(float(np.mean(list(at_.values()))), 3), 'narrowness': {k_: round(v, 3) for k_, v in at_.items()},
            'narrow_any': [t_[2] for t_ in by], 'narrow_by': sorted(by, key=lambda t_: -t_[1]), 'numbers': ch_}


def _cell_px(meta, cell):
    px = (meta or {}).get('px_on_mm')
    if cell is None:
        return float(CELL_MM * px) if px else float(CELL_PX)
    return float(cell * px) if px else float(cell * CELL_PX / CELL_MM)


def _name_zones(m_):
    return ('subject', str(m_['subject'])) if m_['subject'] is not None else ('layer', str(m_['layer']))


def spots_strokes(strokes, cell_px=CELL_PX, zones=None):
    """The places: the passes of every object (without the mark of an object — of a layer) by the cells `cell_px` (by the
    centre of a pass); a place — a zone × a cell from `SPOT_STROKES` passes. The answer — (the places, the objects, the
    cells): the places — a list of dicts ('subject' or 'layer', 'cell', 'frame' — the passes of the place in the cell,
    x0, y0, x1, y1 px, 'stroke_count', 'score', 'narrowness', 'narrow_any', 'numbers'), the worst first; the objects —
    {(the look, the name): {'stroke_count', 'n_spots', 'worst' (from `THRESHOLD_SPOTS`), 'score' — of the worst place}};
    the cells — the cells of the sheet, each with its worst place (the same dict), the worst first. `zones` — only these
    (the look, the name)."""
    gr = {}
    for m_ in strokes:
        z_ = _name_zones(m_)
        if zones is not None and z_ not in zones:
            continue
        c = _stroke_features(m_)['center']
        k_ = (int(math.floor(c[0] / cell_px)), int(math.floor(c[1] / cell_px)))
        gr.setdefault((z_, k_), []).append(m_)
    s_palitroi = any(m_.get('mix') is not None for m_ in strokes)     # M-1: a sheet with a palette — at a place the share not from the palette

    def spot(mm, k_):
        x0, y0 = k_[0] * cell_px, k_[1] * cell_px
        r_ = np.asarray([_stroke_features(m_)['frame'] for m_ in mm])
        frame = (max(x0, float(r_[:, 0].min())), max(y0, float(r_[:, 1].min())),
                 min(x0 + cell_px, float(r_[:, 2].max())), min(y0 + cell_px, float(r_[:, 3].max())))
        d_ = measure_spots(mm)
        d_.update({'cell': (round(x0), round(y0), round(x0 + cell_px), round(y0 + cell_px)),
                  'frame': tuple(int(round(max(v, 0.0))) for v in frame), 'indexes': [m_['number'] for m_ in mm]})
        col = [m_ for m_ in mm if m_['color'] is not None]
        if s_palitroi and col:
            d_['not_from_palette'] = round(sum(m_.get('mix') is None for m_ in col) / len(col), 3)
        return d_
    spots, subjects = [], {}
    for (z_, k_), mm in gr.items():
        resp_ = subjects.setdefault(z_, {'stroke_count': 0, 'n_spots': 0, 'worst': 0, 'score': None})
        resp_['stroke_count'] += len(mm)
        if len(mm) < SPOT_STROKES:
            continue
        d_ = spot(mm, k_)
        d_[z_[0]] = z_[1]
        spots.append(d_)
        resp_['n_spots'] += 1
        resp_['worst'] += d_['score'] >= THRESHOLD_SPOTS
        resp_['score'] = d_['score'] if resp_['score'] is None else max(resp_['score'], d_['score'])
    key = lambda d_: (-d_['score'], -d_['stroke_count'], d_['cell'][1], d_['cell'][0])
    spots.sort(key=key)
    cells = {}
    for d_ in spots:                                   # a cell of the sheet — with its worst place
        cells.setdefault(d_['cell'], d_)
    return spots, subjects, list(cells.values())


def word_spots(d_):
    """A place in one line: 'the object «background», the frame (x0, y0, x1, y1): N passes, the score — narrow: …'."""
    z_ = f'the object «{d_["subject"]}»' if 'subject' in d_ else f'the layer «{d_["layer"]}»' if 'layer' in d_ else 'a cell of the sheet'
    return (f'{z_}, the frame {tuple(d_["frame"])}: {d_["stroke_count"]} passes, {_ch_(d_["score"])}'
            + (' — ' + ', '.join(d_['narrow_any']) if d_['narrow_any'] else '')
            + (f'; not from the palette {_ch_(100 * d_["not_from_palette"], 0)} %' if d_.get('not_from_palette') else ''))


def _words_points_spots(resp_, unit):
    """M-12: the line 'in points' — the places where from `SHARE_POINTS` of the passes are shorter than `SHORT` of their
    width, the most points first (up to three by their frames); no such places — empty."""
    t_ = sorted((d_ for d_ in resp_.spots if d_['numbers'].get('shorter_than_1.5_width', 0) >= SHARE_POINTS),
               key=lambda d_: (-d_['numbers']['shorter_than_1.5_width'], -d_['stroke_count'], d_['cell'][1], d_['cell'][0]))
    if not t_:
        return ''
    return (f'\nin points (from {100 * SHARE_POINTS:.0f} % of the passes shorter than {_ch_(SHORT, 1)} of their width) — '
            f'{len(t_)} of {len(resp_.spots)} places (the cell {unit}); the most: '
            + '; '.join(f'{"the object «" + d_["subject"] if "subject" in d_ else "the layer «" + d_["layer"]}», the frame '
                        f'{tuple(d_["frame"])} — '
                        f'{100 * d_["numbers"]["shorter_than_1.5_width"]:.0f} % of {d_["stroke_count"]}' for d_ in t_[:3]))


def _words_spots(resp_, cell_mm):
    unit = f'{cell_mm:.0f} mm' if cell_mm else f'{resp_.cell:.0f} px'
    return _words_spots_scores(resp_, unit) + _words_points_spots(resp_, unit)


def _words_spots_scores(resp_, unit):
    worst = [d_ for d_ in resp_.spots if d_['score'] >= THRESHOLD_SPOTS]
    if not resp_.spots:
        return f'there are no places: in no cell of {unit} does the zone (an object, without a mark — a layer) have {SPOT_STROKES} passes'
    if not worst:
        return (f'{len(resp_.spots)} places (an object × a cell of {unit}, from {SPOT_STROKES} passes); from '
                f'{_ch_(THRESHOLD_SPOTS)} — not one, the largest score {_ch_(resp_.spots[0]["score"])}: '
                + word_spots(resp_.spots[0]))
    ch_ = [f'places (an object × a cell of {unit}, from {SPOT_STROKES} passes): {len(resp_.spots)}, of them from '
        f'{_ch_(THRESHOLD_SPOTS)} — {len(worst)}; the worst:']
    ch_ += [f'  {i}. ' + word_spots(d_) for i, d_ in enumerate(worst[:SPOTS], 1)]
    zones = sorted(((z_, v) for z_, v in resp_.subjects.items() if v['worst']), key=lambda t: (-t[1]['worst'], -t[1]['stroke_count']))
    ch_.append('by the zones — the places from the threshold out of the places: '
             + ', '.join(f'{z_[1]} {v["worst"]}/{v["n_spots"]}' for z_, v in zones[:12])
             + (f' and {len(zones) - 12} more' if len(zones) > 12 else ''))
    return '\n'.join(ch_)


def _words_mixes(strokes, zone_count=12):
    """M-1: the line 'the mixes by the zones' — at every zone (an object, without a mark — a layer) the mixes and the
    share not from the palette."""
    gr = {}
    for m_ in strokes:
        gr.setdefault(_name_zones(m_), []).append(m_)
    if not any(m_.get('mix') is not None for m_ in strokes):
        return ('\nmixes by the zones: there is no palette — every pass with paint is not from the palette'
                if any(m_['color'] is not None for m_ in strokes) else '')
    ch_ = []
    for z_, mm in sorted(gr.items(), key=lambda t: -len(t[1])):
        with_ = _mixes(mm)
        if with_ is not None:
            ch_.append(f'{z_[1]} {with_["mix_count"]} (not from the palette {_ch_(100 * with_["not_from_palette"], 0)} %)')
    if not ch_:
        return ''
    return ('\nmixes by the zones: ' + ', '.join(ch_[:zone_count])
            + (f' and {len(ch_) - zone_count} more' if len(ch_) > zone_count else ''))


def map_spots(resp_, path, background=None, size=1600):
    """PNG: the sheet (the background — the sRGB (H, W, 3) of the canvas; without it — grey), the cells of the sheet
    tinted by the score of their worst place (from 0.4 — yellow towards red), the places from `THRESHOLD_SPOTS` — by
    frames, the worst `SPOTS` — thicker and by numbers, as in the words. The answer — an array of uint8."""
    from PIL import Image, ImageDraw
    from .eye import _font
    SH_, V_ = resp_.canvas_size
    k = min(1.0, float(size) / max(SH_, V_))
    sh_, in_ = max(1, int(round(SH_ * k))), max(1, int(round(V_ * k)))
    if background is None:
        base = Image.new('RGB', (sh_, in_), (128, 128, 128))
    else:
        base = Image.fromarray(np.clip(np.asarray(background) + 0.5, 0, 255).astype(np.uint8)).resize((sh_, in_), Image.LANCZOS)
    base = Image.blend(base, Image.new('RGB', (sh_, in_), (255, 255, 255)), 0.35)
    layer = Image.new('RGBA', (sh_, in_), (0, 0, 0, 0))
    d_ = ImageDraw.Draw(layer)
    for c in resp_.cells:
        t = (c['score'] - 0.4) / (1.0 - 0.4)
        if t <= 0:
            continue
        x0, y0, x1, y1 = (v * k for v in c['cell'])
        d_.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(255, int(200 * (1 - t)), 0, int(15 + 65 * t)))
    base = Image.alpha_composite(base.convert('RGBA'), layer).convert('RGB')
    d_ = ImageDraw.Draw(base)
    font = _font(max(12, int(round(in_ / 40))))
    worst = [m_ for m_ in resp_.spots if m_['score'] >= THRESHOLD_SPOTS]
    for i, m_ in enumerate(worst):
        x0, y0, x1, y1 = (v * k for v in m_['frame'])
        d_.rectangle((x0, y0, x1, y1), outline=(200, 0, 0) if i < SPOTS else (150, 40, 0), width=4 if i < SPOTS else 1)
    for i, m_ in enumerate(worst[:SPOTS], 1):
        x0, y0 = m_['frame'][0] * k, m_['frame'][1] * k
        d_.rectangle((x0 + 2, y0 + 2, x0 + 4 + font.getlength(str(i)), y0 + 4 + font.size), fill=(200, 0, 0))
        d_.text((x0 + 3, y0 + 2), str(i), fill=(255, 255, 255), font=font)
    if path is not None:
        base.save(os.path.expanduser(str(path)))
    return np.asarray(base)


def sameness(journal, subject=None, stage=None, region=None, strokes=None, layer=None, sample=None, path=None,
                cell=None, background=None):
    """K-12: the mirror of the sameness of a zone of the journal (the path .jsonl, rows or bytes). The zone — an object, a
    stage, a layer, a region (the centre of a pass in (x0, y0, x1, y1)), the passes (the numbers of the rows of the journal
    or the rows themselves as dicts); not given — the whole journal. `sample` — a `Sameness` of the zone of the sample (or
    a dict of the same selections over this journal) or the measure of the manner of a picture (`manner.measure`,
    `h.manner(…, sample=…)`, K-4: the tilt, the length of the hatch and the width of a pass — by the picture): by how many
    times it has more variants. The answer — a `Sameness`.
    Without a selection of an object, a stage, a layer and passes (a region — you may) — and with an address: `spots` —
    every object (without a mark — a layer) by the cells of the sheet of `cell` mm (without it — `CELL_MM`), the worst
    first, with the frame, the score and the words about what is narrow (`measure_spots`); `subjects` — by the zones: the
    places and the worst ones; `cells` — the cells of the sheet with their worst place; `map_` — a PNG map
    (`map_spots`, the background — the sRGB of the canvas); the worst places — also in `words`."""
    meta = {}
    if strokes is not None and len(strokes) and isinstance(next(iter(strokes)), dict):
        all_items = strokes_journal([json.dumps(z_, ensure_ascii=False) for z_ in strokes], meta=meta)
        indexes = None
    else:
        all_items = strokes_journal(journal, meta=meta)
        indexes = strokes
    zone = ', '.join(f'{k_} {v}' for k_, v in (('subject', subject), ('stage', stage), ('layer', layer), ('region', region))
                     if v is not None)
    if isinstance(sample, dict):
        sample = report(select(all_items, **sample), ', '.join(f'{k_} {v}' for k_, v in sample.items()))
    zone_strokes = select(all_items, subject, stage, layer, region, indexes)
    resp_ = report(zone_strokes, zone, sample, meta.get('px_on_mm'))
    if subject is None and stage is None and layer is None and strokes is None:
        resp_.cell = _cell_px(meta, cell)
        resp_.spots, resp_.subjects, resp_.cells = spots_strokes(zone_strokes, resp_.cell)
        resp_.words += '.\n' + _words_spots(resp_, cell or (CELL_MM if meta.get('px_on_mm') else None))
        resp_.words += _words_mixes(zone_strokes)
        if path is not None:
            r_ = meta.get('canvas')
            if r_ is None:
                xs = [_stroke_features(m_)['frame'] for m_ in zone_strokes] or [(0, 0, 1, 1)]
                r_ = (int(max(r[2] for r in xs)) + 1, int(max(r[3] for r in xs)) + 1)
            resp_.canvas_size = r_
            resp_.map_ = map_spots(resp_, path, background)
    elif path is not None or cell is not None:
        raise ValueError('sameness: path= and cell= — at the mirror without a selection (the places over the whole sheet or region)')
    return resp_


def regularity(journal, subject=None, stage=None, region=None, strokes=None, layer=None):
    """B-9: the measure of the regularity of a zone of the journal (the selection — as at `sameness`) — a dict of
    `regularity_strokes`."""
    return sameness(journal, subject, stage, region, strokes, layer).regularity
