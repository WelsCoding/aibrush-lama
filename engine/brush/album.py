"""Mn-3: the album of a sample — the most unlike places of the picture close up, ×2, under each one — the numbers of the
measure of that place and its address.

A place — a cell of the snapshot `FRAME` px (smaller — if the cells otherwise do not make `SPOTS`). How the cells differ is
taken from the ready measure (`_signs`): edges, strokes, the tone in a blot, the paint. Places — one per kind (`_unlike`),
from the cells that are not on the border of two masses (`_whole`).

The numbers under a crop — the measure of the same px, the same as in `measure(picture, px, region=address)` (`_spot`), and
not a piece of the common one: the measure sorts a large snapshot into fine levels by tiles, and outside the tiles there are
no fine strokes in it. The places are counted all at once, by processes. With a canvas beside it — the same place of the
canvas: the same share of the frame, the crop — the same share of the long side of the picture. There are no random
numbers; the canvas and the measures are only read. There are no recipes and no "looks alike": the picture, the numbers,
the address."""
import math
import multiprocessing
import os

import numpy as np

from . import eye
from . import analysis as R_

FRAME = 145                # px of the snapshot: the side of a crop; ×2 — a panel of 290 px, four in a row — a sheet of 1200 px
BAND_PAIRS = 0.55        # the share of the height of the crop: with a canvas beside it — the middle band of a place, two pairs in a row, three rows
FRAME_MIN = 48             # px: the crop is not cut finer — let there be fewer places
INCREASE = 2
SPOTS = 8                  # places of the sample; with a canvas beside it — `PAIRS`
PAIRS = 6
INT = 0.7               # the share of the cells the places are taken from (`_whole`)
PROCESSES = 8
FONT, STR = 12, 6      # px and lines of the caption under a crop


class Album:
    """The answer of `measure(…).album()` and `c.manner(…).album()`: `sheet` — a PNG array (H, W, 3); `spots` — dicts 'address'
    (x0, y0, x1, y1) in px of the picture, 'measure_' — the numbers of the place (`_spot`: 'strokes_analysis', 'blot_edges',
    'tone_in_blot', 'edges', 'directions'), with a canvas — 'canvas': {'address' in px of the canvas, 'measure_'}; `words` —
    the same as a string (print)."""
    __slots__ = ('sheet', 'spots', 'words')

    def __repr__(self):
        return self.words


# ---------------------------------------------------------------- places

def _grid(V_, SH_, frame, n_spots):
    """The cells of the snapshot: [(x0, y0, x1, y1)] — each `frame` px, half a crop apart, from edge to edge; if there are fewer
    of them than twice `spots` — the crop is smaller (not smaller than `FRAME_MIN`): places half a crop apart do not fit
    side by side."""
    k_ = 1.0
    while True:
        sh_, in_ = min(int(frame * k_), SH_), min(int(frame * k_), V_)
        if (SH_ // sh_) * (V_ // in_) >= 2 * n_spots or frame * k_ * 0.95 < FRAME_MIN:
            break
        k_ *= 0.95
    x, y = ([int(round(v)) for v in np.linspace(0, N - n, 2 * (N // n) - 1)] for N, n in ((SH_, sh_), (V_, in_)))
    return [(a, b, a + sh_, b + in_) for b in y for a in x]


def _signs(m_, cells):
    """A cell is a row: (the groups by columns, the numbers). Edges: the share of the place and the share of the hard ones;
    strokes: how many large ones, the length to the width, the direction (the doubled angle with the weight of the order),
    the order; the tone in a blot p50 and p90; the paint — the mean L, a, b (places of one paint and one texture — one place,
    an even sky and an even wall — different ones)."""
    from .manner import WORKING
    a = m_.arrays
    s = WORKING / m_.px_on_mm                                      # px of the snapshot -> px of the count
    r_ = a['analysis']
    resp_ = r_['areas']
    all_ = {at_['k'] for at_ in r_['levels'] if not at_['tiles']}        # levels sorted over the whole snapshot: the cells are comparable
    take = r_['strokes'] & np.isin(resp_['level'], sorted(all_))
    ox, oy = resp_['x'][take], resp_['y'][take]
    ksh = np.log(np.maximum(resp_['length'][take] / np.maximum(resp_['width'][take], 1e-6), 1.0))
    rows = []
    snapshot = a['snapshot']
    hard, soft, tone, θ, with_, step = (a[and_] for and_ in ('hard', 'soft', 'tone_in_blot', 'direction', 'order_', 'step'))
    kk = tone.shape[0] / hard.shape[0]

    def cut(b, x0, y0, x1, y1, m0):
        i0, j0 = min(int(y0 / m0), b.shape[0] - 1), min(int(x0 / m0), b.shape[1] - 1)
        return b[i0:max(int(math.ceil(y1 / m0)), i0 + 1), j0:max(int(math.ceil(x1 / m0)), j0 + 1)]

    for x0, y0, x1, y1 in cells:
        r4 = (x0 * s, y0 * s, x1 * s, y1 * s)
        zh_, mg = cut(hard, *r4, kk), cut(soft, *r4, kk)
        t_ = cut(tone, *r4, 1.0)[::4, ::4]                          # the map is blurred onto a blot of 4 mm: a sample per mm is enough
        g_, p_ = np.radians(cut(θ, *r4, step)), cut(with_, *r4, step)
        here = (ox >= x0) & (ox < x1) & (oy >= y0) & (oy < y1)
        rows.append((zh_.mean() + mg.mean(), zh_.sum() / max(zh_.sum() + mg.sum(), 1),
                     here.sum(), np.median(ksh[here]) if here.any() else 0.0,
                     (p_ * np.cos(2 * g_)).mean(), (p_ * np.sin(2 * g_)).mean(), p_.mean(),
                     np.median(t_), np.percentile(t_, 90),
                     *eye.oklab(snapshot[y0:y1, x0:x1].mean((0, 1))[None, None])[0, 0]))
    return np.array(rows, np.float64), np.array([0, 0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3])


def _whole(m_, cells):
    """Which cells show one place and not the border of two: the paint of the quarters of a cell differs no more than in half of
    the cells of the picture."""
    sn = m_.arrays['snapshot']
    r_ = []
    for x0, y0, x1, y1 in cells:
        xs, ys = (x0 + x1) // 2, (y0 + y1) // 2
        q = np.array([[sn[a:b, c:d].mean((0, 1)) for c, d in ((x0, xs), (xs, x1))] for a, b in ((y0, ys), (ys, y1))])
        r_.append(np.sqrt(((eye.oklab(q) - eye.oklab(q).mean((0, 1))) ** 2).sum(-1)).max())
    return np.array(r_) <= np.quantile(r_, INT)


def _unlike(numbers, groups, cells, n_spots, whole):
    """The numbers of the cells — one per kind of place: the columns as ranks 0–1, the groups of signs — with equal weight. The
    start — the most unlike ones (the first is the farthest of all from the middle, the next — the farthest from the taken
    ones without covering them); then the cells are divided among them, and a place — the middle of its kind (the cell
    closest of all to the rest of its cells), until it converges: the outermost cell of a picture is usually the border of
    two objects, not a kind of place. The places do not cover each other."""
    r_ = []
    for v in numbers.T:                                             # the rank 0–1, for equal ones — the middle
        _, and_, n = np.unique(np.round(v, 6), return_inverse=True, return_counts=True)
        r_.append(((np.cumsum(n) - 0.5 * (n - 1)) / len(v))[and_])
    r_ = np.stack(r_, 1)
    r_ /= np.sqrt(np.bincount(groups)[groups])
    x0, y0, x1, y1 = np.array(cells).T
    apart = lambda j: (x0 >= x1[j]) | (x1 <= x0[j]) | (y0 >= y1[j]) | (y1 <= y0[j])
    D = np.sqrt(((r_[:, None] - r_[None]) ** 2).sum(-1))
    can = np.ones(len(r_), bool)
    until, taken_count = np.sqrt(((r_ - np.median(r_, 0)) ** 2).sum(1)), []
    while len(taken_count) < n_spots and can.any():
        int_ = can & whole                                    # no whole ones without an overlap are left — any one
        j = int(np.where(int_ if int_.any() else can, until, -1.0).argmax())
        until = D[j] if not taken_count else np.minimum(until, D[j])
        taken_count.append(j)
        can &= apart(j)
    for _ in range(50):
        kind = D[:, taken_count].argmin(1)
        was = list(taken_count)
        for n in range(len(taken_count)):
            can = np.logical_and.reduce([apart(j) for k, j in enumerate(taken_count) if k != n]) if len(taken_count) > 1 else np.ones(len(r_), bool)
            owns = kind == n
            can &= whole
            taken_count[n] = int(np.where(owns & can, D[:, owns].sum(1), np.inf).argmin()) if (owns & can).any() else taken_count[n]
        if taken_count == was:
            break
    how_much = np.bincount(D[:, taken_count].argmin(1), minlength=len(taken_count))
    return [taken_count[n] for n in np.argsort(-how_much, kind='stable')]


# ---------------------------------------------------------------- the numbers of a place

def _spot(snapshot, px_on_mm, limit, side, window):
    """The numbers of a piece of the snapshot — the same as `measure` of that piece: the strokes by the sorting and their shape,
    the edges of the blots, the tone in a blot, the edges, the directions (a piece finer than the window — None)."""
    from . import manner as M_
    rgb = M_._to_working(snapshot.astype(np.float64), px_on_mm)
    L = eye._L(eye.oklab(rgb)[..., 0])
    strokes, edges_blots, _ = M_._analysis(snapshot, px_on_mm, limit, side)
    return {'strokes_analysis': strokes, 'blot_edges': edges_blots,
            'tone_in_blot': M_._tone_in_blot(L)[1], 'edges': M_._edges_spots(L, px_on_mm)[0],
            'directions': M_._directions(L, window * M_.WORKING)[0] if min(rgb.shape[:2]) >= window * M_.WORKING else None}


def _task(but_):
    return _spot(*but_)


def _at_once(tasks, cores=None):
    """`_spot` of every task: by processes (no more than `PROCESSES`, the cores and the tasks), in a worker process — one after
    another."""
    n = min(cores or PROCESSES, PROCESSES, len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1,
            len(tasks))
    if n < 2 or multiprocessing.current_process().daemon or 'fork' not in multiprocessing.get_all_start_methods():
        return [_task(but_) for but_ in tasks]
    with multiprocessing.get_context('fork').Pool(n) as pool:
        return pool.map(_task, tasks, chunksize=1)


def _piece(m_, cell):
    x0, y0, x1, y1 = cell
    return (m_.arrays['snapshot'][y0:y1, x0:x1], m_.px_on_mm, m_.from_where['limit'], m_.from_where['side'], m_.from_where['window'])


# ---------------------------------------------------------------- captions and the sheet

def _signature(num, address, ch_, px_on_mm):
    """The lines of the caption under a crop."""
    from .manner import _ch_
    r_, k_, t_, n_ = ch_['strokes_analysis'], ch_['edges'], ch_['tone_in_blot'], ch_['directions']
    tr = lambda v: '–'.join(_ch_(v[and_]) for and_ in ('p10', 'p50', 'p90'))
    x0, y0, x1, y1 = address
    percent = lambda v: f'{_ch_(100 * v, 0)} %'
    with_ = [f'{num}. x {x0}–{x1}, y {y0}–{y1} · {_ch_((x1 - x0) / px_on_mm, 0)}×{_ch_((y1 - y0) / px_on_mm, 0)} mm',
         f'strokes {r_["stroke_count"]}, per dm² {_ch_(r_["per_dm2"], 0)}; stretches {percent(r_["shares"]["stretches"])}' if r_['stroke_count'] else 'no strokes are seen',
         f'without strokes {_ch_(100 * r_["no_strokes"], 0)} %; edges {_ch_(100 * k_["share"], 0)} %'
         + (f', hard ones {_ch_(100 * k_["hard_share"], 0)} %' if k_['hard_share'] is not None else '')]
    if r_['word'] is None:
        with_.append(f'width {tr(r_["width"])}, length {tr(r_["length"])} mm')
    else:
        with_.append('the size is not a number: ' + (f'fewer than {R_.LITTLE_STROKES} whole strokes' if r_['word'].startswith('whole strokes') else
                                        'strokes are few' if r_['word'].startswith('the size rests') else 'the picture is finer elsewhere'))
    f_ = r_['shape']
    if f_ is not None:
        with_.append(f'entry {_ch_(f_["entry"]["length"]["p50"])}, exit {_ch_(f_["convergence"]["length"]["p50"])} wide, narrowed '
                 f'{_ch_(100 * f_["entry"]["narrowed"], 0)} and {_ch_(100 * f_["convergence"]["narrowed"], 0)} %')
    else:
        with_.append('the shape is not a number: ' + (f'fewer than {R_.LITTLE_STROKES} visible ends' if r_['shape_word'].startswith('passes with visible ends') else
                                       'the picture is finer elsewhere'))
    with_.append(f'tone in a blot {_ch_(t_["p10"])}–{_ch_(t_["p50"])}–{_ch_(t_["p90"])} L')
    if n_ is not None and n_['main']:
        with_[-1] += f'; the course {n_["main"][0][0]}° — {_ch_(100 * n_["main"][0][1], 0)} %'
    return with_


def _line(num, d_):
    """A place — as a line of the report: the full words of the measure."""
    from .manner import _ch_, _words_analysis

    def one(address, ch_):
        t_, k_, n_ = ch_['tone_in_blot'], ch_['edges'], ch_['directions']
        dir_ = f'; the direction {n_["main"][0][0]}°±15 — {_ch_(100 * n_["main"][0][1], 0)} %' if n_ and n_['main'] else ''
        return (f'{tuple(address)} px: {_words_analysis(ch_["strokes_analysis"], ch_["blot_edges"])}; tone in a blot {_ch_(t_["p50"])} L; '
                f'edges {_ch_(100 * k_["share"], 0)} % of the place{dir_}')
    with_ = f'{num}. {one(d_["address"], d_["measure"])}'
    if 'canvas' in d_:
        with_ += f'\n   canvas {one(d_["canvas"]["address"], d_["canvas"]["measure"])}'
    return with_


def _transfer(journal_rows, font, width):
    """The lines no wider than `width` px: a long one — wrapped at the words."""
    result = []
    for with_ in journal_rows:
        t_ = ''
        for sl in with_.split(' '):
            p_ = f'{t_} {sl}' if t_ else sl
            if t_ and font.getlength(p_) > width:
                result.append(t_)
                p_ = sl
            t_ = p_
        result.append(t_)
    return result


def _sheet(boxes, header, in_row, panel, path):
    """The boxes [(crop, caption)] `in_row` to a row under the header; a crop — in `panel` (w, h) px, the caption — under it."""
    from PIL import Image, ImageDraw
    font, field, row_iter = eye._font(FONT), 8, FONT + 2
    sh_, in_ = panel
    signatures = [_transfer(p_, font, sh_) for _, p_ in boxes]
    low_side = row_iter * max(STR, *(len(p_) for p_ in signatures)) + 4
    W = in_row * (sh_ + field) + field
    top = _transfer([header], font, W - 2 * field)
    y0 = row_iter * len(top) + 6
    rows = math.ceil(len(boxes) / in_row)
    sheet = Image.new('RGB', (W, y0 + rows * (in_ + low_side)), (255, 255, 255))
    d_ = ImageDraw.Draw(sheet)
    for i, with_ in enumerate(top):
        d_.text((field, 2 + i * row_iter), with_, fill=(0, 0, 0), font=font)
    for i, ((crop, _), p_) in enumerate(zip(boxes, signatures)):
        x, y = field + i % in_row * (sh_ + field), y0 + i // in_row * (in_ + low_side)
        im = Image.fromarray(crop)
        k = min(sh_ / im.width, in_ / im.height)
        # a whole increase — by repeating px, without invented halftones between them
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))),
                       Image.NEAREST if abs(k - round(k)) < 1e-9 else Image.LANCZOS)
        sheet.paste(im, (x, y))
        for j, with_ in enumerate(p_):
            d_.text((x, y + in_ + 1 + j * row_iter), with_, fill=(0, 0, 0), font=font)
    if path is not None:
        sheet.save(os.path.expanduser(str(path)))
    return np.asarray(sheet)


# ---------------------------------------------------------------- the album

def album(m_, canvas=None, path=None, n_spots=None, cores=None):
    """The album of the measure `m_` (`Measure`): up to `n_spots` of the most unlike places ×2 with the numbers and the address,
    as one PNG (`path`); `canvas` — a `Measure` of the canvas: the same places of it beside (the same share of the measured
    frame, the crop — the same share of the long side of the picture)."""
    from .manner import _ch_
    n_spots = int(n_spots or (PAIRS if canvas is not None else SPOTS))
    if n_spots < 1:
        raise ValueError(f'album: n_spots={n_spots} — at least one is needed')
    snapshot = m_.arrays['snapshot']
    V_, SH_ = snapshot.shape[:2]
    cells = _grid(V_, SH_, FRAME, SPOTS)
    taken_count = [cells[j] for j in _unlike(*_signs(m_, cells), cells, max(n_spots, SPOTS), _whole(m_, cells))][:n_spots]
    if canvas is not None:                                         # the same places as without a canvas — their middle band
        taken_count = [(x0, (y0 + y1 - p_) // 2, x1, (y0 + y1 - p_) // 2 + p_) for x0, y0, x1, y1 in taken_count
                 for p_ in [max(int(round((y1 - y0) * BAND_PAIRS)), 1)]]
    tasks = [_piece(m_, kl) for kl in taken_count]
    owns = []
    if canvas is not None:
        entry, shh = canvas.arrays['snapshot'].shape[:2]
        k = canvas.from_where['side'] / m_.from_where['side']         # the crop — the same share of the long side of the picture
        for x0, y0, x1, y1 in taken_count:
            sh_, in_ = (int(round(min(max(a * k, 16), n))) for a, n in ((x1 - x0, shh), (y1 - y0, entry)))
            x = int(round(min(max((x0 + x1) / 2 / SH_ * shh - sh_ / 2, 0), shh - sh_)))
            y = int(round(min(max((y0 + y1) / 2 / V_ * entry - in_ / 2, 0), entry - in_)))
            owns.append((x, y, x + sh_, y + in_))
        tasks += [_piece(canvas, kl) for kl in owns]
    numbers = _at_once(tasks, cores)

    def where(measure_, kl):
        ox, oy = measure_.from_where['angle']
        return (kl[0] + ox, kl[1] + oy, kl[2] + ox, kl[3] + oy)

    but_ = Album()
    but_.spots, boxes = [], []
    for i, kl in enumerate(taken_count):
        d_ = {'address': where(m_, kl), 'measure': numbers[i]}
        boxes.append((snapshot[kl[1]:kl[3], kl[0]:kl[2]], _signature(i + 1, d_['address'], d_['measure'], m_.px_on_mm)))
        if canvas is not None:
            kl = owns[i]
            d_['canvas'] = {'address': where(canvas, kl), 'measure': numbers[len(taken_count) + i]}
            boxes.append((canvas.arrays['snapshot'][kl[1]:kl[3], kl[0]:kl[2]],
                           _signature(f'{i + 1} canvas', d_['canvas']['address'], d_['canvas']['measure'], canvas.px_on_mm)))
        but_.spots.append(d_)
    w, h = taken_count[0][2] - taken_count[0][0], taken_count[0][3] - taken_count[0][1]
    header = (f'{m_.what} {_ch_(m_.size[0], 0)}×{_ch_(m_.size[1], 0)} mm, {SH_}×{V_} px ({_ch_(m_.px_on_mm, 2)} px/mm): spots {len(taken_count)}, one per kind '
             f'(edges, strokes, tone in a blot, paint), ×{INCREASE}; the numbers — the measure of the place itself, the address — px of the picture')
    r_ = m_['strokes_analysis']
    tr = lambda v: '–'.join(_ch_(v[and_]) for and_ in ('p10', 'p50', 'p90'))
    header += ('. The whole picture: the size of a stroke is not a number' if r_['word'] is not None else
              f'. The whole picture: a stroke {tr(r_["width"])} wide, {tr(r_["length"])} mm long (p10–p50–p90)')
    if canvas is not None:
        header += (f'. To the right — the same place of the canvas: the same share of the frame, the crop — the same share of the long side (×{_ch_(w * INCREASE / (owns[0][2] - owns[0][0]), 2)}), '
                  f'the address — px of the canvas')
    but_.sheet = _sheet(boxes, header, 4, (w * INCREASE, h * INCREASE), path)
    but_.words = '\n'.join([header] + [_line(i + 1, d_) for i, d_ in enumerate(but_.spots)])
    return but_
