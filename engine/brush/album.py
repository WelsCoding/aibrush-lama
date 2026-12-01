"""Мн-3: альбом образца — самые непохожие места картинки вблизи, ×2, под каждым — числа мерки этого места и его адрес.

Место — клетка снимка `КАДР` px (меньше — если клеток иначе не хватает на `МЕСТ`). Чем клетки отличаются, берётся из готовой
мерки (`_признаки`): края, мазки, тон в пятне, краска. Места — по одному на вид (`_непохожие`), из клеток, что не на границе
двух масс (`_цельно`).

Числа под кропом — мерка тех же px, та же, что у `мерка(картинка, px, область=адрес)` (`_место`), а не кусок общей: большой
снимок мерка разбирает мелкими уровнями по плиткам, и вне плиток мелких мазков в ней нет. Места считаются разом процессами.
С холстом рядом — то же место холста: та же доля рамки, кадр — та же доля длинной стороны картины. Случайных чисел нет;
холст и мерки только читаются. Рецептов и оценок «похоже» нет: картинка, числа, адрес."""
import math
import multiprocessing
import os

import numpy as np

from . import eye
from . import analysis as R_

FRAME = 145                # px снимка: сторона кропа; ×2 — 290 px панели, по четыре в ряд — лист 1200 px
BAND_PAIRS = 0.55        # доля высоты кадра: с холстом рядом — средняя полоса места, две пары в ряд, три ряда
FRAME_MIN = 48             # px: мельче кадр не режется — пусть мест будет меньше
INCREASE = 2
SPOTS = 8                  # мест образца; с холстом рядом — `ПАР`
PAIRS = 6
INT = 0.7               # доля клеток, из которых берутся места (`_цельно`)
PROCESSES = 8
FONT, STR = 12, 6      # px и строк подписи под кропом


class Album:
    """Ответ `мерка(…).альбом()` и `х.манера(…).альбом()`: `лист` — PNG-массив (В, Ш, 3); `места` — словари 'address' (x0, y0, x1, y1)
    в px картинки, 'measure_' — числа места (`_место`: 'мазки разбором', 'края пятен', 'tone_in_patch', 'edges', 'directions'), с
    холстом — 'canvas': {'address' в px холста, 'measure_'}; `слова` — то же строкой (print)."""
    __slots__ = ('sheet', 'spots', 'words')

    def __repr__(self):
        return self.words


# ---------------------------------------------------------------- места

def _grid(V_, SH_, frame, n_spots):
    """Клетки снимка: [(x0, y0, x1, y1)] — кадром `кадр` px через полкадра, от края до края; впритык их меньше
    `мест` вдвое — кадр мельче (не мельче `КАДР_МИН`): места через полкадра впритык не ложатся."""
    k_ = 1.0
    while True:
        sh_, in_ = min(int(frame * k_), SH_), min(int(frame * k_), V_)
        if (SH_ // sh_) * (V_ // in_) >= 2 * n_spots or frame * k_ * 0.95 < FRAME_MIN:
            break
        k_ *= 0.95
    x, y = ([int(round(v)) for v in np.linspace(0, N - n, 2 * (N // n) - 1)] for N, n in ((SH_, sh_), (V_, in_)))
    return [(a, b, a + sh_, b + in_) for b in y for a in x]


def _signs(m_, cells):
    """Клетка — строка: (группы по столбцам, числа). Края: доля места и доля жёстких; мазки: сколько крупных, длина к ширине,
    направление (удвоенный угол с весом порядка), порядок; тон в пятне p50 и p90; краска — средняя L, a, b (места одной
    краски и одной фактуры — одно место, ровное небо и ровная стена — разные)."""
    from .manner import WORKING
    a = m_.arrays
    s = WORKING / m_.px_on_mm                                      # px снимка -> px счёта
    r_ = a['analysis']
    resp_ = r_['areas']
    all_ = {at_['k'] for at_ in r_['levels'] if not at_['tiles']}        # уровни, разобранные на всём снимке: клетки сравнимы
    take = r_['strokes'] & np.isin(resp_['level'], sorted(all_))
    ox, oy = resp_['x'][take], resp_['y'][take]
    ksh = np.log(np.maximum(resp_['length'][take] / np.maximum(resp_['width'][take], 1e-6), 1.0))
    rows = []
    snapshot = a['snapshot']
    hard, soft, tone, θ, with_, step = (a[and_] for and_ in ('hard', 'soft', 'tone_in_blot', 'direction', 'poryadok', 'step'))
    kk = tone.shape[0] / hard.shape[0]

    def cut(b, x0, y0, x1, y1, m0):
        i0, j0 = min(int(y0 / m0), b.shape[0] - 1), min(int(x0 / m0), b.shape[1] - 1)
        return b[i0:max(int(math.ceil(y1 / m0)), i0 + 1), j0:max(int(math.ceil(x1 / m0)), j0 + 1)]

    for x0, y0, x1, y1 in cells:
        r4 = (x0 * s, y0 * s, x1 * s, y1 * s)
        zh_, mg = cut(hard, *r4, kk), cut(soft, *r4, kk)
        t_ = cut(tone, *r4, 1.0)[::4, ::4]                          # карта размыта на пятно 4 мм: хватает отсчёта на мм
        g_, p_ = np.radians(cut(θ, *r4, step)), cut(with_, *r4, step)
        here = (ox >= x0) & (ox < x1) & (oy >= y0) & (oy < y1)
        rows.append((zh_.mean() + mg.mean(), zh_.sum() / max(zh_.sum() + mg.sum(), 1),
                     here.sum(), np.median(ksh[here]) if here.any() else 0.0,
                     (p_ * np.cos(2 * g_)).mean(), (p_ * np.sin(2 * g_)).mean(), p_.mean(),
                     np.median(t_), np.percentile(t_, 90),
                     *eye.oklab(snapshot[y0:y1, x0:x1].mean((0, 1))[None, None])[0, 0]))
    return np.array(rows, np.float64), np.array([0, 0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3])


def _whole(m_, cells):
    """Какие клетки показывают одно место, а не границу двух: краска четвертей клетки разошлась не больше, чем у половины
    клеток картины."""
    sn = m_.arrays['snapshot']
    r_ = []
    for x0, y0, x1, y1 in cells:
        xs, ys = (x0 + x1) // 2, (y0 + y1) // 2
        q = np.array([[sn[a:b, c:d].mean((0, 1)) for c, d in ((x0, xs), (xs, x1))] for a, b in ((y0, ys), (ys, y1))])
        r_.append(np.sqrt(((eye.oklab(q) - eye.oklab(q).mean((0, 1))) ** 2).sum(-1)).max())
    return np.array(r_) <= np.quantile(r_, INT)


def _unlike(numbers, groups, cells, n_spots, whole):
    """Номера клеток — по одной на вид места: столбцы рангами 0–1, группы признаков — с равным весом. Начало — самые непохожие
    (первая дальше всех от середины, следующая — дальше всех от взятых, не кроя их); дальше клетки делятся между ними, и
    место — середина своего вида (клетка, что ближе всех к остальным его клеткам), пока не сойдётся: самая крайняя
    клетка картины — обычно граница двух предметов, а не вид места. Места друг друга не кроют."""
    r_ = []
    for v in numbers.T:                                             # ранг 0–1, у равных — средний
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
        int_ = can & whole                                    # цельных без нахлёста не осталось — любая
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


# ---------------------------------------------------------------- числа места

def _spot(snapshot, px_on_mm, limit, side, window):
    """Числа куска снимка — те же, что `мерка` этого куска: мазки разбором и их форма, края пятен, тон в пятне, края, направления
    (кусок мельче окна — None)."""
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
    """`_место` каждой задачи: процессами (не больше `ПРОЦЕССОВ`, ядер и задач), в процессе-работнике — подряд."""
    n = min(cores or PROCESSES, PROCESSES, len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1,
            len(tasks))
    if n < 2 or multiprocessing.current_process().daemon or 'fork' not in multiprocessing.get_all_start_methods():
        return [_task(but_) for but_ in tasks]
    with multiprocessing.get_context('fork').Pool(n) as pool:
        return pool.map(_task, tasks, chunksize=1)


def _piece(m_, cell):
    x0, y0, x1, y1 = cell
    return (m_.arrays['snapshot'][y0:y1, x0:x1], m_.px_on_mm, m_.from_where['limit'], m_.from_where['side'], m_.from_where['window'])


# ---------------------------------------------------------------- подписи и лист

def _signature(num, address, ch_, px_on_mm):
    """Строки подписи под кропом."""
    from .manner import _ch_
    r_, k_, t_, n_ = ch_['strokes_analysis'], ch_['edges'], ch_['tone_in_blot'], ch_['directions']
    tr = lambda v: '–'.join(_ch_(v[and_]) for and_ in ('p10', 'p50', 'p90'))
    x0, y0, x1, y1 = address
    percent = lambda v: f'{_ch_(100 * v, 0)} %'
    with_ = [f'{num}. x {x0}–{x1}, y {y0}–{y1} · {_ch_((x1 - x0) / px_on_mm, 0)}×{_ch_((y1 - y0) / px_on_mm, 0)} мм',
         f'мазков {r_["stroke_count"]}, на дм² {_ch_(r_["per_dm2"], 0)}; протяжек {percent(r_["shares"]["stretches"])}' if r_['stroke_count'] else 'мазков не видно',
         f'без мазков {_ch_(100 * r_["no_strokes"], 0)} %; края {_ch_(100 * k_["share"], 0)} %'
         + (f', жёстких {_ch_(100 * k_["hard_share"], 0)} %' if k_['hard_share'] is not None else '')]
    if r_['word'] is None:
        with_.append(f'ширина {tr(r_["width"])}, длина {tr(r_["length"])} мм')
    else:
        with_.append('размер не числом: ' + (f'целых мазков меньше {R_.LITTLE_STROKES}' if r_['word'].startswith('integer') else
                                        'мазков мало' if r_['word'].startswith('размер держится') else 'на снимке мельче другой'))
    f_ = r_['shape']
    if f_ is not None:
        with_.append(f'вход {_ch_(f_["entry"]["length"]["p50"])}, сход {_ch_(f_["convergence"]["length"]["p50"])} шир., сужен '
                 f'{_ch_(100 * f_["entry"]["narrowed"], 0)} и {_ch_(100 * f_["convergence"]["narrowed"], 0)} %')
    else:
        with_.append('форма не числом: ' + (f'концов видно меньше {R_.LITTLE_STROKES}' if r_['shape_word'].startswith('stroke_count') else
                                       'на снимке мельче другая'))
    with_.append(f'тон в пятне {_ch_(t_["p10"])}–{_ch_(t_["p50"])}–{_ch_(t_["p90"])} L')
    if n_ is not None and n_['main']:
        with_[-1] += f'; ход {n_["main"][0][0]}° — {_ch_(100 * n_["main"][0][1], 0)} %'
    return with_


def _line(num, d_):
    """Место — строкой отчёта: полные слова мерки."""
    from .manner import _ch_, _words_analysis

    def one(address, ch_):
        t_, k_, n_ = ch_['tone_in_blot'], ch_['edges'], ch_['directions']
        dir_ = f'; направление {n_["main"][0][0]}°±15 — {_ch_(100 * n_["main"][0][1], 0)} %' if n_ and n_['main'] else ''
        return (f'{tuple(address)} px: {_words_analysis(ch_["strokes_analysis"], ch_["blot_edges"])}; тон в пятне {_ch_(t_["p50"])} L; '
                f'края {_ch_(100 * k_["share"], 0)} % места{dir_}')
    with_ = f'{num}. {one(d_["address"], d_["measure"])}'
    if 'canvas' in d_:
        with_ += f'\n   холст {one(d_["canvas"]["address"], d_["canvas"]["measure"])}'
    return with_


def _transfer(journal_rows, font, width):
    """Строки, не шире `ширина` px: длинная — переносом по словам."""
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


def _sheet(boxes, header, v_ryad, panel, path):
    """Ячейки [(кроп, подпись)] по `в_ряд` в ряд под шапкой; кроп — в `панель` (ш, в) px, подпись — под ним."""
    from PIL import Image, ImageDraw
    font, field, row_iter = eye._font(FONT), 8, FONT + 2
    sh_, in_ = panel
    signatures = [_transfer(p_, font, sh_) for _, p_ in boxes]
    low_side = row_iter * max(STR, *(len(p_) for p_ in signatures)) + 4
    W = v_ryad * (sh_ + field) + field
    top = _transfer([header], font, W - 2 * field)
    y0 = row_iter * len(top) + 6
    rows = math.ceil(len(boxes) / v_ryad)
    sheet = Image.new('RGB', (W, y0 + rows * (in_ + low_side)), (255, 255, 255))
    d_ = ImageDraw.Draw(sheet)
    for i, with_ in enumerate(top):
        d_.text((field, 2 + i * row_iter), with_, fill=(0, 0, 0), font=font)
    for i, ((crop, _), p_) in enumerate(zip(boxes, signatures)):
        x, y = field + i % v_ryad * (sh_ + field), y0 + i // v_ryad * (in_ + low_side)
        im = Image.fromarray(crop)
        k = min(sh_ / im.width, in_ / im.height)
        # целое увеличение — повтором px, без придуманных полутонов между ними
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))),
                       Image.NEAREST if abs(k - round(k)) < 1e-9 else Image.LANCZOS)
        sheet.paste(im, (x, y))
        for j, with_ in enumerate(p_):
            d_.text((x, y + in_ + 1 + j * row_iter), with_, fill=(0, 0, 0), font=font)
    if path is not None:
        sheet.save(os.path.expanduser(str(path)))
    return np.asarray(sheet)


# ---------------------------------------------------------------- альбом

def album(m_, canvas=None, path=None, n_spots=None, cores=None):
    """Альбом мерки `м` (`Мерка`): до `мест` самых непохожих мест ×2 с числами и адресом, одним PNG (`путь`); `холст` — `Мерка`
    холста: его те же места рядом (та же доля меренной рамки, кадр — та же доля длинной стороны картины)."""
    from .manner import _ch_
    n_spots = int(n_spots or (PAIRS if canvas is not None else SPOTS))
    if n_spots < 1:
        raise ValueError(f'альбом: мест={n_spots} — нужно хотя бы одно')
    snapshot = m_.arrays['snapshot']
    V_, SH_ = snapshot.shape[:2]
    cells = _grid(V_, SH_, FRAME, SPOTS)
    taken_count = [cells[j] for j in _unlike(*_signs(m_, cells), cells, max(n_spots, SPOTS), _whole(m_, cells))][:n_spots]
    if canvas is not None:                                         # те же места, что без холста, — их средняя полоса
        taken_count = [(x0, (y0 + y1 - p_) // 2, x1, (y0 + y1 - p_) // 2 + p_) for x0, y0, x1, y1 in taken_count
                 for p_ in [max(int(round((y1 - y0) * BAND_PAIRS)), 1)]]
    tasks = [_piece(m_, kl) for kl in taken_count]
    owns = []
    if canvas is not None:
        entry, shh = canvas.arrays['snapshot'].shape[:2]
        k = canvas.from_where['side'] / m_.from_where['side']         # кадр — та же доля длинной стороны картины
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
                           _signature(f'{i + 1} холст', d_['canvas']['address'], d_['canvas']['measure'], canvas.px_on_mm)))
        but_.spots.append(d_)
    w, h = taken_count[0][2] - taken_count[0][0], taken_count[0][3] - taken_count[0][1]
    header = (f'{m_.what} {_ch_(m_.size[0], 0)}×{_ch_(m_.size[1], 0)} мм, {SH_}×{V_} px ({_ch_(m_.px_on_mm, 2)} px/мм): мест {len(taken_count)}, по одному на вид '
             f'(края, мазки, тон в пятне, краска), ×{INCREASE}; числа — мерка самого места, адрес — px картинки')
    r_ = m_['strokes_analysis']
    tr = lambda v: '–'.join(_ch_(v[and_]) for and_ in ('p10', 'p50', 'p90'))
    header += ('. Вся картинка: размер мазка не числом' if r_['word'] is not None else
              f'. Вся картинка: мазок шириной {tr(r_["width"])}, длиной {tr(r_["length"])} мм (p10–p50–p90)')
    if canvas is not None:
        header += (f'. Правее — то же место холста: та же доля рамки, кадр — та же доля длинной стороны (×{_ch_(w * INCREASE / (owns[0][2] - owns[0][0]), 2)}), '
                  f'адрес — px холста')
    but_.sheet = _sheet(boxes, header, 4, (w * INCREASE, h * INCREASE), path)
    but_.words = '\n'.join([header] + [_line(i + 1, d_) for i, d_ in enumerate(but_.spots)])
    return but_
