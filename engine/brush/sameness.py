"""К-12, Б-9: зеркало однообразия — что у серии мазков одинаково и насколько их места похожи на сетку или случай.

Только читает журнал (`Холст(…, журнал=)` или файл .jsonl): холст, сиды и журнал не меняются, случайных чисел нет.
Зона — мазки журнала с этим "object", "stage" (от пометки выше, как у `кисть.повтор --object`), "layer", центром в
области или перечнем: номерами строк журнала или самими строками (словари). Мазки слоя, убранного "layer_drop", не
считаются; снятия ("tool") — тоже.

Что меряется у каждого мазка (по строке журнала): длина пути (ломаная по точкам строки "ctrl" / "points" / "core"),
наклон хорды начало → конец (° 0–180: 0 — вдоль x, 90 — вдоль y вниз), изгиб (длина / хорда), ширина ("size" или
кисти), профиль нажима ("pressure", "end", "entry" строки или нажим точек "core" пятью отсчётами), кисть (поля кисти
без имени и ширины: кисти, заведённые заново с теми же полями, — одна), цвет, нагрузка ("load"), центр (середина
пути). Узость признака — 1 − ln(n_эфф) / ln(min(6, мазков)), где n_эфф = exp(энтропия) — сколько вариантов у признака
на деле: длина и ширина — ступенями вдвое, наклон — по 30°, нагрузка — по 0,1, остальное — как есть. «Один приём с
дрожанием» — среднее узости длины, наклона, ширины, нажима и кисти, 0–1. Это зеркало, не запрет: что делать с цифрой,
решает модель.

Раскраска точками (М-12): у каждого хода — длина пути / ширина и площадь следа (длина × ширина + круг ширины: след
касания без пути — круг); в сводке `'stroke_t'` — p10/p50/p90 длины/ширины, доля ходов короче `КОРОТКИЙ` своей ширины,
площадь p50 (мм² по px/мм журнала, px²). От доли `ДОЛЯ_ТОЧЕК` в словах — «N % ходов короче 1,5 своей ширины — похоже на
раскраску точками, а не мазки», у мест — в `'narrow'`. В оценку «один приём» не идёт.
"""
import json
import math
import os

import numpy as np

VARIANTS = 6               # n_эфф, при котором признак разнообразен (узость 0)
THRESHOLD = 0.5                 # от этой оценки отчёт говорит «похоже на один приём» / «похоже на сетку»
PRIZNAKI = ('length', 'tilt_val', 'width', 'pressure', 'brush')      # из них оценка
_WITHOUT = ('name', 'width', 'width_mm')                            # поля кисти, что не делают её другой
SHORT = 1.5              # М-12: ход короче стольких своих ширин — «точка»
SHARE_POINTS = 0.3            # М-12: от такой доли точек — в словах и у места (журналы «Бара»: точками 52 %, письмо 3 %)


# ---------------------------------------------------------------- журнал -> мазки

def _lines(journal):
    if isinstance(journal, (str, os.PathLike)):
        with open(os.path.expanduser(os.fspath(journal)), encoding='utf-8') as f:
            for number, s in enumerate(f, 1):
                yield number, s
    else:
        for number, s in enumerate(journal, 1):
            yield number, (s.decode('utf-8') if isinstance(s, bytes) else s)


class _Reader:
    """Разбор журнала по строкам с памятью (кисти, набранное, пометка, вытертые) — `мазки_журнала` разом, `Дочитка`
    — по мере роста файла."""

    def __init__(self, brushes=None, meta=None):
        self.brushes = {} if brushes is None else brushes
        self.meta = {} if meta is None else meta
        self.picked, self.strokes, self.px_mm, self.clean = {}, [], None, set()
        self.mixes, self.mix_brushes = {}, {}      # М-1: палитра по строкам "palette" и замес, набранный кистью
        self.line_pick = {}                      # долг 2 Нт-5: строка набора кисти и поле цвета в ней — для 'намешано'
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
            if isinstance(z_.get('load_brush'), str):          # Д-1: набор живой краски — как "pick"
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
                c_ = self.mixes[mix]                   # правленый замес: цвет — из строки палитры, как у повтора
            elif z_.get('layout') == MIXED_IN and from_where is not None and c_ is not None:
                c_ = _color_mixed_in(*from_where) or c_         # долг 2 Нт-5: краски слиты на кисти — цвет хода их смесь, не первая
            if isinstance(mix, list) and any(and_ is None for and_ in mix):
                mix = None                             # набор, где не всё с палитры, — не с палитры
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
    """Долг 2 Нт-5: цвет хода с раскладкой 'mixed_in' — смесь набора строки `з` (поле "color" / "colors" или "pick",
    вид — "paint") тем же счётом, что у холста: `инструмент.разобрать_цвет`, затем `набор.намешать` (медиум разбавляет,
    не белит), sRGB 0–255. Одна краска — None (цвет хода — она сама)."""
    from .replay import _color
    from .tool import parse_color
    from .paint import v_lineinyi, from_linear
    from .pick import mix_in
    color = _color(z_, field)
    if color is None or not len(color) or not isinstance(color[0], (list, tuple)):
        return None
    paints = parse_color(color, v_lineinyi)
    if len(paints) < 2:
        return None
    [(lin, _)] = mix_in(paints)
    return [float(v) for v in 255.0 * from_linear(lin)]


def strokes_journal(journal, brushes=None, meta=None):
    """Мазки журнала (путь, строки или байты) — список словарей: 'number' (строка журнала), 'record' (сама строка),
    'stage', 'subject', 'layer', 'brush' (ключ полей кисти), 'brush_name', 'width', 'color' (sRGB первой краски набора или
    None; у раскладки 'mixed_in' — смеси набора, как её кладёт холст),
    'wiped' (кисть вытерта или заведена между прошлым своим ходом и этим). кисти — {имя: (ключ, ширина px)} из начала
    журнала (для куска, чьи кисти заведены раньше); дополняется. мета — словарь: в него 'canvas' (ширина, высота) и
    'px_на_мм' из строки "canvas"."""
    if isinstance(journal, (bytes, bytearray)):
        journal = bytes(journal).decode('utf-8').splitlines()
    return _Reader(brushes, meta).journal_rows(_lines(journal))


class Readthrough:
    """Журнал листа, что растёт по ходу письма (подсказка С14): каждый `мазки()` дочитывает только новые полные строки.
    Файл переписан (перезапуск с сохранения обрезал его, лист с начала) — последняя прочитанная строка не на месте, —
    читается с начала. Признаки мазков (`_признаки_мазка`) считаются раз."""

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
    """Мазки зоны: "object", "stage", "layer" (сравнение строкой; список — любой из), центр в области (x0, y0, x1,
    y1), номера строк журнала."""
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
        pressure = 'точки ' + ' '.join(f'{v:.1f}' for v in np_)
    else:
        r_ = z_.get('pressure')
        pressure = (f'{float(r_):.2f}' if isinstance(r_, (int, float)) else ('along' if r_ is not None else '—'))
        pressure += f' «{z_["end"]}»' if z_.get('end') else ''
        pressure += f' вход {z_["entry"]}' if z_.get('entry') is not None else ''
    r_ = m_['width'] / 2.0
    frame = ((float(t_[:, 0].min()) - r_, float(t_[:, 1].min()) - r_, float(t_[:, 0].max()) + r_, float(t_[:, 1].max()) + r_)
             if len(t_) else (0.0, 0.0, 0.0, 0.0))
    lines = z_.get('lines') or None                   # К-14б: ход кистью из пучков — линии пучков [[длина px, ширина px, нажим], …]
    p_ = {'lines': None if lines is None else np.asarray(lines, np.float64).reshape(len(lines), -1),
         'length': len_, 'tilt_val': tilt_val, 'curvature': len_ / h_dl if h_dl > 1e-6 else math.nan, 'width': m_['width'], 'frame': frame,
         'pressure': pressure, 'load': float(z_['load']) if isinstance(z_.get('load'), (int, float)) else math.nan,
         'center': center}
    m_['_p_'] = p_
    return p_


def _along_lines(p_, field):
    """К-14б: значения признака серии — у хода кистью из пучков (`Кисть.просветы`, строка с "lines") по одному на линию
    пучка (длина касания, ширина пучка), у остальных — одно на ход. поле — 'length' или 'width'."""
    k = {'length': 0, 'width': 1}[field]
    v = []
    for q in p_:
        if q['lines'] is None:
            v.append(q[field])
        else:
            v.extend(q['lines'][:, k].tolist())
    return v


def _pressure_along_lines(p_):
    """К-14б: профили нажима серии; у линии пучка — профиль хода и её нажим сверх порога касания пучка ступенями 0,1."""
    v = []
    for q in p_:
        if q['lines'] is None:
            v.append(q['pressure'])
        else:
            v.extend(f'{q["pressure"]} · пучок {n_:.1f}' for n_ in q['lines'][:, 2])
    return v


# ---------------------------------------------------------------- статистика

def _eff(marks):
    """exp(энтропия) меток: сколько вариантов на деле."""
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
    k_ = np.floor(((v + 15.0) % 180.0) / 30.0).astype(int)              # 6 корзин по 30°, 0° — в середине первой
    _, n = np.unique(k_, return_counts=True)
    main = sorted(((int(c), int(m)) for c, m in zip(*np.unique(k_, return_counts=True))), key=lambda t: -t[1])
    return {'avg': round(avg, 1), 'sigma': round(σ, 1), 'R': round(R, 3), 'eff': round(_eff(k_), 2), 'n': int(v.size),
            'main': [(c * 30, round(m / v.size, 3)) for c, m in main[:3]]}


def _categories(v):
    # М-11: счёт словарём, не массивом строк numpy (ширина — по длиннейшей строке ×4 байта: ключи кистей на 210 тыс.
    # ходов — 1,3 ГБ); порядок значений — тот же, что у np.unique (по кодам), счёт и argsort — те же
    count = {}
    for x in v:
        x = str(x)
        count[x] = count.get(x, 0) + 1
    val = sorted(count)
    n = np.asarray([count[x] for x in val])
    i = np.argsort(-n)
    p = n / n.sum()
    return {'different': int(len(val)), 'frequent': str(val[i[0]]), 'доля частого': round(float(n[i[0]] / n.sum()), 3),
            'eff': round(float(math.exp(-(p * np.log(p)).sum())), 2), 'n': int(n.sum()),
            'main': [(str(val[j]), round(float(n[j] / n.sum()), 3)) for j in i[:3]]}


def _mixes(strokes):
    """М-1: замесы зоны — сколько разных имён замесов у ходов с краской, доля ходов не с палитры (цвет без имени
    замеса), сколько таких и разных цветов у них; 'first' — (ходов, не с палитры, разных) первых `подсказки.ФОРМУЛА_ХОДОВ`
    ходов с краской, если по ним звучит подсказка «цвет формулой» (С16), иначе None."""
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
            'разных без имени': len({m_['color'] for m_ in without}), 'n': len(s_kraskoi), 'first_rows': first_rows}


def _cveta(cveta):
    exists = [c for c in cveta if c is not None]
    if not exists:
        return None
    from .eye import oklab
    a = np.asarray(exists, np.float64)
    even_const = len({tuple(np.round(c, 2)) for c in a})
    lab = oklab(a)
    on_eye = len({tuple(q) for q in np.floor(lab / (0.02, 0.02, 0.02)).astype(int)})    # ступень ~2 L, ΔE OKLab 0,02
    return {'different': even_const, 'by_eye': on_eye, 'n': len(exists)}


# ---------------------------------------------------------------- Б-9 регулярность

NEIGHBOURS = 8             # М-11: сколько ближайших брать у дерева разом; равных дальше — шаром


def _neighbours(c):
    """Расстояние до ближайшего соседа и вектор к нему — точно как полный перебор (np.hypot, из равных — меньший
    номер), но деревом (scipy cKDTree): n·log n и память на n, а не n² (М-11: журнал 590 тыс. строк перебором кусками
    просил 11 ГБ). Дерево даёт кандидатов, расстояние пересчитывается тем же np.hypot; если у кандидатов последний не
    дальше ближайшего (равных больше, чем взято), — все в шаре этого радиуса."""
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
        if zero.size:                                     # центры в одной точке: сосед — меньший номер той же точки
            _, gr = np.unique(c, axis=0, return_inverse=True)
            gr = gr.ravel()
            p_ = np.lexsort((np.arange(n), gr))           # по группе, внутри — по номеру
            start_idx = np.r_[0, np.flatnonzero(np.diff(gr[p_])) + 1]
            first_idx = np.empty(n, int)
            second = np.full(n, n)
            first_idx[gr[p_[start_idx]]] = p_[start_idx]
            more = start_idx[(start_idx + 1 < n) & (np.r_[start_idx[1:], n] > start_idx + 1)]
            second[gr[p_[more]]] = p_[more + 1]
            j[zero] = np.where(first_idx[gr[zero]] == zero, second[gr[zero]], first_idx[gr[zero]])
            little = little[d[little] > 0]
        if little.size:                                     # равных ближайшему больше, чем взято: шаром
            spheres = cKDTree(c).query_ball_point(c[little], d[little] * (1 + 1e-9) + 1e-9)
            for i, sh_ in zip(little, spheres):
                sh_ = np.asarray([q for q in sh_ if q != i], int)
                hh = np.hypot(c[i, 0] - c[sh_, 0], c[i, 1] - c[sh_, 1])
                d[i] = hh.min()
                j[i] = sh_[hh == d[i]].min()
    return d, c[j] - c


def _area(c):
    """Площадь выпуклой оболочки точек (монотонная цепь)."""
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
    """Насколько значения равномерны на своём размахе, 0–1: D — Колмогоров против равномерного; сверх шума выборки
    (0,87/√n — столько даёт сам равномерный случай) каждые 0,25 D снимают единицу."""
    v = np.sort(np.asarray(v, np.float64)[np.isfinite(v)])
    n = len(v)
    if n < 5 or v[-1] - v[0] < 1e-9:
        return 0.0
    u = (v - v[0]) / (v[-1] - v[0])
    i = np.arange(1, n + 1) / n
    D = float(max(np.abs(i - u).max(), np.abs(u - (i - 1 / n)).max()))
    return float(np.clip(1.0 - max(D - 0.87 / math.sqrt(n), 0.0) / 0.25, 0.0, 1.0))


def regularity_strokes(strokes):
    """Б-9: по центрам, наклонам, длинам и шагу (порядок журнала) — похоже ли на сетку с дрожанием или на равномерный
    случай. Ответ — словарь: 'grid', 'chance' 0–1, 'total' — большее из них, 'word', и из чего они:
      'сосед σ/ср' — разброс расстояний до ближайшего соседа (сетка ~0,1–0,3, случай ~0,5, рука по форме — выше);
      'grid' — большее из 'шаг повторён' и среднего двух: соседи на равных расстояниях (σ/ср от 0,35 к 0,1) и
          порядок (от 0,3 к 0,8) — рука, что кроет место ровно, даёт σ/ср ~0,4 и порядок ~0,3; 'chance' — среднее
          (R около 1, прыжки шага, ровность мест x, y, ровность наклона и длины);
      'R' — Кларк–Эванс: ср. расстояние до соседа / 0,5·√(площадь оболочки / n) (сетка 1,4–2, случай ~1, кучно < 1);
      'order' — |⟨e^{imφ}⟩| векторов к соседу, наибольший по m = 2, 4, 6 (ряд, квадрат, соты — 1);
      'шаг/сосед' — медиана шага от мазка к следующему по журналу / ср. расстояние до соседа (рука и ряд ~1–2, случай —
          прыжки через всю зону); 'шаг повторён' — доля шагов, что повторяют прошлый вектор с точностью 25 %;
      'ровность x', 'ровность y', 'ровность наклона', 'ровность длины' — 1, когда значения ровно размазаны по размаху
          (так даёт равномерный случай), 0 — когда сбиты к местам."""
    n = len(strokes)
    if n < 5:
        return {'stroke_count': n, 'grid': 0.0, 'case': 0.0, 'result': 0.0, 'word': f'мазков {n} — мало для мерки (от 5)'}
    p_ = [_stroke_features(m_) for m_ in strokes]
    c = np.asarray([q['center'] for q in p_])
    d, k_sosedu = _neighbours(c)
    avg_d = float(d.mean())
    cv = float(d.std() / avg_d) if avg_d > 1e-9 else 0.0
    S = _area(c)
    R = avg_d / (0.5 * math.sqrt(S / n)) if S > 1e-9 else 0.0
    φ = np.arctan2(k_sosedu[:, 1], k_sosedu[:, 0])
    poryadok = max(float(abs(np.exp(1j * m * φ).mean())) for m in (2, 4, 6))
    step = np.diff(c, axis=0)
    dsh = np.hypot(*step.T)
    step_neighbour = float(np.median(dsh) / avg_d) if avg_d > 1e-9 else 0.0
    replay = np.hypot(*(step[1:] - step[:-1]).T) <= 0.25 * np.maximum(dsh[1:], 1e-9)
    step_repeated = float(replay.mean()) if len(replay) else 0.0
    evenness = {'x': _evenness(c[:, 0]), 'y': _evenness(c[:, 1]),
            'tilt': _evenness([q['tilt_val'] for q in p_]), 'lengths': _evenness([q['length'] for q in p_])}
    if avg_d < 1e-9:                           # все в одной точке: сетка вырождена
        grid = 1.0
    else:
        grid = max(step_repeated, float(np.mean([np.clip((0.35 - cv) / 0.25, 0, 1), np.clip((poryadok - 0.3) / 0.5, 0, 1)])))
    case = float(np.mean([1.0 - np.clip(abs(R - 1.0) / 0.35, 0, 1), np.clip((step_neighbour - 2.0) / 4.0, 0, 1),
                            (evenness['x'] + evenness['y']) / 2, (evenness['tilt'] + evenness['lengths']) / 2]))
    result = max(grid, case)
    if result < THRESHOLD:
        word = 'места не сетка и не равномерный случай'
    elif grid >= case:
        why = (f'шаг к следующему повторяет прошлый у {_ch_(100 * step_repeated, 0)} % — ряды' if step_repeated >= 0.5
                  else f'соседи на ровных расстояниях (σ/ср {_ch_(cv)}), порядок {_ch_(poryadok)}')
        word = f'места похожи на сетку с дрожанием ({_ch_(grid)}): {why}'
    else:
        word = (f'места похожи на равномерный случай ({_ch_(case)}): R {_ch_(R)}, шаг к следующему — '
                 f'{_ch_(step_neighbour, 1)} расстояния до соседа (прыжки)')
    return {'stroke_count': n, 'grid': round(grid, 3), 'case': round(case, 3), 'result': round(result, 3), 'word': word,
            'сосед ср': round(avg_d, 2), 'сосед σ/ср': round(cv, 3), 'R': round(R, 3), 'poryadok': round(poryadok, 3),
            'step/neighbour': round(step_neighbour, 3), 'шаг повторён': round(step_repeated, 3),
            **{f'ровность {k_}': round(v, 3) for k_, v in evenness.items()}}


# ---------------------------------------------------------------- К-12 отчёт

def _ch_(v, n=2):
    return f'{v:.{n}f}'.replace('.', ',')


class Sameness:
    """Отчёт зеркала: `оценка` 0–1 («один приём с дрожанием»), `слова` — строка, что узко; `сводка` — числа по
    признакам ('length', 'tilt', 'bend', 'width', 'pressure', 'brush', 'end', 'colours', 'load' и 'narrowness' каждого),
    `регулярность` — Б-9 (`регулярность_мазков`), `мазков`, `номера` — строки журнала зоны. `о['length']` — то же, что
    `о.сводка['length']`; print(о) — слова."""
    __slots__ = ('score', 'words', 'summary', 'regularity', 'stroke_count', 'indexes', 'zone', 'spots', 'subjects', 'cells',
                 'cell', 'map_', 'canvas_size')

    def __getitem__(self, key):
        return self.summary[key]

    def __repr__(self):
        return self.words


def report(strokes, zone='', sample=None, px_mm=None):
    """Однообразие мазков (список от `мазки_журнала` / `отобрать`). образец — `Однообразие` другой зоны (меркой
    образца, К-4): к словам — во сколько раз у образца разброс (n_эфф) шире по каждому узкому признаку. px_мм — px/мм
    журнала: площадь хода в мм² (М-12)."""
    resp_ = Sameness()
    resp_.zone, resp_.stroke_count, resp_.indexes = zone, len(strokes), [m_['number'] for m_ in strokes]
    resp_.spots, resp_.subjects, resp_.cells, resp_.cell, resp_.map_ = None, None, None, None, None
    n = len(strokes)
    if n == 0:
        resp_.score, resp_.summary, resp_.regularity = 0.0, {}, regularity_strokes([])
        resp_.words = f'{zone}: мазков нет' if zone else 'мазков нет'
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
    """М-12: (длина / ширина, площадь следа px²) каждого хода (у кисти из пучков — каждой линии пучка) — массивы."""
    len_ = np.asarray(_along_lines(p_, 'length'), np.float64)       # К-14б: у кисти из пучков ход — линии пучков
    sh_ = np.maximum(np.asarray(_along_lines(p_, 'width'), np.float64), 1e-6)
    return len_ / sh_, len_ * sh_ + math.pi * sh_ * sh_ / 4.0


def _stroke_t(p_, px_mm=None):
    """М-12: сводка `'stroke_t'` — 'длина/ширина' (p10, p50, p90), 'shorter than 1.5 widths' (доля ходов короче `КОРОТКИЙ` своей
    ширины), 'area_px2' и 'area_mm2' (p50; без px/мм журнала — None)."""
    r, pl = _points(p_)
    p10, p50, p90 = (round(float(v), 2) for v in np.percentile(r, [10, 50, 90]))
    a = float(np.median(pl))
    return {'length/width': (p10, p50, p90), 'shorter_than_1.5_width': round(float((r < SHORT).mean()), 3),
            'area_px2': round(a, 1), 'area_mm2': round(a / px_mm ** 2, 3) if px_mm else None}


def word_points(share):
    """М-12: «N % ходов короче 1,5 своей ширины» — зеркалу, месту и подсказке одним словом."""
    return f'{100 * share:.0f} % ходов короче {_ch_(SHORT, 1)} своей ширины'


def _words(resp_, sample):
    with_, at_, n = resp_.summary, resp_.summary['narrowness'], resp_.stroke_count
    narrow, wide = [], []

    def raz(k_):
        if sample is None or not with_.get(k_):
            return ''
        if isinstance(sample, Sameness):
            eh, by = (sample.summary[k_] or {}).get('eff') if sample.summary.get(k_) else None, ''
        else:                                              # мерка манеры образца (К-4): по картинке
            m_ = getattr(sample, 'sample', None) or sample
            eh = {'tilt_val': ('directions',), 'length': ('hatchline', 'length'), 'width': ('stroke_width',)}.get(k_)
            if eh is None or not hasattr(m_, 'summary'):
                return ''
            d = m_.summary
            for ch_ in eh:
                d = d.get(ch_, {})
            if d.get('on_half', 0) > 0.5:                 # штрих уже первого сдвига линейки — не различается
                return ''
            eh, by = d.get('eff'), ' (образец — по картинке)'
        if not eh:
            return ''
        k = eh / max(with_[k_]['eff'], 1e-9)
        return f'; у образца вариантов в {_ch_(k, 1)} раза больше{by}' if k >= 1.2 else ''
    for k_ in ('pressure', 'brush', 'length', 'tilt_val', 'width', 'load'):
        v = with_.get(k_)
        if v is None or at_.get(k_) is None:
            continue
        if k_ in ('pressure', 'brush'):
            if k_ == 'brush':
                t = 'one brush' if v['different'] == 1 else f'кистей {v["different"]}, у частой {_ch_(100 * v["доля частого"], 0)} %'
            else:
                t = ', '.join(f'{m_} — {_ch_(100 * d_, 0)} %' for m_, d_ in v['main'][:2])
                t = f'профиль нажима {t}'
        elif k_ == 'tilt_val':
            t = 'наклон ' + ', '.join(f'{g_}°±15 — {_ch_(100 * d_, 0)} %' for g_, d_ in v['main'][:2] if d_ >= 0.1)
        else:
            unit = {'length': ' px', 'width': ' px', 'load': ''}[k_]
            z_ = 2 if k_ == 'load' else 1
            t = f'{k_} {_ch_(v["p10"], z_)}–{_ch_(v["p90"], z_)}{unit} (σ/ср {_ch_(v["sigma/mean"] or 0)})'
        t += f', вариантов {_ch_(v["eff"], 1)}' + raz(k_)
        (narrow if at_[k_] >= 0.6 else wide).append((k_, t))
    if resp_.score >= THRESHOLD:
        head = f'мазков {n} — похоже на один приём с дрожанием ({_ch_(resp_.score)})'
    else:
        head = f'мазков {n} — разные приёмы ({_ch_(resp_.score)})'
    parts = [(resp_.zone + ': ' if resp_.zone else '') + head]
    ln = with_.get('lines')
    if ln:
        parts.append(f'ходов кистью из пучков {ln["stroke_count"]}, линий в них {ln["lines"]} (на ход p50 {_ch_(ln["per_stroke"][1], 0)}) — '
                     'длина, ширина и нажим таких ходов считаны по линиям пучков')
    h_ = with_.get('stroke_t')
    if h_ and h_['shorter_than_1.5_width'] >= SHARE_POINTS:
        pl = (f'{_ch_(h_["area_mm2"])} мм²' if h_['area_mm2'] is not None else f'{h_["area_px2"]:.0f} px²')
        parts.append(word_points(h_['shorter_than_1.5_width']) + ' — похоже на раскраску точками, а не мазки (длина/ширина '
                     f'p10–p50–p90 {_ch_(h_["length/width"][0])}–{_ch_(h_["length/width"][1])}–{_ch_(h_["length/width"][2])}, '
                     f'площадь хода p50 {pl})')
    if narrow:
        parts.append('узко: ' + '; '.join(t for _, t in narrow))
    if wide:
        parts.append('разнообразно: ' + ', '.join(k_ for k_, _ in wide))
    c_ = with_.get('cveta')
    if c_:
        t = f'цветов {c_["different"]} разных, на глаз {c_["by_eye"]}'
        z_ = with_.get('mixes')
        if z_:
            t += f'; замесов {z_["mix_count"]}, не с палитры {_ch_(100 * z_["not_from_palette"], 0)} %'
        if z_ and z_['without_name'] >= 20 and z_['разных без имени'] >= 0.8 * z_['without_name']:
            t += ' — цвет формулой на каждый мазок, не замесами (под рукой: х.палитра_с, х.палитра)'
        parts.append(t)
        if z_ and z_.get('first_rows') is not None:
            from .hints import fact_formulas, TOOLS_FORMULAS
            f_ = z_['first_rows']
            parts.append('подсказка: ' + fact_formulas(resp_.zone or 'zone', *f_) + ' — под рукой: ' + ', '.join(TOOLS_FORMULAS))
    parts.append(resp_.regularity['word'])
    return '. '.join(parts)


# ---------------------------------------------------------------- зеркало с адресом (v4, РЕШЕНИЕ DEN 18.11 23:33 +04)

CELL_MM = 50.0        # клетка мест листа, мм (без px/мм в журнале — КЛЕТКА_PX)
CELL_PX = 400
SPOT_STROKES = 30        # ходов зоны в клетке — от стольких место меряется
THRESHOLD_SPOTS = 0.6       # оценка места, от которой оно в «худших» и в подсказке С14
SPOTS = 8                # худших мест — в словах и номерами на карте
WIPED = 0.9           # доля ходов с вытертой перед ними кистью, от которой это — в словах (в оценку не идёт)
# узость признака места, 0–1: (край − разброс) / ход, обрезано в [0, 1] (пилоты 18.11: заливка зоны — фон портрета
# 0,80–0,92, мостовая экспр 0,69–0,80; ручные черты портрета, этап 9 — 0,10)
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
    """Зеркало места: узость кисти (доля частой), нагрузки, ширины, длины (σ/ср), наклона (σ, °) ходов — 0–1 по
    `УЗОСТЬ_МЕСТА`; 'score' — их среднее; 'narrow' — словами признаки с узостью от 0,6 и вытирание перед ходом (от
    `ВЫТЕРТА` ходов; в оценку не идёт) и раскраска точками (от `ДОЛЯ_ТОЧЕК` ходов короче `КОРОТКИЙ` своей ширины, М-12; в
    оценку не идёт); 'narrow_by' — те же [(признак, узость, слова)], узкие первыми; 'numbers' — из чего.
    Нагрузка — числом (σ/ср) или словом (доля частого); у ходов без нагрузки в строке — не меряется."""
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
    sh_ = np.asarray(_along_lines(p_, 'width'))                  # К-14б: у кисти из пучков — по линиям пучков
    len_ = np.asarray(_along_lines(p_, 'length'))
    nk = _angular([q['tilt_val'] for q in p_])
    at_, ch_, by = {}, {}, []
    at_['brush'] = _u_('brush', share)
    ch_['brush'] = (name, round(share, 3))
    by.append(('brush', at_['brush'], f'одной кистью «{name}» — {100 * share:.0f} %'))
    if exists and len(exists) >= 0.9 * n:
        if all(isinstance(v, (int, float)) for v in exists):
            v = np.asarray(exists, np.float64)
            at_['load'] = _u_('load', _cv(v))
            p10, p90 = np.percentile(v, [10, 90])
            ch_['load'] = (round(float(p10), 3), round(float(p90), 3), round(_cv(v), 3))
            by.append(('load', at_['load'], f'нагрузка {_ch_(p10)}' + ('' if p90 - p10 < 0.005 else f'–{_ch_(p90)}')))
        else:
            with_ = [str(v) for v in exists]
            frequent = max(sorted(set(with_)), key=with_.count)
            d_ = with_.count(frequent) / len(with_)
            at_['load'] = _u_('brush', d_)
            ch_['load'] = (frequent, round(d_, 3))
            by.append(('load', at_['load'], f'нагрузка «{frequent}» — {100 * d_:.0f} %'))
    for k_, v in (('width', sh_), ('length', len_)):
        at_[k_] = _u_(k_, _cv(v))
        p10, p50, p90 = np.percentile(v, [10, 50, 90])
        ch_[k_] = (round(float(p10), 1), round(float(p50), 1), round(float(p90), 1), round(_cv(v), 3))
        by.append((k_, at_[k_], f'{k_} {p50:.0f} px' if p90 - p10 < 0.5 else f'{k_} {p10:.0f}–{p90:.0f} px'))
    if nk is not None:
        at_['tilt_val'] = _u_('tilt_val', nk['sigma'])
        ch_['tilt_val'] = (nk['avg'], nk['sigma'])
        by.append(('tilt_val', at_['tilt_val'], f'наклон {nk["avg"]:.0f}°±{max(nk["sigma"], 0.0):.0f}°'))
    by = [t_ for t_ in by if t_[1] >= 0.6]
    r, _ = _points(p_)
    tch = float((r < SHORT).mean())
    ch_['shorter_than_1.5_width'] = round(tch, 3)
    if tch >= SHARE_POINTS:                               # М-12: в оценку не идёт, как вытирание
        by.append(('points', tch, word_points(tch)))
    vt = float(np.mean([bool(m_.get('wiped')) for m_ in strokes]))
    ch_['wiped'] = round(vt, 3)
    if vt >= WIPED:
        by.append(('wiped', vt, 'вытерта перед каждым ходом' if vt >= 0.995 else f'вытерта перед {100 * vt:.0f} % ходов'))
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
    """Места: мазки каждого объекта (без пометки объекта — слоя) по клеткам `клетка_px` (по центру хода); место — зона ×
    клетка от `МЕСТО_ХОДОВ` ходов. Ответ — (места, объекты, клетки): места — список словарей ('subject' или 'layer', 'cell',
    'frame' — ходы места в клетке, x0, y0, x1, y1 px, 'strokes', 'score', 'narrowness', 'narrow', 'numbers', 'numbers_'), худшие
    первыми; объекты — {(вид, имя): {'strokes', 'spots_', 'worst_' (от `ПОРОГ_МЕСТА`), 'score' — худшего места}};
    клетки — клетки листа, каждая своим худшим местом (тем же словарём), худшие первыми. зоны — только эти (вид, имя)."""
    gr = {}
    for m_ in strokes:
        z_ = _name_zones(m_)
        if zones is not None and z_ not in zones:
            continue
        c = _stroke_features(m_)['center']
        k_ = (int(math.floor(c[0] / cell_px)), int(math.floor(c[1] / cell_px)))
        gr.setdefault((z_, k_), []).append(m_)
    s_palitroi = any(m_.get('mix') is not None for m_ in strokes)     # М-1: лист с палитрой — у места доля не с палитры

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
    for d_ in spots:                                   # клетка листа — её худшим местом
        cells.setdefault(d_['cell'], d_)
    return spots, subjects, list(cells.values())


def word_spots(d_):
    """Место одной строкой: «объект «фон», рамка (x0, y0, x1, y1): N ходов, оценка — узко: …»."""
    z_ = f'объект «{d_["subject"]}»' if 'subject' in d_ else f'слой «{d_["layer"]}»' if 'layer' in d_ else 'клетка листа'
    return (f'{z_}, рамка {tuple(d_["frame"])}: {d_["stroke_count"]} ходов, {_ch_(d_["score"])}'
            + (' — ' + ', '.join(d_['narrow_any']) if d_['narrow_any'] else '')
            + (f'; не с палитры {_ch_(100 * d_["not_from_palette"], 0)} %' if d_.get('not_from_palette') else ''))


def _words_points_spots(resp_, unit):
    """М-12: строка «точками» — места, где от `ДОЛЯ_ТОЧЕК` ходов короче `КОРОТКИЙ` своей ширины, больше всего точек
    первыми (до трёх рамками); таких мест нет — пусто."""
    t_ = sorted((d_ for d_ in resp_.spots if d_['numbers'].get('shorter_than_1.5_width', 0) >= SHARE_POINTS),
               key=lambda d_: (-d_['numbers']['shorter_than_1.5_width'], -d_['stroke_count'], d_['cell'][1], d_['cell'][0]))
    if not t_:
        return ''
    return (f'\nточками (от {100 * SHARE_POINTS:.0f} % ходов короче {_ch_(SHORT, 1)} своей ширины) — мест {len(t_)} из '
            f'{len(resp_.spots)} (клетка {unit}); больше всего: '
            + '; '.join(f'{"объект «" + d_["subject"] if "subject" in d_ else "слой «" + d_["layer"]}», рамка {tuple(d_["frame"])} — '
                        f'{100 * d_["numbers"]["shorter_than_1.5_width"]:.0f} % из {d_["stroke_count"]}' for d_ in t_[:3]))


def _words_spots(resp_, cell_mm):
    unit = f'{cell_mm:.0f} мм' if cell_mm else f'{resp_.cell:.0f} px'
    return _words_spots_scores(resp_, unit) + _words_points_spots(resp_, unit)


def _words_spots_scores(resp_, unit):
    worst = [d_ for d_ in resp_.spots if d_['score'] >= THRESHOLD_SPOTS]
    if not resp_.spots:
        return f'мест нет: ни в одной клетке {unit} у зоны (объект, без пометки — слой) нет {SPOT_STROKES} ходов'
    if not worst:
        return (f'мест {len(resp_.spots)} (объект × клетка {unit}, от {SPOT_STROKES} ходов); от {_ch_(THRESHOLD_SPOTS)} — ни одного, '
                f'наибольшая оценка {_ch_(resp_.spots[0]["score"])}: ' + word_spots(resp_.spots[0]))
    ch_ = [f'места (объект × клетка {unit}, от {SPOT_STROKES} ходов): {len(resp_.spots)}, из них от {_ch_(THRESHOLD_SPOTS)} — {len(worst)}; '
         f'худшие:']
    ch_ += [f'  {i}. ' + word_spots(d_) for i, d_ in enumerate(worst[:SPOTS], 1)]
    zones = sorted(((z_, v) for z_, v in resp_.subjects.items() if v['worst']), key=lambda t: (-t[1]['worst'], -t[1]['stroke_count']))
    ch_.append('по зонам — мест от порога из мест: ' + ', '.join(f'{z_[1]} {v["worst"]}/{v["n_spots"]}' for z_, v in zones[:12])
             + (f' и ещё {len(zones) - 12}' if len(zones) > 12 else ''))
    return '\n'.join(ch_)


def _words_mixes(strokes, zone_count=12):
    """М-1: строка «замесы по зонам» — у каждой зоны (объект, без пометки — слой) замесов и доля не с палитры."""
    gr = {}
    for m_ in strokes:
        gr.setdefault(_name_zones(m_), []).append(m_)
    if not any(m_.get('mix') is not None for m_ in strokes):
        return '\nзамесы по зонам: палитры нет — все ходы с краской не с палитры' if any(m_['color'] is not None for m_ in strokes) else ''
    ch_ = []
    for z_, mm in sorted(gr.items(), key=lambda t: -len(t[1])):
        with_ = _mixes(mm)
        if with_ is not None:
            ch_.append(f'{z_[1]} {with_["mix_count"]} (не с палитры {_ch_(100 * with_["not_from_palette"], 0)} %)')
    if not ch_:
        return ''
    return '\nзамесы по зонам: ' + ', '.join(ch_[:zone_count]) + (f' и ещё {len(ch_) - zone_count}' if len(ch_) > zone_count else '')


def map_spots(resp_, path, background=None, size=1600):
    """PNG: лист (фон — sRGB (В, Ш, 3) холста; без него — серый), клетки листа подкрашены оценкой своего худшего места
    (от 0,4 — жёлтым к красному), места от `ПОРОГ_МЕСТА` — рамками, худшие `МЕСТ` — толще и номерами, как в словах.
    Ответ — массив uint8."""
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
    """К-12: зеркало однообразия зоны журнала (путь .jsonl, строки или байты). Зона — объект, этап, слой, область
    (центр мазка в (x0, y0, x1, y1)), мазки (номера строк журнала или сами строки-словари); не задано — весь журнал.
    образец — `Однообразие` зоны образца (или словарь тех же отборов по этому журналу) или мерка манеры картины
    (`манера.мерка`, `х.манера(…, образец=…)`, К-4: наклон, длина штриха и ширина мазка — по картинке): во сколько раз у него
    вариантов больше. Ответ — `Однообразие`.
    Без отбора объекта, этапа, слоя и мазков (область — можно) — и с адресом: `места` — каждый объект (без пометки —
    слой) по клеткам листа `клетка` мм (без неё — `КЛЕТКА_ММ`), худшие первыми, с рамкой, оценкой и словами, что узко
    (`мерка_места`); `объекты` — по зонам: мест и худших; `клетки` — клетки листа худшим местом; `путь` — PNG-карта
    (`карта_мест`, фон — sRGB холста); худшие места — и в `слова`."""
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
        raise ValueError('однообразие: путь= и клетка= — у зеркала без отбора (места по всему листу или области)')
    return resp_


def regularity(journal, subject=None, stage=None, region=None, strokes=None, layer=None):
    """Б-9: мерка регулярности зоны журнала (отбор — как у `однообразие`) — словарь `регулярность_мазков`."""
    return sameness(journal, subject, stage, region, strokes, layer).regularity
