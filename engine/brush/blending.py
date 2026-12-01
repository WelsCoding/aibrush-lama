"""В-4 (К-17 баланса): смешение по сырому числом — `смешение_для`: какой станет след одного хода по лежащей сырой
краске (цвет тела следа, доля тона лежащего в нём, `о.сырое`, `о.цвет`) до кладки, и нагрузка (и, если нужно, нажим)
под заказ доли.

Почему не таблица (замер смены Движка 188). Цвет следа по сырому идёт не за одним числом: кисть набирает лежащую
краску (смесь K/S), кладёт её борозды и пряди с тоном прядей, вмешивает на месте и перекрывает лежащее покрытием —
каждый пиксель следа своя смесь, а `х.средний` берёт среднее L по пикселям. Одна доля смеси K/S на узел, снятая одной
парой красок, на другой паре того же хода ошибается до 30 L (светлое по тёмному и тёмное по светлому — доли 0,04 и
0,36 одного хода); семья пикселя «смесь K/S, лежащее, грунт», подогнанная по 8 парам красок попиксельно, — до 4,5 L
на прозрачной. Цвет вне таблицы краски не держит. Поэтому счёт — сам ход на своём стенде: холст стенда в памяти,
не холст модели; ход 0,07 с, 24 сида и подмалёвок — 2–3 с; заказ доли — 8–40 с.

Стенд (в мм — тот же при любом `px_на_мм`; при 8 px/мм — 600×400): чистый грунт (166, 146, 129), гладкий; подмалёвок —
сырая заливка 50×25 мм одной кроющей краской `лежит`, `плоская` 5 мм, `ровно=1`, нажим 0,6, ряды вдоль короткой стороны
шагом 3,25 мм (сиды `СИДЫ_ЗАЛИВКИ`); его толщина — нагрузкой заливки (`подмалёвок=`) или сырой толщиной (`толщина=`,
единицы `Слой.толщина`; нагрузка заливки под неё — по кривой толщины заливки). Поверх — ход `путь_с_нажимом` прямо
(45 мм или `длина=` 10–200 мм: по сырому кисть пачкается по ходу — тело длинного хода темнее и ближе к лежащему) поперёк
рядов кистью модели (её копией: память кисти не трогается), сиды `СИДЫ` 101–124 (не 1–12 — те у живой
сверки).

Мерка — тело следа: средняя половина длины хода, средняя половина ширины следа (`о.ширина`), без света. Цвет — как у
`х.средний` (L — среднее L серой шкалы по пикселям, C и h — из средних a, b OKLab). Доля тона лежащего — где цвет тела
следа лёг на отрезке «краска хода → лежащее» в OKLab (проекция; 0 — чистая краска хода, 1 — тон лежащего; у прозрачной
сюда входит и просвет лежащего сквозь плёнку). Лежащее — цвет заливки стенда в том же окне до хода.

Только счёт: холст, кисть и журнал модели не трогаются.
"""
import math
import warnings

import numpy as np

GROUND = (166, 146, 129)
PX = 8.0                                   # px/мм стенда по умолчанию
LENGTH = 45.0                               # ход стенда по умолчанию, мм (`длина=`: 10–200)
LENGTHS = (10.0, 200.0)
FIELDS_MM = (15.0, 12.5)                     # от края стенда до хода и до заливки, мм
HEIGHT_MM = 50.0                           # стенд: (длина + 30) × 50 мм; заливка — от 12,5 мм с краёв (при 45 мм —
                                           # 600×400 и 400×200 px при 8 px/мм)
ROWS_MM = (5.0, 3.25, 1.25)                # ширина `плоская` заливки, шаг рядов, вход и сход
SEEDS = tuple(range(101, 125))              # сиды прогноза: в крутом месте один ход гуляет на 5–15 L
SEEDS_SEARCH = SEEDS[:8]                     # сиды перебора нагрузки под заказ доли (итог — всеми `СИДЫ`)
SEEDS_FILL = 1000                        # сид ряда заливки — 1000 + номер ряда
FILL_LOADS = (0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0)   # кривая толщины заливки (под `толщина=`)
LOADS = (0.03, 1.0)                     # пределы нагрузки хода
LOAD_GRID = tuple(float(v) for v in np.round(np.exp(np.linspace(math.log(0.03), 0.0, 11)), 4))
PRESSURES = (0.35, 0.5, 0.65, 0.8)            # перебор нажима под заказ доли, если нажим не дан (ближние к 0,6 — первыми)
PRESSURE = 0.6

LAYER_LIES = 'underpainting'                 # слой заливки стенда
STROKE_LAYER = 'stroke_t'                         # слой хода стенда, когда ход — не в слой лежащего (над ним)
LAYER_LOW = 'low_side'                          # В-4-3: нижняя заливка стенда, когда сырое и в слое хода, и под ним
LAYOUT = ('own', 'below', 'over', 'two')   # ход в слой лежащего; в слой выше с `мешать_ниже`; в слой выше без
                                           # смешения; в слой лежащего с `мешать_ниже` над второй сырой заливкой
SEEDS_FILL_TOP = 2000                   # 'два': сид ряда верхней заливки — 2000 + номер ряда
WET = 1e-4                                # сырая толщина, ниже которой сырого нет
_FILL = {}                              # (rgb, нагрузка, px) -> Холст стенда с заливкой (память процесса)
_THICKNESS = {}                              # px -> {как: кривая (нагрузка заливки, толщина)}
AS_FILL = ('even_const', 'in_rows', 'twice')   # заливки стенда по толщине: `ровно=1`; без `ровно`; два прохода
UNEVEN = 0.2                              # В-4-3: σ/среднее сырой толщины слоя места выше — слой бороздами (ряды без
                                           # `ровно`: 0,35–0,45; ряды `ровно=1`: 0,07–0,09) — заливка стенда 'рядами'


def _px(v, px):
    return float(v) * px


def _stand_geometry(len_):
    """Стенд под ход длиной дл мм: (ширина стенда, (x0, y0, x1, y1) заливки, (x от, x до) хода), мм."""
    sh_ = float(len_) + 2 * FIELDS_MM[0]
    z_ = FIELDS_MM[1]
    return sh_, (z_, z_, sh_ - z_, HEIGHT_MM - z_), (FIELDS_MM[0], FIELDS_MM[0] + float(len_))


def _canvas(px, len_=LENGTH):
    from .canvas import Canvas
    return Canvas(int(round(_stand_geometry(len_)[0] * px)), int(round(HEIGHT_MM * px)), ground=GROUND, px_on_mm=px, cores=1,
                 hints=False)


def _rows(h_, rgb, load, px, seed, len_, how, layer):
    """Ряды заливки стенда на холст `х` (кладёт на `х`!): `плоская` 5 мм, нажим 0,6, сиды `сид` + номер ряда."""
    from .brush import Brush
    from .path import path_with_pressure
    from .paint import Paint
    from . import calibration as cal
    import os
    sh_, step, entry = (_px(v, px) for v in ROWS_MM)
    k_ = Brush.from_file(os.path.join(cal._PRESETS, 'flat.json'), width=sh_)
    x0, y0, x1, y1 = (_px(v, px) for v in _stand_geometry(len_)[1])
    i = 0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for pass_ in range(2 if how == 'twice' else 1):
            x = x0 + sh_ / 4 + pass_ * step / 2
            while x <= x1 - sh_ / 4 + 1e-6:
                t_ = path_with_pressure([(x, y0), (x, y1)], sh_, pressure=0.6, entry=entry, convergence=entry, seed=seed + i)
                h_.stroke(t_, Paint(rgb, 'opaque'), k_, layer=layer, seed=seed + i,
                        load=float(load), **({'even_const': 1.0} if how == 'even_const' else {}))
                x, i = x + step, i + 1


def _key(lies, load, how):
    return tuple(round(float(v), 3) for v in tuple(lies)[:3]), round(float(load), 4), str(how)


def _to_memory(key, build):
    import copy
    if key not in _FILL:
        h_ = build()
        if len(_FILL) >= 24:
            _FILL.pop(next(iter(_FILL)))
        _FILL[key] = h_
    return copy.deepcopy(_FILL[key])


def fill(lies, load, px=PX, seed=SEEDS_FILL, len_=LENGTH, how='even_const'):
    """Холст стенда с сырым подмалёвком в слое `СЛОЙ_ЛЕЖИТ`: краска `лежит` (sRGB), нагрузка заливки `нагрузка`, сид
    ряда — `сид` + номер ряда, стенд под ход длиной `дл` мм; `как` — 'even': ряды с `ровно=1` (сырая толщина до 0,75),
    'рядами': без `ровно`, как обычный подмалёвок (до 1,05), 'дважды': два прохода рядами без `ровно`, второй со
    сдвигом на полшага (густой подмалёвок). Из памяти процесса — копией (холст памяти не меняется)."""
    rgb, n_, k_ = _key(lies, load, how)
    key = (rgb, n_, float(px), int(seed), round(float(len_), 2), k_)

    def build():
        h_ = _canvas(px, len_)
        _rows(h_, rgb, float(load), px, int(seed), len_, k_, LAYER_LIES)      # нагрузка — как дана (ключ — округлённая)
        return h_
    return _to_memory(key, build)


def fill_two(low_side, top, px=PX, len_=LENGTH):
    """В-4-3: стенд с сырым в двух слоях — `низ` и `верх` = (rgb, нагрузка заливки, как): нижняя заливка в слое
    `СЛОЙ_НИЗ` (сиды `СИДЫ_ЗАЛИВКИ`), по ней сырой — верхняя в `СЛОЙ_ЛЕЖИТ` (сиды `СИДЫ_ЗАЛИВКИ_ВЕРХ`, без смешения
    с нижней: ряды без `мешать_ниже`). Ход 'two' — в `СЛОЙ_ЛЕЖИТ` с `мешать_ниже=True`. Копией из памяти процесса."""
    n_, in_ = _key(*low_side), _key(*top)
    key = ('two', n_, in_, float(px), round(float(len_), 2))

    def build():
        h_ = _canvas(px, len_)
        _rows(h_, n_[0], float(low_side[1]), px, SEEDS_FILL, len_, n_[2], LAYER_LOW)
        _rows(h_, in_[0], float(top[1]), px, SEEDS_FILL_TOP, len_, in_[2], LAYER_LIES)
        return h_
    return _to_memory(key, build)


def wet_thickness(h_, region):
    """Средняя сырая толщина краски в прямоугольнике (x0, y0, x1, y1): сумма по слоям толщина × влажность × (1 − 0,85 ×
    схват) — то, что кисть может взять (`укладка`, сырая краска под мазком); единицы `Слой.толщина`."""
    from .numbers import _GRIP
    where = h_._region(region)
    all_total = None
    for with_ in h_.layers.values():
        h = np.asarray(with_.thickness[where], np.float64) * np.asarray(with_.wetness[where], np.float64)
        h = h * (1.0 - _GRIP * np.clip(np.asarray(with_.grip[where], np.float64), 0.0, 1.0))
        all_total = h if all_total is None else all_total + h
    return 0.0 if all_total is None or all_total.size == 0 else float(all_total.mean())


def _stroke_window(px, w, len_=LENGTH):
    yc = HEIGHT_MM * px / 2
    a, b = (_px(v, px) for v in _stand_geometry(len_)[2])
    len_ = b - a
    return (int(round(a + len_ / 4)), int(round(yc - w / 4)), int(round(b - len_ / 4)), int(round(yc + w / 4)) + 1)


def thickness_fill(load, px=PX, how='even_const'):
    """Сырая толщина подмалёвка стенда (нагрузка заливки) в окне мерки хода."""
    h_ = fill((128, 128, 128), load, px, how=how)
    w = ROWS_MM[0] * px
    return wet_thickness(h_, _stroke_window(px, w))


def _curves(px):
    if px not in _THICKNESS:
        _THICKNESS[px] = {how: [(n_, thickness_fill(n_, px, how)) for n_ in FILL_LOADS] for how in AS_FILL}
    return _THICKNESS[px]


def _low_stand(px):
    """Самая тонкая сырая заливка стенда (ряды `ровно=1`, нагрузка 0,1)."""
    return _curves(px)[AS_FILL[0]][0][1]


def _load_fill(thickness, px, uneven=False):
    """(нагрузка заливки, как) под сырую толщину: до верха рядов `ровно=1` (0,75 при нагрузке 1) — ими (числа В-4 те
    же), толще — рядами без `ровно` (до 1,05: обычный подмалёвок плоской 5 мм нагрузкой 1), ещё толще — двумя проходами
    рядами (`КАК_ЗАЛИВКИ`)."""
    kr = _curves(px)
    low_side, top = kr[AS_FILL[0]][0][1], kr[AS_FILL[-1]][-1][1]
    if not (low_side - 1e-9 <= thickness <= top + 1e-9):
        near = float(np.clip(thickness, low_side, top))
        raz = ', '.join(f'{k_} до {kr[k_][-1][1]:.3g}' for k_ in AS_FILL)
        raise ValueError(f'смешение_для: сырая толщина лежащего {thickness:.3g} вне стенда — заливка даёт '
                         f'{low_side:.3g}…{top:.3g} ({raz}; нагрузки {FILL_LOADS[0]:g}…{FILL_LOADS[-1]:g}); '
                         f'ближайшее — {near:.3g}')
    for how in AS_FILL[1:] if uneven else AS_FILL:      # В-4-3: слой бороздами — без `ровно`
        hh = [h for _, h in kr[how]]
        if uneven and how == AS_FILL[1] and thickness < hh[0]:
            return float(np.interp(thickness, [h for _, h in kr[AS_FILL[0]]], [n_ for n_, _ in kr[AS_FILL[0]]])), AS_FILL[0]
        if thickness <= hh[-1] + 1e-9 or how == AS_FILL[-1]:
            return float(np.interp(thickness, hh, [n_ for n_, _ in kr[how]])), how


def _lab(h_, window):
    """Средние по пикселям окна: (L серой шкалы, L, a, b OKLab)."""
    from .eye import _kind, _frame, oklab, _L
    lab = oklab(_kind(h_, _frame(h_, window), False)).reshape(-1, 3)
    return float(_L(lab[:, 0]).mean()), lab.mean(axis=0)


def share_tone(lab_trace, lab_paint, lab_lies):
    """Где цвет следа на отрезке «краска хода → лежащее» в OKLab: 0 — краска, 1 — лежащее (проекция, не обрезана)."""
    d = np.asarray(lab_lies, np.float64) - np.asarray(lab_paint, np.float64)
    n = float(d @ d)
    if n < 1e-10:
        return float('nan')
    return float((np.asarray(lab_trace, np.float64) - lab_paint) @ d / n)


def zamer_hoda(h_, brush, paint, load, pressure, seed, thinner=None, even_const=None, px=PX, len_=LENGTH, layout='own'):
    """Один ход стенда по холсту стенда `х` (кладёт на `х`!): {'L', 'lab', 'window', 'answer'} — мерка тела следа и
    ответ мазка. Раскладка: 'own' — ход в слой заливки, 'below' — в слой над ней с `мешать_ниже=True`, 'on_top' — в
    слой над ней без смешения, 'two' — в слой верхней заливки `заливка_два` с `мешать_ниже=True`. Им же меряется живое
    в тесте пункта."""
    from .path import path_with_pressure
    sh_ = float(brush.width)
    yc = HEIGHT_MM * px / 2
    a, b = (_px(v, px) for v in _stand_geometry(len_)[2])
    t_ = path_with_pressure([(a, yc), (b, yc)], sh_, pressure=float(pressure), entry=sh_ / 2, convergence=sh_ / 2, seed=seed)
    d_ = {}
    if thinner:
        d_['thinner'] = float(thinner)
    if even_const:
        d_['even_const'] = float(even_const)
    if layout in ('below', 'two'):
        d_['mix_below'] = True
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        resp_ = h_.stroke(t_, paint, brush.copy(), layer=LAYER_LIES if layout in ('own', 'two') else STROKE_LAYER, seed=seed,
                    load=load, **d_)
    w = (resp_.width if resp_ is not None and resp_.width else 0) or sh_
    window = _stroke_window(px, w, len_)
    L, lab = _lab(h_, window)
    return {'L': L, 'lab': lab, 'window': window, 'response': resp_}


def _mean_color(Ls, labs):
    from .eye import color, hex_
    L = float(np.mean(Ls))
    a, b = float(np.mean([v[1] for v in labs])), float(np.mean([v[2] for v in labs]))
    C = math.hypot(a, b)
    h = math.degrees(math.atan2(b, a)) % 360.0 if C >= 1e-6 else 0.0
    rgb = color(L, C, h)
    return {'L': round(L, 2), 'C': round(C, 4), 'h': round(h, 1), 'rgb': rgb, 'hex': hex_(rgb)}


def _response_mean(responses):
    from .eye import color, hex_
    col = [resp_.color for resp_ in responses if resp_ is not None and resp_.color is not None]
    if col:
        L = float(np.mean([c['L'] for c in col]))
        a = float(np.mean([c['C'] * math.cos(math.radians(c['h'])) for c in col]))
        b = float(np.mean([c['C'] * math.sin(math.radians(c['h'])) for c in col]))
        C = math.hypot(a, b)
        h = math.degrees(math.atan2(b, a)) % 360.0 if C >= 1e-6 else 0.0
        rgb = color(L, C, h)
        cvet_o = {'L': round(L, 2), 'C': round(C, 4), 'h': round(h, 1), 'rgb': rgb, 'hex': hex_(rgb)}
    else:
        cvet_o = None
    wet = {k_: round(float(np.mean([resp_.wet_data[k_] for resp_ in responses if resp_ is not None])), 3)
           for k_ in ('on_wet', 'picked', 'to_applied')}
    return {'color': cvet_o, 'wet_data': wet}


def _paint(color, kind):
    from .paint import Paint
    from . import calibration as cal
    if color is None:
        raise ValueError('смешение_для: нужен цвет=… — краска хода: (r, g, b), `Краска` или `цвет(L, C, h)`')
    cal._color(color)
    return Paint(tuple(int(round(float(v))) for v in tuple(color)[:3]), cal._kind_paints(kind, color))


def _forecast(brush, paint, lies_rgb, fill_of, load, pressure, thinner, even_const, px, len_, seeds=SEEDS, layout='own'):
    from .eye import oklab
    if layout == 'two':
        base = fill_two(fill_of[0], fill_of[1], px, len_)
    else:
        load_fill, kak_z = fill_of
        base = fill(lies_rgb, load_fill, px, len_=len_, how=kak_z)
    w0 = ROWS_MM[0] * px
    Ll, lab_l = _lab(base, _stroke_window(px, max(float(brush.width), 1.0), len_))
    lab_k = oklab(np.asarray(tuple(paint)[:3], np.float64))
    with_ = base.snapshot()
    Ls, labs, shares, responses = [], [], [], []
    for seed in seeds:
        z_ = zamer_hoda(base, brush, paint, load, pressure, seed, thinner, even_const, px, len_, layout)
        Ls.append(z_['L'])
        labs.append(z_['lab'])
        shares.append(share_tone(z_['lab'], lab_k, lab_l))
        responses.append(z_['response'])
        base.rollback(with_)
    result = _mean_color(Ls, labs)
    result.update(share=round(float(np.mean(shares)), 3), spread_L=round(float(np.std(Ls)), 2),
                spread_shares=round(float(np.std(shares)), 3), seed_count=len(seeds))
    result['response'] = _response_mean(responses)
    if layout == 'two':
        sl = _wet_of_layers(fill_two(fill_of[0], fill_of[1], px, len_), _stroke_window(px, w0, len_))
        result['lies'] = {'rgb': tuple(int(v) for v in lies_rgb), 'L': round(Ll, 2), 'length_mm': float(len_),
                         'thickness': round(sl[LAYER_LOW][0] + sl[LAYER_LIES][0], 4),
                         'two': [{'layer': and_, 'rgb': tuple(int(v) for v in z_[0]), 'load_fill': round(float(z_[1]), 3),
                                  'fill': z_[2], 'thickness': round(sl[and_][0], 4)}
                                 for and_, z_ in ((LAYER_LOW, fill_of[0]), (LAYER_LIES, fill_of[1]))]}
        return result
    result['lies'] = {'rgb': tuple(int(v) for v in lies_rgb), 'L': round(Ll, 2), 'load_fill': round(load_fill, 3),
                     'thickness': round(wet_thickness(fill(lies_rgb, load_fill, px, len_=len_, how=kak_z),
                                                    _stroke_window(px, w0, len_)), 4),
                     'length_mm': float(len_)}
    if kak_z != 'even_const':
        result['lies']['fill'] = kak_z
    return result


def _load(load):
    from .tool import LOADS as NAMES
    if isinstance(load, str):
        if load not in NAMES or load == 'dry':
            raise ValueError(f'смешение_для: нагрузка {load!r} — числом или {", ".join(k_ for k_ in NAMES if k_ != "dry")}')
        return float(NAMES[load])
    n_ = float(load)
    if not (LOADS[0] - 1e-9 <= n_ <= LOADS[1] + 1e-9):
        near = min(max(n_, LOADS[0]), LOADS[1])
        raise ValueError(f'смешение_для: нагрузка {n_:g} вне стенда — {LOADS[0]:g}…{LOADS[1]:g}; ближайшее — {near:g}')
    return n_


def _irregularity(h_, region, layer):
    """В-4-3: σ/среднее сырой толщины слоя в области — борозды рядов (0 — ровный)."""
    where = h_._region(region)
    with_ = h_.layers[layer]
    h = np.asarray(with_.thickness[where], np.float64) * np.asarray(with_.wetness[where], np.float64)
    return float(h.std() / h.mean()) if h.size and h.mean() > 1e-9 else 0.0


def _wet_of_layers(h_, region):
    """Сырая толщина места по слоям: имя -> (сырая, вся толщина) — как `сырая_толщина`, слой за слоем."""
    from .numbers import _GRIP
    where = h_._region(region)
    result = {}
    for and_, with_ in h_.layers.items():
        t_ = np.asarray(with_.thickness[where], np.float64)
        h = t_ * np.asarray(with_.wetness[where], np.float64) * (1.0 - _GRIP * np.clip(np.asarray(with_.grip[where], np.float64), 0.0, 1.0))
        result[and_] = (float(h.mean()) if h.size else 0.0, float(t_.mean()) if t_.size else 0.0)
    return result


def _colors_of_layers(h_, spot, layer):
    """В-4-3: (sRGB краски слоя `слой` в месте — среднее его цвета по покрытию, sRGB того, что под ним — грунт и слои
    ниже, как их видит глаз без света), 0–255."""
    from .paint import from_linear
    where = h_._region(spot)
    names = list(h_.layers)
    k_ = np.empty(np.asarray(h_.layers[names[0]].coverage[where]).shape + (3,), np.float64)
    k_[:] = h_.ground
    for and_ in names[:names.index(layer)]:
        with_ = h_.layers[and_]
        a = np.asarray(with_.coverage[where], np.float64)[..., None]
        if with_.skip is not None:
            k_ *= np.asarray(with_.skip[where], np.float64)
        k_ += (np.asarray(with_.color[where], np.float64) - k_) * a
    with_ = h_.layers[layer]
    a = np.asarray(with_.coverage[where], np.float64)[..., None]
    own = (np.asarray(with_.color[where], np.float64) * a).reshape(-1, 3).sum(0) / max(float(a.sum()), 1e-9)
    v8 = lambda lin: tuple(int(round(v)) for v in np.clip(from_linear(lin) * 255.0, 0, 255))
    return v8(own), v8(k_.reshape(-1, 3).mean(0))


def _layout_canvas(h_, spot, layer, mix_below):
    """Слои места против слоя хода — как их увидит `х.мазок(…, слой=слой, мешать_ниже=…)`: ход мешается с сырой краской
    своего слоя, с `мешать_ниже` — и слоёв под ним. Ответ: (раскладка стенда, сырая толщина, с которой мешается
    (или — для 'on_top' — сырая под ходом), {'stroke_t', 'mixes', 'does_not_mix', 'above'}, слово или None)."""
    by = _wet_of_layers(h_, spot)
    names = list(by)
    if layer in names:
        below, above = names[:names.index(layer)], names[names.index(layer) + 1:]
    else:
        below, above = names, []                     # слоя нет — мазок заведёт его наверху
    own = by.get(layer, (0.0, 0.0))[0]
    under = sum(by[and_][0] for and_ in below)
    layers = {'stroke_t': layer, 'mix_below': bool(mix_below),
            'mixes': [and_ for and_ in ([layer] if layer in by else []) + (below if mix_below else []) if by[and_][0] > WET],
            'not_mixes': [and_ for and_ in ([] if mix_below else below) if by[and_][0] > WET],
            'above': [and_ for and_ in above if by[and_][1] > WET]}
    words = []
    if layers['above']:
        words.append(f'над слоем {layer!r} в месте лежит краска слоёв {", ".join(map(repr, layers["above"]))} — на холсте '
                     'след будет под ней (прогноз — цвет самого следа, без неё)')
    mixes = own + (under if mix_below else 0.0)
    if mix_below and own > WET and under > WET:     # В-4-3: стенд в два слоя — лежащее своего над лежащим нижних
        if len(layers['mixes']) > 2:
            words.append(f'сырое в {len(layers["mixes"])} слоях — стенд кладёт два: свой и всё под ним одной заливкой '
                         '(цвет — как видно под слоем хода)')
        return 'two', (own, under), layers, ('; '.join(words) or None)
    if mixes > WET:
        layout = 'own' if own >= (under if mix_below else 0.0) else 'below'
        return layout, mixes, layers, ('; '.join(words) or None)
    if under > WET:
        words.insert(0, f'ход ляжет поверх: в слое {layer!r} сырого нет, а сырое под ним (слои '
                        f'{", ".join(map(repr, layers["not_mixes"]))}) ход не берёт — нужно мешать_ниже=True '
                        'или слой лежащего; доля — просвет и непокрытое, не смешение')
        return 'over', under, layers, '; '.join(words)
    raise ValueError(f'смешение_для: в месте {tuple(spot)} сырой краски нет (толщина × влажность ≈ 0) — по сухому '
                     'смешения нет: след ляжет поверх (`нагрузка_для`, `о.цвет`)')


def _lies(lies, canvas, thickness, underpainting, px, layer=None, mix_below=False, lies_in=None):
    """(rgb лежащего, (нагрузка заливки стенда, как), раскладка, слои, слово)."""
    if (thickness is not None) and (underpainting is not None):
        raise ValueError('смешение_для: толщина лежащего — одно из двух: толщина= (сырая, как `Слой.толщина`) или '
                         'подмалёвок= (нагрузка заливки)')
    try:
        t_ = tuple(float(v) for v in tuple(lies))
    except (TypeError, ValueError):
        t_ = ()
    sloi_h = 'base' if layer is None else str(layer)
    if len(t_) == 4:                                  # место холста модели
        if canvas is None:
            raise ValueError('смешение_для: лежит=(x0, y0, x1, y1) — место холста: дай и холст=х')
        if lies_in is not None:
            raise ValueError('смешение_для: лежит_в= — только без холста; с холст= слои места берутся с холста')
        rgb = tuple(canvas.mean(t_, light=False)['rgb'])
        layout, wet_amount, layers, word = _layout_canvas(canvas, t_, sloi_h, mix_below)
        if layout == 'two':
            if thickness is not None or underpainting is not None:
                raise ValueError('смешение_для: сырое места в двух слоях (слой хода и под ним, мешать_ниже) — толщины '
                                 'берутся с холста слой за слоем; толщина= и подмалёвок= не давай')
            low_side = _low_stand(px)
            if min(wet_amount) >= low_side:
                own_rgb, under_rgb = _colors_of_layers(canvas, t_, sloi_h)
                names = list(canvas.layers)
                pod_n = [and_ for and_ in names[:names.index(sloi_h)] if and_ in layers['mixes']]
                nr_under = any(_irregularity(canvas, t_, and_) > UNEVEN for and_ in pod_n)
                nr_own = _irregularity(canvas, t_, sloi_h) > UNEVEN
                if nr_under or nr_own:
                    word = '; '.join([with_ for with_ in (word,) if with_] + [
                        f'прогноз мимо до 10 L: сырое в двух слоях бороздами (σ/среднее толщины > {UNEVEN:g}) — '
                        'стенд кладёт оба своими рядами поперёк хода, борозды места не повторяет (на пробах — 1–10 L, '
                        'больше у толстого слоя хода бороздами вдоль хода); по ровному сырому — в 2 L; точнее — х.проба'])
                layers['layout'] = layout
                return rgb, ((under_rgb,) + _load_fill(wet_amount[1], px, nr_under),
                             (own_rgb,) + _load_fill(wet_amount[0], px, nr_own)), layout, layers, word
            little = sloi_h if wet_amount[0] < low_side else 'под ним'
            layout = 'own' if wet_amount[0] >= wet_amount[1] else 'below'
            word = '; '.join([with_ for with_ in (word,) if with_] + [
                f'сырое в двух слоях, но {"в слое " + repr(little) if little == sloi_h else little} его мало '
                f'({min(wet_amount):.3g} < {low_side:.3g} — тоньше заливки стенда): стенд кладёт всё ({sum(wet_amount):.3g}) одной '
                'заливкой цвета места'])
            thickness = sum(wet_amount)
        elif thickness is None and underpainting is None:
            thickness = wet_amount
    elif len(t_) == 3:
        from . import calibration as cal
        cal._color(t_)
        rgb = tuple(int(round(v)) for v in t_)
        lv = sloi_h if lies_in is None else str(lies_in)
        if lv == sloi_h:
            layout, word = 'own', None
        elif mix_below:
            layout, word = 'below', None
        else:
            layout = 'over'
            word = (f'ход ляжет поверх: лежащее в слое {lv!r}, ход — в {sloi_h!r} без мешать_ниже — с сырым под собой '
                     'не мешается; доля — просвет и непокрытое, не смешение')
        layers = {'stroke_t': sloi_h, 'mix_below': bool(mix_below), 'mixes': [] if layout == 'over' else [lv],
                'not_mixes': [lv] if layout == 'over' else [], 'above': []}
    else:
        raise ValueError(f'смешение_для: лежит={lies!r} — цвет сырой краски (r, g, b) или место холста (x0, y0, x1, y1) '
                         'с холст=')
    layers['layout'] = layout
    if underpainting is not None:
        n_ = float(underpainting)
        if not (FILL_LOADS[0] - 1e-9 <= n_ <= FILL_LOADS[-1] + 1e-9):
            near = min(max(n_, FILL_LOADS[0]), FILL_LOADS[-1])
            raise ValueError(f'смешение_для: подмалёвок {n_:g} вне стенда — нагрузка заливки {FILL_LOADS[0]:g}…'
                             f'{FILL_LOADS[-1]:g}; ближайшее — {near:g}')
        return rgb, (n_, 'even_const'), layout, layers, word
    if thickness is None:
        raise ValueError('смешение_для: сколько лежит — толщина= (сырая толщина, как `Слой.толщина`; с места холста — '
                         'сама) или подмалёвок= (нагрузка заливки рядами `плоская` 5 мм, `ровно=1`)')
    return rgb, _load_fill(float(thickness), px), layout, layers, word


def _clarify(forecast, target, n_, a, b, nj, step_count=4, exactly=0.02):
    """Корень перебора (сиды `СИДЫ_ПОИСКА`) — всеми сидами `СИДЫ`: ложное положение внутри отрезка сетки [a, b] по log
    нагрузки; в крутом месте 8 сидов и 24 расходятся на 0,05–0,1 доли. Ответ — прогноз в лучшей точке."""
    def in_(x):
        p_ = forecast(round(float(x), 4))
        p_.update(load=round(float(x), 4), pressure=nj)
        return p_
    best = in_(n_)
    if abs(best['share'] - target) <= exactly or a == b:
        return best
    la, lb = math.log(a), math.log(b)
    fa, fb = in_(a)['share'] - target, in_(b)['share'] - target
    for _ in range(step_count):
        if fa * fb > 0:
            break
        x = la + (lb - la) * fa / (fa - fb) if fa != fb else (la + lb) / 2
        p_ = in_(math.exp(x))
        f = p_['share'] - target
        if abs(f) < abs(best['share'] - target):
            best = p_
        if abs(f) <= exactly:
            break
        if f * fa < 0:
            lb, fb = x, f
        else:
            la, fa = x, f
    return best


def blend_for(brush, lies, color=None, share=None, load=None, pressure=None, kind=None, thinner=None, even_const=None,
                 thickness=None, underpainting=None, length=None, canvas=None, px_on_mm=None, layer=None, mix_below=False,
                 lies_in=None):
    """В-4: один ход по лежащей сырой краске числом — до кладки.

    лежит — сырая краска под ходом: цвет (r, g, b) с толщиной (`толщина=` — сырая, единицы `Слой.толщина`, или
    `подмалёвок=` — нагрузка заливки стенда 0,1–1) или место холста (x0, y0, x1, y1) с `холст=х`: цвет — `х.средний`
    места без света, толщина — сырая краска места (сумма слоёв толщина × влажность × (1 − 0,85 × схват)), если не дана.
    цвет — краска хода (sRGB, `Краска` — с неё и вид, `цвет(L, C, h)`), обязателен. Кисть — любая, как есть (копией). длина — ход, мм.

    С нагрузкой — прогноз: {'share' — доля тона лежащего в теле следа (0 — краска хода, 1 — лежащее; OKLab),
    'L', 'C', 'h', 'rgb', 'hex' — цвет тела следа (как `х.средний` средней половины хода и ширины), 'разброс_L',
    'разброс_доли' — по сиду (один ход гуляет на столько), 'answer' — среднее `о.цвет` и `о.сырое` хода, 'lies' —
    цвет, L и сырая толщина подмалёвка стенда, 'load', 'pressure'}. С заказом `доля=` — нагрузка под неё (нажим дан —
    при нём; нет — сперва 0,6, затем ближние 0,5, 0,65, 0,35, 0,8) и прогноз в этой точке; из нескольких нагрузок —
    наибольшая (кроет плотнее). Недостижимое и вне стенда — `ValueError` с ближайшим.

    Слой (В-4-2) — как у `х.мазок`: `слой=` — слой хода (умолчание 'base', как у мазка), `мешать_ниже=` — мешать и с
    сырым слоёв под ним. Ход берёт сырое только своего слоя (с `мешать_ниже` — и нижних). С `холст=` слои места
    читаются с холста: толщина — сырое тех слоёв, с которыми ход смешается; стенд кладёт заливку в свой слой, ход —
    в тот же слой ('own'), в слой над ней с `мешать_ниже` ('below') или без смешения ('on_top': сырое только под ходом,
    а он его не берёт — прогноз цвета есть, но 'word' и предупреждение: «ход ляжет поверх»). Без холста лежащее —
    в слое хода, иначе `лежит_в=` — имя его слоя (под слоем хода). В ответе 'layers': {'stroke_t', 'мешать_ниже', 'mixes',
    'does_not_mix', 'above', 'раскладка'}; 'word' — когда прогноз не о смешении или над ходом лежит чужой слой.

    Счёт — ход на своём стенде (`кисть/смешение.py`): гладкий грунт (166, 146, 129), подмалёвок — заливка рядами одной
    кроющей краской (сырая толщина 0,07–0,75 — ряды `ровно=1`, до 1,05 — без `ровно`, толще — два прохода), ход прямо поперёк рядов длиной
    `длина=` (мм, умолчание 45), 24 сида. Свой путь, зерно, прозрачный или многослойный подмалёвок,
    лежащее пятнами — ближе к `х.проба`. Только счёт: холст модели, кисть и журнал не меняются."""
    px = float(canvas.px_on_mm) if (canvas is not None and canvas.px_on_mm) else float(px_on_mm or PX)
    paint = _paint(color, kind)
    len_ = LENGTH if length is None else float(length)
    if not (LENGTHS[0] <= len_ <= LENGTHS[1]):
        near = min(max(len_, LENGTHS[0]), LENGTHS[1])
        raise ValueError(f'смешение_для: длина хода {len_:g} мм — стенд {LENGTHS[0]:g}…{LENGTHS[1]:g} мм; ближайшее — {near:g}')
    lies_rgb, nz, rk, layers, word = _lies(lies, canvas, thickness, underpainting, px, layer, mix_below, lies_in)

    def ready(p_):
        p_['layers'] = dict(layers)
        if word:
            p_['word'] = word
            warnings.warn('смешение_для: ' + word, stacklevel=3)
        return p_
    if thinner is not None and not (0.0 <= float(thinner) <= 1.0):
        raise ValueError(f'смешение_для: разбавитель {float(thinner):g} — от 0 до 1')
    if pressure is not None and not (0.05 <= float(pressure) <= 1.0):
        near = min(max(float(pressure), 0.05), 1.0)
        raise ValueError(f'смешение_для: нажим {float(pressure):g} — от 0,05 до 1; ближайшее — {near:g}')
    if share is None:
        if load is None:
            raise ValueError('смешение_для: дай нагрузка= (прогноз) или доля= (заказ)')
        n_ = _load(load)
        nj = PRESSURE if pressure is None else float(pressure)
        p_ = _forecast(brush, paint, lies_rgb, nz, n_, nj, thinner, even_const, px, len_, layout=rk)
        p_.update(load=n_, pressure=nj)
        return ready(p_)
    if load is not None:
        raise ValueError('смешение_для: с доля= нагрузку не давай — она и подбирается (нажим — можно)')
    target = float(share)
    if not (0.0 < target < 1.0):
        raise ValueError(f'смешение_для: доля {target:g} — от 0 до 1 (доля тона лежащего в следе)')
    pressures = (float(pressure),) if pressure is not None else (PRESSURE,) + tuple(sorted(PRESSURES, key=lambda v: abs(v - PRESSURE)))
    grid = LOAD_GRID
    least, naib, where = 2.0, -1.0, None
    for nj in pressures:
        v = np.array([_forecast(brush, paint, lies_rgb, nz, n_, nj, thinner, even_const, px, len_, SEEDS_SEARCH, rk)['share']
                      for n_ in grid]) - target
        if np.all(np.isfinite(v)):
            if least > v.min() + target:
                least = float(v.min() + target)
            if naib < v.max() + target:
                naib = float(v.max() + target)
        roots = []                                   # (нагрузка по сетке, отрезок сетки)
        for i in range(len(grid) - 1):
            if v[i] == 0 or v[i] * v[i + 1] < 0:
                a, b = math.log(grid[i]), math.log(grid[i + 1])
                t = v[i] / (v[i] - v[i + 1]) if v[i] != v[i + 1] else 0.0
                roots.append((math.exp(a + (b - a) * t), (grid[i], grid[i + 1])))
        if v[-1] == 0:
            roots.append((grid[-1], (grid[-1], grid[-1])))
        if roots:
            n_, (a, b) = roots[-1]
            return ready(_clarify(lambda x: _forecast(brush, paint, lies_rgb, nz, x, nj, thinner, even_const, px, len_,
                                                       layout=rk), target, float(n_), a, b, nj))
    if naib < 0:
        raise ValueError('смешение_для: у краски хода и лежащего один цвет — доли тона нет')
    near = least if target < least else naib
    than = f'нажим {pressures[0]:g}' if len(pressures) == 1 else f'нажимы {", ".join(f"{v:g}" for v in pressures)}'
    raise ValueError(f'смешение_для: доля {target:g} недостижима ({than}, нагрузка {grid[0]:g}…{grid[-1]:g}): ход берёт '
                     f'{least:.2f}…{naib:.2f} тона лежащего; ближайшее — {near:.2f}' +
                     ('; меньше лежащего — гуще краска, легче рука, подсушить лежащее (`х.подсушить`)' if target < least
                      else '; больше лежащего — тоньше краска и сильнее нажим, мягкая кисть или растушёвка вытертой'))
