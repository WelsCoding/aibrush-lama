"""К-5 (К-17 баланса): мягкость края числом — `край_для`: какой край (`о.край`: кайма в мм и px, рваность, слово)
даст один ход до кладки, и что взять под заказ каймы — нагрузку, нажим и, если нужно, поле `кайма` кисти.

Почему стенд, а не таблица (замер Движка 191, 960 точек × 3 сида). Кайма идёт не за одним числом: у `мягкая` 32 по
сухому она растёт от тяжёлой руки к лёгкой (0,12 → 0,35 мм), по сырому — наоборот и не монотонно: нагрузка 0,05–0,1
кладёт 0,06 мм, 0,2–0,3 — 0,42 мм; сырое толщиной 0,1 гасит кайму совсем, 0,3–0,4 даёт самую широкую, 0,7 — снова
уже. Поле `кайма` у щетины расширяет край (плоская 40: 0,25 → 0,62 мм), круглая 22 по сырому больше 0,23 мм не даёт.
Кисть модели — любая, с любыми полями; таблица на каждую не снимется. Поэтому счёт — сам ход на своём стенде в памяти:
ход 0,06–0,15 с; прогноз — 24 сида (48, где один ход гуляет на 0,08 мм и больше), 2–7 с; заказ — перебор сетки по
6 сидов и сверка лучших всеми, по сухому 20–110 с, по сырому 70–150 с.

Стенд (в мм — тот же при любом `px_на_мм`; при 8 px/мм — 600×200 px): чистый грунт (166, 146, 129), гладкий; ход
`путь_с_нажимом` прямо, 50 мм (`длина=` 10–200), от 12,5 мм с края, посередине высоты, краской (40, 40, 60), в слой
'base', кистью модели (её копией), сиды `СИДЫ` 101–124. По сырому — под ходом в том же слое заливка: `плоская`
5 мм рядами вдоль хода, шаг 3,25 мм, `ровно=1`, нажим 0,6, светлой (220, 200, 160), сиды 50 + номер ряда; нагрузка
заливки — 0,6 (`по_сырому=True`) или по кривой сырой толщины (`по_сырому=` числом, или место холста).

Мерка — `о.край` хода (`ответ.py`: кайма — px от 10 до 50 % уровня тела поперёк хода, медиана двух сторон). Слово —
большинство по сидам. Только счёт: холст, кисть и журнал модели не трогаются.
"""
import math
import warnings

import numpy as np

GROUND = (166, 146, 129)
PX = 8.0
LENGTH = 50.0                                # ход стенда, мм
LENGTHS = (10.0, 200.0)
FIELD_MM = 12.5                              # от края стенда до хода, мм
HEIGHT_MM = 25.0
PAINT = (40, 40, 60)
FILL = (220, 200, 160)
ROWS_MM = (5.0, 3.25, 5.0, 21.25)           # ширина `плоская` заливки, шаг рядов, от края стенда по x, по высоте —
                                            # до последнего ряда (ряды от 5 мм до 21,25 мм)
LOAD_FILL = 0.6                      # `по_сырому=True`
FILL_LOADS = (0.15, 0.3, 0.45, 0.6, 0.8, 1.0)   # кривая сырой толщины (под `по_сырому=` числом)
SEEDS = tuple(range(101, 125))               # прогноз
SEEDS_SEARCH = SEEDS[:6]                      # перебор под заказ
SEEDS_WIDER = tuple(range(101, 149))          # прогноз, где один ход гуляет на ШУМ и больше: 48 сидов
NOISE = 0.08                                  # мм σ по сиду — с него в ответе 'шум' (по сырому — 0,1–0,2 мм)
LOAD_GRID = (0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.65, 0.85)
GRID_PRESSURE = (0.35, 0.5, 0.65, 0.85)
FIELDS_BORDER = (0.15, 0.3, 0.5, 0.7)          # поле `кайма` кисти, если её как есть не хватает (по возрастанию)
TOLERANCE = (0.04, 0.12)                       # своя цель перебора: в max(0,04 мм, 12 %) от заказа (приёмка — 0,08 / 25 %)
WEIGHT_SPREAD = 1.0                          # точка перебора судится |μ − заказ| + σ: ровная лучше точной (по сырому
                                            # один ход гуляет на 0,1–0,2 мм)
CHECKS = 4                                  # лучших точек перебора, что сверяются всеми `СИДЫ`
WITHOUT_PRICE = (0.85, 10.0)                     # Долг-т: закрыто не ниже и тон следа от цвета краски не дальше (L) — край «без цены»
WET = 1e-3                                 # сырая толщина, ниже которой ход идёт по сухому
_FILL = {}                               # (нагрузка, px, длина) -> Холст стенда (память процесса)
_CURVES = {}                                # (px, длина) -> [(нагрузка заливки, толщина)]


def _px(v, px):
    return float(v) * px


def _canvas(px, len_):
    from .canvas import Canvas
    return Canvas(int(round((float(len_) + 2 * FIELD_MM) * px)), int(round(HEIGHT_MM * px)), ground=GROUND, px_on_mm=px,
                 cores=1, hints=False)


def _window(px, len_):
    """Окно хода стенда (x0, y0, x1, y1), px: средняя половина длины, ±1 мм поперёк — там меряется сырая толщина."""
    a, b = _px(FIELD_MM, px), _px(FIELD_MM + len_, px)
    yc = _px(HEIGHT_MM / 2, px)
    return (int(a + (b - a) / 4), int(yc - px), int(b - (b - a) / 4), int(yc + px) + 1)


def fill(load, px=PX, len_=LENGTH):
    """Холст стенда: None — сухой грунт; число — сырая заливка этой нагрузкой (ряды вдоль хода). Копией из памяти."""
    import copy
    if load is None:
        return _canvas(px, len_)
    key = (round(float(load), 4), float(px), round(float(len_), 2))
    if key not in _FILL:
        from .brush import Brush
        from .path import path_with_pressure
        from . import calibration as cal
        import os
        h_ = _canvas(px, len_)
        sh_, step, from2, until = (_px(v, px) for v in ROWS_MM)
        k_ = Brush.from_file(os.path.join(cal._PRESETS, 'flat.json'), width=sh_)
        x1 = h_.width - from2
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            y, i = from2, 0
            while y <= until + 1e-6:
                t_ = path_with_pressure([(from2, y), (x1, y)], sh_, pressure=0.6, seed=50 + i)
                h_.stroke(t_, FILL, k_, seed=50 + i, load=float(load), even_const=1, layer='base')
                y, i = y + step, i + 1
        if len(_FILL) >= 16:
            _FILL.pop(next(iter(_FILL)))
        _FILL[key] = h_
    return copy.deepcopy(_FILL[key])


def thickness_stand(load, px=PX, len_=LENGTH):
    """Сырая толщина заливки стенда под ходом (единицы `Слой.толщина`, как `смешение.сырая_толщина`)."""
    from .blending import wet_thickness
    return wet_thickness(fill(load, px, len_), _window(px, len_))


def _curve(px, len_):
    key = (float(px), round(float(len_), 2))
    if key not in _CURVES:
        _CURVES[key] = [(n_, thickness_stand(n_, px, len_)) for n_ in FILL_LOADS]
    return _CURVES[key]


def _load_fill(thickness, px, len_):
    k_ = _curve(px, len_)
    t_ = [v for _, v in k_]
    if not (t_[0] - 1e-9 <= thickness <= t_[-1] + 1e-9):
        near = min(max(thickness, t_[0]), t_[-1])
        raise ValueError(f'край_для: сырое под ходом {thickness:.3f} — стенд кладёт заливку {t_[0]:.3f}…{t_[-1]:.3f}; '
                         f'ближайшее — {near:.3f}' + ('; тоньше — ход почти по сухому: по_сырому=None'
                                                      if thickness < t_[0] else ''))
    return float(np.interp(thickness, t_, [n_ for n_, _ in k_]))


def _wet_film(along_wet, canvas, spot, layer, px, len_):
    """(нагрузка заливки стенда или None, сырая толщина под ходом, откуда)."""
    if spot is not None:
        if canvas is None:
            raise ValueError('край_для: место= читается с холст=х')
        from .blending import _wet_of_layers
        sl = _wet_of_layers(canvas, tuple(int(round(v)) for v in spot))
        and_ = layer or 'base'
        t_ = sl.get(and_, (0.0, 0.0))[0]
        if along_wet is not None and along_wet is not True:
            raise ValueError('край_для: место= или по_сырому= числом — одно из двух')
        if t_ < WET:
            return None, round(t_, 4), f'место, слой {and_!r}: сухо'
        return _load_fill(t_, px, len_), round(t_, 4), f'место, слой {and_!r}'
    if along_wet is None or along_wet is False:
        return None, 0.0, 'dry_state'
    if along_wet is True:
        return LOAD_FILL, round(thickness_stand(LOAD_FILL, px, len_), 4), 'стенд: заливка 0,6'
    t_ = float(along_wet)
    if t_ < WET:
        return None, 0.0, 'dry_state'
    return _load_fill(t_, px, len_), round(t_, 4), 'thickness'


def zamer_hoda(h_, brush, load, pressure, seed, px=PX, len_=LENGTH, thinner=None, paint=PAINT):
    """Один ход стенда по холсту `х` (кладёт на `х`!) — ответ мазка. Им же меряется живое в тесте пункта."""
    from .path import path_with_pressure
    sh_ = float(brush.width)
    yc = _px(HEIGHT_MM / 2, px)
    t_ = path_with_pressure([(_px(FIELD_MM, px), yc), (_px(FIELD_MM + len_, px), yc)], sh_, pressure=float(pressure), seed=seed)
    d_ = {'thinner': float(thinner)} if thinner else {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return h_.stroke(t_, paint, brush.copy(), seed=seed, load=load, layer='base', **d_)


def _forecast(brush, nz, load, pressure, px, len_, thinner, paint, seeds=SEEDS):
    base = fill(nz, px, len_)
    with_ = base.snapshot()
    k_, r_, words, close, tone = [], [], [], [], []
    for seed in seeds:
        resp_ = zamer_hoda(base, brush, load, pressure, seed, px, len_, thinner, paint)
        base.rollback(with_)
        if resp_ is None or resp_.edge is None:
            k_.append(0.0), r_.append(0.0), words.append('нет следа')
            continue
        close.append(float(resp_.closed)), tone.append(float(resp_.color['L']))
        k_.append(float(resp_.edge['border'])), r_.append(float(resp_.edge['tornness'])), words.append(resp_.edge['word'])
    k_ = np.asarray(k_) / px
    if seeds == SEEDS and float(k_.std()) >= NOISE:                # гуляет — точнее среднее: 48 сидов
        return _forecast(brush, nz, load, pressure, px, len_, thinner, paint, SEEDS_WIDER)
    word = max(set(words), key=lambda w: (words.count(w), w))
    noise = ({'noise': f'один ход гуляет на ±{float(k_.std()):.2f} мм: в кайму {float(k_.mean()):.2f} попадает среднее ходов, '
                   f'а один ход — в ±{2 * float(k_.std()):.2f}; ровнее — по сухому или другой нагрузкой'}
           if float(k_.std()) >= NOISE else {})
    price = _price(close, tone, float(k_.mean()), paint, nz is not None) if tone else {}
    return {**noise, **price, 'border_mm': round(float(k_.mean()), 3), 'border_px': round(float(k_.mean() * px), 2),
            'spread_mm': round(float(k_.std()), 3), 'torn_px': round(float(np.mean(r_)), 2), 'word': word,
            'words': {w: words.count(w) for w in sorted(set(words))}, 'seed_count': len(seeds)}


def _price(closed, tone, border, paint, along_wet):
    """Долг-т: чем заплачено за край — закрыто и тон тела следа (L серой шкалы, как `о.цвет`) против цвета краски, и
    словом. Бледнее — тон ушёл от краски к лежащему под ходом (грунту стенда, по сырому — заливке), темнее он стал или
    светлее — по обеим L."""
    from .eye import lightness
    z_, L = float(np.mean(closed)), float(np.mean(tone))
    Lk = float(lightness(np.asarray(paint, np.float64)))
    Ln = float(lightness(np.asarray(FILL if along_wet else GROUND, np.float64)))
    d = (L - Lk) * (1.0 if Ln >= Lk else -1.0)                # > 0 — ушёл к лежащему
    tone_text = (f'ход бледнее заказанного цвета на {abs(d):.0f} L: след L {L:.0f}, краска L {Lk:.0f}' if d >= 0.5 else
            f'тон следа L {L:.0f}, краски L {Lk:.0f}')
    expensive = z_ < WITHOUT_PRICE[0] or d > WITHOUT_PRICE[1]
    word = f'кайма {border:.2f} мм — ' + (f'ценой: закрыто {z_:.2f}, {tone_text}' if expensive else f'без цены: закрыто {z_:.2f}, {tone_text}')
    return {'closed': round(z_, 3), 'tone': round(L, 1), 'paler': round(d, 1), 'price': word.replace('.', ',')}


def _load(load):
    from .tool import LOADS as NAMES
    if isinstance(load, str):
        if load not in NAMES or load == 'dry':
            raise ValueError(f'край_для: нагрузка {load!r} — числом или {", ".join(k_ for k_ in NAMES if k_ != "dry")}')
        return float(NAMES[load])
    n_ = float(load)
    if not (0.03 <= n_ <= 1.0):
        raise ValueError(f'край_для: нагрузка {n_:g} — от 0,03 до 1; ближайшее — {min(max(n_, 0.03), 1.0):g}')
    return n_


def _tolerance(target):
    return max(TOLERANCE[0], TOLERANCE[1] * target)


def edge_for(brush, border_mm=None, load=None, pressure=None, along_wet=None, canvas=None, spot=None, layer=None,
             field=True, length=None, px_on_mm=None, thinner=None, color=None):
    """К-5: край одного хода числом — до кладки; ничего не кладёт.

    С `нагрузка=` (и `нажим=`, умолчание 0,6) — прогноз `о.край`: {'кайма_мм', 'кайма_px', 'разброс_мм' (σ по сиду),
    'рваность_px', 'word' ('soft' / 'hard' / 'torn' — большинство сидов), 'words', 'of_seeds' (24; где один ход
    гуляет на 0,08 мм и больше — 48), 'шум' (только тогда: словом, на сколько гуляет один ход), 'load', 'pressure',
    'кайма_кисти' (поле кисти), 'wet_': {'thickness', 'откуда'}}; и цена края (Долг-т): 'closed' (`о.закрыто`), 'tone'
    (L тела следа), 'бледнее' (на сколько L тело следа ушло от краски к лежащему под ходом), 'цена' — словом: «кайма
    0,50 мм — ценой: закрыто 0,29, ход бледнее заказанного цвета на 80 L: …» или «— без цены: …». Цвет — `цвет=` (без
    него краска стенда (40, 40, 60)), под ходом — грунт стенда или его светлая заливка: на своём листе сдвиг тона другой,
    `закрыто` — то же.

    С заказом `кайма_мм=` — то же в точке, где 24 сида дают кайму ближе всего к заказу, и что взять: 'load',
    'pressure', 'поле' — {} или {'border': v} (поле кисти, если её как есть не хватило; `поле=False` — не трогать), 'brush' —
    копия кисти с этим полем (её и класть). Нажим дан — только при нём. Шире или уже достижимого — `ValueError` с
    ближайшим и тем, чем делать иначе (шире 0,7 мм — растушёвкой: `х.переход`, рецепт «Пятно со спадом»).

    Сырое под ходом: `по_сырому=None` — сухой грунт; `True` — заливка стенда нагрузкой 0,6 (сырая толщина ~0,39);
    число — сырая толщина слоя хода (единицы `Слой.толщина`, как `смешение_для(толщина=)`, стенд 0,10…0,72); или
    `холст=х, место=(x0, y0, x1, y1)` — толщина сырого слоя хода `слой=` (умолчание 'base') в месте; холст только
    читается. Ход берёт сырое только своего слоя: сырое в других слоях кайму не меняет.

    Стенд — `кисть/край.py`: прямой ход 50 мм (`длина=`), гладкий грунт, сырое — ровные ряды одной краской вдоль хода.
    Свой путь, зерно, борозды места — ближе к `х.проба`."""
    px = float(canvas.px_on_mm) if (canvas is not None and canvas.px_on_mm) else float(px_on_mm or PX)
    len_ = LENGTH if length is None else float(length)
    if not (LENGTHS[0] <= len_ <= LENGTHS[1]):
        raise ValueError(f'край_для: длина хода {len_:g} мм — стенд {LENGTHS[0]:g}…{LENGTHS[1]:g} мм; ближайшее — '
                         f'{min(max(len_, LENGTHS[0]), LENGTHS[1]):g}')
    if pressure is not None and not (0.05 <= float(pressure) <= 1.0):
        raise ValueError(f'край_для: нажим {float(pressure):g} — от 0,05 до 1; ближайшее — {min(max(float(pressure), 0.05), 1.0):g}')
    if thinner is not None and not (0.0 <= float(thinner) <= 1.0):
        raise ValueError(f'край_для: разбавитель {float(thinner):g} — от 0 до 1')
    paint = PAINT if color is None else tuple(int(round(float(v))) for v in tuple(color)[:3])
    nz, thickness, from_where = _wet_film(along_wet, canvas, spot, layer, px, len_)
    wet_data = {'thickness': thickness, 'from_where': from_where}
    own_paint = float(getattr(brush, 'border', 0.0) or 0.0)

    def result(p_, k_, n_, nj, field_out):
        p_.update(load=round(float(n_), 4), pressure=float(nj), border_brushes=round(float(getattr(k_, 'border', 0.0) or 0.0), 3),
                 wet_data=dict(wet_data), field=dict(field_out))
        return p_

    if border_mm is None:
        if load is None:
            raise ValueError('край_для: дай нагрузка= (прогноз) или кайма_мм= (заказ)')
        n_ = _load(load)
        nj = 0.6 if pressure is None else float(pressure)
        return result(_forecast(brush, nz, n_, nj, px, len_, thinner, paint), brush, n_, nj, {})
    if load is not None:
        raise ValueError('край_для: с кайма_мм= нагрузку не давай — она и подбирается (нажим — можно)')
    target = float(border_mm)
    if not (0.0 < target <= 5.0):
        raise ValueError(f'край_для: кайма {target:g} мм — больше 0 (мм, от 10 до 50 % тела поперёк хода)')
    pressures = (float(pressure),) if pressure is not None else GRID_PRESSURE
    brushes = [(brush, {})]
    if field and getattr(brush, 'shape', '') != 'palette_knife':
        brushes += [(brush.with_(border=v), {'border': v}) for v in FIELDS_BORDER if v > own_paint + 1e-6]
    points, verified, checked = [], [], set()       # точки: (оценка, μ, σ, i кисти, нагрузка, нажим)
    for i, (k_, _) in enumerate(brushes):
        for n_ in LOAD_GRID:
            for nj in pressures:
                p_ = _forecast(k_, nz, n_, nj, px, len_, thinner, paint, SEEDS_SEARCH)
                if p_['word'] != 'нет следа':
                    μ, σ = p_['border_mm'], p_['spread_mm']
                    points.append((abs(μ - target) + WEIGHT_SPREAD * σ, μ, σ, i, n_, nj))
        if not points:
            continue
        if not any(t_[3] == i and abs(t_[1] - target) <= _tolerance(target) for t_ in points) and i + 1 < len(brushes):
            continue                                 # эта кисть не достаёт — шире полем
        for score, μ, σ, j, n_, nj in sorted(points)[:CHECKS]:     # лучшие — всеми сидами; кисть, что достала, — без шире
            if (j, n_, nj) in checked:
                continue
            checked.add((j, n_, nj))
            p_ = _forecast(brushes[j][0], nz, n_, nj, px, len_, thinner, paint)
            verified.append((abs(p_['border_mm'] - target) + WEIGHT_SPREAD * p_['spread_mm'], p_, j, n_, nj))
            if abs(p_['border_mm'] - target) <= _tolerance(target) and p_['spread_mm'] <= max(0.05, 0.2 * target):
                break
        _, p_, j, n_, nj = min(verified, key=lambda t_: t_[0])
        if abs(p_['border_mm'] - target) <= max(0.08, 0.25 * target):
            k_, field_out = brushes[j]
            p_ = result(p_, k_, n_, nj, field_out)
            p_['brush'] = k_.copy()
            return p_
    if not points:
        raise ValueError('край_для: ход не оставляет следа ни при какой нагрузке и нажиме сетки — кисть или краска?')
    _, μ, σ, i, n_, nj = min(points, key=lambda t_: abs(t_[1] - target))     # ближайшее без веса разброса — тоже 24 сидами
    if (i, n_, nj) not in checked:
        verified.append((0.0, _forecast(brushes[i][0], nz, n_, nj, px, len_, thinner, paint), i, n_, nj))
    _, p_, i, n_, nj = min(verified, key=lambda t_: abs(t_[1]['border_mm'] - target))   # ближайшее — проверенное 24 сидами
    if abs(p_['border_mm'] - target) <= max(0.08, 0.25 * target):   # проверенное в допуске заказа — заказ, не ошибка
        k_, field_out = brushes[i]
        p_ = result(p_, k_, n_, nj, field_out)
        p_['brush'] = k_.copy()
        return p_
    field_out = brushes[i][1]
    than = (f'нажим {pressures[0]:g}' if len(pressures) == 1 else 'нажим 0,35…0,85') + ', нагрузка 0,05…0,85' + (
        f', поле кайма до {max(own_paint, FIELDS_BORDER[-1]):g}' if field and len(brushes) > 1 else ', поле кисти как есть')
    if target > p_['border_mm']:
        advice = ('; шире одним ходом нельзя — растушёвкой поверх: `х.переход` (рецепт «Пятно со спадом»)'
                 + ('' if field or own_paint >= FIELDS_BORDER[-1] else ', или поле=True — шире полем кисти'))
    else:
        advice = '; уже — тяжелее рука (нагрузка больше), щетиной без каймы, по сухому или подсушенному'
    pk = field_out
    near = (f'{p_["border_mm"]:.2f} ± {p_["spread_mm"]:.2f} мм (нагрузка {n_:g}, нажим {nj:g}' + (f', поле кайма {pk["border"]:g}' if pk else '')
            + (f'; закрыто {p_["closed"]:.2f}' if 'closed' in p_ else '') + ')')
    wet = '' if nz is None else f', по сырому {thickness:.2f}'
    raise ValueError(f'край_для: кайма {target:g} мм недостижима ({than}{wet}): ближайшее — {near}' + advice)
