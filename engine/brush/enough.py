"""О-1 (Д-1, К-13 баланса): на сколько мм пути хватит того, что на кисти, — `к.хватит(…)`, до кладки.

Живая краска (`к.набрать(цвет, количество)`) тратится от хода к ходу; модель узнавала, когда добирать, только пробой.
Здесь проба — на своём стенде в памяти, копией кисти: кисть модели, её холст и журнал не трогаются.

Почему стенд, а не таблица. Путь кисти зависит не только от пресета и ширины: от нагрузки, нажима, того, сколько на
кисти и что на кончиках. Таблица на каждую кисть не снимется; серия ходов стенда — 0,05–0,2 с на ход. От px холста путь
в мм не зависит (Р-1: запас ворса — в мм; `плоская` 6 мм — 174, 178 и 179 мм при 4, 8 и 16 px/мм), кроме кисти, узкой
на этом холсте (уже 24 px: её физика держит px — `круглая` 3 мм проходит 51 мм при 4 px/мм и 132 при 8 и 16).

Стенд: чистый гладкий грунт `ГРУНТ`, масштаб — холста модели (`холст=` или `px_на_мм=`); ходы прямо по `ход_мм`
(умолчание 40 мм) один за другим без добора, каждый своим рядом (сырое прошлого хода под следующим не лежит); сид
серии — один на все её ходы (`СИДЫ`, 12 серий). Мерка — `о.закрыто` хода. Порог — `доля` (умолчание 0,5) от закрытого
первым ходом той же кисти полной свежей загрузкой (`набрать(…, 1)`) той же нагрузкой и нажимом. «Хватит на N мм» —
путь до места, где закрыто ходов переходит порог: закрыто хода стоит в его середине, между серединами — линейно; до
середины первого — от закрытого свежей кистью. Ответ — среднее серий, разброс — их σ.
"""
import math
import warnings

import numpy as np

GROUND = (235, 232, 225)
SEEDS = tuple(7 * s + 3 for s in range(12))     # сид серии (тот же, что у стенда Приёмки 277 `путь12с.py`)
SHARE = 0.5
STROKE_T_MM = 40.0
STROKES_MM = (5.0, 400.0)
TO_MM = 2000.0                                  # дальше не меряется: «хватит больше 2000 мм»
FIELD_MM = 4.0                                   # от края стенда до хода, мм
ROWS = 12                                      # рядов на одном холсте стенда (дальше — новый)


def _px(brush, canvas, px_on_mm):
    if canvas is not None and getattr(canvas, 'px_on_mm', None):
        return float(canvas.px_on_mm)
    if px_on_mm:
        return float(px_on_mm)
    raise ValueError('хватит: дай холст= (или px_на_мм=) — стенд кладёт ходы в px холста, а кисть, узкая на нём '
                     '(уже 24 px), держит px: `круглая` 3 мм полной загрузкой проходит 51 мм при 4 px/мм и 132 при 8')


def _width_px(k_, px):
    return float(k_.width_mm) * px if k_.width_mm is not None else float(k_.width)


class _Stand:
    """Ряды ходов одной серии: холст за холстом по `РЯДОВ` рядов, кисть — своя копия."""

    def __init__(self, brush, px, stroke_t_mm, pressure, load, thinner, seed):
        self.k_, self.px, self.L, self.pressure, self.seed = brush, px, float(stroke_t_mm), pressure, int(seed)
        self.d_ = {}
        if load is not None:
            self.d_['load'] = load
        if thinner:
            self.d_['thinner'] = float(thinner)
        self.sh_ = _width_px(brush, px)
        self.step = max(self.sh_ * 1.6, 3.0 * px)
        self.h_, self.row = None, ROWS

    def stroke_t(self):
        from .canvas import Canvas
        from .path import path_with_pressure
        if self.row >= ROWS:
            field = FIELD_MM * self.px + self.sh_
            self.h_ = Canvas(int(round(self.L * self.px + 2 * field)), int(round(ROWS * self.step + 2 * field)), ground=GROUND,
                           px_on_mm=self.px, cores=1, hints=False)
            self.field, self.row = field, 0
        y = self.field + (self.row + 0.5) * self.step
        self.row += 1
        t_ = [(self.field, y), (self.field + self.L * self.px, y)]
        if self.pressure is not None:
            t_ = path_with_pressure(t_, self.sh_, pressure=float(self.pressure), seed=self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            resp_ = self.h_.stroke(t_, None, self.k_, seed=self.seed, **self.d_)
        return 0.0 if resp_ is None else float(resp_.closed)


def _fresh(brush):
    """Та же кисть с той же краской полной свежей загрузкой, без подобранного на кончиках."""
    from .tool import Loaded
    from .numbers import _BASKETS
    n_ = brush.with_()
    kr = brush._paint
    n_._paint = Loaded(tuple(kr), np.ones(_BASKETS), np.ones(_BASKETS))
    return n_


def _path(z_, threshold, L, z0):
    """мм до места, где закрыто переходит порог: з — закрыто ходов по порядку (последний — ниже порога или нет)."""
    xs = [0.0] + [(i + 0.5) * L for i in range(len(z_))]
    ys = [z0] + list(z_)
    for i in range(1, len(ys)):
        if ys[i] < threshold:
            a, b = ys[i - 1], ys[i]
            t = (a - threshold) / (a - b) if a > b else 0.0
            return xs[i - 1] + min(max(t, 0.0), 1.0) * (xs[i] - xs[i - 1]), True
    return None, False


def enough(brush, pressure=None, share=SHARE, load=None, stroke_t_mm=STROKE_T_MM, thinner=None,
           canvas=None, px_on_mm=None):
    """О-1: `к.хватит(…)` — на сколько мм пути хватит живой краски, что сейчас на кисти, — до кладки; кисть, холст и
    журнал не трогаются. Ходы по `ход_мм` этой кистью, этим нажимом (None — как ход точками (x, y)) и нагрузкой (None —
    кисти) без добора, пока `закрыто` хода не упадёт ниже `доля` закрытого свежей полной кистью той же нагрузки. Масштаб
    — холста (`холст=` или `px_на_мм=`, обязателен: стенд — в px холста). Ответ — словарь: 'mm', 'strokes_', 'разброс_мм',
    'закрыто_свежей', 'threshold', 'закрыто_ходов' (среднее серий по ходам), 'remaining', 'more' (если за `ДО_ММ` не
    кончилась), … Справочник «Краска на кисти»."""
    from .tool import Loaded
    kr = brush._paint
    if not isinstance(kr, Loaded):
        raise ValueError('хватит: краска на кисти не живая — ' + (
            'кисть не набрана: `к.набрать(цвет, количество)`' if kr is None else
            'набрана без количества (или ход с цветом): кисть полна на каждом ходе, хватит её всегда; '
            'живая — `к.набрать(цвет, 1)`'))
    if brush.shape == 'palette_knife':
        raise ValueError('хватит: мастихин краску не тратит ворсом — путь не меряется')
    px = _px(brush, canvas, px_on_mm)
    L = float(stroke_t_mm)
    if not (STROKES_MM[0] <= L <= STROKES_MM[1]):
        raise ValueError(f'хватит: ход_мм {L:g} — от {STROKES_MM[0]:g} до {STROKES_MM[1]:g}; ближайшее — '
                         f'{min(max(L, STROKES_MM[0]), STROKES_MM[1]):g}')
    d_ = float(share)
    if not 0.0 < d_ < 1.0:
        raise ValueError(f'хватит: доля {share} — от 0 до 1, не включая (0,5 — вдвое беднее свежей кисти)')
    if pressure is not None and not (0.05 <= float(pressure) <= 1.0):
        raise ValueError(f'хватит: нажим {float(pressure):g} — от 0,05 до 1; None — как ход точками (x, y)')
    if thinner is not None and not (0.0 <= float(thinner) <= 1.0):
        raise ValueError(f'хватит: разбавитель {float(thinner):g} — от 0 до 1')
    until = int(math.ceil(TO_MM / L))
    series_all = []                                  # (стенд, закрыто свежей, закрыто ходов, мм или None)
    for seed in SEEDS:
        z0 = _Stand(_fresh(brush), px, L, pressure, load, thinner, seed).stroke_t()
        st, z_, n = _Stand(brush.copy(), px, L, pressure, load, thinner, seed), [], None
        while n is None and len(z_) < until:
            z_.append(st.stroke_t())
            n = _path(z_, d_ * z0, L, z0)[0]
        series_all.append([st, z0, z_, n])
    longer = max(len(with_[2]) for with_ in series_all)     # закрыто по ходам — у всех серий до одного хода
    for with_ in series_all:
        while len(with_[2]) < longer:
            with_[2].append(with_[0].stroke_t())
    reached = sum(with_[3] is not None for with_ in series_all)
    mm = [until * L if with_[3] is None else with_[3] for with_ in series_all]
    fresh, rows = [with_[1] for with_ in series_all], [with_[2] for with_ in series_all]
    m_ = np.asarray(mm)
    along_strokes = [round(float(v), 4) for v in np.mean(np.asarray(rows), axis=0)]
    with np.errstate(all='ignore'):
        resp_ = {'mm': round(float(m_.mean()), 1), 'stroke_count': round(float(m_.mean()) / L, 2), 'spread_mm': round(float(m_.std()), 1),
             'closed_fresh': round(float(np.mean(fresh)), 4), 'threshold': round(d_ * float(np.mean(fresh)), 4), 'share': d_,
             'closed_passes': along_strokes, 'remaining': brush.remaining, 'stroke_t_mm': L, 'px_on_mm': px,
             'pressure': None if pressure is None else float(pressure), 'seed_count': len(SEEDS)}
    if reached < len(SEEDS):
        resp_['more'] = (f'в {len(SEEDS) - reached} сериях из {len(SEEDS)} закрыто не упало ниже порога за {TO_MM:g} мм: '
                       f'хватит больше {TO_MM:g} мм')
    return resp_


class Load(float):
    """О-1: ответ `нагрузка_для` у кисти с живой краской — то же число (им и кладут) с полями остатка."""
    enough = enough_mm = on_stroke_t = None

    def __reduce__(self):
        return float, (float(self),)


PX_FORECAST = 8.0                               # px холста прогнозов без `px_на_мм` (как у калибровки)


def with_remainder(response, brush, pressure, thinner, px_on_mm, length, plan=False):
    """О-1: прогноз (`нагрузка_для` — число, `план_покрытия` — словарь) и остаток кисти: у кисти без живой краски — ответ
    как есть (бит в бит), иначе — с путём остатка `хватит` этой нагрузкой и нажимом. длина — мм хода (ряда)."""
    from .tool import Loaded
    if length is not None and not float(length) > 0.0:
        raise ValueError(f'длина {length} — мм хода (ряда), больше 0')
    if not isinstance(getattr(brush, '_paint', None), Loaded):
        return response
    n_ = response['load'] if plan else float(response)
    h_ = enough(brush, pressure=pressure, load=n_, thinner=thinner or None, px_on_mm=px_on_mm or PX_FORECAST)
    mm = h_['mm']
    if plan:
        response = dict(response, enough_mm=mm, enough=h_)
        if length is not None:
            response['rows_to_refill'] = int(mm // float(length))
        return response
    resp_ = Load(n_)
    resp_.enough, resp_.enough_mm = h_, mm
    if length is not None:
        resp_.on_stroke_t = bool(mm >= float(length))
    return resp_
