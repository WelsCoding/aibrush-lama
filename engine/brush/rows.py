"""В-3: серия рядов числом — `план_покрытия`: сколько проходов параллельных рядов и какая нагрузка дадут покрытие.

Серия — параллельные прямые ряды одной кистью с шагом `шаг_рядов` (доля ширины кисти `кисть.ширина`, px); проход —
все ряды поля один раз; следующий проход — те же ряды заново (по сырому подряд или по высохшему предыдущему). Покрытие —
1 − просвет грунта (`х.просвет`) в середине поля, без крайних рядов.

Закон накопления (замер живых серий, смена Движка 186). Просвет сквозь краску в точке — произведение просветов ходов,
что легли в неё (так `х.просвет` и считает свет сквозь слои и плёнки), а ходы с разными сидами между собой
независимы. Значит, оптическая глубина серии D = −ln просвета в точке — сумма глубин рядов: D(y) = Σ_k D₁(y − k·шаг),
где D₁(u) — поперечный профиль глубины одиночного хода. Покрытие поля — 1 − среднее exp(−D) поперёк. Три поправки,
снятые узлом таблицы: `снятие` — ряд, ложась на сырой соседний ряд своего прохода, снимает долю его глубины под собой
(прозрачная нагрузки 0,2 — до 0,5; отрицательное — затёк в просветы соседа и прибавил); `поверх` — во сколько раз
глубже ложится ход по высохшей краске прежних проходов (кроющая малой нагрузкой — до 1,2: ловит рельеф);
`поверх_сырого` — то же по сырой (прозрачная густая — 0,6–0,8: снимает прежний проход).

Профиль и снятие — таблица `ряды.json` рядом с модулем: пресет × ширина × нагрузка (14 узлов) × нажим × вид ×
разбавитель (узлы 0, 1 — в файле, 0,3, 0,5, 0,7 — по файлу на узел, `калибровка`) → профиль глубины D₁(u) (u — расстояние от оси хода в ширинах кисти, `U`) и `снятие`; между узлами —
по log ширины, нажиму и log нагрузки. Узел — среднее трёх сидов (кисть уже 2,5 мм — восьми) хода 45 мм
тёмно-синей краской (70, 80, 110) по грунту (166, 146, 129) при 8 px/мм; снятие — пара ходов по сырому со сдвигом в
полширины против одного, поверх — второй ход в то же место по высохшему и по сырому. Не кроющая краска другого цвета: глубина профиля — во столько раз больше или меньше, во
сколько глубина одиночного хода этим цветом против тёмно-синего по таблице одиночного хода (`калибровка`).
Пересчёт — `python3 -m кисть.ряды --пересчитать [--процессов 16]` (~1,5 ч на 10 процессах); хеш — хеш физики таблицы
одиночного хода и код замера узла этого модуля.

Только счёт: холст, кисть и журнал не трогаются, ничего не кладётся.
"""
import inspect
import json
import math
import os
import sys
import textwrap
import warnings

import numpy as np

from . import calibration as cal

FILE = os.path.join(cal._PACKAGE, 'rows.json')

# ----------------------------------------------------------------- стенд узла
U = tuple(round(-1.2 + 0.025 * i, 3) for i in range(97))        # поперёк, в ширинах кисти от оси хода
SEEDS = (1, 2, 3)
SEEDS_NARROW = tuple(range(1, 9))
WIDTHS_MM = {'flat': (2.0, 4.0, 9.0, 18.0), 'soft': (1.0, 2.0, 5.0, 15.0), 'flat_narrow': (0.75, 1.5, 2.5),
             'round_': (1.0, 2.0, 3.5, 7.0), 'dry': (2.0, 6.0, 12.0), 'liner': (0.25, 0.5), 'palette_knife': (2.0, 5.5, 8.0)}
LOADS = (0.002, 0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.45, 0.65, 0.9)   # кроющая встаёт 0,02–0,05 — там чаще
PRESSURES = (0.3, 0.6, 0.8)
STEP = (0.4, 1.2)               # шаг рядов, доли ширины кисти
PASSES = 8                   # больше проходов план не предлагает
SDVIG = 0.5                    # пара ходов узла для снятия по сырому: второй ниже на полширины кисти
FIELDS = ('profile', 'removal', 'over', 'over_wet')
_HALF_D = 1e-4                  # глубина полосы, ниже которой ход не лёг — снятия нет


def _canvas(sh_):
    from .canvas import Canvas
    h = max(200, int(2 * 1.3 * sh_ + SDVIG * sh_) + 40)
    return Canvas(400, h, ground=cal.GROUND, px_on_mm=cal.PX_ON_MM, cores=1, hints=False), h


def _strokes(preset, width_mm, load, pressure, kind, thinner, seed, raz, sdvig=0.0, over=False):
    """`раз` ходов по сырому (сиды сид, сид+1000, …), каждый следующий ниже на `сдвиг` ширин кисти, на своём чистом
    холсте: (просвет по рядам — профиль по оси y, ось y первого хода, ширина следа первого хода, просвет поверх).
    поверх — затем ещё ход (сид + 2000) в то же место: 'сухо' — по высохшему первому, 'сыро' — по сырому; его просвет
    по рядам — четвёртым (иначе None)."""
    from .brush import Brush, path_with_pressure
    from .paint import Paint
    from .gap_map import map_
    sh_ = float(width_mm) * cal.PX_ON_MM
    h_, h = _canvas(sh_)
    k_ = Brush.from_file(os.path.join(cal._PRESETS, preset + '.json'), width=sh_)
    yc = h // 2
    w = None
    for r in range(raz):
        with_ = seed + 1000 * r
        yr = yc + r * sdvig * sh_
        points = path_with_pressure([(cal.STROKE_T[0], yr), (cal.STROKE_T[1], yr)], sh_, pressure=float(pressure), entry=sh_ / 2, convergence=sh_ / 2, seed=with_)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            resp_ = h_.stroke(points, Paint(cal.COLOR, kind), k_, layer='node', seed=with_, load=float(load),
                       thinner=float(thinner) if thinner else None)
        if w is None:
            w = (resp_.width if resp_ else 0.0) or sh_
    frame = (cal.WINDOW[0], 0, cal.WINDOW[1], h)
    t_ = np.asarray(map_(h_, frame)[0], np.float64).mean(axis=1) if 'node' in h_.layers else np.ones(h)
    if not over:
        return t_, yc, w, None
    if over == 'dry_state':
        h_.dry(1.0)
    points = path_with_pressure([(cal.STROKE_T[0], yc), (cal.STROKE_T[1], yc)], sh_, pressure=float(pressure), entry=sh_ / 2, convergence=sh_ / 2, seed=seed + 2000)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        h_.stroke(points, Paint(cal.COLOR, kind), k_, layer='node', seed=seed + 2000, load=float(load),
               thinner=float(thinner) if thinner else None)
    return t_, yc, w, (np.asarray(map_(h_, frame)[0], np.float64).mean(axis=1) if 'node' in h_.layers else np.ones(h))


def measure_node(preset, width_mm, load, pressure, kind, thinner):
    """Профиль глубины хода поперёк D₁(u) = −ln просвета по `U` и `снятие` — словарь; 'глубина' — глубина полосы
    одного хода (для сверки). Снятие — из пары ходов по сырому со сдвигом `СДВИГ` ширины (как соседние ряды серии):
    глубина пары D₂(y) = D₁(y)·(1 − снятие·f(y − сдвиг)) + D₁(y − сдвиг), снятие — наименьшими квадратами по месту, где
    второй ход лёг на первый. Отрицательное — сырой ход не снял, а добавил (краска затекла в просветы первого)."""
    sh_ = float(width_mm) * cal.PX_ON_MM
    seeds = SEEDS_NARROW if float(width_mm) < cal.NARROW_MM else SEEDS
    one, two, three, four, ww = [], [], [], [], []
    for with_ in seeds:
        t1, yc, w, t3 = _strokes(preset, width_mm, load, pressure, kind, thinner, with_, 1, over='dry_state')
        t1b, _, _, t4 = _strokes(preset, width_mm, load, pressure, kind, thinner, with_ + 300, 1, over='wet_amount')
        one.append(t1b), four.append(t4)
        t2 = _strokes(preset, width_mm, load, pressure, kind, thinner, with_ + 500, 2, SDVIG)[0]
        one.append(t1), two.append(t2), three.append(t3), ww.append(w)
    t1, t2, t3, t4 = (np.mean(but_, axis=0) for but_ in (one, two, three, four))
    y = np.arange(len(t1)) - yc
    band = np.abs(y) <= cal.ACROSS / 2 * float(np.mean(ww))
    D1 = -math.log(max(float(t1[band].mean()), 1e-9))
    D = -np.log(np.clip(np.interp(np.asarray(U) * sh_, y, t1, left=1.0, right=1.0), 1e-9, 1.0))
    if D1 < _HALF_D:
        return {'profile': [round(float(v), 5) for v in D], 'removal': 0.0, 'over': 1.0, 'over_wet': 1.0,
                'depth': round(D1, 5)}
    Dy = -np.log(np.clip(t1, 1e-9, 1.0))
    Dsdv = np.interp(y - SDVIG * sh_, y, Dy, left=0.0, right=0.0)
    D2 = -np.log(np.clip(t2, 1e-9, 1.0))
    weight = np.clip(Dsdv / D1, 0.0, 1.0) * Dy                  # где второй ход лёг на первый
    znam = float((weight * weight).sum())
    removal = float((weight * (Dy + Dsdv - D2)).sum() / znam) if znam > 1e-12 else 0.0
    D3 = -math.log(max(float(t3[band].mean()), 1e-9))
    over = float(np.clip((D3 - D1) / D1, 0.3, 3.0))         # глубина хода по высохшему первому к глубине по грунту
    return {'profile': [round(float(v), 5) for v in D], 'removal': round(float(np.clip(removal, -1.0, 0.9)), 4),
            'over': round(over, 4), 'over_wet': round(float(np.clip((-math.log(max(float(t4[band].mean()), 1e-9)) - D1) / D1,
                                                                          0.3, 3.0)), 4),
            'depth': round(D1, 5)}


def _node(z_):
    return measure_node(*z_)


def _tasks():
    for preset, shh in WIDTHS_MM.items():
        for kind in cal.KINDS:
            for r_ in cal.THINNERS:
                for sh_ in shh:
                    for nj in PRESSURES:
                        for n_ in LOADS:
                            yield (preset, sh_, n_, nj, kind, r_)


def hash_():
    """Хеш физики одиночного хода (`калибровка.хеш_физики`) и кода замера узла с осями — 16 знаков."""
    import hashlib
    h = hashlib.sha256(cal.hash_physics().encode())
    for f_ in (_canvas, _strokes, measure_node, _node):
        h.update(cal._code_without_words(textwrap.dedent(inspect.getsource(f_)), without_import=True).encode())
    h.update(json.dumps([U, SEEDS, SEEDS_NARROW, WIDTHS_MM, LOADS, PRESSURES, _HALF_D, SDVIG], ensure_ascii=False).encode())
    return h.hexdigest()[:16]


def recompute(processes=16, file_name=FILE, print_=print):
    import multiprocessing as mp
    import time
    processes = max(1, min(16, int(processes)))
    h_ = hash_()                       # до счёта: исходник модуля, правленный во время счёта, хеша не собьёт
    tasks = list(_tasks())
    t = time.time()
    with mp.get_context('fork').Pool(processes) as pool:
        numbers = pool.map(_node, tasks, chunksize=4)
    sec = time.time() - t
    by = dict(zip(tasks, numbers))
    presets = {}
    for preset, shh in WIDTHS_MM.items():
        d_ = {'widths_mm': list(shh)}
        for field in FIELDS:          # [вид][разбавитель][ширина][нажим][нагрузка]
            d_[field] = [[[[[by[(preset, sh_, n_, nj, kind, r_)][field] for n_ in LOADS] for nj in PRESSURES] for sh_ in shh]
                        for r_ in cal.THINNERS] for kind in cal.KINDS]
        presets[preset] = d_
    t_ = {'hash_': h_, 'node_count': len(tasks), 'seconds': round(sec, 1), 'processes': processes, 'U': list(U),
         'nagruzki': list(LOADS), 'pressures': list(PRESSURES), 'presets': presets}
    cal.write_parts(t_, file_name, FIELDS)
    print_(f'ряды: {len(tasks)} узлов за {sec:.0f} с на {processes} процессах → {file_name}')
    _TABLE.clear()
    return sec


# ----------------------------------------------------------------- чтение
_TABLE = {}


def table(file_name=FILE):
    if file_name not in _TABLE:
        if not os.path.exists(file_name):
            raise FileNotFoundError(f'план_покрытия: нет таблицы {file_name} — python3 -m кисть.ряды --пересчитать')
        t_ = cal.read_parts(file_name, lambda t_: FIELDS)
        if t_.get('hash_') != hash_():
            warnings.warn(f'план_покрытия: таблица рядов снята с другой физики (хеш {t_.get("hash_")}, ядро {hash_()}) — '
                          'python3 -m кисть.ряды --пересчитать', stacklevel=3)
        _TABLE[file_name] = t_
    return _TABLE[file_name]


def _node_of(t_, preset, sh_, pressure, load, iv, r_):
    """Профиль и снятие в точке — интерполяцией по log ширины, нажиму, log нагрузки (вне осей — по краю) и разбавителю."""
    parts = [(w, _thinner_node(t_, preset, sh_, pressure, load, iv, ir)) for ir, w in cal.weights_thinner(t_, r_)]
    return [sum(w * ch_[k] for w, ch_ in parts) for k in range(len(FIELDS))]


def _thinner_node(t_, preset, sh_, pressure, load, iv, ir):
    """То же в узле разбавителя номер iр."""
    pr = t_['presets'][preset]
    shh = pr['widths_mm']
    i, a = cal._index(shh, min(max(sh_, shh[0]), shh[-1]), True)
    j, b = cal._index(PRESSURES, min(max(pressure, PRESSURES[0]), PRESSURES[-1]), False)
    k, c = cal._index(LOADS, min(max(load, LOADS[0]), LOADS[-1]), True)
    i1, j1, k1 = min(i + 1, len(shh) - 1), min(j + 1, len(PRESSURES) - 1), min(k + 1, len(LOADS) - 1)
    out = []
    for field in FIELDS:
        m_ = pr[field][iv, ir]
        v = 0.0
        for ii, wa in ((i, 1 - a), (i1, a)):
            for jj, wb in ((j, 1 - b), (j1, b)):
                for kk, wc in ((k, 1 - c), (k1, c)):
                    v = v + wa * wb * wc * m_[ii, jj, kk]
        out.append(v)
    return out


def _series(profile, removal, over, step, passes, drying, over_wet=None):
    """Покрытие середины поля после каждого прохода: 1D счёт глубины поперёк рядов (сетка — 1/40 ширины кисти).
    профиль — глубина одиночного хода по `U`; снятие идёт по доле глубины нового хода к его середине (0–1); поверх —
    во сколько раз глубже ложится ход на краску прежних проходов (в полную силу там, где их глубина — не меньше
    глубины одного хода, меньше — долей)."""
    f = np.asarray(profile, np.float64)
    seredina_hoda = float(f[np.abs(np.asarray(U)) <= 0.3].mean())
    touch = np.clip(f / seredina_hoda, 0.0, 1.0) if seredina_hoda > 1e-9 else np.zeros_like(f)
    n = int(round(1.0 / 0.025))
    d = step * n                                           # шаг рядов в отсчётах сетки
    half = (len(f) - 1) // 2
    rows = int(math.ceil((2 * half + 4 * n) / d)) + 4
    L = int(rows * d + 2 * half + 2)
    axes = [half + 1 + k * d for k in range(rows)]
    x = np.arange(L, dtype=np.float64)
    uu = np.arange(-half, half + 1)
    sl = [(np.interp(x - resp_, uu, f, left=0.0, right=0.0), np.interp(x - resp_, uu, touch, left=0.0, right=0.0)) for resp_ in axes]
    dry_state, wet_amount = np.zeros(L), np.zeros(L)
    middle = (x >= axes[rows // 2 - 1]) & (x < axes[rows // 2 - 1] + d)    # один период в середине поля
    result = []
    for p in range(passes):
        g_ = over if drying or over_wet is None else over_wet     # проход по высохшему или по сырому прежнему
        for s, k_ in sl:
            wet_amount = wet_amount * (1.0 - removal * k_) + s * (1.0 + (g_ - 1.0) * np.minimum(dry_state / max(seredina_hoda, 1e-9), 1.0)) \
                if p else wet_amount * (1.0 - removal * k_) + s
        result.append(float(1.0 - np.exp(-(dry_state + wet_amount)[middle]).mean()))
        # следующий проход снимает только с рядов своего прохода: и по высохшему, и по сырому (живые серии по сырому
        # 2–3 прохода — в 0,05 от этого счёта; снятие и с прежних проходов занижало их до 0,15)
        dry_state, wet_amount = dry_state + wet_amount, np.zeros(L)
    return result


def plan_coverage(brush, coverage, step_rows=0.8, drying=False, pressure=0.6, kind=None, thinner=None, color=None,
                  px_on_mm=None, passes=None):
    """В-3: сколько проходов серии параллельных рядов и какая нагрузка дадут `покрытие` (1 − просвет грунта, как у
    `х.просвет`, в середине поля без крайних рядов) — по таблице профилей хода и закону накопления (модуль).

    шаг_рядов — расстояние между осями рядов в долях ширины кисти (`кисть.ширина`), 0,4–1,2; сушка — False: все
    проходы подряд по сырому, True: каждый следующий — по высохшему предыдущему (`х.подсушить(1.0)` между проходами);
    проходов — число проходов (None — наименьшее, при котором покрытие достижимо, до 8). Кисть, нажим, вид,
    разбавитель, цвет, px_на_мм — как у `нагрузка_для` (не кроющей краске нужен `цвет=`).

    Ответ — словарь: 'passes', 'load' (на каждый ход), 'coverage' (список: после каждого прохода),
    'spread' (σ покрытия поля по сиду, оценка), 'шаг_px' (шаг рядов на холсте), 'одним_ходом' (покрытие одного хода
    этой нагрузкой — `по_таблице`). Недостижимое, вне таблицы и шаг вне 0,4–1,2 — `ValueError` с ближайшим
    достижимым. Ничего не кладёт."""
    target = float(coverage)
    if not 0.0 < target < 1.0:
        raise ValueError(f'план_покрытия: покрытие {target:g} — от 0 до 1, не включая')
    step = float(step_rows)
    if not STEP[0] - 1e-9 <= step <= STEP[1] + 1e-9:
        raise ValueError(f'план_покрытия: шаг_рядов {step:g} вне {STEP[0]:g}…{STEP[1]:g} ширины кисти — ближайшее '
                         f'{min(max(step, STEP[0]), STEP[1]):g}; реже 1,2 ряды не смыкаются (полосы грунта), чаще 0,4 — '
                         'закон не снят')
    if passes is not None and not (1 <= int(passes) <= PASSES):
        raise ValueError(f'план_покрытия: проходов {passes} — от 1 до {PASSES}')
    t_ = table()
    tk_ = cal.table()
    preset, sh_ = cal._preset_brushes(brush, px_on_mm)
    if preset not in t_['presets']:
        raise ValueError(f'план_покрытия: для «{preset}» рядов не снято — пробником')
    iv, r_ = cal._kind(cal._kind_paints(kind, color)), cal._thinner(thinner)
    s = cal._color(color)
    if (iv or r_) and s is None:
        raise ValueError(cal.NEEDED_COLOR.format(who='plan_coverage', where=cal._what_behind_paint(iv, r_)))
    depth = bool(iv or r_)
    kr, sigmak = cal._coverage(tk_, preset, sh_, pressure, iv, r_, s)
    kr = np.maximum.accumulate(np.asarray(kr, np.float64))
    if depth:      # профили сняты тёмно-синей краской узла: глубина краски цвета — во столько раз, во сколько у одиночного хода
        kr_uzla = np.maximum.accumulate(np.asarray(cal._coverage(tk_, preset, sh_, pressure, iv, r_, cal._color(cal.COLOR))[0], np.float64))

    def one(n_):
        return cal._along_load(kr, n_, depth=depth), cal._along_load(sigmak, n_)

    def _D(c):
        return -math.log(max(1.0 - c, 1e-9))

    def series(n_, P, c=None):
        prof, sn, pv, pvs = _node_of(t_, preset, sh_, pressure, n_, iv, r_)
        k = 1.0
        if depth or c is not None:
            c0 = cal._along_load(kr_uzla, n_, depth=True) if depth else one(n_)[0]
            k = _D(one(n_)[0] if c is None else c) / _D(c0) if _D(c0) > 1e-9 else 1.0
        return _series(prof * k, sn, pv, step, P, drying, pvs)

    grid = np.exp(np.linspace(math.log(cal.LOADS[0]), math.log(cal.LOADS[-1]), 61))
    where = f'«{preset}» {sh_:g} мм, нажим {pressure:g}, {cal.KINDS[iv]}, разбавитель {r_:g}, шаг {step:g}, ' + \
          ('по высохшему' if drying else 'on_wet')
    if (iv or r_) and color is not None:
        where += ', цвет ({:g}, {:g}, {:g})'.format(*tuple(color)[:3])
    PP = [int(passes)] if passes is not None else list(range(1, PASSES + 1))
    for P in PP:
        curve = np.maximum.accumulate(np.array([series(n_, P)[-1] for n_ in grid]))
        if curve[-1] + 1e-9 < target:
            if P == PP[-1]:
                raise ValueError(f'план_покрытия: покрытие {target:g} недостижимо — {where}: {P} '
                                 f'{"pass_" if P == 1 else "passes"} при нагрузке {cal.LOADS[-1]:g} дают '
                                 f'{curve[-1]:.3f}; больше — чаще ряды, больше проходов, плотнее или темнее краска')
            continue
        if curve[0] > target + 1e-9:
            raise ValueError(f'план_покрытия: покрытие {target:g} недостижимо — {where}: {P} '
                             f'{"pass_" if P == 1 else "passes"} при нагрузке {cal.LOADS[0]:g} дают уже '
                             f'{curve[0]:.3f}; меньше — реже ряды (шаг до 1,2) или прозрачнее краска')
        k = int(np.argmax(curve >= target - 1e-12))
        lo, hi = (grid[k - 1], grid[k]) if k else (grid[0], grid[0])
        for _ in range(30 if k else 0):                       # делением пополам по log нагрузки
            m = math.sqrt(lo * hi)
            lo, hi = (m, hi) if series(m, P)[-1] < target else (lo, m)
        n_ = round(float(hi), 5)
        row = series(n_, P)
        c, σ = one(n_)
        # σ поля: сдвиг одиночного хода на его σ, поделённый на корень числа независимых ходов в точке
        up = series(n_, P, c=min(c + σ, 0.999))[-1]
        spread = abs(up - row[-1]) / math.sqrt(max(1.0, P / step))
        return {'passes': P, 'load': n_, 'coverage': [round(v, 4) for v in row], 'spread': round(spread, 4),
                'step_px': round(step * sh_ * float(px_on_mm or cal.PX_ON_MM), 1),
                'single_pass': round(c, 4)}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='python3 -m кисть.ряды', description=__doc__.split('\n')[0])
    ap.add_argument('--recompute', action='store_true')
    ap.add_argument('--processes', type=int, default=16)
    but_ = ap.parse_args(argv)
    if but_.recompute:
        recompute(but_.processes)
    else:
        t_ = table()
        print(f'ряды: хеш {t_["hash_"]}, ядро {hash_()}, узлов {t_["node_count"]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
