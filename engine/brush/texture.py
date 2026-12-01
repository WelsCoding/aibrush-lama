"""В-5: рельеф числом — `борозды_для`: σ и размах борозд одного хода (`х.борозды`, со светом и без) до кладки, и
нагрузка (или `ровно`, разбавитель) под заказ σ.

Таблица `фактура.json` рядом с модулем (смена Движка 187): в нём узлы без разбавителя, узлы разбавителя 0,3 … 1 — по
файлу на узел (`фактура_р0.3.json` …, Бд-1): одним файлом таблица больше 5 МБ. Узел — прямой ход 45 мм (`путь_с_нажимом`, вход и сход
в полширины) на чистом холсте 600×400 при 8 px/мм, грунт (166, 146, 129); мерка — `х.борозды` тела следа: средняя
половина длины хода, средняя половина ширины следа (`о.ширина`). Оси: пресет × ширина (мм) × нагрузка × нажим ×
вид × (разбавитель, `ровно`) × светлота краски L (серые 30 … 245) → средние по сидам σ и размах без света, со светом
0,4 и 0,8, σ по сиду и доля тона. Сидов на узел — по ширине (`СИДЫ_ПО_ШИРИНЕ`): σ одиночного хода по сиду у кисти
уже 2 мм гуляет на 30–60 %, у широкой — на 5–10 % (окно мерки шире, борозд в нём больше), но при лёгком нажиме и у
широкой до 20–25 % — поэтому узел добирает сиды, пока ошибка его среднего больше 5 % (`ДОЛЯ_ШУМА`, до трёх раз своих).

Разбавитель r кладёт ход с ровно max(ровно, r) (`краска.разбавить`); у полукроющей и прозрачной `ровно` без
разбавителя мазок не берёт. Поэтому узлы — пары (r, ровно от r до 1), `СОЧЕТАНИЯ`.

`разброс_тона`: узел снят с 1 (как у пресетов); с 0 — те же первые сиды, доля «тон» = σ²(0) / σ²(1) парой одних
сидов (рябь тона прядей — своя, поверх борозд), и σ²(рт) = σ²(1) · (тон + (1 − тон) · рт²). Доля тона — у каждого
узла нажима: она идёт за нажимом (мягкая 5 мм, нагрузка 0,35, разбавитель 0,5: 0,67 при 0,3, 0,28 при 0,8; до Бд-1
она снималась при 0,8 на все нажимы, и `мягкая` с `разброс_тона` 0,6 на 0,3–0,45 выходила на 20–30 % ровнее живой).

Цвет краски. Укладка хода от цвета не зависит (5е-2): покрытие и толщина слоя те же бит в бит, цвет слоя — краска
× тон прядей. Поэтому ход узла кладётся один раз серой краской 110, а для серых 30–225 цвет и пропуск слоя
пересчитываются в рамке окна (σ того же хода живой краской — тот же до 2 %); у 245 тон прядей упирается в белое, и ход
кладётся живой краской. Счёт идёт по светлоте OKLab краски (`светлота`): хрома σ почти не меняет — у кроющей
до 5 %, у прозрачной насыщенная на 10–15 % спокойнее серой той же светлоты (замер 40 цветов).

Между узлами — по log нагрузки, log ширины, нажиму (узлы 0,3 / 0,45 / 0,6 / 0,8: σ по нажиму идёт изломом — у
круглой с разбавителем 1 от 0,3 к 0,6 падает впятеро, дальше почти ровна), разбавителю, `ровно` и L прямо; сила света s —
σ² = σ₀² + (σ₀,₄² − σ₀²)·(s/0,4)^p, p — по узлу 0,8. Вне осей — `ValueError` с ближайшим. Пересчёт —
`python3 -m кисть.фактура --пересчитать [--процессов 16]` (17 472 узла — 3,5 ч на 14 процессах, Бд-1: ПК на 16
процессах считает ~в 4 раза быстрее одного — упор в память); хеш — хеш физики одиночного хода (`калибровка.хеш_физики`), код света и мерки, код замера
узла этого модуля.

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

FILE = os.path.join(cal._PACKAGE, 'texture.json')

# ----------------------------------------------------------------- стенд узла
CANVAS = (600, 400)
STROKE_T = (120, 480)                 # x хода, px (45 мм при 8 px/мм); y — середина холста
# сидов на узел по ширине кисти, мм: σ одиночного хода по сиду у узкой — 30–60 %, у широкой — 5–10 % (окно шире)
SEEDS_ALONG_WIDTH = ((9.0, 3), (4.0, 5), (2.5, 7), (1.5, 9), (0.0, 10))
SEEDS_TONE = (1, 2, 3)            # те же сиды с `разброс_тона` 0 — парой к 1: доля тона в σ²
# добор сидов: σ одиночного хода по сиду при лёгком нажиме гуляет и у широкой (круглая 7 мм, нажим 0,3 — на 22 %:
# пять сидов давали узел на 19 % выше среднего сорока, Бд-1). Пока ошибка среднего σ со светом 0,4 у серой `БАЗА`
# больше ДОЛЯ_ШУМА от него (и больше ПОЛ_ШУМА L), узел берёт ещё столько же следующих сидов — до ДОБОР раз от своих
SHARE_NOISE = 0.05
HALF_NOISE = 0.05
TOPUP = 3
# мягкая и круглая от 1,5 до 3,5 мм переходят от острого кончика к плашмя: σ по ширине идёт волной — узлы чаще;
# у плоской с `ровно` σ от 4 до 6 мм падает вдвое
# у круглой и мягкой с разбавителем σ по ширине от 3,5 мм идёт не прямой по log (круглая, разбавитель 1, нажим 0,8:
# 3,5 → 7 мм — 2,0 → 0,38 L, у мягкой 5 → 7 мм — 1,0 → 0,35, к 15 — 0,01): узлы через ×1,1–1,45; у круглой
# от 5,5 к 6 мм с разбавителем 1 σ падает в 1,5 раза — узел 6,25 (Бд-1)
WIDTHS_MM = {'flat': (2.0, 4.0, 5.0, 6.5, 9.0, 13.0, 18.0),
             'soft': (1.0, 1.5, 2.0, 3.0, 3.5, 5.0, 7.0, 10.0, 15.0),
             'round_': (1.0, 1.5, 2.0, 2.5, 3.5, 4.5, 5.5, 6.25, 7.0),
             'flat_narrow': (0.75, 1.5, 2.5)}
LOADS = (0.03, 0.08, 0.18, 0.35, 0.6, 0.9)
# σ по нажиму не прямая: у круглой с разбавителем падает от 0,3 к 0,6 впятеро и дальше почти ровна (круглая
# 7 мм, разбавитель 1: 3,2 → 0,58 → 0,38 L); прямая 0,3–0,8 на 0,6 давала втрое больше живого (Бд-1). Узлы — как у
# калибровки покрытия
PRESSURES = (0.3, 0.45, 0.6, 0.8)
# Разбавитель r кладёт ход с ровно = max(ровно, r) (`краска.разбавить`; у не кроющей ровно без разбавителя не идёт).
# Узлы — пары (r, ровно мазка): по каждому r — свои узлы ровно от r до 1
THINNERS = (0.0, 0.3, 0.5, 0.7, 1.0)
EVEN_AT = {0.0: (0.0, 0.5, 1.0), 0.3: (0.3, 1.0), 0.5: (0.5, 1.0), 0.7: (0.7, 1.0), 1.0: (1.0,)}
COMBINATIONS = tuple((r_, ro) for r_ in THINNERS for ro in EVEN_AT[r_])
LIGHTNESS = (30, 70, 110, 150, 190, 225, 245)        # серые краски узла; до 225 — перекраской хода серой 110
REPAINT = 225
BASE = 110
FORCES = (0.4, 0.8)
FIELDS = ('σ0', 'σ4', 'σ8', 'r0', 'r4', 'r_8', 'with_σ0', 'with_σ4', 'tone')   # σ и размах без света, со светом 0,4 и 0,8;
# σ по сиду без света и со светом 0,4; тон — σ² хода кисти с `разброс_тона` 0 к σ² с 1 (со светом 0,4, пары сидов)


def _even_stroke(kind, thinner, even_const):
    """Ровно, с которым ляжет ход: max(ровно, разбавитель); у не кроющей без разбавителя — 0."""
    r_ = float(thinner or 0.0)
    if kind != 'opaque' and r_ <= 0.0:
        return 0.0
    return max(float(even_const or 0.0), r_)


def _stroke_t(preset, width_mm, load, pressure, kind, thinner, even_const, rt, seed, grey):
    """Один ход узла серой краской: (холст, окно тела следа)."""
    from .canvas import Canvas
    from .brush import Brush, path_with_pressure
    from .paint import Paint
    sh_ = float(width_mm) * cal.PX_ON_MM
    h_ = Canvas(CANVAS[0], CANVAS[1], ground=cal.GROUND, px_on_mm=cal.PX_ON_MM, cores=1, hints=False)
    k_ = Brush.from_file(os.path.join(cal._PRESETS, preset + '.json'), width=sh_, spread_tone=float(rt))
    yc = CANVAS[1] // 2
    points = path_with_pressure([(STROKE_T[0], yc), (STROKE_T[1], yc)], sh_, pressure=float(pressure), entry=sh_ / 2, convergence=sh_ / 2, seed=seed)
    d_ = {}
    if even_const:
        d_['even_const'] = float(even_const)
    if thinner:
        d_['thinner'] = float(thinner)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        resp_ = h_.stroke(points, Paint((grey,) * 3, kind), k_, layer='node', seed=seed, load=float(load), **d_)
    w = (resp_.width if resp_ and resp_.width else 0) or sh_
    len_ = STROKE_T[1] - STROKE_T[0]
    window = (STROKE_T[0] + len_ // 4, max(0, int(round(yc - w / 4))), STROKE_T[1] - len_ // 4, min(CANVAS[1], int(round(yc + w / 4)) + 1))
    return h_, window


def _measure(h_, window):
    """σ и размах борозд окна: без света, со светом `СИЛЫ`."""
    b_ = [h_.grooves(window, light=False)] + [h_.grooves(window, light=True, force=s) for s in FORCES]
    return [r['sigma'] for r in b_] + [r['span'] for r in b_]


def _repaint(sl, c_, pr, k, frame):
    """Цвет и пропуск слоя хода в рамке (y0, y1, x0, x1) — как у того же хода краской, светлее в k раз (линейный свет):
    цвет слоя — краска × тон прядей, пропуск — цвет в степени показателя плёнки (`калибровка._плёнка`). ц, пр —
    массивы хода как лёг (вне рамки краска не меряется)."""
    from .paint import _HALF
    y0, y1, x0, x1 = frame
    c0 = c_[y0:y1, x0:x1]
    c2 = c0 * k
    if pr is not None:
        lc = np.log(np.clip(c0, _HALF, 1.0)).sum(axis=-1)
        e = np.where(lc < -1e-9, np.log(np.maximum(pr[y0:y1, x0:x1], 1e-300)).sum(axis=-1) / np.minimum(lc, -1e-9), 0.0)
        sl.skip[y0:y1, x0:x1] = np.exp(e[..., None] * np.log(np.clip(c2, _HALF, 1.0)))
    sl.color[y0:y1, x0:x1] = c2


def _measures(preset, width_mm, load, pressure, kind, r_, ro, rt, seed):
    """Один сид: [L][6] — мерка хода всеми серыми `СВЕТЛОТЫ`."""
    from .paint import v_lineinyi
    h_, window = _stroke_t(preset, width_mm, load, pressure, kind, r_, ro, rt, seed, BASE)
    sl = h_.layers['node']
    c_ = np.array(sl.color[:], np.float32)
    pr = None if sl.skip is None else np.array(sl.skip[:], np.float32)
    sl.color = c_.copy()
    if pr is not None:
        sl.skip = pr.copy()
    field = 40                                       # свет и мерка берут соседей окна не дальше нескольких px
    frame = (max(0, window[1] - field), min(CANVAS[1], window[3] + field), max(0, window[0] - field), min(CANVAS[0], window[2] + field))
    lin = lambda v: float(v_lineinyi(np.array([float(v)], np.float64))[0])
    row = []
    for L in LIGHTNESS:
        if L <= REPAINT:
            _repaint(sl, c_, pr, lin(L) / lin(BASE), frame)
            row.append(_measure(h_, window))
        else:
            row.append(_measure(*_stroke_t(preset, width_mm, load, pressure, kind, r_, ro, rt, seed, L)))
    return row


def measure_node(preset, width_mm, load, pressure, kind, thinner, even_const):
    """Узел (кисть с `разброс_тона` 1): [L][поле `ПОЛЯ`] — средние по сидам и доля тона (сиды `СИДЫ_ТОНА`).
    Сиды — `сиды_для` и добор по шуму среднего (`ДОЛЯ_ШУМА`, `ПОЛ_ШУМА`, `ДОБОР`)."""
    seeds = seeds_for(width_mm)
    n = len(seeds)
    by = [_measures(preset, width_mm, load, pressure, kind, thinner, even_const, 1.0, with_) for with_ in seeds]
    ib = LIGHTNESS.index(BASE)
    while len(by) < TOPUP * n:
        v = np.array([r_[ib][1] for r_ in by])
        if v.std(ddof=1) / math.sqrt(len(v)) <= max(SHARE_NOISE * v.mean(), HALF_NOISE):
            break
        by += [_measures(preset, width_mm, load, pressure, kind, thinner, even_const, 1.0, with_)
               for with_ in range(len(by) + 1, len(by) + n + 1)]
    by = np.array(by)
    ts = [with_ for with_ in SEEDS_TONE if with_ in seeds]          # по: (сиды, L, 6)
    without = np.array([_measures(preset, width_mm, load, pressure, kind, thinner, even_const, 0.0, with_) for with_ in ts])
    s1 = (by[:len(ts), :, 1] ** 2).mean(axis=0)
    tone = np.where(s1 > 1e-6, (without[:, :, 1] ** 2).mean(axis=0) / np.maximum(s1, 1e-6), 1.0)
    avg, ssigma = by.mean(axis=0), by[:, :, :2].std(axis=0)
    return [[round(float(v), 3) for v in list(avg[i]) + list(ssigma[i]) + [tone[i]]] for i in range(len(LIGHTNESS))]


def seeds_for(width_mm):
    n = next(n for sh_, n in SEEDS_ALONG_WIDTH if float(width_mm) >= sh_)
    return tuple(range(1, n + 1))


def _node(z_):
    return measure_node(*z_)


def _tasks():
    for preset, shh in WIDTHS_MM.items():
        for kind in cal.KINDS:
            for r_, ro in COMBINATIONS:
                if kind != 'opaque' and r_ == 0.0 and ro > 0.0:
                    continue                           # не кроющей ровно без разбавителя не идёт
                for sh_ in shh:
                    for nj in PRESSURES:
                        for n_ in LOADS:
                            yield (preset, sh_, n_, nj, kind, r_, ro)


def hash_():
    """Хеш физики одиночного хода, света и мерки борозд, кода замера узла с осями — 16 знаков."""
    import hashlib
    h = hashlib.sha256(cal.hash_physics().encode())
    for name in ('light.py', 'eye.py'):
        with open(os.path.join(cal._PACKAGE, name), encoding='utf-8') as f:
            h.update(cal._code_without_words(f.read()).encode())
    from . import canvas
    for f_ in (canvas.Canvas.picture, canvas.Canvas._color, canvas.Canvas.relief, _stroke_t, _measure, _repaint, _measures,
              measure_node, seeds_for):
        h.update(cal._code_without_words(textwrap.dedent(inspect.getsource(f_)), without_import=True).encode())
    h.update(json.dumps([CANVAS, STROKE_T, SEEDS_ALONG_WIDTH, SEEDS_TONE, SHARE_NOISE, HALF_NOISE, TOPUP, WIDTHS_MM, LOADS, PRESSURES,
                         'тон у каждого нажима', COMBINATIONS, LIGHTNESS, REPAINT, BASE, FORCES], ensure_ascii=False).encode())
    return h.hexdigest()[:16]


def recompute(processes=16, file_name=FILE, print_=print):
    """Снять таблицу заново (не больше 16 процессов) и записать `файл`. Отвечает секундами счёта."""
    import multiprocessing as mp
    import time
    processes = max(1, min(16, int(processes)))
    h_ = hash_()                       # до счёта: исходник модуля, правленный во время счёта, хеша не собьёт
    tasks = list(_tasks())
    tasks.sort(key=lambda z_: -z_[1] * len(seeds_for(z_[1])))         # тяжёлые — первыми
    t = time.time()
    with mp.get_context('fork').Pool(processes) as pool:
        numbers = pool.map(_node, tasks, chunksize=2)
    sec = time.time() - t
    by = dict(zip(tasks, numbers))
    presets = {}
    for preset, shh in WIDTHS_MM.items():
        # [вид][сочетание (разбавитель, ровно)][ширина][нажим][нагрузка][L][поле]; не кроющей ровно без разбавителя не
        # идёт — там узел (0, 0)
        presets[preset] = {'widths_mm': list(shh), 'nodes': [[[[[by[(preset, sh_, n_, nj, kind, r_, ro if (kind == 'opaque' or r_) else 0.0)]
                                                             for n_ in LOADS] for nj in PRESSURES] for sh_ in shh]
                                                          for r_, ro in COMBINATIONS] for kind in cal.KINDS]}
    t_ = {'hash_': h_, 'node_count': len(tasks), 'seconds': round(sec, 1), 'processes': processes,
         'axes': {'load': LOADS, 'pressure': PRESSURES, 'combinations': COMBINATIONS, 'L': LIGHTNESS, 'force': FORCES,
                 'fields': FIELDS},
         'presets': presets}
    for r_, (k0, k1) in _pieces().items():            # главный файл — разбавитель 0, прочие — по файлу на узел
        pp = {p_: {'widths_mm': d_['widths_mm'], 'nodes': [kind[k0:k1] for kind in d_['nodes']]} for p_, d_ in presets.items()}
        d_ = {**t_, 'presets': pp} if r_ == 0.0 else {'hash_': h_, 'thinner': r_, 'presets': pp}
        with open(part(file_name, r_), 'w', encoding='utf-8') as f:
            json.dump(d_, f, ensure_ascii=False, separators=(',', ':'))
    print_(f'фактура: {len(tasks)} узлов за {sec:.0f} с на {processes} процессах → {file_name} и части '
           f'{", ".join(os.path.basename(part(file_name, r_)) for r_ in THINNERS[1:])}')
    _TABLE.clear()
    return sec


def part(file_name, r_):
    """Файл узлов разбавителя р: 0 — главный `файл`, прочие — `фактура_р0.3.json` …: одним файлом таблица больше
    5 МБ, а такой в git не идёт."""
    if r_ == 0.0:
        return file_name
    root, tail = os.path.splitext(file_name)
    return f'{root}_r_{r_:g}{tail}'


def _pieces():
    """{разбавитель: (первое, за последним) сочетание `СОЧЕТАНИЯ` его файла}."""
    k_ = {}
    for i, (r_, _) in enumerate(COMBINATIONS):
        k_[r_] = (k_.get(r_, (i,))[0], i + 1)
    return k_


# ----------------------------------------------------------------- чтение
_TABLE = {}


def table(file_name=FILE):
    if file_name not in _TABLE:
        if not os.path.exists(file_name):
            raise FileNotFoundError(f'борозды_для: нет таблицы {file_name} — python3 -m кисть.фактура --пересчитать')
        with open(file_name, encoding='utf-8') as f:
            t_ = json.load(f)
        already = {p_: len(d_['nodes'][0]) for p_, d_ in t_['presets'].items()}
        for r_ in sorted({r_ for r_, _ in t_['axes']['combinations']}):
            if r_ == 0.0 or all(n == len(t_['axes']['combinations']) for n in already.values()):
                continue                    # таблица одним файлом (снята до Бд-1) — частей нет
            f_ = part(file_name, r_)
            if not os.path.exists(f_):
                raise FileNotFoundError(f'борозды_для: нет части таблицы {f_} (разбавитель {r_:g}) — '
                                        'python3 -m кисть.фактура --пересчитать')
            with open(f_, encoding='utf-8') as f:
                d_ = json.load(f)
            if d_.get('hash_') != t_.get('hash_'):
                raise ValueError(f'борозды_для: часть {f_} снята с другой физики (хеш {d_.get("hash_")}, главный файл '
                                 f'{t_.get("hash_")}) — python3 -m кисть.фактура --пересчитать')
            for p_, pr in t_['presets'].items():
                pr['nodes'] = [but_ + b_ for but_, b_ in zip(pr['nodes'], d_['presets'][p_]['nodes'])]
        for pr in t_['presets'].values():
            pr['nodes'] = np.asarray(pr['nodes'], np.float64)
        if t_.get('hash_') != hash_():
            warnings.warn(f'борозды_для: таблица фактуры снята с другой физики (хеш {t_.get("hash_")}, ядро {hash_()}) — '
                          'python3 -m кисть.фактура --пересчитать', stacklevel=3)
        _TABLE[file_name] = t_
    return _TABLE[file_name]


def _weights(axes, v, log=False):
    """[(индекс, вес)] линейной интерполяции по оси (v уже в пределах)."""
    i, a = cal._index(axes, v, log)
    return [(i, 1.0 - a)] + ([(i + 1, a)] if a > 0 and i + 1 < len(axes) else [])


def _in_limits(name, v, axes, where=''):
    if not (axes[0] - 1e-9 <= v <= axes[-1] + 1e-9):
        near = min(max(v, axes[0]), axes[-1])
        raise ValueError(f'борозды_для: {name} {v:g} вне таблицы{where} — в ней {axes[0]:g}…{axes[-1]:g}; ближайшее — {near:g}')


def _point_fields(t_, preset, sh_, load, pressure, iv, spread, even_const, rt, L):
    """Поля σ и размаха (`ПОЛЯ` без «тон») в точке. Разбавитель r кладёт ход с ровно max(ровно, r): у узла r — узлы
    ровно от r; по `разброс_тона` — σ² = σ²(1) · (тон + (1 − тон) · рт²), тон — у каждого узла нажима свой."""
    pr = t_['presets'][preset]
    at_ = pr['nodes']
    pressures = tuple(t_['axes']['pressure'])
    result = np.zeros(len(FIELDS) - 1)
    for ir, wr in _weights(THINNERS, spread):
        rn = THINNERS[ir]
        axes = EVEN_AT[rn] if (iv == 0 or rn > 0) else (0.0,)
        ro = min(max(float(even_const or 0.0), rn), axes[-1]) if (iv == 0 or rn > 0) else 0.0
        for io_, wo in _weights(axes, ro):
            k = COMBINATIONS.index((rn, axes[io_]))
            for ish, wsh in _weights(pr['widths_mm'], sh_, True):
                for ig, wg in _weights(LOADS, load, True):
                    for iL, wL in _weights(LIGHTNESS, L):
                        for in_, wn in _weights(pressures, pressure):
                            w = wr * wo * wsh * wg * wL * wn
                            if w:
                                tone = at_[iv, k, ish, in_, ig, iL, -1]
                                m_ = tone + (1.0 - tone) * rt ** 2
                                result += w * at_[iv, k, ish, in_, ig, iL, :-1] * math.sqrt(max(m_, 0.0))
    return result


def _with_light(p_, force):
    """(σ, размах) при силе света: σ² = σ₀² + (σ₀,₄² − σ₀²)·(s/0,4)^p, p — по узлу 0,8; размах — тем же законом."""
    if force <= 0:
        return p_[0], p_[3]
    def law(v0, v4, v8):
        d4, d8 = v4 ** 2 - v0 ** 2, v8 ** 2 - v0 ** 2
        if d4 <= 1e-9:
            return math.sqrt(max(v0 ** 2 + max(d8, 0.0) * (force / FORCES[1]) ** 2, 0.0))
        p = float(np.clip(math.log(max(d8, 1e-9) / d4, 2.0), 0.5, 3.0))
        return math.sqrt(max(v0 ** 2 + d4 * (force / FORCES[0]) ** p, 0.0))
    return law(p_[0], p_[1], p_[2]), law(p_[3], p_[4], p_[5])


def _axis_paints(brush, kind, thinner, even_const, color, px_on_mm):
    from .eye import lightness
    preset, sh_ = cal._preset_brushes(brush, px_on_mm)
    if preset not in WIDTHS_MM:
        raise ValueError(f'борозды_для: кисть «{preset}» — таблица фактуры для {", ".join(WIDTHS_MM)}; борозды этой '
                         'кисти — пробником и `х.борозды`')
    _in_limits('width', sh_, WIDTHS_MM[preset], f' «{preset}» (мм)')
    iv = cal._kind(cal._kind_paints(kind, color))
    if color is None:
        raise ValueError('борозды_для: нужен цвет=… — σ борозд идёт за светлотой краски: на этом грунте тёмная (L 30) '
                         'рябит почти вдвое сильнее средней (L 90); дай краску хода: (r, g, b), `Краска` или `цвет(L, C, h)`')
    cal._color(color)                                    # проверка вида цвета
    L = float(lightness(np.asarray(tuple(color)[:3], np.float64)))
    rt = float(brush.spread_tone)
    _in_limits('разброс_тона кисти', rt, (0.0, 1.0))
    return preset, sh_, iv, L, rt


COVERS = 0.2      # заказ σ: нагрузка не ниже этой — плёнка, а не протирка; ниже — только если иначе заказ не взять


def grooves_for(brush, σ=None, load=None, pressure=0.6, kind=None, thinner=None, even_const=None, force=None,
                color=None, light=True, px_on_mm=None):
    """В-5: борозды одного хода числом — то, что `х.борозды` тела следа покажет после кладки, до неё.

    С нагрузкой (без σ) — прогноз: {'σ', 'range_' — со светом силы `сила` (умолчание — рабочая 0,4), 'σ_без_света',
    'размах_без_света', 'spread' и 'разброс_без_света' — σ по сиду (один ход гуляет вокруг среднего на столько)}.
    С заказом σ= (со светом; `свет=False` — без него) — то, что дало бы это σ: {'load', 'even', 'thinner_'} и
    прогноз в этой точке. Заданные `ровно` и `разбавитель` не трогаются — подбирается нагрузка (а с данной нагрузкой —
    `ровно` у кроющей или разбавитель); не заданные: сперва нагрузка без `ровно` и разбавителя (из нескольких —
    наибольшая: кроет плотнее); нет её или она ниже 0,2 (`КРОЕТ`: протирка, сквозь неё грунт) — `ровно` (кроющая), затем
    разбавитель: наименьшие, при которых заказ берётся нагрузкой от 0,2, иначе — с наибольшей нагрузкой.

    Кисть — пресет `плоская`, `мягкая`, `круглая`, `плоская_узкая` (ширина в мм или px при `px_на_мм`); `разброс_тона`
    берётся из неё (0–1). цвет — краска хода (sRGB, `Краска` — с неё и вид, `цвет(L, C, h)`), обязателен. Стенд таблицы —
    чистый грунт (166, 146, 129), 8 px/мм, ход 45 мм; по своему грунту, по лежащей краске, рядами — ближе к пробнику.
    Вне осей и недостижимое — `ValueError` с ближайшим. Только счёт: ничего не кладёт."""
    t_ = table()
    preset, sh_, iv, L, rt = _axis_paints(brush, kind, thinner, even_const, color, px_on_mm)
    _in_limits('pressure', float(pressure), PRESSURES)
    force = 0.4 if force is None else float(force)
    _in_limits('force', force, (0.0, FORCES[1]))
    for name, v, axes in (('thinner', thinner, THINNERS), ('even_const', even_const, (0.0, 1.0))):
        if v is not None:
            _in_limits(name, float(v), axes)
    opaque = iv == 0

    def forecast(n_, r_, ro):
        p_ = _point_fields(t_, preset, sh_, n_, float(pressure), iv, r_, ro, rt, L)
        with_, rz = _with_light(p_, force)
        sb = math.sqrt(max(p_[6] ** 2 + (p_[7] ** 2 - p_[6] ** 2) * (force / FORCES[0]) ** 2, 0.0)) if force < FORCES[0] else p_[7]
        return {'sigma': round(float(with_), 2), 'span': round(float(rz), 1), 'σ_no_light': round(float(p_[0]), 2),
                'span_no_light': round(float(p_[3]), 1), 'spread': round(float(sb), 2),
                'spread_no_light': round(float(p_[6]), 2)}

    if σ is None:
        if load is None:
            raise ValueError('борозды_для: дай нагрузка= (прогноз) или σ= (заказ)')
        n_ = _load(load)
        return forecast(n_, float(thinner or 0.0), float(even_const or 0.0))

    target, field = float(σ), ('sigma' if light else 'σ_no_light')
    measure_kind = lambda n_, r_, ro: forecast(n_, r_, ro)[field]
    setka_n = np.exp(np.linspace(math.log(LOADS[0]), math.log(LOADS[-1]), 61))
    setka_p = np.linspace(0.0, 1.0, 41)

    def roots(f, xs):
        """x, где f(x) = цель (линейно между точками сетки), по возрастанию."""
        v = np.array([f(x) - target for x in xs])
        k_ = []
        for i in range(len(xs) - 1):
            if v[i] == 0 or v[i] * v[i + 1] < 0:
                k_.append(float(xs[i] + (xs[i + 1] - xs[i]) * v[i] / (v[i] - v[i + 1])) if v[i] != v[i + 1] else float(xs[i]))
        if v[-1] == 0:
            k_.append(float(xs[-1]))
        return k_, v + target

    where = f'«{preset}» {sh_:g} мм, нажим {float(pressure):g}, {cal.KINDS[iv]}, L краски {L:.0f}, разброс_тона {rt:g}'
    if load is not None:                     # нагрузка дана — подобрать ровно или разбавитель
        n_ = _load(load)
        if opaque and even_const is None:
            name, f = 'even_const', (lambda x: measure_kind(n_, float(thinner or 0.0), x))
        elif thinner is None:
            name, f = 'thinner', (lambda x: measure_kind(n_, x, float(even_const or 0.0)))
        else:
            raise ValueError('борозды_для: с σ= и нагрузка= оставь свободным ровно= (кроющая) или разбавитель=')
        k_, v = roots(f, setka_p)
        if not k_:
            raise ValueError(f'борозды_для: σ {target:g} L недостижимо нагрузкой {n_:g} ({where}): {name} 0…1 даёт '
                             f'{v.min():.1f}…{v.max():.1f} L; другая нагрузка — без нагрузка=')
        x = k_[0]
        r_ = x if name == 'thinner' else float(thinner or 0.0)
        ro = x if name == 'even_const' else float(even_const or 0.0)
        return dict(load=n_, even_const=round(ro, 3), thinner=round(r_, 3), **forecast(n_, r_, ro))

    r0, ro0 = float(thinner or 0.0), float(even_const or 0.0)
    k_, v = roots(lambda x: measure_kind(x, r0, ro0), setka_n)
    best_known = (k_[-1], r0, ro0) if k_ else None                 # (нагрузка, разбавитель, ровно): из корней — наибольшая нагрузка
    least, naib = float(v.min()), float(v.max())
    free = [p_ for p_ in (('even_const',) if opaque and even_const is None else ()) + (('thinner',) if thinner is None else ())]
    for name in free:
        if best_known is not None and best_known[0] >= COVERS:
            break
        for x in setka_p[1:]:
            r_, ro = (x, ro0) if name == 'thinner' else (r0, x)
            k_, vv = roots(lambda n_: measure_kind(n_, r_, ro), setka_n)
            least, naib = min(least, float(vv.min())), max(naib, float(vv.max()))
            if not k_ or (best_known is not None and k_[-1] <= best_known[0]):
                continue
            # между узлами сетки — точнее: тот же поиск по самому полю при найденной нагрузке
            n_ = k_[-1]
            kk, _ = roots((lambda y: measure_kind(n_, y, ro0)) if name == 'thinner' else (lambda y: measure_kind(n_, r0, y)),
                          np.linspace(max(0.0, x - 0.025), x, 6))
            x = kk[0] if kk else x
            best_known = (n_, x, ro0) if name == 'thinner' else (n_, r0, x)
            if n_ >= COVERS:
                break
    if best_known is not None:
        n_, r_, ro = round(best_known[0], 4), round(best_known[1], 3), round(best_known[2], 3)
        return dict(load=n_, even_const=ro, thinner=r_, **forecast(n_, r_, ro))
    near = least if target < least else naib
    than = ' и '.join(free) or 'load'
    raise ValueError(f'борозды_для: σ {target:g} L{"" if light else " без света"} недостижимо ({where}; подбиралось: '
                     f'load{", " + than if free else ""}): в таблице {least:.1f}…{naib:.1f} L; ближайшее — '
                     f'{near:.1f} L' + ('; ровнее — шире кисть, мягче волос или светлее/ближе к грунту краска'
                                        if target < least else '; рябее — темнее краска, уже щетина, легче рука'))


def _load(load):
    from .tool import LOADS as NAMES
    n_ = NAMES[load] if isinstance(load, str) else float(load)
    _in_limits('load', n_, LOADS)
    return n_


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='python3 -m кисть.фактура', description=__doc__.split('\n')[0])
    ap.add_argument('--recompute', action='store_true')
    ap.add_argument('--processes', type=int, default=16)
    but_ = ap.parse_args(argv)
    if but_.recompute:
        recompute(but_.processes)
    else:
        t_ = table()
        print(f'фактура: хеш {t_["hash_"]}, ядро {hash_()}, узлов {t_["node_count"]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
