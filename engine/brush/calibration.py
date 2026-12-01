"""5е, 5е-2 (В-1, В-2, В-7): калибровка покрытия — таблица одиночного хода по сухому грунту и обратная функция.

Таблица `калибровка.json` рядом с модулем: пресет × ширина (мм) × нагрузка × нажим × вид краски × разбавитель (0, 0,3, 0,5, 0,7, 1) →
покрытие (1 − просвет грунта, как у `х.просвет`), толщина плёнки (единицы h, как `Слой.толщина`), доля полосы с краской
(1 − просветы: место, где покрытие не ниже половины тела). Узел — прямой ход 45 мм на чистом холсте 400×200 при 8 px/мм,
грунт (166, 146, 129), путь `путь_с_нажимом` со входом и сходом в полширины; меряется полоса посередине: средняя
половина хода по длине (22,5 мм), внутренние 80 % ширины следа (`о.ширина`) поперёк. Число узла — среднее восьми сидов (кисть уже 2,5 мм — 32: её ход по сиду гуляет на 20–30 %); `разброс` — σ
одиночного хода по сиду.

Цвет краски (5е-2). Кроющая густая кроет телом — её покрытие от цвета не зависит. Прозрачная, полукроющая и любая
краска с разбавителем 1 пропускают свет сквозь плёнку (`пропуск` слоя = цвет плёнки в степени её толщины), и светлая
пропускает больше тёмной: при той же нагрузке она кроет слабее в 2–5 раз. Укладка хода (покрытие и толщина слоя, тон
прядей) от цвета не зависит — бит в бит; поэтому узел снимается одной краской (70, 80, 110), а в таблице, кроме её
покрытия, лежит `сквозь`: просвет того же хода, пересчитанный по пикселям формулой `х.просвет` для серых красок с
линейным светом exp(s), s — `СЕТКА`. Просвет краски цвета (r, g, b) — сумма по каналам с весом яркости значений этой
кривой при s = ln канала. У жидкой краски (разбавитель 1) тон прядей сходится пигментной смесью, и светлая краска от
этого темнеет, а тёмная нет: узел жидкой повторяется серыми красками `УРОВНИ` (сиды `СИДЫ_СДВИГА`), в таблице — `сдвиг`
ln света светлого канала. Не кроющей краске `нагрузка_для` и `по_таблице` без `цвет=` отвечают ошибкой.

Между узлами — интерполяция: покрытие и доля по log нагрузки (покрытие не кроющей — по log оптической глубины
плёнки, `_глубина`), толщина по самой нагрузке; по log ширины, по нажиму. Обратная — `нагрузка_для`: по кривой
покрытия от нагрузки при ширине, нажиме, виде и разбавителе кисти; вне таблицы и недостижимое — `ValueError` словами
с ближайшим достижимым.

Пересчёт — `python3 -m кисть.калибровка --пересчитать [--процессов 16]`; в таблице — `хеш` физики, с которой она снята
(код укладки, чисел, кисти, путей и замера узла без комментариев и строк описания, и пресеты). `--сверить` — хеш и
живые ходы на узлах против таблицы. Тест `тесты/test_калибровка_5е.py` падает, если таблица разошлась с ядром.

Таблица — по сухому одиночному ходу на чистом грунте. По сырому, внахлёст, сериями — не она (В-3): там пробник и
`х.перебор`. Холст, кисти и журнал листа таблица не трогает — только читает свой файл.

Разбавитель (Долг-т). Покрытие падает с разбавителем гладко (кривые по 11 точкам, 7 пресетов), кроме начала: любой
разбавитель больше 0 включает текучесть (`ровно`), и у лайнера покрытие кроющей сразу падает на 0,1. Между узлами —
прямой по самому покрытию (толщине, доле, σ). Узлы 0 и 1 — в `калибровка.json`, остальные — по файлу на узел
(`калибровка_р0.3.json` …): файл больше 5 МБ в git не идёт.
"""
import ast
import hashlib
import inspect
import json
import math
import os
import sys
import textwrap
import warnings

import numpy as np

_PACKAGE = os.path.dirname(os.path.abspath(__file__))      # кисть/
FILE = os.path.join(_PACKAGE, 'calibration.json')
_PRESETS = os.path.join(os.path.dirname(_PACKAGE), 'presets')

# ----------------------------------------------------------------- стенд узла
PX_ON_MM = 8.0
GROUND = (166, 146, 129)
CANVAS = (400, 200)
STROKE_T = (20, 380)                  # x хода, px (45 мм); y — середина холста
WINDOW = (110, 290)                # x полосы замера: средняя половина хода
ACROSS = 0.8                    # доля ширины следа поперёк, внутренняя
COLOR = (70, 80, 110)             # краска узла: тёмная против светлого грунта
SEEDS = (1, 2, 3, 4, 5, 6, 7, 8)
SEEDS_NARROW = tuple(range(1, 33))   # кисть уже 2,5 мм (20 px): ход по сиду гуляет на 20–30 % — среднее по 32 ходам
NARROW_MM = 2.5
# 5е-2: ln линейного света серой краски, для которой в узле хранится просвет (`сквозь`): от белой (0) до самой тёмной
# (ln `краска._ПОЛ`); чаще у светлых — там просвет не кроющей меняется быстрее всего
GRID = (0.0, -0.03, -0.08, -0.2, -0.4, -0.8, -1.4, -2.2, -3.2, -4.82831)

# 5е-2, жидкая краска: ln света серых красок, которыми ход узла повторяется ради сдвига тона светлой краски (темнее
# exp(−0,8) сдвига нет), и сиды, на которых он меряется
LEVELS = (0.0, -0.08, -0.2, -0.4)
WITHOUT_SHIFT = -0.8
SEEDS_SHIFT = (1, 2)

# ----------------------------------------------------------------- сетка узлов
KINDS = ('opaque', 'semi_opaque', 'transparent')
THINNERS = (0.0, 1.0, 0.3, 0.5, 0.7)     # порядок оси в таблице: первые два — в главном файле, дальше — по файлу на узел
IN_MAIN = 2
PRESSURES = (0.3, 0.45, 0.6, 0.8)
LOADS = (0.002, 0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.2, 0.28, 0.4, 0.55, 0.7, 0.9)
WIDTHS_MM = {                     # по пресету, мм (при 8 px/мм ×8 — px). Узкая кисть с остриём (`остриё` 1: мягкая,
    # круглая, плоская_узкая) от 12 до 16 px переходит от острого кончика к плашмя (`числа._ОСТРАЯ`): покрытие там
    # встаёт ступенью вдвое — узлы через 1 px; в остальном покрытие от ширины почти не зависит — узлы реже
    'flat': (2.0, 3.0, 4.0, 6.0, 9.0, 12.5, 18.0),
    'soft': (1.0, 1.5, 1.625, 1.75, 1.875, 2.0, 3.0, 5.0, 9.0, 15.0),
    'flat_narrow': (0.75, 1.0, 1.25, 1.5, 1.625, 1.75, 1.875, 2.0, 2.5),
    'round_': (1.0, 1.25, 1.5, 1.625, 1.75, 1.875, 2.0, 2.5, 3.5, 5.0, 7.0),
    'dry': (2.0, 3.0, 4.5, 6.0, 9.0, 12.0),
    'liner': (0.25, 0.375, 0.5),
    'palette_knife': (2.0, 3.0, 5.5, 8.0),
}
FIELDS = ('coverage', 'thickness', 'share', 'spread', 'thickness_spread')
MEASURE = ('coverage', 'thickness', 'share')
COLOR_FIELDS = ('through', 'through_spread', 'shift')   # 5е-2: по узлу — списки: просвет и его σ по сиду на точках `СЕТКА`; сдвиг тона жидкой на `УРОВНИ`

# файлы, от которых зависит одиночный ход по сухому (хеш — по их коду без комментариев и строк описания)
_PRESET_OF = {'round_': 'round'}    # the key of a brush shape -> the name of its preset file (the round one is underscored in the code)
_PHYSICS = ('laying.py', 'numbers.py', 'tool.py', 'brush.py', 'strands.py', 'soft.py', 'groove.py', 'paint.py',
           'mm.py', 'path.py', 'merging.py', 'grain.py', 'gap.py', 'knife.py')


# ----------------------------------------------------------------- замер узла
def _film(pk, col, pr, paint):
    """5е-2: что в полосе хода от цвета краски не зависит — (голое место 1 − покрытие, показатель плёнки e, ln тона).
    пк, цв (линейный), пр — покрытие, цвет и пропуск слоя, краска — линейный цвет, которым ход положен. Плёнка
    пропускает `цвет ** e` (`краска.пропуск_плёнки`), e — по толщине, один на все каналы; цвет плёнки в пикселе —
    краска × тон пряди. Кроющая густая (пр None) света сквозь плёнку не пускает: e = 0."""
    from .paint import _HALF
    bare = 1.0 - pk
    if pr is None:
        return bare, np.zeros(pk.shape), np.zeros(col.shape)
    lc = np.log(np.clip(col, _HALF, 1.0)).sum(axis=-1)
    e = np.where(lc < -1e-9, np.log(np.maximum(pr, 1e-300)).sum(axis=-1) / np.minimum(lc, -1e-9), 0.0)
    return bare, e, np.log(np.maximum(col, 1e-12) / np.maximum(np.asarray(paint, np.float64), 1e-12))


def _through(film, s):
    """5е-2: просвет полосы хода (`_плёнка`) для краски с ln линейного света s (число — серая, тройка — по каналам) —
    той же формулой, что `х.просвет`: голое место × яркость пропуска плёнки."""
    from .paint import _HALF
    from .gap import BRIGHTNESS
    bare, e, lton = film
    return float((bare * (np.exp(e[..., None] * np.clip(np.asarray(s, np.float64) + lton, math.log(_HALF), 0.0))
                          @ BRIGHTNESS.astype(np.float64))).mean())


def _stroke_t_node(preset, width_mm, load, pressure, kind, thinner, seed, color):
    """Один ход стенда краской `цвет` (sRGB) на своём чистом холсте: None (не лёг) или словарь — 'coverage' (1 − просвет
    `х.просвет`), 'thickness', 'share' и 'плёнка' (`_плёнка` полосы замера)."""
    from .canvas import Canvas
    from .brush import Brush, path_with_pressure
    from .paint import Paint, to_linear
    sh_ = float(width_mm) * PX_ON_MM
    h_ = Canvas(CANVAS[0], CANVAS[1], ground=GROUND, px_on_mm=PX_ON_MM, cores=1, hints=False)
    k_ = Brush.from_file(os.path.join(_PRESETS, preset + '.json'), width=sh_)
    yc = CANVAS[1] // 2
    points = path_with_pressure([(STROKE_T[0], yc), (STROKE_T[1], yc)], sh_, pressure=float(pressure), entry=sh_ / 2, convergence=sh_ / 2, seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        resp_ = h_.stroke(points, Paint(color, kind), k_, layer='node', seed=seed, load=float(load),
                   thinner=float(thinner) if thinner else None)
    if not resp_:
        return None
    w = resp_.width or sh_
    y0 = max(0, int(round(yc - ACROSS / 2 * w)))
    y1 = min(CANVAS[1], max(y0 + 1, int(round(yc + ACROSS / 2 * w)) + 1))
    p_ = h_.gap_map((WINDOW[0], y0, WINDOW[1], y1), hole_count=0)
    sl = h_.layers['node']
    pk = np.asarray(sl.coverage[y0:y1, WINDOW[0]:WINDOW[1]], np.float64)
    tl = np.asarray(sl.thickness[y0:y1, WINDOW[0]:WINDOW[1]], np.float64)
    col = np.asarray(sl.color[y0:y1, WINDOW[0]:WINDOW[1]], np.float64)
    pr = None if sl.skip is None else np.asarray(sl.skip[y0:y1, WINDOW[0]:WINDOW[1]], np.float64)
    body = float(np.percentile(pk, 90))
    return {'coverage': float(1.0 - p_.summary['gap_map']), 'thickness': float(tl.mean()),
            'share': float((pk >= 0.5 * body).mean()) if body > 0 else 0.0,
            'film': _film(pk, col, pr, to_linear(color))}


def _grey(s):
    """sRGB 0–255 серой краски с ln линейного света s."""
    from .paint import from_linear
    return tuple(float(v) for v in from_linear(np.full(3, math.exp(s))) * 255.0)


def measure_node(preset, width_mm, load, pressure, kind, thinner, seed=1, color=COLOR, shift=False):
    """Один ход узла: покрытие, толщина, доля полосы с краской, `сквозь` (просвет по `СЕТКА`) — словарь. Холст свой,
    чистый. цвет — краска хода (таблица снята с `ЦВЕТ`; другой — живой ход для сверки). сдвиг — у жидкой краски
    (разбавитель 1) ещё и `сдвиг`: тон прядей жидкой краски сходится к общему в пигментном состоянии
    (`укладка._текучая`), и светлая краска от этого темнеет (белая — на ~10 %), а тёмная нет — этого по ходу тёмной
    краской не узнать. Поэтому ход повторяется серыми красками `УРОВНИ`, и для каждой ищется сдвиг ln света, с которым
    счёт по плёнке хода даёт живой просвет."""
    r_ = _stroke_t_node(preset, width_mm, load, pressure, kind, thinner, seed, color)
    if r_ is None:
        d_ = {'coverage': 0.0, 'thickness': 0.0, 'share': 0.0, 'through': [1.0] * len(GRID)}
    else:
        film = r_.pop('film')
        d_ = dict(r_, through=[_through(film, s) for s in GRID])
    if shift:
        d_['shift'] = [0.0] * len(LEVELS)
        for k, s in enumerate(LEVELS if r_ is not None and thinner else ()):
            zh_ = _stroke_t_node(preset, width_mm, load, pressure, kind, thinner, seed, _grey(s))
            if zh_ is None:
                continue
            target, lo, hi = 1.0 - zh_['coverage'], -1.0, 0.3
            for _ in range(24):                      # просвет растёт со светом краски — делением пополам
                d = 0.5 * (lo + hi)
                lo, hi = (lo, d) if _through(film, s + d) > target else (d, hi)
            d_['shift'][k] = 0.5 * (lo + hi)
    return d_


def seeds_node(width_mm):
    return SEEDS_NARROW if float(width_mm) < NARROW_MM else SEEDS


def _node(task):
    preset, sh_, n_, nj, kind, r_ = task
    rr = [measure_node(preset, sh_, n_, nj, kind, r_, seed, shift=seed in SEEDS_SHIFT) for seed in seeds_node(sh_)]
    d_ = {p_: float(np.mean([r[p_] for r in rr])) for p_ in MEASURE}
    d_['spread'] = float(np.std([r['coverage'] for r in rr]))            # одиночный ход по сиду: σ покрытия
    d_['thickness_spread'] = float(np.std([r['thickness'] for r in rr]))
    skv = np.array([r['through'] for r in rr])
    d_['through'], d_['through_spread'] = [float(v) for v in skv.mean(axis=0)], [float(v) for v in skv.std(axis=0)]
    d_['shift'] = [float(v) for v in np.mean([r['shift'] for r in rr if 'shift' in r], axis=0)]
    return d_


# ----------------------------------------------------------------- хеш физики
def _code_without_words(text, without_import=False):
    """Код без комментариев и строк описания: правка слов хеш не меняет, правка числа или строки кода — меняет.
    без_импорта — и без строк import (у замера узла: что он зовёт, хешируется своими файлами)."""
    tree = ast.parse(text)
    if without_import:
        for node in ast.walk(tree):
            body = getattr(node, 'body', None)
            if isinstance(body, list):
                node.body = [at_ for at_ in body if not isinstance(at_, (ast.Import, ast.ImportFrom))] or [ast.Pass()]
    for node in ast.walk(tree):
        body = getattr(node, 'body', None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                and isinstance(getattr(body[0], 'value', None), ast.Constant) and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree, include_attributes=False)


def hash_physics(folder=None):
    """sha256 (первые 16 знаков) кода физики хода, замера узла, сетки и пресетов; папка — пакет `кисть/` (своя копия —
    для сторожа), пресеты — рядом с ней."""
    folder = folder or _PACKAGE
    h = hashlib.sha256()
    for name in _PHYSICS:
        with open(os.path.join(folder, name), encoding='utf-8') as f:
            h.update(name.encode() + b'\0' + _code_without_words(f.read()).encode() + b'\0')
    for f_ in (measure_node, _stroke_t_node, _film, _through, _grey, _node):
        h.update(_code_without_words(textwrap.dedent(inspect.getsource(f_)), without_import=True).encode())
    h.update(json.dumps([PX_ON_MM, GROUND, CANVAS, STROKE_T, WINDOW, ACROSS, COLOR, SEEDS, SEEDS_NARROW, NARROW_MM, GRID, LEVELS, WITHOUT_SHIFT, SEEDS_SHIFT]).encode())
    presets = os.path.join(os.path.dirname(folder), 'presets')
    for name in sorted(WIDTHS_MM):
        with open(os.path.join(presets, _PRESET_OF.get(name, name) + '.json'), encoding='utf-8') as f:
            h.update(json.dumps(json.load(f), sort_keys=True, ensure_ascii=False).encode())
    return h.hexdigest()[:16]


# ----------------------------------------------------------------- пересчёт
def _tasks():
    for preset, shh in WIDTHS_MM.items():
        for kind in KINDS:
            for r_ in THINNERS:
                for sh_ in shh:
                    for nj in PRESSURES:
                        for n_ in LOADS:
                            yield (preset, sh_, n_, nj, kind, r_)


def part(file_name, r_):
    """Имя файла узла разбавителя `р` при главном файле таблицы."""
    root, tail = os.path.splitext(file_name)
    return f'{root}_r_{r_:g}{tail}'


def write_parts(t_, file_name, fields):
    """Таблица т (поля пресетов — [вид][разбавитель]…) — в главный файл (узлы `В_ГЛАВНОМ`) и по файлу на прочие узлы."""
    for k in [None] + list(range(IN_MAIN, len(THINNERS))):
        avg = slice(0, IN_MAIN) if k is None else slice(k, k + 1)
        presets = {p_: {'widths_mm': d_['widths_mm'], **{field: [kind[avg] for kind in d_[field]] for field in fields}}
                   for p_, d_ in t_['presets'].items()}
        d_ = {**t_, 'presets': presets} if k is None else {'hash_': t_['hash_'], 'thinner': THINNERS[k], 'presets': presets}
        with open(file_name if k is None else part(file_name, THINNERS[k]), 'w', encoding='utf-8') as f:
            json.dump(d_, f, ensure_ascii=False, separators=(',', ':'))


def read_parts(file_name, fields):
    """Таблица главного файла с узлами разбавителя из файлов-частей; нет части или она снята с другой физики — узла нет
    (`т['разбавители']` — узлы, что есть). Поля пресетов — массивы."""
    with open(file_name, encoding='utf-8') as f:
        t_ = json.load(f)
    pieces = [t_]
    t_['thinners'] = list(THINNERS[:IN_MAIN])
    for r_ in THINNERS[IN_MAIN:]:
        if not os.path.exists(part(file_name, r_)):
            break
        with open(part(file_name, r_), encoding='utf-8') as f:
            d_ = json.load(f)
        if d_['hash_'] != t_['hash_']:
            break
        t_['thinners'].append(r_)
        pieces.append(d_)
    for name, pr in t_['presets'].items():
        for p_ in fields(t_):
            pr[p_] = np.concatenate([np.asarray(d_['presets'][name][p_], np.float64) for d_ in pieces], axis=1)
    return t_


def recompute(processes=16, file_name=FILE, print_=print):
    """Снять всю таблицу заново (в процессах, не больше 16) и записать `файл`. Отвечает секундами счёта."""
    import multiprocessing as mp
    import time
    processes = max(1, min(16, int(processes)))
    h_ = hash_physics()                       # до счёта: исходник модуля, правленный во время счёта, хеша не собьёт
    tasks = list(_tasks())
    t = time.time()
    with mp.get_context('fork').Pool(processes) as pool:
        numbers = pool.map(_node, tasks, chunksize=8)
    sec = time.time() - t
    by = {(z_[0], z_[1], z_[2], z_[3], z_[4], z_[5]): ch_ for z_, ch_ in zip(tasks, numbers)}
    presets = {}
    for preset, shh in WIDTHS_MM.items():
        d_ = {'widths_mm': list(shh)}
        for p_ in FIELDS:     # [вид][разбавитель][ширина][нажим][нагрузка]
            d_[p_] = [[[[[round(by[(preset, sh_, n_, nj, kind, r_)][p_], 5) for n_ in LOADS] for nj in PRESSURES]
                      for sh_ in shh] for r_ in THINNERS] for kind in KINDS]
        for p_ in COLOR_FIELDS:     # то же — списками
            d_[p_] = [[[[[[round(v, 4) for v in by[(preset, sh_, n_, nj, kind, r_)][p_]] for n_ in LOADS] for nj in PRESSURES]
                      for sh_ in shh] for r_ in THINNERS] for kind in KINDS]
        presets[preset] = d_
    t_ = {'hash_': h_, 'node_count': len(tasks),
         'stroke_count': sum(len(seeds_node(z_[1])) + (len(LEVELS) * len(SEEDS_SHIFT) if z_[5] else 0) for z_ in tasks), 'seconds': round(sec, 1),
         'processes': processes,
         'stand': {'px_on_mm': PX_ON_MM, 'ground': GROUND, 'canvas': CANVAS, 'stroke_x': STROKE_T, 'window_x': WINDOW,
                   'across': ACROSS, 'color': COLOR, 'seeds': SEEDS, 'narrow_seeds': SEEDS_NARROW, 'narrow_mm': NARROW_MM},
         'axes': {'kind': KINDS, 'thinner': THINNERS, 'pressure': PRESSURES, 'load': LOADS, 'through': GRID, 'shift': LEVELS},
         'fields': FIELDS, 'polya_cveta': COLOR_FIELDS, 'presets': presets}
    write_parts(t_, file_name, FIELDS + COLOR_FIELDS)
    print_(f'калибровка: {len(tasks)} узлов, {t_["stroke_count"]} ходов, {processes} процессов — {sec:.0f} с → {file_name}')
    return sec


# ----------------------------------------------------------------- чтение
_TABLE = {}


def table(file_name=FILE):
    """Таблица из файла (раз на процесс); снятая с другой физики — предупреждение, числа те, что в файле."""
    if file_name not in _TABLE:
        if not os.path.exists(file_name):
            raise FileNotFoundError(f'калибровка: нет таблицы {file_name} — python3 -m кисть.калибровка --пересчитать')
        t_ = read_parts(file_name, lambda t_: list(t_['fields']) + list(t_.get('polya_cveta', ())))
        for pr in t_['presets'].values():
            if 'shift' in pr:
                # сдвиг тона жидкой — только потемнение светлой краски (замер: 0…−0,115). Где ход почти не кроет (просвет
                # белой и серой exp(−0,4) разнится меньше 0,002), поиск сдвига упирается в свои границы: просвет от него
                # не зависит — там сдвига нет; вверх (светлее белой) сдвига не бывает
                skv = pr['through']
                empty = (skv[..., 0] - skv[..., GRID.index(-0.4)]) < 0.002
                pr['сдвиг как снят'] = pr['shift']               # для сверки с живым узлом
                pr['shift'] = np.where(empty[..., None], 0.0, np.clip(pr['shift'], -0.2, 0.0))
        if t_.get('hash_') != hash_physics():
            warnings.warn(f'калибровка: таблица снята с другой физики (хеш {t_.get("hash_")}, ядро {hash_physics()}) — '
                          'числа могут разойтись с мазком; python3 -m кисть.калибровка --пересчитать', stacklevel=3)
        _TABLE[file_name] = t_
    return _TABLE[file_name]


def _names_presets():
    names = {}
    for preset in WIDTHS_MM:
        with open(os.path.join(_PRESETS, preset + '.json'), encoding='utf-8') as f:
            names[json.load(f)['name']] = preset
    return names


def _preset_brushes(brush, px_on_mm):
    """(пресет, ширина в мм) кисти; кисть с полями не как у пресета — предупреждение с их именами."""
    from dataclasses import asdict
    from .brush import Brush
    if isinstance(brush, str):
        if brush not in WIDTHS_MM:
            raise ValueError(f'калибровка: пресет {brush!r} — в таблице {", ".join(WIDTHS_MM)}')
        raise ValueError('калибровка: нужна кисть (`Кисть.из_файла(…, ширина=…)`), а не имя пресета — ширина берётся из неё')
    preset = _names_presets().get(brush.name)
    if preset is None:
        raise ValueError(f'калибровка: кисть «{brush.name}» не из пресетов ({", ".join(WIDTHS_MM)}) — таблицы для неё нет; '
                         'нагрузку — пробником или `х.перебор`')
    if brush.width_mm is not None:
        sh_ = float(brush.width_mm)
    else:
        sh_ = float(brush.width) / float(px_on_mm or PX_ON_MM)
    ref = asdict(Brush.from_file(os.path.join(_PRESETS, preset + '.json')))
    own_part = asdict(brush)
    other = sorted(p_ for p_ in ref if p_ not in ('width', 'width_mm', 'load') and own_part[p_] != ref[p_])
    if other:
        warnings.warn(f'калибровка: у кисти «{preset}» не как у пресета: {", ".join(other)} — таблица снята с пресета, '
                      'ход может лечь иначе; проверь пробником', stacklevel=3)
    return preset, sh_


def _index(axes, v, log):
    """(i, доля) — между узлами i и i+1; v внутри [оси[0], оси[-1]]."""
    oo = np.log(axes) if log else np.asarray(axes, np.float64)
    vv = math.log(v) if log else float(v)
    if len(oo) == 1:
        return 0, 0.0
    i = int(np.clip(np.searchsorted(oo, vv) - 1, 0, len(oo) - 2))
    return i, float(np.clip((vv - oo[i]) / (oo[i + 1] - oo[i]), 0.0, 1.0))


def _in_limits(name, v, axes, where):
    if not (axes[0] - 1e-9 <= v <= axes[-1] + 1e-9):
        near = min(max(v, axes[0]), axes[-1])
        raise ValueError(f'калибровка: {name} {v:g} вне таблицы{where} — в ней {axes[0]:g}…{axes[-1]:g}; ближайшее — {near:g}')


def _thinner(r_):
    """Разбавитель числом 0–1 (None — густая, 0)."""
    r_ = 0.0 if r_ is None else float(r_)
    if not 0.0 <= r_ <= 1.0:
        raise ValueError(f'калибровка: разбавитель {r_:g} вне таблицы — в ней 0 (густая) … 1 (жидкая); ближайшее — {min(max(r_, 0.0), 1.0):g}')
    return r_


def weights_thinner(t_, r_):
    """[(номер узла оси разбавителя таблицы т, вес)] — прямая между соседними узлами."""
    if len(t_['thinners']) < len(THINNERS) and r_ not in t_['thinners']:
        raise ValueError(f'калибровка: разбавитель {r_:g} — в этой таблице только {", ".join(f"{v:g}" for v in t_["thinners"])} (нет файлов-частей или они сняты с '
                         'другой физики) — пересчитать: python3 -m кисть.калибровка --пересчитать, python3 -m кисть.ряды --пересчитать')
    nodes = sorted(t_['thinners'])
    i, a = _index(nodes, r_, False)
    return [(t_['thinners'].index(nodes[k]), w) for k, w in ((i, 1.0 - a), (min(i + 1, len(nodes) - 1), a)) if w > 0.0]


def _kind(kind):
    kind = 'glazing' if kind == 'glaze' else kind
    if kind == 'glazing':
        raise ValueError("калибровка: вид 'glazing_' — мутность 0: не кроет, покрытие 0 при любой нагрузке; "
                         'под покрытие её в таблице нет; толщину плёнки — `нагрузка_для(кисть, толщина=…, вид=\'лессировочная\')` (как у прозрачной)')
    if kind not in KINDS:
        raise ValueError(f'калибровка: вид {kind!r} — в таблице {", ".join(KINDS)}; мутность числом — пробником')
    return KINDS.index(kind)


def _curve(t_, preset, sh_, pressure, iv, r_, field):
    """Значения поля по узлам нагрузки при ширине ш, нажиме и разбавителе р — интерполяцией по ширине (log), нажиму и
    разбавителю."""
    return sum(w * _curve_node(t_, preset, sh_, pressure, iv, ir, field) for ir, w in weights_thinner(t_, r_))


def _curve_node(t_, preset, sh_, pressure, iv, ir, field):
    """То же в узле разбавителя номер iр."""
    pr = t_['presets'][preset]
    shh = pr['widths_mm']
    _in_limits('width', sh_, shh, f' «{preset}» (мм)')
    _in_limits('pressure', pressure, PRESSURES, '')
    i, a = _index(shh, sh_, True)
    j, b = _index(PRESSURES, pressure, False)
    m_ = pr[field][iv, ir]
    j1 = min(j + 1, len(PRESSURES) - 1)
    i1 = min(i + 1, len(shh) - 1)
    return ((1 - a) * ((1 - b) * m_[i, j] + b * m_[i, j1]) + a * ((1 - b) * m_[i1, j] + b * m_[i1, j1]))


LINEARLY = ('thickness', 'thickness_spread')    # плёнка идёт за нагрузкой прямо — между узлами по самой нагрузке, прочее — по log


def _depth(coverage):
    """ln оптической глубины плёнки: покрытие = 1 − exp(−глубина). У не кроющей краски глубина идёт за нагрузкой
    степенью (тонкая плёнка — покрытие ∝ нагрузка^p, толстая — насыщается), и между узлами нагрузки она точнее прямой
    по log нагрузки вдвое (5е-2, замер по узлам через один)."""
    return np.log(-np.log(1.0 - np.clip(coverage, 1e-6, 1.0 - 1e-6)))


def _along_load(curve, load, field='coverage', depth=False):
    i, a = _index(LOADS, load, field not in LINEARLY)
    no, ve = curve[i], curve[min(i + 1, len(LOADS) - 1)]
    if depth and min(no, ve) > 1e-6:
        return float(1.0 - math.exp(-math.exp((1 - a) * _depth(no) + a * _depth(ve))))
    return float((1 - a) * no + a * ve)


def _turbidity_zero(kind):
    if isinstance(kind, str):
        return kind in ('glazing', 'glaze')
    return isinstance(kind, (int, float, np.floating)) and not isinstance(kind, bool) and float(kind) == 0.0


def _glaze(kind, color):
    """О-1, хвост Ф-1: краска мутности 0 (`'glazing_'`, мутность 0 числом — доводом `вид` или видом `цвет`) под
    `толщина=`: толщина плёнки от мутности не зависит — берётся строка `'transparent'` (плоская 24 px, нагрузка 0,0189 —
    толщина 0,00567 у обеих). Под `покрытие=` — прежняя ошибка `_вид`: мутность 0 не кроет."""
    vk = getattr(color, 'kind', None)
    if kind is not None:
        if not _turbidity_zero(kind):
            return False
        if vk is not None and not _turbidity_zero(vk):
            raise ValueError(f'калибровка: вид={kind!r}, а краска цвет= — {vk!r}; оставь одно')
        return True
    return _turbidity_zero(vk)


def _kind_paints(kind, color):
    """Вид словом: довод `вид` или вид краски `цвет` (`Краска(rgb, 'transparent')`); оба и разные — ошибка."""
    vk = getattr(color, 'kind', None)
    vk = 'opaque' if vk == 1.0 else vk
    if kind is None:
        return 'opaque' if vk is None else vk
    if vk is not None and (not isinstance(vk, str) or _kind(vk) != _kind(kind)):
        raise ValueError(f'калибровка: вид={kind!r}, а краска цвет= — {vk!r}; оставь одно')
    return kind


def _color(color):
    """Цвет краски (sRGB 0–255: кортеж, `Краска`, ответ `цвет(L, C, h)`) -> ln линейного света по каналам; None — None."""
    if color is None:
        return None
    from .paint import to_linear, _HALF
    try:
        c_ = np.asarray(tuple(color), np.float64)
    except (TypeError, ValueError):
        c_ = np.zeros(0)
    if c_.shape != (3,) or not np.all(np.isfinite(c_)) or c_.min() < 0.0 or c_.max() > 255.0:
        raise ValueError(f'калибровка: цвет={color!r} — нужен sRGB (r, g, b) 0–255, как у `Краска`, или `цвет(L, C, h)`')
    return np.log(np.clip(to_linear(c_), _HALF, 1.0))


def _color_gap(kr, s, log=True, shift=None):
    """Просвет краски с ln каналов s по кривым `сквозь` кр (узлы нагрузки, точки `СЕТКА`): по каналу — между точками
    сетки (просвет — по логарифму: у ровной плёнки он exp(e·s); σ — прямо), каналы — с весом яркости, как у
    `х.просвет`. сдвиг (узлы нагрузки, `УРОВНИ`) — жидкая краска: светлый канал темнее на сдвиг своего уровня."""
    from .gap import BRIGHTNESS
    x = -np.asarray(GRID)
    kr = np.asarray(kr, np.float64)
    rows = np.arange(len(kr))
    result = np.zeros(len(kr))
    for weight, sc in zip(BRIGHTNESS.astype(np.float64), s):
        ss = np.full(len(kr), float(sc))
        if shift is not None:
            uu = [-u for u in LEVELS] + [-WITHOUT_SHIFT]
            ss = np.minimum(ss + np.array([np.interp(-sc, uu, list(row) + [0.0]) for row in shift]), 0.0)
        xx = np.clip(-ss, x[0], x[-1])
        i = np.clip(np.searchsorted(x, xx) - 1, 0, len(x) - 2)
        a = (xx - x[i]) / (x[i + 1] - x[i])
        no, ve = kr[rows, i], kr[rows, i + 1]
        if log:
            v = np.exp((1 - a) * np.log(np.maximum(no, 1e-6)) + a * np.log(np.maximum(ve, 1e-6)))
            v = np.where(np.maximum(no, ve) <= 1e-6, 0.0, v)
        else:
            v = (1 - a) * no + a * ve
        result = result + weight * v
    return result


NEEDED_COLOR = ('{кто}: нужен цвет=…: покрытие не кроющей зависит от цвета — {где} пропускает свет сквозь плёнку, светлая '
              'кроет слабее тёмной в 2–5 раз; дай краску хода: цвет=(r, g, b), `Краска` или `цвет(L, C, h)`')


def _coverage(t_, preset, sh_, pressure, iv, r_, s):
    """Кривая покрытия по узлам нагрузки и её σ при разбавителе р — прямой между узлами разбавителя."""
    parts = [(w, _coverage_node(t_, preset, sh_, pressure, iv, ir, s)) for ir, w in weights_thinner(t_, r_)]
    return sum(w * ch_[0] for w, ch_ in parts), sum(w * ch_[1] for w, ch_ in parts)


def _coverage_node(t_, preset, sh_, pressure, iv, ir, s):
    """То же в узле разбавителя номер iр: кроющая густая — поля таблицы, не кроющая — по `сквозь` и цвету."""
    if iv == 0 and ir == 0:
        return _curve_node(t_, preset, sh_, pressure, iv, ir, 'coverage'), _curve_node(t_, preset, sh_, pressure, iv, ir, 'spread')
    if 'through' not in t_['presets'][preset]:
        raise ValueError('калибровка: таблица снята до 5е-2, цвета в ней нет — python3 -m кисть.калибровка --пересчитать')
    shift = _curve_node(t_, preset, sh_, pressure, iv, ir, 'shift') if ir else None
    return (1.0 - _color_gap(_curve_node(t_, preset, sh_, pressure, iv, ir, 'through'), s, shift=shift),
            _color_gap(_curve_node(t_, preset, sh_, pressure, iv, ir, 'through_spread'), s, log=False, shift=shift))


def _what_behind_paint(iv, r_):
    return f'{KINDS[iv]}{f" с разбавителем {r_:g}" if r_ else ""} краска'


def along_table(brush, load, pressure=0.6, kind=None, thinner=None, px_on_mm=None, color=None):
    """Что даст одиночный ход по сухому грунту: {'coverage', 'thickness', 'share', 'spread', 'разброс_толщины'} по
    таблице. цвет — краска хода (sRGB 0–255, `Краска` — с неё и вид, `цвет(L, C, h)`): не кроющей (прозрачная,
    полукроющая, любая с разбавителем) он обязателен — её покрытие зависит от цвета; кроющей густой не нужен.
    Вне таблицы и не кроющая без цвета — ValueError."""
    t_ = table()
    preset, sh_ = _preset_brushes(brush, px_on_mm)
    from .tool import LOADS as NAMES
    n_ = NAMES[load] if isinstance(load, str) else float(load)
    _in_limits('load', n_, LOADS, '')
    iv, r_ = _kind(_kind_paints(kind, color)), _thinner(thinner)
    s = _color(color)
    if (iv or r_) and s is None:
        raise ValueError(NEEDED_COLOR.format(who='along_table', where=_what_behind_paint(iv, r_)))
    response = {p_: round(_along_load(_curve(t_, preset, sh_, pressure, iv, r_, p_), n_, p_), 4) for p_ in FIELDS}
    if iv or r_:
        kr, σ = _coverage(t_, preset, sh_, pressure, iv, r_, s)
        response['coverage'], response['spread'] = round(_along_load(kr, n_, depth=True), 4), round(_along_load(σ, n_), 4)
    return response


def load_for(brush, coverage=None, pressure=0.6, kind=None, thinner=None, thickness=None, px_on_mm=None, color=None):
    """В-2: нагрузка числом, при которой одиночный ход этой кистью по сухому грунту кроет на `покрытие` (1 − просвет
    грунта, как у `х.просвет`) или кладёт плёнку `толщина` (h, как `Слой.толщина`) — по таблице `калибровка.json`.

    Кисть — из пресета (`Кисть.из_файла`), ширина в мм или px (px — при `px_на_мм`, по умолчанию 8). Вид — `'opaque'`
    (умолчание), `'semi_opaque'`, `'transparent'`; `'glazing_'` (мутность 0, и числом) — только под `толщина=`, строкой
    `'transparent'` (толщина плёнки от мутности не зависит), под `покрытие=` — `ValueError` (не кроет); разбавитель — 0–1 (узлы 0, 0,3, 0,5, 0,7, 1). цвет — краска хода (sRGB
    0–255, `Краска` — с неё берётся и вид, `цвет(L, C, h)`): под `покрытие` не кроющей (прозрачная, полукроющая, любая
    с разбавителем) обязателен — светлая кроет слабее тёмной при той же нагрузке; кроющей густой и под `толщина`
    не нужен. Недостижимое (покрытие выше, чем у нагрузки 0,9, ниже, чем у 0,002), вне таблицы и не кроющая без
    цвета — `ValueError` словами."""
    if (coverage is None) == (thickness is None):
        raise ValueError('нагрузка_для: одно из двух — покрытие= или толщина=')
    field, target = ('coverage', float(coverage)) if coverage is not None else ('thickness', float(thickness))
    t_ = table()
    preset, sh_ = _preset_brushes(brush, px_on_mm)
    less = field == 'thickness' and _glaze(kind, color)
    iv, r_ = (KINDS.index('transparent') if less else _kind(_kind_paints(kind, color))), _thinner(thinner)
    s = _color(color)
    if field == 'coverage':
        if (iv or r_) and s is None:
            raise ValueError(NEEDED_COLOR.format(who='load_for', where=_what_behind_paint(iv, r_)))
        kr = _coverage(t_, preset, sh_, pressure, iv, r_, s)[0]
    else:
        kr = _curve(t_, preset, sh_, pressure, iv, r_, field)
    kr = np.maximum.accumulate(kr)      # не убывает: первая нагрузка, что даёт цель
    where = f'«{preset}» {sh_:g} мм, нажим {pressure:g}, {"лессировочная (толщина — как у прозрачной)" if less else KINDS[iv]}, разбавитель {r_:g}'
    if field == 'coverage' and (iv or r_):
        where += ', цвет ({:g}, {:g}, {:g})'.format(*tuple(color)[:3])
    if target > kr[-1] + 1e-9:
        raise ValueError(f'нагрузка_для: {field} {target:g} недостижимо — {where}: наибольшее {kr[-1]:.3f} при нагрузке '
                         f'{LOADS[int(np.argmax(kr >= kr[-1] - 1e-9))]:g}; больше — шире кисть, плотнее (кроющая, без '
                         'разбавителя) или темнее краска, или второй ход по высохшему')
    if target < kr[0] - 1e-9:
        raise ValueError(f'нагрузка_для: {field} {target:g} недостижимо — {where}: наименьшее {kr[0]:.4f} при нагрузке '
                         f'{LOADS[0]:g}; тоньше — вытертая кисть (нагрузка 0) по сырому или прозрачнее краска')
    k = int(np.argmax(kr >= target - 1e-12))
    if k == 0:
        return float(LOADS[0])
    a = (target - kr[k - 1]) / (kr[k] - kr[k - 1]) if kr[k] > kr[k - 1] else 1.0
    if field == 'coverage' and (iv or r_) and kr[k] > kr[k - 1] > 1e-6:      # не кроющая: между узлами — по глубине плёнки
        a = float(np.clip((_depth(target) - _depth(kr[k - 1])) / (_depth(kr[k]) - _depth(kr[k - 1])), 0.0, 1.0))
    if field in LINEARLY:
        return round(float(LOADS[k - 1] + a * (LOADS[k] - LOADS[k - 1])), 5)
    lo, lv = math.log(LOADS[k - 1]), math.log(LOADS[k])
    return round(float(math.exp(lo + a * (lv - lo))), 5)


# ----------------------------------------------------------------- сверка
def verify(node_count=8, nodes=None, file_name=FILE, print_=print):
    """Хеш и живые ходы на узлах против таблицы: `узлы` — список (пресет, ширина_мм, нагрузка, нажим, вид, разбавитель)
    или `узлов` через равный шаг по сетке. Отвечает списком расхождений словами (пустой — сходится)."""
    t_ = table(file_name)
    troubles = []
    if t_['hash_'] != hash_physics():
        troubles.append(f'хеш таблицы {t_["hash_"]} ≠ хеш ядра {hash_physics()}')
    if nodes is None:
        tasks = list(_tasks())
        step = max(1, len(tasks) // node_count)
        nodes = tasks[step // 2::step][:node_count]
    for z_ in nodes:
        preset, sh_, n_, nj, kind, r_ = z_
        pr = t_['presets'][preset]
        and_ = (KINDS.index(kind), t_['thinners'].index(r_), pr['widths_mm'].index(sh_), PRESSURES.index(nj), LOADS.index(n_))
        live = _node(z_)
        for p_ in FIELDS + COLOR_FIELDS:
            if p_ not in pr:
                troubles.append(f'в таблице нет поля «{p_}» — снята до 5е-2')
                break
            for k, (v, zh_) in enumerate(zip(np.atleast_1d(pr['сдвиг как снят' if p_ == 'shift' else p_][and_]), np.atleast_1d(live[p_]))):
                if abs(zh_ - v) > 1e-4 + 1e-4 * abs(v):
                    troubles.append(f'узел {z_}: {p_}{f" [{k}]" if p_ in COLOR_FIELDS else ""} в таблице {v:.5f}, '
                                f'живой ход {zh_:.5f}')
    print_('калибровка: сходится с ядром' if not troubles else 'калибровка: разошлась с ядром —\n  ' + '\n  '.join(troubles))
    return troubles


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='python3 -m кисть.калибровка', description=__doc__.split('\n')[0])
    ap.add_argument('--recompute', action='store_true', help='снять таблицу заново')
    ap.add_argument('--processes', type=int, default=16, help='процессов счёта, не больше 16')
    ap.add_argument('--verify', action='store_true', help='хеш и живые узлы против таблицы')
    but_ = ap.parse_args(argv)
    if but_.recompute:
        recompute(but_.processes)
        _TABLE.clear()
    if but_.verify or not but_.recompute:
        return 1 if verify() else 0
    return 0


if __name__ == '__main__':
    sys.exit(main())
