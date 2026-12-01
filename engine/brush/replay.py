"""Повтор журнала мазков:

    python -m кисть.повтор журнал.jsonl --out лист.png

Строка журнала — JSON:
    {"layer": "земля", "size": 7.8, "color": [138, 158, 128], "ctrl": [[x, y], ...], "opacity": 1.0}
По ctrl строится путь с нажимом «вход — тело — сход». Необязательные поля строки:
"colors" — несколько красок на кисти: [[r, g, b, доля], ...] или [[[r, g, b], доля], ...] (вместо "color");
"layout" — раскладка красок: "полосы", "ряд", "смесь", "кончик", "намешано" (Нт-5: смесь красок на кисти); "load" — нагрузка: "протирка", "обычная",
"пастозная" или число; "wipe": true — вытереть кисть перед мазком (иначе она несёт подобранное прошлым
мазком той же кистью); "end" — конец мазка: "подъём", "отрыв", "остановка", "смахивание"; "mix_below": true —
мешать и с сырой краской слоёв ниже; "level" — 0–1: кроющая краска текучая — за ворсом смыкается в ровный слой без борозд, а с лежащим встык или внахлёст сырым ходом своего слоя срастается без щели (п. 15, К4: шов двух текучих ходов решается целиком — встык и внахлёст смыкается по всей длине, зазор, оставленный рукой, остаётся зазором; с ходом без "level" не смыкается; кромка у грунта как легла; К7: набор "colors" полосами с "level" — плёнка ровная, полосы красок раздельны, граница 1–3 px); "ridges" — 0–1: кисть с краской лёгкой рукой кладёт на гребни лежащей краски, ложбины пропускает (п. 13); "reserve" — сухой срыв (п. 17): на сколько ширин кисти хватает краски, больше нуля — ход начинается плотно и рвётся островами; "touch" — касание плоской кисти: 1 — плашмя, 0 — на ребре; "seed", "preset" (имя из папки пресетов или путь к .json),
"paint" — вид краски: "кроющая" (так без поля), "полукроющая", "прозрачная", "лессировочная" (мутность 0) или мутность 0–1;
"pressure" (нажим тела 0–1), "dry" (подсушить на столько перед мазком);
"pressure_along" — нажим по ходу: [[доля пути 0–1, множитель ≥ 0], ...], доли строго по возрастанию; нажим точек
пути (после "end"/"pressure") множится на профиль по доле пройденного пути, между узлами по прямой
(`кисть.нажим_вдоль`, тот же счёт, что у анализатора); null — как без поля; множитель 0 — кисть над холстом:
следа и набора нет, после него кисть входит заново (`кисть.участки_касания`, 11ж);
с полем нажим ведёт рука (К8.1): плоская кисть плашмя касается шириной по самому нажиму — слабо поставленная садится
серединой обоймы и раскрывается до всей ширины к нажиму 0,55 (`Холст.мазок(…, нажим_руки=True)`); без поля — как было;
"hand": false при поле — нажим не ведёт рука (Нт-2: так журнал пишет ход `нажим_вдоль(…)` опорными точками, когда
`Холст.мазок` звали без `нажим_руки=True`); "hand": true — ведёт рука и без поля;
"tool" — снятие сырой краски по ходу (К8.4), строка краски не кладёт: "тряпка" (комок ткани в "size" px: тонкий тон и
полосы нитей и складок вдоль хода) или "скребок" (кромка "size" px поперёк хода: до грунта, валик за концами кромки,
комок на подъёме), или "черенок" (К-14а: круглый твёрдый конец поперечником "size" px процарапывает борозду — сырое
раздвинуто в валики у боков, объём тот же; с нажима 0,8 — до сухого или грунта, слабее — борозда в краске; сида не
берёт); путь и нажим — как у мазка, "layer" — только этот слой; сухое не трогает (`Холст.снять`);
"нож" (М-3, `Холст.прижать`) — кромка "size" px плашмя срезает высохшее и сырое выше плоскости лезвия; "depth" — мм,
глубже стольких под самой высокой точкой под ножом лезвие за ход не садится (без поля — глубину ведёт нажим);
"medium" — 0–1 (Г-1): краска с разбавителем — тоньше, прозрачнее, течёт (борозды смыкаются и у не кроющей), сухой срыв
"reserve" тянется дольше; с "load": "сухая" и 0 — ошибка журнала; без поля — густая, как было;
"fibers" — 0–1 (К6), только с "load": "сухая" (с другой нагрузкой — ошибка журнала): ворс полупустой кисти расчёсан — тело хода плотное, край рвётся волокнами
вдоль хода, просветы длинные по ходу; без поля — как было (клочки);
"load_along" — отдача краски по ходу (К5), только у мягкой кисти: [[доля пути 0–1, множитель 0–1], ...], доли строго по
возрастанию, между узлами по прямой; рука отпускает кисть — след той же ширины и с той же каймой, плёнка тоньше во столько
раз (тон сходит по ходу без смены нажима и ширины; отпущенная кисть краску не тратит и сырое не снимает); с полем, хоть с единицей, плёнка ложится на путь волоска
(на дуге внутренний бок следа не толще наружного), наплыв остановки и ком идут за отдачей — ход по кругу и спиралью тоже; null — как без поля; у щетины
и вместе с отрывом кисти ("pressure_along" с множителем 0) — ошибка с номером строки;
"entry" — длина входа нажима, px журнала; "angle" — у тычка из одной точки направление кисти, градусы от оси x (11ж).
Кисть в руке по ходу (К1) — поля в форме "pressure_along": [[доля пути 0–1, градусы], ...], доли строго по возрастанию,
между узлами по прямой, null — как без поля; единицы — градусы везде:
"rotation_along" — поворот кисти в пальцах от направления хода: 0 — кисть поперёк хода (широкой стороной), 90 — ребром
вдоль хода; угол держится от хода и на дуге; "tilt_along" — наклон ручки, 0–85 (0 — отвесно): пряди тянутся за кистью
дальше (закон ядра, `укладка`, вдоль_к); "azimuth_along" — куда наклонена ручка, от направления хода (0 — пряди тянутся
назад по ходу, как без поля). Перевод в столбцы ядра (x, y, нажим, dt, наклон °, азимут рад, поворот ° от оси x) —
`углы_вдоль`; у тычка из одной точки хода нет — там "angle", поля по ходу не действуют. Хоть одно поле есть — у кисти
поворот держит рука: доворота плоской кисти за ходом с отставанием нет (у "rotation_along" без поля — 0 по всему ходу).
Кисть одна на каждую пару «пресет, размер»: её грязь переходит из мазка в мазок, пока нет "wipe". Строка {"canvas": [ширина, высота], "ground": [r, g, b]} задаёт холст
(если стоит до первого мазка), строка {"dry": 0.5} — подсушить всё, {"set": 0.5} — дать схватиться, {"wet": 1.0} —
размочить сухое (М-3, `Холст.размочить`);
у всех можно "layer" и "area": [x0, y0, x1, y1] (координаты журнала: множится на масштаб). Строка {"tape": имя, "shape": [в, ш],
"mask": …} — лента скотча (Н-3, `Холст.скотч`; маска — zlib(packbits) в base64, у масштаба — ближайшим пикселем; "layer",
"height" мм), {"untape": имя или null} — снять её (`Холст.снять_скотч`). "set" в строке мазка — схватить всё перед мазком.
Сырые точки пути (К2) — "points": [[x, y, нажим, dt, наклон, азимут, поворот], …] вместо "ctrl": путь как есть — ломаная
по самим точкам (угол остаётся углом), нажим и углы между точками по прямой, входа, схода и нажима по умолчанию нет.
Столбцов — от трёх (x, y, нажим 0–1), у всех точек поровну: dt — мс на шаг от прошлой точки в px журнала (нет или
null — 1 мс на px), наклон ручки — градусы 0–85, азимут — куда наклонена ручка, градусы от направления хода (0 — пряди тянутся назад
по ходу, как без столбца), поворот — градусы на холсте от оси x, как "angle" (направление кисти, широкая сторона
поперёк него; между точками — кратчайшей дугой; без столбца плоская кисть доворачивается за ходом сама). Одна точка — тычок; точка, повторённая на месте, — стояние. "ctrl", "end", "entry", "pressure", "angle"
при "points" — ошибка с номером строки; "pressure_along" множит нажим точек, поле К1 заменяет свой столбец (остальные —
как дала рука). В Python то же — `Холст.мазок(точки_журнала(points, масштаб, кисть.отставание · ширина), …)`; свои точки ядра ломаной — `Холст.мазок(точки, …, ломаная=True)`.
Дорисовка (К3): `--save лист.npz` пишет всё, от чего зависит следующий мазок, — холст, кисти (точная ширина и грязь каждой), масштаб, сид, пресет и
номер последней положенной строки; `--from лист.npz [--start N]` берёт это состояние и кладёт строки журнала с номера N
(номер строки файла, как в сообщениях об ошибке; без `--start` — со строки после сохранённой). Журнал в два захода —
те же пиксели и тот же `.npz`, что журнал целиком. В Python — `загрузить_состояние`, `повторить(…, состояние=, начало=)`,
`сохранить_состояние`.
Контрольные точки (1г): без `--from` повтор пишет состояние в папку `<имя --out>.точки/` (`--checkpoints`) перед
пометкой нового этапа, раз в `--every-sec` секунд (300), каждые `--every` мазков и в конце; печатает ход и сколько
осталось. `--resume` — с ближайшей точки, по которую журнал не менялся (после обрыва и после правки строки), итог бит в
бит как с начала. В папке — последняя точка каждого этапа и до 12 промежуточных лесенкой (у конца журнала гуще),
не больше `--checkpoints-max` ГБ (2); лишнее уходит само (сначала промежуточные, дальние от конца), строкой в stderr; `--save` — жёсткая ссылка на точку конца. В Python — `собрать`."""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import warnings
from dataclasses import asdict

import numpy as np

from .brush import Brush, path_with_pressure, gesture, pressure_along, sections_touches, polyline, jab, _window
from .path import generator_hoda
from .canvas import Canvas, Emptystroke
from .soft import recoil_along
from .paint import Paint
from .tool import hint

from . import scale as mm_

_HINTS = False      # 5б: повтор молчит (стенд подсказок включает их здесь)
_BELOW = {}              # М-7: мазков этого прогона, что в масштабе < 1 легли ниже настройки: {'мягкая': n, 'узкая': n}
from .journal import PHYSICS, difference_physics, previous_scraper, previous_turnaround, previous_stylus, _mark_medium, s_metkoi_mediuma

# Е-7: поля строк журнала. Строка с незнакомым полем — ошибка с номером строки и ближайшим именем; в журнале без
# заголовка "physics" (записан до встроенного журнала) — предупреждение, поле пропускается, как раньше.
FIELDS_CANVAS = {'canvas', 'ground', 'px_per_mm', 'grain', 'physics', 'seed', 'seeds', 'arm'}      # 'arm' — Рм-1: кто и какой рукой вёл ходы (`рука/патч.py`); повтор его не читает
FIELDS_INTENTIONS = {'stage', 'object', 'intent'}
FIELDS_STROKE = {'lines', 'layer', 'size', 'color', 'colors', 'ctrl', 'points', 'core', 'opacity', 'layout', 'load', 'wipe', 'end',
              'mix_below', 'level', 'ridges', 'reserve', 'touch', 'seed', 'preset', 'paint', 'pressure', 'dry', 'set',
              'pressure_along', 'tool', 'fibers', 'load_along', 'entry', 'angle', 'rotation_along', 'tilt_along',
              'azimuth_along', 'brush_tone', 'stripe', 'stripe_len', 'brush', 'hand', 'path_seed', 'path_rng', 'medium',
              'swatch', 'depth', 'arm_from', 'arm_part', 'arm_fill'} | FIELDS_INTENTIONS      # 'arm_from', 'arm_part' — Рм-1: намерение хода, который провела рука; 'arm_fill' — Рм-4: ход дорисовки руки; повтор их не читает
FIELDS_DRYING = {'dry', 'set', 'wet', 'layer', 'area'} | FIELDS_INTENTIONS
FIELDS_LAYERS = {'layer_drop', 'layer_order'} | FIELDS_INTENTIONS
FIELDS_BANDS = {'tape', 'shape', 'mask', 'layer', 'height', 'untape', 'arm_from'} | FIELDS_INTENTIONS   # Н-3: скотч — лента и снятие
FIELDS_BRUSHES = {'brush', 'def', 'wipe', 'dirt', 'pick', 'colors', 'paint', 'layout', 'pick_linear', 'pick_cover', 'pick_medium', 'swatch', 'left'} | FIELDS_INTENTIONS
FIELDS_PALETTE = {'palette', 'color', 'paint'} | FIELDS_INTENTIONS     # М-1: замес палитры
FIELDS_LOAD = {'load_brush', 'wipe', 'rinse', 'color', 'colors', 'paint', 'swatch', 'amount', 'layout'} | FIELDS_INTENTIONS   # Д-1: живая краска кисти
NE_S_YADROM = ('ctrl', 'points', 'end', 'entry', 'pressure', 'angle', 'pressure_along', 'path_seed', 'path_rng') + ('rotation_along', 'tilt_along', 'azimuth_along')
FREE = ('mark', 'note', 'saved')      # строки, которые повтор не исполняет: поля в них — любые

_PRESETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'presets')


def _brush(name, size, cache, tone_brushes=None, scale=1.0):
    key = (name, round(size, 2)) if tone_brushes is None else (name, round(size, 2), float(tone_brushes))
    if key not in cache:
        if name is None:
            name = 'flat' if size >= 20 else 'flat_narrow'
        path = name if name.endswith('.json') else os.path.join(_PRESETS, name + '.json')
        replacements = {} if tone_brushes is None else {'tone_brushes': float(tone_brushes)}       # 11а: поле журнала "brush_tone"
        k_ = Brush.from_file(path, width=size, **replacements)
        if scale != 1.0 and k_.step_mm is None:      # Д-8: шаг ворса пресета — px журнала, как "size"
            k_.step = float(k_.step) * scale
        cache[key] = k_
    return cache[key]


FIELDS_ANGLES = ('rotation_along', 'tilt_along', 'azimuth_along')


def _profile_angle(profile, where, limit=None):
    """Профиль угла по ходу — [[доля пути, градусы], …]: доли 0–1 строго по возрастанию, градусы — конечные,
    с пределом (мин, макс) — в нём. Ответ — массив (n, 2) или None. Кривой — ValueError с `где` в начале."""
    if profile is None:
        return None
    try:
        p_ = np.asarray(profile, dtype=np.float64)
    except (TypeError, ValueError):
        p_ = None
    if p_ is None or p_.ndim != 2 or p_.shape[1] != 2 or len(p_) < 1 or not np.isfinite(p_).all():
        raise ValueError(f'{where}: должен быть списком пар [доля пути, градусы]')
    if (p_[:, 0] < 0).any() or (p_[:, 0] > 1).any():
        raise ValueError(f'{where}: доля пути вне 0–1')
    if (np.diff(p_[:, 0]) <= 0).any():
        raise ValueError(f'{where}: доли пути не по возрастанию')
    if limit is not None and ((p_[:, 1] < limit[0]).any() or (p_[:, 1] > limit[1]).any()):
        raise ValueError(f'{where}: градусы вне {limit[0]:g}–{limit[1]:g}')
    return p_


def _stroke_t_points(xy):
    """Направление хода у каждой точки ломаной, радианы без скачков: среднее соседних отрезков; у стоящих на месте
    точек — направление ближайшего отрезка с длиной."""
    d = np.diff(xy, axis=0)
    exists = np.hypot(d[:, 0], d[:, 1]) > 1e-6
    if not exists.any():
        return np.zeros(len(xy))
    cor = np.arctan2(d[:, 1], d[:, 0])
    number = np.arange(len(d))
    k_blizh = np.where(exists, number, -1)
    np.maximum.accumulate(k_blizh, out=k_blizh)                  # пустой отрезок берёт направление прошлого
    first_idx = int(np.argmax(exists))
    k_blizh[k_blizh < 0] = first_idx
    cor = np.unwrap(cor[k_blizh])
    return np.concatenate([[cor[0]], 0.5 * (cor[:-1] + cor[1:]), [cor[-1]]])


def angles_along(points, rotation=None, tilt_val=None, azimuth=None):
    """К1, поля журнала "rotation_along", "tilt_along", "azimuth_along": профили [[доля пути, градусы], …] -> столбцы
    ядра (наклон °, азимут рад, поворот ° от оси x) у точек мазка (x, y, нажим, dt). Доля пути — по длине ломаной
    точек, как у `нажим_вдоль`; между узлами по прямой. Поворот и азимут — от направления хода в этой точке: кисть
    держится к ходу и на дуге. Нет ни одного профиля — точки как были (тот же объект)."""
    turn = _profile_angle(rotation, 'rotation_along')
    tilt = _profile_angle(tilt_val, 'tilt_along', (0.0, 85.0))
    az = _profile_angle(azimuth, 'azimuth_along')
    t_ = np.asarray(points, np.float64)
    if (turn is None and tilt is None and az is None) or t_.ndim != 2 or t_.shape[1] < 4 or len(t_) < 2:
        return points
    t_ = t_[:, :4]
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(t_[:, :2], axis=0).T))])
    d_ = s / max(s[-1], 1e-9)
    stroke_t = _stroke_t_points(t_[:, :2])

    def by(p_):
        return np.zeros(len(t_)) if p_ is None else np.interp(d_, p_[:, 0], p_[:, 1])
    # ядро (`путь._путь`): угол кисти = поворот − 90°, поперёк кисти — её широкая ось; поворот 0 журнала — угол = ход
    return np.column_stack([t_, by(tilt), stroke_t + np.radians(by(az)), np.degrees(stroke_t) + by(turn) + 90.0])


NE_S_TOCHKAMI = ('ctrl', 'end', 'entry', 'pressure', 'angle', 'path_seed', 'path_rng')


def _stroke_t_polyline(xy, lag=0.0):
    """Куда тянутся пряди у точек набитой ломаной, радианы без скачков — как без столбца азимута у ядра (`путь._путь`):
    касательная хода, сглаженная окном в 1,5 px, а у плоской кисти — доворот за ходом с отставанием (px пути; тот же
    закон, что у поворота самой кисти). Излом руки пряди проходят на этой длине, а не скачком в одной точке: скачок
    рвал след строкой дыр поперёк кисти."""
    d = np.diff(xy, axis=0)
    length = np.hypot(d[:, 0], d[:, 1])
    s = np.concatenate([[0.0], np.cumsum(length)])
    if s[-1] <= 1e-6:
        return np.zeros(len(xy))
    ss = np.linspace(0.0, s[-1], max(int(np.ceil(s[-1] / 0.25)) + 1, 3))
    ds = ss[1] - ss[0]
    exists = np.concatenate([[True], length > 1e-9])              # стоящие на месте точки длины не дают
    x, y = np.interp(ss, s[exists], xy[exists, 0]), np.interp(ss, s[exists], xy[exists, 1])
    dx, dy = _window(np.gradient(x, ds), int(1.5 / ds)), _window(np.gradient(y, ds), int(1.5 / ds))
    stroke_t = np.unwrap(np.arctan2(dy, dx))
    if lag > 0:
        share = 1.0 - np.exp(-ds / max(float(lag), 1e-3))
        stroke_t = stroke_t.tolist()
        at_ = stroke_t[min(len(stroke_t) - 1, int(2.0 / ds))]
        behind_stroke = []
        for f_ in stroke_t:
            at_ += (f_ - at_) * share
            behind_stroke.append(at_)
        stroke_t = np.array(behind_stroke)
    return np.interp(s, ss, stroke_t)


def points_journal(points, scale=1.0, lag=0.0):
    """К2, поле журнала "points": [[x, y, нажим, dt, наклон, азимут, поворот], …] -> точки ядра (x, y, нажим, dt_мс,
    наклон °, азимут рад, поворот ° ядра) — столько столбцов, сколько дано (без dt — четыре), путь — ломаная по самим
    точкам (`кисть.ломаная`: отрезки набиты точками через полпикселя, нажим и углы между точками руки по прямой).
    Координаты и dt — журнала (× масштаб: скорость руки в ширинах кисти от масштаба не зависит); dt нет или null —
    1 мс на px пути (скорость тела у `путь_с_нажимом`). Поворот — градусы на холсте от оси x, как "angle": направление
    кисти, её широкая сторона встаёт поперёк него. Азимут — градусы от направления хода, как "azimuth_along": 0 — пряди
    тянутся назад по ходу, как без столбца (у одной точки хода нет — от поворота); отставание — px пути, на которых
    пряди плоской кисти доворачиваются за изломом хода: `кисть.отставание · ширина`, у круглой — 0 (так зовёт повтор).
    Ни входа, ни схода, ни сплайна. Кривое поле — ValueError."""
    try:
        p_ = np.array(points, dtype=np.float64)
    except (TypeError, ValueError):
        p_ = None
    if p_ is not None and p_.shape == (1, 2):  # З-10: тычок одной точкой [x, y] — как `[(x, y)]` в Python: нажим строит ядро
        return p_ * scale
    if p_ is None or p_.ndim != 2 or not 3 <= p_.shape[1] <= 7 or len(p_) < 1:
        raise ValueError('points: должен быть списком точек [x, y, нажим, dt, наклон, азимут, поворот], '
                         'столбцов поровну, от трёх до семи (тычок — одна точка, можно [[x, y]])')
    if p_.shape[1] == 3:
        p_ = np.column_stack([p_, np.full(len(p_), np.nan)])
    no_dt = np.isnan(p_[:, 3])
    p_[no_dt, 3] = 0.0
    if not np.isfinite(p_).all():
        raise ValueError('points: нечисло (null можно только в dt)')
    if (p_[:, 2] < 0).any() or (p_[:, 2] > 1).any():
        raise ValueError('points: нажим вне 0–1')
    if (p_[:, 3] < 0).any():
        raise ValueError('points: dt меньше 0')
    if p_.shape[1] >= 5 and ((p_[:, 4] < 0).any() or (p_[:, 4] > 85).any()):
        raise ValueError('points: наклон вне 0–85')
    p_[:, :2] *= scale
    p_[:, 3] *= scale
    steps = np.concatenate([[0.0], np.hypot(*np.diff(p_[:, :2], axis=0).T)])
    p_[no_dt, 3] = steps[no_dt]
    if p_.shape[1] >= 6:
        p_[:, 5] = np.radians(p_[:, 5])
    p_ = polyline(p_)
    if p_.shape[1] >= 6:                      # азимут — от хода в этой точке ломаной
        if (steps > 1e-6).any():
            p_[:, 5] += _stroke_t_polyline(p_[:, :2], lag)
        elif p_.shape[1] >= 7:
            p_[:, 5] += np.radians(p_[:, 6])
    if p_.shape[1] >= 7:
        p_[:, 6] += 90.0
    return p_


def _mm_replay(px_on_mm, scale):
    """Д-8: px на мм холста повтора. Журнал без "px_per_mm" писан на родном холсте физики (8 px/мм): в другом масштабе
    холст получает 8 · масштаб, чтобы числа физики шли за ним (`мм.py`); в масштабе 1 — как в журнале."""
    if px_on_mm is None:
        from .mm import NATIVE
        return None if scale == 1.0 else NATIVE * float(scale)
    return float(px_on_mm) * scale


def _case_brushes(z_):
    """Д-1: строка живой краски кисти — {"load_brush": имя, цвет, "amount", "layout"}, {"wipe": имя}, {"rinse": имя} —
    её ключ; иначе None (у мазка "wipe": true — поле, а не строка)."""
    if 'ctrl' in z_ or 'points' in z_ or 'core' in z_ or 'brush' in z_:
        return None
    return next((p_ for p_ in ('load_brush', 'wipe', 'rinse') if isinstance(z_.get(p_), str)), None)


def _load_journal(z_, case, number, brushes, mixes=None):
    """Д-1: строка живой краски — тем же вызовом кисти, каким её писали: `набрать(цвет, количество)`, `вытереть()`, `промыть()`."""
    k_ = brushes.get(z_[case])
    if k_ is None:
        raise ValueError(f'журнал, строка {number}: кисть {z_[case]} не определена (нет строки {{"brush": "{z_[case]}", "def": …}} выше)')
    if case == 'wipe':
        k_.wipe()
    elif case == 'rinse':
        k_.wash()
    else:
        from .palette import color_from_lines
        try:
            k_.pick(color_from_lines(z_, mixes or {}, _color(z_)), z_.get('amount'), z_.get('layout', 'bands'))
        except ValueError as e:
            raise ValueError(f'журнал, строка {number}: {e}') from None


def _brush_journal(z_, number, brushes, scale, mixes=None):
    """Строки кисти встроенного журнала (`кисть/журнал.py`): "def" — кисть всеми полями (новая или правленая: грязь и
    набранное у правленой остаются), "wipe", "dirt", "pick" / "pick_linear"."""
    name = z_['brush']
    if 'def' in z_:
        fields = dict(z_['def'])
        from .tool import Brush
        excess = set(fields) - set(Brush.__dataclass_fields__)
        if excess:
            raise ValueError(f'журнал, строка {number}: кисть {name}: ' + '; '.join(hint(l_, Brush.__dataclass_fields__) for l_ in sorted(excess)))
        if scale != 1.0 and fields.get('width_mm') is None:
            fields['width'] = float(fields['width']) * scale
        if scale != 1.0 and fields.get('step_mm') is None and 'step' in fields:      # Д-8: шаг ворса — px журнала, как ширина
            fields['step'] = float(fields['step']) * scale
        k_ = brushes.get(name)
        if k_ is None:
            brushes[name] = Brush.from_dict(fields)
        else:
            for field, v in fields.items():
                setattr(k_, field, v)
        return
    k_ = brushes.get(name)
    if k_ is None:
        raise ValueError(f'журнал, строка {number}: кисть {name} не определена (нет строки {{"brush": "{name}", "def": …}} выше)')
    if z_.get('wipe'):
        k_._left = None                   # прежняя строка {"brush", "wipe": true}: подобранного на кончиках нет (живую краску снимает строка {"wipe": имя})
    if 'dirt' in z_:
        k_._left = tuple(np.asarray(a, dtype=np.float64) for a in z_['dirt'])
    if 'pick_linear' in z_:
        from .tool import _Paints
        paints = [(np.asarray(c, dtype=np.float64), float(d_)) for c, d_ in z_['pick_linear']]
        if z_.get('pick_cover') is not None:
            paints = _Paints(paints)
            paints.turbidity = float(z_['pick_cover'])
        paints = s_metkoi_mediuma(paints, z_.get('pick_medium'))     # долг 3 Нт-5: медиум набора — как был набран
        k_._paint, k_._pick = (paints, z_.get('layout', 'bands')), None
        if z_.get('left') is not None:        # Д-1: живая краска как есть — сколько её в ворсе и на кончиках
            from .tool import Loaded
            k_._paint = Loaded(k_._paint, *z_['left'])
    elif 'pick' in z_:
        if z_['pick'] is None:
            k_._paint = k_._pick = None
        else:
            from .palette import color_from_lines
            k_.pick(color_from_lines(z_, mixes or {}, _color(z_, 'pick')), None, z_.get('layout', 'bands'))


def _color(z_, field='color'):
    """Цвет строки: "color" (или "pick") / "colors" и "paint" — вид одной краски, всех красок набора или списком по
    краске. "color": null — None (мазок набранной краской)."""
    pick = 'colors' in z_ or field == 'pick' and isinstance(z_[field], list) and len(z_[field]) > 0 and isinstance(z_[field][0], list)
    color = z_['colors'] if 'colors' in z_ else z_.get(field, (0, 0, 0))
    if color is None or 'paint' not in z_:
        return color
    if not pick:
        return Paint(color, z_['paint'])
    vidy = z_['paint'] if isinstance(z_['paint'], list) else [z_['paint']] * len(color)
    if len(vidy) != len(color):
        raise ValueError('"paint" списком — по виду на каждую краску "colors"')
    return [(Paint(eh[:3] if len(eh) != 2 else eh[0], in_), eh[3] if len(eh) == 4 else eh[1] if len(eh) == 2 else 1.0)
            for eh, in_ in zip(color, vidy)]


def _check_fields(z_, number, strict, said):
    """Е-7: незнакомое поле — ошибка с ближайшим именем (у старого журнала — предупреждение раз на поле)."""
    if any(k_ in z_ for k_ in FREE):
        return
    if 'canvas' in z_:
        known = FIELDS_CANVAS
    elif 'palette' in z_:
        known = FIELDS_PALETTE
    elif 'brush' in z_ and isinstance(z_['brush'], str) and not ('core' in z_ or 'ctrl' in z_ or 'points' in z_):
        known = FIELDS_BRUSHES
    elif _case_brushes(z_) is not None:
        known = FIELDS_LOAD
    elif 'ctrl' in z_ or 'points' in z_ or 'core' in z_:
        known = FIELDS_STROKE
    elif 'dry' in z_ or 'set' in z_ or 'wet' in z_:
        known = FIELDS_DRYING
    elif 'layer_drop' in z_ or 'layer_order' in z_:
        known = FIELDS_LAYERS
    elif 'tape' in z_ or 'untape' in z_:
        known = FIELDS_BANDS
    else:
        known = set()
    excess = [k_ for k_ in z_ if k_ not in known]
    if not excess:
        return
    if not known:
        raise ValueError(f'журнал, строка {number}: не понять, что за строка (поля {sorted(z_)}): мазку нужны "ctrl", "points" '
                         'или "core"; сушке — "dry", "set" или "wet"; пометке — "mark"; заметке — "note"')
    all_items = FIELDS_CANVAS | FIELDS_STROKE | FIELDS_BRUSHES | FIELDS_LAYERS | FIELDS_BANDS | FIELDS_PALETTE | FIELDS_LOAD | set(FREE)
    text = '; '.join(hint(l_, known if hint(l_, known) != f'нет поля {l_}' else all_items) for l_ in excess)
    if strict:
        raise ValueError(f'журнал, строка {number}: {text}')
    for l_ in excess:
        if l_ not in said:
            said.add(l_)
            warnings.warn(f'журнал, строка {number}: {hint(l_, known)} — журнал без "physics", поле пропущено', stacklevel=4)


def _seed_lines(z_, number, seed, tree, h_, txt):
    """Сид мазка строки: "seed"; без него — у журнала с "seeds": "tree" (А-9) из сида листа, этапа, объекта и точек
    строки ("ctrl" / "points" / "core" как записаны), как `Холст.сид_мазка`; у прежнего журнала — от номера строки."""
    if 'seed' in z_:
        return int(z_['seed'])
    if not tree:
        return seed * 1_000_003 + number
    wet_rows = z_.get('core', z_.get('points', z_.get('ctrl')))
    return h_.seed_stroke(np.asarray(wet_rows, dtype=np.float64), z_.get('stage', txt['stage']), z_.get('object', txt['object']),
                       take=True)


def select(journal_rows, stage=None, subject=None):
    """А-6: строки журнала, у которых "stage" и "object" — эти (None — любое; сравнение строкой, этап 4 и "4" — одно).
    У строки без своих полей они — от последней пометки {"mark": …} выше. Ответ — список (номер строки, запись) мазков,
    снятий, пометок и заметок."""
    response, txt = [], {'stage': None, 'object': None}
    for number, line in enumerate(journal_rows, 1):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        z_ = json.loads(line)
        if 'mark' in z_:
            txt = {p_: z_.get(p_, txt[p_]) for p_ in txt}
        if not any(k_ in z_ for k_ in ('ctrl', 'points', 'core', 'mark', 'note')):
            continue
        eh, resp_ = z_.get('stage', txt['stage']), z_.get('object', txt['object'])
        if (stage is None or str(eh) == str(stage)) and (subject is None or str(resp_) == str(subject)):
            response.append((number, z_))
    return response


def save_state(path, state):
    """К3: состояние повтора (словарь от `повторить(…, состояние=)`) в .npz — холст и всё, от чего зависит следующий
    мазок: каждая кисть кэша (и чистая) со своей шириной и грязью, масштаб, сид, пресет, номер последней положенной
    строки. Ширина кисти — та, с которой её завела первая строка журнала (точно, а не ключ кэша: ключ округлён до
    сотых, и две строки с размерами 19,191 и 19,199 пишут одной кистью — шириной первой). Кисти — по порядку ключей:
    журнал целиком и журнал в два захода дают один файл."""
    brushes, arrays = [], {}
    def poryadok(kk):
        return ('' if kk[0][0] is None else '!' + str(kk[0][0]),) + tuple(kk[0][1:])
    for key, k_ in sorted(state['cache'].items(), key=poryadok):
        j = len(brushes)
        if k_._left is not None:
            arrays[f'k{j}'], arrays[f'd{j}'] = (np.asarray(a, dtype=np.float64) for a in k_._left)
        brushes.append({'preset': key[0], 'size': key[1], 'tone': key[2] if len(key) > 2 else None,
                      'width': float(k_.width), 'dirty': k_._left is not None,
                      'picked': getattr(k_, '_picked', None), 'balance': getattr(k_, '_balance', None)})
    named = []                                 # кисти встроенного журнала: всеми полями, с грязью и набранной краской
    for name, k_ in sorted(state.get('brushes', {}).items()):
        j = len(named)
        if k_._left is not None:
            arrays[f'nk{j}'], arrays[f'nd{j}'] = (np.asarray(a, dtype=np.float64) for a in k_._left)
        paint = None
        if k_._paint is not None:
            kr, layout = k_._paint
            paint = {'paints': [[np.asarray(c, np.float64).tolist(), float(d_)] for c, d_ in kr],
                      'turbidity': getattr(kr, 'turbidity', None), 'layout': layout}
            label = _mark_medium(kr).get('pick_medium')    # долг 3 Нт-5: медиум набора — с краской кисти
            if label is not None:
                paint['medium'] = label
            if hasattr(k_._paint, 'supply'):       # Д-1: живая краска — сколько её в ворсе и на кончиках
                paint['remaining'] = [k_._paint.supply.tolist(), k_._paint.drop.tolist()]
        named.append({'name': name, 'fields': asdict(k_), 'dirty': k_._left is not None, 'paint': paint,
                        'picked': getattr(k_, '_picked', None), 'balance': getattr(k_, '_balance', None)})
    meta = {'scale': float(state['scale']), 'seed': int(state['seed']), 'preset': state['preset'],
            'line': int(state['line']), 'brushes': brushes}
    if named:
        meta['named'] = named
    state['canvas'].save(path, over=(meta, arrays))


def load_state(path):
    """К3: состояние повтора из файла `--save` — словарь для `повторить(…, состояние=)`: 'холст', 'кэш' (кисти той же
    ширины, что были, с их грязью), 'масштаб', 'сид', 'пресет', 'строка' (последняя положенная строка журнала)."""
    h_, meta, arrays = Canvas.load(path, over=True, hints=_HINTS)
    if meta is None or 'brushes' not in meta:
        raise ValueError(f'{path}: в файле только холст, состояния кистей и места в журнале нет '
                         '(записан до К3 или `Холст.сохранить`) — дорисовать с него нельзя')
    cache = {}
    for j, d_ in enumerate(meta['brushes']):
        if 'width' not in d_:
            raise ValueError(f'{path}: кисти записаны без точной ширины (файл прежней записи `--save`) — '
                             'дорисовка с него разойдётся с журналом целиком; пересобрать первый заход')
        k_ = _brush(d_['preset'], d_['width'], cache, d_['tone'], float(meta['scale']))
        if (len(cache), round(d_['width'], 2)) != (j + 1, d_['size']):
            raise ValueError(f'{path}: кисть {j} записана криво — ширина {d_["width"]} не под ключ {d_["size"]}')
        if d_['dirty']:
            k_._left = (arrays[f'k{j}'], arrays[f'd{j}'])
        if d_['picked'] is not None or d_['balance'] is not None:
            k_._picked, k_._balance = d_['picked'], d_['balance']
    from .tool import Brush, _Paints
    named = {}
    for j, d_ in enumerate(meta.get('named', [])):
        k_ = named[d_['name']] = Brush.from_dict(d_['fields'])
        if d_['dirty']:
            k_._left = (arrays[f'nk{j}'], arrays[f'nd{j}'])
        if d_['paint'] is not None:
            kr = [(np.asarray(c, dtype=np.float64), float(share)) for c, share in d_['paint']['paints']]
            if d_['paint']['turbidity'] is not None:
                kr = _Paints(kr)
                kr.turbidity = d_['paint']['turbidity']
            kr = s_metkoi_mediuma(kr, d_['paint'].get('medium'))
            k_._paint = (kr, d_['paint']['layout'])
            if d_['paint'].get('remaining') is not None:
                from .tool import Loaded
                k_._paint = Loaded(k_._paint, *d_['paint']['remaining'])
        if d_['picked'] is not None or d_['balance'] is not None:
            k_._picked, k_._balance = d_['picked'], d_['balance']
    return {'canvas': h_, 'cache': cache, 'brushes': named, 'scale': meta['scale'], 'seed': meta['seed'],
            'preset': meta['preset'], 'line': meta['line']}


def repeat(journal_rows, width=4800, height=3000, ground=(150, 141, 126), scale=1.0, preset=None,
              seed=0, print_=None, state=None, start_val=1, selection=None, tochka=None, cores=None):
    """Положить мазки журнала на новый холст. строки — итератор строк JSONL. Ответ: (холст, число мазков).
    состояние (К3) — словарь: после повтора в нём всё для `сохранить_состояние`; если в нём уже есть 'холст' и 'кэш'
    (`загрузить_состояние`) — мазки идут поверх этого холста этими кистями, а не с чистого листа (масштаб, сид и
    пресет — те, что в вызове: при дорисовке их дают прежними). начало — с какой строки журнала класть (счёт с 1):
    строки до неё пропускаются не глядя, номера строк и сиды мазков — как в журнале целиком. отбор (А-6) — (этап, объект):
    класть только мазки и снятия с этими "stage" и "object" (None — любое; без своих полей — от пометки выше), остальные
    строки (холст, кисти, сушка) — все. Мазок без следа — предупреждение с номером строки. точка (Е-5) — вызов
точка(положена, з, тек, n) перед каждой строкой, которую повтор исполняет: положена — последняя положенная строка
(состояние в `состояние` — после неё), з — строка, которая сейчас ляжет, тек — этап и объект до неё, n — мазков;
так `собрать` пишет контрольные точки. ядра (Е-1) — сколько процессов считают мазки: мазки, чьи прямоугольники не
пересекаются, идут разом, итог — бит в бит как на одном (`кисть/ядра.py`); None — `KIST_CORES` или ядра машины, не
больше 16; 1 — одно ядро."""
    from .cores import number_cores
    box = []                    # очередь мазков холста этого повтора: в конце и при ошибке её процессы останавливаются
    try:
        return _repeat(journal_rows, width, height, ground, scale, preset, seed, print_, state, start_val, selection, tochka,
                          number_cores(cores), box)
    except ValueError as e:      # ошибка мазка, считавшегося на ядрах, звучит позже его строки: номер строки — с ним
        if getattr(e, 'label', None) is not None and not str(e).startswith('журнал, строка'):
            raise ValueError(f'журнал, строка {e.label}: {e}') from None
        raise
    finally:
        for isp in box:
            isp._stop()
            isp.h_.__dict__.pop('_ready', None)
            isp.h_.__dict__.pop('_mark', None)
        h_ = (state or {}).get('canvas')
        if h_ is not None:                # К-3: рамки и пропуск — только на время повтора
            for field in ('_frames', '_past', '_mark'):
                h_.__dict__.pop(field, None)


def _repeat(journal_rows, width, height, ground, scale, preset, seed, print_, state, start_val, selection, tochka, cores, box):
    def ready(number, meas, words):       # предупреждения мазка — с номером строки, в порядке журнала
        for text, kind in words:
            empty = isinstance(kind, type) and issubclass(kind, Emptystroke)
            warnings.warn(f'журнал, строка {number}: {text}' if empty else text, Emptystroke if empty else kind, stacklevel=4)

    def border(layers=False):             # Е-1: до сушки, снятия, слоёв, точки и конца — все мазки досчитаны (холст делает это и сам)
        if h_ is not None:
            h_._border()

    if state is None:
        state = {}
    h_ = state.get('canvas')
    cache = state.setdefault('cache', {})
    brushes = state.setdefault('brushes', {})
    state['_compute'] = border
    laid = int(state.get('line', 0))
    frames, past, before = state.get('frames'), state.get('past') or (), state.get('before')   # К-3 (`задним.py`)
    strict, said = False, set()
    px_on_mm = grain = None
    seed_sheet, tree = 0, False      # А-9: "seed" и "seeds": "tree" заголовка
    txt = {'stage': None, 'object': None}
    scraper_previous = False           # Дл-2: журнал прежней физики — скребок прежним счётом (бит в бит)
    turnaround_previous = False          # Дл-2г: журнал физики до Дл-2г — точный разворот скребка прежним счётом (бит в бит)
    stylus_previous = False           # Дл-2д: журнал физики до Дл-2д — точный разворот черенка прежним счётом (бит в бит)
    n = 0
    for number, line in enumerate(journal_rows, 1):
        if number < start_val:
            if '"physics"' in line or '"mark"' in line:
                z_ = json.loads(line)
                strict = strict or 'physics' in z_ and 'canvas' in z_
                if 'canvas' in z_:
                    tree = z_.get('seeds') == 'tree'
                    scraper_previous = previous_scraper(z_.get('physics'))
                    turnaround_previous = previous_turnaround(z_.get('physics'))
                    stylus_previous = previous_stylus(z_.get('physics'))
                if 'mark' in z_:
                    txt = {p_: z_.get(p_, txt[p_]) for p_ in txt}
            continue
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        try:
            z_ = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f'журнал, строка {number}: не JSON ({e})') from None
        if tochka is not None and h_ is not None:
            state.update(canvas=h_, scale=scale, seed=seed, preset=preset, line=laid)
            tochka(laid, z_, txt, n)                           # точку пишет после `состояние['_досчитать']()`
        laid = number
        if 'canvas' in z_ and 'physics' in z_:
            strict = True
        _check_fields(z_, number, strict, said)
        if 'mark' in z_:
            txt = {p_: z_.get(p_, txt[p_]) for p_ in txt}
        if any(k_ in z_ for k_ in FREE):
            continue
        if 'canvas' in z_ and h_ is None:
            width, height = z_['canvas']
            ground = z_.get('ground', ground)
            px_on_mm, grain = z_.get('px_per_mm'), z_.get('grain')
            seed_sheet, tree = int(z_.get('seed', 0)), z_.get('seeds') == 'tree'
            if z_.get('seeds') not in (None, 'tree'):
                raise ValueError(f'журнал, строка {number}: "seeds" — только "tree" (сид строки из листа, этапа, объекта и точек)')
            if z_.get('physics') not in (None, PHYSICS):
                warnings.warn(difference_physics(z_['physics']), stacklevel=2)
            scraper_previous = previous_scraper(z_.get('physics'))
            turnaround_previous = previous_turnaround(z_.get('physics'))
            stylus_previous = previous_stylus(z_.get('physics'))
            continue
        if h_ is None:
            h_ = Canvas(int(width * scale), int(height * scale), ground,
                      px_on_mm=_mm_replay(px_on_mm, scale), grain=grain, seed=seed_sheet, cores=cores, hints=_HINTS)
        if not tree:                       # прежний журнал: сиды от номера строки, счёта повторов нет (и `.npz` прежний)
            h_._replays = None
        if selection is not None and any(k_ in z_ for k_ in ('ctrl', 'points', 'core')):
            eh, resp_ = z_.get('stage', txt['stage']), z_.get('object', txt['object'])
            if (selection[0] is not None and str(eh) != str(selection[0])) or (selection[1] is not None and str(resp_) != str(selection[1])):
                continue
        if 'tape' in z_ or 'untape' in z_:                          # Н-3: скотч — лента ложится, лента снята
            border(layers=True)
            try:
                if 'tape' in z_:
                    from .tape import mask_from_lines, v_razmer
                    if 'mask' not in z_ or 'shape' not in z_:
                        raise ValueError('у ленты нужны "mask" и "shape"')
                    mask = v_razmer(mask_from_lines(z_['mask'], z_['shape']), h_.height, h_.width)
                    h_.tape(mask, layer=z_.get('layer'), name=z_['tape'], height_mm=z_.get('height'))
                else:
                    h_.remove_tape(z_['untape'])
            except (KeyError, ValueError) as e:
                raise ValueError(f'журнал, строка {number}: {e}') from None
            continue
        if 'layer_drop' in z_ or 'layer_order' in z_:                # 1в: слой убран, порядок слоёв — `Холст.убрать_слой`, `порядок_слоёв`
            if 'layer_drop' in z_ and 'layer_order' in z_:
                raise ValueError(f'журнал, строка {number}: "layer_drop" и "layer_order" — разными строками')
            border(layers=True)
            try:
                if selection is not None:                            # долг Рм-2: мазки слоя отобраны мимо — слоя нет, убирать нечего,
                    if 'layer_drop' in z_ and str(z_['layer_drop']) not in h_._layers:         # порядок — у тех, что есть
                        continue
                    if 'layer_order' in z_:
                        exists = [str(and_) for and_ in z_['layer_order'] if str(and_) in h_._layers]
                        h_.poryadok_sloev(exists + [and_ for and_ in h_._layers if and_ not in exists])
                        continue
                if 'layer_drop' in z_:
                    h_.remove_layer(z_['layer_drop'])
                else:
                    h_.poryadok_sloev(z_['layer_order'])
            except (KeyError, ValueError) as e:
                raise ValueError(f'журнал, строка {number}: {e}') from None
            continue
        if 'palette' in z_:                                      # М-1: замес палитры — завести или поправить
            try:
                h_.palette.add(z_['palette'], _color(z_))
            except ValueError as e:
                raise ValueError(f'журнал, строка {number}: {e}') from None
            continue
        if _case_brushes(z_) is not None:                           # Д-1: живая краска кисти
            _load_journal(z_, _case_brushes(z_), number, brushes, h_.__dict__.get('_mixes'))
            continue
        if isinstance(z_.get('brush'), str) and not any(p_ in z_ for p_ in ('ctrl', 'points', 'core')):
            try:                                                 # А-1: кисть встроенного журнала
                _brush_journal(z_, number, brushes, scale, h_.__dict__.get('_mixes'))
            except KeyError as e:
                raise ValueError(f'журнал, строка {number}: {e}') from None
            continue
        wet_rows = 'points' in z_                                   # К2: сырые точки пути вместо "ctrl"
        yadro = 'core' in z_
        if 'ctrl' not in z_ and not wet_rows and not yadro:
            region = z_.get('area')
            if region is not None and scale != 1.0:          # 11ж: прямоугольник — в координатах журнала
                region = [float(v) * scale for v in region]
            border()
            if 'dry' in z_:
                h_.dry(float(z_['dry']), layer=z_.get('layer'), region=region)
            if 'set' in z_:
                h_.grab(float(z_['set']), layer=z_.get('layer'), region=region)
            if 'wet' in z_:                                      # М-3: размочить
                h_.soften(float(z_['wet']), layer=z_.get('layer'), region=region)
            continue
        if 'dry' in z_ or 'set' in z_:
            border()
        if 'dry' in z_:
            h_.dry(float(z_['dry']))
        if 'set' in z_:
            h_.grab(float(z_['set']))
        size = float(z_.get('size', 12.0)) * scale
        if yadro:                                                # А-1: точки ядра как легли в Python, без пересчёта пути
            excess = [field for field in NE_S_YADROM if field in z_]
            if excess:
                raise ValueError(f'журнал, строка {number}: при "core" нет полей ' + ', '.join(f'"{p_}"' for p_ in excess)
                                 + ' — "core" — точки ядра, путь и нажим в них')
            points = np.array(z_['core'], dtype=np.float64)
            if points.ndim != 2 or not 2 <= points.shape[1] <= 7 or len(points) < 1:
                raise ValueError(f'журнал, строка {number}: "core" — список точек [x, y, нажим, dt, наклон, азимут, поворот], от двух столбцов')
            if scale != 1.0:
                points[:, :2] *= scale
                if points.shape[1] >= 4:
                    points[:, 3] *= scale
            seed_stroke = _seed_lines(z_, number, seed, tree, h_, txt)
            pieces = None
        else:
            size = float(z_.get('size', 12.0)) * scale
            if wet_rows:
                excess = [field for field in NE_S_TOCHKAMI if field in z_]
                if excess:
                    raise ValueError(f'журнал, строка {number}: при "points" нет полей ' + ', '.join(f'"{p_}"' for p_ in excess)
                                     + ' — путь, нажим и поворот заданы точками')
                try:
                    if 'tool' in z_:                  # К8.4: тряпка и скребок за ходом не доворачиваются
                        ctrl = points_journal(z_['points'], scale, 0.0)
                    else:
                        k_ = _brush(z_.get('preset', preset), size, cache, z_.get('brush_tone'), scale)
                        ctrl = points_journal(z_['points'], scale, 0.0 if k_.shape == 'round_' else k_.lag * size)
                except ValueError as e:
                    raise ValueError(f'журнал, строка {number}: {e}') from None
            else:
                ctrl = np.asarray(z_['ctrl'], dtype=np.float64) * scale
                if ctrl.ndim != 2 or ctrl.shape[1] < 2:
                    raise ValueError(f'журнал, строка {number}: ctrl должен быть списком точек [x, y]')
            seed_stroke = _seed_lines(z_, number, seed, tree, h_, txt)
            if 'path_rng' in z_:              # А-3: генератор пути из Python — в том же состоянии
                rng = generator_hoda(z_['path_rng'])
            else:
                rng = np.random.default_rng([int(z_.get('path_seed', seed_stroke)), 7])
            pressure = float(z_.get('pressure', 0.85))
            entry = None if z_.get('entry') is None else float(z_['entry']) * scale      # 11ж: длина входа, px журнала
            on_spot = len(ctrl) == 1 or not (np.hypot(*np.diff(ctrl[:, :2], axis=0).T) > 1e-6).any()
            if wet_rows:
                points = ctrl
            elif on_spot and (z_.get('angle') is not None or 'end' in z_):
                # 11ж: тычок из одной точки — касание на месте; "angle" — направление кисти, градусы от оси x (y вниз);
                # "end" у тычка не действует (жест на нулевом пути давал нажим 0 и следа не было)
                points = jab(ctrl[0, 0], ctrl[0, 1], pressure, z_.get('angle'))     # З-10: тот же, что `тычок` в Python
            elif 'end' in z_:
                points = gesture(ctrl, size, z_['end'], rng, pressure=pressure, entry=entry)
            else:
                points = path_with_pressure(ctrl, size, rng, pressure=pressure, entry=entry)
            if not on_spot and any(z_.get(field) is not None for field in FIELDS_ANGLES):     # К1: кисть в руке по ходу
                try:
                    hand = points
                    points = angles_along(points, z_.get('rotation_along'), z_.get('tilt_along'), z_.get('azimuth_along'))
                    if wet_rows:                        # К2: поле по ходу заменяет свой столбец точек, остальные — как дала рука
                        for column, field in ((4, 'tilt_along'), (5, 'azimuth_along'), (6, 'rotation_along')):
                            if z_.get(field) is None and hand.shape[1] > column:
                                points[:, column] = hand[:, column]
                except ValueError as e:
                    raise ValueError(f'журнал, строка {number}: {e}') from None
            pieces = None
            if z_.get('pressure_along') is not None:                              # 11д: нажим по ходу
                try:
                    points = pressure_along(points, z_['pressure_along'])
                    pieces = sections_touches(points, z_['pressure_along'])          # 11ж: множитель 0 — кисть над холстом
                except ValueError as e:
                    raise ValueError(f'журнал, строка {number}: {e}') from None
        if 'tool' in z_:                      # К8.4: снятие сырой краски — тряпка или скребок, краски не кладёт
            if 'brush' in z_:
                raise ValueError(f'журнал, строка {number}: у снятия ("tool") кисти нет — "brush" убрать')
            border()
            try:
                if z_['tool'] == 'knife':               # М-3: `прижать` — срез ходом ножа; глубина — мм, с масштабом не меняется
                    h_.press(points, width=size, layer=z_.get('layer'), depth=z_.get('depth'))
                else:
                    h_._scraper_previous = scraper_previous
                    h_._scraper_turnaround_previous = turnaround_previous
                    h_._stylus_turnaround_previous = stylus_previous
                    h_.remove(points, z_['tool'], size, seed_stroke, z_.get('layer'))
            except ValueError as e:
                raise ValueError(f'журнал, строка {number}: {e}') from None
            n += 1
            continue
        if isinstance(z_.get('brush'), str):  # А-1: кисть встроенного журнала — по имени
            if z_['brush'] not in brushes:
                raise ValueError(f'журнал, строка {number}: кисть {z_["brush"]} не определена (нет строки {{"brush": "{z_["brush"]}", "def": …}} выше)')
            if 'preset' in z_ or 'brush_tone' in z_:
                raise ValueError(f'журнал, строка {number}: при "brush" нет "preset" и "brush_tone" — кисть задана строкой "def"')
            brush = brushes[z_['brush']]
        else:
            brush = _brush(z_.get('preset', preset), size, cache, z_.get('brush_tone'), scale)
        if z_.get('wipe'):
            brush.wipe()
        try:
            color = _color(z_)              # вид краски: одна краска — она, набор — каждая или списком по краске
            if 'swatch' in z_:            # М-1: замес — цвет из строки палитры выше (правка замеса — его мазки новым цветом)
                from .palette import color_from_lines
                color = color_from_lines(z_, h_.__dict__.get('_mixes', {}), color)
        except (ValueError, KeyError) as e:
            raise ValueError(f'журнал, строка {number}: {e}') from None
        bands = None                        # п. 13: ширина полосы набора и длина куска краски в ней, px журнала
        if z_.get('stripe') is not None or z_.get('stripe_len') is not None:
            bands = tuple(None if z_.get(field) is None else float(z_[field]) * scale for field in ('stripe', 'stripe_len'))
            if any(v is not None and v <= 0 for v in bands):
                raise ValueError(f'журнал, строка {number}: "stripe" и "stripe_len" — больше нуля')
        ridges = z_.get('ridges')            # п. 13, часть 2: кисть с краской лёгкой рукой идёт по гребням лежащей краски, 0–1
        if ridges is not None and not 0.0 <= float(ridges) <= 1.0:
            raise ValueError(f'журнал, строка {number}: "ridges" — от 0 до 1')
        even_const = z_.get('level')              # п. 15: текучая кроющая краска — борозды своих волосков за ворсом смыкаются, 0–1; К4: с лежащим рядом сырым текучим ходом своего слоя ход смыкается швом целиком, щели на стыке нет
        if even_const is not None and not 0.0 <= float(even_const) <= 1.0:
            raise ValueError(f'журнал, строка {number}: "level" — от 0 до 1')
        supply = z_.get('reserve')            # п. 17: сухой срыв — на сколько ширин кисти хватает краски
        if supply is not None and not float(supply) > 0.0:
            raise ValueError(f'журнал, строка {number}: "reserve" — больше нуля')
        fibres = z_.get('fibers')           # К6: полупустая кисть ("load": "сухая") с расчёсанным ворсом — тело плотное, край волокнами, 0–1
        if fibres is not None and not 0.0 <= float(fibres) <= 1.0:
            raise ValueError(f'журнал, строка {number}: "fibers" — от 0 до 1')
        if fibres and ((brush.load if z_.get('load') is None else z_['load']) != 'dry' or brush.shape == 'palette_knife'):
            raise ValueError(f'журнал, строка {number}: "fibers" — только с "load": "сухая" (полупустая кисть, не мастихин)')
        thinner = z_.get('medium')       # Г-1: краска с разбавителем — тоньше, прозрачнее, течёт, 0–1
        if thinner is not None:
            from .paint import check_thinner
            try:
                thinner = check_thinner(thinner, brush.load if z_.get('load') is None else z_['load'])
            except ValueError as e:
                raise ValueError(f'журнал, строка {number}: {e}') from None
        recoil = z_.get('load_along')        # К5: мягкая кисть по ходу отдаёт плёнку тоньше
        if recoil is not None:
            try:
                recoil_along(recoil, brush)
            except ValueError as e:
                raise ValueError(f'журнал, строка {number}: {e}') from None
            if pieces is not None:
                raise ValueError(f'журнал, строка {number}: "load_along" вместе с отрывом кисти ("pressure_along" с множителем 0) — разбить на строки')
        how = dict(stage=z_.get('stage', txt['stage']), subject=z_.get('object', txt['object']),
                   layer=str(z_.get('layer', 'base')), opacity=float(z_.get('opacity', 1.0)),
                   layout=z_.get('layout', 'bands'), load=z_.get('load'), mix_below=bool(z_.get('mix_below', False)),
                        touch=z_.get('touch'), bands=bands, along_ridges=float(ridges) if ridges else None,
                        even_const=float(even_const) if even_const else None, supply=None if supply is None else float(supply), load_along=recoil, fibres=float(fibres) if fibres else None,
                   pressure_hand=bool(z_['hand']) if 'hand' in z_ else z_.get('pressure_along') is not None, thinner=thinner)
        if not box:                                             # Е-1: холст повтора считает на стольких ядрах, сколько дано повтору
            ya = h_.__dict__.get('_cores')
            if ya is not None and ya.cores != cores:
                ya.close()
                h_._cores = None
            if h_.__dict__.get('_cores') is None:
                h_._core_count = cores
            if h_._queue() is not None:
                box.append(h_._queue())
                h_._ready = ready
        if scale < 1.0:                                        # М-7: черновик — мягкая и узкая держат px
            what = mm_.holds_px(brush, how['load'], h_.px_on_mm)
            what = 'soft' if 'soft' in what else 'narrow_band' if 'narrow_band' in what else None     # мягкая узкая — мягкой
            if what:
                _BELOW[what] = _BELOW.get(what, 0) + 1
        if frames is not None:                                    # К-3: рамки мазков строки — повтору; мимо — учесть, не класть
            h_._frames, h_._mark = frames, number
            h_._past = number in past
            if before is not None and not h_._past:
                before(number, h_, brush, how['layer'])
        for k, piece in enumerate([points] if pieces is None else pieces):
            measure, h_.measure = getattr(h_, 'measure', True), False    # 3г: ответ мазка повтору не нужен — без замера следа
            try:
                if box:                                         # Е-1: мазок — в очередь на ядра
                    h_._mark = number
                    try:
                        h_.stroke(piece, color, brush, seed=seed_stroke + k, **how)
                    except ValueError as e:
                        raise ValueError(f'журнал, строка {getattr(e, "label", number)}: {e}') from None if hasattr(e, 'label') else e
                    continue
                with warnings.catch_warnings(record=True) as pustye:
                    warnings.simplefilter('always', Emptystroke)
                    h_.stroke(piece, color, brush, seed=seed_stroke + k, **how)
            finally:
                h_.measure = measure
            for w in pustye:
                warnings.warn(f'журнал, строка {number}: {w.message}' if issubclass(w.category, Emptystroke) else w.message,
                              w.category if not issubclass(w.category, Emptystroke) else Emptystroke, stacklevel=3)
        n += 1
        if print_ and n % 1000 == 0:
            print_(f'{n} мазков')
    if h_ is None:
        h_ = Canvas(int(width * scale), int(height * scale), ground,
                  px_on_mm=_mm_replay(px_on_mm, scale), grain=grain, seed=seed_sheet, cores=cores, hints=_HINTS)
        if not tree:
            h_._replays = None
    if box:
        box[0].close()
    h_.__dict__.pop('_past', None)
    state.pop('_compute', None)
    h_._stage, h_._subject = txt['stage'], txt['object']        # как у холста, писавшего журнал: от последней пометки
    state.update(canvas=h_, scale=scale, seed=seed, preset=preset, line=laid)
    return h_, n


def _hashes_str(journal_rows):
    """Е-5, А-8: хеш начала журнала по каждую строку: ответ[k] — sha256 строк 1…k (ответ[0] — пустого начала). Строка
    берётся как записана, без конца строки: правка любой буквы в строке k меняет ответ[k], ответ[k+1], …, а не раньше."""
    h, response = hashlib.sha256(), [hashlib.sha256().hexdigest()]
    for line in journal_rows:
        h.update(line.rstrip('\r\n').encode('utf-8'))
        h.update(b'\n')
        response.append(h.copy().hexdigest())
    return response


_KIND_POINTS = re.compile(r'^line_(\d{7})\.json$')
_KIND_PARTS = re.compile(r'^line_\d{7}\.(?:npz|json)?\.?part(\d*)')   # недописанная запись: `строка_N.частьPID…`
_KIND_NPZ = re.compile(r'^line_(\d{7})\.npz$')
PREDEL_TOCHEK_GB = 2.0         # 1г: умолчание предела папки точек — Л4 (6 этапов по ~200 МБ) держится весь
LADDER = 12                  # 1г: промежуточных точек (не последних в этапе) — не больше, и без предела


def points_folders(folder):
    """Е-5: контрольные точки в папке — список (строка, путь .npz, словарь .json), по строке. Точка — пара
    `строка_NNNNNNN.npz` (состояние `сохранить_состояние` после строки N) и `.json` рядом (хеш начала журнала,
    параметры повтора); `.json` пишется последним, без него `.npz` не точка (запись оборвалась)."""
    response = []
    if not os.path.isdir(folder):
        return response
    for name in sorted(os.listdir(folder)):
        m_ = _KIND_POINTS.match(name)
        if not m_:
            continue
        path = os.path.join(folder, name)
        try:
            with open(path, encoding='utf-8') as f:
                d_ = json.load(f)
        except (OSError, ValueError):
            continue
        npz = path[:-5] + '.npz'
        if os.path.exists(npz):
            response.append((int(m_.group(1)), npz, d_))
    return response


def _write_point(folder, line, state, hash_, parameters, why):
    os.makedirs(folder, exist_ok=True)
    name = os.path.join(folder, f'line_{line:07d}')
    part = f'{name}.part{os.getpid()}'     # у каждого процесса своя: два повтора в одну папку не мешают друг другу
    save_state(part + '.npz', state)
    os.replace(part + '.npz', name + '.npz')
    with open(part + '.json', 'w', encoding='utf-8') as f:
        json.dump({'line': line, 'hash_': hash_, 'parameters': parameters, 'why': why}, f, ensure_ascii=False)
    os.replace(part + '.json', name + '.json')


def _size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def _remove(path_frac):
    for path in path_frac:            # `.json` первым: без него `.npz` уже не точка, даже если удаление оборвётся
        try:
            os.remove(path)
        except FileNotFoundError:        # убрал другой повтор той же папки
            pass


def _live(pid):
    if not pid or int(pid) == os.getpid():
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _gb(byte):
    return f'{byte / 1e9:.2f} ГБ' if byte >= 1e9 else f'{byte / 1e6:.1f} МБ'


def _min(with_):
    with_ = int(round(with_))
    return f'{with_ // 60}:{with_ % 60:02d}'


def _sections(journal_rows):
    """1г: номер участка журнала после каждой строки — сколько раз до неё (включительно) сменился этап пометкой, как
    этап считает `повторить` (`тек`): ответ[k] — участок после строки k, ответ[0] = 0."""
    response, stage, section = [0], None, 0
    for line in journal_rows:
        if '"mark"' in line:
            try:
                z_ = json.loads(line)
            except ValueError:
                z_ = {}
            if isinstance(z_, dict) and 'mark' in z_ and str(z_.get('stage', stage)) != str(stage):
                stage, section = z_.get('stage', stage), section + 1
        response.append(section)
    return response


def assemble(journal_rows, folder, width=4800, height=3000, ground=(150, 141, 126), scale=1.0, preset=None, seed=0,
            selection=None, continue_=False, every=None, kazhdye_s=300.0, print_=None, raz_v_s=30.0,
            limit=PREDEL_TOCHEK_GB, cores=None):
    """Е-5, А-8: повтор с контрольными точками в папке. Точка — состояние повтора после строки (как `--save`) и хеш
    журнала по эту строку; пишется перед каждым новым этапом (строка с другим "stage", обычно пометка 1а), каждые
    `каждые` мазков (None — нет), каждые `каждые_с` секунд счёта (None — нет) и после последней строки.
    продолжить=True — начать с ближайшей точки, начало журнала по которую не менялось: после обрыва — с последней,
    после правки строки — с последней точки до неё (правка в этапе 5 не пересчитывает этапы 1–4); итог тот же бит в бит,
    что повтор с начала. Параметры повтора (масштаб, сид, пресет, холст, отбор, версия физики) входят в точку: с другими
    точка не берётся.
    Что держится в папке (1г): точки этапов — последняя точка каждого этапа (это точка «перед этапом» следующего, у
    последнего этапа — самая свежая) — и промежуточные лесенкой: ближе к концу журнала гуще, дальше реже (зазор между
    соседними точками растёт с тем, как далеко он от конца), так что правка недавнего мазка внутри длинного этапа
    начинается с точки рядом с ней. Промежуточных — не больше `ЛЕСЕНКА` (12). Уходят точки, с которыми журнал
    разошёлся, и обрывки записи. предел — ГБ на папку (None — без предела, держит только `ЛЕСЕНКА`): перед записью
    (место под самую большую) и после неё, пока папка больше предела, уходит промежуточная точка, у которой зазор
    между её соседями меньше всего к их дали от конца; промежуточных нет — точка этапа, без которой соседние стоят
    ближе всего (последняя — только если она одна больше предела). О каждом удалении — строка в `печать` (нет — в
    stderr).
    печать — куда писать прогресс (строка, мазки, этап, прошло и осталось), раз в `раз_в_с` секунд, и о точках.
    Ответ — (холст, мазков положено в этот заход, состояние, с какой строки начат заход)."""
    journal_rows = list(journal_rows)
    hashes = _hashes_str(journal_rows)
    section = _sections(journal_rows)
    say = print_ or (lambda s: print(s, file=sys.stderr, flush=True))
    predel_b = None if limit is None else float(limit) * 1e9
    parameters = {'physics': PHYSICS, 'width': width, 'height': height, 'ground': [float(v) for v in ground],
                 'scale': float(scale), 'preset': preset, 'seed': int(seed),
                 'selection': None if selection is None else [None if v is None else str(v) for v in selection]}
    stroke_count = [0]                             # мазков в строках по k-ю: для оставшегося времени и разрежения точек
    for line in journal_rows:
        stroke_count.append(stroke_count[-1] + ('"ctrl"' in line or '"points"' in line or '"core"' in line))
    hold = {}                               # строка -> (путь .npz, почему, байт пары)
    if os.path.isdir(folder):
        for name in sorted(os.listdir(folder)):  # обрывки записи (убит на записи) и `.npz` без `.json` — не точки
            path = os.path.join(folder, name)
            m_ = _KIND_PARTS.match(name)
            if m_ and not _live(m_.group(1)):
                say(f'убрал обрывок записи точки {path} ({_gb(_size(path))})')
                _remove([path])
            m_ = _KIND_NPZ.match(name)
            if m_ and not os.path.exists(path[:-4] + '.json') and time.time() - os.path.getmtime(path) > 60:
                say(f'убрал {path}: без .json это не точка ({_gb(_size(path))})')
                _remove([path])
    for line, path, d_ in points_folders(folder):
        pair = [path[:-4] + '.json', path]
        if d_.get('parameters') == parameters and line < len(hashes) and d_.get('hash_') == hashes[line]:
            hold[line] = (path, d_.get('why', ''), sum(_size(p_) for p_ in pair))
        else:
            why = 'журнал до неё изменился' if d_.get('parameters') == parameters else 'другие параметры повтора'
            say(f'убрал точку {path} (строка {line}): {why}')
            _remove(pair)

    def remove_point(line, why):
        path, was, byte = hold.pop(line)
        say(f'убрал точку {path} (строка {line}, {was}, {_gb(byte)}): {why}')
        _remove([path[:-4] + '.json', path])

    def displace(why):
        """Убрать одну точку: сначала промежуточную, где лесенка гуще всего, точки этапов — когда промежуточных нет."""
        row = sorted(hold)
        poslednyaya_v = {}
        for with_ in row:
            poslednyaya_v[section[with_]] = with_
        support = set(poslednyaya_v.values())    # последняя в этапе: «перед этапом» следующего, у последнего — самая свежая
        end = stroke_count[row[-1]]
        price = []
        for i, with_ in enumerate(row):
            if with_ in support:
                continue
            until, she, after = stroke_count[row[i - 1]] if i else 0, stroke_count[with_], stroke_count[row[i + 1]]
            # без неё правка мазка между ней и следующей начнётся раньше на «она − до» мазков; правят чаще недавнее —
            # вес правки в d мазках от конца ~ 1 / (d + 1); цена — сколько мазков заново это стоит в среднем
            price.append(((she - until) * np.log((end - she + 1) / (end - after + 1)), with_, after - until, end - after))
        if price:
            _, with_, gap, distance = min(price)
            remove_point(with_, f'{why}; промежуточная: без неё соседние точки в {gap} мазках друг от друга, '
                            f'следующая — в {distance} мазках от последней')
            return
        if len(row) == 1:
            remove_point(row[0], why + ' (поднять --checkpoints-max)')
            return
        edges = [0] + row
        # без точки i соседние оставшиеся стоят на мазков[следующей] − мазков[прежней]: убрать ту, где это меньше
        price = [(stroke_count[edges[i + 2]] - stroke_count[edges[i]], row[i]) for i in range(len(row) - 1)]
        remove_point(min(price)[1], why + '; промежуточных не осталось — точка этапа')

    def tidy(over=0):
        """Лесенка промежуточных точек и предел папки; сверх — байт, которые вот-вот запишутся."""
        while len(hold) - len({section[with_] for with_ in hold}) > LADDER:
            displace(f'промежуточных точек больше {LADDER}')
        if predel_b is None:
            return
        while hold and sum(v[2] for v in hold.values()) + over > predel_b:
            if len(hold) == 1:
                displace(f'под новую точку места в пределе {_gb(predel_b)} нет' if over else
                          f'одна больше предела {_gb(predel_b)}')
                break
            displace(f'папка больше предела {_gb(predel_b)}')

    tidy()
    state, start_val = {}, 1
    if continue_ and hold:
        line = max(hold)
        path = hold[line][0]
        t = time.perf_counter()
        state = load_state(path)
        start_val = line + 1
        if print_:
            print_(f'продолжаю с точки {path} (строка {line}), загрузка {time.perf_counter() - t:.1f} с')
    elif print_ and continue_:
        print_(f'точек под этот журнал в {folder} нет — с начала')
    recorded = set()
    state['frames'] = {k: v for k, v in _read_frames(folder, hashes).items() if k < start_val}   # К-3: рамки мазков
    all_total, already = len(journal_rows), stroke_count[start_val - 1]
    t0 = last_t = progress_t = time.perf_counter()
    last_n = 0

    def put_point(laid, why):
        if laid in hold or laid in recorded:
            return
        t = time.perf_counter()
        tidy(max((v[2] for v in hold.values()), default=0))
        state.get('_compute', lambda: None)()              # Е-1: мазки, что ещё считаются на ядрах, — в холст
        _write_point(folder, laid, state, hashes[laid], parameters, why)
        path = os.path.join(folder, f'line_{laid:07d}.npz')
        recorded.add(laid)
        hold[laid] = (path, why, _size(path) + _size(path[:-4] + '.json'))
        if print_:
            print_(f'точка: строка {laid} ({why}), {_gb(hold[laid][2])}, запись {time.perf_counter() - t:.1f} с')
        tidy()

    def tochka(laid, z_, txt, n):
        nonlocal last_t, last_n, progress_t
        here = time.perf_counter()
        why = None
        if 'mark' in z_ and str(z_.get('stage', txt['stage'])) != str(txt['stage']):
            why = f'перед этапом {z_["stage"]}'
        elif every and n - last_n >= every:
            why = f'{n - last_n} мазков'
        elif kazhdye_s is not None and here - last_t >= kazhdye_s:
            why = f'{here - last_t:.0f} с счёта'
        if why and n > last_n and laid >= start_val:
            put_point(laid, why)
            last_t, last_n = time.perf_counter(), n
        if print_ and here - progress_t >= raz_v_s:
            progress_t = here
            done = stroke_count[laid] - already
            remaining = stroke_count[-1] - stroke_count[laid]
            passed = here - t0
            score = f', осталось ~{_min(passed / done * remaining)}' if done > 0 else ''
            print_(f'строка {laid} из {all_total} ({100 * laid / max(all_total, 1):.0f} %), мазков {stroke_count[laid]} из '
                   f'{stroke_count[-1]}, этап {txt["stage"]}; прошло {_min(passed)}{score}')

    h_, n = repeat(journal_rows, width, height, ground, scale, preset, seed, state=state, start_val=start_val,
                     selection=selection, tochka=tochka, cores=cores)
    end = state['line']
    if end >= start_val:
        put_point(end, 'конец журнала')
    _write_frames(folder, hashes, state.pop('frames'))
    return h_, n, state, start_val


FRAMES = 'frames.json'


def _read_frames(folder, hashes):
    """К-3: рамки мазков из `<папка>/рамки.json` — {строка: [рамка куска или None, …]}, только строк, начало журнала
    по которые то же (рамка строки зависит лишь от строк до неё и её самой)."""
    try:
        with open(os.path.join(folder, FRAMES), encoding='utf-8') as f:
            d_ = json.load(f)
    except (OSError, ValueError):
        return {}
    return {int(k): v[1] for k, v in d_.get('journal_rows', {}).items() if int(k) < len(hashes) and hashes[int(k)][:16] == v[0]}


def _write_frames(folder, hashes, frames):
    """К-3: рамки мазков повтора — в `<папка>/рамки.json` с хешем начала журнала по каждую строку."""
    os.makedirs(folder, exist_ok=True)
    d_ = {'journal_rows': {str(k): [hashes[k][:16], v] for k, v in sorted(frames.items()) if k is not None and k < len(hashes)}}
    part = os.path.join(folder, f'{FRAMES}.part{os.getpid()}')
    with open(part, 'w', encoding='utf-8') as f:
        json.dump(d_, f, separators=(',', ':'))
    os.replace(part, os.path.join(folder, FRAMES))


def _save_as_point(path, state, folder):
    """`--save` (1г): если точка той же строки лежит в папке точек — это тот же файл байт в байт, и `--save` становится
    жёсткой ссылкой на неё, а не вторым файлом того же объёма. Ссылка встаёт на место целиком; файл точки и файл `--save`
    потом живут порознь: удаление точки `--save` не трогает, запись поверх `--save` (и `Холст.сохранить`) ссылку рвёт, а
    точку не переписывает. Другой диск или ссылки нельзя — пишется сам файл."""
    if folder is not None:
        tochka = os.path.join(folder, f'line_{int(state["line"]):07d}.npz')
        if os.path.exists(tochka) and os.path.exists(tochka[:-4] + '.json'):
            part = f'{path}.part{os.getpid()}'
            try:
                os.link(tochka, part)
                os.replace(part, path)
                return
            except OSError:
                if os.path.exists(part):
                    os.remove(part)
    save_state(path, state)


def _line_draft(scale, px_on_mm):
    """М-7: строка итога повтора в масштабе < 1 — сколько мазков мягкой и узкой кисти (`мм.держит_px`) этого прогона
    легли ниже настройки физики; при масштабе 1 (и больше) — None."""
    if scale >= 1.0:
        return None
    m_, at_ = _BELOW.get('soft', 0), _BELOW.get('narrow_band', 0)
    p = mm_.NATIVE * scale if px_on_mm is None else float(px_on_mm)
    from .hints import _mn
    return (f'черновик ×{scale:g} ({p:g} px/мм, физика настроена на {mm_.NATIVE:g}): ниже настройки легли '
            f'{_mn(m_, "stroke", "stroke", "stroke_count")} мягкой и {at_} узкой кисти (уже {mm_.NARROW_PX:g} px здесь) — воздух и тонкое '
            f'судить по 1:1')


def main(argv=None):
    p_ = argparse.ArgumentParser(prog='python -m кисть.повтор', description='Повтор журнала мазков движком «Кисть».')
    p_.add_argument('journal', help='файл .jsonl, «-» — стандартный ввод')
    p_.add_argument('--out', default=None, help='готовая картинка PNG 16 бит (нужна, кроме --list)')
    p_.add_argument('--stage', default=None, help='только мазки этапа ("stage"; без своего поля — от пометки "mark" выше)')
    p_.add_argument('--object', dest='subject', default=None, help='только мазки объекта ("object")')
    p_.add_argument('--list', dest='list_', action='store_true',
                   help='не класть, а напечатать отобранные строки (мазки, снятия, пометки, заметки) с номерами')
    p_.add_argument('--width', type=int, default=4800)
    p_.add_argument('--height', type=int, default=3000)
    p_.add_argument('--ground', type=int, nargs=3, default=(150, 141, 126), metavar=('R', 'G', 'B'))
    p_.add_argument('--scale', type=float, default=None, help='множитель координат и размеров журнала (без ключа — 1; при --from — как в сохранённом)')
    p_.add_argument('--preset', default=None, help='пресет для всех мазков (по умолчанию плоская щетина по размеру)')
    p_.add_argument('--seed', type=int, default=None, help='сид журнала (без ключа — 0; при --from — как в сохранённом)')
    p_.add_argument('--no-light', action='store_true', help='без света по рельефу')
    p_.add_argument('--light', type=float, default=None, help='сила света (по умолчанию сдержанная)')
    p_.add_argument('--shadow', type=float, nargs='?', const=True, default=0.0,
                   help='падающая тень по рельефу (п. 20): без числа — рабочая сила, число 0–1 — сила; без ключа тени нет')
    p_.add_argument('--save', default=None, help='сохранить состояние .npz: холст, кисти, масштаб, сид, номер последней строки')
    p_.add_argument('--from', dest='from_', default=None, metavar='CANVAS.npz',
                   help='дорисовка (К3): взять состояние из файла --save и класть журнал поверх него; размер и грунт холста — из файла')
    p_.add_argument('--start', type=int, default=None, metavar='N',
                   help='с какой строки журнала класть (номер строки файла, с 1); только с --from; без ключа — со строки после сохранённой')
    p_.add_argument('--layers', default=None, help='папка: слои RGBA, карта толщины и слой света отдельными PNG')
    p_.add_argument('--checkpoints', default=None, metavar='FOLDER',
                   help='куда писать контрольные точки (Е-5); без ключа — рядом с --out: <имя>.точки/')
    p_.add_argument('--no-checkpoints', dest='without_points', action='store_true', help='не писать контрольных точек')
    p_.add_argument('--every', type=int, default=None, metavar='N', help='точка каждые N мазков (без ключа — по времени)')
    p_.add_argument('--every-sec', dest='kazhdye_s', type=float, default=300.0, metavar='S_',
                   help='точка каждые С секунд счёта (300); 0 — не по времени')
    p_.add_argument('--checkpoints-max', dest='limit', type=float, default=PREDEL_TOCHEK_GB, metavar='GB',
                   help=f'предел папки точек, ГБ ({PREDEL_TOCHEK_GB:g}); лишнее уходит само, о каждом удалении — строка; 0 — без предела')
    p_.add_argument('--cores', dest='cores', type=int, default=None, metavar='N',
                   help='Е-1: сколько процессов считают мазки (итог бит в бит как на одном); без ключа — KIST_CORES или ядра машины, не больше 16; 1 — одно ядро')
    p_.add_argument('--resume', action='store_true',
                   help='продолжить с ближайшей точки, по которую журнал не менялся: после обрыва и после правки строки')
    but_ = p_.parse_args(argv)
    _BELOW.clear()
    if but_.list_:
        f = sys.stdin if but_.journal == '-' else open(but_.journal, encoding='utf-8')
        try:
            selected = select(f, but_.stage, but_.subject)
        finally:
            if f is not sys.stdin:
                f.close()
        for number, z_ in selected:
            if 'core' in z_ or 'points' in z_:
                z_ = {k_: v for k_, v in z_.items() if k_ not in ('core', 'points')} | {'points': len(z_.get('core', z_.get('points')))}
            print(number, json.dumps(z_, ensure_ascii=False))
        print(f'{sum(1 for _, z_ in selected if any(k_ in z_ for k_ in ("ctrl", "points", "core")))} мазков', file=sys.stderr)
        return 0
    if but_.out is None:
        p_.error('нужен --out (или --list — напечатать строки)')
    if but_.start is not None and but_.from_ is None:
        p_.error('--start без --from: класть не с начала можно только поверх сохранённого состояния')
    if but_.start is not None and but_.start < 1:
        p_.error('--start — номер строки журнала, от 1')
    if but_.resume and but_.from_ is not None:
        p_.error('--resume и --from — разные пути: --resume берёт точку из папки точек, --from — файл --save')
    if but_.from_ is not None and but_.checkpoints is not None:
        p_.error('--checkpoints и --from: точки пишет повтор с начала журнала; с --from — только --save')
    if but_.resume and but_.without_points:
        p_.error('--resume без точек: продолжать не с чего (убрать --no-checkpoints)')
    if but_.every is not None and but_.every < 1:
        p_.error('--every — число мазков, от 1')
    if but_.limit < 0:
        p_.error('--checkpoints-max — ГБ, от 0 (0 — без предела)')
    state, start_val = {}, 1
    if but_.from_ is not None:
        t = time.perf_counter()
        try:
            state = load_state(but_.from_)
        except (OSError, ValueError, KeyError) as e:
            p_.error(f'--from: {e}')
        for key, name, given in (('--scale', 'scale', but_.scale), ('--seed', 'seed', but_.seed), ('--preset', 'preset', but_.preset)):
            if given is not None and given != state[name]:
                p_.error(f'{key} {given} — а сохранённое положено с {state[name]}: дорисовка идёт с тем же, ключ можно не давать')
        but_.scale, but_.seed, but_.preset = state['scale'], state['seed'], state['preset']
        start_val = state['line'] + 1 if but_.start is None else but_.start
        print(f'состояние {but_.from_}: строка {state["line"]}, загрузка {time.perf_counter() - t:.1f} с; кладу со строки {start_val}',
              file=sys.stderr)
    but_.scale = 1.0 if but_.scale is None else but_.scale
    but_.seed = 0 if but_.seed is None else but_.seed
    t = time.perf_counter()
    f = sys.stdin if but_.journal == '-' else open(but_.journal, encoding='utf-8')
    selection = None if but_.stage is None and but_.subject is None else (but_.stage, but_.subject)
    print_ = lambda s: print(s, file=sys.stderr, flush=True)
    try:
        if but_.from_ is None and not but_.without_points:     # Е-5, А-8: повтор с контрольными точками
            folder = but_.checkpoints or os.path.splitext(but_.out)[0] + '.points'
            h_, n, state, _ = assemble(f, folder, but_.width, but_.height, tuple(but_.ground), but_.scale, but_.preset, but_.seed,
                                         selection=selection, continue_=but_.resume, every=but_.every, cores=but_.cores,
                                         kazhdye_s=but_.kazhdye_s or None, print_=print_, limit=but_.limit or None)
        else:
            folder = None
            h_, n = repeat(f, but_.width, but_.height, tuple(but_.ground), but_.scale, but_.preset, but_.seed,
                             print_=print_, state=state, start_val=start_val, selection=selection, cores=but_.cores)
    finally:
        if f is not sys.stdin:
            f.close()
    dt = time.perf_counter() - t
    h_.png(but_.out, light=not but_.no_light, force=but_.light, shadow=but_.shadow)
    if but_.save:
        _save_as_point(but_.save, state, folder)
    if but_.layers:
        os.makedirs(but_.layers, exist_ok=True)
        for name in h_.layers:
            h_.png_layer(os.path.join(but_.layers, f'layer_{name}.png'), name)
        h_.png_thickness(os.path.join(but_.layers, 'thickness.png'))
        h_.png_light(os.path.join(but_.layers, 'light.png'), force=but_.light, shadow=but_.shadow)
    print(f'{n} мазков за {dt:.1f} с ({n / max(dt, 1e-9):.0f} в секунду) -> {but_.out}', file=sys.stderr)
    line = _line_draft(but_.scale, h_.px_on_mm)
    if line:
        print(line, file=sys.stderr)
    if h_.pustye:     # v4, 1д: мазки без следа — счётом в итоге (слово `ПустойМазок` — на первый каждого вида)
        print('без следа: ' + ', '.join(f'{kind} — {k}' for kind, k in h_.pustye.items()), file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
