"""Журнал пишется сам (А-1): `Холст(…, журнал='лист.jsonl')` — каждый вызов холста и кисти, от которого зависят
пиксели, идёт строкой JSONL в том виде, в каком её читает `кисть.повтор`. Своего кода записи модели не нужно.

Строки, которые пишет холст:
    {"canvas": [ш, в], "ground": [r, g, b], "px_per_mm": …, "grain": [шаг мм, глубина, сид], "physics": ФИЗИКА}
    {"brush": "k1", "def": {все поля Кисть}}             — кисть, как она есть (без файлов пресетов); снова — если поля менялись
    {"brush": "k1", "wipe": true}                          — кисть вытерли (`кисть.вытереть()`)
    {"brush": "k1", "dirt": [[…], […]]}                    — что на кончиках, если кисть испачкали вне этого холста
    {"brush": "k1", "pick": [r, g, b], "layout": "bands"} — `кисть.набрать(…)` ("pick": null — набранного нет)
    {"palette": "ochre", "color": [r, g, b], "paint": …}   — `х.палитра`: замес завели или поправили (М-1); мазок и набор
                                                             замесом — с полем "swatch" (имя или список имён)
    {"brush": "k1", "layer": …, "color": …, "core": [[x, y, нажим, dt, …], …], "seed": …, …}   — `мазок`: точки ядра как есть
                                                             (точки `жест`, `путь_с_нажимом`, `тычок` и `нажим_вдоль` над ними —
                                                             опорными: "ctrl", "size", … "pressure_along"; `путь.Ход`)
    {"tool": "rag", "size": …, "core": …, "seed": …}    — `снять` ("rag", "scraper", "stylus")
    {"dry": 0.5, "layer": …, "area": […]} · {"set": 0.5, …} · {"wet": 1.0, …} — `подсушить`, `схватить`, `размочить`
    {"tool": "knife", "size": …, "core": …, "depth": …}   — `прижать` (срез высохшего ходом ножа)
    {"mark": "text", "stage": …, "object": …, "intent": …} — `пометка`: этап или объект; повтор не исполняет
    {"note": …}                                            — `заметка`: что угодно JSON (отвергнутое, замеры); повтор пропускает
    {"saved": "этап4.npz", "counter": …, "brushes": …}     — `сохранить`: отсюда `Холст.загрузить(…, журнал=)` пишет дальше
Состояние кисти пишется перед мазком, который его видит: строк wipe, dirt, pick столько, сколько нужно повтору; wipe —
и у кисти, которую вытерли после хода, ничего на ней не оставившего (мастихин): так журнал один на любом числе ядер.
У каждой строки из пометки берутся "stage" и "object" (пока не сменит следующая пометка), у мазка — ещё "intent".

Откат (`Холст.откатить`) обрезает файл до места снимка (А-5): проба с откатом журнал не меняет. `Холст.загрузить(…,
журнал=)` обрезает журнал до строки "saved" и пишет дальше; срезанный хвост (М-12) — в `<журнал>.до_отката` (`.2`, … —
старое не затирается) и строкой в stderr."""
import json
import os
import sys
from dataclasses import asdict

import numpy as np

from .tool import wet_field, Loaded

PHYSICS = 'Дл-2d_'   # версия физики мазка: правка физики, что меняет пиксели принятых журналов, меняет и её (И-4)
# И-4: версии физики по порядку и что каждая поменяла в пикселях; новая версия — строкой в конец. До Ф-3 версию
# не поднимали: журналы всех правок от `3dc98a6` до `b46970c` несут в заголовке `3dc98a6` (имена — их коммиты).
HISTORY_PHYSICS = (
    ('3dc98a6', 'первая версия в заголовке журнала'),
    ('a96081b', 'У-1: вытертая кисть (нагрузка 0) по сырому растушёвывает без цвета набора'),
    ('0c942e4', 'Г-3: вытертая мягкая кисть ровняет сырое к бороздкам своего волоса'),
    ('f733f9a', 'Г-2: свет картинки — белила под светом не серят'),
    ('781bc69', 'касание: тычок — отпечаток пучка, ход короче ширины кисти — во всю ширину'),
    ('1902811', 'касание-2: тычок узкой кисти с острым кончиком — пятном'),
    ('bca5b96', 'Д-1-2: набранная кисть (`набрать`) — полная кисть один объём, сходит иначе'),
    ('6cf60bc', 'Р-1: запас ворса набранной кисти в мм — на холсте не 8 px/мм кисть сходит на другом пути'),
    ('b46970c', 'Ф-2: текучий ход (`ровно`, разбавитель) по сухой краске затекает в её низины'),
    ('F-3', 'Ф-3: ход не ровняет сухую краску своего слоя под собой (рельеф сухого стоит); корку и полусухое — слабее'),
    ('knife-1', 'мастихин: нож считается своим ядром (гладкая плоскость, вал по ходу, валики у боков, ком на отрыве, по сухому — только новая краска); сырая краска, согнанная кистью на соседнее место, несёт влажность места, откуда пришла'),
    ('jab-2', 'Н-2: тычок круглой — круг пучка с бахромой кончиков (не стопка прядей); короткий ход до 1,5 ширины — кисть встаёт во всю ширину и под «остановкой», без тонкого места штрихом и ухода прядей с первого касания'),
    ('Z-1', 'З-1: вытертая мягкая кисть (нагрузка 0) у края краски своего слоя и за ним — за краем не кладёт ничего (была плёнка без цвета по всему следу — серое на светлом нижнем слое); входя в краску с пустого места, не несёт в неё серого (капля брала цвет первого пикселя кромки); краска, согнанная ею на почти пустое место, несёт свой цвет. В сыром слое под всем следом — как было'),
    ('D-7', 'Д-7: у пучка плоской кисти есть толщина (поле кисти `пучок_мм`; без поля — 0,225 ширины, 0,5–3 мм): на ребре (`касание` < 1) кисть повёрнута ребром к ходу — след сплошной полосой толщины пучка, ширится с нажимом и наклоном, ворс вдоль хода (были нити со щелью и до всей ширины к нажиму 0,85: клин ребром по нажиму); то же — `"rotation_along"` 90° (была линия 2 px); тычок плоской от `касания` не зависит. Плашмя, и на дугах, — как было бит в бит; прежнее ребро — `пучок_мм` 0'),
    ('K_-14but_', 'К-14а: новый инструмент снятия — черенок (`"tool": "stylus"`): твёрдый круглый конец раздвигает сырое в валики, объём на холсте тот же. Пиксели прежних журналов те же бит в бит: прежний движок строки с черенком не знает'),
    ('K_-14b_', 'К-14б: кисть из пучков — поля кисти `просветы`, `в_пучке`, `веер` (пресеты `веерная`, `растрёпанная`): ворс стоит пучками с просветами, ход кладёт линии пучков, тычок — их чёрточки; строка хода такой кистью несёт линии полем "lines". Пиксели прежних журналов те же бит в бит: без этих полей кисть — как была; прежний движок полей не знает'),
    ('K_-14b_-2', 'К-14б-2: тычок кистью из пучков с толщиной пучка (`растрёпанная`) — пятна клоков: пучок ложится всей толщиной, как плоская той же ширины, и расходом своих кончиков сверх неё (были крапины по 2–8 px: толщина пучка в длину отпечатка не шла). Ходы такой кистью, веерная (`пучок_мм` 0) и кисти без `просветы` — как были бит в бит'),
    ('Долг-f_', 'Долг-ф: живая краска (ход без цвета после `набрать`) расходится в ворсе по соседним гребням, как у скупо набранной (`запас`), и кончик кормится из ворса в меру остатка — кисть пустеет вся, а не серединой (были «рельсы»: две нити по краям и пустая середина), исход — сухой кистью по всей ширине; тычок круглой — без запаса гребня вдоль хода (бедный гребень клал щель через точку: узкая круглая 5–6 px — кольцом или «буквой» с дыркой); почти пустая мягкая кисть с краской у края краски слоя — цвет пустого места слоя и плёнки в тысячные мазка в каплю не идёт (как у вытертой, З-1; были серые крапины). Ходы с цветом плоской, круглой и щетины, тычки других кистей — как были'),
    ('Nt-1', 'Нт-1: схват плёнки не выходит за 0–1 (был до 2,3, где плёнка под ходом становилась тоньше): по схватившемуся ход не прибавляет краску вместо того, чтобы снять её, толщина не растёт без предела. Пиксели меняются только на листах, где схват был больше 1; сохранённый лист с таким схватом читается с 1'),
    ('Dl-2', 'Дл-2: скребок снимает по покрытию пикселя ходом (сколько площади пикселя кромка прошла за проход), а не произведением долей шагов: ход не на целом px и косой снимает до грунта (была плёнка по всей длине: начало на 0,25 px — 0,058 h, наклон 1° — 0,017). Валик за концами кромки и ком на подъёме — те же. Журналы прежних версий (в шапке "physics" до Дл-2) повтор считает прежним скребком бит в бит, шапка без "physics" — нынешним; тряпка, черенок, нож и мазки — как были. Дл-2б (та же версия, до поставки): полоса шага — между средними линиями кромки соседних шагов на месте пикселя, а не полоса в шаг пути по середине кромки: по дуге и у вершин ломаной внешняя половина кромки снимает до грунта (была гребёнка зубцами и дымка к внешнему краю: R 170, +9 px — 0,035 h); прямой — как был. Дл-2в (та же версия): половина полосы шага снимает пиксель только в полуширине кромки от пути её середины на этой половине шага: на крутом повороте (150°–179°) и ходе туда-обратно кромка не снимает впереди вершины, где её не было (был клин грунта до ~29 px); дуга, угол и прямой — как в Дл-2б'),
    ('Дл-2g_', 'Дл-2г: скребок туда-обратно ровно на 180°: на шаге в вершине точного разворота направления хода не было (средняя разность соседних точек — ноль) — снималось всё окно шага, рамкой до ~29 px вокруг следа, где кромки не было, и снятое пропадало (разворот 180° — −251 из 50 018 h·px²). Теперь направление там — поперёк пришедшего хода, как у поворота на 180,01°: след кончается у вершины скруглением в полуширину кромки, как на 179°, краска на холсте. Журналы физики Дл-2 повтор считает с прежним разворотом бит в бит; ходы без точного разворота — как были'),
    ('Дл-2d_', 'Дл-2д: черенок туда-обратно ровно на 180°: на шаге в вершине точного разворота направление хода (среднее по окну в поперечник конца) было ноль — конец раздвигал всё окно шага, рамкой до ~28 px вокруг борозды, где конца не было, и краска пропадала (разворот 180° при 12 px — −56 h·px²). Теперь направление там до сглаживания — поперёк пришедшего хода (`снятие._разворот`, как у скребка с Дл-2г): след кончается у вершины, как на 179,99° и 180,01°, краска на холсте. Журналы прежних версий повтор считает прежним черенком бит в бит; ходы без точного разворота, скребок, тряпка и нож — как были'),
)


def previous_scraper(version):
    """Дл-2: журнал физики `версия` считает скребок прежним счётом (до Дл-2) — версия из истории раньше Дл-2. Шапка без
    "physics" (журнал, написанный рукой) и неизвестная версия (другой движок, новее) — нынешним, как прочая физика."""
    names = [in_ for in_, _ in HISTORY_PHYSICS]
    return version in names[:names.index('Dl-2')]


def previous_turnaround(version):
    """Дл-2г: журнал физики `версия` считает шаг точного разворота скребка прежним счётом (без направления) — версия
    из истории раньше Дл-2г. Шапка без "physics" и неизвестная версия — нынешним."""
    names = [in_ for in_, _ in HISTORY_PHYSICS]
    return version in names[:names.index('Дл-2g_')]


def previous_stylus(version):
    """Дл-2д: журнал физики `версия` считает шаг точного разворота черенка прежним счётом (без направления) — версия
    из истории раньше Дл-2д. Шапка без "physics" и неизвестная версия — нынешним."""
    names = [in_ for in_, _ in HISTORY_PHYSICS]
    return version in names[:names.index('Дл-2d_')]


def difference_physics(version):
    """Что сказать, когда журнал записан физикой `версия`, а у движка `ФИЗИКА`: что поменялось с тех пор."""
    names = [in_ for in_, _ in HISTORY_PHYSICS]
    if version not in names:
        return (f'журнал записан физикой {version}, у движка {PHYSICS}: этой версии движок не знает (журнал с другого '
                'движка или новее этого) — пиксели могут разойтись с листом')
    after = HISTORY_PHYSICS[names.index(version) + 1:]
    return (f'журнал записан физикой {version}, у движка {PHYSICS}: пиксели разойдутся с листом; с тех пор — '
            + '; '.join(f'{in_}: {what}' for in_, what in after))


def to_json(v):
    """Числа numpy и кортежи -> то, что json пишет точно (float — repr, назад тот же бит)."""
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (list, tuple)):
        return [to_json(x) for x in v]
    if isinstance(v, dict):
        return {str(k_): to_json(x) for k_, x in v.items()}
    return v


def _kind(rgb):
    kind = getattr(rgb, 'kind', None)
    return None if kind is None else to_json(kind)


def color_lines(color):
    """Цвет вызова (`мазок`, `набрать`) -> поля строки журнала: "color" или "colors" и "paint" (вид краски одной или
    списком — по краске набора). None — "color": null (мазок набранной краской)."""
    if color is None:
        return {'color': None}
    from .palette import imena_cveta
    names = imena_cveta(color)         # М-1: мазок замесом палитры — рядом с цветом имя ("swatch")
    d_ = _color_lines(color)
    if names is not None:
        d_['swatch'] = names
    return d_


def _color_lines(color):
    c_ = list(color)
    from .tool import _number
    if c_ and _number(c_[0]):
        d_ = {'color': [to_json(v) for v in c_]}
        kind = _kind(color)
        if kind is not None and kind != 'opaque':
            d_['paint'] = kind
        return d_
    paints, views = [], []
    for src in c_:
        eh = list(src)
        if len(eh) == 2 and not _number(eh[0]):
            rgb, share = eh
        elif len(eh) == 4:
            rgb, share = eh[:3], eh[3]
        else:
            rgb, share = src, 1.0          # долг Нт-5: вид краски без доли — в "paint" (`_вид` у самой краски)
        paints.append([to_json(v) for v in list(rgb)[:3]] + [to_json(share)])
        views.append(_kind(rgb) or 'opaque')
    d_ = {'colors': paints}
    if any(in_ != 'opaque' for in_ in views):
        d_['paint'] = views[0] if all(in_ == views[0] for in_ in views) else views
    return d_


def _mark_medium(paints):
    """Долг 3 Нт-5: метка медиума набранного (`инструмент.разобрать_цвет`) — поле "pick_medium" строки "pick_linear":
    true — одна краска, и она медиум (`краски.медиум`, Ф-2: недомеса прядей нет); список по краскам набора
    (`краски.без_пигмента`, Нт-5: медиум в 'mixed_in' разбавляет, а не белит). Метки нет — поля нет (строка как прежде)."""
    if getattr(paints, 'medium', False):
        return {'pick_medium': True}
    without = getattr(paints, 'without_pigment', None)
    return {} if without is None else {'pick_medium': [bool(m_) for m_ in without]}


def s_metkoi_mediuma(paints, label):
    """Долг 3 Нт-5: краски набранного (список пар), прочитанные из "pick_linear" или состояния повтора, — с меткой
    медиума `метка` ("pick_medium": true, список по краскам или None — метки нет, краски как есть)."""
    if label is None:
        return paints
    from .tool import _Paints
    if not isinstance(paints, _Paints):
        paints = _Paints(paints)
    if label is True:
        paints.medium = True
    else:
        if len(label) != len(paints):
            raise ValueError(f'"pick_medium" списком — по метке на каждую краску "pick_linear" ({len(paints)})')
        paints.without_pigment = tuple(bool(m_) for m_ in label)
    return paints


class Journal:
    """Файл журнала одного холста. Пишет строки, помнит кисти (имя, поля, что на кончиках по журналу), место для отката."""

    def __init__(self, path, canvas, continue_=None):
        self.path = os.fspath(path)
        self.pause = 0
        self.brushes = {}          # id(кисть) -> [кисть, имя, поля, остаток по журналу, краска по журналу, вытираний кисти на прошлом ходе (None — после строки о вытирании)]
        self.number = 0           # последняя выданная кисть «кN»
        self.line_count = 0           # К-3: строк в файле — номер последней (мазок помнит по нему свою рамку, `Холст.править`)
        self.stage = self.subject = None
        if continue_ is None:
            self._f_ = open(self.path, 'wb')
            header = {'canvas': [canvas.full_width, canvas.full_height], 'ground': list(canvas.ground_srgb)}
            if canvas.px_on_mm is not None:
                header['px_per_mm'] = canvas.px_on_mm
            if canvas.grain is not None:
                header['grain'] = list(canvas.grain)
            header['physics'] = PHYSICS
            if canvas.seed:
                header['seed'] = canvas.seed
            header['seeds'] = 'tree'      # А-9: строка без "seed" берёт сид из листа, этапа, объекта и своих точек
            if getattr(canvas, '_hand', None) is not None:
                header['arm'] = canvas._hand.header()    # Рм-3: ручка руки (`рука.json`); повтор поле не читает
            self.line(header)
        else:
            self._continue(*continue_)

    def _continue(self, npz, counter):
        """Журнал холста, взятого из `npz`: обрезать после строки {"saved": имя файла, "counter": счётчик} (последней
        такой) и писать дальше."""
        if not os.path.exists(self.path):
            raise ValueError(f'журнал {self.path}: файла нет — продолжать нечего')
        name = os.path.basename(os.fspath(npz))
        spot, first = None, None
        with open(self.path, 'rb') as f:
            byte = line_count = 0
            for wet in f:
                byte += len(wet)
                line_count += 1
                if first is None:
                    first = json.loads(wet)
                if b'"saved"' in wet:
                    z_ = json.loads(wet)
                    if z_.get('saved') == name and z_.get('counter') == counter:
                        spot = (byte, z_, line_count)
        if (first or {}).get('physics') != PHYSICS:
            raise ValueError(f'журнал {self.path}: физика {(first or {}).get("physics")}, у движка {PHYSICS} — '
                             'продолжать этот лист этим движком нельзя')
        if spot is None:
            raise ValueError(f'журнал {self.path}: нет строки {{"saved": "{name}"}} со счётчиком {counter} — '
                             'холст сохранён не с этим журналом или журнал обрезан раньше')
        byte, z_, self.line_count = spot
        self._save_tail(byte, name)
        self._f_ = open(self.path, 'r+b')
        self._f_.truncate(byte)
        self._f_.seek(byte)
        self.number = int(z_.get('brushes', 0))
        self.stage, self.subject = z_.get('stage'), z_.get('object')

    def _save_tail(self, byte, name):
        """М-12: строки журнала после точки сохранения `имя` (с байта `байт`) — до обрезки в `<журнал>.до_отката` (есть —
        `.до_отката.2`, `.3`, …: прежняя копия не затирается) байт в байт и строка в stderr. Хвоста нет — ничего."""
        if os.path.getsize(self.path) <= byte:
            return None
        with open(self.path, 'rb') as f:
            f.seek(byte)
            tail = f.read()
        copy, k = self.path + '.until_rollback', 2
        while os.path.exists(copy):
            copy, k = f'{self.path}.until_rollback.{k}', k + 1
        with open(copy, 'xb') as f:
            f.write(tail)
            f.flush()
            os.fsync(f.fileno())
        line_count = sum(1 for s in tail.splitlines() if s.strip())
        sl = 'line' if line_count % 10 == 1 and line_count % 100 != 11 else \
            'journal_rows' if 2 <= line_count % 10 <= 4 and not 12 <= line_count % 100 <= 14 else 'line_count'
        print(f'журнал обрезан до {name}: {line_count} {sl} после неё — в {copy}', file=sys.stderr, flush=True)
        return copy

    # ------------------------------------------------------------------ запись
    def line(self, d_):
        self._f_.write(json.dumps(d_, ensure_ascii=False, separators=(', ', ': ')).encode('utf-8') + b'\n')
        self._f_.flush()
        self.line_count += 1

    def _intention(self, d_, stage=None, subject=None, intention=None):
        eh = self.stage if stage is None else stage
        resp_ = self.subject if subject is None else subject
        if eh is not None:
            d_['stage'] = to_json(eh)
        if resp_ is not None:
            d_['object'] = to_json(resp_)
        if intention is not None:
            d_['intent'] = to_json(intention)
        return d_

    def brush(self, k_):
        """Имя кисти в журнале; перед мазком — строки, без которых повтор не придёт к той же кисти: определение (первый
        раз и после правки полей), вытирание, грязь с другого холста, набранная краска."""
        z_ = self.brushes.get(id(k_))
        fields = asdict(k_)
        if z_ is None:
            self.number += 1
            z_ = [k_, f'k_{self.number}', None, None, None, None]
            self.brushes[id(k_)] = z_
        if z_[2] != fields:
            self.line({'brush': z_[1], 'def': to_json(fields)})
            z_[2] = fields
        kr = k_._paint
        if kr is not z_[4] and (isinstance(kr, Loaded) or isinstance(z_[4], Loaded)):      # Д-1: живая краска — своими строками
            if kr is None and wet_field(k_, '_left') is None:      # Нт-2: промытая — ядра не ждать (досчёт сырого None не меняет)
                self.line({'rinse': z_[1]})
                z_[3] = z_[4] = z_[5] = None
            elif isinstance(kr, Loaded):
                pick = getattr(k_, '_pick', None)
                s_nabora = bool(kr.deeds) and kr.deeds[0][0] in ('load', 'rinse') and pick is not None and pick[2] is kr   # дела начаты набором (или промывкой перед ним): от прежнего на кисти не зависят
                if s_nabora or (kr.deeds and kr.from2 is z_[4]):
                    for case in kr.deeds:
                        if case[0] == 'load':
                            polya_cveta = color_lines(pick[0])
                            d_ = {'load_brush': z_[1]}
                            d_.update(polya_cveta)
                            d_.update(amount=to_json(case[1]), layout=pick[1])
                            self.line(d_)
                        else:
                            self.line({case[0]: z_[1]})
                            if wet_field(k_, '_left') is None:
                                z_[3] = z_[5] = None
                else:                             # загрузка пришла не делами после хода этого журнала (ход на другом холсте, откат чужого снимка): как есть
                    paints, layout = kr
                    self.line({'brush': z_[1], 'pick_linear': [[to_json(c), float(d_)] for c, d_ in paints],
                                 'pick_cover': getattr(paints, 'turbidity', None), **_mark_medium(paints),
                                 'layout': layout, 'left': [to_json(kr.supply), to_json(kr.drop)]})
            if isinstance(kr, Loaded):
                z_[4] = kr
        wet_data = wet_field(k_, '_left')
        wiped = wet_data is None and z_[5] is not None and z_[5] != k_.__dict__.get('_wipes', 0)
        if wet_data is not z_[3] or wiped:                 # 2б: мазок этого холста, что ещё считается на ядрах, — тот же объект-метка
            ost = None if wet_data is None else k_._left  # (мазок другого холста — досчитывается); Нт-2: вытертая — ядра не ждать:
                                                         # досчитанный мазок пишет остаток кисти, только если в ней его метка.
                                                         # Хвост Нт-3: вытерли после хода — строка wipe и тогда, когда ход
                                                         # ничего на кисти не оставил (мастихин): на ядрах его остатка ещё нет,
                                                         # а журнал на любом числе ядер — один
            if ost is None:
                self.line({'brush': z_[1], 'wipe': True})
            else:
                self.line({'brush': z_[1], 'dirt': [to_json(np.asarray(a, np.float64)) for a in ost]})
            z_[3], z_[5] = ost, None
        if k_._paint is not z_[4]:
            pick = getattr(k_, '_pick', None)
            if k_._paint is None:
                self.line({'brush': z_[1], 'pick': None})
            elif pick is not None and pick[2] is k_._paint:
                polya_cveta = color_lines(pick[0])
                peak = {'brush': z_[1], 'pick': polya_cveta.pop('color', None) if 'color' in polya_cveta else polya_cveta.pop('colors')}
                peak.update(polya_cveta)
                peak['layout'] = pick[1]
                self.line(peak)
            else:                                 # краска на кисти пришла не через `набрать` (откат чужого снимка): как есть
                paints, layout = k_._paint
                self.line({'brush': z_[1], 'pick_linear': [[to_json(c), float(d_)] for c, d_ in paints],
                             'pick_cover': getattr(paints, 'turbidity', None), **_mark_medium(paints), 'layout': layout})
            z_[4] = k_._paint
        return z_[1]

    def after_stroke(self, k_):
        z_ = self.brushes[id(k_)]
        z_[3], z_[4] = wet_field(k_, '_left'), k_._paint
        z_[5] = k_.__dict__.get('_wipes', 0)          # ход был: вытирание после него — строкой wipe (хвост Нт-3)

    def computed(self, k_, label, left):
        """2б: мазок кисти досчитан на ядрах — вместо его метки журнал помнит то, что осталось на кисти."""
        z_ = self.brushes.get(id(k_))
        if z_ is not None and z_[3] is label:
            z_[3] = left

    # ------------------------------------------------------------------ откат
    def spot(self):
        """Где журнал сейчас: для снимка холста."""
        return (self._f_.tell(), self.number, self.stage, self.subject,
                {k_: list(z_) for k_, z_ in self.brushes.items()}, self.line_count)

    def rollback(self, spot):
        byte, self.number, self.stage, self.subject, brushes, self.line_count = spot
        self._f_.truncate(byte)
        self._f_.seek(byte)
        self._f_.flush()
        self.brushes = {k_: list(z_) for k_, z_ in brushes.items()}

    def saved(self, path, counter):
        """Строка {"saved": имя файла, "counter": счётчик мазков, "brushes": сколько кистей названо}: с неё
        `Холст.загрузить(…, журнал=)` продолжит журнал. Повтор её пропускает."""
        self.line(self._intention({'saved': os.path.basename(os.fspath(path)), 'counter': int(counter), 'brushes': self.number}))

    def close(self):
        f_ = getattr(self, '_f_', None)
        if f_ is not None and not f_.closed:
            f_.close()

    __del__ = close
