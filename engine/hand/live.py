"""Рука вживую (Рм-3): рука ведёт ходы, пока модель пишет, — тем же ходом строки, что и патч (`патч.провести_строку`).

Движок зовёт её крючком (`кисть/холст.py`): мазок, снятие и срез ножом собирают свою строку журнала, как всегда; при
включённой руке строка уходит руке, и холст кладёт ход по её готовым точкам ("core"), а в журнал идёт её строка —
с исходным намерением в "arm_from" (касание, которое рука сделала вторым, — строкой с "arm_part"). Повтор такой
журнал кладёт сам, руку не считает: модуль ему не нужен. Рука ведёт ход только у холста с журналом.

Включает модель (`canvas.рука(сила=0.15, кто='модель')`, по слову человека — `кто='приказ'`; `canvas.рука(False)` — выключить)
или человек ручкой — файлом `рука.json` (папка запуска, затем папка `движок/`):

    {"положение": "на усмотрение модели", "сила": 0.15, "потолок": null, "человек": null, "зерно": null,
     "дорисовка": true, "сырые": true, "лента": false}

Поле, чьё имя начинается с «//», — пояснение человеку, ручка его пропускает (образец с пояснениями —
`движок/рука.пример.json`: под этим именем не читается, переименованный в `рука.json` — работает).

положение — «выключена» (модель включить не может), «на усмотрение модели» (умолчание и когда файла нет),
«включена» (рука ведёт с первого мазка, модель выключить не может); на «вкл/выкл» попытка модели переключить — отказ
строкой ответа, не исключение. сила — с какой силой рука включается (0,15, если не вписана); модель силу меняет свободно,
`потолок` — жёсткий предел, только если его вписал человек. человек, зерно — числа руки; не вписаны — случайные, один раз
на холст. дорисовка — глаз руки дорисовывает острова грунта внутри того, что она закрывала своими ходами (Рм-4,
`глаз_руки.py`); при включённой руке — включена, `false` — выключена (модель: `canvas.рука(дорисовка=False)`). сырые — вести ли
ходы готовыми точками; лента — вживую лента скотча рукой не ведётся (только патчем, `--лента`).

В журнале: у строки холста — "arm" (человек, зерно, сила, положение ручки, включена ли, кто), когда `рука.json` есть;
каждое включение и выключение по ходу — строкой {"note": "рука", "arm": {…}} ("who" — кто переключил; "fill": false —
дорисовка выключена). Ход дорисовки — строка мазка с "arm_fill": 1 (этап и объект — хода, у которого остров). Патч по
такому журналу сперва снимает руку (`снять_руку`: ходы дорисовки уходят) и проводит заново."""
import bisect
import json
import math
import os
import secrets
import sys

import numpy as np

from .motion import Human
from .alive import Livehand
from .eye_hand import CIRCLES, KRUPNYI_MM2, Eyehand, path_intentions
from .patch import HEADER, PATCHED, FORCE, DRIFT_MM, Interest, run_line, _count

NAME_JSON = 'hand.json'
OFF, DISCRETION, ON = 'disabled', 'на усмотрение модели', 'enabled'
POSITIONS = (OFF, DISCRETION, ON)
EXPLANATION = '//'                                   # поле, чьё имя начинается с «//», — пояснение: ручка его не читает
FIELDS = ('position', 'force', 'ceiling', 'human', 'grain', 'finishing', 'wet_rows', 'tape_band')
WHO = ('model', 'order')
# `canvas.перебор` без области: рамка хода рукой шире рамки намерения на увод и на столько ширин кисти — пряди хода чутки к
# малой разнице точек (проба 272, 4320 ходов, силы 0,001–1, кисти 8–60 px: на силе 0,001 рамка уходит до 0,42 ширины;
# худший ход — половина этого запаса)
SUPPLY_WIDTHS = 0.6
_SUPPLY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # движок/


def find_handle(folder=None):
    """Путь `рука.json`: в папке запуска (или `папка`), затем в папке `движок/`; None — файла нет."""
    for where in (os.getcwd() if folder is None else folder, _SUPPLY):
        path = os.path.join(where, NAME_JSON)
        if os.path.isfile(path):
            return path
    return None


def _number(name, v, path, int_=False):
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 or (int_ and v != int(v)):
        raise ValueError(f'{path}: "{name}" — {"целое " if int_ else ""}число от 0 или null, а не {v!r}')
    return int(v) if int_ else float(v)


def read_handle(path):
    """`рука.json` -> словарь полей `ПОЛЯ` (пропущенные — по умолчанию). Кривой файл — ValueError с путём и полем."""
    try:
        with open(path, encoding='utf-8') as f:
            d_ = json.load(f)
    except (OSError, ValueError) as e:
        raise ValueError(f'{path}: не читается как JSON ({e})') from None
    if not isinstance(d_, dict):
        raise ValueError(f'{path}: нужен объект {{"положение": …}}')
    d_ = {k_: in_ for k_, in_ in d_.items() if not k_.startswith(EXPLANATION)}   # «// …» — пояснение человеку (`рука.пример.json`)
    excess = [k_ for k_ in d_ if k_ not in FIELDS]
    if excess:
        raise ValueError(f'{path}: неизвестные поля ' + ', '.join(map(repr, excess)) + ' — есть: ' + ', '.join(FIELDS)
                         + '; пояснение — поле с именем на «//»')
    p_ = d_.get('position', DISCRETION)
    if p_ not in POSITIONS:
        raise ValueError(f'{path}: "положение" — одно из ' + ', '.join(f'"{x}"' for x in POSITIONS) + f', а не {p_!r}')
    for k_ in ('finishing', 'wet_rows', 'tape_band'):
        if k_ in d_ and not isinstance(d_[k_], bool):
            raise ValueError(f'{path}: "{k_}" — true или false, а не {d_[k_]!r}')
    return dict(position=p_, force=_number('force', d_.get('force'), path), ceiling=_number('ceiling', d_.get('ceiling'), path),
                human=_number('human', d_.get('human'), path, True), grain=_number('grain', d_.get('grain'), path, True),
                finishing=d_.get('finishing', True), wet_rows=d_.get('wet_rows', True), tape_band=d_.get('tape_band', False))


def _ch_(v):
    return f'{v:g}'.replace('.', ',')


class Liveinterest(Interest):
    """`Интерес` по уже написанному: кисти, объекты и этапы копятся мазок за мазком (у патча — весь журнал разом)."""

    def __init__(self):
        super().__init__()
        self.stages, self.subjects, self.marks = {}, {}, 1

    def account(self, d, txt):
        n = len(self.Ws)
        super().account(d, txt)
        if len(self.Ws) > n:
            bisect.insort(self.Ws, self.Ws.pop())
        stages = list(self._stages)
        if all(isinstance(eh, (int, float)) for eh in stages):
            stages.sort()
        self.stages = {str(eh): i / max(len(stages) - 1, 1) for i, eh in enumerate(stages)}
        resp_ = d.get('object', txt['object'])
        if resp_ is not None and str(resp_) in self._along:
            self.subjects[str(resp_)] = self._spot(float(np.median(self._along[str(resp_)])))

    def __call__(self, d, txt, mark):
        if not self.Ws:
            self.Ws = [16.0]
        return super().__call__(d, txt, mark)


class Canvashand:
    """Рука одного холста: ручка человека, включена ли, сила, кто включил; сама рука (`ЖиваяРука`) — с первого
    включения, человек и зерно — один раз на холст."""

    def __init__(self, handle=None, path=None, journal=None):
        self.path = path
        self.handle = handle or dict(position=DISCRETION, force=None, ceiling=None, human=None, grain=None,
                                   finishing=True, wet_rows=True, tape_band=False)
        self.position = self.handle['position']
        self.ceiling = self.handle['ceiling']
        self.force = self._v_potolok(FORCE if self.handle['force'] is None else self.handle['force'])
        self.human, self.grain = self.handle['human'], self.handle['grain']
        if journal is not None:                             # холст продолжает журнал: тот же человек и зерно, что в нём
            self.human, self.grain = _from_journal(journal, self.human, self.grain)
        self.on = self.position == ON
        self.who = 'json' if self.on else None
        self.hand = None
        self.interest = Liveinterest()
        self.txt_marks = 0
        self.shapes = {}
        self.count = _count(self.force, {})
        self.lead_away = []
        self.finishing = bool(self.handle['finishing'])        # Рм-4
        self.eye = None                                      # глаз руки (`глаз.ГлазРуки`) — с первого хода рукой
        self.my_key = None                                       # id холста, который глаз видит (участки и копии — мимо)
        self.v_hode = 0                                       # идёт `Холст.мазок`: дорисовка — до хода или после, не посреди
        self._is = self._finish = False
        self._pid = os.getpid()
        if self.on:
            self._start()

    @classmethod
    def s_ruchki(cls, journal=None):
        """Рука холста по `рука.json`; None — файла нет (рука выключена, заголовок журнала не меняется)."""
        path = find_handle()
        if path is None:
            return None
        return cls(read_handle(path), path, journal)

    def _v_potolok(self, force):
        return force if self.ceiling is None else min(force, self.ceiling)

    def _start(self):
        if self.human is None:
            self.human = secrets.randbelow(1_000_000)
        if self.grain is None:
            self.grain = secrets.randbelow(1_000_000)
        if self.hand is None:
            self.hand = Livehand(Human(self.human), grain=self.grain, force=self.force)

    def header(self):
        """Поле "arm" строки холста (или заметки при переключении)."""
        if self.on:
            self._start()
        z_ = {}
        if self.human is not None:
            z_.update(person=self.human, seed=self.grain)
        z_.update(strength=self.force, on=self.on, knob=self.position)
        if self.who:
            z_['who'] = self.who
        if self.ceiling is not None:
            z_['cap'] = self.ceiling
        if not self.handle['wet_rows']:
            z_['raw'] = False
        if not self.finishing:
            z_['fill'] = False
        return z_

    def _where(self, canvas=None):
        if canvas is not None and getattr(canvas, 'journal', None) is None and self.path is None:
            # у холста без журнала ручка не читается (`Холст.__init__`): «ручки нет» врало бы, когда файл лежит
            path = find_handle()
            return 'ручка не читается: у холста нет журнала' + (f' ({path} лежит, но не действует)' if path else '')
        return f'ручка — {self.path}, «{self.position}»' if self.path else f'ручки нет ({NAME_JSON} не найден): «{DISCRETION}»'

    def response(self):
        if not self.on:
            return f'рука выключена; {self._where()}'
        dor = 'дорисовка выключена' if not self.finishing else ('дорисовка включена' + (
            f' (дорисовано ходов: {self.eye.finished})' if self.eye is not None and self.eye.finished else ''))
        return (f'рука включена: сила {_ch_(self.force)}, кто — {self.who}; человек {self.human}, зерно {self.grain}; '
                f'{dor}; {self._where()}')

    def enable(self, canvas, on=True, force=None, who='model', finishing=None):
        """`Холст.рука`: ответ строкой; отказ — тоже строкой (и в stderr), холст и рука как были."""
        def refusal(why):
            t_ = f'рука: {why}; {self._where(canvas)}'
            print(t_, file=sys.stderr, flush=True)
            return t_
        if who not in WHO:
            return refusal(f'кто — «модель» или «приказ» (по слову человека), а не {who!r}; ничего не меняю')
        if force is not None:
            if isinstance(force, bool) or not isinstance(force, (int, float)) or not math.isfinite(force) or force < 0:
                return refusal(f'сила — число от 0 (0,15 — по умолчанию, к 0,3 ход целиком от руки), а не {force!r}; ничего не меняю')
        if finishing is not None and not isinstance(finishing, bool):
            return refusal(f'дорисовка — True или False, а не {finishing!r}; ничего не меняю')
        on = bool(on)
        if on and self.position == OFF:
            return refusal('не включена — человек выключил руку ручкой, переключить может только он')
        if not on and self.position == ON:
            return refusal('не выключена — человек включил руку ручкой, переключить может только он')
        zh_ = canvas._writes()
        if zh_ is None:
            return refusal('не ' + ('enabled' if on else 'disabled') + ' — ход руки пишется в журнал, а у холста его нет: '
                         'Холст(…, журнал=…)')
        word = ''
        if force is not None:
            fresh = self._v_potolok(float(force))
            if fresh < float(force):
                word = f'; сила {_ch_(float(force))} выше потолка {_ch_(self.ceiling)} из ручки — взята {_ch_(fresh)}'
            self.force = fresh
        if self.on and (not on or finishing is False):
            self.examine(canvas)                                 # Рм-4: начатое рука дорисовывает, пока включена
        self.on = on
        if finishing is not None:
            self.finishing = finishing
        self.who = who if self.position != ON else 'json'    # кто переключил: и выключил — тоже он
        zh_.line({'note': 'hand', HEADER: self.header()})
        return self.response() + word

    def supply(self, canvas, brush):
        """`canvas.перебор` без своей области: на сколько px шире рамки намерения (`прямоугольник_мазка`) ляжет ход этой
        кисти рукой — увод `УВОД_ММ`·сила и `ЗАПАС_ШИРИН` ширины кисти; 0 — рука не ведёт."""
        if not self.on or brush is None:
            return 0
        px = float(canvas.px_on_mm or 8.0)
        W = float(brush.v_pikselyah(canvas.px_on_mm).width if (canvas.px_on_mm and brush.width_mm is not None) else brush.width)
        return int(math.ceil(DRIFT_MM * self.force * px + SUPPLY_WIDTHS * W))

    def state(self):
        """`Холст.снимок`: то, что о руке говорит журнал, — включена ли, сила, кто, дорисовка."""
        return dict(on=self.on, force=self.force, who=self.who, finishing=self.finishing)

    def restore(self, was):
        """`Холст.откатить`: рука — какой была при снимке (`было` — `состояние()`; None — руки при снимке не было:
        выключена, сила из ручки или 0,15). Журнал откат обрезал до снимка — его последняя строка руки снова правда.
        Поток случая, человек, зерно, интерес — как стали: тот же кусок рука второй раз ведёт иначе."""
        if was is None:
            was = dict(on=self.position == ON, force=self._v_potolok(FORCE if self.handle['force'] is None else self.handle['force']),
                        who='json' if self.position == ON else None, finishing=bool(self.handle['finishing']))
        self.on, self.force, self.who, self.finishing = was['on'], was['force'], was['who'], was['finishing']
        if self.on:
            self._start()

    # ------------------------------------------------------------------ глаз и дорисовка (Рм-4)
    @property
    def waits(self):
        """Есть ли что досмотреть до чтения холста (`Холст.слои`, `Холст._граница`); посреди хода — нет."""
        return self._is and not self.v_hode and not self._finish and self._pid == os.getpid()

    def before(self, canvas):
        """`Холст.мазок`, до хода: дорисовка фраз, что уже можно смотреть (кроме последней)."""
        if self.waits and self.eye.when:
            self._finish(canvas, False)
        self.v_hode += 1

    def after(self, canvas):
        self.v_hode -= 1

    def examine(self, canvas):
        """До чтения холста моделью и до правки мимо кисти: фраза кончена, всё, что ждёт взгляда, досмотрено."""
        if self.waits:
            self._finish(canvas, True)
        elif self.eye is not None and not self.v_hode and not self._finish:
            self.eye.forget()

    def _finish(self, canvas, all_items):
        g_ = self.eye
        if g_ is None or id(canvas) != self.my_key or canvas._writes() is None:
            return
        self._finish = True
        try:
            can = self.on and self.finishing
            if not all_items:                                        # по ходу письма: крупное — сразу, место остаётся в очереди
                for z_ in list(g_.views(False)):
                    z_[1] = 1
                    for h in (g_.islands(canvas, z_[0], KRUPNYI_MM2) if can else ()):
                        self._stroke_t_finishing(canvas, h)
                return
            g_.end_phrases(self.hand)
            circle = 0
            while g_.queue:                                   # модель смотрит на холст: всё, что ждало, и мелкое
                again = []
                for frame, _ in g_.views(True):
                    strokes = g_.islands(canvas, frame) if can else ()
                    for h in strokes:
                        self._stroke_t_finishing(canvas, h)
                    if strokes and circle + 1 < CIRCLES:
                        again.append([frame, 1, g_.stroke_count])
                g_.queue, circle = again, circle + 1
        finally:
            self._finish = False
            if all_items:
                g_.forget()                                     # холст досчитан: память глаза — заново с него
            self._is = bool(g_.queue or g_.goes)

    def _stroke_t_finishing(self, canvas, h):
        """Один ход по острову грунта: через `Холст.мазок` — его ведёт та же рука, в журнал он идёт с "arm_fill"."""
        from brush import gesture
        brush = h['brush']
        sq, pressure = {}, 0.7
        if brush.shape != 'flat':                            # круглая: ширина следа — нажимом, по острову
            pressure = float(np.clip(1.3 * h['share'], 0.45, 0.8))
        seed = int(self.hand.with_.r.integers(1, 2 ** 31 - 1))
        d_ = canvas.__dict__
        d_['_quiet'] = d_.get('_quiet', 0) + 1                   # подсказки модели ходы руки не считают
        try:
            canvas.stroke(gesture(np.array([h['a'], h['b']], float), float(h['width']), 'lift_off', seed=seed, pressure=pressure), h['paint'],
                    brush, layer=h['layer'], seed=seed, load=h['load'], stage=h['stage'], subject=h['subject'], **sq)
        finally:
            d_['_quiet'] -= 1
        self.eye.finished += 1

    def mark(self):
        """`Холст.пометка`: новый этап или объект — пауза руки, как у патча."""
        self.txt_marks += 1
        self.interest.marks = max(1, self.txt_marks)
        if self.hand is not None and self.on:
            self.hand.with_.pause(0.5)
            self.hand.hand.where = None

    def stroke(self, canvas, line, brush):
        """Строка мазка, снятия или среза ножом (словарь, как идёт в журнал) -> строки руки (словари: первая — этот
        ход, дальше — касания "arm_part") или None — ход как есть (рука выключена, тычок, набор линий …)."""
        txt = {'stage': canvas._stage, 'object': canvas._subject}
        if brush is not None and isinstance(line.get('brush'), str):
            px = canvas.px_on_mm
            self.shapes[line['brush']] = brush.shape
            self.interest.widths[line['brush']] = float(brush.v_pikselyah(px).width if (px and brush.width_mm is not None)
                                                          else brush.width)
        self.interest.account(line, txt)
        if not self.on:
            return None
        self._start()
        seed = int(line.get('seed', 0))
        # Рм-4: глаз — у хода кисти на холсте, который пишет модель (не участок, не копия, не процесс-потомок)
        path = corrections = None
        if brush is not None and 'tool' not in line and self._pid == os.getpid() and (
                canvas.x0, canvas.y0, canvas.width, canvas.height) == (0, 0, canvas.full_width, canvas.full_height):
            if self.eye is None:
                self.eye, self.my_key = Eyehand(canvas), id(canvas)
            if id(canvas) == self.my_key:
                path = path_intentions(line, seed)
        if path is not None and not self._finish:
            stroka_g = {**{'stage': txt['stage'], 'object': txt['object']}, **line,
                        'size': self.interest.widths.get(line.get('brush'), line.get('size', 16.0))}
            corrections = self.eye.before_stroke(canvas, stroka_g, path, self.hand)
        fresh, why = run_line(line, seed, self.hand, txt, self.interest, self.txt_marks,
                                      self.shapes, float(canvas.px_on_mm or 8.0), self.force, {}, self.handle['wet_rows'],
                                      self.count, self.lead_away, corrections)
        if fresh is None:
            self.count['as_is'] += 1
            self.count['why'][why] = self.count['why'].get(why, 0) + 1
        if self._finish:                                  # ход дорисовки: пометка в журнал, в задуманное не идёт
            for n_ in fresh or (line,):
                n_[PATCHED] = 1
        elif path is not None:
            self.eye.posle_hoda(stroka_g, path, brush, self.hand)
            self._is = True
        return fresh


def _from_journal(path, human, grain):
    """Человек и зерно последней строки с "arm" журнала (холст продолжают) — если ручка их не вписала."""
    try:
        with open(path, encoding='utf-8') as f:
            for l in f:
                if '"arm"' not in l:
                    continue
                but_ = json.loads(l).get(HEADER) or {}
                if 'person' in but_:
                    human = but_['person'] if human is None else human
                    grain = but_.get('seed') if grain is None else grain
    except (OSError, ValueError):
        pass
    return human, grain
