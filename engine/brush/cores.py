"""Е-1 (v4, 2б): мазки на ядрах — бит в бит как на одном. И в повторе журнала, и в письме из Python (`х.мазок`).

Мазок читает и пишет холст только в своей рамке (`Холст.прямоугольник_мазка`: след прядей с полями — смешение, сырое
под ним, рельеф соседних слоёв, вал; у мягкой кисти — и место её волосков на оси хода). Два мазка, чьи рамки не
пересекаются, друг друга не видят — их можно считать разом. `Ядра` держит очередь мазков в порядке вызовов и отдаёт
мазок процессу, когда его рамка не пересекает ни одного более раннего мазка, который ещё не досчитан; порядок мазков,
что пересекаются, — прежний. Итог — те же байты всех полей холста и кистей, что на одном ядре, потому что каждый мазок
видит под собой ровно то, что видел бы в свой черёд.

Рамка мазка — не оценка заранее, а число самого мазка: отставание прядей вдоль хода и уход вбок в мазке нормально
распределены, формулой с запасом их не накрыть. Поэтому мазок идёт в процесс дважды: сперва — счёт до рамки (холста
не трогает; 7–14 % времени мазка), потом, когда рамка известна и свободна, — сам мазок на срезе холста по этой рамке.
Пока рамка мазка неизвестна, мазки после него не кладутся (их рамки считаются). Мазок, раньше которого в очереди
недосчитанных нет, ждать некого: он идёт в процесс один раз, на весь холст, — называет главному свою рамку и кладётся
дальше (так идут ходы по одному месту — ореол, подмалёвок внахлёст: второго счёта до рамки у них нет).

Что ещё мазок берёт не из рамки — и как это держится:
- кисть несёт подобранное прошлым мазком (`_остаток`): мазок той же кистью ждёт прошлого, если кисть между ними не
  вытерта (вытертая, с заданной грязью — не ждёт); счёт до рамки подобранного не берёт и не ждёт;
- мягкая кисть спрашивает, есть ли в слое сырое вообще (`мягкая.сырое_под`): ответ даётся мазку заранее, когда
  известны рамки всех более ранних мазков его слоя (до ответа мазок своей рамки не считает, а значит, и мазки после
  него не кладутся). «Да» — если в слое есть сырой пиксель-свидетель вне рамок всех мазков этого слоя, что стоят в
  очереди (им его не тронуть, а досчитанные все раньше этого мазка): свидетели берутся редкой сеткой по слою и
  убывают, когда на них ложится рамка нового мазка слоя. Свидетеля нет — мазок ждёт, пока досчитаются более ранние
  мазки слоя, и ответ — есть ли в слое сырой пиксель. По сырому слою она ещё до рамки смотрит сырое под волосками на
  оси хода: её счёт до рамки идёт на срезе холста по этой оси и ждёт более ранних мазков, чьи рамки ось пересекают;
- массивы слоя по надобности (`пропуск`, `текучая`) заводит только главный процесс: такой мазок считается в нём;
  новый слой или массив — процессы заводятся заново (им виден только холст, каким он был при их рождении);
- лента скотча (`Холст.скотч`, Нт-3): ход, чья рамка задевает рамку ленты своего слоя (`Лента.рамка` — с полем
  под затёк), пишет ленте затёк и меряет её кромку — он считается в главном процессе (у него ленты настоящие), в свой
  черёд в очереди: когда досчитаны более ранние мазки, чьи рамки он пересекает, и прошлый мазок его кисти. Рамку он
  называет на ядрах, как все; мазок, что шёл в процесс один раз, назвав такую рамку, там и стоп — до чтения и записи.
  Ходы вдали от лент — на ядрах (кромки ленты они не видят: её рельеф вне маски — ноль, затёк — только в её рамке).
  Лента легла или снята — до неё всё досчитано (`Холст._граница`), процессы заводятся заново: им видны ленты, как сейчас;
- слои лежат в общей памяти (анонимный mmap), процессы — ветвлением (fork); мазок в процессе видит только свою рамку
  (срезы массивов), и рамка, которую он назовёт, сверяется со срезом: вышла за него — ошибка, а не «почти равно».

Граница (`граница`, `досчитать`) — любое чтение или правка холста мимо мазка: до неё всё досчитано. Холст зовёт её сам
(`Холст._граница`, чтение массива слоя, чтение подобранного кистью). Память: как на одном ядре (слои — те же, общие) плюс
на каждый процесс рабочие массивы одного мазка; в очереди — точки не больше `ОЧЕРЕДЬ` мазков.
"""
import copy
import multiprocessing
import os
import pickle
import time
import traceback
import warnings
from multiprocessing import get_context
from multiprocessing.connection import wait

import numpy as np

from .paint import thin
from .tool import wet_field
from .tiles import along_grid

CEILING = 16            # процессов — не больше (правило машины)
QUEUE = 512           # мазков в очереди: дальше вызов мазка ждёт счёта
_GRID = 16             # px: шаг сетки, которой ищутся сырые пиксели-свидетели слоя
_WITNESSES = 256       # столько свидетелей держится на слой
STROKES_IN_MAIN = 48            # первые мазки холста — в главном процессе: короткий лист процессов не заводит
_PREVIOUS = '\0previous'   # поле кисти (`_остаток`, `_набрано`, `_баланс`), которого мазок не тронул
_NO = object()         # рамка мазка ещё не считана
_WAITS = object()        # мягкой кисти ещё не сказано, есть ли в слое сырое
_SLOTS = ('_color', '_coverage', '_thickness', '_wetness', '_grip', '_skip', '_runny')


def number_cores(cores=None):
    """Сколько процессов брать: число из вызова; None — переменная окружения `KIST_CORES`, без неё — ядра машины, не
    больше 16. 1 — счёт на одном ядре, как прежде."""
    if cores is None:
        cores = os.environ.get('KIST_CORES') or os.cpu_count() or 1
    cores = int(cores)
    if cores < 1:
        raise ValueError('ядра: число процессов от 1')
    return min(cores, CEILING)


def can():
    """Можно ли этому процессу заводить процессы счёта: потомку-демону (процесс пула) — нельзя, он считает сам."""
    return not multiprocessing.current_process().daemon


class TightRectangle(RuntimeError):
    """Мазок назвал рамку шире среза холста, который ему дан по его же рамке: на ядрах он не бит в бит."""


class _AtTape(Exception):
    """Мазок, что шёл в процесс один раз, назвал рамку у ленты скотча (Нт-3): стоп до чтения и записи, мазок — главному."""


class _Why(dict):
    """Словарь «почему пусто» мазка в процессе: рамку мазка (вне неё мазок холста не читает и не пишет) сверяет со срезом
    холста, как только мазок её назвал, — до первой записи. Шире среза — мазок бросается нетронутым."""

    def __init__(self, h_, at_):
        super().__init__()
        self.canvas = (h_.x0, h_.y0, h_.x0 + h_.width, h_.y0 + h_.height)
        self.cut = (at_.x0, at_.y0, at_.x0 + at_.width, at_.y0 + at_.height)

    def __setitem__(self, key, v):
        if key == 'frame':
            h_, with_ = self.canvas, self.cut
            r = (max(v[0], h_[0]), max(v[1], h_[1]), min(v[2], h_[2]), min(v[3], h_[3]))
            if r[2] > r[0] and r[3] > r[1] and (r[0] < with_[0] or r[1] < with_[1] or r[2] > with_[2] or r[3] > with_[3]):
                raise TightRectangle(f'рамка мазка {r} шире среза {with_}')
        super().__setitem__(key, v)


class _Sayframe(dict):
    """Словарь «почему пусто» мазка, что идёт в процессе один раз, без счёта до рамки заранее: рамку, как только мазок
    её назвал, — главному процессу (по ней он пустит мазки после этого), и мазок кладётся дальше."""

    def __init__(self, pipe, number, h_, layer):
        super().__init__()
        self.pipe, self.number, self.h_, self.layer = pipe, number, h_, layer

    def __setitem__(self, key, v):
        if key == 'frame':
            if at_tape(self.h_, self.layer, v):      # Нт-3: мазок у ленты — в главном; здесь стоп, до чтения и записи холста
                raise _AtTape(v)
            self.pipe.send_bytes(pickle.dumps({'number': self.number, 'frame': v, 'further': True}, pickle.HIGHEST_PROTOCOL))
        super().__setitem__(key, v)


def at_tape(h_, layer, r):
    """Нт-3: задевает ли рамка мазка r (x0, y0, x1, y1 холста) рамку ленты, что ловит мазки слоя `слой`."""
    if r is None or r is _NO or r[2] <= r[0] or r[3] <= r[1]:
        return False
    for l_ in h_.__dict__.get('_bands', ()):
        if l_.catches(layer):
            y0, y1, x0, x1 = l_.frame
            if r[0] < x1 and r[2] > x0 and r[1] < y1 and r[3] > y0:
                return True
    return False


class _Stroke:
    """Мазок очереди. рамка: `_НЕТ` — не считана; None — мазок кончился до рамки (холста не тронул); иначе — прямоугольник
    холста. до — что было на кисти перед мазком: подобранное или более ранний мазок очереди (тогда этот его ждёт);
    после — что на кисти после (когда досчитан). ось — у мягкой кисти по сырому: где её счёт до рамки читает холст."""
    __slots__ = ('queue', 'number', 'z_', 'layers', 'layer', 'brush', 'owner', 'until', 'after', 'wet_amount', 'axis', 'frame', 'frame_goes',
                 'goes', 'ready', 'response', 'label', 'mix', 'komu', 'main')      # мешают — более ранние недосчитанные мазки, чьи рамки пересекают эту; кому — кому мешает этот; главный — у ленты: считается в главном процессе (Нт-3)

    @property
    def waits_brush(self):
        return self.until if isinstance(self.until, _Stroke) and not self.until.ready else None


class Deferred:
    """Ответ `Холст.мазок` на ядрах: мазок принят (журнал, сид, счётчик — как на одном ядре), пиксели досчитаются
    позже. `взять()` — досчитать этот мазок и дать его ответ: записанный прямоугольник (x0, y0, x1, y1) или None
    (следа нет). Как кортеж — то же: `tuple(изм)`, `изм[0]`, `x0, y0, x1, y1 = изм`, `bool(изм)`, `изм == (…)`.
    Только `изм is None` не сработает: пустой мазок — `not изм` или `изм.взять() is None`."""
    __slots__ = ('_m_',)

    def __init__(self, m_):
        self._m_ = m_

    def take(self):
        m_ = self._m_
        while not m_.ready:
            m_.queue._accept()
        return m_.response['meas']

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        meas = self.take()                 # 3г (К-1): замер следа — `изм.цвет`, `изм.закрыто`… — досчитает этот мазок
        if meas is None:
            raise AttributeError(f'мазок не оставил следа: его ответ — None, поля «{name}» нет (проверка — `not изм`)')
        return getattr(meas, name)

    def __str__(self):
        return str(self.take())

    def _tuple(self):
        meas = self.take()
        if meas is None:
            raise TypeError('мазок не оставил следа: его ответ — None (проверка — `not изм` или `изм.взять() is None`)')
        return meas

    def __bool__(self):
        return self.take() is not None

    def __iter__(self):
        return iter(self._tuple())

    def __len__(self):
        return len(self._tuple())

    def __getitem__(self, i):
        return self._tuple()[i]

    def __eq__(self, other):
        if isinstance(other, Deferred):
            other = other.take()
        return self.take() == other

    def __ne__(self, other):
        return not self == other

    __hash__ = None

    def __repr__(self):
        return repr(self.take())


def _kind(h_, p_, layers, wet_amount, target):
    """Холст-срез: прямоугольник `п` холста `х` без копии — мазок на нём пишет прямо в общую память, но только здесь."""
    from .canvas import Canvas, Layer
    from .tiles import Tiles
    gy, gx = h_._region(p_)
    if gy.stop <= gy.start or gx.stop <= gx.start:
        # Рамка (ось) мимо холста — мазок холста не трогает, но идёт ради кисти. На одном ядре он идёт на целом холсте и
        # читает под волосками по маске «внутри холста» с индексом 0 вместо чужих мест; у пустого среза индекса 0 нет.
        # Срез — один пиксель холста у угла: волоски вне холста — вне и его, читается он только под маской, не пишется.
        y0, x0 = min(gy.start, h_.height - 1), min(gx.start, h_.width - 1)
        gy, gx = slice(y0, y0 + 1), slice(x0, x0 + 1)
    at_ = Canvas.__new__(Canvas)
    at_.__dict__.update(h_.__dict__)
    at_.x0, at_.y0 = h_.x0 + gx.start, h_.y0 + gy.start
    at_.width, at_.height = gx.stop - gx.start, gy.stop - gy.start
    at_._snapshots, at_._replays, at_.journal, at_._outside_journal, at_._quietly, at_.empties, at_._cores, at_._core_count = [], None, None, False, 1, {}, None, 1
    at_._hints = None
    at_._layers = {}
    for name in layers:
        with_ = h_._layers[name]
        n_ = Layer.__new__(Layer)
        for slot in _SLOTS:
            a = getattr(with_, slot, None)
            if a is not None:
                setattr(n_, slot, a.window(gy, gx) if isinstance(a, Tiles) else a[gy, gx])
        if name == target and wet_amount is not None:
            n_._wet = wet_amount
        at_._layers[name] = n_
    return at_


def _count(h_, task, pipe=None):
    """Счёт мазка по задаче (`Ядра._задача`) на срезе холста `х` — до рамки (ответ — рамка) или целиком (что стало с
    кистью). Идёт в процессе (`_работник`) и в главном — мазок у ленты скотча (Нт-3, труба None). Ответ — словарь."""
    from .canvas import _Frame, _Onlyframe
    number, to_frames, p_, layers, wet_amount, brush, z_ = pickle.loads(task)
    response = {'number': number, 'to_frames': to_frames}
    t0 = time.perf_counter()
    try:
        at_ = _kind(h_, p_, layers, wet_amount, z_['layer'])
        arrays = [(with_, slot, getattr(with_, slot, None)) for with_ in at_._layers.values() for slot in _SLOTS]
        why = _Onlyframe() if to_frames else _Sayframe(pipe, number, h_, z_['layer']) if p_ is None else _Why(h_, at_)
        brush._picked = brush._balance = _PREVIOUS
        with warnings.catch_warnings(record=True) as words:
            warnings.simplefilter('always')
            try:
                meas, _ = at_._put(z_, brush, why)
            except (_Frame, _AtTape) as e:
                response['frame'] = e.args[0]
                if isinstance(e, _AtTape):     # шёл один раз и назвал рамку у ленты: это был счёт до рамки, мазок — главному
                    response['to_frames'] = True
            else:
                for with_, slot, a in arrays:
                    if getattr(with_, slot, None) is not a:
                        raise TightRectangle(f'мазок завёл или подменил массив слоя «{slot}» в процессе')
                response.update(meas=meas, why=dict(why), left=wet_field(brush, '_left'), picked=wet_field(brush, '_picked'),
                             balance=wet_field(brush, '_balance'), words=[(str(w.message), w.category) for w in words])
    except BaseException as e:      # noqa: BLE001 — ошибка мазка идёт в главный процесс и звучит там
        response['error'] = (e if isinstance(e, (ValueError, TightRectangle)) else None, traceback.format_exc())
    response['sec'] = time.perf_counter() - t0       # сколько шёл счёт: для замеров очереди
    return response


def _worker(h_, pipe, foreign=()):
    """Процесс: берёт мазок и считает его на срезе холста — до рамки (отдаёт рамку) или целиком (отдаёт, что стало с
    кистью). Мазок, кончившийся до рамки, досчитан уже первым счётом."""
    for t_ in foreign:               # концы труб главного, взятые ветвлением: без них смерть главного видна как конец трубы
        t_.close()
    while True:
        try:
            task = pipe.recv_bytes()
        except (EOFError, OSError):
            return
        if task == b'':
            return
        response = _count(h_, task, pipe)
        try:
            pipe.send_bytes(pickle.dumps(response, pickle.HIGHEST_PROTOCOL))
        except (BrokenPipeError, OSError):
            return


class Cores:
    """Очередь мазков холста на ядрах. `мазок(запись, кисть, журнал)` — мазок, принятый холстом (`Холст._принять_мазок`):
    считается, когда дойдёт черёд; `граница()` — после неё холст и кисти — как после тех же мазков на одном ядре.
    Повтор журнала даёт холсту `_готово(метка, изм, слова)` — зовётся в порядке мазков, когда мазок досчитан (метка —
    `холст._метка` на миг вызова мазка, слова — предупреждения мазка, [(текст, вид)])."""

    def __init__(self, canvas, cores=None):
        self.h_ = canvas
        self.cores = number_cores(cores)
        self.pid = os.getpid()
        self._waiting = []           # мазки по порядку вызовов: не отданные и идущие; досчитанные с головы уходят
        self._processes = []       # [процесс, труба, мазок или None]
        self._signature = None      # слои и их массивы, какими их видят процессы
        self._bands = ()          # Нт-3: ленты скотча, какими их видят процессы
        self._number = 0
        self._wet_film = {}          # слой -> (ys, xs): сырые пиксели-свидетели, которых не тронул ни один мазок слоя с тех пор
        self._tail = {}          # id(кисти) -> последний её мазок в очереди
        self._brushes = {}         # id(кисти) -> сколько её мазков в очереди
        self._broken = None
        self.stroke_count = self.at_once = 0     # сколько мазков ушло процессам и сколько из них — когда уже шёл другой
        self.v_glavnom = 0               # Нт-3: сколько мазков у ленты посчитано в главном процессе из очереди

    # ------------------------------------------------------------ процессы
    def _layers_those_same(self):
        layers = self.h_._layers
        if len(layers) != len(self._signature):
            return False
        tapes = self.h_.__dict__.get('_bands', ())
        if len(tapes) != len(self._bands) or any(but_ is not b_ for but_, b_ in zip(tapes, self._bands)):
            return False                                  # Нт-3: лента легла или снята — процессам её не видно
        for (name, with_), (was, layer, arrays) in zip(layers.items(), self._signature):
            if name != was or with_ is not layer or any(getattr(with_, slot, None) is not a for slot, a in zip(_SLOTS, arrays)):
                return False
        return True

    def _release_processes(self):
        if self._processes:
            return
        from .canvas import _to_common
        for with_ in self.h_._layers.values():
            for slot in _SLOTS:
                a = getattr(with_, slot, None)
                if a is not None:
                    setattr(with_, slot, _to_common(a))
            with_._wait = self.border
        self._signature = [(name, with_, [getattr(with_, slot, None) for slot in _SLOTS]) for name, with_ in self.h_._layers.items()]
        self._bands = tuple(self.h_.__dict__.get('_bands', ()))
        medium = get_context('fork')
        for _ in range(self.cores):
            our, its = medium.Pipe()
            p_ = medium.Process(target=_worker, args=(self.h_, its, [z_[1] for z_ in self._processes] + [our]), daemon=True)
            p_.start()
            its.close()
            self._processes.append([p_, our, None])

    def _stop(self):
        for p_, pipe, _ in self._processes:
            try:
                pipe.send_bytes(b'')
            except (BrokenPipeError, OSError):
                pass
            pipe.close()
        for p_, _, _ in self._processes:
            p_.join(5)
            if p_.is_alive():
                p_.kill()
        self._processes = []

    # --------------------------------------------------------------- мазок
    def stroke(self, z_, brush, zh_=None):
        """Поставить принятый мазок в очередь. Ответ — `Отложенный`; мазок, посчитанный сразу (первые `С_МАЗКА`, при
        живом снимке, новый массив слоя), — его ответ как на одном ядре. Мазок у ленты скотча — в очереди, но считается
        в главном процессе, в свой черёд (Нт-3)."""
        h_ = self.h_
        if self._broken:
            raise RuntimeError(self._broken)
        self._number += 1
        layer = z_['layer']
        target = h_._layers[layer]
        _, turbidity, even_const, _ = thin(z_.get('thinner'), 0.0, getattr(z_['paints'], 'turbidity', 1.0), z_['even_const'], None)
        if (self._number <= STROKES_IN_MAIN or z_.get('alive') or h_._snapshots or (h_.x0, h_.y0, h_.width, h_.height) != (0, 0, h_.full_width, h_.full_height)
                or (turbidity < 1.0 and getattr(target, '_skip', None) is None)      # Г-1: разбавитель — тоже не кроющая и текучая
                or (even_const and getattr(target, '_runny', None) is None)):
            return self._self(z_, brush, zh_)                 # новый массив слоя, снимок холста — в главном; Д-1: и ход живой краской — он начинает с остатка прошлого хода кисти, идёт по порядку
        if self._processes and not self._layers_those_same():     # новый слой или массив: процессам он не виден — завести их заново
            self.compute(leave=True)
            self._stop()
        until = wet_field(brush, '_left')
        if isinstance(until, _Stroke) and until.queue is not self:
            until = brush._left                           # кисть с недосчитанным мазком другого холста: досчитать его
        m_ = _Stroke()
        m_.queue, m_.number, m_.z_, m_.layer, m_.label = self, self._number, z_, layer, h_.__dict__.get('_mark')
        m_.layers = tuple(h_._layers)
        m_.frame, m_.frame_goes, m_.goes, m_.ready, m_.response, m_.after, m_.wet_amount, m_.axis = _NO, False, False, False, None, None, None, None
        m_.mix, m_.komu, m_.main = set(), [], False
        if getattr(brush, 'border', 0.0) > 0.0 and brush.shape != 'palette_knife':        # мягкая: есть ли в слое сырое вообще — ответ позже
            m_.wet_amount = _WAITS
        m_.until = until
        m_.owner = brush
        m_.brush = copy.copy(brush)                  # кисть как она есть на этом вызове; подобранное — перед счётом
        m_.brush.__dict__.pop('_waits_cores', None)
        m_.brush._left = _PREVIOUS
        brush._left = m_                          # до счёта: «что останется после этого мазка»
        brush.__dict__['_waits_cores'] = self
        self._tail[id(brush)] = m_
        self._brushes[id(brush)] = self._brushes.get(id(brush), 0) + 1
        if zh_ is not None:
            zh_.after_stroke(brush)
        self._waiting.append(m_)
        self._distribute()
        while len(self._waiting) >= QUEUE:
            self._accept()
        return Deferred(m_)

    def _wet_whether(self, i):
        """Ответить мягкой кисти мазка `_ждут[i]`, есть ли в его слое сырое на его черёд (шапка модуля). Ответ: дан ли."""
        m_, h_ = self._waiting[i], self.h_
        layer = m_.layer
        earlier = [d_ for d_ in self._waiting[:i] if d_.layer == layer and not d_.ready]
        if any(d_.frame is _NO for d_ in earlier):      # рамки более ранних мазков слоя ещё не все известны: свидетели под ними не сняты
            return False
        with_ = self._wet_film.get(layer)
        w = h_._layers[layer]._wetness
        if with_ is None or not len(with_[0]):
            ys, xs = np.nonzero(np.array(w[::_GRID, ::_GRID]))      # копия: под рамками недосчитанных мазков слой сейчас пишется
            ys, xs = ys * _GRID, xs * _GRID
            for d_ in self._waiting:                      # под рамкой мазка слоя из очереди — ещё пишется или будет: не свидетель
                if d_.layer == layer and d_.frame is not _NO and d_.frame is not None and not (d_.ready and d_.number < m_.number) and len(ys):
                    r = d_.frame
                    outside = (xs < r[0]) | (xs >= r[2]) | (ys < r[1]) | (ys >= r[3])
                    ys, xs = ys[outside], xs[outside]
            step = len(ys) // _WITNESSES + 1
            with_ = self._wet_film[layer] = (ys[::step], xs[::step])
        if len(with_[0]):
            m_.wet_amount = True
        elif earlier:                                  # свидетеля нет: ждать, пока более ранние мазки слоя досчитаются
            return False
        else:                                         # все мазки слоя до этого досчитаны, после него — не клались: слой как на его черёд
            m_.wet_amount = bool(w.any())
        if m_.wet_amount:                                    # по сырому мягкая кисть до рамки читает холст под волосками на оси хода
            from .path import _path
            k_ = m_.brush.v_pikselyah(h_.px_on_mm)
            path = _path(m_.z_['points'], k_, np.random.default_rng(m_.z_['seed']))
            r = 0.5 * float(k_.width) + 1.0
            m_.axis = (max(int(np.floor(path['x'].min() - r)), 0), max(int(np.floor(path['y'].min() - r)), 0),
                     min(int(np.ceil(path['x'].max() + r)) + 1, h_.width), min(int(np.ceil(path['y'].max() + r)) + 1, h_.height))
            if m_.axis[2] <= m_.axis[0] or m_.axis[3] <= m_.axis[1]:
                m_.axis = (0, 0, 0, 0)
        return True

    def _link(self, m_):
        """Рамка мазка стала известна: кто из более ранних недосчитанных ему мешает, кому из более поздних мешает он;
        сырые свидетели слоя под рамкой — сняты."""
        r = m_.frame
        m_.main = at_tape(self.h_, m_.layer, r)        # Нт-3: у ленты — считать в главном процессе (ему ленты видны настоящие)
        with_ = self._wet_film.get(m_.layer)
        if with_ is not None and len(with_[0]):
            outside = (with_[1] < r[0]) | (with_[1] >= r[2]) | (with_[0] < r[1]) | (with_[0] >= r[3])
            self._wet_film[m_.layer] = (with_[0][outside], with_[1][outside])
        if r[2] <= r[0] or r[3] <= r[1]:
            return
        r = along_grid(r)                  # 2в: мазки, что идут разом, плиток полей не делят (плитку заводит тот, кто в неё пишет)
        earlier = True
        for d_ in self._waiting:
            if d_ is m_:
                earlier = False
                continue
            q = d_.frame
            if d_.ready or q is _NO or q is None:
                continue
            q = along_grid(q)
            if q[0] < r[2] and q[2] > r[0] and q[1] < r[3] and q[3] > r[1]:
                if earlier:
                    m_.mix.add(d_)
                    d_.komu.append(m_)
                else:
                    d_.mix.add(m_)
                    m_.komu.append(d_)

    def _self(self, z_, brush, zh_):
        """Мазок в главном процессе, как на одном ядре (до него всё досчитано)."""
        self.compute(leave=True)
        h_ = self.h_
        ready = h_.__dict__.get('_ready')
        why = {}
        try:
            with warnings.catch_warnings(record=True) as words:
                warnings.simplefilter('always')
                try:
                    meas, k_ = h_._put(z_, brush, why)
                finally:
                    if zh_ is not None:
                        zh_.after_stroke(brush)
                from .canvas import write_frame
                write_frame(h_, why.get('frame'))
                h_._account_empty(meas, z_['points'], k_, z_['opacity'], z_['load'], why, z_=z_)
        finally:
            self._wet_film.clear()
        if ready is not None:
            ready(h_.__dict__.get('_mark'), meas, [(w.message, w.category) for w in words])
        else:
            for w in words:
                warnings.warn(w.message, w.category, stacklevel=4)
        return meas

    def _task(self, m_, to_frames):
        brush = m_.brush
        if to_frames:
            p_ = m_.axis if m_.axis is not None else (0, 0, 0, 0)
            syroe_do = _PREVIOUS
        else:
            p_ = None if m_.frame is _NO else m_.frame       # рамка не считана: мазок идёт один раз, на весь холст
            syroe_do = m_.until.after if isinstance(m_.until, _Stroke) else m_.until
        brush._left = syroe_do
        return pickle.dumps((m_.number, to_frames, p_, m_.layers, m_.wet_amount, brush, m_.z_), pickle.HIGHEST_PROTOCOL)

    def _distribute(self):
        """Отдать работу: процессам (`_отдать`), а мазок у ленты, чей черёд настал, — посчитать здесь (Нт-3); после него
        процессам — снова. Ответ — сколько мазков посчитано здесь."""
        here = 0
        while True:
            self._give()
            m_ = self._to_main()
            if m_ is None:
                return here
            self.in_main(m_)
            here += 1

    def _to_main(self):
        """Нт-3: мазок у ленты, которому пора в главном процессе: рамки всех более ранних недосчитанных известны, ни одна
        его рамку не пересекает, прошлый мазок его кисти досчитан. Нет такого — None."""
        for m_ in self._waiting:
            if m_.ready:
                continue
            if m_.frame is _NO:                       # дальше рамки известны не у всех
                return None
            if m_.main and not m_.goes and not m_.mix and m_.waits_brush is None:
                return m_
        return None

    def in_main(self, m_):
        """Нт-3: мазок у ленты — здесь, тем же счётом, что в процессе (`_счёт` на срезе по его рамке), но ленты холста —
        настоящие: затёк и кромку он пишет им. Ответ идёт, как от процесса."""
        m_.goes = True
        self.v_glavnom += 1
        self._response(m_, _count(self.h_, self._task(m_, False)))

    def _give(self):
        """Отдать свободным процессам работу: счёт до рамки — мазкам по порядку; мазок — тому, чья рамка известна, как и
        рамки всех более ранних недосчитанных, и ни одной из них не пересекает (мазок у ленты — не им, Нт-3)."""
        if not self._waiting:
            return
        if not self._processes:
            self._release_processes()
        free = [z_ for z_ in self._processes if z_[2] is None]
        if not free:
            return
        wait = self._waiting
        n = len(wait)
        known = n                                   # до этого места очереди рамки всех недосчитанных известны
        wait_response = set()
        for i, m_ in enumerate(wait):
            if m_.ready or m_.frame is not _NO:
                continue
            if known == n:
                known = i
            if m_.frame_goes:
                continue
            if m_.wet_amount is _WAITS and (m_.layer in wait_response or not self._wet_whether(i)):      # ответы мягким кистям слоя — по порядку
                wait_response.add(m_.layer)
                continue
            if m_.axis is not None:                      # читает холст по оси хода: все раньше него — с рамками, и ось свободна
                if known != i:
                    continue
                resp_ = m_.axis
                if any(not d_.ready and d_.frame is not None and d_.frame[0] < resp_[2] and d_.frame[2] > resp_[0] and d_.frame[1] < resp_[3]
                       and d_.frame[3] > resp_[1] for d_ in wait[:i]):
                    continue
            z_ = free.pop()
            if all(d_.ready for d_ in wait[:i]):         # раньше него недосчитанных нет: сразу весь мазок, рамку скажет по дороге
                z_[1].send_bytes(self._task(m_, False))
                self.stroke_count += 1
                self.at_once += any(d_[2] is not None and not d_[2].frame_goes for d_ in self._processes)
                z_[2], m_.goes, m_.frame_goes = m_, True, True
            else:
                z_[1].send_bytes(self._task(m_, True))
                z_[2], m_.frame_goes = m_, True
            if not free:
                return
        for i in range(known):
            m_ = wait[i]
            if m_.ready or m_.goes or m_.mix or m_.frame is None or m_.main or m_.waits_brush is not None:
                continue
            z_ = free.pop()
            z_[1].send_bytes(self._task(m_, False))
            self.stroke_count += 1
            self.at_once += any(d_[2] is not None and not d_[2].frame_goes for d_ in self._processes)
            z_[2], m_.goes = m_, True
            if not free:
                return

    def _computed(self, m_):
        """Мазок досчитан: что осталось на кисти — кисти (если после него её не трогали) и журналу."""
        resp_ = m_.response['left']
        if isinstance(resp_, str) and resp_ == _PREVIOUS:
            resp_ = m_.until.after if isinstance(m_.until, _Stroke) else m_.until
        m_.after, m_.goes, m_.ready = resp_, False, True
        for d_ in m_.komu:
            d_.mix.discard(m_)
        m_.komu = []
        owner = m_.owner
        if wet_field(owner, '_left') is m_:
            owner._left = resp_
        zh_ = getattr(self.h_, 'journal', None)
        if zh_ is not None:
            zh_.computed(owner, m_, resp_)
        if self._tail.get(id(owner)) is m_:
            del self._tail[id(owner)]

    def _accept(self):
        """Дождаться ответа процесса: рамка мазка или досчитанный мазок; сказать `готово` по порядку."""
        if self._broken:
            raise RuntimeError(self._broken)
        go = {z_[1]: z_ for z_ in self._processes if z_[2] is not None}
        if not go:
            was = len(self._waiting)
            self._output()                             # Нт-3: мазок у ленты, посчитанный здесь, мог досчитать голову очереди
            here = self._distribute()
            go = {z_[1]: z_ for z_ in self._processes if z_[2] is not None}
            if not go:
                if not here and len(self._waiting) == was:
                    raise RuntimeError('ядра: очередь стоит — мазки ждут, а ни один не идёт')
                self._output()
                return
        for pipe in (wait(list(go)) if go else ()):
            z_ = go[pipe]
            m_ = z_[2]
            try:
                response = pickle.loads(pipe.recv_bytes())
            except (EOFError, OSError):
                self._broken = f'ядра: процесс мазка {m_.number} умер (память?) — холст недосчитан; писать заново с ядра=1'
                self._stop()
                raise RuntimeError(self._broken) from None
            if not response.get('further'):
                z_[2] = None
            self._response(m_, response)
        self._output()
        if self._distribute():                            # Нт-3: посчитанное здесь — сразу по порядку
            self._output()

    def _response(self, m_, response):
        """Ответ счёта мазка (процесса или главного): рамка, досчитанный мазок или ошибка."""
        h_ = self.h_
        if response.get('further'):                        # мазок, что идёт один раз, назвал рамку и кладётся дальше
            r = response['frame']
            r = (max(r[0], 0), max(r[1], 0), min(r[2], h_.width), min(r[3], h_.height))
            m_.frame, m_.frame_goes = (r if r[2] > r[0] and r[3] > r[1] else (0, 0, 0, 0)), False
            self._link(m_)
            return
        if 'error' in response:
            e, trace = response['error']
            m_.frame, m_.frame_goes, m_.goes, m_.main = None, False, False, False       # мазок с ошибкой следа не оставил: дальше очередь идёт без него
            m_.response = dict(meas=None, why={}, left=_PREVIOUS, picked=_PREVIOUS, balance=_PREVIOUS, words=[], error=True)
            if isinstance(e, TightRectangle):
                self._broken = f'{e}: на ядрах этот лист не бит в бит — считать с ядра=1 и сказать Движку'
                self._stop()
                raise TightRectangle(self._broken) from None
            if e is not None:
                e.label = m_.label
                if m_.label is None:           # письмо из Python: ошибка звучит позже вызова мазка — сказать, какого
                    e.args = (f'{e} — это мазок № {m_.number} холста (слой «{m_.layer}»), он считался на ядрах, ошибка звучит позже '
                              'его вызова; с Холст(…, ядра=1) — сразу на нём',) + e.args[1:]
                raise e
            self._broken = f'ядра: мазок {m_.number} упал в процессе:\n{trace}'
            self._stop()
            raise RuntimeError(self._broken)
        if response['to_frames']:
            if m_.goes:                                # Нт-3: мазок, что шёл один раз, встал у ленты — он не ушёл процессу, а был счётом до рамки
                self.stroke_count -= 1
            m_.frame_goes = m_.goes = False
            if 'frame' in response:
                r = response['frame']
                r = (max(r[0], 0), max(r[1], 0), min(r[2], h_.width), min(r[3], h_.height))
                m_.frame = r if r[2] > r[0] and r[3] > r[1] else (0, 0, 0, 0)
                self._link(m_)
            else:                                 # мазок кончился до рамки: холста не тронул, досчитан
                m_.frame, m_.response = None, response
        else:
            if m_.frame is _NO:                   # шёл один раз и кончился до рамки: холста не тронул
                m_.frame, m_.frame_goes = None, False
            m_.response = response
            self._computed(m_)

    def _output(self):
        """Досчитанные с головы очереди — холсту и кистям, по порядку мазков: `готово`, рамка, пустой ли след."""
        h_ = self.h_
        for m_ in self._waiting:                          # кончившиеся до рамки: досчитаны, когда досчитан прошлый мазок их кисти
            if not m_.ready and m_.frame is None and m_.response is not None and m_.waits_brush is None:
                self._computed(m_)
        ready = h_.__dict__.get('_ready')
        while self._waiting and self._waiting[0].ready:
            m_ = self._waiting.pop(0)
            resp_ = m_.response
            self._brushes[id(m_.owner)] -= 1
            if not self._brushes[id(m_.owner)]:           # мазков этой кисти в очереди больше нет
                del self._brushes[id(m_.owner)]
                if m_.owner.__dict__.get('_waits_cores') is self:
                    del m_.owner.__dict__['_waits_cores']
            for field in ('picked', 'balance'):       # что мазок оставил в кисти помимо остатка — в порядке вызовов
                if not (isinstance(resp_[field], str) and resp_[field] == _PREVIOUS):
                    setattr(m_.owner, '_' + field, resp_[field])
            if resp_.get('error'):
                continue
            if h_.__dict__.get('_frames') is not None:     # К-3: рамка мазка — повтору, по метке строки, в порядке мазков
                from .canvas import write_frame
                label, h_._mark = h_.__dict__.get('_mark'), m_.label
                write_frame(h_, None if m_.frame is None or m_.frame is _NO else m_.frame)
                h_._mark = label
            k_ = m_.brush.v_pikselyah(h_.px_on_mm)
            with warnings.catch_warnings(record=True) as words:
                warnings.simplefilter('always')
                h_._account_empty(resp_['meas'], m_.z_['points'], k_, m_.z_['opacity'], m_.z_['load'], resp_['why'], z_=m_.z_, at_once=False)
            words = list(resp_['words']) + [(w.message, w.category) for w in words]
            if ready is not None:
                ready(m_.label, resp_['meas'], words)
            else:
                for text, kind in words:
                    warnings.warn(text, kind, stacklevel=5)     # из `_выдать` под `_принять`: место — то же, что прежде

    def k_kisti(self, brush):
        """Досчитать мазки этой кисти: её подобранное, набранное и баланс — как после них на одном ядре."""
        if os.getpid() != self.pid:
            raise RuntimeError('кисть в процессе-потомке: при ветвлении её мазки ещё считались — до ветвления звать х.досчитать()')
        while self._brushes.get(id(brush)):          # набранное и баланс идут кисти по порядку вызовов: до её последнего мазка
            self._accept()
        if brush.__dict__.get('_waits_cores') is self:
            del brush.__dict__['_waits_cores']

    def compute(self, leave=False):
        """Все мазки очереди досчитаны, кисти — со своим остатком. оставить=False — и процессы остановлены (заведутся
        со следующим мазком)."""
        while self._waiting:
            self._accept()
        if not leave:
            self._stop()

    close = compute

    def compute_region(self, frame):
        """Рм-4 (глаз руки, `Холст._под_рукой`): досчитаны мазки очереди, чьи рамки (по сетке плиток) задевают
        прямоугольник `рамка` (x0, y0, x1, y1) или ещё не считаны; остальные считаются дальше. После этого место можно
        читать сырыми полями слоёв (`слой._покрытие[…]`; свойство `слой.покрытие` досчитало бы всю очередь)."""
        if os.getpid() != self.pid:
            return self.border()
        r = along_grid(tuple(int(v) for v in frame))

        def hinders(m_):
            q = m_.frame
            if m_.ready or q is None:
                return False
            if q is _NO:
                return True
            q = along_grid(q)
            return q[0] < r[2] and q[2] > r[0] and q[1] < r[3] and q[3] > r[1]
        while any(hinders(m_) for m_ in self._waiting):
            self._accept()

    def border(self):
        """Перед тем, что читает или правит холст мимо мазка (картинка, массив слоя, сушка, снятие, сохранение): всё
        досчитано, счёт сырого слоёв забыт."""
        if os.getpid() != self.pid:
            if self._waiting:
                raise RuntimeError('холст в процессе-потомке: при ветвлении у родителя были недосчитанные мазки — до '
                                   'ветвления звать х.досчитать()')
            return
        if self._waiting:
            self.compute(leave=True)
        if self._wet_film:
            self._wet_film.clear()
