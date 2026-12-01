"""Кисть как инструмент: пресет, нагрузка, набранная краска; разбор цвета из вызова."""
import json
import os
from dataclasses import dataclass, fields, asdict

import numpy as np

from .fast import clamp



from .numbers import _HALF_FILM, _DRY
from . import numbers as CH_

LOADS = {'wipe_down': 0.10, 'normal': 0.28, 'impasto_paint': 0.90, 'dry': _DRY[0]}   # 'сухая' (п. 10, инструмент 2) — полупустая кисть: `укладка`, `числа._СУХАЯ`


def scale_thickness(width):
    """Узкая кисть несёт меньше: толщина плёнки идёт как ширина в степени 0,8 (1 при 40 px). У кисти уже
    `_ПОЛ_ПЛЁНКИ` px (п. 10) плёнка дальше не тоньшает: тонкая кисть кладёт краску кончиком, слой у неё как у кисти
    этой ширины, иначе след в 3–6 px по сырому тонет в лежащей краске."""
    return (max(float(width), _HALF_FILM) / (40.0 * CH_._MM)) ** 0.8      # Д-8: 40 px и пол — px холста 8 px/мм (`мм.в_мм`)


def _after_strokes(k_, field):
    """Поле кисти, которое пишет мазок: если мазки этой кисти ещё считаются на ядрах — сперва досчитать их."""
    d_ = k_.__dict__
    waits = d_.get('_waits_cores')
    if waits is not None:
        waits.k_kisti(k_)
    return d_.get(field + '·')


def wet_field(k_, field):
    """То же поле как лежит, без досчёта мазков на ядрах (в нём может стоять метка мазка очереди) — для `ядра.py` и журнала."""
    return k_.__dict__.get(field + '·')


@dataclass
class Brush:
    name: str = 'brush'
    shape: str = 'flat'            # 'плоская' | 'круглая' | 'мастихин'
    width: float = 32.0              # px, ширина следа при полном нажиме
    load: object = 'normal'      # 'протирка' | 'обычная' | 'пастозная' или число: толщина плёнки при ширине 40 px
    thickness: float = 1.0              # множитель к толщине от нагрузки (оставлен от версии 1)
    step: float = 2.5                  # px между ведущими волосками (шаг борозд), в среднем
    irregularity_step: float = 0.46     # разброс шага (лог-нормальный); 0 — гребёнка
    rows: int = 3                     # рядов ворса: больше — мельче борозды (задние ряды заглаживают)
    spread_lengths: float = 0.34        # на какую долю нажима короткая прядь касается позже длинной
    spread_stiffness: float = 0.45   # разброс нажима кончиков: от него глубина борозд разная
    supply: float = 14.0               # на сколько ширин кисти хватает краски
    viscosity: float = 0.6             # 0..1: глубина борозд, сгусток на отрыве, падение отдачи на скорости
    pick_share: float = 0.5               # 0..1: какую долю сырой краски под собой берёт волосок
    hiding: float = 1.0         # >1 — кроет более тонким слоем
    lag: float = 0.55          # поворот плоской кисти отстаёт на столько ширин пути
    flattening: float = 0.5       # доля ширины следа при нулевом нажиме
    clumps: float = 0.6               # 0..1: насколько пряди живут врозь (просветы, разная длина хвостов)
    spread_tone: float = 1.0         # недомешанная краска: 1 — соседние пряди расходятся на 3–6 уровней светлоты
    tone_brushes: float = 0.0            # 11а/11в: 0 (умолчание) — среднее тона по кисти равно набранной краске; 1 — вся порция ещё и светлее или темнее набранной (σ 7 %, до 17 %), просить явно
    dryness: float = 0.0              # сдвиг порога сухой кисти: 0 — нагруженная, 0.3 — полусухая
    roller: float = 0.6                # валик с одной стороны пастозного мазка и сгусток на отрыве
    carry: float = 1.0                # на сколько ширин кисть несёт подобранную краску
    vagrants: float = 0.0              # (не используется в версии 2; оставлен, чтобы читались старые пресеты)
    touch: float = 1.0              # плоская кисть: 1 — плашмя (вся ширина и при лёгком нажиме), 0 — на ребре/уголке
    width_mm: object = None          # п. 9: ширина в мм — тогда `ширина` берётся из неё по px_на_мм холста; None — в px
    step_mm: object = None             # п. 9: шаг ведущих волосков в мм; None — `шаг` в px (не масштабируется)
    point: float = 1.0               # п. 12: узкая кисть (до 12 px, к 16 px сходит на нет) собрана в острый кончик: след идёт за нажимом, концы клином (травинка, линия); 0 — щетина в обойме: и узкая лежит плашмя всей шириной, серия ходов внахлёст сходится в массу (пресет `плоская`)
    irregularity_supply: float = 1.0    # К8.3: насколько краска на волоске лежит неровно вдоль хода (`борозда.неровный_запас`): щетина — 1; мягкий длинный волос лайнера набирает её ровно — след не рвётся и не худеет на сотне px
    border: float = 0.0                # п. 10, инструмент 4: мягкая кисть — доля ширины с каждого бока, где волос к краю пучка короче, реже и беднее краской (`мягкая.py`); 0 — щетина, как было
    tuft_mm: object = None           # Д-7: толщина пучка плоской, мм: на ребре (`касание` 0) след — полоса этой толщины; None — по ширине кисти (`укладка.толщина_пучка`: 0,225 ширины, 0,5–3 мм); 0 — толщины нет (как до Д-7)
    tufts: float = 0.0             # К-14б: доля ширины кисти без волоса (0–0,9): ворс стоит пучками, между ними пусто — ход кладёт не полосу, а линии пучков, у каждого своя длина, нагрузка и жёсткость (веерная, растрёпанная); 0 — сплошной ворс, как было
    tuft_ridges: float = 1.0              # К-14б: сколько гребней ворса в пучке в среднем (работает с `просветы`): 1 — пучок в один гребень, линия шириной в `шаг`; 4 — клок старой кисти
    fan: float = 0.0                 # К-14б: ворс разложен веером — кончики стоят дугой: середина кисти выдаётся за края на эту долю ширины (веерная — 0,15–0,25); начало и конец следа и отпечаток тычка идут дугой; 0 — кончики в линию, как было

    def __setattr__(self, name, v):
        """Правка поля кисти (`к.разброс_тона = 0.3`) — только известного: опечатка — ошибка с ближайшим именем (Е-7), а не
        новый атрибут, которого не видят ни мазок, ни журнал. Своё (`_остаток`, `_краска`…) — с подчёркиванием."""
        if not name.startswith('_') and name not in _FIELDS_BRUSHES:
            raise AttributeError(f'кисть: {hint(name, _FIELDS_BRUSHES)} (поля — `python -m кисть.справка кисть`)')
        object.__setattr__(self, name, v)

    # 2б: что мазок оставляет в кисти (подобранное, набранное, баланс). Мазок на ядрах (`ядра.py`) досчитывается позже
    # вызова: чтение такого поля сперва досчитывает мазки этой кисти — снаружи кисть всегда та же, что на одном ядре
    _left = property(lambda self: _after_strokes(self, '_left'), lambda self, v: self.__dict__.__setitem__('_left·', v))
    _picked = property(lambda self: _after_strokes(self, '_picked'), lambda self, v: self.__dict__.__setitem__('_loaded·', v))
    _balance = property(lambda self: _after_strokes(self, '_balance'), lambda self, v: self.__dict__.__setitem__('_balance·', v))

    def __post_init__(self):
        self._left = None          # что осталось на кончиках после прошлого мазка: (K/S по местам, есть ли)
        self._paint = None           # набранная краска: (список (линейный RGB, доля), раскладка)
        self._pick = None            # как её набрали: (цвет вызова, раскладка, тот же объект _краска) — для журнала (А-1)

    # ---------------------------------------------------------------- файлы
    @classmethod
    def from_file(cls, path, **replacements):
        if not os.path.exists(path):
            nearby = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), path)
            if os.path.exists(nearby):
                path = nearby
        with open(path, encoding='utf-8') as f:
            d_ = json.load(f)
        d_.update(replacements)
        return cls.from_dict(d_)

    @classmethod
    def from_dict(cls, d_):
        names = {f.name for f in fields(cls)}
        excess = set(d_) - names
        if excess:
            raise ValueError('неизвестные параметры кисти: ' + '; '.join(hint(l_, names) for l_ in sorted(excess)))
        return cls(**d_)

    def v_fail(self, path):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)

    def with_(self, **replacements):
        """Копия кисти с другими параметрами. Копия чистая: подобранная краска не переходит."""
        d_ = asdict(self)
        d_.update(replacements)
        return type(self).from_dict(d_)

    # ------------------------------------------------------- краска на кисти
    def wipe(self):
        """Вытереть кисть о тряпку: следующий мазок начнётся чистой краской (подобранного на кончиках нет). У кисти с
        живой краской (Д-1, `набрать(цвет, количество)`) тряпка снимает и краску: с кончиков — всю, из ворса — большую
        часть (`числа._ЗАГРУЗКА`): следующий ход — бедный, протиркой."""
        self._left = None
        self.__dict__['_wipes'] = self.__dict__.get('_wipes', 0) + 1     # для журнала: вытерли после хода (Нт-4, хвост Нт-3)
        kr = self._paint
        if isinstance(kr, Loaded):
            self._change(kr.after('wipe', kr.supply * CH_._LOAD[1], kr.drop * 0.0))
        return self

    def wash(self):
        """Д-1: промыть кисть — чистая и пустая: ни подобранного, ни набранной краски; мазок без цвета — после `набрать`."""
        self._left = self._paint = self._pick = None
        self._washed = True              # для журнала: следующий набор живой краски — после промывки (строка "rinse")
        return self

    def pick(self, color, amount=None, layout='bands'):
        """Взять краску (sRGB 0..255 или список [(rgb, доля), ...]) поверх того, что осталось на кончиках.
        Мазок без цвета (`цвет=None`) пишет набранной.

        количество (Д-1) — сколько краски взято, в долях полной кисти: 1 — кисть полна, 0,5 — половина. Полная кисть —
        один и тот же объём краски, каким бы ходом её ни клали (Д-1-2; свежая кисть хода с цветом в вызове набрана со
        случаем хода — вокруг того же объёма). С количеством краска на кисти живая: ход без цвета тратит её, следующий начинается с
        остатка — кисть пустеет от хода к ходу, след беднеет и рвётся; сколько осталось — `к.осталось` и поле ответа
        мазка `осталось`. None — как было: кисть полна на каждом ходе. Имя замеса палитры — `х.набрать(к, 'name', …)`."""
        from .paint import v_lineinyi
        if isinstance(amount, str):       # прежний вызов `набрать(цвет, 'смесь')`: второй довод был раскладкой
            amount, layout = None, amount
        pair = (parse_color(color, v_lineinyi), layout)
        if amount is not None:
            q = float(amount)
            if not 0.0 < q <= 1.0:
                raise ValueError(f'набрать: количество {amount} — доля полной кисти, больше 0 и не больше 1 (None — кисть полна на каждом ходе)')
            pair = Loaded(pair, np.full(CH_._BASKETS, q), np.full(CH_._BASKETS, min(q / CH_._LOAD[0], 1.0)),
                            ((('rinse',),) if self.__dict__.get('_washed') and self._left is None else ()) + (('load', q),))
        self.__dict__.pop('_washed', None)
        self._paint = pair
        self._pick = (color, layout, self._paint)
        return self

    @property
    def remaining(self):
        """Д-1: сколько набранной краски осталось в ворсе, в долях полной кисти (0–1); None — краска не живая
        (`набрать` без количества: кисть полна на каждом ходе) или не набрана."""
        kr = self._paint
        return round(float(kr.supply.mean()), 4) if isinstance(kr, Loaded) else None

    def _change(self, new_drop):
        """Д-1: то, что на кисти, стало другим (ход потратил, тряпка сняла) — набор остаётся тем же набором."""
        if self._pick is not None and self._pick[2] is self._paint:
            self._pick = (self._pick[0], self._pick[1], new_drop)
        self._paint = new_drop

    def _remember(self, spots, coef_drop):
        """Что осталось на кончиках — в память кисти (следующий мазок начнётся с этого). места — место гребня поперёк
        кисти в долях ширины (−0,5…0,5), кс_капли — K/S капель гребней. Перенесено из `укладка.py` как было."""
        from .numbers import _BASKETS
        spot = clamp(((spots + 0.5) * _BASKETS).astype(np.intp), 0, _BASKETS - 1)
        coef_drop = np.asarray(coef_drop, np.float64)       # Е-3: `np.bincount` — те же суммы в том же порядке, что `np.add.at`
        C = coef_drop.shape[1]
        ks_ost = np.bincount((spot[:, None] * C + np.arange(C)).ravel(), coef_drop.ravel(), _BASKETS * C).reshape(_BASKETS, C)
        est_ost = np.bincount(spot, None, _BASKETS).astype(np.float64)
        empty = est_ost == 0
        if empty.any():
            near = np.abs(np.arange(_BASKETS)[:, None] - np.nonzero(~empty)[0][None, :]).argmin(axis=1)
            ks_ost[empty] = ks_ost[~empty][near[empty]]
            est_ost[empty] = est_ost[~empty][near[empty]]
        self._left = (ks_ost / est_ost[:, None], np.ones(_BASKETS))

    def copy(self):
        """Копия с тем, что на кисти (подобранное, набранное): мазок копией не пачкает эту кисть (проба, процессы)."""
        import copy
        n_ = self.with_()
        n_._left = copy.deepcopy(self._left)
        n_._paint = copy.deepcopy(self._paint)
        if self._pick is not None and self._pick[2] is self._paint:
            n_._pick = (self._pick[0], self._pick[1], n_._paint)
        return n_

    def v_pikselyah(self, px_on_mm):
        """Кисть в пикселях холста с масштабом px_на_мм (п. 9). Без размеров в мм — она сама; иначе — копия
        с `ширина` и `шаг` в px и с тем же, что на кончиках (что подобрала копия, `Холст.мазок` вернёт сюда)."""
        if self.width_mm is None and self.step_mm is None:
            return self
        if px_on_mm is None:
            raise ValueError('кисть в мм: у холста не задан px_на_мм')
        z_ = {'width_mm': None, 'step_mm': None}
        if self.width_mm is not None:
            z_['width'] = float(self.width_mm) * float(px_on_mm)
        if self.step_mm is not None:
            z_['step'] = float(self.step_mm) * float(px_on_mm)
        n_ = self.with_(**z_)
        n_._left, n_._paint = self._left, self._paint      # Д-1: и живая краска — та же (`Загрузка`)
        return n_

    def dirty(self):
        return self._left is not None

    def thickness_film(self, load=None):
        """Толщина плёнки полного мазка этой кистью, единицы h."""
        n_ = self.load if load is None else load
        if isinstance(n_, str):
            if n_ not in LOADS:
                raise ValueError(f'нагрузка: {sorted(LOADS)} или число, а не {n_!r}')
            n_ = LOADS[n_]
        # п. 10: пол плёнки — для тонкой краски (не толще «обычной»); пастозная у узкой кисти идёт по ширине, как раньше
        along_width = (max(float(self.width), CH_._MM) / (40.0 * CH_._MM)) ** 0.8
        return float(self.thickness) * max(float(n_) * along_width, min(float(n_), LOADS['normal']) * scale_thickness(self.width))

    def picked_up(self, load=None):
        """П. 13в: насколько кисть набрана — сама нагрузка числом (с множителем `толщина`). У кисти от `_ПОЛ_ПЛЁНКИ` px и
        у тонкой краски (до «обычной») это то же, что плёнка в долях `масштаб_толщины`; у густой краски на кисти уже —
        больше: плёнку узкая кисть кладёт тоньше, а набрана так же полно, как широкая."""
        n_ = self.load if load is None else load
        return float(self.thickness) * float(LOADS[n_] if isinstance(n_, str) else n_)


_FIELDS_BRUSHES = frozenset(f.name for f in fields(Brush))


def hint(name, known):
    """Е-7: «нет поля lvel, может быть level?» — ближайшее известное имя, если оно есть."""
    import difflib
    b_ = difflib.get_close_matches(str(name), sorted(known), n=1, cutoff=0.6)
    return f'нет поля {name}' + (f', может быть {b_[0]}?' if b_ else '')


def _number(v):
    return isinstance(v, (int, float, np.integer, np.floating))


def parse_color(color, v_lineinyi):
    """Одна краска (r, g, b) или список [(rgb, доля), ...] -> список (линейный RGB (3,), доля), доли в сумме 1."""
    c_ = list(color)
    if len(c_) == 0:
        raise ValueError('цвет: пусто')
    if _number(c_[0]):
        if len(c_) != 3:
            raise ValueError('цвет: нужны три числа (r, g, b) или список [(rgb, доля), ...]')
        paints = _with_kind([(np.asarray(v_lineinyi(c_), dtype=np.float64), 1.0)], [getattr(color, 'turbidity', 1.0)])
        if getattr(color, 'kind', None) == 'medium':
            paints.medium = True          # Ф-2: плёнка без пигмента — недомеса прядей у неё нет (`Холст._положить`)
        return paints
    paints, turbid, medium = [], [], []
    for src in c_:
        eh = list(src)
        if len(eh) == 2 and not _number(eh[0]):
            rgb, share = eh
        elif len(eh) == 4:
            rgb, share = eh[:3], eh[3]
        elif len(eh) == 3:
            rgb, share = src, 1.0         # долг Нт-5: краска без доли — сама (`Краска` с видом), не список чисел
        else:
            raise ValueError('цвет: элемент списка — (rgb, доля), [r, g, b, доля] или [r, g, b]')
        if float(share) > 0:
            paints.append((np.asarray(v_lineinyi(list(rgb)), dtype=np.float64), float(share)))
            turbid.append(getattr(rgb, 'turbidity', 1.0))
            medium.append(getattr(rgb, 'kind', None) == 'medium')
    if not paints:
        raise ValueError('цвет: все доли нулевые')
    total = sum(d_ for _, d_ in paints)
    paints = _with_kind([(c, d_ / total) for c, d_ in paints], turbid)
    if any(medium):
        paints.without_pigment = tuple(medium)  # Нт-5: медиум в наборе — `набор.намешать` берёт его разбавителем, не белой краской
    return paints


class Loaded(tuple):
    """Д-1: живая краска на кисти — та же пара (краски, раскладка), что `Кисть._краска`, и сколько её: запас — краска в
    ворсе по местам поперёк кисти (`_КОРЗИН` мест), капля — на кончиках; обе — в долях объёма полной кисти
    (`укладка._полная_кисть`: от хода и его случая не зависит, Д-1-2). Ход без цвета начинает с них и оставляет новые (`укладка._с_загрузки`, `_в_загрузку`). дела — что с кистью
    делали после последнего хода (для журнала): ('load', количество), ('wipe',); от — с какой загрузки они начаты."""

    def __new__(cls, pair, supply=None, drop=None, deeds=(), from2=None):
        resp_ = tuple.__new__(cls, pair)
        if supply is not None:
            resp_.supply, resp_.drop, resp_.deeds, resp_.from2 = np.asarray(supply, np.float64), np.asarray(drop, np.float64), tuple(deeds), from2
        return resp_

    def after(self, case, supply, drop):
        """Та же краска с другим количеством. дело None — ход (дела с чистого листа), иначе — имя дела кисти."""
        if case is None:
            return Loaded(tuple(self), supply, drop)
        return Loaded(tuple(self), supply, drop, self.deeds + ((case,),), self.from2 if self.deeds else self)

    def __deepcopy__(self, memo):
        import copy
        return Loaded(copy.deepcopy(tuple(self), memo), self.supply.copy(), self.drop.copy(), self.deeds, None)


class _Paints(list):
    """Краски набора с видом (п. 10, инструмент 3): `мутность` — средняя по долям (набор на кисти мешается в одну плёнку)."""


def _with_kind(paints, turbid):
    if all(m >= 1.0 for m in turbid):
        return paints                       # кроющие — как было, простой список
    k_ = _Paints(paints)
    k_.turbidity = float(sum(m * d_ for m, (_, d_) in zip(turbid, paints)))
    return k_
