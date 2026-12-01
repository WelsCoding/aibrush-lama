"""Зерно холста (версия 3, пункт 5б): рельеф грунта — полотняное переплетение нитей.

Не картинка и не текстура поверх: карта высоты, которая считается из нитей. Нить основы идёт сверху вниз, нить утка —
слева направо; на каждом перекрестье одна лежит поверх другой, через раз. Нити не по линейке: шаг гуляет (нить
то ближе к соседке, то дальше), у каждой своя толщина, и вдоль нити она меняется (утолщения пряжи). Грунт залил
впадины не до конца: остались бугорки нитей и ямки между ними.

`Зерно.высота(x0, y0, x1, y1)` — высота грунта в единицах толщины h (0 — дно ямки, `глубина` — верх самой толстой
нити) в прямоугольнике холста. Считается от координат холста: у участка и у холста целиком — одно и то же.
Кто им пользуется: `Холст.рельеф` (свет по зерну), `укладка.положить_мазок` (полупустая кисть кладёт на бугорки,
волосок проскакивает на гребне нити — тем же путём, что на гребне лежащей краски). Числа — `числа._ЗЕРНО`.
"""
import numpy as np

from .fast import clamp

from .numbers import _FIBRES, _GRAIN, _OVERLOAD, _BREAKTHROUGH, _DRY, _DRY_RIDGE
from .strands import _noise

_THREADS = 4096     # свойства нитей повторяются через столько нитей (холст в 2,5 м при шаге 0,6 мм)


class Grain:
    __slots__ = ('step', 'depth', 'seed', '_waves', '_threads')

    def __init__(self, step_px, depth, seed=0):
        """шаг_px — шаг нити в px; глубина — в единицах h (верх нити над дном ямки)."""
        self.step, self.depth, self.seed = float(step_px), float(depth), int(seed)
        if self.step < 2.0:
            raise ValueError(f'зерно: шаг нити {self.step:.2f} px — мельче 2 px на холсте его нет')
        rng = np.random.default_rng([5_061, self.seed])
        # шаг гуляет: поперёк нитей — на 7–30 шагов, вдоль нити — на 40–120 (нить почти прямая)
        self._waves = [(rng.uniform(7.0, 30.0, 4), rng.uniform(40.0, 120.0, 4), rng.uniform(0.0, 6.2832, (2, 4)))
                       for _ in range(2)]
        # у каждой нити своя толщина; вдоль нити — утолщения пряжи: своя длина волны и фаза
        self._threads = [(np.exp(_GRAIN[2] * clamp(rng.standard_normal(_THREADS), -2.0, 2.0)), rng.uniform(6.0, 22.0, _THREADS),
                       rng.uniform(0.0, 6.2832, _THREADS), rng.uniform(-1.0, 1.0, _THREADS)) for _ in range(2)]

    def height(self, x0, y0, x1, y1):
        """Высота грунта (y1 - y0, x1 - x0), float32, единицы h."""
        x = (np.arange(x0, x1, dtype=np.float64) + 0.5)[None, :] / self.step
        y = (np.arange(y0, y1, dtype=np.float64) + 0.5)[:, None] / self.step
        spot = []
        for (across, along, phases), (a, b) in zip(self._waves, ((x, y), (y, x))):
            shift = 0.0
            for k in range(4):
                shift = shift + np.sin(6.2832 * a / across[k] + phases[0, k]) * np.sin(6.2832 * b / along[k] + phases[1, k] + 1.3 * k)
            spot.append(a + _GRAIN[3] * shift)
        U, V = spot
        iu, iv = np.floor(U).astype(np.intp), np.floor(V).astype(np.intp)
        fu, fv = U - iu - 0.5, V - iv - 0.5
        above = np.where((iu + iv) % 2 == 0, 1.0, -1.0)      # основа поверх утка — через раз
        z = None
        for (thick, wave, phase, weight), i, across, along, length, sign in (
                (self._threads[0], iu % _THREADS, fu, fv, V, above), (self._threads[1], iv % _THREADS, fv, fu, U, -above)):
            t_ = thick[i] * (1.0 + _GRAIN[4] * weight[i] * np.sin(6.2832 * length / wave[i] + phase[i]))
            t = clamp(np.abs(across) / (0.5 * clamp(_GRAIN[5] * t_, 0.5, 1.0)), 0.0, 1.0)
            thread = np.cos(1.5708 * t) ** 2 * t_ * (0.5 + 0.5 * sign * np.cos(3.1416 * along))
            z = thread if z is None else np.maximum(z, thread)
        return (clamp(z / (1.0 + 2.0 * _GRAIN[2]), 0.0, 1.0) * self.depth).astype(np.float32)

    def filled_area(self, height, thickness):
        """Зерно под лежащей краской: тонкая плёнка идёт по нитям, толстая заливает ямки. высота и толщина — h."""
        return height * np.exp(-thickness / (_GRAIN[6] * self.depth))


def _blur(a, raz):
    """Размытие [1 2 1]/4 по обеим осям, раз проходов; за краем — крайнее значение."""
    for _ in range(raz):
        q = np.pad(a, 1, mode='edge')
        a = 0.25 * q[:-2, 1:-1] + 0.5 * q[1:-1, 1:-1] + 0.25 * q[2:, 1:-1]
        q = np.pad(a, 1, mode='edge')
        a = 0.25 * q[1:-1, :-2] + 0.5 * q[1:-1, 1:-1] + 0.25 * q[1:-1, 2:]
    return a


def _blur0(a, raz):
    """Как `укладка._размыть`: [1 2 1]/4 по обеим осям, за краем — ноль."""
    for _ in range(raz):
        q = np.pad(a, 1)
        a = 0.25 * q[:-2, 1:-1] + 0.5 * q[1:-1, 1:-1] + 0.25 * q[2:, 1:-1]
        q = np.pad(a, 1)
        a = 0.25 * q[1:-1, :-2] + 0.5 * q[1:-1, 1:-1] + 0.25 * q[1:-1, 2:]
    return a


def _tops(hr, mt):
    """К6, вторая доделка: до чего достаёт ворс лёгкой руки на лежащем рельефе hр — по холсту, а не по пути волоска.
    Верх — место не ниже своего окружения: кончик волоска не тоньше полутора пикселей (высота под ним — средняя,
    `_СУХАЯ_ГРЕБЕНЬ[10]` проходов [1 2 1]/4), лежит он на том, что вокруг (среднее на ±5 px, `[7]` проходов), и кладёт,
    где высота под ним не ниже этого среднего на `[8]` местного размаха рельефа (четыре σ высоты вокруг; не мельче
    `[12]` плёнки); переход «достаёт — не достаёт» — `[14]` размаха. Прежде верхом был самый высокий гребень на ±8 px пути:
    из двух-трёх гребней в окне краску брал один, который — менялось от волоска к волоску, и кусок на гребне был
    порезан поперёк. Теперь каждый гребень, что выше своего окружения, — верх, во всю свою длину. По ровному (размах
    мельче `[12]` плёнки) ворс лежит всюду. Ответ: достаёт (≤ 1; ниже нуля — не достаёт, тем глубже) и верх (0–1)."""
    G_ = _DRY_RIDGE
    around = _blur(hr, int(G_[7]))
    span = 4.0 * np.sqrt(_blur((hr - around) ** 2, 2 * int(G_[7])))       # от ложбины до верха — четыре σ
    share = clamp(((_blur(hr, int(G_[10])) - around) / np.maximum(span, G_[12] * mt) - G_[8]) / G_[14], -8.0, 1.0)
    even_const = clamp(2.0 - span / (G_[12] * mt), 0.0, 1.0)
    return share + even_const * (1.0 - share), clamp(share, 0.0, 1.0) * (1.0 - even_const)


def _pulls(a, falloff):
    """Рельеф под волоском вдоль хода (N, nm): с бугорка волосок сходит не обрывом — краску тянет за бугорок."""
    slope = falloff * np.arange(len(a))[:, None]
    return np.maximum.accumulate(a + slope, axis=0) - slope


def _threads(a):
    """Волосок — нить в 1–1,5 px: соседние выборки профиля (N, nm) идут вместе; размах — единица."""
    q = np.pad(a, ((0, 0), (1, 1)), mode='edge')
    a = 0.25 * q[:, :-2] + 0.5 * q[:, 1:-1] + 0.25 * q[:, 2:]
    return a / max(float(a.std()), 1e-6)


class _Strands:
    """Ворс полупустой кисти склеен краской в прядки разной толщины (v3.22): соседние волоски в прядке — одной длины,
    с одной краской, встают и уходят вместе; до грунта достаёт или не достаёт прядка целиком. Прядка сходится к острию:
    волоски у её края короче середины — между прядками просвет, и шире он у тех, что едва достают.
    `номер` (nm,) — прядка выборки профиля, `число` — сколько их, `край` (nm,) — место в прядке: 0 — середина, 1 — край."""
    __slots__ = ('number', 'count', 'edge')

    def __init__(self, rng, nm, step, wider=1.0):
        widths = np.maximum(wider * _DRY[25] * (nm * step / 24.0) ** 0.5 * np.exp(_DRY[26] * rng.standard_normal(nm + 1)), 1.5) / step     # в выборках профиля
        edges = np.cumsum(widths) - rng.random() * widths[0]
        i = np.arange(nm) + 0.5
        self.number = np.searchsorted(edges, i)
        self.count = int(self.number[-1]) + 1
        self.edge = clamp(np.abs(i - (edges[self.number] - 0.5 * widths[self.number])) / (0.5 * widths[self.number]), 0.0, 1.0)

    def owns(self, rng, n=1, scale=None):
        """Свойство прядки по выборкам (n, nm), разброс ~1: одно на прядку; масштаб — гуляет вдоль хода (в отсчётах пути)."""
        v = rng.standard_normal((1, self.count)) if scale is None else _noise(rng, n, self.count, scale)
        return v[:, self.number]


class Tears:
    """Что рвёт след гребня мельче самого гребня — по выборкам профиля (N, nm), в долях полной капли: бугорки и ямки
    нитей грунта (п. 5б) и, у полупустой кисти, краска на отдельных волосках (п. 10, инструмент 2). Закон тот же, что
    у рельефа лежащей краски в `положить_мазок`: гребень кладёт там, где капля с добавкой выше порога."""

    def __init__(self, along_samples, ic, with_, steepness, dry, rng, strand_clumps=None, on_hair=None):
        self.strand_clumps = strand_clumps
        # v3.24: на_ворсе (N, nm) — та часть по_выборкам, что от краски на волосках полупустой кисти: её капля не заливает
        self.ms, self.ks, self.rvetsya_s = on_hair, (None if on_hair is None else on_hair[ic]), (None if on_hair is None else np.zeros((len(ic), with_.nr)))
        self.m_, self.k_, self.g_, self.nr, self.steepness, self.dry, self.rng = along_samples, along_samples[ic], with_.ridge_center, with_.nr, steepness, dry, rng
        self.count = np.maximum(np.bincount(with_.ridge_center, minlength=with_.nr), 1)
        self.until, self.tears, self.lays = (np.empty((len(ic), with_.nr)) for _ in range(3))
        self.along_ridges, self.on_ridge, self.breakthrough, self.fibres, self.thicker, self.top, self.middle, self.reaches, self.touched_flag = False, None, False, 0.0, 1.0, None, None, None, None
        self.charge = _DRY[2] / _OVERLOAD if dry else 1.0      # полупустая кисть набрана не полной

    def drop(self, full_brush):
        """Капля на кончиках, когда кисть села: у полной кисти — полная, у полупустой — что осталось, у гребня своё."""
        if not self.dry:
            return full_brush.copy()
        picked = np.exp(0.25 * self.rng.standard_normal(self.nr))
        if self.middle is not None:
            picked = picked ** _FIBRES[13] * self.middle      # К6: расчёсанная кисть набрана ровнее, и больше — серединой обоймы
        self.picked = _DRY[1] * picked / picked.mean()     # кисть набрана одна: гребни богаче и беднее вокруг её среднего
        return full_brush * self.picked

    def serves(self, drop_share, left, behind_step, step):
        """Полупустая кисть: сколько краски идёт из ворса на кончик (nr,). Ворс отжат — каплю он не наливает: кончик
        мокр не больше самого ворса, и подаётся только то, что легло. На посадке кисть не богаче, чем в ходе; пустеет
        она по тому, что положила, а не по пройденному пути. остаток — заряд гребня в долях набранного."""
        # v3.28: к редкому гребню краска идёт по смоченным волоскам ровно (`по_зерну`) — его кончик сохнет позже: когда в
        # ворсе осталась доля `_СУХАЯ[39]` от той, с которой сохнут соседи
        target = self.picked * np.minimum(left / (_DRY[17] * (1.0 if self.jerks is None else np.where(self.jerks < 1.0, _DRY[39], 1.0))), 1.0)      # кончик сохнет, когда ворс отдал половину
        # v3.24: за шаг переноса ворс подаёт не больше, чем кончику недостаёт (за_шаг — сколько он подал бы, в долях полной
        # капли). У кисти 12 px капля мала против шага, и подача её переливала: кончик полупустой кисти шёл с полной
        # каплей — первые 50–110 px хода ложились лентой полной кисти («плита», проверка Приёмки 71)
        # v3.24: краска идёт из отжатого ворса на кончик не разом: за px пути — доля `_СУХАЯ[33]` того, чего кончику недостаёт.
        # Гребень, что кладёт сплошь, отдаёт быстрее, чем ворс подаёт, — его кончик сохнет до просветов за первые px, а не
        # когда опустеет запас всей кисти; гребень, что кладёт прядками, ворс успевает кормить. шаг — px пути
        return clamp((target - drop_share) * min(_DRY[33] * step, 1.0) / np.maximum(behind_step, 0.08), 0.0, 1.0) * (left > 0.0)

    def feeds(self, uneven):
        """v3.28: запас гребней вдоль хода (Nc, nr, вокруг единицы) у полупустой кисти: к редкому гребню краска подходит
        без рывков — комки запаса у него слабее, `_СУХАЯ[37]` прежнего (какие гребни — `по_зерну`)."""
        return uneven if self.jerks is None else 1.0 + (uneven - 1.0) * self.jerks[None, :]

    @staticmethod
    def supply(along_ridges, halfwidth):
        """v3.23: запас полупустой кисти. Кисть отжата о палитру вся: краски в ней набрано, сколько сказано, — от пряди
        к пряди запас ходит, но в сумме по кисти он один. Иначе у кисти в четыре пряди запас целиком гулял от мазка к
        мазку вдвое, и ход, где у холста оказались богатые пряди, к концу не редел."""
        return along_ridges / np.average(along_ridges, weights=halfwidth)

    def shares(self, charge, capacity, step):
        """v3.23: ворс в одной обойме — краска расходится по соседним гребням, а не по всей кисти разом: что сосед отдал,
        то у него убыло. Гребень, что кладёт сплошь, пустеет сам и тянет из ближних; до дальнего края широкой кисти его
        расход не доходит. заряд (nr,) — в долях запаса, ёмкость (nr,) — сколько краски в полном запасе гребня, шаг — px
        пути; сумма заряд·ёмкость не меняется."""
        if not self.dry or len(charge) < 2:
            return charge
        stream = min(_DRY[32] * step, 0.33) * (charge[:-1] - charge[1:]) * np.minimum(capacity[:-1], capacity[1:])
        paint = charge * capacity
        paint[:-1] -= stream
        paint[1:] += stream
        return paint / capacity

    def ridge_center(self, c, m, tears, drop_share):
        """Шаг переноса c: m (nr,) — сытость гребня до порога; ответ — доля ширины гребня, что кладёт краску."""
        dry_state, tears = tears, tears * (1.0 if self.along_ridges else clamp(_GRAIN[8] - drop_share, _GRAIN[9], 1.0))       # полная капля затекает и в ямку; п. 13, "ridges": лёгкая рука каплю в ложбину не вдавливает
        self.until[c], self.tears[c] = m, tears
        additive = self.k_[c] * tears[self.g_]
        if self.ks is not None:
            # v3.24: в ямку грунта капля затекает, а пустую прядку не наполняет: краска на ворсе своя у каждой прядки, и
            # богатый гребень кладёт теми же прядками с просветами, а не лентой (плита в начале хода 12 px)
            self.rvetsya_s[c] = dry_state - tears
            additive = additive + self.ks[c] * self.rvetsya_s[c][self.g_]
        self.lays[c] = np.bincount(self.g_, clamp((m[self.g_] + additive) * self.steepness, 0.0, 1.0), self.nr) / self.count
        return self.lays[c].copy()

    def s_grebnya(self):
        """П. 13: во сколько раз толще кладёт выборка профиля (N, nm) полупустой кисти на гребне лежащей краски."""
        return 1.0 if self.on_ridge is None else 1.0 + _DRY_RIDGE[0] * self.on_ridge

    def hangs(self, drop_share):
        """Сгусток на отрыве: на полупустом кончике капля не висит — краска держится в ворсе."""
        return clamp((drop_share - _DRY[14]) / max(1.0 - _DRY[14], 1e-6), 0.0, 1.0) if self.dry else 1.0

    def hair_single(self, filled, touch_values, x, X, Y, ds, p, curvature, W):
        """Полупустая кисть: что кладёт выборка профиля (N, nm) — волосок, а не гребень целиком. Гребень касается холста
        по-прежнему (кас_м, x — место выборки в гребне); волосок кладёт краску, пока идёт по холсту: где кончик стоит
        (посадка — ворс ещё не потянуло), слой не копится.
        v3.21: волоски разной длины. Севшая под лёгкой рукой кисть стоит на кончиках самых длинных — до грунта достают
        не все; остальные ложатся, когда ворс потащило и согнуло (изгиб (N,): 0 — кисть только села, 1 — её протащило
        на ширину; считается на длину ворса `_СУХАЯ[24]`) или когда руку прижали (p). Волосок у порога касается то и дело: вдоль хода его держит то сосед, то
        бугорок краски. Отпечаток севшей кисти и её подъём рваны, как тело хода: кромка посадки и отрыва — по волоску."""
        goes = clamp(np.hypot(np.gradient(X, axis=0), np.gradient(Y, axis=0)) / ds, 0.0, 1.0)
        S_ = _DRY
        # v3.22: длина — у прядки, а не у волоска: соседи в прядке достают до грунта вместе; к краю прядки волоски короче
        p_ = self.strand_clumps
        length = S_[27] * p_.owns(self.rng) + S_[28] * (p_.edge ** 2 - 0.4)[None, :] + S_[29] * _threads(self.rng.standard_normal((1, x.shape[0])))
        # рука держит кисть по её же ворсу: среднее и разброс длин — у кисти свои, сколько прядок ни вышло
        self.length = (length - length.mean()) / max(float(length.std()), 1e-6)          # короче среднего — больше нуля
        u_poroga = (S_[20] + self.fibres * (_FIBRES[2] - S_[20])) / ds      # К6: расчёсанный ворс идёт ровно — волосок у порога касается и уходит на длине дорожки, а не то и дело
        undershoot = S_[19] * (0.8 * self.length + 0.6 * (S_[27] * p_.owns(self.rng, len(p), u_poroga)
                                                     + S_[29] * _threads(_noise(self.rng, len(p), x.shape[0], u_poroga))))
        curvature = 1.0 - (1.0 - curvature) ** (W / S_[24])                # ворс сгибает ход в длину ворса, а не в ширину кисти
        z = clamp((p[:, None] * (1.0 + S_[21] * curvature[:, None]) - S_[18] - undershoot) / S_[22] + 0.5, 0.0, 1.0)
        return clamp((touch_values * 1.2 - x[None, :]) * 10.0, 0.0, 1.0) * filled * goes * (z * z * (3.0 - 2.0 * z))

    def randomly(self, landing_map, p, ds, W):
        """Посадка и подъём плоской кисти (`пряди._посадка`, (N, nm)) по волоску: короткий волосок встаёт позже соседа и
        уходит раньше — на долю ширины хода; кромка посадки не линия по обойме."""
        k = np.rint(_DRY[23] * W * clamp(0.5 + 0.5 * self.length[0], 0.0, 1.5) / ds).astype(np.intp)
        i = np.arange(len(p))[:, None]
        i = np.where(i <= int(np.argmax(p)), i - k[None, :], i + k[None, :])
        return landing_map[clamp(i, 0, len(p) - 1), np.arange(len(k))[None, :]]

    def filled(self, touch_map, Full, i0, i1, f0, f1, g_):
        """После переноса: насколько выборка профиля заполнена (N, nm) — краска на бугорке нити и на полном волоске,
        ямка и пустой волосок под тем же гребнем пропущены. Сыт — что гребни положили (с обрывами набора и края)."""
        mul = Full / np.maximum(self.lays, 1e-9)
        additive = self.m_ * (self.tears[i0] * f0 + self.tears[i1] * f1)[:, g_]
        if self.ms is not None:
            additive = additive + self.ms * (self.rvetsya_s[i0] * f0 + self.rvetsya_s[i1] * f1)[:, g_]
        saturated = clamp(((self.until[i0] * f0 + self.until[i1] * f1)[:, g_] + additive) * self.steepness * (_DRY[34] + self.fibres * (_FIBRES[9] - _DRY[34]) if self.dry else 1.0), 0.0, 1.0)
        if self.dry:
            # полупустая кисть: волосок кладёт столько, сколько на нём краски сверх порога, — тон в пятне идёт от плотного
            # к тонкому, пятно начинается и кончается у каждого волоска в своём месте (гребень целиком не гаснет)
            # v3.26: толщина растёт с краской волоска полого (`_СУХАЯ[34]`), а не насыщается у самого порога: тон в клочке
            # и вдоль хода ходит, плоской ленты одним тоном нет
            saturated = clamp((saturated - _DRY[15]) / (1.0 - _DRY[15]), 0.0, 1.0)      # дымки под порогом волосок не оставляет
            return saturated * (2.0 - saturated) * clamp(mul[i0] * f0 + mul[i1] * f1, 0.0, 1.0)[:, g_]
        response = touch_map[:, g_] * np.sqrt(saturated * clamp(mul[i0] * f0 + mul[i1] * f1, 0.0, 1.0)[:, g_])
        if self.top is not None:
            # К6, "ridges": верх лежащего гребня поднят к ворсу — его задевают и те волоски гребня кисти, что до ровного
            # места под лёгкой рукой не достают: кусок на гребне сплошной, полосами своих прядей кисть его не режет
            self.touched_flag = np.where(touch_map[:, g_] > 0.0, self.top * clamp(4.0 * saturated, 0.0, 1.0), 0.0)
            response = np.maximum(response, self.touched_flag)
        return response

    def ridge(self, filled, x):
        """Доля выборки профиля (N, nm), что кладёт, у кисти с краской: бедный гребень кисти кладёт серединой (x — место
        выборки в гребне). К6, "ridges": верх лежащего гребня задевает каждый волосок, что над ним прошёл, — и у края
        гребня кисти: кусок на верху сплошной во всю длину верха, а не штрихами по серединам прядей кисти."""
        mask = clamp((filled * 1.2 - x[None, :]) * 10.0, 0.0, 1.0)
        return mask if self.top is None else np.maximum(mask, clamp(self.touched_flag * _DRY_RIDGE[11], 0.0, 1.0))

    def reached_mask(self, V):
        """К6, "ridges": плёнка следа на холсте (рамка мазка) — только там, докуда ворс лёгкой руки достаёт (`_верхи`)."""
        return V if self.reaches is None else V * self.reaches


def at_edge(u, W, apart=False):
    """К6: 0 — середина обоймы, 1 — самый край. Краёв у кисти два, и меряются они по-разному.
    Где краски меньше — `_ВОЛОКНА[5]` ширины кисти с каждой стороны: кисть отжата о палитру, и середина обоймы
    держит краску у кисти любой ширины.
    Где ворс расходится (врозь) — та же доля у кисти 48 px, а с шириной идёт с её корнем, как само волокно
    (`_ВОЛОКНА[10]`): волокон в этом краю у узкой кисти столько же, сколько у широкой, — кисть 24 px рвёт край
    тремя-четырьмя волокнами, а не одной кромкой. Но в середине обоймы, где краска держится, ворс сомкнут и врозь не
    идёт, сколько бы волокон ни насчитал край: расходиться он начинает за серединой, на ширине одного волокна. Без
    этого у кисти 24 px краем была вся ширина, и середина хода выходила полой (вторая доделка К6)."""
    from_middles = np.abs(u) - (0.5 - _FIBRES[5]) * W
    if not apart:
        return clamp(from_middles / (_FIBRES[5] * W), 0.0, 1.0)
    fibre = _FIBRES[10] * (W / 48.0) ** 0.5
    zone = min(_FIBRES[5] * 48.0 * (W / 48.0) ** 0.5, 0.5 * W)
    return clamp((np.abs(u) - (0.5 * W - zone)) / zone, 0.0, 1.0) * clamp(from_middles / fibre, 0.0, 1.0)


def _fibres(f, hairs, short, rng, with_, n, ds):
    """К6, поле "fibers" (f, 0–1): краска на ворсе полупустой кисти расчёсана вдоль волоска. Кисть отжата о палитру и
    протянута: в середине обоймы ворс сомкнут и держит краску — тело хода плотное; к краям кисти ворс расходится, и
    краски на нём меньше — там кладут отдельные прядки и волоски. На волоске краска лежит не короткими комками, а
    длинной дорожкой (`_ВОЛОКНА[2]` px и длиннее): волосок кладёт нить, пока на нём краска есть, и кончается в своём
    месте — просветы между нитями вытянуты по ходу. Короткие комки остаются долей `_ВОЛОКНА[0]`. Свой поток случая:
    без поля ворс тот же."""
    V_ = _FIBRES
    rng = np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0])
    k = max(int(round(V_[10] * (with_.W / 48.0) ** 0.5 * with_.nm / with_.W)), 1)       # волокно — пучок волосков в `_ВОЛОКНА[10]` px у кисти 48 px, идёт с корнем из ширины, как прядка

    def tufts(a):
        q = np.cumsum(np.pad(a, ((0, 0), (k, k - 1)), mode='wrap'), axis=1)
        a = (q[:, k:] - q[:, :-k])[:, :a.shape[1]]
        return a / max(float(a.std()), 1e-6)
    track = tufts(_noise(rng, n, with_.nm, V_[2] / ds))
    own = tufts(rng.standard_normal((1, with_.nm)))
    apart = at_edge(with_.u, with_.W, True)[None, :]
    body = V_[3] - (V_[3] + V_[4]) * at_edge(with_.u, with_.W)[None, :] ** V_[6]
    return hairs - f * (1.0 - V_[0]) * short + f * (V_[1] * (1.0 + V_[14] * apart) * track + V_[7] * own * (V_[8] + (1.0 - V_[8]) * apart) + body - V_[16] * _without_hair(rng, with_))


def _without_hair(rng, with_):
    """К6, третья доделка: где между разошедшимися волокнами ворса нет — по выборкам профиля (1, nm): 1 — щель,
    меньше нуля — волокно, собравшее краску. У края обоймы ворс расходится не поодиночке: краска стягивает волоски в
    волокна, и между волокнами остаётся место, где ворса нет вовсе, — краска туда не ложится, сколько бы её ни несли
    соседи. Без этого два соседних волокна с краской сливались в полосу, и край кисти 24 px шёл кромкой.
    Волокно стоит в своей клетке: ширина клетки — волокно `_ВОЛОКНА[10]` и щель при нём, от клетки к клетке ходит.
    В середине обоймы (где краска держится, `_у_края`) ворс сомкнут: у клетки, что задевает середину хотя бы боком,
    щели нет. За серединой щель раскрывается на ширине одного волокна до доли клетки `_ВОЛОКНА[15]`: ворс либо
    сомкнут, либо разошёлся. Стянутые волоски несут свою краску в волокно: оно богаче на `_ВОЛОКНА[17]` полной капли
    на единицу пустой доли — за сплошным телом хода кладут отдельные нити, а не кромка."""
    V_ = _FIBRES
    fibre = V_[10] * (with_.W / 48.0) ** 0.5
    widths = fibre / (1.0 - V_[15]) * np.exp(0.25 * rng.standard_normal(int(2.0 * with_.W / fibre) + 4))
    edges = np.cumsum(widths) - rng.random() * widths[0] - 0.5 * with_.W
    i = np.minimum(np.searchsorted(edges, with_.u), len(edges) - 1)
    axis = edges[i] - 0.5 * widths[i]
    empty = V_[15] * clamp((np.abs(axis) - 0.5 * widths[i] - (0.5 - V_[5]) * with_.W) / fibre, 0.0, 1.0)     # одна на волокно
    from_sides = (0.5 * widths[i] * (1.0 - empty) - np.abs(with_.u - axis)) / (with_.W / with_.nm)      # в выборках профиля: меньше нуля — щель
    slit = clamp(0.5 - from_sides, 0.0, 1.0) * clamp(empty * widths[i] / (with_.W / with_.nm), 0.0, 1.0)      # щель уже выборки — её доля; сомкнутый ворс — без щели
    return (slit - V_[17] / V_[16] * empty)[None, :]


def along_grain(grain, half_empty, rng, with_, X, Y, frame, ho, mt, H, p, ic, ds, steepness, tone_drop, uneven, along_ridges=None, neighbouring=None, breakthrough=False, fibres=None):
    """Для `положить_мазок`: (Рвёт или None, перепад, неровн — запас гребней вдоль хода, у полупустой кисти с ровно
    кормленными гребнями, `Рвёт.кормит`). зерно — `Холст._зерно_под` или None; рамка — прямоугольник мазка
    на холсте; hо — толщина краски своего слоя в нём; перепад — рельеф лежащей краски в толщинах плёнки (или None):
    к нему добавляется зерно — волосок на гребне нити проскакивает, как на гребне краски (`борозда._проскок`)."""
    m_ = jerks = on_ridge = top = reaches = None
    sticky = hr = None
    if (half_empty or along_ridges or breakthrough) and neighbouring is not None:
        # п. 13: полупустая кисть (и кисть с краской при "ridges") идёт по рельефу всей лежащей краски — и других слоёв
        layers = neighbouring()                                     # (толщина, сырость) своего слоя и остальных
        hr = sum(h for h, _ in layers)
        if float(hr.max()) > 1e-6:
            sticky = sum(h * w for h, w in layers) / np.maximum(hr, 1e-9)
            if float((hr - layers[0][0]).max()) > 1e-6:
                tone_drop = clamp((hr - _blur0(hr, 3)) / mt, -0.6, 0.6)
    if half_empty and tone_drop is not None:
        # п. 10, инструмент 2: полупустая кисть ловит гребни лежащей краски и пропускает впадины — по волоску и по шагу
        # пути, а не по гребню кисти на шаге переноса (борозды в 2–3 px шаг переноса в 2 px не различает)
        ix = clamp(np.floor(X - frame[0]).astype(np.intp), 0, tone_drop.shape[1] - 1)
        iy = clamp(np.floor(Y - frame[1]).astype(np.intp), 0, tone_drop.shape[0] - 1)
        m_ = _pulls(tone_drop[iy, ix] * _DRY[16], 0.6 * _DRY[16] * ds / _GRAIN[10])
        # п. 13: гребень сырой лежащей краски снимает краску с волоска — на гребне слой толще, куском; в ложбину волосок не достаёт
        on_ridge = clamp(_pulls(tone_drop[iy, ix], 0.6 * ds / _GRAIN[10]) / 0.6, 0.0, 1.0) * sticky[iy, ix]   # сырая краска липкая: тянет с волоска; сухой гребень только цепляет, как было
    elif along_ridges and tone_drop is not None:
        # п. 13, поле "ridges": кисть с краской лёгкой рукой идёт по гребням лежащей краски — волосок в ложбину не достаёт,
        # чем легче рука; прижатая кисть кроет и ложбины, как без поля
        ix = clamp(np.floor(X - frame[0]).astype(np.intp), 0, tone_drop.shape[1] - 1)
        iy = clamp(np.floor(Y - frame[1]).astype(np.intp), 0, tone_drop.shape[0] - 1)
        # ворс лежит на гребнях вокруг: где лежащая краска неровная, до мест вровень со средним волосок тоже не достаёт
        light = float(along_ridges) * clamp((_DRY_RIDGE[2] - p) / _DRY_RIDGE[3], 0.0, 1.0)
        hangs = _DRY_RIDGE[5] * clamp(_blur(np.abs(tone_drop), 6) / _DRY_RIDGE[6], 0.0, 1.0)
        m_ = _pulls(tone_drop[iy, ix], 0.6 * ds / _DRY_RIDGE[4]) - hangs[iy, ix] * light[:, None]
        if hr is not None:
            # К6: волосок лёгкой руки лежит на верхах гребней, что у него на пути (на `_СУХАЯ_ГРЕБЕНЬ[7]` px), и между ними
            # не провисает: краску он оставляет на верхах, ниже не достаёт — борозда между гребнями пуста, а не затянута
            # плёнкой с дырами. Верх сырого гребня снимает краску с волоска куском (как у полупустой)
            G_ = _DRY_RIDGE
            # вторая доделка К6: верх — место не ниже своего окружения, по холсту (`_верхи`); порог один у всех прядей
            until, top = _tops(hr, mt)
            m_ = _pulls(np.minimum(until[iy, ix], G_[13]), 0.6 * ds / G_[4]) * light[:, None] + m_ * (1.0 - light[:, None])
            top = top[iy, ix] * light[:, None]
            # куда ворс не достаёт, краска не ложится и с соседнего отсчёта следа: ложбина рядом с верхом пуста. Рука
            # тяжелее — ворс достаёт ниже (порог уходит вниз), прижатая кисть кроет всё, как без поля
            hand, trace = np.zeros(hr.shape), np.zeros(hr.shape)
            hand[iy, ix], trace[iy, ix] = light[:, None], 1.0
            hand = _blur(hand, 2) / np.maximum(_blur(trace, 2), 1e-6)
            reaches = clamp(until + (1.0 - hand) / np.maximum(hand, 1e-6), 0.0, 1.0)
            on_ridge = top * sticky[iy, ix] * _DRY_RIDGE[9]
        m_ = m_ * (1.1 + (_DRY_RIDGE[1] - 1.1) * light)[:, None]
    elif breakthrough and tone_drop is not None:
        # п. 17: кисть, у которой краска на исходе, кладёт на гребни лежащей краски (любых слоёв) и пропускает ложбины —
        # по волоску и по шагу пути; пока капля полна, она кроет и ложбины (порог — `Рвёт.гребень`)
        ix = clamp(np.floor(X - frame[0]).astype(np.intp), 0, tone_drop.shape[1] - 1)
        iy = clamp(np.floor(Y - frame[1]).astype(np.intp), 0, tone_drop.shape[0] - 1)
        m_ = _pulls(tone_drop[iy, ix] * _BREAKTHROUGH[3], 0.6 * _BREAKTHROUGH[3] * ds / _GRAIN[10])
    if grain is not None:
        g, depth, filled_area = grain(*frame)
        g = filled_area(g, ho)
        g = g - _blur(g, 6)                                # бугорок и ямка — против среднего вокруг
        if float(np.abs(g).max()) > 1e-4 * depth:
            tone_drop = clamp(g / mt, -0.6, 0.6) + (0.0 if tone_drop is None else tone_drop)
            ix = clamp(np.floor(X - frame[0]).astype(np.intp), 0, g.shape[1] - 1)
            iy = clamp(np.floor(Y - frame[1]).astype(np.intp), 0, g.shape[0] - 1)
            # в долях глубины зерна: лёгкая рука до ямок не достаёт; плёнка толще зерна ямки заливает
            # волосок по зерну идёт чертой: с бугорка нити он сходит не обрывом — краску тянет за бугорок, в ямке слой
            # тоньше или пропуск (у бедного волоска), на следующем бугорке снова плотнее
            under = _pulls(g[iy, ix], depth * ds / _GRAIN[10]) * (_GRAIN[7] / depth * min(depth / max(H, 1e-9), 1.0) * clamp(_GRAIN[1] - p, 0.3, 1.0))[:, None]
            m_ = under if m_ is None else m_ + under
    rng_s = np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0]) if half_empty else None
    if half_empty:
        # на полупустом ворсе краска держится отдельных волосков — один кладёт, сосед уже пуст; нажим выжимает её
        # из ворса: средняя рука кроет плотнее лёгкой
        # v3.22: краска склеивает волоски в прядки — она у прядки общая, от волоска к волоску внутри прядки ходит слабее
        # v3.26: краска лежит на ворсе короткими комками (`_СУХАЯ[10]` px) больше у волоска, чем у прядки (`[30]`, `[31]`),
        # постоянная доля волоска мала (`[8]`): бока клочка не прямые, длинный ход — зерно из коротких штрихов по ходу
        strand_clumps = _Strands(rng_s, with_.nm, with_.W / with_.nm)
        a, b = _DRY[30], _DRY[31]
        owns = a * strand_clumps.owns(rng_s) + b * rng_s.standard_normal((1, with_.nm))
        # v3.28: редкий гребень ворс кормит ровно — краска идёт к его кончику по смоченным волоскам середины гребня плёнкой,
        # а не комками: запас такого гребня вдоль хода не скачет (`Рвёт.кормит`), кончик его сохнет позже соседей
        # (`Рвёт.подаёт`), и на волосках его середины (`_СУХАЯ[38]` px от оси гребня) коротких комков нет — волосок кладёт
        # тонкую нить, пока гребню хватает краски; боковым волоскам гребня краски достаётся меньше (`_СУХАЯ[40]`).
        # Ровно кормит ворс гребень из `1/_СУХАЯ[36]` (у кисти 24 px — один-два, бывает ни одного); у края кисти (ближе
        # `_СУХАЯ[41]` px) ворс торчит врозь — те гребни он ровно не кормит. Ровной дорожкой краска ложится, когда ворс
        # потащило и расчесало (на длине ворса `_СУХАЯ[24]`): севшая кисть и короткое касание кладут ещё комками.
        # Свой счётчик случая: остальной ворс тот же, что без нитей
        rng_n = np.random.default_rng(rng_s.bit_generator.seed_seq.spawn(1)[0])
        even_map = (rng_n.random(with_.nr) < _DRY[36]) & (np.abs(with_.center) < 0.5 * with_.W - _DRY[41])
        jerks = np.where(even_map, _DRY[37], 1.0)
        ches = (1.0 - np.exp(-ds * np.arange(len(p)) / _DRY[24]))[:, None]
        u_osi = clamp((_DRY[38] - with_.x * with_.halfwidth[with_.ridge_center]) / 0.5 + 0.5, 0.0, 1.0)[None, :]
        ryvki_m = 1.0 - ches * (1.0 - jerks[with_.ridge_center])[None, :] * u_osi
        past = -_DRY[40] * ches * even_map[with_.ridge_center][None, :] * (1.0 - u_osi)
        clumps = ryvki_m * _DRY[9] * (a * strand_clumps.owns(rng_s, len(p), _DRY[10] / ds) + b * _threads(_noise(rng_s, len(p), with_.nm, _DRY[10] / ds))) / np.hypot(a, b)
        hairs = (_DRY[8] * (owns - owns.mean()) / max(float(owns.std()), 1e-6)
                   + clumps
                   + _DRY[12] * (a * strand_clumps.owns(rng_s, len(p), _DRY[13] / ds) + b * _threads(_noise(rng_s, len(p), with_.nm, _DRY[13] / ds))) / np.hypot(a, b)
                   + (_DRY[11] * (p - 0.45))[:, None]
                   + _DRY[35] + past)       # v3.26: краску несёт больше волосков — покрытие берётся числом мест, а не толщиной
        if fibres:
            hairs = _fibres(float(fibres), hairs, clumps, rng_n, with_, len(p), ds)
        m_ = hairs if m_ is None else m_ + hairs
    if breakthrough:
        # п. 17: на ворсе краска лежит комками — прядка в несколько волосков (`_Прядки`) несёт её то больше, то меньше,
        # на длине `_СРЫВ[5]` ширины кисти и короче (`_СРЫВ[7]`); пока кончик полон, это не видно, на исходе запаса
        # богатая прядка ещё кладёт, бедная уже нет: след распадается на острова вдоль хода шириной в прядку-две
        rng_k = np.random.default_rng(np.random.SeedSequence(rng.bit_generator.seed_seq.entropy, spawn_key=(17,)))
        strand_clumps = _Strands(rng_k, with_.nm, with_.W / with_.nm, _BREAKTHROUGH[8])
        clumps = (_BREAKTHROUGH[4] * strand_clumps.owns(rng_k, len(p), max(_BREAKTHROUGH[5] * with_.W, 8.0) / ds)
                 + _BREAKTHROUGH[6] * strand_clumps.owns(rng_k, len(p), max(_BREAKTHROUGH[7] * with_.W, 4.0) / ds))
        clumps -= clumps.mean(axis=1, keepdims=True)           # кисть набрана одна: богатые и бедные прядки — вокруг её среднего
        m_ = clumps if m_ is None else m_ + clumps
    if m_ is None:
        return None, tone_drop, uneven
    if breakthrough:
        rvet = Tears(m_, ic, with_, steepness, False, None)
        rvet.jerks, rvet.along_ridges, rvet.breakthrough = None, True, True
        return rvet, tone_drop, uneven
    rvet = Tears(m_, ic, with_, steepness, half_empty, rng_s, strand_clumps if half_empty else None, hairs if half_empty else None)
    rvet.jerks, rvet.on_ridge, rvet.along_ridges = jerks, on_ridge, bool(along_ridges) and not half_empty
    rvet.top = top
    rvet.reaches = reaches
    rvet.fibres = float(fibres) if fibres and half_empty else 0.0
    rvet.thicker = 1.0 + rvet.fibres * (_FIBRES[11] - 1.0)
    if rvet.fibres:
        u_kraya = at_edge(with_.center, with_.W)
        rvet.middle = 1.0 + rvet.fibres * _FIBRES[12] * (0.5 - u_kraya)
    return rvet, tone_drop, rvet.feeds(uneven)
