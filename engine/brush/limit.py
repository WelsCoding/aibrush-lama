"""З-2 (В-6): предел светлоты — сколько выйдет L у поля рядов краски по подложке и где его потолок, до кладки.
Счёт — живой стенд: поле кладётся на своём холсте этой самой кистью, краской и по такой же подложке, 16 раз.

Откуда предел (замер смены Движка 228). Белила (255, 255, 251) мягкой 6 мм нагрузкой 0,5 по высохшему сливочному
дают L 249–250, а не 254,6, и тремя проходами не светлее. Покрытие при этом 0,997–1,0: подложка почти не видна.
Светлоту съедает тон прядей: краска на кисти недомешана (`Кисть.разброс_тона`), тон пряди — множитель к цвету
краски, в среднем около 1, а светлее белого пряди быть не может. Тёмные пряди темнят, светлые обрезаны
белым, и среднее выходит ниже краски. С `разброс_тона=0` те же ряды дают 254,5, с 0,2 — 252,9. Новый проход тоже
кладёт пряди своего тона, поэтому проходы потолок не поднимают. Тёмная краска упирается в обратное: сквозь просветы
видна светлая подложка.

Стенд (З-2б, смена Движка 230; в мм — тот же при любом `px_на_мм`). Грунт (200, 190, 170); подложка — слой плоской
12,5 мм нагрузкой 0,6 цветом подложки, её ходы — свои у каждого сида: рельеф подложки водит ход (мастихин 4 мм
белилами по серой — σ поля 2,7 L по одной подложке и 9 L по разным). По сухой она высушена, поле идёт в слой над
ней и сохнет после каждого прохода; по сырой поле идёт в её же слой. Поле — ряды (`_геометрия`: не меньше 7, у узкой
кисти больше) прямых ходов жестом 'lift' через четверть ширины кисти, ход — 40 мм или 6,67 ширины; замер — средняя
светлота окна посередине поля, как у `х.средний`, без света и со светом рельефа.

Сиды. Прогноз — среднее 16 полей сидов `СИДЫ` (свои у стенда: подложка и ходы у каждого свои). Предел и заказ `L=` —
перебор нагрузок `НАГРУЗКИ` и проходов 1–3 тремя сидами `СИДЫ_ПОИСКА`, найденная точка считается заново сидами
`СИДЫ`, и в ответ идёт этот второй счёт: лучшая из шумных сама завышена. Проходы — из одного прогона поля.

Подложка держится в памяти процесса (`_ПОДЛОЖКИ`, не больше `ПАМЯТЬ_МБ`): одна на сид, на все нагрузки и вызовы.
Сухая тёмная подложка (линейный цвет не выше `ПЕРЕКРАСКА`) не кладётся заново, а перекрашивается из серой L 180:
геометрия слоя от цвета не зависит, цвет слоя — линейный цвет краски на тон прядей (сверено кладкой: до тысячных L).
Светлую перекрасить нельзя — светлые пряди обрезаны белым до смешения рядов (перекраска врёт до 2,4 L), она кладётся
своим цветом.

Счёт идёт в процессах (`ПРОЦЕССОВ`, не больше ядер и `KIST_CORES`); из процесса-потомка пула — в нём самом. Только
счёт: холст, кисть и журнал модели не трогаются.
"""
import math
import os
import pickle
import warnings
from collections import OrderedDict
from dataclasses import asdict

import numpy as np

from . import calibration as cal

# ----------------------------------------------------------------- стенд
PX_ON_MM = 8.0                 # px/мм стенда, если не дан свой; длины ниже — в px при 8 px/мм
GROUND = (200, 190, 170)
UNDER_WIDTH = 100               # px: плоская подложки (12,5 мм)
UNDER_PAINT = 180.0             # L серой подложки-основы для перекраски
REPAINT = 0.4               # линейный цвет подложки не выше — перекраской основы (sRGB до 168), выше — кладкой
STEP = 0.25                     # шаг рядов поля, доля ширины кисти
ROWS = 7                      # рядов поля у кисти 6 мм и шире
LENGTH = 320                    # px: ход не короче (40 мм); у кисти шире 6 мм — 6,67 ширины (жест 'подъём' сходит на 2–4 ширинах)
FIELD_X = (0.25, 0.75)          # окно замера вдоль хода — доли длины хода
PASSES = 3                   # проходов в переборе предела и заказа
PROHODOV_NAIB = 8              # проходов в вызове не больше
LOADS = (0.1, 0.15, 0.2, 0.28, 0.4, 0.6, 0.9)      # нагрузки перебора предела и заказа
SEEDS = tuple(range(41001, 41017))                     # 16 полей прогноза и ответа
SEEDS_SEARCH = tuple(range(42001, 42004))              # перебор предела и заказа
PROCESSES = 10
CANVAS_MP = 6.0                 # холст поля не больше, Мп
MEMORY_MB = 400                # подложки в памяти процесса не больше


def _grey(L):
    return (float(L),) * 3


def _geometry(W, px=PX_ON_MM):
    """(рядов, полуокно поперёк px, длина хода px) поля кистью W px при px/мм."""
    m_ = float(px) / PX_ON_MM
    h = max(0.5 * W, min(16.0 * m_, 3.0 * W))
    rows = max(ROWS, int(math.ceil(2.0 * (h + STEP * W) / (STEP * W))) + 1)
    return rows, h, max(float(LENGTH) * m_, 6.67 * W)


def _sizes(W, px=PX_ON_MM):
    """(Ш, В, окно, рядов, y0, длина) холста поля кистью W px."""
    m_ = float(px) / PX_ON_MM
    rows, h, length = _geometry(W, px)
    y0 = 30.0 * m_ + W / 2
    yc = y0 + (rows - 1) * STEP * W / 2
    SH_, V_ = int(length + 80 * m_), int(2 * y0 + (rows - 1) * STEP * W)
    window = (int(40 * m_ + FIELD_X[0] * length), int(round(yc - h)), int(40 * m_ + FIELD_X[1] * length), int(round(yc + h)))
    return SH_, V_, window, rows, y0, length


def _canvas(W, under, wet, seed, px=PX_ON_MM):
    """Холст поля кистью W px по подложке `под` (L или sRGB), её ходы — свои у сида. Ответ: (холст, окно, рядов, y0, длина)."""
    from .canvas import Canvas
    from .brush import Brush
    from .path import gesture
    m_ = float(px) / PX_ON_MM
    SH_, V_, window, rows, y0, length = _sizes(W, px)
    h_ = Canvas(SH_, V_, ground=GROUND, px_on_mm=float(px), cores=1, hints=False, measure=False)
    shp = UNDER_WIDTH * m_
    pl = Brush.from_file(os.path.join(cal._PRESETS, 'flat.json'), width=shp)
    col = tuple(float(v) for v in under) if isinstance(under, (tuple, list, np.ndarray)) else _grey(under)
    step = 50 * m_
    for i in range(int(math.ceil((V_ + step) / step))):
        y = i * step
        h_.stroke(gesture([[-40 * m_, y], [SH_ + 40 * m_, y]], shp, 'stop', seed=seed * 100 + i, pressure=0.7), col, pl.with_(),
               layer='under', load=0.6)
    if not wet:
        h_.dry(1.0)
    return h_, window, rows, y0, length


def _rows(h_, k_, W, rows, y0, length, paint, load, pressure, seed, pass_, layer, px=PX_ON_MM):
    """Один проход поля: `рядов` ходов кистью к краской (L, sRGB или `Краска`)."""
    from .path import gesture
    from .paint import Paint
    m_ = float(px) / PX_ON_MM
    if isinstance(paint, Paint):
        col = paint
    else:
        col = tuple(float(v) for v in paint) if isinstance(paint, (tuple, list, np.ndarray)) else _grey(paint)
    for j in range(rows):
        with_ = seed * 1000 + 100 * pass_ + j
        y = y0 + j * STEP * W
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            h_.stroke(gesture([[40 * m_, y], [40 * m_ + length, y]], W, 'lift', seed=with_, pressure=float(pressure)), col, k_.with_(),
                   layer=layer, load=float(load), seed=with_)


def field(preset, width_mm, load, pressure, paint, underlayer, seed, passes=1, wet=False):
    """Одно живое поле стенда кистью пресета при 8 px/мм, подложка кладкой своим цветом: (L, L со светом) окна после
    `проходов` проходов (по сухой каждый сохнет, по сырой — подряд в слой подложки). Для сверки со стороны."""
    from .brush import Brush
    W = float(width_mm) * PX_ON_MM
    k_ = Brush.from_file(os.path.join(cal._PRESETS, preset + '.json'), width=W)
    h_, window, rows, y0, length = _canvas(W, underlayer, wet, seed)
    for p_ in range(int(passes)):
        _rows(h_, k_, W, rows, y0, length, paint, load, pressure, seed, p_, 'under' if wet else 'top')
        if not wet:
            h_.dry(1.0, layer='top')
    return h_.mean(window)['L'], h_.mean(window, light=True)['L']


# ----------------------------------------------------------------- подложки в памяти
_UNDERLAYER = OrderedDict()      # (Ш, В, px, сырая, цвет или None — основа, сид) -> холст с подложкой, pickle
_MEASURES = OrderedDict()        # (ключ точки, нагрузка, сиды, проходов) -> замер
_MEASUREMENTS = 256


def _repaint(col):
    """Можно ли сухую подложку sRGB `цв` перекрасить из основы: ни одна прядь не дойдёт до белого."""
    from .paint import v_lineinyi
    return float(np.max(v_lineinyi(np.asarray(col, np.float64)))) <= REPAINT


def _key_underlayer(W, px, col, wet, seed):
    SH_, V_ = _sizes(W, px)[:2]
    base = (not wet) and _repaint(col)
    return (SH_, V_, float(px), bool(wet), None if base else tuple(float(v) for v in col), int(seed))


def _underlayer_piece(z_):
    W, px, col, wet, seed = z_
    key = _key_underlayer(W, px, col, wet, seed)
    h_ = _canvas(W, UNDER_PAINT if key[4] is None else key[4], wet, seed, px)[0]
    return key, pickle.dumps(h_, protocol=pickle.HIGHEST_PROTOCOL)


def _remember(key, b_):
    _UNDERLAYER[key] = b_
    _UNDERLAYER.move_to_end(key)


def _tight(needed):
    """Выкинуть давние подложки сверх `ПАМЯТЬ_МБ` (нужные этому счёту остаются)."""
    all_total = sum(len(b_) for b_ in _UNDERLAYER.values())
    for key in list(_UNDERLAYER):
        if all_total <= MEMORY_MB * 1e6:
            break
        if key not in needed:
            all_total -= len(_UNDERLAYER.pop(key))


def _take_underlayer(W, px, col, wet, seed):
    """Свой холст с подложкой цвета `цв` (sRGB) сида — из памяти; основа перекрашена."""
    from .paint import v_lineinyi
    key = _key_underlayer(W, px, col, wet, seed)
    h_ = pickle.loads(_UNDERLAYER[key])
    if key[4] is None:
        sp = h_.layers['under']
        k = np.asarray(v_lineinyi(np.asarray(col, np.float64)), np.float64) / float(v_lineinyi(UNDER_PAINT))
        sp.color[...] = (np.asarray(sp.color, np.float64) * k).astype(np.float32)
    return h_


def _field_piece(z_):
    """Поле сида: {'L', 'Lс' — [проход], 'tone', 'coverage', 'thickness' — [проход] (по сырой — nan)}."""
    from .eye import lightness
    from .paint import from_linear
    brush, W, px, paint, under, wet, load, pressure, passes, seed = z_
    h_ = _take_underlayer(W, px, under, wet, seed)
    window, rows, y0, length = _sizes(W, px)[2:]
    x0, a, x1, b = window
    resp_ = {p_: np.full(passes, np.nan) for p_ in ('L', 'Ls', 'tone', 'coverage', 'thickness')}
    for p_ in range(passes):
        _rows(h_, brush, W, rows, y0, length, paint, load, pressure, seed, p_, 'under' if wet else 'top', px)
        if not wet:
            h_.dry(1.0, layer='top')
            sv = h_.layers['top']
            cov = np.asarray(sv.coverage[a:b, x0:x1], np.float64)
            Ls = lightness(np.clip(from_linear(np.asarray(sv.color[a:b, x0:x1], np.float64)) * 255.0, 0.0, 255.0))
            resp_['coverage'][p_] = float(cov.mean())
            resp_['thickness'][p_] = float(np.asarray(sv.thickness[a:b, x0:x1], np.float64).mean())
            resp_['tone'][p_] = float((Ls * cov).sum() / cov.sum()) if cov.sum() > 0 else np.nan
        resp_['L'][p_] = h_.mean(window)['L']
        resp_['Ls'][p_] = h_.mean(window, light=True)['L']
    return resp_


def _processes(n):
    from . import cores
    if n < 2 or not cores.can():
        return 1
    return max(1, min(PROCESSES, cores.number_cores(None), n))


def _at_once(f_, zz):
    """ф по списку заданий — в процессах (fork: подложки потомкам видны из памяти), порядок ответов — как у заданий."""
    zz = list(zz)
    n = _processes(len(zz))
    if n > 1:
        import multiprocessing as mp
        try:
            cont = mp.get_context('fork')
        except ValueError:
            cont = None
        if cont is not None:
            with cont.Pool(n) as pool:
                return pool.map(f_, zz, chunksize=1)
    return [f_(z_) for z_ in zz]


class _Tochka:
    """Кисть, краска, подложка, нажим, сырая — всё, кроме нагрузки и проходов: счёт полей с памятью."""

    def __init__(self, brush, W, px, paint, under, wet, pressure):
        self.brush, self.W, self.px, self.paint, self.under, self.wet, self.pressure = brush, W, px, paint, under, wet, pressure
        self.key = pickle.dumps((sorted(asdict(brush).items()), W, px, tuple(paint), getattr(paint, 'kind', None),
                                  under, wet, pressure))

    def measures(self, pairs, passes):
        """{(нагрузка, сиды): замер} для пар (нагрузка, сиды), не короче `проходов` проходов."""
        r_ = self.measures_at_once([(n_, ss, passes) for n_, ss in dict.fromkeys(pairs)])
        return {(n_, ss): z_ for (n_, ss, _), z_ in r_.items()}

    def _ready(self, n_, ss, passes):
        for p_ in range(passes, PROHODOV_NAIB + 1):          # счёт с большим числом проходов годится: проходы — подряд
            z_ = _MEASURES.get((self.key, n_, ss, p_))
            if z_ is not None:
                return z_
        return None

    def measures_at_once(self, triples):
        """{(нагрузка, сиды, проходов): {'L', 'Lс', 'tone', 'coverage', 'thickness' — [сид][проход]}}; чего нет в памяти —
        считается одним заходом в процессы."""
        triples = list(dict.fromkeys(triples))
        no = [t_ for t_ in triples if self._ready(*t_) is None]
        if no:
            seeds = sorted({with_ for _, ss, _ in no for with_ in ss})
            keys = {with_: _key_underlayer(self.W, self.px, self.under, self.wet, with_) for with_ in seeds}
            lay = [(self.W, self.px, self.under, self.wet, with_) for with_ in seeds if keys[with_] not in _UNDERLAYER]
            for key, b_ in _at_once(_underlayer_piece, lay):
                _remember(key, b_)
            for with_ in seeds:
                _UNDERLAYER.move_to_end(keys[with_])
            _tight(set(keys.values()))
            zz = [(self.brush, self.W, self.px, self.paint, self.under, self.wet, n_, self.pressure, p_, with_)
                  for n_, ss, p_ in no for with_ in ss]
            rr = iter(_at_once(_field_piece, zz))
            for n_, ss, p_ in no:
                kk = [next(rr) for _ in ss]
                _MEASURES[(self.key, n_, ss, p_)] = {q: np.array([k_[q] for k_ in kk]) for q in kk[0]}
            while len(_MEASURES) > _MEASUREMENTS:
                _MEASURES.popitem(last=False)
        return {t_: self._ready(*t_) for t_ in triples}


# ----------------------------------------------------------------- вызов
def _L(color, who):
    """(L, sRGB) цвета (sRGB 0–255, `Краска`, `цвет(L, C, h)`) или числа L (серый)."""
    from .eye import lightness
    if isinstance(color, (int, float, np.floating)) and not isinstance(color, bool):
        if not 0.0 <= float(color) <= 255.0:
            raise ValueError(f'предел_светлоты: {who} L {float(color):g} — светлота 0–255')
        c_ = np.asarray(_grey(color), np.float64)
    else:
        try:
            c_ = np.asarray(tuple(color), np.float64)
        except (TypeError, ValueError):
            c_ = np.zeros(0)
        if c_.shape != (3,) or not np.all(np.isfinite(c_)) or c_.min() < 0.0 or c_.max() > 255.0:
            raise ValueError(f'предел_светлоты: {who}={color!r} — нужен sRGB (r, g, b) 0–255 или светлота L числом')
    return float(lightness(c_)), tuple(float(v) for v in c_)


def _sign(Lk, Lp):
    """+1 — краска светлее подложки (предел сверху), −1 — темнее (предел снизу)."""
    return 1.0 if Lk >= Lp else -1.0


def limit_lightness(brush, color, underlayer, load=None, pressure=0.6, passes=1, wet=False, L=None, light=False,
                    px_on_mm=None, limit=False):
    """З-2 (В-6): что даст поле плотных рядов краской `цвет` этой кистью по подложке — до кладки, живым стендом.

    кисть — любая, как есть (копией): ширина в мм (`ширина_мм`) или px при `px_на_мм` (без него 8). цвет — sRGB
    (r, g, b), `Краска` (с видом) или светлота L числом; подложка — sRGB или L. нагрузка — нагрузка ходов (число
    больше 0 и до 1 или имя; без неё — нагрузка кисти); нажим — рука (`жест`, 0,05–1); проходов — 1–8: по сухой каждый
    по высохшему прежнему, по сырой — подряд; сырая — подложка сырая, ход в её слой. свет — L со светом рельефа
    (`х.средний(…, свет=True)`), иначе без.

    Три вызова. Прогноз (без `L` и `предел`) — 16 полей стенда в этой точке. `предел=True` — прогноз и предел: перебор
    нагрузок `НАГРУЗКИ` и проходов 1–3 тремя сидами, найденная точка заново — 16 сидами ответа. `L=` — заказ: нагрузка
    (из `НАГРУЗКИ`) и число проходов, что его дают дешевле всего (меньше проходов, затем меньше нагрузка), ответ — счёт
    этой точки 16 сидами; недостижимое — `ValueError` с ближайшим достижимым.

    Ответ — словарь: 'L' (среднее 16 полей стенда), 'σ_поля' (разброс одного поля по сиду), 'ошибка_прогноза'
    (σ_поля / 4 — на столько не известно само среднее), 'σ' (обе вместе: на сколько одно поле уходит от 'L'), 'of_seeds',
    'load', 'passes', 'краска_L', 'подложка_L', 'по_проходам' (L после 1…`проходов` проходов), 'reason' (на
    сколько уводит от краски: по сухой — 'strand_tone' и 'подложка', по сырой — 'смешение с сырой подложкой'; со
    `свет=True` — ещё 'свет рельефа'), 'tone' (L слоя хода без подложки), 'coverage', 'thickness' (слоя хода; по сырой —
    None), 'words'; с `предел=True` — ещё 'limit_' (светлее у светлой краски, темнее у тёмной не вышло), 'предел_нагрузка',
    'предел_проходов', 'предел_ошибка'. Одни доводы — один ответ.

    Стенд не считает (`ValueError`): нагрузку 0 и выше 1, нажим вне 0,05–1, проходов вне 1–8, холст поля больше
    `ХОЛСТ_МП` Мп (широкая кисть при большом `px_на_мм`)."""
    from .tool import LOADS as NAMES
    from .brush import Brush
    from .paint import Paint
    if not isinstance(brush, Brush):
        raise ValueError(f'предел_светлоты: нужна кисть (`Кисть.из_файла(…, ширина=…)`), а не {brush!r}')
    px = float(px_on_mm or PX_ON_MM)
    if not px > 0.0:
        raise ValueError(f'предел_светлоты: px_на_мм {px:g} — больше 0')
    W = float(brush.width_mm) * px if brush.width_mm is not None else float(brush.width)
    SH_, V_ = _sizes(W, px)[:2]
    if SH_ * V_ > CANVAS_MP * 1e6:
        raise ValueError(f'предел_светлоты: стенд не считает поле кистью {W / px:g} мм при {px:g} px/мм — холст поля '
                         f'{SH_ * V_ / 1e6:.1f} Мп, потолок {CANVAS_MP:g}; меньше `px_на_мм` — то же поле в мм')
    pressure = float(pressure)
    if not 0.05 <= pressure <= 1.0:
        raise ValueError(f'предел_светлоты: нажим {pressure:g} — от 0,05 до 1; ближайшее — {min(max(pressure, 0.05), 1.0):g}')
    (Lk, c_k), (Lp, c_p) = _L(color, 'color'), _L(underlayer, 'underlayer')
    paint = color if isinstance(color, Paint) else Paint(c_k)
    wet = bool(wet)
    passes = int(passes)
    if not 1 <= passes <= PROHODOV_NAIB:
        raise ValueError(f'предел_светлоты: проходов {passes} — стенд считает 1–{PROHODOV_NAIB}')
    if L is not None and load is not None:
        raise ValueError('предел_светлоты: с заказом L= нагрузку не давай — она и подбирается')

    def count(n_):
        v = float(NAMES[n_]) if isinstance(n_, str) and n_ in NAMES else n_
        if isinstance(v, (str, bool)) or not 0.0 < float(v) <= 1.0:
            raise ValueError(f'предел_светлоты: нагрузка {n_!r} — число больше 0 и до 1 или имя ({", ".join(NAMES)}); '
                             'вытертой кистью (0) поле не кладётся')
        return float(v)

    n0 = None if L is not None else count(brush.load if load is None else load)
    key = 'Ls' if light else 'L'
    zn = _sign(Lk, Lp)
    t_ = _Tochka(brush.with_(), W, px, paint, c_p, wet, pressure)
    var = [(n_, p_) for n_ in LOADS for p_ in range(1, PASSES + 1)]

    def exactly(n_, p_):
        """Точка сидами ответа: замер [сид][проход] не короче п проходов."""
        return t_.measures([(n_, SEEDS)], p_)[(n_, SEEDS)]

    def mean(n_, p_):
        return float(exactly(n_, p_)[key][:, p_ - 1].mean())

    def sweep():
        """Нагрузки и проходы сидами перебора (разом — поля своей точки сидами ответа): ({точка: L}, лучшая)."""
        owns = [(n0, SEEDS, passes)] if n0 is not None else []
        lock = t_.measures_at_once([(n_, SEEDS_SEARCH, PASSES) for n_ in LOADS] + owns)
        val = {(n_, p_): float(lock[(n_, SEEDS_SEARCH, PASSES)][key][:, p_ - 1].mean()) for n_, p_ in var}
        return val, max(var, key=lambda in_: (zn * val[in_], -in_[1], -in_[0]))

    def otvet_dlya(n_, p_):
        z_ = exactly(n_, p_)
        k = p_ - 1
        v = z_[key][:, k]
        Lb, Ls = float(z_['L'][:, k].mean()), float(z_['Ls'][:, k].mean())
        sigmap = float(v.std(ddof=1))
        err = sigmap / math.sqrt(len(v))
        if wet:
            Lt = cov = thick = None
            cause = {'смешение с сырой подложкой': round(Lb - Lk, 2)}
        else:
            Lt, cov, thick = (float(np.nanmean(z_[q][:, k])) for q in ('tone', 'coverage', 'thickness'))
            cause = {'strand_tone': round(Lt - Lk, 2), 'underlayer': round(Lb - Lt, 2)}
        if light:
            cause['свет рельефа'] = round(Ls - Lb, 2)
        return {'L': round(float(v.mean()), 2), 'sigma': round(math.hypot(sigmap, err), 2), 'σ_field': round(sigmap, 2),
                'forecast_error': round(err, 2), 'seed_count': len(v), 'load': n_, 'passes': p_,
                'paint_L': round(Lk, 2), 'underlay_L': round(Lp, 2), 'tone': None if Lt is None else round(Lt, 2),
                'coverage': None if cov is None else round(cov, 4), 'thickness': None if thick is None else round(thick, 4),
                'by_passes': [round(float(u), 2) for u in z_[key][:, :p_].mean(axis=0)], 'cause': cause}

    rt = float(brush.spread_tone)

    def words(d_):
        main = max(d_['cause'], key=lambda k_: abs(d_['cause'][k_]))
        return (f'выйдет L {d_["L"]:.1f} ±{d_["sigma"]:.1f} (нагрузка {d_["load"]:g}, проходов {d_["passes"]}): одно поле '
                f'гуляет на {d_["σ_field"]:.1f}, само среднее {d_["seed_count"]} полей стенда известно до '
                f'{d_["forecast_error"]:.1f}; ' +
                (f'предел {d_["limit"]:.1f} ±{d_["limit_error"]:.1f} нагрузкой {d_["limit_load"]:g}, проходов '
                 f'{d_["limit_passes"]}; ' if 'limit' in d_ else '') +
                f'краска L {Lk:.1f}; больше всего уводит {main} ({d_["cause"][main]:+.1f} L)' +
                (f' — разброс_тона {rt:g}: недомешанная краска, пряди светлее белого не бывают'
                 if main == 'strand_tone' and zn > 0 else '') +
                ('' if 'limit' in d_ else '; где потолок — `предел=True`'))

    def s_predelom(d_, best):
        """Предел — найденная точка заново сидами ответа; своя точка вызова, если вышла дальше неё."""
        pr = mean(*best)
        if zn * (d_['L'] - pr) > 0.0:
            best, pr = (d_['load'], d_['passes']), d_['L']
        err = float(exactly(*best)[key][:, best[1] - 1].std(ddof=1)) / math.sqrt(len(SEEDS))
        d_.update({'limit': round(pr, 2), 'limit_load': best[0], 'limit_passes': best[1],
                  'limit_error': round(err, 2)})
        return d_

    if L is None:
        if limit:
            _, best = sweep()
            d_ = s_predelom(otvet_dlya(n0, passes), best)
        else:
            d_ = otvet_dlya(n0, passes)
        d_['words'] = words(d_)
        return d_
    target = float(L)
    val, best = sweep()
    # дешевле: меньше проходов, затем меньше нагрузка; точка перебора считается заново сидами ответа и должна заказ взять
    good = sorted((in_ for in_ in var if zn * (val[in_] - target) >= 0.0), key=lambda in_: (in_[1], in_[0]))
    choice = None
    for in_ in good[:2]:
        if zn * (mean(*in_) - target) >= 0.0:
            choice = in_
            break
    if choice is None:
        pr_L = mean(*best)
        if zn * (pr_L - target) >= 0.0:
            choice = best
    if choice is None:
        pr_osh = float(exactly(*best)[key][:, best[1] - 1].std(ddof=1)) / math.sqrt(len(SEEDS))
        advice = ''
        if zn > 0 and rt > 0.0 and pr_L < Lk - 0.5:
            # та же точка краской без недомеса — сидами перебора: сколько съедает тон прядей
            even = _Tochka(brush.with_(spread_tone=0.0), W, px, paint, c_p, wet, pressure)
            L0 = float(even.measures([(best[0], SEEDS_SEARCH)], best[1])[(best[0], SEEDS_SEARCH)][key][:, best[1] - 1].mean())
            if L0 - pr_L > 0.5:
                if target < L0:
                    advice = (f'; ближе к краске — краской ровнее: около `кисть.с(разброс_тона='
                             f'{rt * (L0 - target) / (L0 - pr_L):.2f})` (с разброс_тона {rt:g} тон прядей съедает '
                             f'{L0 - pr_L:.1f} L, с 0 выйдет около {L0:.1f})')
                else:
                    advice = (f'; тон прядей съедает {L0 - pr_L:.1f} L, но и краской без недомеса (`разброс_тона=0`) '
                             f'выйдет около {L0:.1f}')
        where = (f'кисть «{brush.name}» {W / px:g} мм, нажим {pressure:g}, краска L {Lk:.1f}, подложка L {Lp:.1f} '
               f'{"wet" if wet else "dry"}{", со светом" if light else ""}')
        raise ValueError(f'предел_светлоты: L {target:g} недостижимо — {where}: {"largest" if zn > 0 else "smallest"} '
                         f'{pr_L:.1f} ±{pr_osh:.1f} нагрузкой {best[0]:g}, проходов {best[1]}{advice}')
    d_ = otvet_dlya(*choice)
    if limit:
        s_predelom(d_, best)
    d_['words'] = words(d_)
    return d_
