"""К-4: мерка манеры по картинке — у образца живописи и у холста одной линейкой, и разница между ними.

Всё, что меряется у образца, меряется по картинке, и тем же счётом — у холста. Картинка
сначала приводится к рабочему масштабу `РАБОЧИЙ` px/мм (по px/мм картины), поэтому миллиметры у обоих — одни.

- **палитра** — цвет, размытый на 0,5 мм, ступенями OKLab `СТУПЕНЬ` по L, a, b: `'mixes'` — сколько ступеней
  покрывают 90 % площади, `'eff'` — exp(энтропия) долей, `'главные'` — до 8 ступеней (доля, '#rrggbb');
- **тон в пятне** — σ светлоты L (серая шкала 0–255) вокруг размытого на пятно `ПЯТНО` мм, по пикселю: p10, p50, p90;
  **цвет в пятне** — то же по a, b OKLab (длина отклонения);
- **края** — L клетками 0,5 мм, перепад на 2 мм не меньше `ПОРОГ_КРАЯ` L (`глаз._края`): `'share'` клеток-краёв,
  `'жёстких'` — доля жёстких среди краёв (больше 60 % перепада на один шаг 0,5 мм), `'мягких'`;
- **направления** — тензор структуры светлоты в окне `окно` мм (места шагом пол-окна): направление хода — поперёк
  перепада, ° 0–180 (0 — вдоль x, 90 — вдоль y вниз), `'order'` — когерентность 0–1 (1 — все штрихи окна
  параллельны), сектора по 30° с долями (вес — порядок), `'eff'`, `'at_neighbours'` — медиана разности направлений
  соседних мест, °;
- **штрих** — длина и ширина штриха в каждом месте: на скольких мм корреляция фактуры (светлота минус размытая на
  пятно) вдоль направления места и поперёк падает до половины (сдвиги `ЛАГИ` 0,5–16 мм): p10, p50, p90 мм, σ/ср,
  `'eff'` — exp(энтропия) октав (ступени вдвое, как у `однообразие`), `'on_floor'` — доля мест короче первого сдвига
  0,5 мм: где их больше половины, штрих в разницу не идёт («уже 0,5 мм — не различается»);
- **ширина мазка** — пятно-ход поперёк направления места: хорды между краями (перепад светлоты и цвета на ±1 мм от
  `ПОРОГ_КРАЯ`) по линиям через 2 мм поперёк хода; край, по обе стороны которого один замес (`ЗАМЕС`, `ЗАМЕС_L`),
  хорду не рвёт — ходы одного замеса внахлёст меряются одним пятном; хорда — мазок, если её края идут лентой вдоль
  хода (на соседней линии те же края ±0,5 мм) и внутри есть фактура мельче `ФАКТУРА` (не ровнее `ФОН` L: ровный
  грунт, зазор между ходами или заливка — фон, не мазок); верно ~2–15 мм, шкала `ШИРИНА_МАЗКА` 1–20 мм: p10, p50, p90, σ/ср, `'eff'` октав, `'chords'`, `'шире'` — доля хорд шире 20 мм,
  `'фон'` — доля площади без фактуры. Мазки на штуки не разбираются;
- **предел** — сколько мм занимают `разбор.ПРЕДЕЛ_PX` px снимка: признак мельче не различается и говорится словом, а не
  числом (растянутый до 4 px/мм снимок своего пикселя не прячет);
- **мазки разбором** (Мн-1, Мн-1б, `разбор.py`) — мазки-кандидаты по лестнице уменьшений снимка: длина, ширина, длина к
  ширине — процентилями обычных мазков, и только если их подтверждает тот же снимок в √2 раз мельче (иначе слово);
  счёт мазков не мельче предела на дм², доли протяжек и ударов, доля площади без мазков; с образцом сравниваются на
  общем пределе;
- **края пятен** — доля прямых, ширина перехода края;
- у холста ещё **мазки** — по журналу (`однообразие`): длина и ширина мм, наклон — тем, кто писал.

Холст только читается. Случайных чисел нет."""
import math
import os

import numpy as np

from . import eye
from . import analysis as R_
from . import quick
from .measure_file import File

WORKING = 4.0             # px/мм счёта
STEP = 0.02            # ступень замеса в OKLab (та же, что «на глаз» у `однообразие`)
BLOT = 4.0               # мм: размер пятна для разброса тона внутри
THRESHOLD_EDGES = 8.0          # L: перепад, от которого место — край (как у `виды`)
LAGS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)    # мм: сдвиги корреляции штриха; длиннее последнего — «от 16 мм»
PORYADOK = 0.15            # места с меньшей когерентностью в «у соседей» не идут
WIDTH_STROKE = (1.0, 20.0)  # мм: шкала ширины мазка по картинке
LINES = 2.0               # мм: шаг линий поперёк хода
BACKGROUND = 1.0                 # L: фактура (светлота минус размытая на 1 мм) ровнее — фон без мазка (доля 'фон')
TEXTURE = 0.5             # мм: середина хорды — фон, если фактура мельче ФАКТУРА ровнее ФОН; мерой 1 мм край хода
                          # заходит в зазор грунта 2–3 мм между ходами, и зазор шёл мазком
BLUR, PEREPAD = 0.5, 1.0  # мм: края хорд — по цвету, размытому на РАЗМЫВ, перепад на ±ПЕРЕПАД
MIX = 255 * STEP     # a, b ×255: по обе стороны края цвет ближе — один замес, край хорду не рвёт
MIX_L = 2 * THRESHOLD_EDGES  # L: и светлота ближе (полоса набора, борозда ворса внутри хода)
LITTLE_CHORDS = 20            # хорд меньше — ширина мазка в разницу не идёт
HALF_CHORDS = 2.0           # мм: уже хорды не читаются (края — перепад на ±1 мм)
ON_HALF_CHORDS = 0.1        # доля хорд у пола, от которой у снимка ширина по хордам не называется (p10 — уже пол)
STEP_EDGES = 0.5            # мм: шаг клетки жёстких краёв; предел снимка грубее — жёсткий край не различается
CONFIRMED = 0.2        # p50 длины и ширины мазков на снимке в √2 раз мельче — в этой доле: размер подтверждён картинкой
ON_HALF = 0.5             # доля мест на первом сдвиге, от которой штрих не различается


class Measure:
    """Мерка одной картинки: `сводка` — словарь разделов ('палитра', 'tone_in_patch', 'color_in_patch', 'edges',
    'directions', 'штрих', у холста ещё 'stroke_list'); `м['edges']` — то же, что `м.сводка['edges']`; `массивы` — карты
    рабочего масштаба для листа; `слова` — строкой (print); `откуда` — {'angle' меренного куска в px картинки, 'сторона' px картины,
    'limit_', 'window'}."""
    __slots__ = ('summary', 'arrays', 'words', 'what', 'px_on_mm', 'size', 'from_where', 'file_name')

    def album(self, path=None, n_spots=None, cores=None):
        """Мн-3: самые непохожие места картинки ×2, под каждым — его числа и адрес в px; один PNG. Подробно — `кисть.альбом`."""
        from .album import album
        return album(self, None, path, n_spots, cores)

    def __getitem__(self, key):
        return self.summary[key]

    def stroke(self, x, y):
        """Форма мазка разбора в точке (x, y) px меренного куска (у образца с областью — от её угла): `разбор.форма` — словарь
        с 'word'; нет мазка — None."""
        r_ = self.arrays['analysis']
        S = r_['marks']
        j = int(S[int(y), int(x)]) if 0 <= y < S.shape[0] and 0 <= x < S.shape[1] else 0
        return R_.shape(r_, j - 1) if j else None

    def __repr__(self):
        return self.words


class _Arrays(dict):
    """Карты мерки; 'картинка' и 'tone_in_patch' мерки, прочитанной из файла, считаются из снимка, когда их спросят."""

    def __missing__(self, key):
        if key == 'picture':
            self[key] = _to_working(self['snapshot'], self['px_on_mm'])
        elif key == 'tone_in_blot':
            self[key] = _tone_in_blot(eye._L(quick.oklab(self['picture'].astype(np.uint8))[..., 0]))[0]
        else:
            raise KeyError(key)
        return self[key]


class Manner:
    """Ответ `х.манера`: `холст`, `образец` — `Мерка` (образца может не быть), `разница` — {признак: {'canvas',
    'sample', 'times'}}, `слова` — отчёт строкой; `сводка` — сводка холста (`м['directions']`); `лист` — PNG-массив
    «картинка | направления | края и хорды ширины мазка | мазки разбором» для холста и образца; `места` — с образцом: клетки холста, где
    он пестрее или однообразнее образца (`места_манеры`), худшие первыми; без образца — []; `перевод` — с образцом: мазок
    образца в долях его стороны, переведённый в мм этого холста, и кисти пресетов рядом (`перевод_манеры`)."""
    __slots__ = ('canvas', 'sample', 'difference', 'words', 'sheet', 'spots', 'translation')

    def album(self, path=None, n_spots=None, cores=None):
        """Мн-3: самые непохожие места образца ×2 и те же места холста рядом, под каждым — его числа и адрес; один PNG. Без
        образца — места холста. Подробно — `кисть.альбом`."""
        from .album import album
        if self.sample is None:
            return album(self.canvas, None, path, n_spots, cores)
        return album(self.sample, self.canvas, path, n_spots, cores)

    @property
    def summary(self):
        return self.canvas.summary

    def __getitem__(self, key):
        return self.canvas.summary[key]

    def __repr__(self):
        return self.words


# ---------------------------------------------------------------- счёт

def _gaussian(a, σ):
    from scipy import ndimage
    return ndimage.gaussian_filter(a, σ, mode='reflect') if σ > 0 else a


class _Blur:
    """Размытая светлота: одна σ считается один раз."""
    def __init__(self, L):
        self.L, self.was = L, {}

    def __call__(self, σ):
        if σ not in self.was:
            self.was[σ] = _gaussian(self.L, σ)
        return self.was[σ]


def _to_working(rgb, px_on_mm):
    """sRGB 0–255 (В, Ш, 3) при px_на_мм -> sRGB float рабочего масштаба."""
    from PIL import Image
    k = WORKING / float(px_on_mm)
    a8 = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    if abs(k - 1.0) < 1e-6:
        return a8.astype(np.float64)
    sh_, in_ = max(8, int(round(a8.shape[1] * k))), max(8, int(round(a8.shape[0] * k)))
    return np.asarray(Image.fromarray(a8).resize((sh_, in_), Image.LANCZOS), np.float64)


def _eff(shares):
    p = np.asarray(shares, np.float64)
    p = p[p > 0] / p.sum()
    return float(math.exp(-(p * np.log(p)).sum())) if p.size else 0.0


def _pc(v, n=2):
    v = np.asarray(v, np.float64).ravel()
    v = v[np.isfinite(v)]
    if not v.size:
        return None
    p10, p50, p90 = np.percentile(v, [10, 50, 90])
    avg = float(v.mean())
    return {'p10': round(float(p10), n), 'p50': round(float(p50), n), 'p90': round(float(p90), n), 'avg': round(avg, n),
            'sigma/mean': round(float(v.std()) / avg, 3) if avg > 1e-9 else None}


def _palette(rgb, lab):
    smooth = np.stack([_gaussian(lab[..., i], 0.5 * WORKING) for i in range(3)], -1)
    key = np.floor(smooth / STEP).astype(np.int64).reshape(-1, 3)
    low_side = key.min(0)
    row = key.max(0) - low_side + 1
    ref = ((key[:, 0] - low_side[0]) * row[1] + key[:, 1] - low_side[1]) * row[2] + key[:, 2] - low_side[2]   # порядок — по L, a, b
    n = np.bincount(ref)
    exists = np.flatnonzero(n)
    n = n[exists]
    poryadok = np.argsort(-n, kind='stable')
    shares = n[poryadok] / n.sum()
    mix_count = int(np.searchsorted(np.cumsum(shares), 0.9) + 1)
    main = []
    sums = [np.bincount(ref, rgb[..., i].ravel())[exists] for i in range(3)]      # целые: порядок суммы не важен
    for j in poryadok[:8]:
        main.append((round(float(n[j] / n.sum()), 3), eye.hex_(np.array([with_[j] for with_ in sums]) / n[j])))
    return {'mix_count': mix_count, 'steps': int(len(n)), 'eff': round(_eff(n), 1), 'main': main}


def _directions(L, window_px, blurred=None):
    Lg = (blurred or _Blur(L))(0.5 * WORKING)
    gy, gx = np.gradient(Lg)
    σ = window_px / 2.0
    step = max(1, int(window_px // 2))
    grid = quick.Grid(gx, σ, step // 2, step)
    Jxx, Jyy, Jxy = (grid.blur(v) for v in (gx * gx, gy * gy, gx * gy))
    tone_drop = 0.5 * np.degrees(np.arctan2(2 * Jxy, Jxx - Jyy))
    θ = (tone_drop + 90.0) % 180.0                                       # ход — поперёк перепада
    with_ = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / np.maximum(Jxx + Jyy, 1e-9)
    k_ = np.floor(((θ + 15.0) % 180.0) / 30.0).astype(int)
    weights = np.bincount(k_.ravel(), weights=with_.ravel(), minlength=6)
    shares = weights / max(weights.sum(), 1e-12)
    main = [(int(i) * 30, round(float(shares[i]), 3)) for i in np.argsort(-shares, kind='stable')[:3] if shares[i] > 0]
    z = (with_ * np.exp(2j * np.radians(θ))).sum() / max(with_.sum(), 1e-12)
    R = float(abs(z))
    various = []
    for a, b, ca, cb in ((θ[:, 2:], θ[:, :-2], with_[:, 2:], with_[:, :-2]), (θ[2:], θ[:-2], with_[2:], with_[:-2])):   # через окно
        d = np.abs(a - b) % 180.0
        d = np.minimum(d, 180.0 - d)
        various.append(d[(ca > PORYADOK) & (cb > PORYADOK)])
    various = np.concatenate(various)
    summary = {'main': main, 'eff': round(_eff(weights), 2), 'poryadok': round(float(np.median(with_)), 3),
              'sigma': round(float(np.degrees(math.sqrt(max(-2 * math.log(max(R, 1e-12)), 0.0))) / 2), 1),
              'at_neighbours': round(float(np.median(various)), 1) if various.size else None, 'n_spots': int(θ.size)}
    return summary, θ, with_, step


def _hatchline(L, θ, window_px, step, limit=0.0, blurred=None):
    """Длина и ширина штриха в каждом месте: расстояние, на котором корреляция фактуры (светлота минус размытая на
    пятно) вдоль направления места и поперёк него падает до половины; сдвиги — `ЛАГИ` мм по 6 направлениям через 30°."""
    blurred = blurred or _Blur(L)
    h = blurred(0.25 * WORKING) - blurred(BLOT * WORKING / 2.0)
    σ = window_px / 2.0
    grid = quick.Grid(h, σ, step // 2, step)
    E = np.maximum(grid.shift(0, 0), 1e-9)
    C = np.ones((6, len(LAGS)) + E.shape)
    along_i = np.round(θ / 30.0).astype(int) % 6
    across_i = (along_i + 3) % 6
    for i in range(6):
        u = math.radians(30 * i)
        wait = [along_i == i, across_i == i]                         # места, где корреляция ещё не упала до половины
        for j, d in enumerate(LAGS):
            nodes = wait[0] | wait[1]
            if not nodes.any():
                break
            dx, dy = int(round(d * WORKING * math.cos(u))), int(round(d * WORKING * math.sin(u)))
            C[i, j] = grid.shift(dy, dx, nodes) / E
            wait = [m_ & (C[i, j] >= 0.5) for m_ in wait]
    lag = np.log(np.asarray(LAGS))

    def to_half(c):                                    # c (лаги, …) -> мм, где корреляция падает до 0,5
        below = c < 0.5
        first_idx = np.where(below.any(0), np.argmax(below, 0), len(LAGS))
        response = np.full(c.shape[1:], LAGS[-1] * 1.0)
        for j in range(len(LAGS)):
            where = first_idx == j
            if j == 0:
                response[where] = LAGS[0]                     # короче первого сдвига — «до 0,5 мм»
            else:
                a, b = c[j - 1][where], c[j][where]
                t = np.clip((a - 0.5) / np.maximum(a - b, 1e-9), 0, 1)
                response[where] = np.exp(lag[j - 1] + t * (lag[j] - lag[j - 1]))
        return response
    len_ = to_half(np.take_along_axis(C, along_i[None, None], 0)[0])
    wid = to_half(np.take_along_axis(C, across_i[None, None], 0)[0])
    log2 = lambda v: np.floor(np.log2(v) + 1e-9).astype(int).ravel()
    with_ = {'length': _pc(len_), 'width': _pc(wid)}
    for k_, v in (('length', len_), ('width', wid)):
        with_[k_]['eff'] = round(_eff(np.unique(log2(v), return_counts=True)[1]), 2)
        with_[k_]['on_half'] = round(float((v <= max(LAGS[0], limit) + 1e-9).mean()), 3)
        with_[k_]['half'] = max(LAGS[0], round(limit, 2))
        if limit > LAGS[0] and with_[k_]['on_half'] > ON_HALF:               # пиксель снимка, а не штрих: числа нет
            with_[k_].update({and_: None for and_ in ('p10', 'p50', 'p90', 'avg', 'sigma/mean', 'eff')})
    with_['until'] = LAGS[-1]
    return with_, len_, wid


def _width_stroke(L, lab, θ, log, step, limit=0.0, blurred=None):
    """Ширина мазка по картинке: хорды между краями по линиям поперёк хода места (через `ЛИНИИ` мм, 6 направлений
    через 30°). Край — местный максимум перепада |c(t + 1 мм) − c(t − 1 мм)| светлоты L и a, b OKLab ×255 от
    `ПОРОГ_КРАЯ` (как у «края»), по цвету, размытому на `РАЗМЫВ`. Края, по обе стороны которых один замес (`скоро.замесы`, порог `ЗАМЕС_L`),
    хорду не рвут: ходы одного замеса внахлёст меряются одним пятном. Хорда идёт в счёт, если место у её середины — с ходом этого направления (порядок
    от `ПОРЯДОК`), её края есть и на соседней линии (±0,5 мм — лента вдоль хода) и фактура мельче `ФАКТУРА` в середине хорды
    не ровнее `ФОН`."""
    from scipy import ndimage
    V_, SH_ = L.shape
    blurred = blurred or _Blur(L)
    kan = [blurred(BLUR * WORKING)] + [_gaussian(lab[..., i] * 255.0, BLUR * WORKING) for i in (1, 2)]
    fact, chalk = (np.sqrt(_gaussian((blurred(0.25 * WORKING) - blurred(r_ * WORKING)) ** 2, r_ / 2 * WORKING))
                for r_ in (1.0, TEXTURE))
    k = int(round(PEREPAD * WORKING))
    add = int(round(0.5 * WORKING))
    lo, hi = WIDTH_STROKE
    R = math.hypot(V_, SH_)
    t = np.arange(-R / 2, R / 2, 1.0)
    of = np.arange(-R / 2, R / 2, LINES * WORKING)
    wid, wider, chords = [], 0, []
    for i in range(6):
        u = math.radians(30 * i + 90)                                  # линия — поперёк хода 30·i°
        ux, uy = math.cos(u), math.sin(u)
        row = of[np.abs(of) <= 0.5 * (V_ * abs(ux) + SH_ * abs(uy)) + 1.0, None]   # прочие линии картинки не задевают
        X = SH_ / 2 + row * -uy + t[None] * ux
        Y = V_ / 2 + row * ux + t[None] * uy
        inside = (X >= 0) & (X <= SH_ - 1) & (Y >= 0) & (Y <= V_ - 1)
        fit = np.zeros_like(inside)
        fit[:, k:-k] = inside[:, 2 * k:] & inside[:, :-2 * k]
        g_ = np.flatnonzero(fit)
        square, prof = 0.0, []
        for c in kan:
            p_ = ndimage.map_coordinates(c, [Y.ravel(), X.ravel()], order=1, mode='nearest')
            prof.append(p_)
            square = square + (p_[g_ + k] - p_[g_ - k]) ** 2
        tone_drop = np.zeros(X.shape)
        tone_drop.ravel()[g_] = np.sqrt(square)
        peak = (tone_drop >= THRESHOLD_EDGES) & (tone_drop >= ndimage.maximum_filter1d(tone_drop, 2 * k + 1, axis=1))
        peak[:, 1:] &= ~peak[:, :-1]                                     # из подряд — первый
        line, e = np.nonzero(peak)
        n = X.shape[1]
        live = quick.mixes(prof, line, e, k, n, MIX, MIX_L)
        line, e = line[live], e[live]
        r, a, b = line[:-1], e[:-1], e[1:]
        yes = (line[1:] == r) & ((b - a) / WORKING >= lo)
        r, a, b = r[yes], a[yes], b[yes]
        m = (a + b) // 2
        gi = np.clip(np.rint((Y[r, m] - step // 2) / step).astype(np.int64), 0, θ.shape[0] - 1)
        gj = np.clip(np.rint((X[r, m] - step // 2) / step).astype(np.int64), 0, θ.shape[1] - 1)
        yes = (np.rint(θ[gi, gj] / 30.0).astype(np.int64) % 6 == i) & (log[gi, gj] >= PORYADOK)
        r, a, b = r[yes], a[yes], b[yes]
        nearby = np.zeros((peak.shape[0] + 2, n), bool)                  # где на линии край ближе `доп`
        nearby[1:-1] = ndimage.maximum_filter1d(peak.astype(np.uint8), 2 * add + 1, axis=1, mode='constant') > 0
        yes = (nearby[r, a] & nearby[r, b]) | (nearby[r + 2, a] & nearby[r + 2, b])      # строка q — в `рядом` строкой q + 1
        r, a, b = r[yes], a[yes], b[yes]
        if not len(r):
            continue
        len_ = b - a > 2 * k + 2
        s0, s1 = np.where(len_, a + k, a), np.where(len_, b - k + 1, b + 1)
        whose = np.repeat(np.arange(len(r)), s1 - s0)
        num = r[whose] * n + s0[whose] + np.arange(len(whose)) - np.r_[0, np.cumsum(s1 - s0)[:-1]][whose]
        middle = ndimage.map_coordinates(chalk, [Y.ravel()[num], X.ravel()[num]], order=1, mode='nearest')
        yes = quick.medians(middle, whose, len(r)) >= BACKGROUND
        r, a, b = r[yes], a[yes], b[yes]
        w = (b - a) / WORKING
        wider += int((w > hi).sum())
        yes = w <= hi
        w, r, a, b = w[yes], r[yes], a[yes], b[yes]
        wid += list(w)
        chords += list(zip(w, X[r, a], Y[r, a], X[r, b], Y[r, b]))
    wid = np.asarray(wid)
    with_ = _pc(wid) if wid.size else {'p10': None, 'p50': None, 'p90': None, 'avg': None, 'sigma/mean': None}
    with_['eff'] = round(_eff(np.unique(np.floor(np.log2(wid) + 1e-9), return_counts=True)[1]), 2) if wid.size else None
    with_['chords'] = int(wid.size)
    with_['wider'] = round(wider / max(wid.size + wider, 1), 3)
    with_['background'] = round(float((fact < BACKGROUND).mean()), 3)
    with_['palette_scale'] = WIDTH_STROKE
    half = max(HALF_CHORDS, limit)
    with_['half'] = round(half, 2)
    with_['on_half'] = round(float((wid <= half + 0.25).mean()), 3) if wid.size else 0.0
    if limit > LAGS[0] and with_['on_half'] > ON_HALF_CHORDS:                 # низ шкалы и пиксель снимка, а не мазок
        with_.update({and_: None for and_ in ('p10', 'p50', 'p90', 'avg', 'sigma/mean', 'eff')})
    return with_, chords


def _share(v, w, q):
    """Взвешенный квантиль: у мазков с весом `w` доля `q` веса лежит не выше ответа."""
    i = np.argsort(v, kind='stable')
    c = np.cumsum(w[i])
    return float(v[i][min(int(np.searchsorted(c, q * c[-1])), len(i) - 1)])


def _pc_v(v, w, n=2):
    return {and_: round(_share(v, w, q), n) for and_, q in (('p10', 0.1), ('p50', 0.5), ('p90', 0.9))}


def _int(r_):
    """Номера обычных мазков разбора и их медиана ширины по площади: целых (без полей), не у́же её половины. Мало — None."""
    resp_ = r_['areas']
    c_ = np.flatnonzero(~resp_['at_edge'] & (resp_['weight'] > 0) & r_['strokes'])
    if len(c_) < R_.LITTLE_STROKES:
        return None
    return c_[resp_['width'][c_] >= 0.5 * _share(resp_['width'][c_], (resp_['weight'] * resp_['area'])[c_], 0.5)]


def _sizes(r_, px, side):
    """Обычный мазок разбора: длина, ширина, длина к ширине — процентилями по числу целых мазков (без полей) не у́же половины
    ширины, на которую приходится половина площади мазков: мельче — клочки, и сколько их, решает предел снимка, а не картина.
    'в долях' — длина и ширина в долях длинной стороны картины (`сторона` px), 'in_widths' — в ширинах кисти (p50 ширины):
    от масштаба мм не зависят. 'range_' — на сколько медиана может стоять иначе из-за малого числа мазков (σ ранга медианы
    при их весах), доля. Мало мазков — None."""
    g_ = _int(r_)
    if g_ is None:
        return None
    d_, sh_, weight, pl = (r_['areas'][and_][g_] for and_ in ('length', 'width', 'weight', 'area'))
    span = 0.0
    for v, w in ((d_, weight), (sh_, weight), (sh_, weight * pl)):             # и порог W/2 стоит на медиане по площади
        σ = 0.5 * math.sqrt(float((w * w).sum())) / float(w.sum())
        m_ = _share(v, w, 0.5)
        span = max(span, *(abs(_share(v, w, min(max(0.5 + z_ * σ, 0.0), 1.0)) / m_ - 1.0) for z_ in (-1, 1)))
    W = _share(sh_, weight, 0.5)
    return {'length': _pc_v(d_ / px, weight), 'width': _pc_v(sh_ / px, weight), 'length_to_width': _pc_v(d_ / sh_, weight), 'span': span,
            'in_shares': {'length': _pc_v(d_ / side, weight, 5), 'width': _pc_v(sh_ / side, weight, 5)},
            'in_widths': {'length': _pc_v(d_ / W, weight), 'width': _pc_v(sh_ / W, weight)}}


SIZES = ('length', 'width', 'length_to_width', 'in_shares', 'in_widths')
SHAPE_CLOSE = 0.1        # ширины: p50 формы на снимке в √2 раз мельче — в этом или в `ПОДТВЕРЖДЕНО` доле: форма подтверждена


def _shape(f_):
    """Форма обычного мазка по замерам `Р.формы`: вход и сход — длина и тупость p10–p50–p90 (ширин кисти), доли концов по
    именам (`рука.торец`), прядей на рваном, изгиб. Мазков с видными концами меньше `Р.МАЛО_МАЗКОВ` — None."""
    from . import hand
    f_ = [z_ for z_ in f_ if z_['W'] >= hand.VISIBLE and z_['length_to_width'] >= hand.SHORT]
    if len(f_) < R_.LITTLE_STROKES:
        return None
    weight = np.array([z_['weight'] for z_ in f_])
    with_ = {'stroke_count': len(f_), 'curvature': _pc_v(np.array([z_['curvature'] for z_ in f_]), weight, 3)}
    for and_ in ('entry', 'convergence'):
        with_[and_] = {k_: _pc_v(np.array([z_[and_][k_] for z_ in f_]), weight, 3) for k_ in ('length', 'bluntness')}
        with_[and_]['narrowed'] = round(float((weight * [hand.narrowed(z_[and_]) for z_ in f_]).sum() / weight.sum()), 3)
        t_ = np.array([z_['W'] >= hand.VISIBLE_END for z_ in f_])    # торцы — только у мазков, где зуб шире предела снимка
        with_[and_]['end_faces'] = None
        if t_.sum() >= R_.LITTLE_STROKES:
            names = np.array([hand.end_face(z_[and_], z_['W']) for z_ in f_])
            with_[and_]['end_faces'] = {n_: round(float((weight * t_ * (names == n_)).sum() / (weight * t_).sum()), 3)
                             for n_ in ('straight_line', 'round', 'narrowed', 'torn')}
    with_['торцы видны у'] = int(sum(z_['W'] >= hand.VISIBLE_END for z_ in f_))
    return with_


def _shape_diverged(a, b):
    """Что в форме на снимке мельче вышло другим: строка «сход 0,3 вместо 0,5 ширины» или ''."""
    no = []
    for and_, k_, word in (('entry', 'length', 'entry'), ('convergence', 'length', 'convergence'),
                        ('entry', 'bluntness', 'тупость входа'), ('convergence', 'bluntness', 'exit_bluntness')):
        v, w = a[and_][k_]['p50'], b[and_][k_]['p50']
        if abs(v - w) > max(SHAPE_CLOSE, CONFIRMED * v):
            no.append(f'{word} {_ch_(w, 2)} вместо {_ch_(v, 2)} ширины')
    return ', '.join(no)


def _why(size_pre, size2, span, before):
    """Чем размер не подтвердился на снимке в √2 раз мельче — только то, что на самом деле разошлось. Про предел — когда
    ширина мазка у него (полоса самого мелкого уровня разбора) и ушла вместе с ним."""
    if size2 is None:
        return f'на снимке в 1,4 раза мельче целых мазков меньше {R_.LITTLE_STROKES}'
    ushlo = {and_: size2[and_]['p50'] / size_pre[and_]['p50'] - 1.0 for and_ in ('width', 'length')}
    not_ = [and_ for and_ in ushlo if abs(ushlo[and_]) > CONFIRMED]
    than = ', '.join(f'{and_} {_ch_(size2[and_]["p50"])} вместо {_ch_(size_pre[and_]["p50"])} мм' for and_ in not_ or
                    [max(ushlo, key=lambda and_: abs(ushlo[and_]))])
    response = f'на снимке в 1,4 раза мельче {than}'
    if not not_:                                                    # по отдельности в доле, не сошлась сумма ошибок
        response += (f' ({_ch_(100 * max(abs(v) for v in ushlo.values()), 0)} %), и мазков мало — медиана гуляет на '
                  f'{_ch_(100 * span, 0)} %; вместе больше {_ch_(100 * CONFIRMED, 0)} %')
    elif span > 0.5 * CONFIRMED:
        response += f'; мазков мало — медиана гуляет на {_ch_(100 * span, 0)} %'
    if ushlo['width'] > CONFIRMED and size_pre['width']['p50'] <= before * R_.BAND[1] / R_.BAND[0]:
        response = f'ширина у предела снимка ({_ch_(before)} мм) и уходит вместе с ним: {response}'
    return response


def _analysis(snapshot, px_on_mm, limit=None, side=None):
    """Мазки-кандидаты и края пятен снимка: (сводка мазков, сводка краёв, разбор). `предел` мм грубее предела снимка —
    лестница разбора кончается на нём (у двух картинок разного разрешения — один счёт). `сторона` px — длинная сторона всей
    картины, если снимок — её кусок. Размер — число, только если его подтверждает сама картинка: тот же разбор снимка в √2
    раз мельче (предел — во столько же раз грубее) даёт p50 длины и ширины в `ПОДТВЕРЖДЕНО` и медиана не держится на горстке
    областей; иначе — слово с тем, что не сошлось. Форма — так же, своим подтверждением (`_форма`)."""
    px = float(px_on_mm)
    before_px = max(float(limit or 0.0) * px, R_.LIMIT_PX)
    before = before_px / px
    side = float(side or max(snapshot.shape[:2]))
    r_ = R_.parse(snapshot, before_px)
    r_['px_on_mm'] = px
    resp_ = r_['areas']
    r_['strokes'] = R_.normal_width(resp_)[1]
    all_area = float(snapshot.shape[0] * snapshot.shape[1])
    weight = resp_['weight'] * r_['strokes']
    count = float(weight.sum())
    with_ = {'stroke_count': int(round(count)), 'limit': round(before, 3), 'word': None, 'side': round(side / px, 1),
         'per_dm2': round(count / (all_area / (px * 100.0) ** 2), 1),
         'no_strokes': round(float(np.clip(1.0 - (weight * resp_['area']).sum() / all_area, 0.0, 1.0)), 3),
         'fields': round(float(np.clip((resp_['weight'] * ~r_['strokes'] * resp_['area']).sum() / all_area, 0.0, 1.0)), 3)}
    prt = float(weight[resp_['kind'] == 'stretch'].sum())
    with_['shares'] = {'stretches': round(prt / max(count, 1e-9), 3), 'hits': round(1.0 - prt / max(count, 1e-9), 3)}
    with_.update({and_: None for and_ in SIZES + ('shape',)})
    size_pre = _sizes(r_, px, side)
    int_ = _int(r_)
    r_['shapes'] = [] if int_ is None else R_.shapes(r_, int_)
    shape = _shape(r_['shapes'])
    r2, size2 = None, None
    if (size_pre is not None and size_pre['span'] <= CONFIRMED) or shape is not None:
        # снимок мельче и предел его грубее: размер, который идёт от предела, уйдёт вместе с ним
        finer = R_._to_level(r_['picture'], math.sqrt(2.0))
        r2 = R_.parse(finer, before_px) if min(finer.shape[:2]) >= R_.SIDE_MIN else None
        if r2 is not None:
            r2['strokes'] = R_.normal_width(r2['areas'])[1]
            size2 = _sizes(r2, px / math.sqrt(2.0), side / math.sqrt(2.0))
    if size_pre is None:
        with_['word'] = (f'целых мазков {int((~resp_["at_edge"] & (resp_["weight"] > 0) & r_["strokes"]).sum())} — мало, размеры не называются; мазок уже '
                      f'{_ch_(before)} мм или ближе к соседу, чем ступень краски, не различается')
    elif size_pre['span'] > CONFIRMED:
        with_['word'] = (f'размер держится на горстке крупных областей (медиана гуляет на {size_pre["span"] * 100:.0f} %): мазков, '
                      'по которым назвать размер, мало — размеры не числом')
    else:
        ushlo = None if size2 is None else max(abs(size2[and_]['p50'] / size_pre[and_]['p50'] - 1.0) for and_ in ('length', 'width'))
        if ushlo is not None:                                      # две независимые ошибки: от предела и от малого числа мазков
            ushlo = math.hypot(ushlo, size_pre['span'])
        with_['confirmed'] = None if ushlo is None else round(ushlo, 3)
        if ushlo is None or ushlo > CONFIRMED:
            with_['word'] = f'размер мазка не подтвердился: {_why(size_pre, size2, size_pre["span"], before)} — размеры не числом'
        else:
            with_.update({and_: size_pre[and_] for and_ in SIZES})
    with_['shape_word'] = None
    if shape is None:
        with_['shape_word'] = f'мазков с видными концами меньше {R_.LITTLE_STROKES}'
    else:
        c2 = _int(r2) if r2 is not None else None
        f2 = _shape(R_.shapes(r2, c2)) if c2 is not None else None
        diverged = 'мазков с видными концами мало' if f2 is None else _shape_diverged(shape, f2)
        if diverged:
            with_['shape_word'] = f'не подтвердилась: на снимке в 1,4 раза мельче {diverged}'
        else:
            with_['shape'] = shape
    if before > R_.LIMIT_PX / px * (1 + 1e-6):                             # края — на снимке, уменьшенном до общего предела
        snapshot = R_._to_level(r_['picture'], before_px / R_.LIMIT_PX)
        px = R_.LIMIT_PX / before
    k_ = R_.edges_blots(snapshot)
    p_ = k_['transition']
    edge = {'of_straight': None if k_['of_straight'] is None else round(k_['of_straight'], 3), 'borders': round(k_['borders'], 4),
            'transition': None, 'on_half': None, 'half': round(before, 3)}
    if p_.size:
        edge['on_half'] = round(float((p_ <= R_.LIMIT_PX).mean()), 3)
        if edge['on_half'] <= ON_HALF:
            edge['transition'] = round(float(np.median(p_)) / px, 2)
    return with_, edge, r_


def _tone_in_blot(L, blurred=None):
    """Разброс светлоты вокруг размытого на пятно: (карта, p10–p50–p90)."""
    sigmap = BLOT * WORKING / 2.0
    blurred = blurred or _Blur(L)
    Lf, Lc = blurred(0.25 * WORKING), blurred(sigmap)
    tone = np.sqrt(np.maximum(_gaussian((Lf - Lc) ** 2, sigmap), 0.0))
    return tone, {k_: v for k_, v in _pc(tone).items() if k_ != 'sigma/mean'}


def _edges_spots(L, px_on_mm):
    """Края по клеткам 0,5 мм: (доли, карта жёстких, карта мягких); снимок грубее `ШАГ_КРАЯ` жёстких от мягких не различает."""
    _, hard, soft = eye._edges(eye._cells(L, 2), THRESHOLD_EDGES)
    edges = hard | soft
    with_ = {'share': round(float(edges.mean()), 3), 'hard_share': round(float(hard.sum() / max(edges.sum(), 1)), 3),
         'soft': round(float(soft.sum() / max(edges.sum(), 1)), 3)}
    if R_.LIMIT_PX / float(px_on_mm) > STEP_EDGES:
        with_.update({'hard_share': None, 'soft': None})
    return with_, hard, soft


def measure(picture, px_on_mm=None, window=8.0, what='picture', region=None, light=True, limit=None,
          side=None, as_file=True):
    """К-4: мерка манеры картинки — sRGB 0–255 (В, Ш, 3), путь к PNG/JPG, `Холст` или путь к `.npz`; `px_на_мм` —
    сколько px на мм картины (у холста — его, у картинки без него — 8 и слово об этом в отчёте), `область` — кусок
    (x0, y0, x1, y1) в px картины, `свет` — холст со светом рельефа (как на снимке картины), `окно` — мм, окно
    направлений и штриха; `предел` — мм: мазки разбором не мельче этого (сравнить два снимка разного разрешения —
    с пределом грубого, `м['limit_']`); `сторона` — px длинной стороны всей картины, если картинка — её вырезка
    (с `область` и у холста — сама): от неё доли мазка. Ответ — `Мерка`; годится в `х.манера(образец=…)` и `х.однообразие(образец=…)`.
    Мерка картинки, данной путём, пишется рядом с ней файлом и в другой раз читается из него (`мерка_файл`); `файлом=False` — нет."""
    from .canvas import Canvas
    from .hints import function_taken
    function_taken('measure')
    file_name = None
    if isinstance(picture, (str, bytes)) or hasattr(picture, '__fspath__'):
        path = os.fsdecode(picture)
        picture = eye._load(path)
        file_name = File(path) if as_file and not isinstance(picture, Canvas) else None
    say, angle = '', (0, 0)
    if isinstance(picture, Canvas):
        angle = eye._frame(picture, region)[:2]
        px_on_mm = px_on_mm or picture.px_on_mm or 8.0
        side = side or max(picture.width, picture.height)
        rgb = eye._kind(picture, eye._frame(picture, region), light)
    else:
        rgb = np.asarray(picture, np.float64)
        side = side or max(rgb.shape[:2])
        if region is not None:
            x0, y0, x1, y1 = (int(v) for v in region)
            rgb, angle = rgb[y0:y1, x0:x1], (x0, y0)
        if not px_on_mm:
            px_on_mm, say = 8.0, ' (масштаб не дан — взято 8 px/мм)'
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError(f'мерка: картинка — (В, Ш, 3) sRGB 0–255, а пришло {rgb.shape}')
    snapshot = np.clip(np.round(rgb[..., :3]), 0, 255).astype(np.uint8)
    limit_mm = R_.LIMIT_PX / float(px_on_mm)
    arguments = [float(px_on_mm), float(window), None if region is None else [int(v) for v in region],
              None if limit is None else float(limit), float(side)]
    m_ = file_name and _from_file(file_name, arguments, snapshot, float(px_on_mm), what, say)
    if m_:
        return m_
    rgb = _to_working(rgb[..., :3], px_on_mm)
    window_px = window * WORKING
    if min(rgb.shape[:2]) < window_px:
        raise ValueError(f'мерка: картинка {rgb.shape[1] / WORKING:.0f}×{rgb.shape[0] / WORKING:.0f} мм меньше окна '
                         f'{window} мм — окно= меньше или кусок больше')
    lab = quick.oklab(rgb.astype(np.uint8))                       # `_к_рабочему` — целые
    L = eye._L(lab[..., 0])
    with_ = {'palette': _palette(rgb, lab)}
    sigmap = BLOT * WORKING / 2.0
    blurred = _Blur(L)
    tone, with_['tone_in_blot'] = _tone_in_blot(L, blurred)
    ab = 0.0
    for i in (1, 2):
        ab = ab + (_gaussian(lab[..., i], 0.25 * WORKING) - _gaussian(lab[..., i], sigmap)) ** 2
    ab = np.sqrt(np.maximum(_gaussian(ab, sigmap), 0.0))
    with_['color_in_patch'] = {k_: v for k_, v in _pc(ab, 4).items() if k_ != 'sigma/mean'}
    with_['edges'], hard, soft = _edges_spots(L, px_on_mm)
    with_['limit'] = round(limit_mm, 3)
    with_['directions'], θ, log, step = _directions(L, window_px, blurred)
    with_['hatchline'], len_, wid = _hatchline(L, θ, window_px, step, limit_mm, blurred)
    with_['stroke_width'], chords = _width_stroke(L, lab, θ, log, step, limit_mm, blurred)
    with_['strokes_analysis'], with_['blot_edges'], analysis = _analysis(snapshot, px_on_mm, limit, side)
    m_ = Measure()
    m_.file_name = file_name
    m_.summary, m_.what, m_.px_on_mm, m_.size = with_, what, float(px_on_mm), (rgb.shape[1] / WORKING, rgb.shape[0] / WORKING)
    m_.from_where = {'angle': tuple(int(v) for v in angle), 'side': float(side), 'limit': limit, 'window': float(window)}
    m_.arrays = _Arrays({'picture': rgb, 'direction': θ, 'poryadok': log, 'step': step, 'hard': hard, 'soft': soft,
                 'tone_in_blot': tone, 'length': len_, 'width': wid, 'chords': chords, 'snapshot': snapshot, 'analysis': analysis, 'px_on_mm': float(px_on_mm)})
    if file_name:
        self = ('picture', 'tone_in_blot', 'snapshot', 'px_on_mm', 'chords', 'analysis')
        file_name.write('measure', arguments, {
            'summary': with_, 'size': m_.size, 'from_where': m_.from_where, 'arrays': {and_: v for and_, v in m_.arrays.items() if and_ not in self},
            'chords': np.array(chords, np.float64).reshape(-1, 5), 'analysis': {and_: v for and_, v in analysis.items() if and_ != 'picture'}})
    m_.words = _words_measures(m_) + say
    return m_


def _from_file(file_name, arguments, snapshot, px_on_mm, what, say):
    """Мерка из файла рядом с картинкой или None."""
    d_ = file_name.take('measure', arguments)
    try:
        if d_ is None or d_['analysis']['marks'].shape != snapshot.shape[:2]:
            return None
        m_ = Measure()
        m_.file_name, m_.what, m_.px_on_mm = file_name, what, px_on_mm
        m_.summary, m_.size, m_.from_where = d_['summary'], d_['size'], d_['from_where']
        m_.arrays = _Arrays(d_['arrays'], chords=[tuple(h_) for h_ in d_['chords']], snapshot=snapshot,
                             analysis=dict(d_['analysis'], picture=snapshot), px_on_mm=px_on_mm)
        m_.words = _words_measures(m_) + say
        return m_
    except (KeyError, TypeError, AttributeError):                  # не наш файл
        return None


def _analysis_on_limit(m_, limit, side):
    """Сводки мазков и краёв пятен мерки `м` на другом пределе; у мерки с файлом — тоже файлом."""
    file_name, snapshot = getattr(m_, 'file_name', None), m_.arrays['snapshot']
    x, y = m_.from_where['angle']
    arguments = [m_.px_on_mm, [x, y, x + snapshot.shape[1], y + snapshot.shape[0]], float(limit), float(side)]
    response = file_name and file_name.take('strokes', arguments)
    if not response:
        response = _analysis(snapshot, m_.px_on_mm, limit, side)[:2]
        if file_name:
            file_name.write('strokes', arguments, response)
    return response


# ---------------------------------------------------------------- слова и разница

def _ch_(v, n=1):
    if v is None:
        return '—'
    v = 0.0 if abs(v) < 0.5 * 10 ** -n else float(v)                  # без «-0»
    return f'{v:.{n}f}'.replace('.', ',')


def _words_hatchline(k_, v):
    if v.get('on_half', 0) > ON_HALF:
        return f'{k_} уже {_ch_(v.get("half", LAGS[0]))} мм в {_ch_(100 * v["on_half"], 0)} % мест — не различается'
    return f'{k_} {_ch_(v["p10"])}–{_ch_(v["p90"])} мм (σ/ср {_ch_(v["sigma/mean"], 2)}, эфф {_ch_(v["eff"])})'


def _words_stroke(in_):
    background = f', фон без фактуры {_ch_(100 * in_["background"], 0)} % места' if in_['background'] >= 0.05 else ''
    if not in_['chords']:
        return f'ширина мазка по картинке: лент между краями нет{background}'
    if in_['p50'] is None:
        return (f'ширина мазка по хордам: {_ch_(100 * in_["on_half"], 0)} % хорд не шире {_ch_(in_["half"])} мм — снимок слишком мелкий, '
                f'не различается{background}')
    little = f' — мало, в разницу не идёт' if in_['chords'] < LITTLE_CHORDS else ''
    wider = f', шире {_ch_(in_["palette_scale"][1], 0)} мм — {_ch_(100 * in_["wider"], 0)} % хорд' if in_['wider'] >= 0.05 else ''
    return (f'ширина пятна-хода по хордам {_ch_(in_["p10"])}–{_ch_(in_["p50"])}–{_ch_(in_["p90"])} мм (p10–p50–p90, σ/ср '
            f'{_ch_(in_["sigma/mean"], 2)}, хорд {in_["chords"]}{little}{wider}{background})')


def _words_analysis(r_, k_):
    d_, tr = r_['shares'], lambda v, n=1: f'{_ch_(v["p10"], n)}–{_ch_(v["p50"], n)}–{_ch_(v["p90"], n)}'
    count = (f'не мельче {_ch_(r_["limit"])} мм — {r_["stroke_count"]}, на дм² {_ch_(r_["per_dm2"], 0)}; протяжек {_ch_(100 * d_["stretches"], 0)} %, '
            f'ударов {_ch_(100 * d_["hits"], 0)} %; без мазков {_ch_(100 * r_["no_strokes"], 0)} % площади, из них поля (шире '
            f'{_ch_(R_.FIELD, 0)} ширин мазка) — {_ch_(100 * r_["fields"], 0)} %')
    if r_['word']:
        mz = f'мазки разбором: {r_["word"]}; {count}'
    else:
        mz = (f'мазки разбором: длина {tr(r_["length"])} мм, ширина {tr(r_["width"])} мм (p10–p50–p90), '
              f'длина к ширине {_ch_(r_["length_to_width"]["p50"])}; в ширинах кисти (p50 ширины) длина {tr(r_["in_widths"]["length"])}, ширина '
              f'{tr(r_["in_widths"]["width"], 2)}; от длинной стороны картины {_ch_(r_["side"], 0)} мм длина '
              f'{_ch_(100 * r_["in_shares"]["length"]["p50"], 2)} %, ширина {_ch_(100 * r_["in_shares"]["width"]["p50"], 2)} %; {count}')
    mz += f'; {_words_shapes(r_)}'
    if k_['of_straight'] is None:
        return mz + '; краёв пятен нет'
    per = (f'переход {_ch_(k_["transition"])} мм' if k_['transition'] is not None else
           f'переход у {_ch_(100 * k_["on_half"], 0)} % не шире {_ch_(k_["half"])} мм — резче не различается')
    return f'{mz}; края пятен: прямых {_ch_(100 * k_["of_straight"], 0)} %, {per}'


def _words_shapes(r_):
    f_ = r_['shape']
    if f_ is None:
        return f'форма мазка: {r_["shape_word"]}'
    t_ = []
    for and_ in ('entry', 'convergence'):
        k_ = f_[and_]
        names = ('' if k_['end_faces'] is None else
                 ' (' + ', '.join(f'{n_} {_ch_(100 * v, 0)} %' for n_, v in k_['end_faces'].items() if v >= 0.005) + ')')
        t_.append(f'{and_} {_ch_(k_["length"]["p50"])} (p90 {_ch_(k_["length"]["p90"])}), тупость {_ch_(k_["bluntness"]["p50"], 2)}, сужен у '
                 f'{_ch_(100 * k_["narrowed"], 0)} %{names}')
    visible = (f'; торцы по именам — у {f_["торцы видны у"]} мазков' if f_['entry']['end_faces'] is not None else
             '; рваный торец от ровного не различается: мазки уже 12 px снимка')
    return (f'форма мазка в ширинах кисти ({f_["stroke_count"]} мазков; вход — где больше сплошной краски, рука по картинке не видна): '
            f'{"; ".join(t_)}; изгиб {_ch_(f_["curvature"]["p50"], 2)} длины{visible}')


def _words_measures(m_):
    with_ = m_.summary
    p_, t_, c_, k_, n_, sh_ = (with_[k] for k in ('palette', 'tone_in_blot', 'color_in_patch', 'edges', 'directions', 'hatchline'))
    parts = [f'{m_.what} {_ch_(m_.size[0], 0)}×{_ch_(m_.size[1], 0)} мм',
             f'замесов {p_["mix_count"]} (90 % площади; ступеней {p_["steps"]}, эфф {_ch_(p_["eff"])})',
             f'тон в пятне σ {_ch_(t_["p50"])} L (p10–p90 {_ch_(t_["p10"])}–{_ch_(t_["p90"])}), цвет в пятне {_ch_(c_["p50"], 3)}',
             f'края {_ch_(100 * k_["share"], 0)} % места, ' + (f'жёстких {_ch_(100 * k_["hard_share"], 0)} %' if k_['hard_share'] is not None else
                                                        f'жёсткие от мягких не различаются: снимок мельче {_ch_(STEP_EDGES)} мм не видит'),
             'направления ' + ', '.join(f'{g_}°±15 — {_ch_(100 * d_, 0)} %' for g_, d_ in n_['main'][:2])
             + f' (эфф {_ch_(n_["eff"])}, порядок {_ch_(n_["poryadok"], 2)}, у соседей {_ch_(n_["at_neighbours"], 0)}°)',
             'штрих фактуры: ' + ', '.join(_words_hatchline(k_, sh_[k_]) for k_ in ('length', 'width')),
             _words_analysis(with_['strokes_analysis'], with_['blot_edges']), _words_stroke(with_['stroke_width'])]
    if 'strokes' in with_:
        mz = with_['strokes']
        if mz.get('stroke_count'):
            parts.append(f'мазки журнала {mz["stroke_count"]}: длина {_ch_(mz["length"]["p10"])}–{_ch_(mz["length"]["p90"])} мм '
                         f'(σ/ср {_ch_(mz["length"]["sigma/mean"], 2)}), ширина {_ch_(mz["width"]["p10"])}–{_ch_(mz["width"]["p90"])}'
                         f' мм (σ/ср {_ch_(mz["width"]["sigma/mean"], 2)}), наклон σ {_ch_(mz["tilt_val"]["sigma"], 0)}°')
    return '; '.join(parts)


# признак: (раздел, ключ, что больше — шире, единица, знаков)
PRIZNAKI = {'mix_count': ('palette', 'mix_count', 'palette', '', 0),
            'tone_in_blot': ('tone_in_blot', 'p50', 'разброс тона в пятне', ' L', 1),
            'color_in_patch': ('color_in_patch', 'p50', 'разброс цвета в пятне', '', 3),
            'edges': ('edges', 'share', 'доля краёв', '', 3),
            'hard_share': ('edges', 'hard_share', 'доля жёстких краёв', '', 2),
            'tilt_val': ('directions', 'eff', 'разброс наклона (эфф секторов 30°)', '', 2),
            'at_neighbours': ('directions', 'at_neighbours', 'расхождение наклона соседних мест', '°', 0),
            'poryadok': ('directions', 'poryadok', 'параллельность штрихов в окне', '', 2),
            'dash_length': ('hatchline', ('length', 'p50'), 'dash_length', ' mm', 1),
            'разброс длины': ('hatchline', ('length', 'sigma/mean'), 'разброс длины штриха (σ/ср)', '', 2),
            'варианты длины': ('hatchline', ('length', 'eff'), 'варианты длины штриха (эфф октав)', '', 2),
            'dash_width': ('hatchline', ('width', 'p50'), 'dash_width', ' mm', 1),
            'width_spread': ('hatchline', ('width', 'sigma/mean'), 'разброс ширины штриха (σ/ср)', '', 2),
            'stroke_width': ('stroke_width', 'p50', 'ширина мазка (p50)', ' mm', 1),
            'разброс ширины мазка': ('stroke_width', 'sigma/mean', 'разброс ширины мазка (σ/ср)', '', 2),
            'мазков на дм²': ('strokes_analysis', 'per_dm2', 'мазков на дм²', '', 0),
            'длина мазка разбором': ('strokes_analysis', ('length', 'p50'), 'stroke_length', ' mm', 1),
            'stroke_width_parsed': ('strokes_analysis', ('width', 'p50'), 'stroke_width_parsed', ' mm', 1),
            'length_to_width': ('strokes_analysis', ('length_to_width', 'p50'), 'длина мазка к ширине', '', 1),
            'длина мазка в долях': ('strokes_analysis', ('in_shares', 'length', 'p50'), 'длина мазка от стороны картины', '', 4),
            'ширина мазка в долях': ('strokes_analysis', ('in_shares', 'width', 'p50'), 'ширина мазка от стороны картины', '', 4),
            'stroke_exit': ('strokes_analysis', ('shape', 'convergence', 'length', 'p50'), 'stroke_exit', ' ширины', 2),
            'exit_bluntness': ('strokes_analysis', ('shape', 'convergence', 'bluntness', 'p50'), 'exit_bluntness', '', 2),
            'stretches': ('strokes_analysis', ('shares', 'stretches'), 'доля протяжек', '', 2),
            'no_strokes': ('strokes_analysis', 'no_strokes', 'площадь без мазков', '', 2),
            'прямых краёв': ('blot_edges', 'of_straight', 'доля прямых краёв пятен', '', 2),
            'переход края': ('blot_edges', 'transition', 'переход края пятен', ' mm', 1)}
ON_COMMON = ('strokes_analysis', 'blot_edges')   # признаки, что сравниваются на общем разрешении двух картинок
IN_HOW_MUCH = 1.5          # от этого отношения отчёт говорит «уже» или «шире»


def _take(d, key):
    for k_ in (key if isinstance(key, tuple) else (key,)):
        d = d.get(k_) if isinstance(d, dict) else None
    return d


def _shares_on_common(h_, resp_, commons, limit):
    """Сводки мазков для сравнения в долях стороны: предел — общий в долях, а не в мм (у картины 1 м и холста 25 см он в мм
    разный). Грубая картинка — её мерка; тонкая, если у грубой размер числом, — разбором с тем же пределом в долях."""
    st = [m_['strokes_analysis']['side'] for m_ in (h_, resp_)]
    rel = [m_['limit'] / with_ for m_, with_ in zip((h_, resp_), st)]
    and_ = int(rel[1] > rel[0])                                      # грубая
    response = [m_['strokes_analysis'] for m_ in (h_, resp_)]
    if response[and_]['word'] is None and rel[1 - and_] < 0.99 * rel[and_]:
        m_ = (h_, resp_)[1 - and_]
        p_ = rel[and_] * st[1 - and_]
        response[1 - and_] = (commons[1 - and_]['strokes_analysis'] if abs(p_ - limit) < 0.01 * limit else
                        _analysis_on_limit(m_, p_, st[1 - and_] * m_.px_on_mm)[0])
    return response


def _difference(h_, resp_):
    """Штрих, у которого на любой стороне больше `НА_ПОЛУ` мест на первом сдвиге, — 'times' None и 'on_floor';
    ширина мазка, где у любой стороны хорд меньше `МАЛО_ХОРД`, — 'times' None и 'chords'. Мазки разбором и края пятен —
    на общем пределе (грубом из двух): картинка резче меряется уменьшенной, и её числа здесь другие, чем в её мерке."""
    r_ = {}
    limit = max(h_['limit'], resp_['limit'])
    commons = [m_.summary if abs(m_['limit'] - limit) < 0.01 * limit else
             dict(zip(ON_COMMON, _analysis_on_limit(m_, limit, m_['strokes_analysis']['side'] * m_.px_on_mm)))
             for m_ in (h_, resp_)]
    shares = _shares_on_common(h_, resp_, commons, limit)
    for name, (section, key, *_ ) in PRIZNAKI.items():
        a, b = (_take((common if section in ON_COMMON else m_.summary)[section], key) for m_, common in zip((h_, resp_), commons))
        if 'in_shares' in key:
            a, b = (_take(d_, key) for d_ in shares)
        k = (b / a) if a not in (None, 0) and b is not None else None
        r_[name] = {'canvas': a, 'sample': b, 'times': round(k, 2) if k is not None else None}
        if section == 'stroke_width':
            little = min(m_.summary[section]['chords'] for m_ in (h_, resp_))
            if little < LITTLE_CHORDS:
                r_[name].update({'times': None, 'chords': little})
        if section == 'hatchline':
            half = max(_take(m_.summary['hatchline'], (key[0], 'on_half')) or 0.0 for m_ in (h_, resp_))
            if half > ON_HALF:
                r_[name].update({'times': None, 'on_half': half})
    return r_


def _slova_raznicy(r_):
    already, wider = [], []
    for name, (_, _, word, unit, n) in PRIZNAKI.items():
        v = r_[name]
        k = v['times']
        if k is None:
            continue
        t = f'{word}: холст {_ch_(v["canvas"], n)}{unit}, образец {_ch_(v["sample"], n)}{unit}'
        if k >= IN_HOW_MUCH:
            already.append(f'{t} — у образца в {_ch_(k)} раза больше')
        elif k == 0:
            wider.append(f'{t} — у образца нет вовсе')
        elif k <= 1 / IN_HOW_MUCH:
            wider.append(f'{t} — у холста в {_ch_(1 / k)} раза больше')
    parts = []
    if already:
        parts.append('у холста меньше, чем у образца: ' + '; '.join(already))
    if wider:
        parts.append('у холста больше, чем у образца: ' + '; '.join(wider))
    if not parts:
        parts.append(f'по всем признакам холст и образец ближе, чем в {_ch_(IN_HOW_MUCH)} раза')
    return '. '.join(parts)


# ---------------------------------------------------------------- холст

def _strokes(h_, journal, frame, subject, stage, layer):
    from . import sameness as O_
    path = journal if journal is not None else (h_._journal_for_reading() if hasattr(h_, '_journal_for_reading') else None)   # М-10 (а)
    if path is None:
        return None
    all_items = O_.strokes_journal(path)
    zone = O_.select(all_items, subject, stage, layer, None if (subject or stage or layer) else frame)
    if not zone:
        return {'stroke_count': 0}
    resp_ = O_.report(zone)
    mm = 1.0 / float(getattr(h_, 'px_on_mm', None) or 8.0)
    def v_mm(v):
        return {k_: (round(z * mm, 2) if k_ in ('avg', 'sigma', 'p10', 'p50', 'p90') and z is not None else z)
                for k_, z in v.items()}
    return {'stroke_count': len(zone), 'length': v_mm(resp_['length']), 'width': v_mm(resp_['width']), 'tilt_val': resp_['tilt_val']}


def _brushes():
    """Ширина мм кистей `пресеты/*.json` (px пресета — при 8 px/мм): {имя файла: мм}."""
    import json
    import os
    folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'presets')
    response = {}
    for f_ in sorted(os.listdir(folder)):
        if f_.endswith('.json'):
            with open(os.path.join(folder, f_), encoding='utf-8') as p_:
                response[f_[:-5]] = json.load(p_)['width'] / 8.0
    return response


def translation_manner(mo, side_mm, px_on_mm):
    """Мн-2: мазок образца (`Мерка` мо) на холсте с длинной стороной `сторона_мм`: 'length' и 'width' мм p10–p50–p90 — те же
    доли стороны, что у образца; 'width_px' p50; 'of_brush' — {пресет: {'mm' его ширина, 'ширин' — сколько его ширин в p50
    ширины мазка}}. Только перевод чисел: кисть выбирает тот, кто пишет. Размер образца словом — {'word'}."""
    r_ = mo['strokes_analysis']
    response = {'word': r_['word'], 'side': round(float(side_mm), 1), 'sample_side': r_['side']}
    if r_['word'] is not None:
        return response
    for and_ in ('length', 'width'):
        response[and_] = {k_: round(v * side_mm, 2) for k_, v in r_['in_shares'][and_].items()}
    w = r_['in_shares']['width']['p50'] * side_mm
    response['width_px'] = round(w * px_on_mm, 1)
    response['brushes'] = {k_: {'mm': round(mm, 2), 'widths': round(w / mm, 2)} for k_, mm in _brushes().items()}
    return response


def _words_translation(p_):
    if p_['word'] is not None:
        return 'перевод в мм холста: размер мазка образца словом — переводить нечего (кроп образца с мазками или снимок крупнее)'
    tr = lambda v: f'{_ch_(v["p10"], 2)}–{_ch_(v["p50"], 2)}–{_ch_(v["p90"], 2)}'
    brushes = ', '.join(f'{k_} {_ch_(v["mm"], 2)} мм — {_ch_(v["widths"], 2)}' for k_, v in p_['brushes'].items())
    return (f'мазок образца в долях стороны на этом холсте ({_ch_(p_["side"], 0)} мм; образец {_ch_(p_["sample_side"], 0)} мм): ширина '
            f'{tr(p_["width"])} мм, длина {tr(p_["length"])} мм; p50 ширины — {_ch_(p_["width_px"])} px холста; в ширинах кистей '
            f'пресетов: {brushes}')


def manner(h_, region=None, sample=None, region_sample=None, px_on_mm_sample=None, subject=None, stage=None,
           layer=None, journal=None, light=True, window=8.0, path=None, without=None, until=None):
    """К-4: мерка манеры холста в `область` (картинкой, со светом рельефа по умолчанию — как на снимке картины) и, если
    дан `образец` (путь к картинке, массив sRGB, `Холст` или `.npz`, или готовая `Мерка`), — его мерка той же линейкой и
    разница. `px_на_мм_образца` — сколько px на мм у картины образца (без него — как у холста, и отчёт это говорит);
    `область_образца` — кусок образца в его px. Мазки холста — по журналу (`объект`, `этап`, `слой` или центром в
    области). `путь` — PNG «картинка | направления | края | мазки» холста и образца. Холст только читается."""
    from .canvas import Canvas
    h_ = eye.without_layers(h_, without, until)
    frame = eye._frame(h_, region)
    px = float(getattr(h_, 'px_on_mm', None) or 8.0)
    mh = measure(eye._kind(h_, frame, light), px, window, 'canvas', side=max(h_.width, h_.height))
    mh.from_where['angle'] = tuple(int(v) for v in frame[:2])
    mh.summary['strokes'] = _strokes(h_, journal, frame, subject, stage, layer) or {'stroke_count': None}
    mh.words = _words_measures(mh)
    mo, say = sample, ''
    if sample is not None and not isinstance(sample, Measure):
        by_path = isinstance(sample, (str, bytes)) or hasattr(sample, '__fspath__')
        pxo = px_on_mm_sample
        if not pxo and not isinstance(eye._load(os.fsdecode(sample)) if by_path else sample, Canvas):
            pxo, say = px, f' (масштаб образца не дан — взят как у холста, {_ch_(px, 1)} px/мм; px_на_мм_образца=)'
        mo = measure(sample, pxo, window, 'sample', region_sample, light)
        mo.words += say
    m_ = Manner()
    m_.canvas, m_.sample = mh, mo
    m_.difference = _difference(mh, mo) if mo is not None else {}
    m_.spots, sl = spots_manner(mh, mo, frame, px) if mo is not None else ([], '')
    m_.translation = translation_manner(mo, max(h_.width, h_.height) / px, px) if mo is not None else {}
    m_.words = mh.words + ('.\n' + mo.words + '.\n' + _words_translation(m_.translation) + '.\n' + sl + '.\n' + _slova_raznicy(m_.difference) if mo is not None else '')
    m_.sheet = _sheet([mh] + ([mo] if mo is not None else []), path)
    return m_


# ---------------------------------------------------------------- по клеткам (зеркало с адресом)

CELL_MANNER = 50.0      # мм: клетка холста; у образца меньше клетки — клетка по его меньшей стороне
SPOTS_MANNER = 8           # худших клеток в словах


def _along_cells(m_, cell_mm):
    """Клетки мерки (рабочий масштаб): [(x0, y0, x1, y1 в мм от угла картинки, тон в пятне p50, замесов)]; клетка у
    края меньше половины — не идёт."""
    rgb, tone = m_.arrays['picture'], m_.arrays['tone_in_blot']
    in_, sh_ = tone.shape
    k = max(8, int(round(cell_mm * WORKING)))
    lab = eye.oklab(rgb)
    result = []
    for y0 in range(0, in_, k):
        for x0 in range(0, sh_, k):
            y1, x1 = min(in_, y0 + k), min(sh_, x0 + k)
            if (y1 - y0) * (x1 - x0) < 0.5 * k * k:
                continue
            result.append((x0 / WORKING, y0 / WORKING, x1 / WORKING, y1 / WORKING, float(np.median(tone[y0:y1, x0:x1])),
                         _palette(rgb[y0:y1, x0:x1], lab[y0:y1, x0:x1])['mix_count']))
    return result


def spots_manner(mh, mo, frame, px_on_mm, cell=CELL_MANNER):
    """Холст по клеткам `клетка` мм против образца той же клеткой (медиана его клеток): разброс тона в пятне (p50 клетки)
    и замесы (90 % площади клетки). Место — клетка, где холст пестрее или однообразнее образца в `ВО_СКОЛЬКО` раз и
    больше по любому из двух. Ответ — (места, слова): места — словари 'frame' (px холста), 'tone_in_patch' и 'mixes' —
    (холст, образец), 'times' — образец / холст по каждому, 'word' ('однообразнее' / 'пестрее'); худшие первыми."""
    kl = min(cell, mo.size[0], mo.size[1])
    resp_ = _along_cells(mo, kl)
    if not resp_:
        return [], f'по клеткам: образец {_ch_(mo.size[0], 0)}×{_ch_(mo.size[1], 0)} мм — клеток нет'
    ton_o, zam_o = float(np.median([c[4] for c in resp_])), float(np.median([c[5] for c in resp_]))
    spots = []
    for x0, y0, x1, y1, tone, lock in _along_cells(mh, kl):
        kt = ton_o / max(tone, 1e-3)
        kz = zam_o / max(lock, 1)
        k_ = max((kt, kz, 1 / max(kt, 1e-9), 1 / max(kz, 1e-9)))
        if k_ < IN_HOW_MUCH:
            continue
        one = max(kt, kz) >= IN_HOW_MUCH
        motley = min(kt, kz) <= 1 / IN_HOW_MUCH
        word = 'однообразнее и пестрее' if one and motley else 'more_uniform' if one else 'more_varied'
        spots.append({'frame': (int(round(frame[0] + x0 * px_on_mm)), int(round(frame[1] + y0 * px_on_mm)),
                                int(round(frame[0] + x1 * px_on_mm)), int(round(frame[1] + y1 * px_on_mm))),
                      'tone_in_blot': (round(tone, 2), round(ton_o, 2)), 'mix_count': (lock, round(zam_o, 1)),
                      'times': (round(kt, 2), round(kz, 2)), 'word': word, '_k_': k_})
    spots.sort(key=lambda d_: -d_['_k_'])
    for d_ in spots:
        del d_['_k_']
    n_o = sum(1 for d_ in spots if 'more_uniform' in d_['word'])
    n_p = sum(1 for d_ in spots if 'more_varied' in d_['word'])
    ch_ = [f'по клеткам {_ch_(kl, 0)} мм (образец — медиана своих клеток: тон в пятне {_ch_(ton_o)} L, замесов {_ch_(zam_o, 0)}): '
         f'однообразнее образца в {_ch_(IN_HOW_MUCH)} раза и больше — {n_o}, пестрее — {n_p}']
    for i, d_ in enumerate(spots[:SPOTS_MANNER], 1):
        kt, kz = d_['times']
        raz = lambda k: f'в {_ch_(1 / k)} раза больше' if k < 1 else f'в {_ch_(k)} раза меньше'
        ch_.append(f'  {i}. рамка {d_["frame"]}: {d_["word"]} — тон в пятне {_ch_(d_["tone_in_blot"][0])} L ({raz(kt)}), '
                 f'замесов {d_["mix_count"][0]} ({raz(kz)})')
    return spots, '\n'.join(ch_)


# ---------------------------------------------------------------- лист

PANEL = (420, 340)


def _fit(a, frame=PANEL):
    from PIL import Image
    sh_, in_ = frame
    k = min(sh_ / a.shape[1], in_ / a.shape[0])
    im = Image.fromarray(np.clip(np.round(a), 0, 255).astype(np.uint8))
    im = im.resize((max(1, int(a.shape[1] * k)), max(1, int(a.shape[0] * k))), Image.LANCZOS)
    field = Image.new('RGB', (sh_, in_), (128, 128, 128))
    field.paste(im, (0, 0))
    return field, k


def _sheet(measures, path):
    from PIL import ImageDraw
    panels, signatures = [], []
    for m_ in measures:
        a = m_.arrays
        kar, k = _fit(a['picture'])
        panels.append(np.asarray(kar, np.float64))
        signatures.append(f'{m_.what}: картинка')
        shadow, _ = _fit(a['picture'] * 0.35 + 80)
        d_ = ImageDraw.Draw(shadow)
        θ, with_, step = a['direction'], a['poryadok'], a['step']
        r_ = max(1, math.ceil(max(θ.shape) / 32))                        # не гуще 32 штрихов по длинной стороне
        for i in range(0, θ.shape[0], r_):
            for j in range(0, θ.shape[1], r_):
                cx, cy = (step // 2 + j * step) * k, (step // 2 + i * step) * k
                r = 0.5 * r_ * step * k * (0.3 + 0.7 * min(1.0, float(with_[i, j]) / 0.6))
                dx, dy = r * math.cos(math.radians(θ[i, j])), r * math.sin(math.radians(θ[i, j]))
                d_.line([(cx - dx, cy - dy), (cx + dx, cy + dy)], fill=(255, 230, 120), width=1)
        panels.append(np.asarray(shadow, np.float64))
        signatures.append(f'{m_.what}: направления (длина — порядок)')
        k_ = np.zeros(a['hard'].shape + (3,))
        k_[a['soft']] = (40, 70, 115)                              # края приглушены: поверх — хорды
        k_[a['hard']] = (115, 115, 115)
        kr, _ = _fit(k_)
        d_ = ImageDraw.Draw(kr)
        lo, hi = WIDTH_STROKE
        for w, x0, y0, x1, y1 in a.get('chords', ()):              # хорды ширины мазка: жёлтые узкие — пурпурные широкие
            t = min(1.0, math.log(w / lo) / math.log(hi / lo))
            d_.line([(x0 * k, y0 * k), (x1 * k, y1 * k)], fill=(255, int(230 * (1 - t)), int(255 * t)), width=1)
        panels.append(np.asarray(kr, np.float64))
        signatures.append(f'{m_.what}: края (светлее — жёсткие), хорды мазка')
        r_ = a['analysis']
        S = np.r_[0, np.where(r_['strokes'], np.arange(len(r_['strokes'])) + 1, 0)][r_['marks']]   # без полей; мелкие уровни
                                                                # большого снимка — только в плитках
        b_ = np.zeros(S.shape, bool)
        b_[1:] |= S[1:] != S[:-1]
        b_[:, 1:] |= S[:, 1:] != S[:, :-1]
        k_ = np.array(r_['picture'], np.uint8)
        k_[b_] = (255, 0, 255)
        panels.append(np.asarray(_fit(k_)[0], np.float64))
        signatures.append(f'{m_.what}: мазки разбором')
    return eye._sheet(panels, signatures, path)
