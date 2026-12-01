"""Глаза: взгляд на холст в sRGB 8 бит, цвет в OKLab и светлоте L серой шкалы 0–255, разность с целью, мерки.

Холст только читается: пиксели, сиды и журнал не меняются. Все числа светлоты — L: светлота OKLab, выраженная серой
шкалой sRGB 0–255 (серый (v, v, v) имеет L = v). Цвета на входе и выходе — sRGB 0–255; холст — `х.картинка`
(линейный свет), переведённая в sRGB. Цель (образец), с которой сравнивают, — одно из: картинка (путь к PNG/JPG или
массив (В, Ш, 3) sRGB 0–255 в координатах холста), холст (`Холст` или путь к `.npz` `сохранить`), функция цвета
`f(x, y)` — x, y массивы координат холста, ответ (…, 3) sRGB 0–255.
"""
import math
import os

import numpy as np

from .paint import from_linear

# OKLab (Б. Оттоссон, 2020): линейный sRGB -> LMS -> корень кубический -> Lab
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])
_M1i, _M2i = np.linalg.inv(_M1), np.linalg.inv(_M2)
GREY_OUTSIDE = 128                       # взгляд: место рядом, где образца нет


def _lin(c):
    c = np.asarray(c, np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _srgb(l):
    l = np.clip(np.asarray(l, np.float64), 0.0, 1.0)
    return 255.0 * np.where(l <= 0.0031308, 12.92 * l, 1.055 * l ** (1 / 2.4) - 0.055)


def oklab(rgb):
    """sRGB 0–255 (…, 3) -> OKLab (…, 3): L 0–1, a, b."""
    return np.cbrt(_lin(rgb) @ _M1.T) @ _M2.T


def from_oklab(lab):
    """OKLab (…, 3) -> sRGB 0–255 (…, 3), float, обрезано в 0–255."""
    return _srgb((np.asarray(lab, np.float64) @ _M2i.T) ** 3 @ _M1i.T)


def _L(lab_L):
    """L OKLab (0–1) -> L серой шкалы 0–255."""
    return _srgb(np.asarray(lab_L, np.float64) ** 3)


def _from_L(L):
    """L серой шкалы 0–255 -> L OKLab 0–1."""
    return np.cbrt(_lin(L))


def lightness(rgb):
    """L серой шкалы: светлота OKLab цвета sRGB 0–255 (…, 3), выраженная серым sRGB 0–255 (серый (v, v, v) — L = v)."""
    return _L(oklab(rgb)[..., 0])


def color(L, C, h):
    """Цвет из L серой шкалы 0–255, хромы C OKLab и тона h (градусы, 0 — к красному, 90 — к жёлтому) -> sRGB.
    Числа — кортеж (r, g, b) целых 0–255 (годится в `мазок`); массивы — float (…, 3). `цвет(246, 0.034, 72)` —
    (255, 243, 222), #fff3de. Вне охвата sRGB — обрезано в 0–255. Обратно — `лцх`."""
    scalar = all(np.ndim(v) == 0 for v in (L, C, h))
    L, C, h = (np.asarray(v, np.float64) for v in (L, C, h))
    lab = np.stack(np.broadcast_arrays(_from_L(L), C * np.cos(np.radians(h)), C * np.sin(np.radians(h))), -1)
    rgb = from_oklab(lab)
    return tuple(int(v) for v in np.round(rgb)) if scalar else rgb


def lch(rgb):
    """sRGB 0–255 -> (L, C, h): L серой шкалы 0–255, хрома OKLab, тон в градусах 0–360. Обратное к `цвет`.
    Для массива (…, 3) — три массива."""
    lab = oklab(rgb)
    L, C = lightness(rgb), np.hypot(lab[..., 1], lab[..., 2])
    h = np.where(C < 1e-6, 0.0, np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0)
    if np.ndim(L) == 0:
        return round(float(L), 2), round(float(C), 4), round(float(h), 1)
    return L, C, h


def hex_(rgb):
    """sRGB 0–255 -> '#rrggbb'."""
    return '#%02x%02x%02x' % tuple(int(v) for v in np.clip(np.round(np.asarray(rgb, np.float64)), 0, 255))


def difference_colors(a, b):
    """Разность двух цветов sRGB 0–255 (или массивов): dL = L(a) − L(b) в серой шкале; da, db — в плоскости a, b
    OKLab; dab — длина (da, db). Числа — словарь {'dL', 'da', 'db', 'dab'}."""
    la, lb = oklab(a), oklab(b)
    dL = lightness(a) - lightness(b)
    da, db = la[..., 1] - lb[..., 1], la[..., 2] - lb[..., 2]
    if np.ndim(dL) == 0:
        return {'dL': round(float(dL), 2), 'da': round(float(da), 4), 'db': round(float(db), 4),
                'dab': round(float(np.hypot(da, db)), 4)}
    return {'dL': dL, 'da': da, 'db': db, 'dab': np.hypot(da, db)}


# ---------------------------------------------------------------- холст и цель в sRGB

def _frame(h_, region):
    """область (x0, y0, x1, y1) или None -> рамка в координатах холста, обрезанная холстом."""
    gy, gx = h_._region(region)
    if gy.stop <= gy.start or gx.stop <= gx.start:
        raise ValueError(f'глаз: область {region} мимо холста ({h_.x0}, {h_.y0}, {h_.x0 + h_.width}, {h_.y0 + h_.height})')
    return h_.x0 + gx.start, h_.y0 + gy.start, h_.x0 + gx.stop, h_.y0 + gy.stop


def _kind(h_, frame, light, force=None, surface=None):
    """Холст в рамке -> sRGB 0–255 float64 (не округлено). поверхность — Г-2, ключ вывода `Холст.картинка`."""
    if surface is None:
        return np.clip(from_linear(h_.picture(light=light, force=force, region=frame)) * 255.0, 0.0, 255.0)
    return np.clip(from_linear(h_.picture(light=light, force=force, region=frame, surface=surface)) * 255.0, 0.0, 255.0)


_CACHE = {}


def _load(path):
    """Картинка (sRGB 0–255 float) или холст по пути; последние два — в памяти, пока файл не менялся."""
    path = os.path.expanduser(str(path))
    key = (os.path.abspath(path), os.path.getmtime(path))
    if key not in _CACHE:
        if path.endswith('.npz'):
            from .canvas import Canvas
            what = Canvas.load(path, cores=1)
        else:
            from PIL import Image
            with Image.open(path) as im:
                what = np.asarray(im.convert('RGB'), np.float64)
        while len(_CACHE) >= 2:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = what
    return _CACHE[key]


def _target(target, frame, light, force=None, outside=None):
    """Цель на рамке холста -> sRGB 0–255 float64 (В, Ш, 3). вне=None — цель меньше рамки: ValueError;
    вне=число — недостающее этим серым."""
    from .canvas import Canvas
    x0, y0, x1, y1 = frame
    if isinstance(target, (str, os.PathLike)):
        target = _load(target)
    if isinstance(target, Canvas):
        gy, gx = target._region(frame)
        if gy.stop - gy.start == y1 - y0 and gx.stop - gx.start == x1 - x0:
            return _kind(target, frame, light, force)
        a = None
        if gy.stop > gy.start and gx.stop > gx.start:
            a = _kind(target, (target.x0 + gx.start, target.y0 + gy.start, target.x0 + gx.stop, target.y0 + gy.stop), light, force)
        shift_legend = (target.x0 + gx.start - x0, target.y0 + gy.start - y0)
        return _add(a, shift_legend, frame, outside, 'canvas-target')
    if callable(target):
        yy, xx = np.mgrid[y0:y1, x0:x1]
        a = np.asarray(target(xx.astype(np.float64), yy.astype(np.float64)), np.float64)
        if a.shape != (y1 - y0, x1 - x0, 3):
            raise ValueError(f'глаз: функция цели вернула {a.shape}, нужно (В, Ш, 3) = {(y1 - y0, x1 - x0, 3)}: '
                             'f(x, y) получает массивы координат холста и отвечает sRGB 0–255 на каждую точку')
        return a
    a = np.asarray(target)
    if a.ndim != 3 or a.shape[2] < 3:
        raise ValueError(f'глаз: цель — картинка (В, Ш, 3) sRGB 0–255, холст, путь или функция f(x, y); дано {type(target).__name__} {a.shape}')
    a = a[..., :3].astype(np.float64)
    if a.shape[0] >= y1 and a.shape[1] >= x1:
        return a[y0:y1, x0:x1]
    piece = a[y0:min(y1, a.shape[0]), x0:min(x1, a.shape[1])] if y0 < a.shape[0] and x0 < a.shape[1] else None
    return _add(piece, (0, 0), frame, outside, f'картинка-цель {a.shape[1]}×{a.shape[0]}')


def _add(a, shift_legend, frame, outside, what):
    x0, y0, x1, y1 = frame
    if outside is None:
        raise ValueError(f'глаз: {what} не покрывает область {frame}: мерить только там, где цель есть')
    p_ = np.full((y1 - y0, x1 - x0, 3), float(outside))
    if a is not None:
        p_[shift_legend[1]:shift_legend[1] + a.shape[0], shift_legend[0]:shift_legend[0] + a.shape[1]] = a
    return p_


def _to_8(a):
    return (np.clip(a, 0, 255) + 0.5).astype(np.uint8)


def _scale(a8, scale):
    if scale == 1:
        return a8
    from PIL import Image
    im = Image.fromarray(a8)
    size = (max(1, int(im.width * scale)), max(1, int(im.height * scale)))
    whole = scale > 1 and float(scale).is_integer()
    return np.asarray(im.resize(size, Image.NEAREST if whole else Image.LANCZOS))


# ---------------------------------------------------------------- Б-1 взгляд

def view(h_, region=None, scale=1.0, light=True, force=None, nearby=None, path=None, without=None, until=None,
           surface=None):
    """Холст глазами: sRGB 8 бит (uint8 (В, Ш, 3)) области (x0, y0, x1, y1), увеличенный в `масштаб` раз (целое > 1 —
    каждый пиксель квадратом, без сглаживания; иначе Lanczos). свет, сила — как у `картинка`. рядом — образец (цель
    любого вида, см. модуль) или список их: то же место тем же масштабом встаёт справа от холста в один ряд; где
    образца нет — серый 128. путь — записать PNG 8 бит (нужен Pillow). без — слой или список слоёв, которых не видно;
    до — видны только слои ниже этого (Б-5): холст как без них, `х.слои` не меняются (`без_слоёв`). поверхность — Г-2,
    ключ вывода: 'matte', 'semi_matte', 'varnish' (None — умолчание: слабый узкий блик без дымки; образец `рядом` — всегда умолчанием). Ответ — массив ряда."""
    h_ = without_layers(h_, without, until)
    frame = _frame(h_, region)
    parts = [_kind(h_, frame, light, force, surface)]
    for resp_ in ([] if nearby is None else nearby if isinstance(nearby, (list, tuple)) else [nearby]):
        parts.append(_target(resp_, frame, light, force, outside=GREY_OUTSIDE))
    row = _scale(_to_8(np.concatenate(parts, 1)), scale)
    if path is not None:
        from PIL import Image
        Image.fromarray(row).save(os.path.expanduser(str(path)))
    return row


# ---------------------------------------------------------------- Б-2 средний цвет

def mean(h_, region=None, light=False):
    """Средний цвет области холста: L — среднее L серой шкалы по пикселям, a, b — средние OKLab, из них C, h и rgb.
    свет=False — тон краски без света рельефа (так меряются мерки). Ответ — {'L', 'C', 'h', 'rgb', 'hex'}."""
    a = _kind(h_, _frame(h_, region), light)
    lab = oklab(a)
    L = float(_L(lab[..., 0]).mean())
    ma, mb = float(lab[..., 1].mean()), float(lab[..., 2].mean())
    C = math.hypot(ma, mb)
    h = math.degrees(math.atan2(mb, ma)) % 360.0 if C >= 1e-6 else 0.0
    rgb = color(L, C, h)
    return {'L': round(L, 2), 'C': round(C, 4), 'h': round(h, 1), 'rgb': rgb, 'hex': hex_(rgb)}


def transition(h_, region, axis='x', step=8, light=False):
    """У-1: спад тона поперёк стыка. Профиль L — среднее L серой шкалы по пикселям поперёк оси (`ось='x'` — по столбцам
    области, профиль слева направо; `'y'` — по строкам, сверху вниз). Концы — медиана L первой и последней десятой доли
    профиля (не меньше 8 px). Переход 10–90 % — от последнего места до середины спада, где тон ещё ближе 10 % к началу,
    до первого места после середины, где он дальше 90 %; середина — место, где тон ближе всего к половине. Ступень —
    наибольшая разность L на `шаг` px вдоль профиля и её место. свет=False — тон краски без света рельефа. Ответ — словарь:
    'L_от', 'L_до', 'от_10', 'до_90' (px холста по оси), 'width' (px), 'ступень' (L), 'где' (px холста), 'profile'
    (numpy, L по оси)."""
    x0, y0, x1, y1 = _frame(h_, region)
    if axis not in ('x', 'y'):
        raise ValueError("переход: ось — 'x' или 'y'")
    L = lightness(_kind(h_, (x0, y0, x1, y1), light)).mean(axis=0 if axis == 'x' else 1)
    n, start_idx = len(L), x0 if axis == 'x' else y0
    step = int(step)
    if n < max(2 * step, 16):
        raise ValueError(f'переход: профиль {n} px — мало для шага {step}')
    k_ = max(8, n // 10)
    but_, b_ = float(np.median(L[:k_])), float(np.median(L[-k_:]))
    t = (L - but_) / (b_ - but_) if abs(b_ - but_) > 1e-9 else np.zeros(n)
    with_ = int(np.argmin(np.abs(t - 0.5)))
    until = np.nonzero(t[:with_ + 1] < 0.1)[0]
    after = np.nonzero(t[with_:] > 0.9)[0]
    i10 = int(until[-1]) + 1 if len(until) else 0
    i90 = with_ + int(after[0]) if len(after) else n - 1
    d = np.abs(L[step:] - L[:-step])
    i = int(np.argmax(d))
    return {'L_from': round(but_, 2), 'L_to': round(b_, 2), 'from_10': start_idx + i10, 'to_90': start_idx + i90, 'width': i90 - i10,
            'grade': round(float(d[i]), 2), 'where': start_idx + i + step // 2, 'profile': L}


# ---------------------------------------------------------------- Б-6 разность

class Difference:
    """Ответ `х.разность`: `карта` — dL = L холста − L цели (float32 (В, Ш)), `карта_ab` — длина разности в
    плоскости a, b; `сводка` — словарь чисел; `область`. Печать — сводка."""

    def __init__(self, map_, map_ab, summary, region):
        self.map_, self.map_ab, self.summary, self.region = map_, map_ab, summary, region

    def __getitem__(self, key):
        return self.summary[key]

    def __repr__(self):
        return f'Difference({self.summary})'


def _sum_windows(d, w, s):
    """Средние d в квадратах w×w шагом s (левый верх — 0, s, 2s … пока окно внутри): (средние (n, m), y0, x0)."""
    c = np.zeros((d.shape[0] + 1, d.shape[1] + 1))
    c[1:, 1:] = d.cumsum(0).cumsum(1)
    ys, xs = np.arange(0, d.shape[0] - w + 1, s), np.arange(0, d.shape[1] - w + 1, s)
    if not len(ys) or not len(xs):
        return np.zeros((0, 0)), ys, xs
    Y, X = np.meshgrid(ys, xs, indexing='ij')
    return (c[Y + w, X + w] - c[Y, X + w] - c[Y + w, X] + c[Y, X]) / (w * w), ys, xs


def _dl(h_, target, region, light):
    frame = _frame(h_, region)
    l_, c_ = _kind(h_, frame, light), _target(target, frame, light)
    return l_, c_, frame


def difference(h_, target, region=None, light=False, window=None, worst=5, path=None, palette_scale=10.0):
    """Холст против цели в области: карта dL = L холста − L цели и сводка — среднее, σ, мин, макс dL, средняя dab
    (длина разности в плоскости a, b OKLab) и худшие окна: квадраты стороной `окно` px (без него — длинная сторона
    области / 8) шагом пол-окна, по |среднего dL| наибольшие, не налегающие друг на друга — [(x0, y0, x1, y1, dL)]
    в координатах холста. свет=False — тон краски без света рельефа. путь — PNG 8 бит карты: серый 128 — dL 0,
    светлее — холст светлее цели, ±`шкала` L — белый и чёрный."""
    l_, c_, frame = _dl(h_, target, region, light)
    ol, score = oklab(l_), oklab(c_)
    d = _L(ol[..., 0]) - _L(score[..., 0])
    dab = np.hypot(ol[..., 1] - score[..., 1], ol[..., 2] - score[..., 2])
    x0, y0, x1, y1 = frame
    w = int(window) if window else max(2, int(round(max(d.shape) / 8)))
    w = min(w, *d.shape)
    s = max(1, w // 2)
    avg, ys, xs = _sum_windows(d, w, s)
    hud, taken = [], []
    for k in np.argsort(-np.abs(avg), axis=None):
        i, j = np.unravel_index(k, avg.shape)
        r = (x0 + int(xs[j]), y0 + int(ys[i]), x0 + int(xs[j]) + w, y0 + int(ys[i]) + w)
        if any(r[0] < q[2] and q[0] < r[2] and r[1] < q[3] and q[1] < r[3] for q in taken):
            continue
        taken.append(r)
        hud.append(r + (round(float(avg[i, j]), 2),))
        if len(hud) >= worst:
            break
    summary = {'mean': round(float(d.mean()), 2), 'sigma': round(float(d.std()), 2), 'min': round(float(d.min()), 2),
              'max_': round(float(d.max()), 2), 'dab': round(float(dab.mean()), 4), 'window': w, 'worst': hud}
    if path is not None:
        from PIL import Image
        Image.fromarray(_to_8(128.0 + d * (127.0 / palette_scale))).save(os.path.expanduser(str(path)))
    return Difference(d.astype(np.float32), dab.astype(np.float32), summary, frame)


# ---------------------------------------------------------------- Б-7 мерки

def windows(h_, target, width, n=3, region=None, tolerance=2.0, light=False):
    """Мерка «окно N ширин». Бриф Л4: «Окно 3 ширин» (`удар.окно`): квадрат со стороной в три ширины следа кисти,
    которой написано место (кисть 100 px — окно 300 px), ходит по листу шагом в пол-окна; среднее L листа в каждом
    окне — профиль ± 2 L. Ловит перекос тона, а не рябь.
    Здесь: d = L холста − L цели по пикселям области; квадрат стороной n·ширина px (целое), шаг — половина стороны
    (целое), от левого верха области, пока окно внутри; в каждом окне — среднее d. Ответ — {'мин', 'макс',
    'доля в допуске' (доля окон с |среднее| ≤ допуск), 'окон', 'window' (сторона), 'худшее' (x0, y0, x1, y1, dL),
    'word'}. Окно больше короткой стороны области ужимается до неё; 'word' говорит об этом (иначе None)."""
    l_, c_, frame = _dl(h_, target, region, light)
    d = lightness(l_) - lightness(c_)
    w = int(n * width)
    if w < 1:
        raise ValueError(f'окна: окно {w} px — n·ширина от 1 px')
    word = None
    if w > min(d.shape):
        word = f'окно {w} px больше области {d.shape[1]}×{d.shape[0]} px — ужато до {min(d.shape)} px'
        w = min(d.shape)
    s = max(1, w // 2)
    avg, ys, xs = _sum_windows(d, w, s)
    i, j = np.unravel_index(int(np.argmax(np.abs(avg))), avg.shape)
    x0, y0 = frame[0], frame[1]
    return {'word': word, 'min': round(float(avg.min()), 1), 'max_': round(float(avg.max()), 1),
            'доля в допуске': round(float(np.mean(np.abs(avg) <= tolerance)), 2), 'windows': int(avg.size), 'window': w,
            'worst': (x0 + int(xs[j]), y0 + int(ys[i]), x0 + int(xs[j]) + w, y0 + int(ys[i]) + w, round(float(avg[i, j]), 1))}


def _reduce(a, n):
    k = int(np.ceil(max(a.shape[:2]) / n))
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h, :w].reshape(h // k, k, w // k, k, *a.shape[2:]).mean((1, 3)), k


def grey(h_, target, n=200, region=None, light=False):
    """Мерка «серая N». Бриф Л4: «Серая 200» (`удар.серая`): лист и профиль — в L, уменьшены усреднением так, что
    длинная сторона 200 px (клетка ~12 px, около удара узкой кисти); σ разности — не выше числа строки. Ловит рябь и
    пятна размером в удар.
    Здесь: d = L холста − L цели по пикселям области; клетка k = ⌈длинная сторона области / n⌉ px, область без
    остатка до кратного k; среднее d в каждой клетке; σ этих средних. Ответ — {'σ', 'cell' (k), 'размер' (В, Ш)
    уменьшенного}."""
    l_, c_, frame = _dl(h_, target, region, light)
    m_, k = _reduce(lightness(l_) - lightness(c_), n)
    return {'sigma': round(float(m_.std()), 2), 'cell': k, 'size': m_.shape}


def darker(h_, region, background, light=False, until=None):
    """Мерка «объект темнее фона на X». Бриф Л4: стена темнее свода над ней (`лес.стена.темнее`) — видимая стена
    против свода над ней.
    Здесь: X = среднее L фона − среднее L области холста (больше нуля — область темнее). фон — прямоугольник
    (x0, y0, x1, y1) этого же холста или цель (картинка, холст, функция f(x, y)) на той же области. до (У-2) — слой:
    фон-прямоугольник меряется на холсте только со слоями ниже него (как `взгляд(до=…)`: верхний слой — ореол, вуаль —
    в L фона не входит); область — на всём холсте. С фоном-целью до — ValueError. Ответ — {'darker', 'L', 'L фона'}."""
    frame = _frame(h_, region)
    L = float(lightness(_kind(h_, frame, light)).mean())
    if isinstance(background, (tuple, list)) and len(background) == 4 and all(np.ndim(v) == 0 for v in background):
        hf = without_layers(h_, None, until)
        Lf = float(lightness(_kind(hf, _frame(hf, background), light)).mean())
    else:
        if until is not None:
            raise ValueError('темнее: до — только с фоном-прямоугольником холста (цель слоёв холста не знает)')
        Lf = float(lightness(_target(background, frame, light)).mean())
    return {'darker': round(Lf - L, 1), 'L': round(L, 2), 'L фона': round(Lf, 2)}


def _blur(a, r):
    """Среднее по квадрату (2r+1)² суммами; за краем — крайнее значение."""
    for axis in (0, 1):
        c = np.cumsum(np.pad(a, [(r + 1, r) if i == axis else (0, 0) for i in (0, 1)], mode='edge'), axis)
        a = (np.take(c, range(2 * r + 1, c.shape[axis]), axis) - np.take(c, range(0, c.shape[axis] - 2 * r - 1), axis)) / (2 * r + 1)
    return a


def grooves(h_, region=None, width=12, light=True, force=None):
    """Мерка «борозды, L». Бриф Л4: `удар.борозды` — ворс внутри удара, в dL не входит; не шире 12 px.
    Здесь: L холста со светом рельефа (свет, сила — как у `картинка`) минус его среднее в квадрате (2·ширина + 1) px
    вокруг точки — остаётся то, что уже `ширина` px (ворс, борозды), тон удара и профиль уходят; ответ — {'σ' (σ
    остатка), 'range_' (95-й минус 5-й процентиль остатка)} по области. Число мерки — σ, не размах; свет рельефа в
    нём (без света — `свет=False`: на плоской 100 px σ вдвое меньше)."""
    frame = _frame(h_, region)
    x0, y0, x1, y1 = frame
    r = int(width)
    field = (max(h_.x0, x0 - r), max(h_.y0, y0 - r), min(h_.x0 + h_.width, x1 + r), min(h_.y0 + h_.height, y1 + r))
    L = lightness(_kind(h_, field, light, force))
    resp_ = (L - _blur(L, r))[y0 - field[1]:y1 - field[1], x0 - field[0]:x1 - field[0]]
    p5, p95 = np.percentile(resp_, [5, 95])
    return {'sigma': round(float(resp_.std()), 2), 'span': round(float(p95 - p5), 1)}


# ---------------------------------------------------------------- Б-5 без слоя, до слоя

def without_layers(h_, without=None, until=None):
    """Холст для глаз без слоёв `без` (имя или список имён) и только со слоями ниже слоя `до` (сам `до` не входит) —
    копия полей холста, слои — те же объекты, только читать: `х.слои`, журнал, пиксели не меняются. Без `без` и `до` —
    сам холст. Нет такого слоя — KeyError со списком слоёв."""
    if without is None and until is None:
        return h_
    h_.compute()
    names = list(h_.layers)
    without = [] if without is None else [without] if isinstance(without, str) else list(without)
    for and_ in without + ([] if until is None else [until]):
        if and_ not in names:
            raise KeyError(f'глаз: слоя {and_!r} нет (слои снизу вверх: {names})')
    leave = names[:names.index(until)] if until is not None else names
    from .canvas import Canvas
    in_ = object.__new__(Canvas)
    in_.__dict__.update(h_.__dict__)
    in_.__dict__.update(_layers={and_: h_.layers[and_] for and_ in leave if and_ not in without}, _cores=None, _core_count=1, journal=None, _snapshots=[],
                     _hints=None)
    return in_


# ---------------------------------------------------------------- К-6 виды холста

from .numbers import _SHADOW

MM_ON_H = _SHADOW[0] / 8.0        # мм краски в единице толщины h: 3,2 px высоты на h при 8 px/мм (`числа._ТЕНЬ`) — 0,4 мм
WARM_H = 60.0                  # тепло-холод: ось тона OKLab к оранжевому (60°); холодное — к синему (240°)
KINDS = ('squint_kind', 'tone', 'chroma', 'warm', 'edges', 'thickness', 'wetness', 'directions', 'sizes')
_LIN8 = _lin(np.arange(256)).astype(np.float32)
_FONTS = ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/TTF/DejaVuSans.ttf',
           '/usr/share/fonts/dejavu/DejaVuSans.ttf', '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
           '/Library/Fonts/Arial Unicode.ttf', 'C:/Windows/Fonts/arial.ttf')


class Views:
    """Ответ `х.виды`: `лист` — uint8 (В, Ш, 3) листа видов; `массивы` — словарь массивов клетками (`клетка` px холста
    на клетку, клетка (i, j) — x от x0 + j·клетка, y от y0 + i·клетка); `сводка` — числа; `область`. х['tone'] —
    массив. Печать — сводка."""

    def __init__(self, sheet, arrays, summary, region, cell):
        self.sheet, self.arrays, self.summary, self.region, self.cell = sheet, arrays, summary, region, cell

    def __getitem__(self, key):
        return self.arrays[key]

    def __repr__(self):
        return f'Views({self.summary})'


def _cells(a, k):
    """Средние a (В, Ш[, …]) в клетках k×k; остаток края (меньше k) отброшен."""
    if k == 1:
        return a.astype(np.float32)
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h, :w].reshape(h // k, k, w // k, k, *a.shape[2:]).mean((1, 3), dtype=np.float32)


_JOURNALS = {}


def _strokes_journal(path):
    """Мазки журнала: [(номер строки, слой, ширина px, точки (n, 2))] — по журналу как он есть; мазки слоя, убранного
    строкой "layer_drop", выбывают. Помнит последний журнал, пока файл не менялся."""
    import io
    if isinstance(path, (bytes, bytearray)):             # М-10 (а): журнал до сохранения — байтами
        import hashlib
        key = ('bytes_', hashlib.sha1(path).hexdigest())
        open_seam = lambda: io.StringIO(bytes(path).decode('utf-8'))
    else:
        path = os.path.expanduser(os.fspath(path))
        key = (os.path.abspath(path), os.path.getmtime(path), os.path.getsize(path))
        open_seam = lambda: open(path, encoding='utf-8')
    if key in _JOURNALS:
        return _JOURNALS[key]
    import json
    brushes, strokes, px_mm = {}, [], None
    with open_seam() as f:
        for number, s in enumerate(f, 1):
            s = s.strip()
            if not s or s.startswith('#'):
                continue
            z_ = json.loads(s)
            if 'canvas' in z_:
                px_mm = z_.get('px_per_mm')
            if 'def' in z_ and isinstance(z_.get('brush'), str):
                d_ = z_['def']
                brushes[z_['brush']] = (d_['width_mm'] * px_mm) if d_.get('width_mm') and px_mm else d_.get('width')
            if 'layer_drop' in z_:
                strokes = [m_ for m_ in strokes if m_[1] != z_['layer_drop']]
            wet_rows = z_.get('ctrl', z_.get('points', z_.get('core')))
            if wet_rows is None or 'tool' in z_:
                continue
            t_ = np.asarray([p[:2] for p in wet_rows], np.float64).reshape(-1, 2)
            sh_ = z_.get('size', brushes.get(z_.get('brush')))
            strokes.append((number, z_.get('layer', 'base'), float(sh_ or 1.0), t_))
    _JOURNALS.clear()
    _JOURNALS[key] = strokes
    return strokes


def _thin_out(t_, step):
    """Точки пути, между которыми не меньше `шаг` px (первая и последняя — всегда)."""
    if len(t_) <= 2:
        return t_
    d = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(t_, axis=0).T))])
    i = np.unique(np.searchsorted(d, np.arange(0.0, d[-1], step)))
    return t_[np.unique(np.concatenate([i, [len(t_) - 1]]))]


def _strokes(strokes, layers, frame, k, n, coverage, threshold=0.3):
    """Мазки на сетке клеток. В клетке — верхний мазок самого верхнего слоя, чья краска кроет клетку не меньше чем на
    `порог` (`покрытие` — {слой: доля клетки}); в слое верхний — позже по журналу. Клетка, где мазки прошли, а краски
    нет ни у одного (тонкая мгла, сухой ход), берёт верхний мазок с наибольшим покрытием. Ответ — (направление °
    0–180 (0 — вдоль x, 90 — вдоль y вниз; NaN — мазка нет), ширина px, длина px, номер строки журнала (0 — нет)) —
    массивы (n_y, n_x), и сколько мазков задели область."""
    from PIL import Image, ImageDraw
    ny, nx = n
    x0, y0, x1, y1 = frame
    along_layer = {with_: [] for with_ in layers}
    for m_ in strokes:
        if m_[1] not in along_layer:
            continue
        t_ = m_[3]
        r = m_[2] / 2 + 1
        if t_[:, 0].max() + r < x0 or t_[:, 0].min() - r > x1 or t_[:, 1].max() + r < y0 or t_[:, 1].min() - r > y1:
            continue
        along_layer[m_[1]].append(m_)
    angles, widths, lengths, indexes = [np.nan], [np.nan], [np.nan], [0]
    go = np.zeros((ny, nx), np.int64)
    best_known = np.full((ny, nx), -1.0, np.float32)       # покрытие слоя, давшего мазок клетке; 2 — слой кроет
    for layer in reversed(layers):
        if not along_layer[layer]:
            continue
        im = Image.new('I', (nx, ny), 0)
        d_ = ImageDraw.Draw(im)
        for number, _, sh_, t_ in along_layer[layer]:
            t_ = _thin_out(t_, max(2.0 * k, sh_ / 4))
            len_ = float(np.hypot(*np.diff(t_, axis=0).T).sum()) if len(t_) > 1 else 0.0
            p = (t_ - (x0, y0)) / k
            w = max(1, int(round(sh_ / k)))
            if len(t_) == 1 or len_ < 1e-6:
                angles.append(np.nan); widths.append(sh_); lengths.append(len_); indexes.append(number)
                c = p[0]
                d_.ellipse((c[0] - w / 2, c[1] - w / 2, c[0] + w / 2, c[1] + w / 2), fill=len(angles) - 1)
                continue
            for a, b in zip(p[:-1], p[1:]):
                angles.append(float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0])) % 180.0))
                widths.append(sh_); lengths.append(len_); indexes.append(number)
                d_.line([tuple(a), tuple(b)], fill=len(angles) - 1, width=w)
        and_ = np.asarray(im)
        cov = np.where(coverage[layer] >= threshold, 2.0, coverage[layer])
        where = (and_ > 0) & (cov > best_known)
        go[where], best_known[where] = and_[where], cov[where]
    return (np.asarray(angles, np.float32)[go], np.asarray(widths, np.float32)[go], np.asarray(lengths, np.float32)[go],
            np.asarray(indexes, np.int64)[go], sum(len(v) for v in along_layer.values()))


def shift(a, d, axis):
    """a, сдвинутый на d клеток по оси (за краем — крайнее значение): ответ[i] = a[i + d]."""
    n = a.shape[axis]
    i = np.clip(np.arange(n) + d, 0, n - 1)
    return np.take(a, i, axis)


def _edges(L, threshold):
    """Края по L клеток: перепад — |L(+2) − L(−2)| по той оси, где он больше; жёсткий — больше 60 % перепада приходится
    на один шаг клетки (переход уже ~2 клеток), мягкий — растянут."""
    best_mask, share = np.zeros_like(L), np.zeros_like(L)
    for axis in (0, 1):
        p_ = np.abs(shift(L, 2, axis) - shift(L, -2, axis))
        step = np.maximum.reduce([np.abs(shift(L, d + 1, axis) - shift(L, d, axis)) for d in (-2, -1, 0, 1)])
        q = np.where(p_ > 1e-6, step / np.maximum(p_, 1e-6), 0.0)
        where = p_ > best_mask
        best_mask, share = np.where(where, p_, best_mask), np.where(where, q, share)
    edge = best_mask >= threshold
    return best_mask.astype(np.float32), edge & (share > 0.6), edge & (share <= 0.6)


def _font(size):
    from PIL import ImageFont
    for p_ in _FONTS:
        if os.path.exists(p_):
            return ImageFont.truetype(p_, size)
    return ImageFont.load_default()


def _grey(a, lo, hi):
    v = np.clip((np.nan_to_num(a, nan=lo) - lo) / max(hi - lo, 1e-9), 0.0, 1.0) * 255.0
    return np.repeat(v[..., None], 3, -1)


def _sheet(panels, signatures, path):
    """Панели (В, Ш, 3) одного размера — сеткой по три в ряд, над каждой подпись."""
    from PIL import Image, ImageDraw
    ny, nx = panels[0].shape[:2]
    shp = max(12, min(18, nx // 28))
    header, field = shp + 8, 6
    rows = (len(panels) + 2) // 3
    font = _font(shp)
    col = max([nx] + [int(math.ceil(font.getlength(t_))) + 4 for t_ in signatures])    # подпись не наезжает на соседнюю
    sheet = Image.new('RGB', (3 * col + 4 * field, rows * (ny + header + field) + field), (255, 255, 255))
    d_ = ImageDraw.Draw(sheet)
    for i, (p_, t_) in enumerate(zip(panels, signatures)):
        x, y = field + (i % 3) * (col + field), field + (i // 3) * (ny + header + field)
        d_.text((x + 2, y + 2), t_, fill=(0, 0, 0), font=font)
        sheet.paste(Image.fromarray(_to_8(p_)), (x, y + header))
    a = np.asarray(sheet)
    if path is not None:
        sheet.save(os.path.expanduser(str(path)))
    return a


def _ch_(v, n=1):
    return f'{v:.{n}f}'.replace('.', ',')


def legend_thickness(path, p16, max_mm, above, what):
    """М-10 (в): `<имя>.легенда.png` рядом с картой толщины `путь` — та же карта 8 бит той же абсолютной шкалой (0 —
    чёрный, `холст.ШКАЛА_ТОЛЩИНЫ_ММ` и толще — белый, одна на все холсты; серый — корень доли шкалы, чтобы тонкое
    0,05–0,2 мм было различимо) и под ней полоса шкалы с подписями в мм,
    доля места толще шкалы и наибольшая толщина. Ответ — путь легенды."""
    from PIL import Image, ImageDraw
    from .canvas import SCALE_THICKNESS_MM
    in_, sh_ = p16.shape[:2]
    map_ = (np.sqrt(p16.astype(np.float64) / 65535.0) * 255.0 + 0.5).astype(np.uint8)   # корень: тонкое различимо
    shp = max(12, min(22, sh_ // 40))
    font = _font(shp)
    field = 8
    share = above / max(1, in_ * sh_)
    t1 = f'толщина, мм — {what}; шкала одна на все холсты: 0 чёрный, {_ch_(SCALE_THICKNESS_MM, 1)} и толще белый, серый — корень'
    t2 = f'наибольшая {_ch_(max_mm, 2)} мм; толще шкалы — {_ch_(100 * share, 1)} % места'
    W = max(sh_, 420, int(math.ceil(max(font.getlength(t1), font.getlength(t2)))) + 2 * field)
    low_side = 3 * shp + 4 * field + 14
    sheet = Image.new('L', (W, in_ + low_side), 255)
    sheet.paste(Image.fromarray(map_), (0, 0))
    d_ = ImageDraw.Draw(sheet)
    x0, x1 = field, W - field
    y = in_ + field
    band = np.tile(np.linspace(0, 255, x1 - x0).astype(np.uint8), (14, 1))
    sheet.paste(Image.fromarray(band), (x0, y))
    d_.rectangle((x0 - 1, y - 1, x1, y + 14), outline=0)
    for mm in (0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.2, SCALE_THICKNESS_MM):     # серый — корень доли шкалы
        x = x0 + (x1 - x0 - 1) * math.sqrt(mm / SCALE_THICKNESS_MM)
        d_.line((x, y + 14, x, y + 20), fill=0)
        t_ = _ch_(mm, 2 if mm < 0.1 and mm else 1)
        d_.text((min(max(x - font.getlength(t_) / 2, 0), x1 - font.getlength(t_)), y + 21), t_, fill=0, font=font)
    d_.text((x0, y + 24 + shp), t1, fill=0, font=font)
    d_.text((x0, y + 28 + 2 * shp), t2, fill=0, font=font)
    dest = os.path.splitext(os.fspath(path))[0] + '.legend.png'
    sheet.save(dest)
    return dest


def views(h_, region=None, journal=None, without=None, until=None, size=500, path=None, light=True, target=None):
    """К-6: холст в девяти разрезах одним вызовом — один лист PNG (три в ряд; первый ряд — массы, тон, толщина:
    М-2) и массивы клетками. Клетка k =
    ⌈длинная сторона области / размер⌉ px холста; разрез — среднее по клетке. Разрезы (ключи `массивы`):
      'squint' — L, размытый на ~1/60 длинной стороны (глаз прищурен), 'masses' — он же пятью ступенями тона 0–4 (равные
          доли от мин до макс прищура), на листе — серым;
      'tone' — L серой шкалы 0–255; 'saturation' — хрома C OKLab; 'warmth' — проекция a, b OKLab на ось тона 60°
          (> 0 — к оранжевому, тёплое; < 0 — к синему, холодное; на листе ±0,06 — полный цвет);
      'edges' — перепад L на 4 клетки (|L(+2) − L(−2)|, по оси, где больше), 'hard_', 'soft_' — bool: край — перепад
          ≥ 8 L; жёсткий — больше 60 % перепада на один шаг клетки (переход уже ~2 клеток), иначе мягкий (на листе
          жёсткие белым, мягкие голубым);
      'thickness' — рельеф всех слоёв (`х.рельеф`, им считается свет), мм; 'layer_thickness' — {слой: толщина слоя, мм}
          (Б-4; единица h — `ММ_НА_H` = 0,4 мм); 'wetness' — наибольшая по слоям влажность × покрытие, 0–1;
      'direction' — угол хода верхнего мазка в клетке, ° 0–180 (0 — вдоль x, 90 — вдоль y вниз, 45 — от левого
          верха к правому низу; NaN — мазка нет), 'stroke_width', 'stroke_length' (px), 'stroke' — номер строки журнала
          верхнего мазка (0 — нет): по журналу холста (`х.журнал`) или `журнал` — путь .jsonl; путь хода — точки строки
          ("ctrl" / "points" / "core") ломаной, ширина — "size" или кисти; верхний — из самого верхнего слоя, чья
          краска кроет клетку на 0,3 и больше (мгла и сухой ход, что почти не легли, не закрывают нижний), в слое —
          позже по журналу. На листе
          направления — штрихи по клеткам 12 px поверх цвета угла; размеры — светлее шире.
    цель — образец (любой вид цели, см. модуль): десятой панелью его прищур теми же ступенями тона, что у холста,
    ключи 'target_squint' (вне поля цели NaN), 'массы цели' (вне поля −1), 'has_target' (bool: клетка целиком в поле
    цели); прищур цели размыт только по своему полю, вне его на листе — серая штриховка «нет цели»; в сводке
    'прищур − цель' — среднее и σ разности прищуров по полю цели, L, 'has_target' — его доля. Цель мимо области —
    ValueError.
    Вид холста — `взгляд` (свет, сила как у него); без, до — без слоёв и только ниже слоя (Б-5), и в мазках тоже.
    Холст только читается. путь — PNG листа. Ответ — `Виды`: `лист`, `массивы`, `сводка` (клетка, мазков, массы —
    доли ступеней, L p5/p50/p95, C ср, доли тёплого и холодного, доли жёстких и мягких краёв, толщина мм ср/макс,
    доля сырого > 0,5, направления — доли четырёх секторов)."""
    from PIL import Image, ImageDraw
    if journal is None:
        reading = getattr(h_, '_journal_for_reading', None)    # М-10 (а): и журнал, взятый из .npz для чтения
        journal = None if reading is None else reading()
    h_ = without_layers(h_, without, until)
    frame = _frame(h_, region)
    x0, y0, x1, y1 = frame
    k = max(1, int(math.ceil(max(x1 - x0, y1 - y0) / max(1, int(size)))))
    kind = view(h_, frame, light=light)
    lin = _cells(_LIN8[kind], k)
    ny, nx = lin.shape[:2]
    if ny < 5 or nx < 5:
        raise ValueError(f'виды: область {frame} при клетке {k} px — {nx}×{ny} клеток, нужно от 5×5: размер больше')
    ramka_s = (x0, y0, x0 + nx * k, y0 + ny * k)
    lab = oklab(_srgb(lin))
    L = _L(lab[..., 0]).astype(np.float32)
    C = np.hypot(lab[..., 1], lab[..., 2]).astype(np.float32)
    t_ = (lab[..., 1] * math.cos(math.radians(WARM_H)) + lab[..., 2] * math.sin(math.radians(WARM_H))).astype(np.float32)
    r = max(1, int(round(max(nx, ny) / 120)))

    def squint(L):
        for _ in range(3):
            L = _blur(L, r)
        return L.astype(np.float32)

    squint_kind = squint(L)
    lo, hi = float(squint_kind.min()), float(squint_kind.max())
    grade_count = lambda p_: np.clip(np.floor((p_ - lo) / max(hi - lo, 1e-6) * 5), 0, 4).astype(np.int8)
    masses = grade_count(squint_kind)
    tone_drop, hard, soft = _edges(L, 8.0)
    gy, gx = h_._region(ramka_s)
    thickness = _cells(h_.relief(gy.start, gy.stop, gx.start, gx.stop), k) * MM_ON_H
    along_layers, wet_amount, covers = {}, np.zeros((ny, nx), np.float32), {}
    for name, with_ in h_.layers.items():
        along_layers[name] = _cells(np.asarray(with_.thickness[gy, gx]), k) * MM_ON_H
        p_ = np.asarray(with_.coverage[gy, gx])
        covers[name] = _cells(p_, k)
        wet_amount = np.maximum(wet_amount, _cells(np.asarray(with_.wetness[gy, gx]) * p_, k))
    stroke_count = 0
    if journal is not None:
        angle, width, length, number, stroke_count = _strokes(_strokes_journal(journal), list(h_.layers), ramka_s, k, (ny, nx), covers)
    else:
        angle, width, length = (np.full((ny, nx), np.nan, np.float32) for _ in range(3))
        number = np.zeros((ny, nx), np.int64)
    arrays = {'squint_kind': squint_kind, 'masses': masses, 'tone': L, 'chroma': C, 'warm': t_, 'edges': tone_drop,
               'hard': hard, 'soft': soft, 'thickness': thickness, 'layer_thickness': along_layers, 'wetness': wet_amount,
               'direction': angle, 'stroke_width': width, 'stroke_length': length, 'stroke': number}
    # ---- панели
    p_mass = np.repeat((40.0 + masses * 47.5)[..., None], 3, -1)
    p_ton = _grey(L, 0, 255)
    cmax = max(0.02, float(np.percentile(C, 99)))
    p_nas = _grey(C, 0, cmax)
    tn = np.clip(t_ / 0.06, -1, 1)[..., None]
    p_tep = 128.0 + np.where(tn > 0, tn * (np.array([255, 140, 30]) - 128.0), -tn * (np.array([40, 110, 255]) - 128.0))
    p_kr = np.zeros((ny, nx, 3))
    p_kr[soft] = np.array([90, 170, 255]) * np.clip(tone_drop[soft] / 40.0, 0.35, 1.0)[:, None]
    p_kr[hard] = 255.0
    tmax = max(0.05, float(np.percentile(thickness, 99.5)))
    p_tol = _grey(thickness, 0, tmax)
    p_syr = 255.0 - np.clip(wet_amount, 0, 1)[..., None] * (255.0 - np.array([30, 80, 200]))
    exists = ~np.isnan(angle)
    cor = np.radians(np.nan_to_num(angle))
    p_nap = np.full((ny, nx, 3), 235.0)
    if exists.any():
        tint = color(np.full(angle.shape, 200.0), np.full(angle.shape, 0.07), np.degrees(2 * cor))
        p_nap[exists] = tint[exists]
    im = Image.fromarray(_to_8(p_nap))
    d_ = ImageDraw.Draw(im)
    s = 12
    c2, s2 = np.where(exists, np.cos(2 * cor), 0.0), np.where(exists, np.sin(2 * cor), 0.0)
    for i in range(0, ny - s // 2, s):
        for j in range(0, nx - s // 2, s):
            n_ = exists[i:i + s, j:j + s].sum()
            if n_ < s * s / 4:
                continue
            a = 0.5 * math.atan2(s2[i:i + s, j:j + s].sum(), c2[i:i + s, j:j + s].sum())
            cx, cy, dx, dy = j + s / 2, i + s / 2, 0.45 * s * math.cos(a), 0.45 * s * math.sin(a)
            d_.line([(cx - dx, cy - dy), (cx + dx, cy + dy)], fill=(0, 0, 0), width=1)
    p_nap = np.asarray(im, np.float64)
    wmax = float(np.nanmax(width)) if exists.any() or np.isfinite(width).any() else 1.0
    p_raz = np.where(np.isfinite(width)[..., None], _grey(np.log(np.maximum(np.nan_to_num(width, nan=1.0), 1.0)),
                                                         0.0, math.log(max(wmax, 2.0))), np.array([255.0, 230, 230]))
    p5, p50, p95 = (float(v) for v in np.percentile(L, [5, 50, 95]))
    signatures = [f'прищур: массы 5 ступеней, L {_ch_(lo, 0)}–{_ch_(hi, 0)}', 'тон L 0–255', f'толщина 0–{_ch_(tmax, 2)} мм',
               f'насыщенность C 0–{_ch_(cmax, 3)}', 'тепло-холод ±0,06', 'края: белые жёсткие, голубые мягкие',
               'сырость 0–1 (синее — сырее)',
               'направления мазков' + ('' if journal else ': журнала нет'),
               f'ширина мазка 1–{_ch_(wmax, 0)} px (log)' if journal else 'размеры мазков: журнала нет']
    panels = [p_mass, p_ton, p_tol, p_nas, p_tep, p_kr, p_syr, p_nap, p_raz]   # М-2: толщина — в первом ряду
    if target is not None:
        ca = _target(target, ramka_s, light, outside=np.nan)
        given = ~np.isnan(ca[..., 0])
        covered = _cells(given.astype(np.float32), k)[:ny, :nx] > 0.999      # клетка целиком в поле цели
        if not covered.any():
            raise ValueError(f'виды: цель не покрывает ни одной клетки области {ramka_s}: мерить только там, где цель есть')
        c_ = _cells(_LIN8[_to_8(np.where(given[..., None], ca, GREY_OUTSIDE))], k)[:ny, :nx]
        m_ = covered.astype(np.float32)
        pc = squint(np.where(covered, _L(oklab(_srgb(c_))[..., 0]), 0.0)) / np.maximum(squint(m_), 1e-6)
        pc = np.where(covered, pc, np.nan).astype(np.float32)          # прищур только по полю цели, вне — NaN
        mc = np.where(covered, grade_count(np.nan_to_num(pc, nan=lo)), -1).astype(np.int8)
        arrays['target_squint'], arrays['массы цели'], arrays['has_target'] = pc, mc, covered
        pmc = np.repeat((40.0 + np.maximum(mc, 0) * 47.5)[..., None], 3, -1)
        yy, xx = np.mgrid[0:ny, 0:nx]
        pmc[~covered] = np.where((((xx + yy) // 4) % 2 == 0)[~covered, None], 150.0, 205.0)   # нет цели — штриховка
        panels.append(pmc)
        signatures.append('прищур цели: те же ступени' + ('' if covered.all() else '; штрих — нет цели'))
    sheet = _sheet(panels, signatures, path)
    # ---- сводка
    all_total = float(ny * nx)
    well = angle[exists]
    sector = [float(np.mean((well >= a - 22.5) & (well < a + 22.5) | ((well >= a + 157.5) if a == 0 else False))) if well.size else 0.0
               for a in (0, 45, 90, 135)]
    summary = {'cell': k, 'cell_count': (ny, nx), 'stroke_count': stroke_count,
              'masses': [round(float(np.mean(masses == i)), 3) for i in range(5)],
              'L': (round(p5, 1), round(p50, 1), round(p95, 1)), 'C': round(float(C.mean()), 4),
              'warm': round(float(np.mean(t_ > 0.01)), 3), 'cool': round(float(np.mean(t_ < -0.01)), 3),
              'hard': round(float(hard.sum() / all_total), 3), 'soft': round(float(soft.sum() / all_total), 3),
              'толщина мм': (round(float(thickness.mean()), 3), round(float(thickness.max()), 3)),
              'wet_amount': round(float(np.mean(wet_amount > 0.5)), 3),
              'directions': dict(zip(('0°', '45°', '90°', '135°'), (round(v, 3) for v in sector))),
              'с мазком': round(float(exists.mean()), 3)}
    if target is not None:
        dp = (squint_kind - arrays['target_squint'])[covered]
        summary['прищур − цель'] = (round(float(dp.mean()), 2), round(float(dp.std()), 2))
        summary['has_target'] = round(float(covered.mean()), 3)
    return Views(sheet, arrays, summary, ramka_s, k)


# ---------------------------------------------------------------- Б-10 издали и вблизи

def overview(h_, target, region=None, crop_count=4, window=300, size=800, path=None, light=True, without=None, until=None):
    """Б-10: издали и вблизи одним листом. Сверху — область целиком, длинная сторона `размер` px, на ней рамками с
    номерами — `кропов` (3–5) мест наибольшего расхождения с целью: квадраты стороной `окно` px холста по наибольшему
    |среднему dL| (`разность`, тон без света, не налегают); ниже — эти места 1:1, «холст | цель», по два в ряд, над
    каждым номер, рамка и dL. свет — у картинок листа (как у `взгляд`); без, до — Б-5. путь — PNG листа. Ответ —
    {'sheet' (uint8), 'worst' [(x0, y0, x1, y1, dL)], 'summary' (сводка `разность`)}."""
    from PIL import Image, ImageDraw
    h_ = without_layers(h_, without, until)
    frame = _frame(h_, region)
    x0, y0, x1, y1 = frame
    r_ = difference(h_, target, frame, window=min(int(window), x1 - x0, y1 - y0), worst=int(crop_count))
    m_ = min(1.0, size / max(x1 - x0, y1 - y0))
    from_afar = Image.fromarray(view(h_, frame, scale=m_, light=light))
    d_ = ImageDraw.Draw(from_afar)
    font = _font(16)
    for i, (a, b, c, e, _) in enumerate(r_.summary['worst'], 1):
        q = [(a - x0) * m_, (b - y0) * m_, (c - x0) * m_, (e - y0) * m_]
        d_.rectangle(q, outline=(255, 0, 0), width=2)
        d_.text((q[0] + 3, q[1] + 1), str(i), fill=(255, 0, 0), font=font)
    crops = [Image.fromarray(view(h_, w[:4], light=light, nearby=target)) for w in r_.summary['worst']]
    shk, vk = (max(k_.width for k_ in crops), max(k_.height for k_ in crops)) if crops else (0, 0)
    field, header = 6, 24
    sh_ = max(from_afar.width, 2 * shk + field) + 2 * field
    in_ = from_afar.height + 2 * field + ((len(crops) + 1) // 2) * (vk + header + field)
    sheet = Image.new('RGB', (sh_, in_), (255, 255, 255))
    sheet.paste(from_afar, (field, field))
    d_ = ImageDraw.Draw(sheet)
    for i, (k_, w) in enumerate(zip(crops, r_.summary['worst'])):
        x, y = field + (i % 2) * (shk + field), from_afar.height + 2 * field + (i // 2) * (vk + header + field)
        d_.text((x + 2, y + 3), f'{i + 1}: {w[:4]}  dL {_ch_(w[4])}  холст | цель', fill=(0, 0, 0), font=font)
        sheet.paste(k_, (x, y + header))
    if path is not None:
        sheet.save(os.path.expanduser(str(path)))
    return {'sheet': np.asarray(sheet), 'worst': r_.summary['worst'], 'summary': r_.summary}


# ---------------------------------------------------------------- М-6 сетка и укладка образца

LAYING = ('as_is', 'fit', 'crop', 'stretch_out')


def lay(sample, width, height, laying='as_is'):
    """М-6: образец (путь к картинке или массив (В, Ш, 3) sRGB 0–255) в координатах холста ширина × высота — массив
    (высота, ширина, 3) float64 sRGB и словарь укладки. укладка: 'as_is' — пиксель образца = пиксель холста от угла
    (0, 0), как `рядом` у `взгляд` (где образца нет — серый 128); 'fit' — целиком, пропорция та же, поля серым по
    центру; 'crop' — покрывает холст, пропорция та же, лишнее по краям срезано поровну; 'stretch' — в размер
    холста, пропорция образца теряется. Словарь: 'laying_', 'scale_' (sx, sy — px холста на px образца), 'shift' (dx, dy):
    точка образца (u, v) — на холсте (dx + u·sx, dy + v·sy); 'sample' — его ширина и высота. Ответ годится как
    `рядом=` и цель глаз. Холст не нужен и не трогается."""
    from PIL import Image
    if laying not in LAYING:
        raise ValueError(f'укладка {laying!r}: есть {", ".join(repr(at_) for at_ in LAYING)}')
    a = _load(sample) if isinstance(sample, (str, os.PathLike)) else np.asarray(sample)
    if a.ndim != 3 or a.shape[2] < 3:
        raise ValueError(f'уложить: образец — картинка (В, Ш, 3) sRGB 0–255 или путь к ней; дано {a.shape}')
    a = np.asarray(a[..., :3], np.float64)
    in_, sho = a.shape[:2]
    width, height = int(width), int(height)
    p_ = np.full((height, width, 3), float(GREY_OUTSIDE))
    if laying == 'as_is':
        sx = sy = 1.0
        dx = dy = 0.0
        p_[:min(in_, height), :min(sho, width)] = a[:height, :width]
    else:
        if laying == 'stretch_out':
            sx, sy = width / sho, height / in_
        else:
            s = (min if laying == 'fit' else max)(width / sho, height / in_)
            sx = sy = s
        nsh, nv = max(1, int(round(sho * sx))), max(1, int(round(in_ * sy)))
        dx, dy = (width - nsh) / 2.0, (height - nv) / 2.0
        im = Image.fromarray(_to_8(a)).resize((nsh, nv), Image.LANCZOS)
        b = np.asarray(im, np.float64)
        x0, y0 = int(math.floor(dx)), int(math.floor(dy))
        # кусок b, что ложится на холст
        bx0, by0 = max(0, -x0), max(0, -y0)
        cx0, cy0 = max(0, x0), max(0, y0)
        w = min(nsh - bx0, width - cx0)
        h = min(nv - by0, height - cy0)
        p_[cy0:cy0 + h, cx0:cx0 + w] = b[by0:by0 + h, bx0:bx0 + w]
        dx, dy = float(x0), float(y0)
    return p_, {'laying': laying, 'scale': (round(sx, 6), round(sy, 6)), 'shift': (dx, dy), 'sample': (sho, in_)}


def _step_grid(length):
    for sh_ in (10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000):
        if length / sh_ <= 12:
            return sh_
    return 10000


def _draw_grid(a8, frame, step, scale, font):
    """Линии каждые `шаг` px холста — пунктир белый/чёрный (виден на любом тоне), подписи в px холста с обводкой."""
    from PIL import Image, ImageDraw
    x0, y0, x1, y1 = frame
    im = Image.fromarray(a8)
    d_ = ImageDraw.Draw(im)
    V_, SH_ = a8.shape[:2]
    dotted = (np.arange(max(V_, SH_)) // 4) % 2 == 0
    a = np.asarray(im).copy()
    xs = [x for x in range(int(math.ceil(x0 / step)) * step, x1, step)]
    ys = [y for y in range(int(math.ceil(y0 / step)) * step, y1, step)]
    for x in xs:
        with_ = int(round((x - x0) * scale))
        if 0 <= with_ < SH_:
            a[:, with_] = np.where(dotted[:V_, None], 255, 0)
    for y in ys:
        with_ = int(round((y - y0) * scale))
        if 0 <= with_ < V_:
            a[with_, :] = np.where(dotted[:SH_, None], 255, 0)
    im = Image.fromarray(a)
    d_ = ImageDraw.Draw(im)
    for x in xs:
        with_ = int(round((x - x0) * scale))
        if 0 <= with_ < SH_:
            d_.text((with_ + 3, 2), str(x), fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    for y in ys:
        with_ = int(round((y - y0) * scale))
        if 0 <= with_ < V_ and with_ > 0:
            d_.text((3, with_ + 2), str(y), fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    return np.asarray(im)


def grid(h_, sample=None, step=None, region=None, scale=1.0, laying='as_is', nearby=False, path=None, light=True):
    """М-6: сетка в px холста с подписями — поверх холста (образец None) или образца, уложенного на холст (`уложить`:
    'as_is' — как `рядом` у `взгляд`, 'fit', 'crop', 'stretch'); рядом=True — «холст | образец», обе с
    сеткой. шаг — px холста между линиями (None — круглое, ~6–12 линий на длинную сторону области); область, масштаб, свет
    — как у `взгляд`: линия x — левый край пикселя x холста. Только картинка: холст, журнал и сиды не трогает. Ответ —
    uint8 ряд; путь — PNG; у ответа (`Ряд`) поле `укладка` — словарь `уложить` (или None без образца)."""
    from .canvas import Row
    frame = _frame(h_, region)
    x0, y0, x1, y1 = frame
    step = _step_grid(max(x1 - x0, y1 - y0)) if step is None else int(step)
    if step < 1:
        raise ValueError('сетка: шаг — px холста, от 1')
    parts, uk = [], None
    if sample is None or nearby:
        parts.append(_kind(h_, frame, light))
    if sample is not None:
        resp_, uk = lay(sample, h_.full_width, h_.full_height, laying)
        parts.append(resp_[y0:y1, x0:x1])
    font = _font(max(11, min(16, int(12 * max(1.0, scale)))))
    frames = [_draw_grid(_scale(_to_8(ch_), scale), frame, step, scale, font) for ch_ in parts]
    if len(frames) > 1:
        field = np.full((frames[0].shape[0], 6, 3), 255, np.uint8)
        row = np.concatenate([frames[0], field, frames[1]], 1)
    else:
        row = frames[0]
    if path is not None:
        from PIL import Image
        Image.fromarray(row).save(os.path.expanduser(str(path)))
    row = np.ascontiguousarray(row).view(Row)
    row.laying = uk
    row.hints = []
    return row
