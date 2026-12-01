"""Подпись инструмента (п. 9): «кисть, нагрузка → числа», снятые с положенного пробного мазка.

Числа меряются с картинки, а не берутся из пресета, и той же меркой меряется образец:
  шаг_борозд(серое, угол)        шаг борозд поперёк хода, px — длина поперечных профилей на число борозд в них;
  ширина_кромки(профили)          резкость кромки — ширина перехода 10–90 % от фона к краске, px;
  просвечивание(цвет, краска, низ) доля нижнего слоя в цвете следа (0 — кроет, 1 — краски нет).
Пробный мазок: прямой, поперёк холста, длиной 8 ширин, тёмная краска по светлому грунту, нажим 0,85.
Шаг борозд — со светом (как на фото образца), кромка и просвечивание — без света: свет у кромки даёт фаску
(блик и тень), это рельеф, а не переход цвета."""
import numpy as np

from .paint import from_linear, v_lineinyi
from .path import path_with_pressure

_BRIGHTNESS = np.array([0.2126, 0.7152, 0.0722])
GROUND = (200, 190, 170)
PAINT = (70, 60, 45)


def grey_map(picture_lin):
    """Линейная картинка (В, Ш, 3) -> светлота sRGB 0..255 (как у фото)."""
    return (from_linear(picture_lin) * 255.0) @ _BRIGHTNESS


def ugol_hoda(grey_band):
    """Главное направление борозд участка (структурный тензор), радианы, по ходу мазка."""
    gy, gx = np.gradient(np.asarray(grey_band, np.float64))
    return 0.5 * np.arctan2(2.0 * (gx * gy).sum(), (gx * gx).sum() - (gy * gy).sum()) + np.pi / 2


def _sample(a, xs, ys):
    """Билинейная выборка a в точках (xs, ys)."""
    V_, SH_ = a.shape
    xs = np.clip(xs, 0, SH_ - 1.001)
    ys = np.clip(ys, 0, V_ - 1.001)
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    fx, fy = xs - x0, ys - y0
    return (a[y0, x0] * (1 - fx) * (1 - fy) + a[y0, x0 + 1] * fx * (1 - fy)
            + a[y0 + 1, x0] * (1 - fx) * fy + a[y0 + 1, x0 + 1] * fx * fy)


def transverse(grey_band, angle, half=None, step_along=2.0):
    """Профили поперёк хода (строка — один профиль, шаг 0,5 px) из середины участка."""
    a = np.asarray(grey_band, np.float64)
    V_, SH_ = a.shape
    half = half if half is not None else 0.45 * min(V_, SH_)
    tx, ty = np.cos(angle), np.sin(angle)
    nx, ny = -ty, tx
    cx, cy = (SH_ - 1) / 2.0, (V_ - 1) / 2.0
    s = np.arange(-half, half + 1e-9, step_along)
    t = np.arange(-half, half + 1e-9, 0.5)
    xs = cx + s[:, None] * tx + t[None, :] * nx
    ys = cy + s[:, None] * ty + t[None, :] * ny
    return _sample(a, xs, ys)


def _details(profiles):
    """Мелкая деталь профилей (шаг 0,5 px): без плавной части (квадратичная подгонка), шум пикселя сглажен (σ 0,35 px)."""
    p_ = np.asarray(profiles, np.float64)
    t = np.linspace(-1.0, 1.0, p_.shape[1])
    V = np.vstack([np.ones_like(t), t, t * t]).T
    d_ = p_ - (np.linalg.lstsq(V, p_.T, rcond=None)[0].T @ V.T)
    g = np.exp(-0.5 * (np.arange(-3, 4) * 0.5 / 0.35) ** 2)
    g /= g.sum()
    return np.array([np.convolve(r, g, 'same') for r in d_])[:, 3:-3]


def step_grooves(grey_band=None, angle=None, half=None, profiles=None, threshold=0.3):
    """Шаг борозд поперёк хода, px: длина профилей, делённая на число борозд в них. Борозда — местный минимум мелкой
    детали глубже `порог` её σ (у профиля своя σ: мерка не зависит от контраста). Профили поперёк хода, шаг 0,5 px:
    свои (`профили`) или из середины участка `серое_` по углу хода (None — угол по структурному тензору).
    None — борозд нет."""
    if profiles is None:
        if angle is None:
            angle = ugol_hoda(grey_band)
        profiles = transverse(grey_band, angle, half)
    n, L = 0, 0.0
    for r in _details(profiles):
        s = r.std()
        n += int(((r[1:-1] < r[:-2]) & (r[1:-1] <= r[2:]) & (r[1:-1] < -threshold * s)).sum())
        L += (len(r) - 1) * 0.5
    return L / n if n else None


def shirina_kromki(profiles, low_side=0.1, top=0.9):
    """Ширина перехода, px: профили (строка — от фона к краске, шаг 1 px). Уровень фона — медиана первых 3 px,
    краски — медиана последней трети; переход — от первой доли «низ» до первой доли «верх». Среднее по профилям
    (не медиана: ширины у одного мазка двугорбые — резкий бок и рваный, медиана прыгала между горбами)."""
    sh_ = []
    for p in np.asarray(profiles, np.float64):
        f_, k_ = np.median(p[:3]), np.median(p[2 * len(p) // 3:])
        if abs(k_ - f_) < 8.0:                                   # нет перепада — нечего мерить
            continue
        q = (p - f_) / (k_ - f_)
        def where(level):
            i = int(np.argmax(q >= level))
            if q[i] < level:
                return None
            return i - 1 + (level - q[i - 1]) / max(q[i] - q[i - 1], 1e-9) if i > 0 else 0.0
        a, b = where(low_side), where(top)
        if a is not None and b is not None and b >= a:
            sh_.append(b - a)
    return float(np.mean(sh_)) if sh_ else None


def showthrough(color_lin, paint_lin, low_lin):
    """Доля нижнего слоя в цвете следа: проекция (цвет − краска) на (низ − краска), линейный RGB; среднее."""
    k_, n_ = np.asarray(paint_lin, np.float64), np.asarray(low_lin, np.float64)
    d_ = n_ - k_
    t = ((np.asarray(color_lin, np.float64).reshape(-1, 3) - k_) @ d_) / float(d_ @ d_)
    return float(np.clip(t, 0.0, 1.0).mean())


def trial_stroke(brush, load=None, seed=1, px_on_mm=None):
    """Положить пробный мазок подписи; ответ — (холст, ось y, x0, x1, ширина кисти px)."""
    from .canvas import Canvas
    k_ = brush.v_pikselyah(px_on_mm).copy()
    k_.wipe()
    W = float(k_.width)
    L = 8.0 * W
    h_ = Canvas(int(L + 4 * W), int(4 * W), ground=GROUND, px_on_mm=px_on_mm)
    y = 2.0 * W
    ctrl = np.array([[2 * W, y], [2 * W + L / 2, y], [2 * W + L, y]])
    points = path_with_pressure(ctrl, W, np.random.default_rng(seed), pressure=0.85)
    h_.stroke(points, PAINT, k_, layer='test', seed=seed, load=load)
    return h_, y, 2 * W, 2 * W + L, W


def _signature_stroke(brush, load, seed, px_on_mm):
    h_, y, x0, x1, W = trial_stroke(brush, load, seed, px_on_mm)
    xa, xb = int(x0 + 0.2 * (x1 - x0)), int(x0 + 0.8 * (x1 - x0))
    with_light = grey_map(h_.picture(light=True))
    without = h_.picture(light=False)
    grey_without = grey_map(without)
    yi = int(round(y))
    # профили поперёк хода — столбцы ±0,42 ширины от оси, на сетке 0,5 px
    h = 0.42 * W
    ys = np.arange(y - h, y + h + 1e-9, 0.5)
    y0 = int(np.floor(ys[0]))
    piece = with_light[y0:int(np.ceil(ys[-1])) + 2, xa:xb]
    prof = np.array([np.interp(ys - y0, np.arange(piece.shape[0]), piece[:, j]) for j in range(piece.shape[1])])
    # кромка: столбцы через 2 px, профиль от фона (за 0,9 ширины от оси) к оси, оба бока
    d_ = int(0.9 * W)
    top = grey_without[yi - d_:yi + 1, xa:xb:2].T
    low_band = grey_without[yi:yi + d_ + 1, xa:xb:2].T[:, ::-1]
    h2 = max(int(0.25 * W), 2)
    return (prof, np.vstack([top, low_band]),
            showthrough(without[yi - h2:yi + h2 + 1, xa:xb], v_lineinyi(PAINT), v_lineinyi(GROUND)))


def signature(brush, load=None, seed=1, px_on_mm=None, stroke_count=12):
    """Подпись инструмента: {'шаг_борозд', 'кромка', 'просвечивание'} (px, px, доля); с px_на_мм — и в мм.
    Пробных мазков `мазков` (сиды от `сид`), меряется середина каждого (средние 60 % длины): шаг — по ±0,42 ширины
    от оси со светом, кромка — по обоим бокам без света, просвечивание — по ±0,25 ширины от оси без света;
    профили всех мазков — в одну мерку. Кисть не пачкается."""
    prof, kr, pr = [], [], []
    for i in range(stroke_count):
        but_, b_, in_ = _signature_stroke(brush, load, int(seed) * 1009 + i, px_on_mm)
        prof.append(but_)
        kr.append(b_)
        pr.append(in_)
    step = step_grooves(profiles=np.vstack(prof))
    rim = shirina_kromki(np.vstack(kr))
    response = {'step_grooves': step, 'rim': rim, 'showthrough': float(np.mean(pr))}
    if px_on_mm:
        response['step_grooves_mm'] = None if step is None else step / px_on_mm
        response['rim_mm'] = None if rim is None else rim / px_on_mm
    return response
