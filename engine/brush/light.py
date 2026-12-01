"""Свет по рельефу краски: нормаль из наклона карты толщины, свет сверху слева,
матовая часть и слабый блик; Г-2 — переотражение светлой краски, перелив света, что выше белого, к соседям, и
поверхность (матовое, полуматовое, лак) ключом вывода. Всё в линейном свете."""
import numpy as np

from .numbers import _SHADOW

FORCE_ALONG_DEFAULT = 0.40   # сдержанно: на тонкой краске рельеф едва виден, на пастозной читается
HEIGHT_RELIEF = 2.4       # во сколько пикселей «высоты» идёт единица толщины h
_LIGHT = np.array([-0.55, -0.62, 0.56])       # сверху слева (y растёт вниз)
_LIGHT = _LIGHT / np.linalg.norm(_LIGHT)
_HALFVECTOR = _LIGHT + np.array([0.0, 0.0, 1.0])
_HALFVECTOR = _HALFVECTOR / np.linalg.norm(_HALFVECTOR)
_SHEEN = 24.0
_GLARE_FLAT = float(_HALFVECTOR[2] ** _SHEEN)
# п. 20, падающая тень: луч идёт от точки к свету; в плоскости холста — на 1 px, вверх — на столько px высоты
_K_SVETU = (float(_LIGHT[0] / np.hypot(_LIGHT[0], _LIGHT[1])), float(_LIGHT[1] / np.hypot(_LIGHT[0], _LIGHT[1])))
_LIFT_RAY = float(_LIGHT[2] / np.hypot(_LIGHT[0], _LIGHT[1]))
SHADOW_ALONG_DEFAULT = 0.0    # выключена; рабочая сила, когда её зовут без числа, — `ТЕНЬ_РАБОЧАЯ`
SHADOW_WORKING = _SHADOW[7]
_STEPS = 4              # ступеней сглаживания рельефа для дальних преград: σ, 2σ, 4σ, 8σ
# Г-2, белила под светом. Шершавая грань отдаёт зрителю сверху меньше света, чем плоская: с наклона свет уходит вбок,
# на соседние грани, а у граней к свету матовый множитель упирается в белое. Светлая краска возвращает ушедшее:
# недостача света окна D = 1 − (матовый множитель, сглаженный гауссом σ ПЕРЕЛИВ px) (не меньше 0) приходит назад на
# долю альбедо — цвет c светит c · (м + ПЕРЕОТРАЖЕНИЕ · c · D). ПЕРЕОТРАЖЕНИЕ 1 — белое возвращает всю недостачу
# (свет окна сохраняется, светлее плоского шершавое не станет); тёмная краска (c → 0) почти ничего, тень борозд прежняя.
RE_REFLECTION = 1.0
# Свет выше белого (1 в линейном) экран не покажет; обрезанный, он пропадал, а тёмные грани оставались — белила серели
# (−6,4 L под светом 0,4, тычки в три слоя −12). Избыток каждого канала переливается поровну в соседние пиксели, где
# до белого есть место (гаусс σ ПЕРЕЛИВ px; на холсте 8 px/мм — 1 мм): разница тонов между ними не сжимается, тычки
# отдельные, свет окна сохраняется, белое не выше белого.
FLOW = 8.0
# Г-2, поверхность ключом вывода: (блеск — показатель блика, доля блика на силу света, насыщение — степень цвета
# в линейном (масло и лак убирают рассеяние с поверхности: цвет глубже), дымка — доля рассеяния с сухой поверхности
# (белёсый налёт матового)). None — умолчание: слабый узкий блик без дымки (на глаз сухое, как 'матовое'); журнал и слои ключ не трогает.
SURFACE = {
    None: (24.0, 0.10, 1.0, 0.0),
    'matte': (6.0, 0.02, 1.0, 0.035),
    'semi_matte': (16.0, 0.40, 1.06, 0.0),
    'varnish': (40.0, 1.20, 1.12, 0.0),
}
FIELD_SHADOWS = int(_SHADOW[6]) + sum(int(np.ceil(3.0 * v)) for v in [_SHADOW[1]] + [_SHADOW[1] * 2 ** k * np.sqrt(3.0) for k in range(_STEPS - 1)]) + 1   # px: столько соседей нужно точке, чтобы её тень не зависела от обреза


def _smooth(a, σ):
    """Гауссово сглаживание (В, Ш) с повтором края; ядро обрезано на 3σ.
    М-9: суммы копятся кусками по `_СТРОК` строк — кусок с ядром лежит в кэше процессора; порядок сложения у каждого
    пикселя прежний, значения те же бит в бит, а счёт широкой полосы вчетверо быстрее."""
    r = int(np.ceil(3.0 * σ))
    if r < 1:
        return a
    ya = np.exp(-0.5 * (np.arange(-r, r + 1) / σ) ** 2)
    ya = (ya / ya.sum()).astype(np.float32)
    V_, SH_ = a.shape
    p_ = np.pad(a, ((0, 0), (r, r)), mode='edge')
    b = np.zeros_like(a)
    for y in range(0, V_, _STR):
        bb, pp = b[y:y + _STR], p_[y:y + _STR]
        for i in range(2 * r + 1):
            bb += pp[:, i:i + SH_] * ya[i]
    p_ = np.pad(b, ((r, r), (0, 0)), mode='edge')
    a = np.zeros_like(b)
    for y in range(0, V_, _STR):
        aa = a[y:y + _STR]
        n_ = aa.shape[0]
        for i in range(2 * r + 1):
            aa += p_[y + i:y + i + n_] * ya[i]
    return a


_STR = 8     # М-9: строк в куске `_сгладить`


def shadow_relief(h, force):
    """П. 20. Множитель падающей тени по карте толщины h (В, Ш): 1 — точка видит свет, 1 − сила — в полной тени.

    Точка темнеет, когда на луче от неё к свету (`_СВЕТ`) рельеф стоит выше луча; полутень — по тому, на сколько
    преграда выше луча, и шире с расстоянием до преграды. Считается только из h; на плоском — ровно 1.
    За краем массива преград нет; чтобы кусок совпал с тем же местом целого, вызывающий даёт поле
    `ПОЛЕ_ТЕНИ` px (или край холста)."""
    h = np.asarray(h, dtype=np.float32)
    one = np.ones(h.shape, np.float32)
    if not force or h.size == 0:
        return one
    px_on_thickness, σ, threshold, softness, growth, aside, limit = _SHADOW[:7]
    H = _smooth(h * np.float32(px_on_thickness), σ)
    step_count = min(int(limit), int(np.ceil(float(H.max() - H.min()) / _LIFT_RAY)))
    if step_count < 1:
        return one
    V_, SH_ = H.shape
    # источник света не точка: чем дальше преграда, тем шире её полутень и вбок — дальние преграды берутся
    # с рельефа, сглаженного сильнее (σ, 2σ, 4σ, …; между ступенями — по прямой)
    grade_count, fields = [H], []
    while σ * 2 ** (len(grade_count) - 1) < σ + aside * step_count and len(grade_count) < _STEPS:
        k = len(grade_count)
        grade_count.append(_smooth(grade_count[-1], σ * 2 ** (k - 1) * np.sqrt(3.0)))
    for a in grade_count:
        fields.append(np.pad(a, step_count + 1, mode='constant', constant_values=-1e6))   # за краем преград нет
    above = np.zeros_like(H)                     # наибольшая доля тени по лучу
    for t in range(1, step_count + 1):
        ox, oy = t * _K_SVETU[0], t * _K_SVETU[1]
        ix, iy = int(np.floor(ox)), int(np.floor(oy))
        fx, fy = np.float32(ox - ix), np.float32(oy - iy)
        y0, x0 = step_count + 1 + iy, step_count + 1 + ix
        ur = min(float(np.log2(1.0 + aside * t / σ)), len(grade_count) - 1.0)
        k = min(int(ur), len(grade_count) - 2) if len(grade_count) > 1 else 0
        with_ = None
        for p_, weight in ((fields[k], 1.0 - (ur - k)),) + (((fields[k + 1], ur - k),) if len(grade_count) > 1 else ()):
            if weight <= 0.0:
                continue
            v = (p_[y0:y0 + V_, x0:x0 + SH_] * ((1 - fx) * (1 - fy)) + p_[y0:y0 + V_, x0 + 1:x0 + 1 + SH_] * (fx * (1 - fy))
                 + p_[y0 + 1:y0 + 1 + V_, x0:x0 + SH_] * ((1 - fx) * fy) + p_[y0 + 1:y0 + 1 + V_, x0 + 1:x0 + 1 + SH_] * (fx * fy))
            v *= np.float32(weight)
            with_ = v if with_ is None else with_ + v
        with_ -= H
        with_ -= np.float32(t * _LIFT_RAY + threshold)   # на столько преграда выше луча, px высоты; ниже порога тени не кладёт
        with_ *= np.float32(1.0 / (softness + growth * t))   # полутень шире с расстоянием
        np.clip(with_, 0.0, 1.0, out=with_)
        with_ *= np.float32(1.0 - t / (limit + 1.0))   # дальняя тень слабее, к пределу сходит на нет
        np.maximum(above, with_, out=above)
    above = above * above * (3.0 - 2.0 * above)
    return (1.0 - np.float32(force) * above).astype(np.float32)


def surface_output(surface):
    """Г-2: (блеск, доля блика, насыщение, дымка) ключа поверхности; неизвестный ключ — ValueError с перечнем."""
    if surface not in SURFACE:
        raise ValueError(f"surface={surface!r}: одно из {[k_ for k_ in SURFACE if k_]} или None (умолчание: слабый узкий блик без дымки)")
    return SURFACE[surface]


def factors(h, force=FORCE_ALONG_DEFAULT, shadow=SHADOW_ALONG_DEFAULT, without=None, surface=None):
    """По карте толщины h (В, Ш) — матовый множитель (1 на плоском) и добавка блика (0 на плоском).
    тень — сила падающей тени (п. 20): 0 — её нет, всё как было; больше — матовый множитель и блик темнеют там,
    куда рельеф кладёт тень (`свет.тень_рельефа`; куску нужно поле `ПОЛЕ_ТЕНИ` px).
    без — (по x, по y), К9: наклон, которого в h быть не должно (ступень у кромки верхнего слоя над толщей нижних,
    `Холст._без_канавы`), — вычитается из наклона h; None — нечего вычитать.

    поверхность — Г-2, ключ вывода (`ПОВЕРХНОСТИ`): блеск и доля блика; None — умолчание: слабый узкий блик без дымки.

    Края массива считаются односторонней разностью; вызывающий даёт поле в 1 px,
    если режет картинку полосами."""
    h = np.asarray(h, dtype=np.float32)
    gx = np.empty_like(h)
    gy = np.empty_like(h)
    gx[:, 1:-1] = (h[:, 2:] - h[:, :-2]) * 0.5
    gx[:, 0] = h[:, 1] - h[:, 0]
    gx[:, -1] = h[:, -1] - h[:, -2]
    gy[1:-1] = (h[2:] - h[:-2]) * 0.5
    gy[0] = h[1] - h[0]
    gy[-1] = h[-1] - h[-2]
    if without is not None:
        gx -= without[0]
        gy -= without[1]
    gx *= HEIGHT_RELIEF
    gy *= HEIGHT_RELIEF
    norm = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
    nx = -gx * norm
    ny = -gy * norm
    nz = norm
    matte = (nx * _LIGHT[0] + ny * _LIGHT[1] + nz * _LIGHT[2]) / _LIGHT[2]
    np.clip(matte, 0.0, 3.0, out=matte)
    matte = 1.0 + force * (matte - 1.0)
    np.clip(matte, 0.05, None, out=matte)
    nh = nx * _HALFVECTOR[0] + ny * _HALFVECTOR[1] + nz * _HALFVECTOR[2]
    np.clip(nh, 0.0, 1.0, out=nh)
    if surface is None:
        glare = (nh ** _SHEEN - _GLARE_FLAT) * (0.10 * force)
    else:
        sheen, share = surface_output(surface)[:2]
        glare = (nh ** sheen - float(_HALFVECTOR[2] ** sheen)) * (share * force)
    np.clip(glare, 0.0, None, out=glare)
    if shadow:
        t_ = shadow_relief(h, shadow)
        matte = matte * t_
        glare = glare * t_
    return matte.astype(np.float32), glare.astype(np.float32)


def field_flow():
    """px: радиус гаусса `ПЕРЕЛИВ` (по нынешнему значению). Картинке куска нужно поле в два таких радиуса сверх поля
    света (`вывести` — недостача окна, `перелить` — перелив), чтобы кусок совпал с тем же местом целого."""
    return int(np.ceil(3.0 * FLOW))


def pour(k_):
    """Г-2. к (В, Ш, 3) линейный свет -> тот же, но не выше 1: избыток над белым каждого канала уходит поровну в
    соседние пиксели этого канала, где до 1 есть место (гаусс σ `ПЕРЕЛИВ` px). Свет в окне сохраняется, пока места
    хватает; разница тонов у непереполненных не меняется. Без избытка — тот же массив; дальше `поле_перелива()` px от
    избытка — бит в бит."""
    if not (k_ > 1.0).any():
        return k_
    resp_ = np.minimum(k_, np.float32(1.0))
    for i in range(k_.shape[2]):
        e = k_[..., i] - resp_[..., i]
        if not e.any():
            continue
        E = _smooth(e, FLOW)
        exists = resp_[..., i] < 1.0
        N = _smooth(exists.astype(np.float32), FLOW)
        d_ = np.zeros_like(E)
        np.divide(E, N, out=d_, where=(E > 0.0) & (N > 1e-6) & exists)
        np.minimum(resp_[..., i] + d_, np.float32(1.0), out=resp_[..., i])
    return resp_


def shortfall(m_):
    """Г-2. Недостача света окна по матовому множителю м (В, Ш): 1 − м, сглаженный гауссом σ `ПЕРЕЛИВ` px, не меньше 0
    (меньше 1e-5 — 0: на плоском ровно 0)."""
    D = np.float32(1.0) - _smooth(np.asarray(m_, np.float32), FLOW)
    D[D < 1e-5] = 0.0
    return D


def derive(color, m_, b_, D, surface=None):
    """Г-2. Освещённый цвет до перелива: цвет (В, Ш, 3) линейный, м, б — из `множители`, D — `недостача(м)`.
    Переотражение светлой краски (`ПЕРЕОТРАЖЕНИЕ`), насыщение и дымка поверхности, блик."""
    saturation, haze = surface_output(surface)[2:]
    if saturation != 1.0:
        color = np.power(np.clip(color, 0.0, None), np.float32(saturation))
    m3 = m_[..., None]
    if RE_REFLECTION and D.any():
        m3 = m3 + color * (np.float32(RE_REFLECTION) * D)[..., None]
    k_ = color * m3
    if haze:
        k_ = k_ * np.float32(1.0 - haze) + (np.float32(haze) * m_)[..., None]
    k_ = k_ + b_[..., None]
    return k_.astype(np.float32)


def light_up(color, h, force=FORCE_ALONG_DEFAULT, shadow=SHADOW_ALONG_DEFAULT, surface=None):
    """цвет (В, Ш, 3) линейный, h (В, Ш) -> освещённый цвет, не выше белого (Г-2: переотражение, перелив,
    поверхность). тень — сила падающей тени (п. 20), 0 — нет. Как `Холст.картинка`, но края массива без соседей."""
    m_, b_ = factors(h, force, shadow, surface=surface)
    return pour(derive(np.asarray(color, np.float32), m_, b_, shortfall(m_), surface))


def layer_light(h, force=FORCE_ALONG_DEFAULT, shadow=SHADOW_ALONG_DEFAULT, without=None):
    """Серый слой света в гамме sRGB 0..1, нейтраль 0,5 — класть поверх цвета
    в режиме «Жёсткий свет» (Hard Light): ниже 0,5 — умножение (точно наш матовый
    множитель), выше — осветление (точно на среднем тоне, на прочих приближённо).
    тень — сила падающей тени (п. 20), 0 — нет: тень входит в тот же слой. без — как у `множители` (К9)."""
    m_, b_ = factors(h, force, shadow, without)
    full_level = m_ + b_ * 4.0                       # блик на среднем тоне
    gamma = np.power(np.clip(full_level, 0.0, None), 1.0 / 2.2)
    return np.clip(0.5 * gamma, 0.0, 1.0).astype(np.float32)
