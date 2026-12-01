"""Смешение пигментов: цвет -> кривая отражения (12 полос) -> Кубелка–Мунк -> цвет.

Своя модель, без чужих таблиц:
  * три гладких базисных спектра (синий, зелёный, красный участки 400–700 нм),
    в сумме дающих единицу: белый = ровная кривая, любой RGB = их взвешенная сумма;
  * каждая краска описывается парой (K, S) на полосу: поглощение и рассеяние.
    Рассеяние растёт с отражением (светлый пигмент рассеивает сильнее — как белила),
    поэтому чёрный не «съедает» белый с первой капли;
  * K и S смешиваются линейно по долям красок, отражение смеси — по Кубелке–Мунку;
  * обратно в RGB — наименьшие квадраты на те же базисные спектры
    (ход «цвет -> спектр -> цвет» без смешения возвращает цвет точно).
"""
import numpy as np

from .fast import clamp

from .numbers import _KIND, _THINNER

BANDS = 12
_LAMBDA = np.linspace(400.0, 700.0, BANDS)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


_B_SIN = _sigmoid((492.0 - _LAMBDA) / 13.0)
_B_KRA = _sigmoid((_LAMBDA - 588.0) / 13.0)
_B_ZEL = 1.0 - _B_SIN - _B_KRA
BASIS = np.stack([_B_KRA, _B_ZEL, _B_SIN], axis=1)          # (12, 3)
BACK = np.linalg.pinv(BASIS)                              # (3, 12)

_HALF = 0.008      # самое тёмное отражение (идеально чёрных красок нет)
_CEILING = 0.985  # самое светлое
_RASSEYANIE0 = 0.15  # рассеяние самой тёмной краски (у белой 1 + это)


def v_lineinyi(srgb):
    """sRGB 0..255 (или массив) -> линейный свет 0..1."""
    c = np.asarray(srgb, dtype=np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def from_linear(lin):
    """линейный свет 0..1 -> sRGB 0..1 (гамма)."""
    c = clamp(np.asarray(lin, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1.0 / 2.4) - 0.055)


def reflection(rgb):
    """линейный RGB (..., 3) -> кривая отражения (..., 12)."""
    rgb = clamp(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    return _HALF + (_CEILING - _HALF) * (rgb @ BASIS.T)


def v_ks(rgb):
    """линейный RGB (..., 3) -> пигментное состояние (..., 24): K на 12 полос и S на 12 полос."""
    r = reflection(rgb)
    s = r + _RASSEYANIE0
    k = (1.0 - r) ** 2 / (2.0 * r) * s
    return np.concatenate([k, s], axis=-1)


def from_ks(ks):
    """пигментное состояние (..., 24) -> линейный RGB (..., 3)."""
    ks = np.asarray(ks, dtype=np.float64)
    q = np.maximum(ks[..., :BANDS], 0.0) / np.maximum(ks[..., BANDS:], 1e-9)
    r = 1.0 + q - np.sqrt(q * q + 2.0 * q)
    rgb = ((r - _HALF) / (_CEILING - _HALF)) @ BACK.T
    return clamp(rgb, 0.0, 1.0)


def mix(a, b, share_b=0.5):
    """Смесь двух красок (линейный RGB). доля_b — доля второй краски, число или массив (...)."""
    t = np.asarray(share_b, dtype=np.float64)[..., None]
    return from_ks(v_ks(a) * (1.0 - t) + v_ks(b) * t)


def mix_srgb(a, b, share_b=0.5):
    """То же для цветов sRGB 0..255; ответ — sRGB 0..255 (дробные)."""
    return from_linear(mix(v_lineinyi(a), v_lineinyi(b), share_b)) * 255.0


# ---------------------------------------------------------------- вид краски (п. 10, инструмент 3)
KINDS = {'opaque': 1.0, 'semi_opaque': _KIND[0], 'transparent_paint': _KIND[1], 'glazing': 0.0, 'medium': 0.0}   # мутность: доля плёнки, что кроет своим цветом; Ф-1: лессировочная — чистая лессировка, не кроет вовсе


class Paint(tuple):
    """Краска с видом: `Краска((r, g, b), 'прозрачная')` — идёт везде, где цвет (в `мазок`, `набрать`, в список красок).

    вид — 'кроющая' (как просто (r, g, b)), 'полукроющая', 'прозрачная', 'лессировочная' (мутность 0: тёмное не
    высветляет), 'медиум' (Ф-2: масло или лак без пигмента — плёнка без цвета, `МЕДИУМ`; цвет лежащего не меняет, кладёт
    только толщину) или число-мутность 0..1. Сколько нижнего видно
    сквозь слой, решает толщина плёнки в этом месте: мутная доля кроет своим цветом (покрытие растёт с толщиной),
    прозрачная темнит лежащее на просвет — свет идёт сквозь слой дважды, пропуск = цвет ** (толщина / `_ВИД[2]`)."""
    def __new__(cls, rgb=(255, 255, 255), kind='opaque'):
        with_ = super().__new__(cls, (255.0, 255.0, 255.0) if kind == 'medium' else (float(v) for v in tuple(rgb)[:3]))
        if isinstance(kind, str):
            if kind not in KINDS:
                raise ValueError(f'вид краски: {sorted(KINDS)} или число 0..1, а не {kind!r}')
            with_.turbidity = KINDS[kind]
        else:
            with_.turbidity = float(clamp(kind, 0.0, 1.0))
        with_.kind = kind
        return with_

    def __reduce__(self):
        return (Paint, (tuple(self), self.kind))


MEDIUM = Paint(kind='medium')      # Ф-2: бесцветная плёнка — `х.мазок(путь, МЕДИУМ, кисть, разбавитель=1)`


def skip_film(color, thickness, turbidity):
    """Пропуск света плёнкой не кроющей краски (туда и обратно): цвет (..., 3) линейный, толщина (...) в единицах h."""
    return np.power(clamp(color, _HALF, 1.0), ((1.0 - turbidity) / _KIND[2]) * np.maximum(thickness, 0.0)[..., None])


def thin(thinner, load, turbidity, even_const, supply):
    """Г-1: краска с разбавителем (0–1) — доводы мазка, которыми она ложится: (толщина-нагрузка числом, мутность, ровно, запас).
    нагрузка — 'протирка', 'обычная', 'пастозная' или число (как у мазка; None сюда не идёт — нагрузка кисти). Жидкая
    плёнка тоньше и прозрачнее, течёт, как с `ровно` (и у не кроющей), сухой срыв тянется дольше; 0 — всё как дано."""
    from .tool import LOADS
    m_ = float(thinner or 0.0)
    if m_ <= 0.0:
        return load, turbidity, even_const, supply
    n_ = LOADS[load] if isinstance(load, str) else float(load)
    return (n_ * (1.0 - _THINNER[0] * m_), float(turbidity) * (1.0 - _THINNER[1] * m_), max(float(even_const or 0.0), m_),
            None if supply is None else float(supply) * (1.0 + _THINNER[2] * m_))


def check_thinner(thinner, load):
    """Г-1: разбавитель мазка — 0–1, не с полупустой ('сухая') и не с вытертой (0) кистью; иначе ValueError."""
    if thinner is None:
        return None
    m_ = float(thinner)
    if not 0.0 <= m_ <= 1.0:
        raise ValueError(f'мазок: разбавитель ("medium") — от 0 до 1, а не {thinner!r}')
    if m_ and (load == 'dry' or (not isinstance(load, str) and float(load) <= 0.0)):
        raise ValueError('мазок: разбавитель ("medium") — краске на кисти; с нагрузкой \'сухая\' (полупустая) и 0 (вытертая) не идёт')
    return m_
