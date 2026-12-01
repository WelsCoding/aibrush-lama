"""v4, Г-8: с чем встретился ход — сырая чужая краска под кистью и мягкая по сухому в новом слое.

Только читает: холст, кисть, сиды и журнал не меняются; файлы физики не тронуты. `Лежало` — то, что лежало на холсте
до хода: вид `перед_записью` у `укладка.положить_мазок` (в прямоугольнике мазка, до записи в слой). `разобрать` — после
хода, по полям следа ответа мазка: `о.чужое` и `о.серый` (`ответ.Ответ`), словами — в `print(о)` и подсказках С19, С20.

Чужое (С19). Сырое, с которым мешается ход (своего слоя, с `мешать_ниже` — и слоёв под ним; схватившееся — в меру
подвижности, как у физики мазка), под кистью: средний тон, взвешенный толщиной сырого. Говорится, когда всё вместе:
подобрано к положенному от `ПОДОБРАНО`, лежащее далеко от названного цвета (`ДАЛЕКО_L` или `ДАЛЕКО_AB`), тон следа
ушёл от названного к лежащему (`СДВИГ_L` или `СДВИГ_AB`).

Серый (С20). Мягкая кисть кроющей краской без разбавителя там, где в её слое краски ещё нет, а сырого под кистью нет ни
в одном слое, по лежащему далёкого тона: тон следа прошёл к названному меньше `ПУТЬ` пути от лежащего (OKLab, проекция).
Прозрачная и полукроющая краска и разбавитель — заказ просвета: не судим.

Пороги — из стенда (`тесты/test_встреча_Г8.py`, числа — справочник, «Ответ мазка»).
"""
import math

import numpy as np

from . import eye
from .paint import from_linear

PICKED = 0.1         # снято сырого к положенному (С13 — та же планка)
FAR_L = 20.0         # лежащее от названного: L серой шкалы
FAR_AB = 0.05        # … или a, b OKLab (длина)
SDVIG_L = 8.0           # тон следа от названного к лежащему: L
SDVIG_AB = 0.02         # … или a, b OKLab
PATH = 0.5              # С20: след прошёл к названному меньше такой доли пути от лежащего
WET = 1e-4             # сырая толщина, от которой краска сырая (`ответ.замерить`)
EMPTY = 0.02            # С20: покрытие своего слоя под кистью, ниже которого места в нём ещё нет
NE_MENSHE = 0.1         # доля места под кистью с сырым, меньше которой встреча — край, а не ход по сырому
ALONG = 16384              # тон лежащего — не больше чем по стольким пикселям (как `ответ.ТОН_ПО`)
NEUTRAL = 0.02         # насыщенность, ниже которой у цвета нет тона (h)


def _lab(lin):
    """Линейный RGB (…, 3) -> (L серой шкалы, a, b OKLab) средним по пикселям, как `х.средний`."""
    lab = eye.oklab(np.clip(from_linear(np.asarray(lin, np.float64).reshape(-1, 3)) * 255.0, 0.0, 255.0))
    return np.stack([eye._L(lab[:, 0]), lab[:, 1], lab[:, 2]], 1)


def named(paints):
    """Названный цвет хода [(линейный RGB, доля)] -> (L, a, b)."""
    weight = np.array([float(d_) for _, d_ in paints])
    return (_lab([c for c, _ in paints]) * (weight / max(float(weight.sum()), 1e-12))[:, None]).sum(0)


def _tone(L, a, b):
    C = math.hypot(a, b)
    rgb = eye.color(L, C, math.degrees(math.atan2(b, a)) % 360.0)
    return {'L': round(float(L), 2), 'C': round(C, 4), 'h': round(math.degrees(math.atan2(b, a)) % 360.0 if C >= 1e-6 else 0.0, 1),
            'rgb': rgb, 'hex': eye.hex_(rgb)}


def _Δh(from_, in_):
    """Поворот тона из → в, °; None — один из цветов без тона."""
    if math.hypot(from_[1], from_[2]) < NEUTRAL or math.hypot(in_[1], in_[2]) < NEUTRAL:
        return None
    d_ = math.degrees(math.atan2(in_[2], in_[1]) - math.atan2(from_[2], from_[1]))
    return round((d_ + 180.0) % 360.0 - 180.0, 1)


class Lay:
    """Что лежало в прямоугольнике мазка до записи. дальше — прежний вид `перед_записью` (снимки, скотч): зовётся следом."""

    def __init__(self, h_, target, lower, soft, further=None):
        self.h_, self.target, self.lower, self.soft, self.further = h_, target, lower, soft, further
        self.p_ = self.wet_amount = self.color = self.own_part = self.until = None
        self.dry_state = False

    def __call__(self, p_):
        self._take(p_)
        if self.further is not None:
            self.further(p_)

    def _take(self, p_):
        from .laying import _GRIP
        h_ = self.h_
        x0, y0, x1, y1 = (int(v) for v in p_)
        where = (slice(y0 - h_.y0, y1 - h_.y0), slice(x0 - h_.x0, x1 - h_.x0))
        total = col = None
        for with_ in (self.target,) + tuple(self.lower):
            in_ = np.asarray(with_.wetness[where])
            if not in_.any():
                continue
            s_n = np.asarray(with_.thickness[where], np.float64) * in_ * (1.0 - _GRIP * np.clip(np.asarray(with_.grip[where]), 0.0, 1.0))
            if s_n.max() <= WET:
                continue
            c = np.asarray(with_.color[where], np.float64) * s_n[..., None]
            total, col = (s_n, c) if total is None else (total + s_n, col + c)
        self.p_ = (x0, y0, x1, y1)
        if total is not None:
            self.wet_amount, self.color = total, col / np.maximum(total, 1e-12)[..., None]
        if self.soft and self.wet_amount is None:
            self.own_part = np.array(self.target.coverage[where])
            self.dry_state = not any((np.asarray(with_.thickness[where]) * np.asarray(with_.wetness[where]) > WET).any()
                                for with_ in h_._layers.values() if with_ is not self.target)
            if self.dry_state and float(self.own_part.min()) < EMPTY:
                self.until = h_._color(where[0].start, where[0].stop, where[1].start, where[1].stop)


def _shares(mask, *fields):
    """Значения полей в пикселях маски — не больше `ПО` штук (каждый k-й)."""
    n_ = np.flatnonzero(mask)
    if len(n_) > ALONG:
        n_ = n_[::-(-len(n_) // ALONG)]
    return [a.reshape((-1,) + a.shape[mask.ndim:])[n_] for a in fields]


def parse(l_, resp_, fields, paints, opaque):
    """Ответ мазка `о`, поля его следа, лежавшее `л`: `о.чужое`, `о.серый` (или None). кроющая — краска кроет и не разбавлена."""
    if l_.p_ is None or resp_.color is None or not paints:
        return
    under = fields['touch'] > 0.5
    h = math.radians(float(resp_.color['h']))
    trace = np.array([float(resp_.color['L']), float(resp_.color['C']) * math.cos(h), float(resp_.color['C']) * math.sin(h)])
    name = named(paints)
    spot = int(under.sum())
    if l_.wet_amount is not None:
        where = under & (l_.wet_amount > WET)
        n = int(where.sum())
        taken_count = float(resp_.wet_data['to_applied'])
        if n < NE_MENSHE * max(spot, 1) or taken_count < PICKED:
            return
        weight, c = _shares(where, l_.wet_amount, l_.color)
        lezh = (_lab(c) * weight[:, None]).sum(0) / float(weight.sum())
        d_, with_ = lezh - name, trace - name
        far = abs(d_[0]) >= FAR_L or math.hypot(d_[1], d_[2]) >= FAR_AB
        # сдвиг — только в сторону лежащего: тон прядей и просвет другого слоя сюда не идут
        k_L = with_[0] * math.copysign(1.0, d_[0]) >= SDVIG_L
        k_ab = (with_[1] * d_[1] + with_[2] * d_[2]) / max(math.hypot(d_[1], d_[2]), 1e-9) >= SDVIG_AB      # проекция на путь к лежащему
        if far and (k_L or k_ab):
            resp_.__dict__['foreign'] = {'picked': taken_count, 'lay': _tone(*lezh), 'named': _tone(*name), 'ΔL': round(float(with_[0]), 1),
                                   'Δh': _Δh(name, trace), 'Δab': round(math.hypot(with_[1], with_[2]), 3)}
        return
    if l_.until is not None and opaque and spot:
        where = under & (l_.own_part < EMPTY)
        if int(where.sum()) < 0.5 * spot:
            return
        c, = _shares(where, l_.until)
        lezh = _lab(c).mean(0)
        d_ = name - lezh
        if not (abs(d_[0]) >= FAR_L or math.hypot(d_[1], d_[2]) >= FAR_AB):
            return
        m_ = np.array([1.0 / 255.0, 1.0, 1.0])            # L серой шкалы — в единицы a, b
        path = float(((trace - lezh) * m_ * (d_ * m_)).sum() / ((d_ * m_) ** 2).sum())
        if path < PATH:
            resp_.__dict__['grey'] = {'closed': resp_.__dict__['closed'], 'path': round(path, 2), 'lay': _tone(*lezh), 'named': _tone(*name)}


def word_foreign(ch_, short=False):
    """Факт С19: в `print(о)` — полностью, в подсказке — коротко (строка подсказки — до ~220 знаков)."""
    Δh = '' if ch_['Δh'] is None else f" / Δh {ch_['Δh']:+.0f}°"
    if short:
        if ch_['Δh'] is None or abs(ch_['Δh']) < 5.0:          # тон не повернулся — сдвиг насыщенности
            Δh = ''
        return (f"ход по сырому чужому цвету: подобрано {ch_['picked']:.2f}, тон сдвинут на ΔL {ch_['ΔL']:+.0f}"
                f"{Δh or ' / Δa, b ' + format(ch_['Δab'], '.3f')} (лежало L {ch_['lay']['L']:.0f}, названо L {ch_['named']['L']:.0f})")
    return (f"ход по сырому чужому цвету: подобрано {ch_['picked']:.2f} к положенному, тон сдвинут на ΔL {ch_['ΔL']:+.0f}{Δh}, "
            f"Δa, b {ch_['Δab']:.3f} (лежало L {ch_['lay']['L']:.0f} {ch_['lay']['hex']}, названо L {ch_['named']['L']:.0f} {ch_['named']['hex']})")


def word_grey(with_, L):
    """Факт С20 — и в `print(о)`, и в подсказке. L — тон следа."""
    return (f"мягкая по сухому в новом слое — серый: закрыто {with_['closed']:.2f}, тон следа L {L:.0f} — {100 * with_['path']:.0f} % пути "
            f"от лежащего (L {with_['lay']['L']:.0f}) к названному (L {with_['named']['L']:.0f})")
