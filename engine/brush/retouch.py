"""М-3: правка высохшей краски — `размочить` и `прижать` (в журнале — строка {"wet": …} и строка с "tool": "knife").

Высохшее ни кисть, ни нож без краски, ни тряпка не берут (Ф-3: сухое не мнётся). У живописца на это два приёма.

**Размочить** — масло (или растворитель) поверх сухого: верх плёнки набухает и снова берётся кистью, тряпкой и ножом.
Масло входит сверху и неглубоко: за раз сырым становится не больше `_РАЗМОЧ[0]` толщины (h) от поверхности — у тонкого
письма это весь слой, у пастозного вала только кожа, тело под ней стоит твёрдым. Влажность слоя — доля его толщины,
что сыра и лежит сверху (так её читают нож и снятие): размоченное — `доля` × достигнутая глубина. Повторный вызов
глубже не идёт (масло стоит на той же коже), слой выше забирает глубину на свою толщину. Схват (`схватить`) снимается
в ту же меру: корка размягчается на достигнутой доле толщины.

**Прижать** — ход ножа плашмя по сухому: нож срезает то, что выше его плоскости, и оставляет ровную площадку.
Плоскость — не линия под рукой, а лезвие: оно лежит на холсте подошвой (`_ПРИЖИМ[1]` мм по ходу × ширина кромки).
Опора лезвия — краска под подошвой, а не грунт рядом (М-3-2): точка от четверти самой высокой под подошвой держит
лезвие в полную меру, тоньше — в меру своей толщины, голый грунт не держит и вниз лезвие не тянет. Слабый нажим — нож
едет по вершинам (среднее высот верхних 15 % опоры) и ничего не берёт; с нажимом лезвие садится к телу краски под
собой (медиана высот опоры): нажим 0,6 — полпути от вершин к телу, от 0,9 — до тела. Тело мазка нож не срывает: ниже
этой медианы лезвие не идёт, сколько ни дави, — и там, где кромка косо сходит с вала и большей частью висит над
грунтом, оно стоит на вале. Тонкий слой рядом с валом опора слабая: вал на ровном слое срезается до него, вал на
голом грунте — до своей середины. `глубина` (мм) — осторожный ход: ниже самой высокой точки под подошвой больше чем
на столько лезвие за ход не садится. Слой, названный в `слой`, под целой краской другого слоя не режется. Всё, что выше плоскости, — сухое и сырое — уходит
на нож и с холста: сухая крошка валика не даёт. Цвет остаётся цветом слоя (срез открывает нутро того же мазка), где
слой срезан насквозь — открывается то, что под ним; грунт и зерно нож не режет. Случайных чисел нет."""
import numpy as np

from .fast import clamp
from .removal import _step, _remove

MM_ON_H = 0.4                # мм краски в единице толщины h (`холст.ММ_НА_H`)
_SOFTEN = (0.25,)            # на столько h от поверхности масло размягчает сухое (0,1 мм — кожа плёнки)
_PRESS = (None, 4.0, 0.3, 0.9, 0.03, 0.15, 0.02, 0.25)   # [0] глубина по умолчанию, мм: ниже самой высокой точки под подошвой нож за ход не идёт (None — предела нет: глубину ведёт нажим); [1] длина подошвы ножа по ходу, мм; [2] нажим, до которого нож едет по вершинам; [3] нажим, с которого лезвие сидит на теле; [4] нажим, ниже которого нож холста не касается (как `_НОЖ[7]`); [5] доля высот под подошвой, чьё среднее — «вершины»; [6] h, тоньше которого срез не считается следом; [7] доля самой высокой точки под подошвой, от которой краска держит лезвие в полную меру (тоньше — в меру толщины, голый грунт не держит)
_PIECE = 256


def soften(canvas, share, layer=None, region=None):
    """Вернуть сухому верху краски влажность (шапка модуля). доля 0–1; слой — имя или None (все: глубина считается
    от поверхности, верхние слои её забирают); область — (x0, y0, x1, y1) или None. Ответ: площадь, где влажность
    выросла, px."""
    share = float(clamp(share, 0.0, 1.0))
    if share <= 0.0:
        return 0
    gy, gx = canvas._region(region)
    names = list(canvas.layers)
    if layer is not None and layer not in names:
        return 0
    grew = 0
    for y0 in range(gy.start, gy.stop, _PIECE):
        for x0 in range(gx.start, gx.stop, _PIECE):
            where = (slice(y0, min(y0 + _PIECE, gy.stop)), slice(x0, min(x0 + _PIECE, gx.stop)))
            above = None                                           # толщина слоёв над текущим
            for name in names[::-1]:
                with_ = canvas.layers[name]
                h = np.asarray(with_.thickness[where], np.float64)
                if not h.any():
                    continue
                if layer is None or name == layer:
                    depth = _SOFTEN[0] if above is None else np.maximum(_SOFTEN[0] - above, 0.0)
                    reached_mask = np.minimum(h, depth)               # толщина слоя, до которой дошло масло
                    w = np.asarray(with_.wetness[where], np.float64)
                    wet_amount = np.maximum(h * w, share * reached_mask)
                    w2 = np.where(h > 1e-9, clamp(wet_amount / np.maximum(h, 1e-9), 0.0, 1.0), w)
                    softer = share * np.where(h > 1e-9, reached_mask / np.maximum(h, 1e-9), 0.0)
                    sch = np.asarray(with_.grip[where], np.float64)
                    sh2 = sch * (1.0 - softer)
                    became = (w2 > w + 1e-7)
                    if became.any() or (sh2 < sch - 1e-7).any():
                        grew += int(became.sum())
                        with_.wetness[where] = w2.astype(np.float32)
                        with_.grip[where] = sh2.astype(np.float32)
                above = h if above is None else above + h
    return grew


class Pressed:
    """Ответ `х.прижать`: `прямоугольник` (x0, y0, x1, y1) хода ножа; `под_ножом` — px под лезвием; `срезано` — px, где
    нож снял краску; `на_нож` — объём срезанного, h·px² (ушёл с холста), `мм3` — он же в мм³; `доля` — срезанное к
    краске, лежавшей под ножом; `глубже` — самый глубокий срез, мм; `сырого` — доля сырой краски в срезанном;
    `почему` — слово, если нож ничего не снял."""
    __slots__ = ('rectangle', 'under_knife', 'cut', 'on_knife', 'mm3', 'share', 'deeper', 'wet', 'why', '_cells')

    def __init__(self, **fields):
        for name in self.__slots__:
            setattr(self, name, fields.get(name))

    def __bool__(self):
        return bool(self.cut)

    def __repr__(self):
        if not self.cut:
            return f'Прижато(ничего не срезано: {self.why})'
        return (f'Прижато(срезано {self.cut} px из {self.under_knife} под ножом, на нож {self.on_knife:.1f} h·px² '
                f'({self.mm3:.2f} мм³, {self.share:.0%} краски под ножом), глубже всего {self.deeper:.2f} мм'
                + (f', сырого в срезанном {self.wet:.0%}' if self.wet else '') + ')')


def _plane(S, p, depth_h, px_on_mm):
    """Высота лезвия на каждом шаге хода (N,). S (N, nu) — толщина краски под кромкой по шагам (шаг 0,5 px),
    p (N,) — нажим. Подошва — окно шагов длиной `_ПРИЖИМ[1]` мм вокруг кромки. Опора лезвия — краска под подошвой:
    голый грунт рядом не держит и не тянет вниз. Тело — высота, ниже
    которой лежит половина опоры (медиана высот с весом точки: от `_ПРИЖИМ[7]` самой высокой — 1, тоньше — в меру
    толщины), вершины — среднее высот верхних `_ПРИЖИМ[5]` опоры. Где нож оторван (нажим ниже `_ПРИЖИМ[4]`) или под подошвой краски нет — +inf.
    Окна читаются через px (каждый второй шаг и каждая вторая точка кромки) и считаются кусками шагов: память хода —
    десятки МБ при любой длине."""
    N, nu = S.shape
    half = max(1, int(round(0.5 * _PRESS[1] * px_on_mm / 0.5)))
    half += half % 2                                                 # чётная: окно через шаг симметрично вокруг кромки
    touches_flag = p >= _PRESS[4]
    Sk = np.where(touches_flag[:, None], S, 0.0)[:, ::2]               # под оторванным ножом краска в опору не идёт
    Sk = np.pad(Sk, ((half, half), (0, 0)))
    m = (half + 1) * Sk.shape[1]                                    # точек в окне
    top, body, peak = np.full(N, np.inf), np.full(N, np.inf), np.full(N, np.inf)
    piece = max(1, int(4e6 // m))
    for i0 in range(0, N, piece):
        i1 = min(i0 + piece, N)
        windows = np.lib.stride_tricks.sliding_window_view(Sk[i0:i1 + 2 * half], 2 * half + 1, axis=0)[:, :, ::2].reshape(i1 - i0, m)
        row = np.sort(windows, axis=1)
        retains = clamp(row / np.maximum(_PRESS[7] * row[:, -1:], 1e-12), 0.0, 1.0)   # вес точки в опоре: от четверти самой высокой — полный, тоньше — в меру толщины, грунт — ноль
        accumulates = np.cumsum(retains, axis=1)
        all_total = accumulates[:, -1]
        exists = row[:, -1] > 1e-9
        j = (accumulates >= 0.5 * all_total[:, None]).argmax(axis=1)
        weight = np.where(accumulates > (1.0 - _PRESS[5]) * all_total[:, None], retains, 0.0)
        body[i0:i1] = np.where(exists, row[np.arange(i1 - i0), j], np.inf)
        top[i0:i1] = np.where(exists, (weight * row).sum(axis=1) / np.maximum(weight.sum(axis=1), 1e-12), np.inf)
        peak[i0:i1] = np.where(exists, row[:, -1], np.inf)
    force = clamp((p - _PRESS[2]) / (_PRESS[3] - _PRESS[2]), 0.0, 1.0)
    with np.errstate(invalid='ignore'):
        z = np.maximum(body + (top - body) * (1.0 - force), np.where(force > 0.0, peak - depth_h * np.maximum(force, 1e-9), np.inf))   # глубже `глубина` под самой высокой точкой под подошвой лезвие за ход не садится
    return np.where(touches_flag & (force > 0.0) & np.isfinite(body), z, np.inf)


def press(canvas, points, width, layer=None, depth=None):
    """Ход ножа плашмя по лежащей краске: срезать всё выше плоскости лезвия (шапка модуля). точки — (x, y, нажим, …);
    ширина — длина кромки, px; слой — имя (режется только он и только там, где над ним нет краски другого слоя) или None (сверху вниз все); глубина — мм, не глубже
    стольких под самой высокой точкой под ножом за ход (None — предела нет, глубину ведёт нажим). Ответ — `Прижато`."""
    if not width > 0:
        raise ValueError('press: the knife width must be above zero')
    depth_mm = _PRESS[0] if depth is None else float(depth)
    if depth_mm is not None and not depth_mm > 0:
        raise ValueError('press: the depth is mm, above zero')
    pm = float(canvas.px_on_mm or 8.0)
    path, d = _step(points, 0.5)
    x, y, p = path[:, 0] - canvas.x0, path[:, 1] - canvas.y0, path[:, 2]
    N = len(path)
    W = float(width)
    r = W / 2 + 2.0
    bx0, by0 = max(int(np.floor(x.min() - r)), 0), max(int(np.floor(y.min() - r)), 0)
    bx1, by1 = min(int(np.ceil(x.max() + r)) + 1, canvas.width), min(int(np.ceil(y.max() + r)) + 1, canvas.height)
    empty = lambda why: Pressed(rectangle=(bx0 + canvas.x0, by0 + canvas.y0, bx1 + canvas.x0, by1 + canvas.y0), under_knife=0, cut=0,   # noqa: E731
                                   on_knife=0.0, mm3=0.0, share=0.0, deeper=0.0, wet=0.0, why=why)
    if bx1 <= bx0 or by1 <= by0:
        return empty('stroke past the canvas')
    if not (p >= _PRESS[4]).any():
        return empty('the knife never touched the canvas (pressure 0)')
    where = (slice(by0, by1), slice(bx0, bx1))
    bh, bw = by1 - by0, bx1 - bx0
    names = list(canvas.layers)
    cuts = [name for name in names if layer is None or name == layer]
    if not cuts:
        return empty(f'слоя {layer!r} нет' if layer is not None else 'there is no paint on the canvas')
    surface = np.asarray(canvas.relief(by0, by1, bx0, bx1, full_level=True), np.float64)
    # --- кромка по шагам: какие пиксели под ней и на какой высоте она идёт
    nu = max(2, int(np.ceil(W / 0.5)))
    uu = (np.arange(nu) + 0.5) * (W / nu) - W / 2
    ax, ay = -d[:, 1], d[:, 0]
    ix = np.floor(x[:, None] + uu[None, :] * ax[:, None] - bx0).astype(np.intp)
    iy = np.floor(y[:, None] + uu[None, :] * ay[:, None] - by0).astype(np.intp)
    ok = (ix >= 0) & (ix < bw) & (iy >= 0) & (iy < bh)
    S = np.where(ok, surface[clamp(iy, 0, bh - 1), clamp(ix, 0, bw - 1)], np.nan)
    S = np.where(np.isnan(S), 0.0, S)                              # за краем холста краски нет
    z = _plane(S, p, np.inf if depth_mm is None else depth_mm / MM_ON_H, pm)
    Z = np.full(bh * bw, np.inf)
    q = (iy * bw + ix)[ok]
    np.minimum.at(Z, q, np.broadcast_to(z[:, None], (N, nu))[ok])
    under = np.zeros(bh * bw, bool)
    under[q[np.broadcast_to((p >= _PRESS[4])[:, None], (N, nu))[ok]]] = True
    Z, under = Z.reshape(bh, bw), under.reshape(bh, bw)
    excess = np.where(np.isfinite(Z), np.maximum(surface - Z, 0.0), 0.0)
    if not (excess > 1e-9).any():
        resp_ = empty('нож едет по вершинам: выше плоскости лезвия ничего нет (нажим от 0,3 сажает лезвие ниже; '
                  'ровное место срезать нечем)' if excess.size and under.any() else 'nothing under the knife')
        resp_.under_knife = int(under.sum())
        return resp_
    # --- срез: сверху вниз по слоям, не больше толщины слоя
    canvas._to_records((bx0 + canvas.x0, by0 + canvas.y0, bx1 + canvas.x0, by1 + canvas.y0))
    lay = 0.0
    removed_total, wet = np.zeros((bh, bw)), 0.0
    left = excess.copy()
    above = np.zeros((bh, bw))                                     # толщина слоёв над текущим, которые не режутся
    for name in names[::-1]:
        with_ = canvas.layers[name]
        h = np.asarray(with_.thickness[where], np.float64)
        if name not in cuts:
            above = above + h
            continue
        lay += float(h[under].sum())
        remove = np.where(above > 1e-6, 0.0, np.minimum(left, h))   # под целой краской другого слоя нож не достаёт: там слой не режется
        if (remove > 0.0).any():
            wet += float(np.minimum(remove, h * np.asarray(with_.wetness[where], np.float64)).sum())
            if with_.skip is not None:                             # не кроющая плёнка тоньше — светлее
                share = np.where(h > 1e-6, clamp((h - remove) / np.maximum(h, 1e-6), 0.0, 1.0), 1.0)
                with_.skip[where] = np.power(np.asarray(with_.skip[where], np.float64), share[..., None]).astype(np.float32)
            _remove(with_, where, remove.astype(np.float32))
            removed_total += remove
            left = left - remove
    volume = float(removed_total.sum())
    trace = removed_total > _PRESS[6]
    if volume <= 0.0:
        resp_ = empty('выше плоскости лезвия краски слоя нет — там грунт или другой слой')
        resp_.under_knife = int(under.sum())
        return resp_
    ys, xs = np.nonzero(trace)                                    # зеркалу С18: срезано px по клеткам 32 px (`подсказки.КЛЕТКА`)
    indexes, how_much = np.unique(((ys + by0 + canvas.y0) // 32) * 100000 + (xs + bx0 + canvas.x0) // 32, return_counts=True)
    return Pressed(_cells=dict(zip(indexes.tolist(), how_much.tolist())),
                   rectangle=(bx0 + canvas.x0, by0 + canvas.y0, bx1 + canvas.x0, by1 + canvas.y0), under_knife=int(under.sum()),
                   cut=int(trace.sum()), on_knife=volume, mm3=volume * MM_ON_H / (pm * pm), share=volume / max(lay, 1e-12),
                   deeper=float(removed_total.max()) * MM_ON_H, wet=wet / volume, why=None)
