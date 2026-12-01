"""Мн-4: счёт мерки без питоньих циклов — те же числа бит в бит (`тесты/test_скорость_мерки_Мн4`): суммы идут в том же порядке."""
import math

import numpy as np
from scipy import ndimage

from . import eye

_CORES = {}
_LIN = []


def oklab(rgb):
    """`глаз.oklab`: целые (uint8) — таблицей. Не в `глаз.py`: его текст — в хеше таблицы фактуры (`фактура.хеш`)."""
    if not (isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.size > 256):
        return eye.oklab(rgb)
    if not _LIN:
        _LIN.append(eye._lin(np.arange(256.0)))
    return np.cbrt(_LIN[0][rgb] @ eye._M1.T) @ eye._M2.T


def _yadro(σ):
    """Ядро `ndimage.gaussian_filter` (truncate 4)."""
    if σ not in _CORES:
        r = int(4.0 * float(σ) + 0.5)
        e = np.zeros(2 * r + 1)
        e[r] = 1.0
        _CORES[σ] = ndimage.gaussian_filter1d(e, σ, mode='constant')
    return _CORES[σ]


class Grid:
    """Гауссиана σ, нужная только в узлах сетки `нач::шаг`: `размыть(a)` — `ndimage.gaussian_filter(a, σ, mode='reflect')
    [нач::шаг, нач::шаг]`, по первой оси считаются только строки сетки. `сдвиг(dy, dx)` — то же для `h · np.roll(h, (−dy, −dx))`
    (`h` — массив, данный при создании); `узлы` — маска узлов, где ответ нужен (в прочих — что угодно)."""
    BAND, ROWS = 128, 32                                       # столбцов и строк сетки за раз: окно — в кэше

    def __init__(self, h, σ, start_idx, step):
        self.h, self.σ, self.start_idx, self.step = h, σ, start_idx, step

    def blur(self, a):
        return self._count(lambda x0, x1, y0, y1, dest: np.copyto(dest, a[y0:y1, x0:x1]), None)

    def sdvig(self, dy, dx, nodes=None):
        h = self.h
        V_, SH_ = h.shape
        dy %= V_

        def band(x0, x1, y0, y1, dest):
            j = (x0 + dx) % SH_
            k_ = min(x1 - x0, SH_ - j)                               # дальше края — с начала строки
            m_ = min(max(V_ - dy, y0), y1)                          # строки, что сдвиг не заворачивает
            for c0, c1, s0 in ((0, k_, j), (k_, x1 - x0, 0)):
                for b0, b1, t0 in ((y0, m_, dy), (m_, y1, dy - V_)):
                    if c1 > c0 and b1 > b0:
                        np.multiply(h[b0:b1, x0 + c0:x0 + c1], h[b0 + t0:b1 + t0, s0:s0 + c1 - c0], out=dest[b0 - y0:b1 - y0, c0:c1])
        return self._count(band, nodes)

    def _count(self, band, nodes):
        w = _yadro(self.σ)
        r = len(w) // 2
        V_, SH_ = self.h.shape
        start_idx, step = self.start_idx, self.step
        n, m = len(range(start_idx, V_, step)), len(range(start_idx, SH_, step))
        if r >= min(V_, SH_):                                        # ядро шире картинки: отражение — не раз
            a = np.empty((V_, SH_))
            band(0, SH_, 0, V_, a)
            return ndimage.gaussian_filter(a, self.σ, mode='reflect')[start_idx::step, start_idx::step]
        nodes = np.ones((n, m), bool) if nodes is None else nodes
        rows = np.flatnonzero(nodes.any(1))
        pieces, i = [], 0                                          # строки сетки подряд, не больше `РЯДОВ`
        while i < len(rows):
            k = i + 1
            while k < len(rows) and rows[k] - rows[k - 1] == 1 and k - i < self.ROWS:
                k += 1
            pieces.append((int(rows[i]), int(rows[k - 1]) + 1))
            i = k
        where = [np.flatnonzero(nodes[i0:i1].any(0)) * step + start_idx for i0, i1 in pieces]
        out = np.zeros((n, SH_))
        buf, t_, o_ = (np.empty((k, self.BAND)) for k in (V_ + 2 * r, self.ROWS, self.ROWS))
        for x in range(0, SH_, self.BAND):
            x1 = min(x + self.BAND, SH_)
            p, ready = buf[:, :x1 - x], 0                        # строки `p` ниже `готово` посчитаны
            for (i0, i1), columns in zip(pieces, where):
                if not ((columns >= x - r) & (columns < x1 + r)).any():
                    continue                                      # ни один нужный узел этих столбцов не видит
                k = i1 - i0
                c = start_idx + r + i0 * step
                from2, until = c - r, c + (k - 1) * step + r + 1         # строки окна в `p`: картинка — с r-й
                y0, y1 = max(from2 - r, 0), min(until - r, V_)            # строки картинки; отражение берёт первые и последние r
                if until > r + V_:
                    y0 = min(y0, V_ - r)
                if from2 < r:
                    y1 = max(y1, r)
                y0 = max(y0, ready)
                if y1 > y0:
                    band(x, x1, y0, y1, p[r + y0:r + y1])
                    ready = y1
                if from2 < r:
                    p[:r] = p[r:2 * r][::-1]
                if until > r + V_:
                    p[r + V_:] = p[V_:r + V_][::-1]
                t, o = t_[:k, :x1 - x], o_[:k, :x1 - x]
                k_ = slice(c, c + (k - 1) * step + 1, step)
                np.multiply(p[k_], w[r], out=o)
                for j in range(r, 0, -1):
                    np.add(p[k_.start - j:k_.stop - j:step], p[k_.start + j:k_.stop + j:step], out=t)
                    t *= w[r - j]
                    o += t
                out[i0:i1, x:x1] = o
        return ndimage.correlate1d(out, w, 1, mode='reflect')[:, start_idx::step]


_ROOTS = np.sqrt(np.arange(40001.0))


def distances(until):
    """`ndimage.distance_transform_edt(~до)`: расстояние до ближнего px `до` — по столбцам, потом по строкам, целыми."""
    V_, SH_ = until.shape
    g = np.where(until, np.uint16(0), np.uint16(200))
    t_ = np.empty((V_, SH_), np.uint16)
    for y, from2 in [(y, y - 1) for y in range(1, V_)] + [(y, y + 1) for y in range(V_ - 2, -1, -1)]:
        np.minimum(g[y], np.add(g[from2], 1, out=t_[0]), out=g[y])
    g *= g
    d = g.copy()
    for dx in range(1, min(7, SH_)):
        np.minimum(d[:, :-dx], np.add(g[:, dx:], np.uint16(dx * dx), out=t_[:, dx:]), out=d[:, :-dx])
        np.minimum(d[:, dx:], np.add(g[:, :-dx], np.uint16(dx * dx), out=t_[:, dx:]), out=d[:, dx:])
    dx = min(7, SH_)
    pl, gp = d.ravel(), g.ravel()
    where = np.flatnonzero(pl > 36)                                 # дальние — немногие: списком
    v, x = pl[where].astype(np.int64), where % SH_
    while len(where):
        if dx >= 150:                                             # до `до` столбцов далеко: общим счётом
            return ndimage.distance_transform_edt(~until)
        for e, yes in ((-dx, x >= dx), (dx, x < SH_ - dx)):
            np.minimum(v, np.where(yes, gp[where + np.where(yes, e, 0)].astype(np.int64) + dx * dx, v), out=v)
        pl[where] = v
        dx += 1
        more = v > dx * dx
        where, v, x = where[more], v[more], x[more]
    return _ROOTS[d]


def close(until):
    """Расстояние до ближнего px `до`, но не больше 4: дальше — ровно 4 (px сетки до 4 — окном 9×9 целыми по байту)."""
    V_, SH_ = until.shape
    g = np.where(until, np.uint8(0), np.uint8(16))
    t_ = np.empty((V_, SH_), np.uint8)

    def wider(d, a, axis):
        """d = min(d, a, сдвинутое на k = 1…4 по оси, + k²)."""
        for k in range(1, min(5, a.shape[axis])):
            gave, bl = (slice(k, None), slice(None, -k))
            if axis == 0:
                t0 = np.add(a, np.uint8(k * k), out=t_)
                np.minimum(d[bl], t0[gave], out=d[bl])
                np.minimum(d[gave], t0[bl], out=d[gave])
            else:
                t0 = np.add(a, np.uint8(k * k), out=t_)
                np.minimum(d[:, bl], t0[:, gave], out=d[:, bl])
                np.minimum(d[:, gave], t0[:, bl], out=d[:, gave])
        return d
    g = wider(g.copy(), g, 0)
    d = wider(g.copy(), g, 1)
    return _ROOTS[:17][d]


def along_key(key):
    """`np.argsort(ключ, kind='stable')` целых ≥ 0: ключ и место — одним числом, числа сортируются быстрее мест."""
    n = len(key)
    if not n:
        return np.zeros(0, np.int64)
    b_ = int(n - 1).bit_length()
    if int(key.max()).bit_length() + b_ > 62:
        return np.argsort(key, kind='stable')
    z_ = (key.astype(np.int64) << b_) | np.arange(n)
    z_.sort()
    return z_ & ((1 << b_) - 1)


def po_klyuchu_i_chislu(key, v):
    """`np.lexsort((v, ключ))`: сперва по целому ключу, при равных — по числу, при равных — по месту."""
    n = len(key)
    if not n:
        return np.zeros(0, np.int64)
    b_, bk = int(n - 1).bit_length(), int(key.max()).bit_length()
    bch = min(62 - b_ - bk, 40)
    lo, hi = float(v.min()), float(v.max())
    if bch < 8 or not np.isfinite(hi - lo):
        return np.lexsort((v, key))
    m_ = (2.0 ** bch - 1) / (hi - lo) if hi > lo else 0.0
    grade = ((v - lo) * m_).astype(np.int64)                      # не убывает по v: порядок ступеней — порядок чисел
    z_ = (key.astype(np.int64) << (b_ + bch)) | (grade << b_) | np.arange(n)
    z_.sort()
    and_ = z_ & ((1 << b_) - 1)
    # внутри одной ступени числа могут стоять не по порядку: такие куски — точной сортировкой
    k_ = z_ >> b_
    one = k_[1:] == k_[:-1]
    vs = v[and_]
    if (one & (vs[1:] < vs[:-1])).any():
        n_ = np.r_[False, one] | np.r_[one, False]
        g_ = np.flatnonzero(n_)
        and_[g_] = and_[g_][np.lexsort((and_[g_], vs[g_], k_[g_]))]
    return and_


def unique(key, reverse=True):
    """`np.unique(ключ, return_inverse=True)` целых ≥ 0: (ключи, номер ключа у каждого)."""
    and_ = along_key(key)
    k_ = key[and_]
    fresh = np.r_[True, k_[1:] != k_[:-1]] if len(k_) else np.zeros(0, bool)
    ref = np.empty(len(k_), np.int64)
    ref[and_] = np.cumsum(fresh) - 1
    return k_[fresh], ref


def unique_count(key):
    """`np.unique(ключ, return_counts=True)`: сортировка самих чисел."""
    k_ = np.sort(key)
    if not len(k_):
        return k_, np.zeros(0, np.int64)
    g_ = np.flatnonzero(np.r_[True, k_[1:] != k_[:-1]])
    return k_[g_], np.diff(np.r_[g_, len(k_)])


def medians(v, marks, N):
    """`ndimage.median(v, метки, np.arange(N))`, когда у каждой метки есть px."""
    v, m_ = v.ravel(), marks.ravel()
    and_ = po_klyuchu_i_chislu(m_, v)
    n = np.bincount(m_, minlength=N)
    n_ = np.r_[0, np.cumsum(n)[:-1]]
    s = v[and_]
    lo, hi = n_ + (n - 1) // 2, n_ + n // 2
    return (s[lo] + s[hi]) / 2.0


# ---------------------------------------------------------------- хорды

def _sums(prof, n_, k_):
    """Средние строк `н`:`к` (по каналам): та же последовательная сумма, что у `.mean(0)`."""
    len_ = k_ - n_
    whose = np.repeat(np.arange(len(n_)), len_)
    where = np.repeat(n_ - np.r_[0, np.cumsum(len_)[:-1]], len_) + np.arange(len(whose))
    return np.stack([np.bincount(whose, c[where], len(n_)) for c in prof], 1) / len_[:, None]


def mixes(prof, line, e, k, n, MIX, MIX_L):
    """Края пятен одного замеса у всех линий разом. `проф` — каналы линий (по (строк·n)), края — (`строка`, `e`) по порядку.
    Из краёв линии по одному, начиная с самых близких, уходят те, по обе стороны которых средние участков ближе `ЗАМЕС`
    по цвету и `ЗАМЕС_L` по светлоте; последний край линии остаётся. Ответ — маска оставшихся."""
    all_total = len(e)
    live = np.ones(all_total, bool)
    if not all_total:
        return live
    first_idx = np.flatnonzero(np.r_[True, line[1:] != line[:-1]])
    count = np.diff(np.r_[first_idx, all_total])
    first_idx, count = first_idx[count > 1], count[count > 1]                    # у линии с одним краем сливать нечего
    if not len(first_idx):
        return live
    L_, M_ = len(first_idx), int(count.max())
    row_iter = line[first_idx]
    # участок j (0…счёт) — между краем j − 1 и краем j; край 0 и край счёт — концы линии
    where = np.arange(M_)[None] < count[:, None]
    gr = np.zeros((L_, M_ + 2), np.int64)
    gr[:, 1:-1][where] = e[np.repeat(first_idx, count) + (np.arange(int(count.sum())) - np.repeat(np.r_[0, np.cumsum(count)[:-1]], count))]
    gr[np.arange(L_), count + 1] = n - 1
    avg = np.zeros((L_, M_ + 1, 3))

    def mean(l_, a, b):
        """Средние участков линий `л` от края a до края b (px): у длинных — без полей `k`."""
        len_ = b - a > 2 * k + 2
        n_ = np.where(len_, a + k, (a + b) // 2)
        kn = np.where(len_, b - k + 1, (a + b) // 2 + 1)
        b_ = row_iter[l_] * n
        return _sums(prof, b_ + n_, b_ + kn)

    account = np.arange(M_ + 1)[None] <= count[:, None]
    l_, j = np.nonzero(account)
    avg[l_, j] = mean(l_, gr[l_, j], gr[l_, j + 1])
    price = np.full((L_, M_), np.inf)

    def value(l_, i, a, b):
        """Цена краёв i (0…) линий `л` между участками a и b: сумма долей порогов, у разных замесов — бесконечность."""
        d = avg[l_, a] - avg[l_, b]
        ab = np.array(list(map(math.hypot, d[:, 1].tolist(), d[:, 2].tolist())))
        dl = np.abs(d[:, 0])
        price[l_, i] = np.where((ab < MIX) & (dl < MIX_L), ab / MIX + dl / MIX_L, np.inf)

    l_, i = np.nonzero(where)
    value(l_, i, i, i + 1)
    # участок назван своим левым краем; соседи края — цепочкой
    back_idx = np.tile(np.arange(-1, M_ - 1), (L_, 1))                 # живой край перед краем i (−1 — начало линии)
    forward = np.tile(np.arange(1, M_ + 1), (L_, 1))                 # живой край за ним (счёт — конец)
    remaining = count.copy()
    go = np.arange(L_)
    while len(go):
        i = price[go].argmin(1)
        yes = np.isfinite(price[go, i])
        go, i = go[yes], i[yes]
        if not len(go):
            break
        l_ = go
        price[l_, i] = np.inf
        pr, sl = back_idx[l_, i], forward[l_, i]
        live[first_idx[l_] + i] = False
        q = pr >= 0
        forward[l_[q], pr[q]] = sl[q]
        q2 = sl < count[l_]
        back_idx[l_[q2], sl[q2]] = pr[q2]
        remaining[l_] -= 1
        # участок слева от края i (его номер — пр + 1) забрал участок справа (номер i + 1)
        l0 = l_
        avg[l0, pr + 1] = mean(l0, gr[l0, pr + 1], gr[l0, sl + 1])
        if q.any():
            value(l_[q], pr[q], _left(back_idx, l_[q], pr[q]), pr[q] + 1)
        if q2.any():
            value(l_[q2], sl[q2], pr[q2] + 1, sl[q2] + 1)
        go = go[remaining[go] > 1]
    return live


def _left(back_idx, l_, i):
    """Номер участка слева от края i: он назван живым краем перед ним."""
    return back_idx[l_, i] + 1
