"""Мн-1, Мн-1б: разбор картинки живописи на мазки-кандидаты — области одной краски с осью, длиной, шириной и видом.

Наследник `архив/анализатор/разбор.py` (шаг 1), переписанный под образец любого масштаба: чисел под один образец нет.
Миллиметров разбор не знает: одна картинка, заданная как 655 и как 250 мм, даёт те же области. Копирования мазков и
подбора здесь нет — только меры.

Один проход (`_проход`) — разбор картинки на области одной краски; все его размеры — в долях `КИСТЬ` рабочих px:

1. Бассейны: водораздел силы перепада цвета от местных минимумов — мелкие куски, границы на перепадах краски.
2. Слияние: два соседа сливаются, пока разница красок по обе стороны стыка, средняя по всей его длине,
   меньше порога места: большее из `ТОН_МИН` (сколько глаз видит и чего не даёт сжатие), `ТОН_ДОЛЯ` местного размаха и
   `ЗЕРНО` σ зерна снимка. Узкое (меньше `УЗКОЕ` кисти) и мелкое, если оно близко к соседу, доливается к нему.
3. Вид: ход — по длинной оси области; сечения поперёк неё; `полоса` — сечения сплошные и ширина держится.

Своего масштаба у прохода нет: мазок у него всегда 4–6 рабочих px, на любой картинке и в любом уменьшении (Мн-1б,
`проверка/ЗАПИСКА_Мн-1б_середина.md`). Поэтому мазки берёт `разобрать` — по лестнице уменьшений: с каждого уровня
только полосы заметно шире этого пола. Порядок слоёв по картинке не восстановить; мазки внахлёст одной краски —
одна область; пряди растрёпанной кисти, разделённые грунтом, собирает `_пряди`."""
import math

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import quick

BRUSH = 6.0               # px рабочей картинки на ширину кисти
LAB = np.array([100.0, 400.0, 400.0])   # OKLab -> единицы разбора: L 0–100 и оттенок с тем же весом, что в архиве
SMOOTH = 0.8            # px: гасит зерно и блоки сжатия
TONE_MIN = 5.0             # единицы разбора: ступень краски, видная глазу; шум и блоки сжатия — 1–3
TONE_SHARE = 0.6            # доля местного размаха краски (σ в окне `ОКНО_РАЗМАХА` кистей): меньше — борозды, не край
WINDOW_SPAN = 3.0
GRAIN, STEP_GRAIN = 2.0, 8.0   # порог — не меньше стольких σ зерна снимка (замер — ровное с зерном: мазков нет) · ступень L
NARROW = 0.35              # кисти: уже — борозда или кромка, доливается к соседу
SMALL_AREA = 0.6              # площади кисти²: мельче — клочок
THIN = 0.65             # кисти: уже и с краской между двумя соседями — переход (размытая кромка), не мазок
FIELD = 4.0                # кистей: шире — поле, а не мазок
STRETCH = 2.5            # длина к ширине
TIGHT = 0.62             # доля заполнения сечений: меньше — не одна полоса
FOLD = 2.0                # изогнутая полоса: длина по площади не больше стольких хорд — иначе сложена вдвое или сеть
SPREAD = 3.2             # p90/p10 ширины сечений: больше — не одна полоса
STEPS = tuple(round(0.05 * i, 2) for i in range(1, 21))   # доли порога: слияние идёт от ближних красок к дальним
LIMIT_PX = 3.0           # px снимка: признак уже не различается (пиксель, резкость съёмки, сжатие)
BAND = (8.0, 13.0)      # рабочих px: с уровня лестницы берутся полосы такой ширины (1,3–2,2 `КИСТЬ`) — выше пола разбора
                          # (4–6 px); соседние уровни (шаг √2) перекрываются
WINDOW_LADDER = 5.0       # кистей: окно местного размаха на уровне лестницы — шире полосы, чтобы клочки внутри мазка слились
HOLES = 0.5                # чужого внутри полосы больше такой доли её площади — сеть, а не полоса
INSIDE = 0.5              # доля площади полосы на уже принятом мазке: больше — она его часть
DIVIDES = 0.5               # части одного уровня закрывают такую долю принятого — оно было группой мазков, а не мазком
THEN_SAME = 0.5               # пересечение к объединению: область следующего уровня — то же целое, что принято уровнем грубее
GAP = 1.0 / 3.0       # доля ширины целого: часть у́же и вдоль него — борозда или просвет грунта, а не мазок поверх
ALONG = 20.0              # градусов: направление части — вдоль целого
STROKE_T = 4.0 / 3.0           # ширин обычного мазка картинки: пряди вместе не шире — один ход; шире — соседние мазки (штриховка)
BUDGET = 350000           # рабочих px на уровень: больше (и больше самого снимка) — уровень считается по плиткам
SIDE_MIN = 60.0        # рабочих px: короткая сторона самого грубого уровня
LITTLE_STROKES = 12          # целых мазков меньше — размеры не называются
TEXTURE = 0.25            # L 0–100: медианное отклонение светлоты ровнее — не мазок


def v_edinicy(rgb):
    return quick.oklab(rgb) * LAB


def _gaussian(a, σ):
    return ndimage.gaussian_filter(a, (σ, σ, 0) if a.ndim == 3 else σ, mode='reflect') if σ > 0 else a


def _force(lab, σ):
    E = 0.0
    for k in range(3):
        E = E + ndimage.gaussian_filter(lab[k], σ, order=(1, 0)) ** 2 + ndimage.gaussian_filter(lab[k], σ, order=(0, 1)) ** 2
    return np.sqrt(E)


def _grain(lab0, little=-1.0):
    """Зерно снимка в каждом пикселе, единицы разбора: σ остатка лапласиана (Иммеркер) в окнах 9 px, по ступеням светлоты
    (у OKLab зерно тёмного крупнее) — 20-й процентиль окон ступени: самые ровные места, фактура краски в него не входит.
    Везде не больше `мало` — 0.0: порогу места оно безразлично."""
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64) / 6.0
    eh = 0.0
    for k in range(3):
        eh = eh + ndimage.convolve(lab0[k], kernel, mode='reflect') ** 2
    σ = np.sqrt(np.maximum(ndimage.uniform_filter(eh, 9, mode='reflect'), 0.0))
    st = np.clip(np.floor(lab0[0] / STEP_GRAIN), 0, 11).astype(np.int64)
    # 20-й процентиль ступени не больше `мало`, если таких окон хватает на оба числа, между которыми он стоит
    enough = lambda n, k: k >= (0.2 * (n - 1)).astype(np.int64) + 2
    n_st = np.bincount(st.ravel(), minlength=12)
    k_st = np.bincount(st.ravel()[(σ <= little).ravel()], minlength=12)
    if (enough(n_st, k_st) | (n_st < 400)).all() and enough(np.array([σ.size]), np.array([k_st.sum()]))[0]:
        return 0.0
    common = float(np.percentile(σ, 20))
    flat, by = σ.ravel(), np.argsort(st.ravel().astype(np.uint8), kind='stable')
    commons, i0 = np.full(12, common), 0
    for j, n in enumerate(n_st):
        if n >= 400:
            commons[j] = np.percentile(flat[by[i0:i0 + n]], 20)
        i0 += n
    map_ = commons[st]
    return _gaussian(map_, 3.0)


def _span(lab, σ, q=3):
    """Местный размах краски (σ в окне `σ` px). Окно в разы шире пикселя, поэтому размытия считаются на клетках q×q px и
    возвращаются к пикселям по прямой: то же с точностью до сотых долей, в q² раз дешевле."""
    from PIL import Image
    V_, SH_ = lab.shape[1:]
    p_ = np.pad(lab, ((0, 0), (0, -V_ % q), (0, -SH_ % q)), mode='edge')
    h, w = p_.shape[1] // q, p_.shape[2] // q
    cells = lambda a: a.reshape(h, q, w, q).mean((1, 3))
    back_idx = lambda a: np.asarray(Image.fromarray(a.astype(np.float32)).resize((w * q, h * q), Image.BILINEAR), np.float64)
    d2 = 0.0
    for j in range(len(p_)):
        d2 = d2 + (p_[j] - back_idx(_gaussian(cells(p_[j]), σ / q))) ** 2
    return np.sqrt(np.maximum(back_idx(_gaussian(cells(d2), σ / q)), 0.0))[:V_, :SH_]


def _in_a_row(m_, N):
    """Номера 0…N-1 с пропусками — подряд, порядок тот же."""
    exists = np.zeros(N, np.int64)
    exists[m_] = 1
    return (np.cumsum(exists) - 1)[m_]


def _basins(E):
    """Водораздел силы перепада: каждый пиксель стекает к нижнему из 8 соседей (при равенстве — к первому) до местного
    минимума; кусок — все пиксели одного минимума, граница — на гребне перепада."""
    V_, SH_ = E.shape
    P_ = np.pad(E, 1, constant_values=np.inf)
    better, neighbour_idx = E.copy(), np.zeros((V_, SH_), np.uint8)
    NEIGHBOURS = ((-1, 0), (0, -1), (0, 1), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1))
    for j, (dy, dx) in enumerate(NEIGHBOURS):
        v = P_[1 + dy:1 + dy + V_, 1 + dx:1 + dx + SH_]
        np.copyto(neighbour_idx, j + 1, where=v < better)
        np.minimum(better, v, out=better)
    neighbour_idx = neighbour_idx.ravel()
    dest = np.arange(V_ * SH_) + np.array([0] + [dy * SH_ + dx for dy, dx in NEIGHBOURS])[neighbour_idx]
    while True:
        further = dest[dest]
        if (further == dest).all():
            break
        dest = further
    return _in_a_row(dest, V_ * SH_).reshape(V_, SH_)


def _pairs(marks):
    """Соседние по стороне пиксели разных кусков: (номер a, номер b) и плоские адреса обоих."""
    V_, SH_ = marks.shape
    p_, flat = [], marks.ravel()
    for r_, step in ((marks[:, :-1] != marks[:, 1:], 1), (marks[:-1] != marks[1:], SH_)):
        i = np.flatnonzero(r_)
        if step == 1:                                              # строка короче на px: номер px — с учётом строк
            i = i + i // (SH_ - 1)
        p_.append((flat[i], flat[i + step], i, i + step))
    return tuple(np.concatenate(x) for x in zip(*p_))


def _sum(key, n, v):
    return np.stack([np.bincount(key, v[:, k], n) for k in range(v.shape[1])], 1)


def _merge(marks, lab, threshold_map, weight):
    """Слияние кругами, от ближних красок к дальним (`СТУПЕНИ` порога): каждый кусок сливается с соседом наименьшей
    разницы красок у стыка, пока она меньше порога. Стык копит суммы красок обеих сторон по своим пикселям (краска
    стороны — средняя её первичного куска), поэтому разница — по всей длине стыка. Ответ — метки 0…N-1."""
    N = int(marks.max()) + 1
    flat = marks.ravel()
    w = np.maximum(np.bincount(flat, weight.ravel(), N), 1e-9)
    paint = np.stack([np.bincount(flat, (lab[k] * weight).ravel(), N) for k in range(3)], 1) / w[:, None]
    a, b, ia, ib = _pairs(marks)
    porog_p = 0.5 * (threshold_map.ravel()[ia] + threshold_map.ravel()[ib])
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    d = paint[lo] - paint[hi]
    key, ref = quick.unique(lo * np.int64(N) + hi)
    n = np.bincount(ref).astype(np.float64)
    with_ = np.concatenate([_sum(ref, len(key), d), np.bincount(ref, porog_p)[:, None], n[:, None]], 1)
    lo, hi = key // N, key % N
    fresh, first_idx = np.arange(N), np.zeros(N, np.int64)             # глава куска; его лучший стык
    best, touched = np.zeros(N), np.zeros(N, bool)
    grade = 0
    # кусок зовётся наименьшим номером своих первичных: порядок номеров и ключей — как у плотных. Пересчитываются только
    # стыки слитых кусков; сумма стыков — в порядке прежних ключей
    rel = np.sqrt((with_[:, :3] ** 2).sum(1)) / np.maximum(with_[:, 3], 1e-12)          # разница в долях порога
    while len(lo) and grade < len(STEPS):
        e_ = np.flatnonzero(rel < STEPS[grade])
        if not len(e_):
            grade += 1
            continue
        # лучший сосед куска: наименьшая разница; при равенстве — первый по номеру стыка. Цепочки лучших — одним куском
        e_ = e_[np.argsort(key[e_])]
        st = np.concatenate([e_, e_])
        who = np.concatenate([hi[e_], lo[e_]])                      # стыки, где кусок второй, — ключом раньше
        resp_ = rel[st]
        best[who] = np.inf
        np.minimum.at(best, who, resp_)
        yes = np.flatnonzero(resp_ == best[who])[::-1]
        first_idx[who[yes]] = st[yes]                                  # в обратном порядке: остаётся первый
        st = first_idx[who]
        a, b = lo[st], hi[st]
        while True:                                               # глава цепочки — её наименьший номер
            ra, rb = fresh[a], fresh[b]
            l2 = ra < rb
            l3 = rb < ra
            if not (l2.any() or l3.any()):
                break
            np.minimum.at(fresh, rb[l2], ra[l2])
            np.minimum.at(fresh, ra[l3], rb[l3])
            h_ = np.concatenate([a, b])
            while True:
                g_ = fresh[fresh[h_]]
                if (g_ == fresh[h_]).all():
                    break
                fresh[h_] = g_
        nodes = np.concatenate([a, b])
        touched[nodes] = True
        i = np.flatnonzero(touched[lo] | touched[hi])
        touched[nodes] = False
        i = i[np.argsort(key[i])]
        l2, h2 = fresh[lo[i]], fresh[hi[i]]
        live = l2 != h2
        l2, h2, sp = l2[live], h2[live], with_[i[live]]
        per = l2 > h2
        sp[per, :3] *= -1.0
        l2, h2 = np.minimum(l2, h2), np.maximum(l2, h2)
        kl, ref = quick.unique(l2 * np.int64(N) + h2)
        sp = _sum(ref, len(kl), sp)
        j, excess = i[:len(kl)], i[len(kl):]                      # места новых стыков — места прежних
        key[j], lo[j], hi[j], with_[j] = kl, kl // N, kl % N, sp
        rel[j] = np.sqrt((sp[:, :3] ** 2).sum(1)) / np.maximum(sp[:, 3], 1e-12)
        rel[excess] = np.inf
        lo[excess] = hi[excess] = 0                               # пустое место: кусок 0 с собой
        zh_ = lo != hi
        if 4 * np.count_nonzero(zh_) < 3 * len(lo):
            key, lo, hi, with_, rel = key[zh_], lo[zh_], hi[zh_], with_[zh_], rel[zh_]
    while True:
        further = fresh[fresh]
        if (further == fresh).all():
            break
        fresh = further
    return _in_a_row(fresh[flat], N).reshape(marks.shape)


def _rim(marks):
    edge = np.zeros(marks.shape, bool)
    r_ = marks[:, 1:] != marks[:, :-1]
    edge[:, 1:] |= r_
    edge[:, :-1] |= r_
    r_ = marks[1:] != marks[:-1]
    edge[1:] |= r_
    edge[:-1] |= r_
    return edge


def _thickness(marks, N, until=None):
    """Ширина области по расстоянию до её края: у полосы ширины w среднее расстояние ≈ (w + 2) / 4, px. `до` — нужна точно
    только у областей у́же стольких px: у остальных — не меньше `до`."""
    edge, m_ = _rim(marks), marks.ravel()
    n = np.maximum(np.bincount(m_, minlength=N), 1)
    dt = (quick.distances(edge) if until is None else quick.close(edge)) + 1.0
    thick = 4.0 * np.bincount(m_, dt.ravel(), N) / n - 2.0
    if until is not None and (thick[m_[dt.ravel() == 5.0]] < until).any():   # узкая по усечённому расстоянию, а есть и дальние px
        return _thickness(marks, N)
    return thick, n


def _between(a, b, paint, nor, N):
    """Какие куски a — переход: краска лежит на отрезке между красками двух его соседей b (в сторону — меньше порога
    места), а соседи разные. Так выходит размытая кромка двух масс снимка и тонкий край мазка."""
    yes = np.zeros(N, bool)
    if not len(a):
        return yes
    p_ = quick.along_key(a * np.int64(N) + b)
    a, b = a[p_], b[p_]
    start_idx = np.flatnonzero(np.r_[True, a[1:] != a[:-1]])
    how_much = np.diff(np.r_[start_idx, len(a)])
    j = np.repeat(np.arange(len(a)), np.repeat(how_much, how_much))   # пары соседей одного куска: j и q
    pr = how_much * how_much
    q = np.arange(len(j)) - np.repeat(np.r_[0, np.cumsum(pr)[:-1]], pr)
    q = np.repeat(start_idx, pr) + q % np.repeat(how_much, pr)
    i, kj = a[j], paint[b[j]]
    d = (paint[i] - kj).T                                       # от соседа j к куску
    g = (paint[b[q]] - kj).T                                    # от соседа j к соседу q
    sk = lambda u, v: u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
    gg = sk(g, g)
    t = sk(d, g) / np.maximum(gg, 1e-9)
    r = d - t * g
    past = np.sqrt(sk(r, r))
    yes[i[(t > 0.05) & (t < 0.95) & (past < nor[i]) & (gg > nor[i] ** 2)]] = True
    return yes


def _top_up(marks, lab, threshold_map, brush):
    """Узкое и мелкое — к соседу, ближнему по краске среди тех, с кем у него стык не короче 0,3 самого длинного; узкое,
    контрастное к соседу на 2 порога и больше, — свой мазок (белый удар, тонкая черта)."""
    seams = None                                                  # длины стыков и суммы красок меняются только у слитых
    channels = [c.ravel() for c in lab] + [threshold_map.ravel()]
    for _ in range(6):
        N = int(marks.max()) + 1
        thick, n = _thickness(marks, N, max(THIN * brush, NARROW * brush, 4.0))
        finely = n < max(SMALL_AREA * brush * brush, 12.0)
        thin_factor = thick < max(THIN * brush, 4.0)
        narrow_any = (thick < max(NARROW * brush, 2.0)) | finely | thin_factor
        if not narrow_any.any():
            break
        flat = marks.ravel()
        if seams is None:
            sums = [np.bincount(flat, v, N) for v in channels]
            a, b, _, _ = _pairs(marks)
            seams = quick.unique_count(np.minimum(a, b) * np.int64(N) + np.maximum(a, b))
            a, b, len_ = seams[0] // N, seams[0] % N, seams[1]
        paint = np.stack(sums[:3], 1) / n[:, None]
        nor = sums[3] / n
        a, b, len_ = np.concatenate([a, b]), np.concatenate([b, a]), np.concatenate([len_, len_])
        p_ = quick.along_key(a * np.int64(N) + b)
        all_items = a, b, len_ = a[p_], b[p_], len_[p_]
        long = np.zeros(N)
        np.maximum.at(long, a, len_)
        fit = narrow_any[a] & (len_ >= 0.3 * long[a])
        a, b = a[fit], b[fit]
        decides = (thin_factor & ~finely)[a]
        between3 = _between(a[decides], b[decides], paint, nor, N)
        dE = np.sqrt(((paint[a] - paint[b]) ** 2).sum(1))
        p_ = np.lexsort((b, dE, a))
        a, b, dE = a[p_], b[p_], dE[p_]
        first_idx = np.r_[True, a[1:] != a[:-1]] if len(a) else np.zeros(0, bool)
        a, b, dE = a[first_idx], b[first_idx], dE[first_idx]
        pour = finely[a] | ((thick[a] < max(NARROW * brush, 2.0)) & (dE < 2.0 * nor[a])) | between3[a]
        a, b = a[pour], b[pour]
        # в круг — только к соседу, который сам не льётся (или льётся позже): цепочек и петель нет
        busy = np.zeros(N, bool)
        fresh = np.arange(N)
        for i in np.argsort(n[a], kind='stable'):
            x, y = a[i], b[i]
            if not busy[x] and fresh[y] == y:
                fresh[x] = y
                busy[y] = True
        if (fresh == np.arange(N)).all():
            break
        dest = _in_a_row(fresh, N)                                    # нов[нов] == нов: номера живых — подряд
        merged = np.zeros(int(dest.max()) + 1, bool)
        merged[dest[fresh != np.arange(N)]] = True
        marks = dest[marks]
        flat = marks.ravel()
        i = np.flatnonzero(merged[flat])
        previous, sums = sums, []
        for v, was in zip(channels, previous):
            with_ = np.bincount(flat[i], v[i], len(merged))
            with_[dest] = np.where(merged[dest], with_[dest], was)
            sums.append(with_)
        a, b, len_ = (dest[all_items[0]], dest[all_items[1]], all_items[2])
        yes = a < b
        key, ref = quick.unique(a[yes] * np.int64(len(merged)) + b[yes])
        a, b, len_ = key // len(merged), key % len(merged), np.bincount(ref, len_[yes], len(key)).astype(np.int64)
    return marks


def _even(marks, L, whom):
    """У каких областей из `кого` медианное отклонение светлоты меньше `ФАКТУРА`."""
    num = np.cumsum(whom) - 1
    i = np.flatnonzero(whom[marks])
    response = np.zeros(len(whom), bool)
    if len(i):
        m_, v = num[marks[i]], L[i]
        n = int(num[-1]) + 1
        response[whom] = quick.medians(np.abs(v - quick.medians(v, m_, n)[m_]), m_, n) < TEXTURE
    return response


def _regions(marks, L_wet, brush, bands=None):
    """Свойства областей массивом: длина, ширина, ось, вид — по моментам и сечениям поперёк длинной оси. `полосы` —
    ширины (от, до) px: у областей заведомо у́же — только 'at_edge' (лестница их не берёт), 'ровное' ищется среди полос такой
    ширины. Ответ — (области, (номера областей, px) посчитанного)."""
    V_, SH_ = marks.shape
    all_total = N = int(marks.max()) + 1
    m_ = marks.ravel()
    here, take_slice = slice(None), None
    if bands is None:
        thick, _ = _thickness(marks, N)
    else:                                                         # ширина — не больше 1,35 толщины или она сама
        edge = _rim(marks)
        dt = quick.close(edge).ravel() + 1.0                     # дальше 4 px — «не меньше»
        thick = 4.0 * np.bincount(m_, dt, N) / np.maximum(np.bincount(m_, minlength=N), 1) - 2.0
        far = np.zeros(N, bool)
        far[m_[dt == 5.0]] = True
        take_slice = np.flatnonzero((1.35 * thick >= 0.999 * bands[0]) | far)
        num = np.full(N, -1)
        num[take_slice] = np.arange(len(take_slice))
        m_ = num[m_]
        here = np.flatnonzero(m_ >= 0)
        m_, thick, N = m_[here], thick[take_slice], len(take_slice)
    n = np.bincount(m_, minlength=N).astype(np.float64)
    ys, xs = np.divmod(np.arange(V_ * SH_)[here], SH_)
    xs, ys = xs.astype(np.float64), ys.astype(np.float64)
    cx, cy = np.bincount(m_, xs, N) / n, np.bincount(m_, ys, N) / n
    dx, dy = xs - cx[m_], ys - cy[m_]
    xx, xy, yy = (np.bincount(m_, v, N) / n for v in (dx * dx, dx * dy, dy * dy))
    angle = 0.5 * np.arctan2(2 * xy, xx - yy)
    c, s = np.cos(angle), np.sin(angle)
    along = dx * c[m_] + dy * s[m_]
    pop = -dx * s[m_] + dy * c[m_]
    # сечения шагом 2 px вдоль оси
    num = np.floor(along / 2.0).astype(np.int64)
    nom0 = np.full(N, np.iinfo(np.int64).max)
    np.minimum.at(nom0, m_, num)
    nom1 = np.full(N, np.iinfo(np.int64).min)
    np.maximum.at(nom1, m_, num)
    count = nom1 - nom0 + 1
    start_idx = np.r_[0, np.cumsum(count)]
    k = start_idx[m_] + (num - nom0[m_])
    K = int(start_idx[-1])
    v_sech = np.bincount(k, minlength=K)
    lo, hi = np.full(K, np.inf), np.full(K, -np.inf)
    np.minimum.at(lo, k, pop)
    np.maximum.at(hi, k, pop)
    owner_idx = np.repeat(np.arange(N), count)
    exists = v_sech >= 2
    shir_s = np.where(exists, hi - lo + 1.0, 0.0)
    dense = np.where(exists, v_sech / 2.0 / np.maximum(shir_s, 1.0), 0.0)
    width, spread, filled = np.ones(N), np.ones(N), np.ones(N)
    nor = np.lexsort((shir_s, owner_idx))
    nor = nor[exists[nor]]
    chn = np.bincount(owner_idx[nor], minlength=N)
    nn = np.r_[0, np.cumsum(chn)]
    for j, name in ((0.5, 0), (0.9, 1), (0.1, 2)):
        i = nn[:-1] + np.minimum((chn * j).astype(np.int64), np.maximum(chn - 1, 0))
        v = np.where(chn > 0, shir_s[nor][np.minimum(i, max(len(nor) - 1, 0))], 1.0)
        if name == 0:
            width = v
        elif name == 1:
            p90 = v
        else:
            p10 = v
    spread = p90 / np.maximum(p10, 1.0)
    filled = np.bincount(owner_idx[exists], dense[exists], N) / np.maximum(np.bincount(owner_idx[exists], minlength=N), 1)
    length = count * 2.0 - 1.0
    if bands is not None:                                        # толщина точно — у кого она решает
        exactly = far[take_slice] & ~((width > bands[1]) & (thick > bands[1] + 0.001))
        if exactly.any():
            owner_mask = np.zeros(all_total, bool)
            owner_mask[take_slice[exactly]] = True
            dt = quick.distances(edge | ~owner_mask[marks]) + 1.0
            thick = np.where(exactly, 4.0 * np.bincount(m_, dt.ravel()[here], N) / np.maximum(n, 1) - 2.0, thick)
    # изогнутая полоса: сечения прямой оси берут прогиб за ширину — ширина по расстоянию до края, длина по площади
    # дуга пересекает каждое сечение один раз: её длина по площади — не больше `СГИБ` хорд (полуокружность — 1,6; шпилька
    # и сеть — от двух: сечение идёт через них дважды и больше)
    along_areas = n / np.maximum(thick, 1.0)
    arc = (filled < 0.8) & (along_areas > 1.15 * length) & (along_areas <= FOLD * length)
    width = np.where(arc, thick, np.minimum(width, np.maximum(1.35 * thick, 1.0)))
    length = np.where(arc, n / np.maximum(thick, 1.0), length)
    rel = length / np.maximum(width, 1.0)
    # одна полоса: сечения сплошные и ширина держится; у дуги — площадь ≈ длина × толщина по построению
    band = np.where(arc, thick > 0.5 * (n / np.maximum(length, 1)), (filled >= TIGHT) & (spread <= SPREAD))
    whom = np.ones(N, bool) if bands is None else band & (width >= bands[0]) & (width < bands[1])
    even_const = _even(m_, L_wet.ravel()[here], whom)
    kind = np.full(N, 'strike', dtype=object)
    kind[rel >= STRETCH] = 'stretch'
    kind[~band] = 'blot'
    kind[~band & (rel >= STRETCH)] = 'field'
    kind[(width > FIELD * brush) | (n > 3.0 * FIELD * FIELD * brush * brush)] = 'field'
    kind[even_const] = 'even'
    kind[((kind == 'stretch') | (kind == 'strike')) & (np.minimum(width, thick) < LIMIT_PX)] = 'мельче предела'
    u_kraya = np.zeros(all_total, bool)
    for cut in (marks[0], marks[-1], marks[:, 0], marks[:, -1]):
        u_kraya[cut] = True
    resp_ = {'kind': kind, 'area': n, 'x': cx, 'y': cy, 'angle': np.degrees(angle) % 180.0, 'length': length, 'width': width,
         'thickness': thick, 'band': band, 'fill': filled, 'spread': spread}
    t_ = m_, here
    if take_slice is not None:
        for and_, v in resp_.items():
            resp_[and_] = np.full(all_total, 'finer' if and_ == 'kind' else 0, v.dtype)
            resp_[and_][take_slice] = v
        t_ = take_slice[m_], here
    resp_['at_edge'] = u_kraya
    return resp_, t_


def _pass(rgb, brush, window=WINDOW_SPAN, bands=None):
    """Один разбор рабочей картинки с кистью `кисть` px: (метки, области). `окно` — окно местного размаха, кистей."""
    lab0 = np.ascontiguousarray(np.moveaxis(v_edinicy(rgb), -1, 0))   # каналы — подряд
    lab = np.stack([_gaussian(c, max(SMOOTH, 0.11 * brush)) for c in lab0])
    span = _span(lab, window * brush / 2.0)
    threshold = np.maximum(np.maximum(TONE_MIN, TONE_SHARE * span), GRAIN * _grain(lab0, TONE_MIN / GRAIN * (1 - 1e-9)))
    E = _force(lab, max(0.7, 0.08 * brush))
    marks = _basins(E)
    weight = 1.0 / (1.0 + (E / np.maximum(0.25 * threshold, 1e-6)) ** 2)
    marks = _merge(marks, lab, threshold, weight)
    marks = _top_up(marks, lab, threshold, brush)
    marks = _merge(marks, lab, threshold, weight)
    # пиксель у стыка — к той стороне, чья краска ближе, после слияния делает водораздел: стык уже на гребне перепада
    resp_, (m_, here) = _regions(marks, lab0[0], brush, bands)
    n = np.maximum(resp_['area'], 1.0)
    resp_['paint'] = np.stack([np.bincount(m_, lab[j].ravel()[here], len(n)) for j in range(3)], 1) / n[:, None]
    resp_['threshold'] = np.bincount(m_, threshold.ravel()[here], len(n)) / n
    return marks, resp_, threshold


def stroke(kind):
    return (kind == 'stretch') | (kind == 'strike')


# ---------------------------------------------------------------- лестница уменьшений

def _to_level(a, k):
    """Картинка уровня k: в k раз мельче снимка (k < 1 — крупнее)."""
    from PIL import Image
    if abs(k - 1.0) < 1e-9:
        return a
    return np.asarray(Image.fromarray(a).resize((max(8, int(round(a.shape[1] / k))), max(8, int(round(a.shape[0] / k)))),
                                                Image.LANCZOS))


def _levels(V_, SH_, limit_px):
    """Лестница уменьшений от грубого к мелкому, шаг √2. Самый мелкий — тот, где нижний край полосы ширин равен пределу
    снимка; самый грубый — где короткая сторона ещё `СТОРОНА_МИН` рабочих px."""
    k0 = limit_px / BAND[0]
    n = int(math.floor(2.0 * math.log2(max(min(V_, SH_) / SIDE_MIN / k0, 1.0))))
    return [k0 * 2.0 ** (i / 2.0) for i in range(n, -1, -1)]


def _with_holes(marks, who):
    """У каких областей из `кто` внутри чужого больше `ДЫРЫ` своей площади: это сеть (грунт между ходами, фон вокруг
    мазков), а не полоса, какой бы ровной ни вышла её ширина."""
    yes = np.zeros(len(who), bool)
    cuts = ndimage.find_objects(marks + 1)
    for i in np.flatnonzero(who):
        if cuts[i] is None:
            continue
        m = marks[cuts[i]] == i
        own_sum = int(m.sum())
        if m.size - own_sum <= HOLES * own_sum:                          # чужого во всей рамке меньше
            continue
        s_kraskoi = m.any(1)                                      # и внутри строк, от края до края
        between = m.shape[1] - m[:, ::-1].argmax(1) - m.argmax(1)
        if int(between[s_kraskoi].sum()) - own_sum <= HOLES * own_sum:
            continue
        yes[i] = int(ndimage.binary_fill_holes(m).sum()) - own_sum > HOLES * own_sum
    return yes


def _windows(V_, SH_, k):
    """Окна снимка, по которым считается уровень k: весь снимок, пока рабочая картинка уровня не больше `БЮДЖЕТ` px (и
    самого снимка); иначе — 9 плиток сеткой 3×3, подобных снимку, с теми же центрами на всех уровнях (плитка мелкого
    уровня лежит в плитке грубого). Ответ — [(y0, y1, x0, x1)]."""
    share = max(BUDGET, float(V_ * SH_)) * k * k / float(V_ * SH_)
    if share >= 0.98:
        return [(0, V_, 0, SH_)]
    f = math.sqrt(share) / 3.0
    h, w = max(int(round(V_ * f)), 8), max(int(round(SH_ * f)), 8)
    return [(y, y + h, x, x + w) for y in (int(round(V_ * t - h / 2.0)) for t in (1 / 6, 1 / 2, 5 / 6))
            for x in (int(round(SH_ * t - w / 2.0)) for t in (1 / 6, 1 / 2, 5 / 6))]


def normal_width(resp_):
    """Ширина обычного мазка картинки и какие полосы — мазки, а какие поля: (ширина, маска мазков). Поле — полоса шире
    `ПОЛЕ` ширин мазка этой же картинки (масса снимка, слившаяся на грубом уровне: стена, небо). Ширина мазка — медиана по
    площади ширины самих мазков: ищется сверху, от медианы всех полос, пока не сойдётся (полосы шире `ПОЛЕ` медиан
    уходят в поля, медиана оставшихся — снова). Обрезанное краем ширины не знает."""
    sh_, w = resp_['width'], resp_['weight'] * resp_['area'] * ~resp_['at_edge']
    owns, W = w > 0, np.inf
    for _ in range(64):
        if not owns.any():
            break
        i = np.argsort(sh_[owns], kind='stable')
        c = np.cumsum(w[owns][i])
        W = float(sh_[owns][i][min(int(np.searchsorted(c, 0.5 * c[-1])), len(i) - 1)])
        further = owns & (sh_ <= FIELD * W)
        if further.sum() == owns.sum():
            break
        owns = further
    return W, owns | ((w <= 0) & (sh_ <= FIELD * W))


def _strands(resp_):
    """Ход растрёпанной кисти — несколько полос одной краски, разделённых грунтом. Пряди одного хода: краска одна (ближе
    порога места), направление одно (`ВДОЛЬ`), короткая лежит вдоль длинной и за её концы выходит не больше общей
    ширины, просвет между ними у́же `ПРОСВЕТ` общей ширины, а вместе они не шире `ХОД` обычных мазков этой картинки
    (половина площади мазков — в мазках не шире) — соседние мазки полной ширины в один не собираются. Ответ: у каждой
    области номер хода (её номер — сама)."""
    n = len(resp_['x'])
    owner_of = np.arange(n)
    if n < 2 or not (resp_['weight'] > 0).any():
        return owner_of
    limit = STROKE_T * normal_width(resp_)[0]
    xy = np.stack([resp_['x'], resp_['y']], 1)
    at_ = np.radians(resp_['angle'])
    axis, pop = np.stack([np.cos(at_), np.sin(at_)], 1), np.stack([-np.sin(at_), np.cos(at_)], 1)
    low_side, top = -0.5 * resp_['width'], 0.5 * resp_['width']              # поперечник хода от его главной пряди
    for j in np.argsort(-resp_['area'], kind='stable'):              # от крупных к мелким: мелкая — к крупной
        if owner_of[j] != j or resp_['length'][j] < STRETCH * resp_['width'][j]:
            continue
        while True:                                                 # прядь за прядью, от ближней
            d = xy - xy[j]
            along, aside = d @ axis[j], d @ pop[j]
            p0, p1 = aside - 0.5 * resp_['width'], aside + 0.5 * resp_['width']
            shared = np.maximum(top[j], p1) - np.minimum(low_side[j], p0)
            slit = np.maximum(p0 - top[j], low_side[j] - p1)
            off = np.abs((resp_['angle'] - resp_['angle'][j] + 90.0) % 180.0 - 90.0)
            d_ = (owner_of == np.arange(n)) & (resp_['area'] <= resp_['area'][j]) & (np.arange(n) != j) & (shared <= limit)
            d_ &= (slit <= GAP * shared) & (off <= ALONG) & (resp_['length'] >= STRETCH * resp_['width'])
            d_ &= np.abs(along) + 0.5 * resp_['length'] <= 0.5 * resp_['length'][j] + shared
            d_ &= np.sqrt(((resp_['paint'] - resp_['paint'][j]) ** 2).sum(1)) < np.minimum(resp_['threshold'], resp_['threshold'][j])
            k_ = np.flatnonzero(d_)
            if not len(k_):
                break
            k_ = k_[np.argmin(slit[k_])]
            owner_of[k_] = j
            owner_of[owner_of == k_] = j
            low_side[j], top[j] = min(low_side[j], p0[k_]), max(top[j], p1[k_])
    resp_['width'] = np.where(owner_of == np.arange(n), np.maximum(resp_['width'], top - low_side), resp_['width'])
    resp_['area'] = np.bincount(owner_of, resp_['area'], n)
    return owner_of


def _assemble(fresh, resp_, owner_of):
    """Области, чей номер в `чья` — другая область, уходят в неё: (номера меток, области)."""
    stroke_t = owner_of == np.arange(len(owner_of))
    return np.r_[0, np.cumsum(stroke_t)[owner_of]].astype(np.int64)[fresh], {and_: v[stroke_t] for and_, v in resp_.items()}


def parse(rgb, limit_px=None):
    """Мазки снимка по лестнице уменьшений. `_проход` своего масштаба не имеет: мазок у него всегда 4–6 рабочих px, какую
    картинку ни дай. Поэтому мазок берётся с того уровня лестницы, где он шире этого пола — `ПОЛОСА` рабочих px, — а не с
    одного рабочего масштаба. Уровни идут от грубого к мелкому. Полоса мелкого уровня, больше чем на `ВНУТРИ` лежащая на
    уже принятом мазке, — его часть. Часть той же краски — борозда или клочок внутри хода, мазком не считается. Часть
    другой краски (дальше от краски целого, чем порог места, с которым оно принято) — мазок поверх него. Если такие
    части одного уровня (две и больше) закрывают `ДЕЛИТ` принятого, оно было не мазком, а их группой (ряд ударов,
    слившийся на грубом уровне) — снимается. Принятое, от которого на следующем уровне не осталось того же целого (пересечение
    к объединению меньше `ТО_ЖЕ`), снимается тоже: мазок держится на двух соседних уровнях, слившаяся масса распадается.
    Тонкое вдоль хода обычной ширины (`ПРОСВЕТ`, `ВДОЛЬ`) — борозда, блик или просвет грунта, на поле — мазок. Мелкие уровни большой картинки считаются по плиткам (`_окна`): у их мазков
    `'weight'` > 1 — скольких мазков снимка стоит один найденный (площадь снимка к площади, где такой мазок мог лечь в плитку
    целиком); у мазка, обрезанного краем плитки, вес 0, краем снимка — 1.

    Ответ: 'метки' — номер мазка + 1 в px снимка (0 — не мазок; мелкие уровни — только в плитках); 'области' — массивы по
    мазкам: 'length', 'width', 'x', 'y', 'area' (px снимка), 'angle', 'вид', 'at_edge', 'уровень', 'weight'; 'уровни'."""
    a = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    V_, SH_ = a.shape[:2]
    metki_s = np.zeros((V_, SH_), np.int64)
    okolo_s = np.zeros((V_, SH_), np.int64)                          # то же с запасом в рабочий px уровня: край принятого
    fields = ('length', 'width', 'x', 'y', 'angle', 'area', 'at_edge', 'level', 'weight', 'paint', 'threshold', 'gap_in')
    result = {and_: [] for and_ in fields}
    live, levels = [], []
    waits = np.zeros(1, bool)                                      # принятые прошлым уровнем: распадутся ли на этом
    limit = limit_px or LIMIT_PX
    for k in _levels(V_, SH_, limit):
        windows = _windows(V_, SH_, k)
        tiles = len(windows) > 1
        taken_count = 0
        views = []
        common_arr, vse_pr, all_obl = np.zeros(len(waits)), np.zeros(len(waits)), np.zeros(len(waits))
        for y0, y1, x0, x1 in windows:
            b = _to_level(a[y0:y1, x0:x1], k)
            if min(b.shape[:2]) < 24:
                continue
            marks, resp_, _ = _pass(b, BRUSH, WINDOW_LADDER, BAND)
            h, w = y1 - y0, x1 - x0
            yi = np.minimum((np.arange(h) * (b.shape[0] / h)).astype(np.int64), b.shape[0] - 1)
            xi = np.minimum((np.arange(w) * (b.shape[1] / w)).astype(np.int64), b.shape[1] - 1)
            m_s = marks[yi][:, xi]                                # метки уровня в px снимка
            N, M = len(resp_['kind']), len(waits)
            n_s = np.maximum(np.bincount(m_s.ravel(), minlength=N), 1).astype(np.float64)
            views.append((y0, y1, x0, x1, marks, resp_, yi, xi, m_s, n_s))
            if waits.any():                                        # какая область уровня ближе всех к принятому целиком
                exact = metki_s[y0:y1, x0:x1]
                where = waits[exact]
                key, common = quick.unique_count(exact[where] * np.int64(N) + m_s[where])
                owner_idx, obl = key // N, key % N
                nor = np.lexsort((-common, owner_idx))
                first_idx = np.r_[True, owner_idx[nor][1:] != owner_idx[nor][:-1]] if len(owner_idx) else np.zeros(0, bool)
                owner_idx, obl, common = owner_idx[nor][first_idx], obl[nor][first_idx], common[nor][first_idx]
                network = _with_holes(marks, np.isin(np.arange(N), obl))
                np.add.at(common_arr, owner_idx, np.where(network[obl], 0, common))
                np.add.at(vse_pr, owner_idx, np.bincount(exact[where], minlength=M)[owner_idx])
                np.add.at(all_obl, owner_idx, n_s[obl])
        # принятое, которое на следующем уровне не то же целое, — масса, слившаяся на грубом уровне, а не мазок
        fell_apart = waits & (vse_pr > 0) & (common_arr < THEN_SAME * (vse_pr + all_obl - common_arr))
        for j in np.flatnonzero(fell_apart):
            live[j - 1] = False
        if fell_apart.any():
            metki_s[fell_apart[metki_s]] = 0
            okolo_s[fell_apart[okolo_s]] = 0
        s_etogo = len(live)
        for y0, y1, x0, x1, marks, resp_, yi, xi, m_s, n_s in views:
            h, w = y1 - y0, x1 - x0
            ms, exactly = okolo_s[y0:y1, x0:x1], metki_s[y0:y1, x0:x1]   # виды: правятся на месте
            N, M = len(resp_['kind']), len(live) + 1
            fit = resp_['band'] & (resp_['kind'] != 'even') & (resp_['width'] >= BAND[0]) & (resp_['width'] < BAND[1])
            fit &= ~_with_holes(marks, fit)
            where = fit[m_s] & (ms > 0)                           # перекрытие полос уровня с принятыми
            key, common = quick.unique_count(m_s[where] * np.int64(M) + ms[where])
            who, owner_idx = key // M, key % M
            on_accepted = np.bincount(who, common, N) / n_s
            nor = np.lexsort((-common, who))
            first_idx = np.r_[True, who[nor][1:] != who[nor][:-1]] if len(who) else np.zeros(0, bool)
            owner = np.zeros(N, np.int64)
            owner[who[nor][first_idx]] = owner_idx[nor][first_idx]
            part = fit & (on_accepted >= INSIDE)
            pl_prt = np.bincount(ms.ravel(), minlength=M).astype(np.float64)
            # часть другой краски, чем целое (дальше от его краски, чем порог места, с которым целое принято), — мазок
            # поверх него; той же краски — борозда или клочок внутри хода
            kr_prin = np.concatenate([np.zeros((1, 3))] + result['paint'])
            nor_prt = np.concatenate([np.full(1, np.inf)] + result['threshold'])
            foreign_side = part & (np.sqrt(((resp_['paint'] - kr_prin[owner]) ** 2).sum(1)) >= nor_prt[owner])
            closed = np.bincount(owner[foreign_side], (on_accepted * n_s)[foreign_side], M) / np.maximum(pl_prt, 1.0)
            group = (closed >= DIVIDES) & (np.bincount(owner[foreign_side], minlength=M) >= 2)
            group[0] = False
            if tiles and group.any():                                            # принятое шире плитки по ней одной группой не назвать
                group &= pl_prt >= np.bincount(okolo_s.ravel(), minlength=M) * 0.999
            # вдоль целого и в разы у́же его (или короче его ширины) — борозда, блик её гребня, просвет грунта
            sh_pr = np.concatenate([np.full(1, 1.0)] + result['width'])[owner]
            u_pr = np.concatenate([np.zeros(1)] + result['angle'])[owner]
            off = np.abs((resp_['angle'] - u_pr + 90.0) % 180.0 - 90.0)
            gap_map = foreign_side & (resp_['width'] * k <= GAP * sh_pr) & ((off <= ALONG) | (resp_['length'] * k <= sh_pr))
            gap_map &= ~group[owner]                            # просвет в ходе или мазок на массе — решается в конце
            take_mask = fit & (~part | foreign_side)
            for j in np.flatnonzero(group):
                live[j - 1] = False
            if group.any():
                ms[group[ms]] = 0
                exactly[group[exactly]] = 0
            num = np.zeros(N, np.int64)
            num[take_mask] = M + np.arange(int(take_mask.sum()))
            fresh = num[marks]
            wider = ndimage.grey_dilation(fresh, size=3)[yi][:, xi]  # край области уровня известен до его рабочего px
            fresh = fresh[yi][:, xi]
            np.copyto(exactly, fresh, where=fresh > 0)                  # мазок мелкого уровня — поверх принятого
            np.copyto(ms, fresh, where=fresh > 0)
            np.copyto(ms, wider, where=(wider > 0) & (ms == 0))
            n = int(take_mask.sum())
            live += [True] * n
            taken_count += n
            d_, sh_, at_ = resp_['length'][take_mask] * k, resp_['width'][take_mask] * k, np.radians(resp_['angle'][take_mask])
            weight = np.ones(n)
            if tiles:                                            # где мазок мог лечь в плитку целиком; длиннее половины
                # плитки — как половина её: вес одного случайного куска не растёт без края (счёт таких — снизу)
                bx = np.abs(np.cos(at_)) * d_ + np.abs(np.sin(at_)) * sh_
                by = np.abs(np.sin(at_)) * d_ + np.abs(np.cos(at_)) * sh_
                spot = np.maximum(w - bx, 0.5 * w) * np.maximum(h - by, 0.5 * h) * len(windows)
                weight = np.where(resp_['at_edge'][take_mask] | (spot <= 0), 0.0, V_ * SH_ / np.maximum(spot, 1e-9))
            for and_, v in (('length', d_), ('width', sh_), ('x', resp_['x'][take_mask] * k + x0), ('y', resp_['y'][take_mask] * k + y0),
                         ('area', resp_['area'][take_mask] * k * k), ('angle', resp_['angle'][take_mask]),
                         ('at_edge', resp_['at_edge'][take_mask]), ('level', np.full(n, k)), ('weight', weight),
                         ('paint', resp_['paint'][take_mask]), ('threshold', resp_['threshold'][take_mask]),
                         ('gap_in', np.where(gap_map, owner, 0)[take_mask])):
                result[and_].append(v)
        waits = np.zeros(len(live) + 1, bool)
        waits[s_etogo + 1:] = True
        waits[1:] &= np.array(live, bool)
        levels.append({'k': k, 'tiles': tiles, 'taken_count': taken_count,
                       'share': sum((y1 - y0) * (x1 - x0) for y0, y1, x0, x1 in windows) / float(V_ * SH_)})
    live = np.array(live, bool)
    for j in range(len(levels)):                                  # по горстке кусков на всю картину не пересчитать: сколько видно
        if levels[j]['tiles']:
            weight, ur = result['weight'], np.concatenate(result['level'])
            weight = np.concatenate(weight)
            this = (ur == levels[j]['k']) & (weight > 0)
            if (this & live).sum() < LITTLE_STROKES:
                weight[this] = 1.0
            result['weight'] = [weight]
    fresh = np.r_[0, np.where(live, np.cumsum(live), 0)]
    resp_ = {and_: (np.concatenate(v) if v else np.zeros((0, 3) if and_ == 'paint' else 0))[live] for and_, v in result.items()}
    resp_['at_edge'] = resp_['at_edge'].astype(bool)
    # тонкое вдоль принятого: в ходе обычной ширины и поштучно — борозда или просвет, на поле — мазок поверх него
    v_kom = fresh[resp_.pop('gap_in').astype(np.int64)]
    ne_pole = np.r_[False, normal_width(resp_)[1]]
    how_much = np.bincount(v_kom, minlength=len(ne_pole))          # мазков хватает на свой размер — это мазки на массе
    owner_of = np.where((v_kom > 0) & ne_pole[v_kom] & (how_much < LITTLE_STROKES)[v_kom], v_kom - 1, np.arange(len(v_kom)))
    for _ in range(len(levels)):
        owner_of = owner_of[owner_of]
    fresh, resp_ = _assemble(fresh, resp_, owner_of)
    fresh, resp_ = _assemble(fresh, resp_, _strands(resp_))
    resp_['kind'] = np.where(resp_['length'] >= STRETCH * resp_['width'], 'stretch', 'strike').astype(object)
    for at_ in levels:
        at_['remaining'] = int((resp_['level'] == at_['k']).sum())
    return {'marks': fresh[metki_s], 'areas': resp_, 'levels': levels, 'picture': a}


# ---------------------------------------------------------------- форма одного мазка (Мн-2)

def shape(r_, j, cut=None):
    """Форма мазка `j` разбора `р` в ширинах его кисти (`рука.замер`) с местом: 'number', 'x', 'y', 'концы' — (y, x) кончиков
    входа и схода, 'word'; px снимка. Краску мазка от соседей отделяет снимок, а не ступенька рабочего px. None — мазка не видно."""
    from . import hand
    S, resp_ = r_['marks'], r_['areas']
    if cut is None:
        where = np.argwhere(S == j + 1)
        if not len(where):
            return None
        cut = tuple(slice(int(a), int(b) + 1) for a, b in zip(where.min(0), where.max(0)))
    w = float(resp_['width'][j])
    k, field = max(1, int(w // hand.COUNTS)), int(math.ceil(w)) + 3
    y0, x0 = (max(0, with_.start - field) for with_ in cut)
    y1, x1 = (min(n, with_.stop + field) for with_, n in zip(cut, S.shape))
    h, sh_ = (y1 - y0) // k * k, (x1 - x0) // k * k
    cells = lambda a: a[:h, :sh_].reshape((h // k, k, sh_ // k, k) + a.shape[2:]).mean((1, 3)) if k > 1 else a
    mask = cells((S[y0:y1, x0:x1] == j + 1).astype(np.float64)) > 0.5
    if mask.sum() < 12:
        return None
    z_ = hand.measure(hand.trace(v_edinicy(cells(r_['picture'][y0:y1, x0:x1].astype(np.float64))), mask, w / k), w / k)
    if z_ is None:
        return None
    z_['W'] *= k
    z_['end_points'] = [(y0 + a * k + 0.5 * (k - 1), x0 + b * k + 0.5 * (k - 1)) for a, b in z_['end_points']]
    z_.update({'number': int(j), 'x': float(resp_['x'][j]), 'y': float(resp_['y'][j]), 'weight': float(resp_['weight'][j]), 'word': hand.words(z_)})
    return z_


FORMS = 200                # мазков меряется не больше: картина крупнее — каждый n-й по порядку разбора


def shapes(r_, int_):
    """Форма целых мазков (номера `целые`), чья ширина различает концы; не больше `ФОРМ`."""
    from . import hand
    e_ = int_[r_['areas']['width'][int_] >= hand.VISIBLE]
    if len(e_) > FORMS:
        e_ = e_[np.linspace(0, len(e_) - 1, FORMS).round().astype(np.int64)]
    cuts = ndimage.find_objects(r_['marks'], max(int(r_['marks'].max()), 1))
    return [z_ for z_ in (shape(r_, j, cuts[j]) for j in e_ if j < len(cuts) and cuts[j] is not None) if z_ is not None]


# ---------------------------------------------------------------- края пятен

EDGE_SHOULDER = 8            # px: полудлина прямого отрезка края
SMALL_SIGMA, LARGE = 0.7, 3.0  # px: сигмы пары, по которой меряется переход края


def edges_blots(rgb):
    """Границы пятен (наследник `архив/анализатор/край.py`): гребень силы перепада краски выше ступени `ТОН_МИН`.
    Ответ — {'границ': доля площади, 'прямых': доля пикселей границы на прямом отрезке ±`КРАЙ_ПЛЕЧО` px, 'переход':
    массив — ширина перехода 20–80 % в каждом пикселе границы, px}. Переход — по отношению силы перепада на двух
    сигмах: у ступени, размытой на s, сила на сигме σ идёт как 1/√(s² + σ²)."""
    lab = np.ascontiguousarray(np.moveaxis(v_edinicy(rgb), -1, 0))
    σ = 1.5
    force, angle = _tensor(lab, σ)
    c, s = np.cos(angle), np.sin(angle)
    gr = force > TONE_MIN / (σ * math.sqrt(2 * math.pi))
    y, x = np.nonzero(gr)                                         # гребень ищется там, где перепад не мал
    vs = lambda i: ndimage.map_coordinates(force, [y + i * s[y, x], x + i * c[y, x]], order=1, mode='nearest')
    gr[y, x] = (force[y, x] >= vs(1)) & (force[y, x] > vs(-1))
    if not gr.any():
        return {'borders': 0.0, 'of_straight': None, 'transition': np.zeros(0)}
    y, x = np.nonzero(gr)
    thicker = ndimage.binary_dilation(gr, np.ones((3, 3))).astype(np.float32)
    cc, ss = c[y, x], s[y, x]
    d_ = np.r_[-EDGE_SHOULDER:0, 1:EDGE_SHOULDER + 1].astype(np.float64)
    Y, X = y[:, None] + d_ * cc[:, None], x[:, None] - d_ * ss[:, None]        # касательная — поперёк перепада
    inside = (Y >= 0) & (Y <= gr.shape[0] - 1) & (X >= 0) & (X <= gr.shape[1] - 1)
    hit = ndimage.map_coordinates(thicker, [Y, X], order=0, mode='constant') > 0.5
    corner = ndimage.map_coordinates(angle, [Y, X], order=0, mode='nearest')
    even_const = np.abs(np.cos(corner - angle[y, x][:, None])) > math.cos(math.radians(20.0))
    straight = (hit & even_const & inside).mean(1) >= 0.9
    r2 = (_tensor(lab, SMALL_SIGMA, (y, x))[0] / np.maximum(_tensor(lab, LARGE, (y, x))[0], 1e-6)) ** 2
    top = (LARGE / SMALL_SIGMA) ** 2
    r2 = np.clip(r2, 1.02, top)
    s2 = np.maximum((LARGE ** 2 - r2 * SMALL_SIGMA ** 2) / (r2 - 1.0), 0.0)
    return {'borders': float(gr.mean()), 'of_straight': float(straight.mean()), 'transition': 1.683 * np.sqrt(s2)}


def _tensor(lab, σ, where=None):
    """(сила, угол) тензора структуры по трём каналам `lab` (3, В, Ш); `где` — только в этих px."""
    xx = yy = xy = 0.0
    for c in lab:
        gx, gy = (ndimage.gaussian_filter(c, σ, order=resp_) for resp_ in ((0, 1), (1, 0)))
        if where is not None:
            gx, gy = gx[where], gy[where]
        xx, yy, xy = xx + gx * gx, yy + gy * gy, xy + gx * gy
    return (np.sqrt(np.maximum(0.5 * (xx + yy + np.sqrt((xx - yy) ** 2 + 4 * xy * xy)), 0.0)),
            0.5 * np.arctan2(2 * xy, xx - yy))
