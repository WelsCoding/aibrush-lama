"""Мн-2: форма следа одного мазка — числами в ширинах его кисти: вход, сход, торцы, пряди, изгиб.

Перенос `архив/анализатор/рука.py` (шаг 2в-5) на мазок картины: там маска мазка готова (скан на белом), здесь её край
ищется по снимку (`след`). Все длины — в ширинах кисти W (медиана ширины среза по середине мазка), поэтому мазок 3 мм
картины 655 мм и мазок 1 мм той же картины, названной 250 мм, — одни числа. Миллиметров здесь нет.

1. `след` — сколько краски мазка в каждом px снимка, 0–1: доля на отрезке «краска соседа — краска мазка», обе краски
   берутся рядом с этим px. Край мазка — уровень 0,5 — стоит точнее px. Решается только полоса у края; что внутри и
   что снаружи, знает разбор.
2. `замер` — ось по серединам срезов тела, за ним — по касательной; хвост, загнутый вбок, — по дуге до кончика (`_дуга`):
   по касательной его мерили бы поперёк него самого. След выпрямляется вдоль оси; по выпрямленному: ширина по ходу, где
   она набирает и теряет 0,8 тела (вход и сход), тупость кончика, кромка торца и её рваность, пряди, изгиб.

Куда шла рука, по картинке не узнать: вход — конец, где больше сплошной краски, сход — где он прядями, у́же или острее."""
import math

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

STEP = 1.0 / 24.0       # W: шаг выпрямления
MIDDLE = 0.6         # W — медиана ширины по средним 60 % длины (концы в тело не входят)
BODY = 0.8             # вход и сход — где ширина меньше 0,8 тела
WIDER = 1.25            # срез у конца шире медианы больше — не тело, а загнутый хвост вдоль среза
DEEP = 0.5           # W: дуга хвоста начинается внутри тела — касательная там чистая
BEND_PX = 0.25        # px: точнее кромка на снимке с шумом не видна
BEND, BEND_EXPLICIT = 0.03, 0.07  # W: кромка хвоста пошла наружу на столько — загнут, если торец не прямой; на столько — загнут. Чистые: срез
#                        наискось до 0,04, клин 1,6 W, загнутый на 40°, — 0,04–0,12 (от 8 px)
SMOOTH = 0.1         # W: окно ширины по ходу — зубец пряди не обрывает тело
LONG = 5.0          # W: длиннее — ось многочленом 3-й степени, короче — 2-й
ZONE_END = 0.6       # W: кромка торца ищется от кончика внутрь на длину конца + столько
EVEN = 0.2          # W: рваность — отклонение кромки торца от неё же, сглаженной этим окном
SLIT = 0.05            # W: щель поперёк хода шире делит пряди
BLUNTNESS = 0.25         # W: тупость — средняя ширина на таком куске от кончика, считая от среза (срез наискось — тоже срез)
BEVEL = 1.5             # тангенс: срез наискось не круче (56°); круче — это уже сход клином
PROCESS = 1.25        # px: отросток тоньше — зуб растра, хода не загибает
ZONE_ENTRY = 1.5       # W: вход — конец, где на таком куске больше краски (пряди и сход длиной до 1,5 W)
FRONT = 0.15           # W: кончик — середина следа, самого далёкого от тела, с таким допуском
BETTER = 0.75          # дуга принимается, если середина следа ушла от неё во столько раз меньше, чем от касательной
SPUR = 0.25           # W: отросток тоньше половины этого (1 px у 8 px) тупости не меняет
STRANDS = 0.3            # W: пряди считаются от кончика внутрь на max(столько, длина конца), не дальше 1,5 W
COUNTS = 24          # px на W: мазок вдвое крупнее и больше меряется клетками k×k px
EDGE_OUTWARD, EDGE_INWARDS = 0.35, 0.2   # W: полоса у границы разбора, в которой край решает снимок
CONTRAST = 5.0         # единицы разбора: краски по сторонам ближе — края на снимке нет, он как у разбора


def _paint_nearby(lab, where, σ):
    """Краска пикселей `где`, какой она видна из каждого места: среднее с весом гаусса `σ`; далеко от всех — ближайшая."""
    in_ = ndimage.gaussian_filter(where.astype(np.float64), σ, mode='constant')
    k_ = np.stack([ndimage.gaussian_filter(lab[..., j] * where, σ, mode='constant') for j in range(3)], -1)
    well = in_ > 1e-4
    k_ = k_ / np.maximum(in_, 1e-12)[..., None]
    if not well.all() and where.any():
        iy, ix = ndimage.distance_transform_edt(~where, return_distances=False, return_indices=True)
        k_ = np.where(well[..., None], k_, lab[iy, ix])
    return k_


def trace(lab, mask, width):
    """Доля краски мазка в каждом px, 0–1. `lab` — снимок в единицах разбора, `маска` — область разбора, `ширина` px."""
    yes = ndimage.distance_transform_edt(mask)
    no = ndimage.distance_transform_edt(~mask)
    inside = yes > EDGE_INWARDS * width
    outside = no > EDGE_OUTWARD * width
    if inside.sum() < 4 or not outside.any():
        return mask.astype(np.float64)
    own = _paint_nearby(lab, inside, max(0.5 * width, 1.0))
    foreign = _paint_nearby(lab, outside, max(0.2 * width, 0.7))
    d = own - foreign
    dd = (d * d).sum(-1)
    share = np.clip(((lab - foreign) * d).sum(-1) / np.maximum(dd, 1e-9), 0.0, 1.0)
    share = np.where(dd >= CONTRAST ** 2, share, mask)
    share[inside] = 1.0
    share[outside] = 0.0
    return share


def _piece(but_):
    """Самый большой связный кусок следа (пряди, отошедшие до 0,5 доли, — с ним); остальное — соседи."""
    marks, n = ndimage.label(but_ > 0.5, np.ones((3, 3)))
    if n <= 1:
        return but_
    k_ = 1 + int(np.argmax(ndimage.sum(but_, marks, range(1, n + 1))))
    iy, ix = ndimage.distance_transform_edt(marks == 0, return_distances=False, return_indices=True)
    return np.where(marks[iy, ix] == k_, but_, 0.0)


def _between(a, share):
    """Процентиль упорядоченного ряда, как у `np.percentile`."""
    m_ = share * (len(a) - 1)
    i = min(int(m_), len(a) - 2)
    return a[i] + (m_ - i) * (a[i + 1] - a[i])


def _axis(yx, W0, gl, pop):
    c_ = yx.mean(0)
    s, t = (yx - c_) @ gl, (yx - c_) @ pop
    L = s.max() - s.min()
    deg = 3 if L > LONG * W0 else 2
    n = int(np.clip(L / (0.25 * W0), 6, 80))
    k_ = np.clip(((s - s.min()) / max(L, 1e-9) * n).astype(int), 0, n - 1)
    sec = []
    for i in range(n):
        tt = t[k_ == i]
        if len(tt) >= 2:
            tt = np.sort(tt)
            lo, hi = _between(tt, 0.02), _between(tt, 0.98)
            sec.append((s.min() + (i + 0.5) * L / n, 0.5 * (lo + hi), hi - lo, math.sqrt(len(tt))))
    sec = np.array(sec).reshape(-1, 4)
    # середины срезов конца, срезанного наискось, уходят к его углу: ось тела — по телу, за ним — по касательной или `_дуга`.
    # Срез много шире тела у самого конца — это хвост, загнутый вдоль среза: в тело он не входит
    body = np.zeros(len(sec), bool)
    if len(sec):
        m_ = np.median(sec[:, 2])
        body = sec[:, 2] >= BODY * m_
        nar = np.flatnonzero(body & (sec[:, 2] <= WIDER * m_))
        if len(nar):
            body[:nar[0]] = False
            body[nar[-1] + 1:] = False
    if body.sum() > deg + 1:
        sec = sec[body]
    if len(sec) <= deg + 1:
        return c_, np.zeros(1), s.min(), s.max(), s.min(), s.max()
    return c_, np.polyfit(sec[:, 0], sec[:, 1], deg, w=sec[:, 3]), s.min(), s.max(), sec[0, 0], sec[-1, 0]


def _arc(yx, b_, h, W0):
    """Продолжение оси за телом: `б` — точка оси внутри конца тела, `h` — ход в ней (наружу). Ход с постоянным загибом —
    дуга от `б` по касательной `h` через кончик (самое далёкое от `б` за телом); точки с шагом `ШАГ` и за кончик на 0,75 W."""
    d = yx - b_
    d = d[d @ h > 0]
    if not len(d):
        return None
    r_ = np.linalg.norm(d, axis=1)
    e = d[r_ >= r_.max() - max(FRONT * W0, 0.75)].mean(0)
    n = np.array([-h[1], h[0]])
    x, y = float(e @ h), float(e @ n)
    α = math.atan2(y, x)                                         # хорда к касательной; вся дуга загнута на 2α
    if abs(α) < 1e-3:
        return None
    R = math.hypot(x, y) / (2 * math.sin(α))
    φ = np.arange(0.0, 1.0, STEP * W0 / (2 * α * R)) * 2 * α
    t_ = math.cos(2 * α) * h + math.sin(2 * α) * n
    return np.r_[b_ + np.outer(R * np.sin(φ), h) + np.outer(R * (1 - np.cos(φ)), n),
                 b_ + e + np.outer(np.arange(0, int(0.75 / STEP)) * STEP * W0, t_)]


def _straighten(but_, yx, axis, W0, bent=(False, False)):
    c_, coef, s0, s1, s0, s1, gl, pop = axis
    step = STEP * W0
    ss = np.arange(s0 - 0.75 * W0, s1 + 0.75 * W0, step / 4)
    ss = np.clip(ss, s0, s1)                                     # за телом ось — по касательной
    pr = np.polyval(np.polyder(coef), ss) if len(coef) > 1 else 0.0 * ss
    tchk = c_ + np.outer(ss, gl) + np.outer(np.polyval(coef, ss) + pr * (ss - ss), pop)
    parts, from2, until = [], 0, len(tchk)
    for end in (0, 1):                                         # загнутый хвост: вместо касательной — дуга до кончика
        if not bent[end]:
            continue
        s_ = max(s1 - DEEP * W0, 0.5 * (s0 + s1)) if end else min(s0 + DEEP * W0, 0.5 * (s0 + s1))
        i = int(np.clip(np.searchsorted(ss, s_), 1, len(ss) - 2))
        h = tchk[i + 1] - tchk[i - 1]
        h = (h if end else -h) / max(float(np.linalg.norm(h)), 1e-9)
        d_ = _arc(yx, tchk[i], h, W0)
        if d_ is not None:
            parts.append((end, d_))
            from2, until = (from2, i) if end else (i + 1, until)
    tchk = np.concatenate([d_[::-1] for k_, d_ in parts if not k_] + [tchk[from2:until]] + [d_ for k_, d_ in parts if k_])
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(tchk, axis=0), axis=1))]
    u = np.arange(0.0, arc[-1], step)
    axes = np.stack([np.interp(u, arc, tchk[:, 0]), np.interp(u, arc, tchk[:, 1])], 1)
    touch_map = np.gradient(axes, axis=0)
    touch_map /= np.maximum(np.linalg.norm(touch_map, axis=1, keepdims=True), 1e-9)
    norm = np.stack([-touch_map[:, 1], touch_map[:, 0]], 1)
    v = np.arange(-1.6 * W0, 1.6 * W0 + step / 2, step)
    Y = axes[None, :, 0] + v[:, None] * norm[None, :, 0]
    X = axes[None, :, 1] + v[:, None] * norm[None, :, 1]
    grey = ndimage.map_coordinates(but_, [Y, X], order=1, cval=0.0)
    out = grey > 0.5
    if parts:                                                    # срезы загнутой оси пересекаются: px — у ближайшей точки оси
        vv, uu = np.nonzero(out & (np.abs(v) > 0.5 * W0)[:, None])
        out[vv, uu] = cKDTree(axes).query(np.stack([Y[vv, uu], X[vv, uu]], 1))[0] >= np.abs(v[vv]) - 0.1 * W0
    return out, grey, axes, norm, step, np.stack([Y, X], -1)


def _circle(d):
    n = max(1, int(round(d)) // 2)
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    return y * y + x * x <= max(0.25 * d * d, 1.0)


def _bent(grey, top, low_side, tip, inwards, edge, W, journal_rows):
    """Насколько загнут хвост у `кончик`а, W: на сколько кромка одной стороны, отойдя от тела внутрь или нет, идёт наружу
    там, где противоположная — внутрь. У среза наискось длинная кромка прямая, у клина обе идут внутрь: у них 0."""
    st = np.arange(edge + inwards * int(W), tip - inwards, -inwards)  # от тела (на W вглубь) до кончика
    st = st[(st >= 0) & (st < len(top))]
    st = st[low_side[st] >= top[st]]
    if len(st) < 2:
        return 0.0
    # кромки точнее шага: уровень 0,5 между соседними строками
    in_, n_ = np.clip(top[st], 1, None), np.clip(low_side[st], None, grey.shape[0] - 2)
    in_ = in_ - np.clip((grey[in_, st] - 0.5) / np.maximum(grey[in_, st] - grey[in_ - 1, st], 1e-6), 0.0, 1.0)
    n_ = n_ + np.clip((grey[n_, st] - 0.5) / np.maximum(grey[n_, st] - grey[n_ + 1, st], 1e-6), 0.0, 1.0)
    at_ = np.abs(st - edge) <= 0.5 * W
    v0, n0 = (np.median(in_[at_]), np.median(n_[at_])) if at_.any() else journal_rows
    resp_ = 0.0
    for own_paint, foreign_side in ((n_ - n0, in_ - v0), (v0 - in_, n0 - n_)):
        outward = own_paint - np.minimum(np.minimum.accumulate(own_paint), 0.0)
        resp_ = max(resp_, float(np.minimum(outward, foreign_side).max()) / W)
    return resp_


def _past_middles(top, low_side, end, W, row):
    """Насколько середина следа на последней W хода в среднем отходит от середины тела, W."""
    st = end[0] + end[1] * np.arange(max(1, int(round(W))))
    st = st[(st >= 0) & (st < len(top))]
    st = st[low_side[st] >= top[st]]
    return float(np.abs(0.5 * (top[st] + low_side[st]) - 0.5 * (row[0] + row[1])).mean() / W) if len(st) else 0.0


def _strands(columns, slit):
    """Прядей в каждом столбце: полос краски, между которыми щель не у́же `щель`."""
    t_ = columns.T
    d_ = np.diff(np.pad(t_.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    (kn, start_idx), (_, kon) = np.nonzero(d_ == 1), np.nonzero(d_ == -1)
    divides = (kn[1:] == kn[:-1]) & (start_idx[1:] - kon[:-1] >= slit)
    return t_.any(1) + np.bincount(kn[1:][divides], minlength=len(t_))


def _end(out, tip, inwards, length, W, journal_rows):
    """Кромка торца — где в каждой строке тела от кончика внутрь впервые краска; числа в W."""
    deep = int(round((length + ZONE_END) * W))
    st = tip + inwards * np.arange(deep)
    st = st[(st >= 0) & (st < out.shape[1])]
    k_ = out[journal_rows[0]:journal_rows[1] + 1][:, st]
    e = np.where(k_.any(1), k_.argmax(1), len(st)) / W
    if len(e) < 3:
        return {'tornness': 0.0, 'bevel': 0.0, 'bluntness': 0.0}
    v = (np.arange(len(e)) - 0.5 * (len(e) - 1)) / W
    n_ = float(np.clip((v @ (e - e.mean())) / (v @ v), -BEVEL, BEVEL))
    ost = e - n_ * v
    smooth_mask = ndimage.uniform_filter1d(ost, max(3, int(round(EVEN * W)) | 1), mode='nearest')
    stroke_t = ndimage.median_filter(ost, int(round(SPUR * W)) | 1, mode='nearest')   # шпора — не кончик
    until = np.clip((BLUNTNESS - (stroke_t - stroke_t.min())) / BLUNTNESS, 0.0, 1.0)   # средняя ширина кончика до глубины ТУПОСТЬ от среза
    return {'tornness': float(np.sqrt(np.mean((ost - smooth_mask) ** 2))), 'bevel': float(np.degrees(np.arctan(abs(n_)))),
            'bluntness': float(until.sum() / W)}


def _on_paint(yx, out, axes, norm, step, u, inwards, W):
    """Кончик: середина краски в последних 0,1 W хода — в ближайший px следа."""
    st = u + inwards * np.arange(max(1, int(round(0.1 * W))))
    st = st[(st >= 0) & (st < out.shape[1])]
    vv, i = np.nonzero(out[:, st])
    v = (vv - (out.shape[0] - 1) / 2) * step
    t_ = (axes[st[i]] + v[:, None] * norm[st[i]]).mean(0)
    return tuple((yx[np.argmin(((yx - t_) ** 2).sum(1))] - 1.0).tolist())


def measure(but_, width):
    """Форма следа: `а` — доля краски 0–1 (или маска), `ширина` — примерная ширина, px. Ответ — словарь: 'W' px,
    'длина к ширине', 'вход', 'сход' — {'длина', 'тупость', 'рваность', 'скос', 'пряди', 'сплошность',
    'полнота' — средняя ширина последней W хода,
    'краски' — краска на последних `ЗОНА_ВХОДА`, W²}, 'разброс ширины',
    'сплошность', 'изгиб', 'поворот'. Меньше 12 px краски — None."""
    but_ = np.asarray(but_, np.float64)
    but_ = _piece(np.pad(but_, 1))
    if (but_ > 0.5).sum() < 12:
        return None
    W0 = max(float(width), 2.0)
    yx = np.argwhere(but_ > 0.5).astype(np.float64)
    with_, in_ = np.linalg.eigh(np.cov(yx.T))
    axis = _axis(yx, W0, in_[:, 1], in_[:, 0]) + (in_[:, 1], in_[:, 0])
    bent, yx_, past, pass_ = None, yx, None, 1
    while True:
        out, grey, axes, norm, step, spot = _straighten(but_, yx, axis, W0, bent or (False, False))
        u_ = np.flatnonzero(out.any(0))
        if len(u_) < 6:
            return None
        u0, u1 = int(u_[0]), int(u_[-1])
        exists = out.any(0)
        top, low_side = out.argmax(0), np.where(exists, out.shape[0] - 1 - out[::-1].argmax(0), -1)
        wid = np.where(exists, low_side - top + 1, 0).astype(np.float64)
        all_ = np.where(exists, out.sum(0) / np.maximum(wid, 1.0), 0.0)
        n = u1 - u0 + 1
        field = int(0.5 * (1 - MIDDLE) * n)
        W = max(float(np.median(wid[u0 + field:u1 + 1 - field])), 4.0)
        smooth_arr = ndimage.uniform_filter1d(wid, max(1, int(round(SMOOTH * W))), mode='constant')
        body = np.flatnonzero(smooth_arr[u0:u1 + 1] >= BODY * W) + u0
        t0, t1 = (int(body[0]), int(body[-1])) if len(body) else (u0 + field, u1 - field)
        t_ = np.arange(t0, t1 + 1)
        t_ = t_[exists[t_]]
        rows = []
        for edge in (t0, t1):                                    # тело у этого конца: кисть могла увести след от оси
            at_ = t_[np.abs(t_ - edge) <= max(W, 3)]
            rows.append((int(np.median(top[at_])), int(np.median(low_side[at_]))))
        ends_u = ((u0, 1), (u1, -1))
        now = [_past_middles(top, low_side, at_, W, row) for at_, row in zip(ends_u, rows)]
        if bent is not None:                                   # дуга верна, если идёт серединой следа, — не к углу прямого конца
            right = tuple(z_ and s_ < BETTER * m_ for z_, s_, m_ in zip(bent, now, past))
            if right == bent or pass_ > 2:
                break
            bent, pass_ = right, pass_ + 1
            if not any(bent):
                out, grey, axes, norm, step, top, low_side, exists, wid, all_, n, W, t0, t1, t_, rows, u0, u1 = straight_stroke_t
                break
            continue
        past = now
        straight_stroke_t = out, grey, axes, norm, step, top, low_side, exists, wid, all_, n, W, t0, t1, t_, rows, u0, u1
        end_faces = [_end(out, *sh_, W, row) for sh_, row in zip(((u0, 1, (t0 - u0) / W), (u1, -1, (u1 - t1) / W)), rows)]
        thick = ndimage.binary_opening(out, _circle(PROCESS / step))  # отросток в px ход не загибает
        has_mask = np.flatnonzero(thick.any(0))
        if len(has_mask) < 6:
            break
        v_, n0 = thick.argmax(0), np.where(thick.any(0), thick.shape[0] - 1 - thick[::-1].argmax(0), -1)
        outward = [_bent(grey, v_, n0, has_mask[0], 1, t0, W, rows[0]), _bent(grey, v_, n0, has_mask[-1], -1, t1, W, rows[1])]
        yx = spot[thick]
        bent = tuple(n_ > BEND_EXPLICIT or (n_ > max(BEND, BEND_PX / (W * step)) and t_meas['bluntness'] < STRAIGHT) for n_, t_meas in zip(outward, end_faces))
        if not any(bent):
            break
    end_points = []
    for tip, inwards, length, row in ((u0, 1, (t0 - u0) / W, rows[0]), (u1, -1, (u1 - t1) / W, rows[1])):
        k_ = end_faces[inwards < 0] if not bent or not any(bent) else _end(out, tip, inwards, length, W, row)
        zone = tip + inwards * np.arange(max(1, int(round(min(1.5, max(STRANDS, length)) * W))))
        zone = zone[(zone >= 0) & (zone < len(wid)) & (exists[np.clip(zone, 0, len(wid) - 1)])]
        k_['strands'] = int(np.percentile(_strands(out[:, zone], max(1, int(round(SLIT * W)))), 90))
        k_['solidity'] = float(all_[zone].mean())
        k_['length'] = float(length)
        st = tip + inwards * np.arange(max(1, int(round(W))))
        k_['fullness'] = float(np.minimum(wid[st[(st >= 0) & (st < len(wid))]], W).sum() / W / len(st))
        st = tip + inwards * np.arange(max(1, int(round(ZONE_ENTRY * W))))
        k_['paints'] = float(np.minimum(out[:, st[(st >= 0) & (st < len(wid))]].sum(0), W).sum() / W ** 2)
        end_points.append(k_)
    # вход — где больше сплошной краски на последних 1,5 W: кисть, уходя, сходит длинно, остро, прядями
    a, b = end_points
    straight = a['paints'] * a['solidity'] >= b['paints'] * b['solidity']
    tch = axes[u0:u1 + 1]
    h_ = tch[-1] - tch[0]
    len_ = max(float(np.linalg.norm(h_)), 1e-9)
    ends_px = (u0, u1) if straight else (u1, u0)
    return {'W': W * step, 'length_to_width': n / W, 'entry': a if straight else b, 'convergence': b if straight else a,
            'разброс ширины': float(np.std(wid[t_]) / W), 'solidity': float(all_[t_].mean()),
            'curvature': float(np.abs((tch - tch[0]) @ np.array([-h_[1], h_[0]]) / len_).max() / len_),
            'rotation': float(np.degrees(np.arccos(np.clip(norm[u0] @ norm[u1], -1.0, 1.0)))),
            'end_points': [_on_paint(yx_, out, axes, norm, step, u, 1 if u == u0 else -1, W) for u in ends_px]}


# ---------------------------------------------------------------- слова

VISIBLE = 5.0            # px: у́же — концы не различаются (сужение на 1 W — меньше двух пределов снимка)
VISIBLE_END = 12.0     # px: у́же — рваный торец от суженного, прямой от круглого не отличить (зуб 1/4 W — 3 px, предел снимка)
NARROWED, STRAIGHT = 0.4, 0.7      # тупость: клин 0,1–0,3, полукруг 0,5–0,65, срез 0,7–1
HALF = 0.5         # полнота (средняя ширина последней W хода): клин 1,5 W — 0,33, срез 45° — 0,5, полукруг — 0,9
SOLID = 0.9         # узкий (полнота меньше половины) и щелей меньше десятой — сплошной хвост, а не рваный торец
TORN = 0.08          # W: рваность ровных концов (срез, полукруг, клин) с растром и шумом — до 0,07
SHORT = 1.5          # длина к ширине: короче — концов не назвать


def narrowed(k_):
    """Конец сужен: остёр кончик или последняя ширина хода наполовину пуста (длинный хвост с тупым кончиком); срез наискось — нет."""
    return k_['bluntness'] < NARROWED or (k_['fullness'] < HALF and k_['bluntness'] < STRAIGHT)


def end_face(k_, W):
    """Имя конца: 'рваный', 'сужен' (клином или со скошенными углами), 'круглый', 'прямой'; у мазка у́же `ВИДНО_ТОРЕЦ` px — только 'сужен' или 'тупой'; у́же
    `ВИДНО` — None."""
    if W < VISIBLE:
        return None
    if W < VISIBLE_END:
        return 'narrowed' if narrowed(k_) else 'blunt'
    if k_['tornness'] > TORN and k_['strands'] >= 2 and not (k_['fullness'] < HALF and k_['solidity'] > SOLID):
        return 'torn'
    return 'narrowed' if narrowed(k_) else 'round' if k_['bluntness'] < STRAIGHT else 'straight_line'


def words(z_):
    """Форма одного мазка строкой."""
    ch_ = lambda v, n=1: f'{v:.{n}f}'.replace('.', ',')
    if z_['length_to_width'] < SHORT or z_['W'] < VISIBLE:
        return (f'удар {ch_(z_["length_to_width"])} ширины' if z_['W'] >= VISIBLE else f'шириной {ch_(z_["W"])} px') + ' — концы не различаются'
    t_ = [end_face(z_[and_], z_['W']) for and_ in ('entry', 'convergence')]
    k_ = [f'{and_} {t_[i]} (тупость {ch_(z_[and_]["bluntness"], 2)}), {ch_(z_[and_]["length"])} ширины' + (f', прядей {z_[and_]["strands"]}' if z_['W'] >= VISIBLE_END and z_[and_]['strands'] > 1 else '')
         + (f', срез наискось {ch_(z_[and_]["bevel"], 0)}°' if t_[i] == 'straight_line' and z_[and_]['bevel'] >= 20 else '')
         for i, and_ in enumerate(('entry', 'convergence'))]
    return f'длина {ch_(z_["length_to_width"])} ширины; {k_[0]}; {k_[1]}; изгиб {ch_(z_["curvature"], 2)} длины'
