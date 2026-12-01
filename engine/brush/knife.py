"""Мастихин (задание v4.86): нож — жёсткая гладкая кромка, а не ворс.

Счёт идёт по пикселям холста в порядке, в котором кромка ножа до них доходит: полоса хода в 1 px (`ряд`) — это
отрезок кромки, поделённый поперёк на места шириной около 1 px. Случайных чисел нет.

- **Опора.** Нож твёрдого не мнёт. Твёрдое — зерно грунта, слои ниже и высохшая доля краски своего слоя; сырая
  (подвижная) доля лежит на нём. Кромка встаёт на вершины твёрдого под собой (среднее верхних 15 % по кромке, самое
  высокое на длине подошвы `_НОЖ[17]` мм по ходу), прогибается к местному рельефу не больше `_НОЖ[6]` и стоит над опорой на зазор: зазор — толщина плёнки ножа
  (`нагрузка`; у ножа без краски — `_НОЖ[0]`) × множитель от нажима (`_зазор`): 0,7 — единица, слабее — толще,
  нажим 1 — только след `_НОЖ[1]`.
- **Срез.** Сырое выше кромки нож снимает: при нажиме до `_НОЖ[9]` оно идёт в вал перед кромкой (нож тянет краску по
  ходу), выше — на плоскость ножа и с холста уходит (срезать).
- **Вал** перед кромкой — краска на месте кромки: объём, цвет (К-М), влажность и схват. Из него краска ложится туда,
  где под кромкой пусто: не глубже `досяг` — зазор и то, что продавил нажим (`_НОЖ[4]`, `_НОЖ[5]`): слабый нажим садит
  краску на вершины, сильный снимает её с вершин и оставляет в низинах. Вал кормит запас ножа (`нагрузка`), пока
  он есть. Вдоль кромки вал растекается (`_НОЖ[10]`), с концов кромки выдавливается наружу — валик у бока хода
  (`_НОЖ[11]`). Где нож оторван, вал остаётся на холсте комом. Валик и ком стоят откосом `_НОЖ[13]`.
- **Плёнка под кромкой** мешается с валом (`_НОЖ[12]`): цвет одного места нож затягивает в соседнее.
- **Ребро** (`касание` 0): кромка шириной `_НОЖ[14]` мм — те же правила, след — линия с валиками.
- **Нож с краской плашмя** (Н-1): краска на ноже лежит горкой (`_НОЖ[20]`) — у концов кромки её меньше; лезвие к концам
  отогнуто от холста, нажим его распрямляет (`_НОЖ[27]`, `_НОЖ[28]`). Вал встаёт на холст там, где он, дожатый нажимом
  (`_НОЖ[24]`), достаёт до холста (`_НОЖ[21]`): нож садится серединой, след расходится на ширину с нажимом; край следа —
  там, где краски хватает до холста: над низиной зерна тонкий вал висит, на нити садится. Запас — полосами по местам
  кромки: у концов он кончается раньше. `касание` в ответе — где вал доставал до холста. Нож без краски считается как был.
- **Тело хода, начало и хвост** (Н-1-2). Ненажатая горка стоит под лезвием сама и вершиной достаёт до холста с первого
  касания (дальше оседает под нажимом): след начинается там, где нож коснулся холста, а не где он дожат. Место кромки,
  где краска на ноже кончается, держит вал тоньше (как весь нож — `_НОЖ[19]`), а не обрывом: край пустеющего ножа
  сходит без уступов. Край краски под ножом — крайние места кромки, чей вал стоит на холсте (при слабом нажиме он
  ближе к середине, чем конец лезвия). Из-под него паста выдавливается за бок по нажиму и зазору над холстом
  (`_НОЖ[23]`) и собирается комком: комок держится за бок ножа и едет с ним; холст стирает с него краску вершинами
  нитей (`_НОЖ[25]`; над низиной комок дна не касается) — валик у бока рвётся по зерну; комок, что перерос
  удерживаемое ножом (`_НОЖ[30]`; на высокой нити — раньше), остаётся на холсте целиком, тянется за ножом на три своих
  размера и стоит откосом кома — край выпирает; на ноже остаётся его доля `_НОЖ[31]`. Валик стоит откосом `_НОЖ[26]`.

Объём краски в слое ход без краски не меняет (кроме среза на нож при нажиме выше `_НОЖ[9]`); сдвинутая краска несёт
влажность и схват места, откуда пришла.
"""
import numpy as np

from .fast import clamp
from .paint import v_ks, from_ks, BANDS
from .numbers import _GRIP
from . import numbers as CH_


def _gap(p):
    """Множитель зазора под кромкой от нажима (N,): 1 при `_НОЖ[2]`, 0 при нажиме 1, не больше `_НОЖ[3]`."""
    return clamp((np.maximum(1.0 - p, 0.0) / (1.0 - CH_._KNIFE[2])) ** 1.2, 0.0, CH_._KNIFE[3])


def _step(a):
    a = clamp(a, 0.0, 1.0)
    return a * a * (3.0 - 2.0 * a)


def _slope(ob, x, y, nx, ny, slope, bw, bh, fields, limit):
    """Краска, выдавленная за кромку, встаёт откосом: объём `об` (n,) из точки (x, y) в сторону (nx, ny) ложится
    треугольником длиной sqrt(2·об/уклон) (сечение на 1 px кромки; не длиннее `предел` px — рамка мазка), выборками через 0,5 px. `поля` — (n, k) величины
    на единицу объёма. Ответ: поле объёма (bh, bw) и поля величин × объём (bh, bw, k)."""
    V, E = np.zeros(bh * bw), np.zeros((bh * bw, fields.shape[1]))
    exists = ob > 1e-12
    if not exists.any():
        return V.reshape(bh, bw), E.reshape(bh, bw, -1)
    ob, x, y, nx, ny, fields = ob[exists], x[exists], y[exists], nx[exists], ny[exists], fields[exists]
    length = clamp(np.sqrt(2.0 * ob / slope), 1.0, max(limit, 1.0))
    K = int(np.ceil(float(length.max()) / 0.5)) + 1
    r = (np.arange(K) + 0.5) * 0.5
    weight = np.maximum(1.0 - r[None, :] / length[:, None], 0.0)
    weight = weight / np.maximum(weight.sum(axis=1, keepdims=True), 1e-12) * ob[:, None]
    ix = np.floor(x[:, None] + nx[:, None] * r[None, :]).astype(np.intp)
    iy = np.floor(y[:, None] + ny[:, None] * r[None, :]).astype(np.intp)
    ok = (ix >= 0) & (ix < bw) & (iy >= 0) & (iy < bh) & (weight > 0.0)
    q = (iy * bw + ix)[ok]
    V += np.bincount(q, weights=weight[ok], minlength=bh * bw)
    for k in range(fields.shape[1]):
        E[:, k] += np.bincount(q, weights=(weight * fields[:, k:k + 1])[ok], minlength=bh * bw)
    return V.reshape(bh, bw), E.reshape(bh, bw, -1)


def _smooth(a):
    """[1 2 1]/4 по обеим осям, объём тот же (за край рамки не уходит)."""
    for axis in (0, 1):
        b = 0.5 * a
        with_ = [slice(None)] * a.ndim
        l_, p_ = list(with_), list(with_)
        l_[axis], p_[axis] = slice(1, None), slice(None, -1)
        b[tuple(l_)] += 0.25 * a[tuple(p_)]
        b[tuple(p_)] += 0.25 * a[tuple(l_)]
        k0, k1 = list(with_), list(with_)
        k0[axis], k1[axis] = slice(0, 1), slice(-1, None)
        b[tuple(k0)] += 0.25 * a[tuple(k0)]
        b[tuple(k1)] += 0.25 * a[tuple(k1)]
        a = b
    return a


def stroke_t_knife(path, W, H, clean, mt, paints, touch, hard_low, ho, wo, conv, Co, frame, widths=5.0, field=7.0):
    """Ход ножа в рамке мазка — `_ход` (доводы и ответ — там). Рамка мазка обрезана у края холста (`_ЗА_КРАЕМ`), а нож
    тратит краску и несёт вал и там, где шёл за ней: счёт идёт в рамке всего следа (за рамкой мазка — голый гладкий
    грунт), ответ — вырезка рамки мазка. Так ход от края холста тот же, что на большом холсте. След длиннее `_НОЖ[18]`
    площадей рамки (и 4 млн px) считается в рамке мазка как есть."""
    bx0, by0, bw, bh = frame
    x, y = path['x'], path['y']
    r = W / 2 + field + 2.0
    vx0, vy0 = min(bx0, int(np.floor(x.min() - r))), min(by0, int(np.floor(y.min() - r)))
    vx1, vy1 = max(bx0 + bw, int(np.ceil(x.max() + r)) + 1), max(by0 + bh, int(np.ceil(y.max() + r)) + 1)
    vw, vh = vx1 - vx0, vy1 - vy0
    if (vw, vh) == (bw, bh) or (vw * vh > CH_._KNIFE[18] * bw * bh and vw * vh > 4_000_000):
        return _stroke_t(path, W, H, clean, mt, paints, touch, hard_low, ho, wo, conv, Co, frame, widths, field)
    cutout = (slice(by0 - vy0, by0 - vy0 + bh), slice(bx0 - vx0, bx0 - vx0 + bw))

    def wider(a):
        if a is None:
            return None
        b = np.zeros((vh, vw) + a.shape[2:])
        b[cutout] = a
        return b

    r_ = _stroke_t(path, W, H, clean, mt, paints, touch, wider(hard_low), wider(ho), wider(wo), wider(conv), wider(Co), (vx0, vy0, vw, vh), widths, field)
    if r_ is None:
        return None
    return {k: (v[cutout] if isinstance(v, np.ndarray) else v) for k, v in r_.items()}


def _stroke_t(path, W, H, clean, mt, paints, touch, hard_low, ho, wo, conv, Co, frame, widths=5.0, field=7.0):
    """Ход ножа в рамке мазка (bx0, by0, bw, bh). путь — `путь._путь`; H — толщина плёнки ножа (h), чистая — нож без
    краски; мт — масштаб толщины; краски — [(линейный RGB, доля)]; касание — 1 плашмя, 0 ребро; ширин — на сколько ширин ножа набрано краски (`Кисть.запас`); поле — дальше стольких px от кромки валик и ком не идут; твёрдое_низ (bh, bw) —
    зерно грунта и слои ниже; hо, wо, схо (bh, bw), Cо (bh, bw, 3) или None — лежащая краска своего слоя.

    Ответ — None (нож холста не коснулся) или словарь: `h`, `w`, `сх` — лежащая краска после среза (до новой);
    `V`, `ц`, `wV`, `схV` — что легло из вала (толщина, цвет, влажность, схват); `мешано` — доля цвета вала в
    оставшейся плёнке и `ц_мешано` — его цвет; `касание` (bh, bw) — где шла кромка; `снято` — объём, срезанный с
    места; `на_ноже` — объём, ушедший с холста на нож; `сырое` — подвижная краска до хода."""
    bx0, by0, bw, bh = frame
    N_ = CH_._KNIFE
    mm = CH_._MM
    x, y, p, angle, N = path['x'], path['y'], path['p'], path['angle'], path['N']
    ax, ay, tx, ty = -np.sin(angle), np.cos(angle), np.cos(angle), np.sin(angle)
    flat = float(clamp(1.0 if touch is None else touch, 0.0, 1.0))
    We = max(W * flat + N_[14] * 8.0 * mm * (1.0 - flat), 1.0)
    nb = max(1, int(round(We)))
    wid = We / nb
    # --- какой пиксель когда и каким местом кромки пройден (первое касание)
    nu = max(2, int(np.ceil(We / 0.5)))
    uu = (np.arange(nu) + 0.5) * (We / nu) - We / 2
    ix = np.floor(x[:, None] + uu[None, :] * ax[:, None] - bx0).astype(np.intp)
    iy = np.floor(y[:, None] + uu[None, :] * ay[:, None] - by0).astype(np.intp)
    ok = (ix >= 0) & (ix < bw) & (iy >= 0) & (iy < bh) & (p >= N_[7])[:, None]
    if not ok.any():
        return None
    q = (iy * bw + ix)[ok]
    step = np.broadcast_to(np.arange(N)[:, None], (N, nu))[ok]
    first_idx = np.full(bh * bw, N, dtype=np.intp)
    np.minimum.at(first_idx, q, step)
    px = np.nonzero(first_idx < N)[0]
    ryad_p = first_idx[px] // 2
    poryadok = np.argsort(ryad_p, kind='stable')
    px, ryad_p = px[poryadok], ryad_p[poryadok]
    mp_ = first_idx[px]                                           # доля пикселя под кромкой: у бока хода — часть (по месту его центра поперёк кромки)
    u_c = (px % bw + 0.5 + bx0 - x[mp_]) * ax[mp_] + (px // bw + 0.5 + by0 - y[mp_]) * ay[mp_]
    covered = clamp(We / 2 - np.abs(u_c) + 0.5, 0.0, 1.0)
    spot = clamp(np.floor((u_c + We / 2) / wid).astype(np.intp), 0, nb - 1)
    rows, start = np.unique(ryad_p, return_index=True)
    end_points = np.append(start[1:], len(px))
    n = len(px)

    # --- твёрдое и сырое
    w_podv = (wo * (1.0 - _GRIP * clamp(conv, 0.0, 1.0))).ravel()
    h_pl, w_pl, sch_pl = ho.ravel(), wo.ravel(), clamp(conv, 0.0, 1.0).ravel()
    syroe_pole = h_pl * w_podv
    T = (hard_low.ravel() + h_pl - syroe_pole)[px]
    wet = syroe_pole[px]
    est_syroe = bool(wet.max() > 1e-4) if n else False
    if clean and not est_syroe:
        return None
    K = 2 * BANDS
    ks_lezh = v_ks(Co.reshape(-1, 3)[px]) if Co is not None else np.zeros((n, K))
    w_lezh, sh_lezh = w_pl[px], sch_pl[px]

    # --- нож: зазор, запас, вал
    He = N_[0] * mt if clean else H
    trace = N_[1] * mt
    ridge_full = N_[8] * He * (8.0 * mm * N_[15]) * wid          # объём вала на место кромки: плёнка в `_НОЖ[8]` толщин на длине `_НОЖ[15]` мм
    length_ridge = 8.0 * mm * N_[15]
    E = np.zeros((nb, K + 3))                                 # вал: объём, влажность·объём, схват·объём, К-М·объём
    supply = np.zeros(nb)
    ks_supply = np.zeros((nb, K))
    zapas0 = max(float(H * float(N_[16]) * float(widths) * W * wid), 1e-12)
    hill = np.ones(nb)                                       # краска на ноже — горкой: к бокам кромки её меньше
    if not clean:
        t_k = (np.arange(nb) + 0.5) / nb * 2.0 - 1.0
        hill = 1.0 - N_[20] * flat * t_k * t_k             # на ребре горки нет: краска — на самом ребре
        hill /= hill.mean()
        supply[:] = zapas0 * hill
        shares = np.array([max(float(d_), 0.0) for _, d_ in paints], dtype=np.float64)
        border = np.cumsum(shares / max(shares.sum(), 1e-12))
        whose = np.minimum(np.searchsorted(border, (np.arange(nb) + 0.5) / nb), len(paints) - 1)
        ks_supply = np.stack([v_ks(np.asarray(c, dtype=np.float64)[None, :])[0] for c, _ in paints])[whose]
    slope = N_[13] * mt / mm
    reached_pressure = N_[4] * mt * clamp((p - N_[5]) / (1.0 - N_[5]) / 0.857, 0.0, 1.0) ** 2   # 0,857: полный досяг — при нажиме 0,9
    on_plane = _step((p - N_[9]) / 0.1)
    contact = _step(p / 0.1)                                # едва касаясь, нож кладёт и срезает долей
    gap = He * _gap(p)                                     # под кромкой — плёнка ножа; срезая сырое, нож оставляет ещё и след

    cut = np.zeros(n)
    landed = np.zeros(n)
    ks_landed = np.zeros((n, K))
    w_landed, sch_landed = np.zeros(n), np.zeros(n)
    mixed = np.zeros(n)
    ks_mixed = np.zeros((n, K))
    on_knife = 0.0
    nR = int(rows[-1]) + 1
    flank = np.zeros((2, nR, 6))                                # валик у концов кромки: объём, w·объём, сх·объём, RGB·объём
    taken_supply = 0.0
    sela_posl = np.zeros(nb)
    bead, share_beads, thrown = np.zeros((2, 6)), 1.0 / max(N_[25] * 8.0 * mm, 1.0), np.zeros(nb, dtype=bool)
    stood = np.ones((len(rows), nb), dtype=bool)             # где вал ножа с краской доставал до холста: там нож холста и касался
    bulge = np.zeros(nb) if clean else N_[27] * He * flat * clamp((np.abs(t_k) - N_[28]) / (1.0 - N_[28]), 0.0, 1.0) ** 2
    clods = []                                               # (шаг пути, вал мест кромки, оставленный там комом)
    p0 = 0.0 if clean else N_[21] * N_[3] / (N_[8] * float(hill.max()))   # ненажатый нож: горка стоит под лезвием сама и вершиной как раз достаёт до холста
    shod_b = [[], []]                                        # (ряд, комок 6), оставленный у бока целиком
    B_before = N_[30] * He * (8.0 * mm) ** 2                    # комок у бока, который ещё держит бок лезвия
    Tv = None if clean else hard_low.ravel() + h_pl - syroe_pole     # твёрдое: об него за краем краски стирается комок у бока
    edge_u = np.full((2, nR), np.nan)                        # где поперёк кромки шёл край краски под ножом (нож с краской)
    edges = None
    # опора: нож лежит на вершинах твёрдого не только вдоль кромки, но и подошвой по ходу (`_НОЖ[17]` мм) — в борозду
    # поперёк хода кромка не проваливается
    z_row = np.empty(len(rows))
    for n_r, (i0, i1) in enumerate(zip(start, end_points)):
        Tb = T[i0:i1]
        k = max(1, int(0.15 * len(Tb)))
        z_row[n_r] = float(np.partition(Tb, len(Tb) - k)[len(Tb) - k:].mean())
    halfsole = max(1, int(round(0.5 * N_[17] * 8.0 * mm)))
    z_support = z_row.copy()
    for sdvig in range(1, halfsole + 1):
        z_support[sdvig:] = np.maximum(z_support[sdvig:], z_row[:-sdvig])
        z_support[:-sdvig] = np.maximum(z_support[:-sdvig], z_row[sdvig:])
    if len(z_support) > 2:                                        # на опору нож всходит и сходит с неё полого — на той же длине
        yadro = np.ones(2 * halfsole + 1) / (2 * halfsole + 1)
        z_support = np.convolve(np.pad(z_support, halfsole, mode='edge'), yadro, mode='valid')
    n_r = -1
    for b, i0, i1 in zip(rows, start, end_points):
        m = min(2 * int(b), N - 1)
        j = spot[i0:i1]
        pb = float(p[m])
        pressed = flat * max(min(pb / N_[24], 1.0), p0 * (1.0 + min(pb / N_[24], 1.0))) + (1.0 - flat)                 # слабым нажимом горка краски до холста не дожата: касается её середина
        if not clean:                                        # запас ножа кормит вал
            ur = clamp(supply / (N_[19] * zapas0 * hill), 0.0, 1.0) ** 0.7   # место кромки, где краска на ноже кончается, держит вал тоньше — не обрывом
            reached_would = (N_[8] * He * hill * ur) * pressed >= N_[21] * (gap[m] + bulge * (1.0 - pb))   # вал встаёт там, где полный он до холста дожат
            stood[n_r + 1] = reached_would | (sela_posl > 0.2)
            iya = np.nonzero(stood[n_r + 1])[0]                # край краски под ножом — крайние места кромки, чей вал стоит на холсте
            edges = (int(iya[0]), int(iya[-1])) if len(iya) else None
            need = np.minimum(np.maximum(ridge_full * hill * ur - E[:, 0], 0.0), supply) * (reached_would | (sela_posl > 0.2))   # вал, что уже стоит на холсте, кормится, пока нож его не бросил
            if need.any():
                supply -= need
                E[:, 0] += need
                E[:, 1] += need
                E[:, 3:] += ks_supply * need[:, None]
                taken_supply += float(need.sum())
        Tb, sb = T[i0:i1], wet[i0:i1]
        sela = np.zeros(nb)
        n_r += 1
        z0 = float(z_support[n_r])
        Tm = np.full(nb, -np.inf)
        np.maximum.at(Tm, j, Tb)
        if nb > 2:
            Tm = np.maximum(Tm, np.maximum(np.concatenate([Tm[1:], Tm[-1:]]), np.concatenate([Tm[:1], Tm[:-1]])))
        saturated = np.ones(nb) if clean else np.full(nb, float(clamp(supply.sum() / (N_[19] * zapas0 * nb), 0.0, 1.0)) ** 0.7)    # пустеющий нож кладёт тоньше: зазор держит краска на ноже
        zazor_r = (gap[m] + bulge * (1.0 - pb)) * saturated       # лезвие к концам кромки отогнуто от холста; нажим его распрямляет
        rim = (np.maximum(Tm, z0 - N_[6] * mt * pb) + zazor_r)[j]
        # срез сырого выше кромки
        dolya_p = covered[i0:i1] * contact[m]
        excess = clamp(Tb + sb - rim - trace, 0.0, sb) * dolya_p
        if excess.any():
            cut[i0:i1] = excess
            v_val = excess * (1.0 - on_plane[m])
            on_knife += float((excess - v_val).sum())
            sb = sb - excess
            if v_val.any():
                np.add.at(E, j, np.concatenate([v_val[:, None], (v_val * w_lezh[i0:i1])[:, None], (v_val * sh_lezh[i0:i1])[:, None],
                                                ks_lezh[i0:i1] * v_val[:, None]], axis=1))
        ob = E[:, 0]
        is_ridge = ob > 1e-12
        col_ridge = E[:, 3:] / np.where(is_ridge, ob, 1.0)[:, None]
        # оставшаяся под кромкой сырая плёнка мешается с валом (объём у обоих тот же)
        if is_ridge.any() and sb.any():
            share = N_[12] * clamp(ob / max(ridge_full, 1e-12), 0.0, 1.0)[j] * contact[m] * (sb > 1e-9)
            exchange = share * np.minimum(sb, ob[j] / np.maximum(np.bincount(j, minlength=nb)[j], 1))
            if exchange.any():
                mixed[i0:i1] = exchange / np.maximum(h_pl[px[i0:i1]] - excess, 1e-12)
                ks_mixed[i0:i1] = col_ridge[j]
                np.add.at(E, (j, slice(3, None)), (ks_lezh[i0:i1] - col_ridge[j]) * exchange[:, None])
                col_ridge = E[:, 3:] / np.where(is_ridge, ob, 1.0)[:, None]
        # вал ложится в пустое под кромкой — не глубже досяга
        depth = rim - Tb - sb
        reached = (zazor_r + reached_pressure[m])[j]
        ask = np.maximum(depth, 0.0) * clamp(1.0 - (depth - reached) / max(0.2 * gap[m], 1e-9), 0.0, 1.0) * dolya_p   # глубже досяга краска с кромки до дна не достаёт: низина пуста
        if ask.any() and is_ridge.any():
            film = (ob * min(1.0 / (length_ridge * wid), 1.0))[j]   # краска вала у этого места — плёнкой на длине вала
            lays = np.minimum(ask, film * dolya_p)       # с вала на px холста сходит не больше его доли: пустеющий нож кладёт тоньше, а не обрывом
            if not clean:
                # краска садится там, где вал достаёт до холста: тонкий вал касается только вершин (зазор над ними
                # мал), над низиной висит — край пустеющего ножа рвётся по зерну, а не бледнеет ровной полосой
                lays = lays * _step((film / np.maximum(depth, 1e-12) - N_[21]) / (1.0 - N_[21])) * (reached_would | (sela_posl > 0.2))[j]
            all_total = np.bincount(j, weights=lays, minlength=nb)
            dam = np.minimum(all_total, ob)
            lays = lays * (dam / np.maximum(all_total, 1e-12))[j]
            landed[i0:i1] = lays
            sela = np.bincount(j, weights=lays, minlength=nb) / np.maximum(zazor_r * wid, 1e-12)   # где кромка краску не кладёт (висит над низиной), там и за конец её не выдавливает
            ks_landed[i0:i1] = col_ridge[j]
            w_ridge, sch_ridge = (E[:, 1] / np.where(is_ridge, ob, 1.0)), (E[:, 2] / np.where(is_ridge, ob, 1.0))
            w_landed[i0:i1], sch_landed[i0:i1] = w_ridge[j], sch_ridge[j]
            E *= (1.0 - dam / np.where(is_ridge, ob, 1.0))[:, None]
        if not clean:                                        # место кромки, что клало краску и перестало доставать до холста (нож
            sela_posl = 0.7 * sela_posl + 0.3 * np.minimum(sela, 1.0)   # поднимают), оставляет свой вал на холсте комом
            porog_k = 0.7 * N_[21] * (gap[m] + bulge * (1.0 - pb))
            thrown = (E[:, 0] > 1e-12) & (((sela_posl > 0.2) & ((N_[8] * He * hill * ur) * pressed < porog_k)) | ((E[:, 0] * pressed / (length_ridge * wid) < porog_k) & (supply < 0.02 * zapas0 * hill) & reached_would))
            if thrown.any():
                clods.append((m, np.where(thrown[:, None], E, 0.0)))
                E[thrown] = 0.0
                sela_posl[thrown] = 0.0
        # вал растекается вдоль кромки и выдавливается за её концы
        if nb > 1 and clean:
            stream = N_[10] * (E[:-1] - E[1:])
            E[:-1] -= stream
            E[1:] += stream
        elif nb > 1:                                          # паста течёт вдоль кромки, пока перепад выше её предела текучести, и тем
            various = E[:-1] - E[1:]                              # живее, чем сильнее нажим
            a = np.abs(various[:, :1])
            stream = min(N_[29] * (pb / N_[2]) ** 2, 0.45) * np.maximum(a - N_[22] * ridge_full, 0.0) / np.maximum(a, 1e-30) * various
            E[:-1] -= stream
            E[1:] += stream
        for side, edge in ((0, 0), (1, nb - 1)):
            if clean:
                excess_ridge = max(float(E[edge, 0]) - 0.75 * ridge_full, 0.0)
                d_ = N_[11] * excess_ridge / float(E[edge, 0]) if excess_ridge > 0.0 else 0.0
                if excess_ridge > 0.0:
                    ushlo = E[edge] * d_
                    E[edge] -= ushlo
                    flank[side, int(b), :3] += ushlo[:3]
                    flank[side, int(b), 3:] += from_ks((ushlo[3:] / max(ushlo[0], 1e-30))[None, :])[0] * ushlo[0]
                continue
            if edges is not None:
                # из-под края краски паста уходит за бок по зазору: поток — как куб зазора над холстом у края (над
                # нитью зазор мал — почти не течёт, над ямкой течёт) и квадрат нажима
                edge = edges[side]
                u_k = (edge + side) * wid - We / 2
                edge_u[side, int(b)] = u_k
                kr = j == edge
                zz = float(np.mean(np.maximum(depth[kr], 0.0))) / max(float(gap[m]), 1e-12) if kr.any() else 0.0
                excess_ridge = float(E[edge, 0]) * min(zz, 2.0) ** 3 * float(min(sela[edge], 1.0))
                d_ = min(N_[23] * (pb / N_[2]) ** 2 * excess_ridge / max(float(E[edge, 0]), 1e-30), 0.9)
                if excess_ridge > 0.0:
                    ushlo = E[edge] * d_
                    E[edge] -= ushlo
                    bead[side, :3] += ushlo[:3]
                    bead[side, 3:] += from_ks((ushlo[3:] / max(ushlo[0], 1e-30))[None, :])[0] * ushlo[0]
            if bead[side, 0] > 1e-15:
                # выдавленное за бок — комок пасты: держится за бок ножа и едет с ним по холсту. Холст стирает с него
                # краску вершинами нитей (над низиной комок дна не касается) — валик у бока рвётся по зерну; комок, что
                # перерос удерживаемое ножом, остаётся на холсте целиком и тянется за ножом, — край выпирает
                if edges is None or n_r == len(rows) - 1:
                    shod_b[side].append((int(b), bead[side].copy()))
                    bead[side] = 0.0
                else:
                    sign = 2.0 * side - 1.0
                    qx = min(max(int(np.floor(x[m] + (u_k + sign) * ax[m] - bx0)), 0), bw - 1)
                    qy = min(max(int(np.floor(y[m] + (u_k + sign) * ay[m] - by0)), 0), bh - 1)
                    thread = float(clamp(1.0 - (z0 - Tv[qy * bw + qx]) / (N_[6] * mt), 0.0, 1.0))
                    sled_b = bead[side] * (share_beads * thread)
                    flank[side, int(b)] += sled_b
                    bead[side] -= sled_b
                    if bead[side, 0] * thread * thread > B_before:
                        shod_b[side].append((int(b), bead[side] * (1.0 - N_[31])))
                        bead[side] *= N_[31]

    V = np.zeros(bh * bw)
    V[px] = landed
    # --- валики у боков хода: откосом наружу от конца кромки
    mb = np.minimum(2 * np.arange(nR), N - 1)
    Vv, Ev = np.zeros((bh, bw)), np.zeros((bh, bw, 5))
    inwards = min(mm, We / 8)                                  # валик стоит на краю плёнки: откос начинается чуть внутри кромки (у ребра — у самой кромки)
    for side, sign in ((0, -1.0), (1, 1.0)):
        ob = flank[side, :, 0]
        u_b = sign * (We / 2 - inwards)                         # откуда наружу встаёт валик: у ножа без краски — конец кромки
        if not clean:                                        # у ножа с краской — край краски под ним (где его не было — как в соседнем ряду)
            u_b = edge_u[side]
            is_u = np.nonzero(~np.isnan(u_b))[0]
            u_b = (u_b[is_u[np.searchsorted(is_u, np.arange(nR)).clip(0, len(is_u) - 1)]] if len(is_u) else np.full(nR, sign * We / 2)) - sign * inwards
        v, e = _slope(ob, x[mb] + u_b * ax[mb] - bx0, y[mb] + u_b * ay[mb] - by0, sign * ax[mb], sign * ay[mb],
                      slope if clean else slope * N_[26], bw, bh, flank[side, :, 1:] / np.maximum(ob, 1e-30)[:, None], field)
        Vv, Ev = Vv + v, Ev + e
        if shod_b[side]:                                   # комки: каждый лежит на длине своего размера, откосом кома
            kom_b = np.zeros((nR, 6))
            for ryad_k, B in shod_b[side]:
                size_pre = (float(B[0]) / slope) ** (1.0 / 3.0)       # комок тянется за ножом: толст, где сидел, и сходит на нет по ходу на длине в три своих размера
                ryady_k = ryad_k + np.arange(-max(1, int(round(0.5 * size_pre))), max(2, int(round(3.0 * size_pre))) + 1)
                weight = np.maximum(1.0 - np.where(ryady_k < ryad_k, (ryad_k - ryady_k) / (0.5 * size_pre + 1.0), (ryady_k - ryad_k) / (3.0 * size_pre + 1.0)) ** 2, 0.0) ** 2
                ok_k = (ryady_k >= 0) & (ryady_k < nR)
                kom_b[ryady_k[ok_k]] += (weight / weight.sum())[ok_k, None] * B[None, :]
            ob = kom_b[:, 0]
            v, e = _slope(ob, x[mb] + u_b * ax[mb] - bx0, y[mb] + u_b * ay[mb] - by0, sign * ax[mb], sign * ay[mb],
                          slope, bw, bh, kom_b[:, 1:] / np.maximum(ob, 1e-30)[:, None], field)
            Vv, Ev = Vv + v, Ev + e
    # --- ком: где нож оторван, вал остаётся на холсте
    on_canvas = np.ones(nb, dtype=bool) if clean else sela_posl > 0.2      # вал мест, что холста не касались, и бусины у боков нож с краской унёс на себе
    carried = 0.0 if clean else float(E[~on_canvas, 0].sum() + bead[:, 0].sum())
    clods.append((min(2 * int(rows[-1]) + 1, N - 1), E * on_canvas[:, None]))
    uk = (np.arange(nb) + 0.5) * wid - We / 2
    share_frac = max(1, int(round(wid / 0.5)))
    uklon_k = slope if clean else 2.0 * ridge_full * float(hill.max()) / wid / field ** 2 / share_frac   # ком — вал, как стоял перед кромкой: где его больше, там длиннее
    for mk, Ek in clods:
        if Ek[:, 0].sum() <= 1e-12:
            continue
        ob = Ek[:, 0] / wid
        fields = np.concatenate([Ek[:, 1:3], from_ks(Ek[:, 3:] / np.maximum(Ek[:, :1], 1e-30)) * Ek[:, :1]], axis=1) / np.maximum(Ek[:, :1], 1e-30)
        for dolya_m in ((np.arange(share_frac) + 0.5) / share_frac - 0.5):
            v, e = _slope(ob * wid / share_frac, x[mk] + (uk + dolya_m * wid) * ax[mk] - bx0, y[mk] + (uk + dolya_m * wid) * ay[mk] - by0,
                          np.full(nb, tx[mk]), np.full(nb, ty[mk]), uklon_k, bw, bh, fields, field)
            Vv, Ev = Vv + v, Ev + e
    if Vv.any():
        for _ in range(max(1, int(round(mm * mm)))):            # откос оплывает на длине в мм, а не в px
            Vv, Ev = _smooth(Vv), _smooth(Ev)
        if not clean:                                        # паста стоит тупым краем: тоньше следа ножа не растекается — подошва откоса подбирается в него
            thin_factor = Vv < trace
            if thin_factor.any() and (~thin_factor).any():
                k = float(Vv.sum()) / max(float(Vv[~thin_factor].sum()), 1e-30)
                Ev = np.where(thin_factor[:, :, None], 0.0, Ev * k)
                Vv = np.where(thin_factor, 0.0, Vv * k)
    # --- поля ответа
    h1 = h_pl.copy()
    h1[px] -= cut
    share_wet = np.ones(bh * bw)                               # что осталось от сырой доли: срезано только подвижное
    share_wet[px] = np.where(wet > 1e-12, 1.0 - cut / np.maximum(wet, 1e-12), 1.0)
    w1 = np.where(h1 > 1e-12, w_pl * h_pl * share_wet / np.maximum(h1, 1e-12), 0.0)
    sh1 = np.where(h1 > 1e-12, sch_pl, 0.0)
    c_ = np.zeros((bh * bw, 3))
    c_[px] = from_ks(ks_landed)
    wV, shV = np.zeros(bh * bw), np.zeros(bh * bw)
    wV[px], shV[px] = w_landed, sch_landed
    Vv_pl, Ev_pl = Vv.ravel(), Ev.reshape(-1, 5)
    all_area = V + Vv_pl
    exists = all_area > 1e-12
    znam = np.where(exists, all_area, 1.0)
    c_ = (c_ * V[:, None] + Ev_pl[:, 2:]) / znam[:, None]
    wV = (wV * V + Ev_pl[:, 0]) / znam
    shV = (shV * V + Ev_pl[:, 1]) / znam
    dolya_m = np.zeros(bh * bw)
    c_m = np.zeros((bh * bw, 3))
    dolya_m[px] = clamp(mixed, 0.0, 1.0)
    c_m[px] = from_ks(ks_mixed)
    touch_map = np.zeros(bh * bw)
    touch_map[px] = contact[np.minimum(2 * ryad_p, N - 1)] * covered * stood[np.searchsorted(rows, ryad_p), spot]
    kind = lambda a: a.reshape(bh, bw)   # noqa: E731
    return dict(h=kind(h1), w=kind(clamp(w1, 0.0, 1.0)), sch=kind(clamp(sh1, 0.0, 1.0)), V=kind(all_area), c_=c_.reshape(bh, bw, 3), wV=kind(wV), shV=kind(shV),
                mixed=kind(dolya_m), c_meshano=c_m.reshape(bh, bw, 3), touch=kind(touch_map), removed=float(cut.sum()), on_knife=on_knife,
                syroe=kind(syroe_pole) if est_syroe else None, supply=float(supply.sum()) + carried)
