"""Набор краски: раскладка красок по гребням, неровный набор, прожилки, тонкие места."""
import numpy as np

from .fast import clamp

from .numbers import _VEIN_SPOTS, _HATCHLINE
from .path import _window
from .strands import _window_along, _noise

MIXED_IN = 'mixed'     # Нт-5: раскладка набора — краски смешаны на кисти до хода, каждый волосок несёт смесь по долям


def mix_in(paints):
    """Нт-5, раскладка 'намешано': краски набора, размешанные на кисти, -> одна краска (список из одной пары, доля 1).
    Цвет — смесь пигментов по долям тем же счётом, что `краска.смешать` (Кубелка — Мунк: K и S красок складываются по
    долям); для двух красок — ровно `смешать(a, b, доля_b)`. Вид — по долям, как у набора (`инструмент._с_видом`:
    мутность — средняя по долям). Медиум (`краска.МЕДИУМ`, без пигмента) в цвет не идёт — разбавляет: цвет — смесь
    остальных по их долям, мутность ниже на его долю; набор из одних медиумов — медиум."""
    from .paint import v_ks, from_ks
    if len(paints) <= 1:
        return paints
    medium = getattr(paints, 'without_pigment', None) or (False,) * len(paints)
    shares = np.array([0.0 if m_ else d_ for (_, d_), m_ in zip(paints, medium)], dtype=np.float64)
    if shares.sum() <= 0.0:                                # одни медиумы: бесцветная плёнка, как один медиум
        color, shares = np.asarray(paints[0][0], np.float64), None
    else:
        shares = shares / shares.sum()
        ks = sum(d_ * v_ks(np.asarray(c, np.float64)) for (c, _), d_ in zip(paints, shares))
        color = from_ks(ks)
    if hasattr(paints, 'turbidity'):                       # не кроющая в наборе: та же средняя мутность (`_с_видом`)
        result = type(paints)([(color, 1.0)])
        result.turbidity = paints.turbidity
        if shares is None:
            result.medium = True
        return result
    return [(color, 1.0)]


def _layout(paints, layout, with_, Nc, ds_k, rng, thick=0.0, width_bands=None):
    """Какая краска на каком гребне в каждой точке пути: номера (Nc, nr).

    густо — насколько краска густая (0..1): густая с гребня на гребень по кисти не переползает,
    граница полос стоит на своём волоске весь мазок; у жидкой она плывёт вдоль хода."""
    n = len(paints)
    nr = with_.nr
    if n == 1:
        return np.zeros((Nc, nr), dtype=np.intp)
    shares = np.array([d_ for _, d_ in paints])
    W = with_.W
    if layout == 'mixture':
        # волоски несут случайную из красок по долям; соседние чаще одну
        indexes = np.empty(nr, dtype=np.intp)
        indexes[0] = rng.choice(n, p=shares)
        for k in range(1, nr):
            indexes[k] = indexes[k - 1] if rng.random() < 0.55 else rng.choice(n, p=shares)
        return np.broadcast_to(indexes, (Nc, nr))
    if layout == 'tip':
        # первая краска — на всей кисти; остальные набраны углом: только с одного края
        sign = 1.0 if rng.random() < 0.5 else -1.0
        spot = (sign * with_.center / W + 0.5)                    # 0 — «тот» край, 1 — дальний
        edge = np.cumsum(shares[:0:-1])[::-1] if n > 1 else np.zeros(0)
        stroke_t = _noise(rng, Nc, n - 1, 90.0 / ds_k) * 0.035
        borders = np.concatenate([edge[None, :] + stroke_t + 0.03 * rng.standard_normal(n - 1)[None, :],
                                  np.zeros((Nc, 1))], axis=1)   # убывают: [доля 2..n, доля 3..n, ..., 0]
        indexes = np.zeros((Nc, nr), dtype=np.intp)
        for q in range(1, n):
            indexes[spot[None, :] < borders[:, q - 1:q]] = q
        return indexes
    if layout not in ('bands', 'row'):
        raise ValueError(f"раскладка: 'полосы', 'ряд', 'смесь', 'кончик' или {MIXED_IN!r}")
    # полосы поперёк кисти: в случайном порядке ('полосы') или в заданном, слева направо по ходу ('ряд');
    # границы неровные и плывут вдоль мазка
    if width_bands:
        # п. 13: кисть набрана не по разу каждой краской, а мелко — краски лежат на ворсе полосками заданной ширины
        # (px холста), чередуясь; ширина полоски гуляет, у краски с меньшей долей полоски уже. Граница стоит на своём
        # гребне весь мазок (густая краска по ворсу не ползёт); рвётся полоска вдоль хода — в `_набор` (`кусок`)
        indexes = np.empty(nr, dtype=np.intp)
        q = int(rng.choice(n, p=shares / shares.sum())) if layout == 'bands' else n - 1
        edge = -W / 2
        until = edge + width_bands * n * shares[q] / shares.sum() * float(np.exp(0.35 * rng.standard_normal())) * rng.uniform(0.3, 1.0)
        for k in np.argsort(with_.center):
            while with_.center[k] > until:
                q = (q + (1 + int(rng.integers(0, n - 1)) if layout == 'bands' and n > 2 else 1)) % n if layout == 'bands' else (q - 1) % n
                until += max(width_bands * n * shares[q] / shares.sum() * float(np.exp(0.35 * rng.standard_normal())), 1.0)
            indexes[k] = q
        return np.broadcast_to(indexes, (Nc, nr))
    poryadok = rng.permutation(n) if layout == 'bands' else np.arange(n)[::-1]
    borders = np.cumsum(shares[poryadok])[:-1]
    borders = borders[None, :] + _noise(rng, Nc, n - 1, 110.0 / ds_k) * (0.05 * (1.0 - thick)) \
        + 0.03 * rng.standard_normal(n - 1)[None, :]
    spot = with_.center / W + 0.5 + 0.02 * rng.standard_normal(nr)
    band = (spot[None, :, None] > borders[:, None, :]).sum(axis=2)
    return poryadok[band]


def _convergence_along(sc, a, b, rim):
    """К7б: доля хода sc, где краски пряди нет, — от a до b (b = inf — до конца хода), со сходом на длине кромка (px)
    на каждом краю, серединой там, где был бы срез. Разность двух гладких ступеней: площадь — ровно b − a, и разрыв
    короче кромки до полной соседней краски не доходит, а редеет. a, b — числа или по гребням (nr,): ответ (Nc, nr)."""
    h = 0.5 * max(float(rim), 1e-6)
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    s = np.asarray(sc, dtype=np.float64).reshape((-1,) + (1,) * max(a.ndim, b.ndim))

    def grade(x):                                           # гладкая ступень 0→1 на [−h, h]
        t = clamp((x + h) / (2.0 * h), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    return grade(s - a) - grade(s - b)


def _hatchline(with_, sc, rng, W, threshold, vnutri_k=None):
    """Тонкое место гребня (п. 2г): запас пустеет и возвращается на длине 0,35 ширины (не короче 9 px) — штрих вдоль
    хода, 0..1 по (Nc, nr). Сытая кисть у самого входа кроет: первые 3–6 px тонкого места нет. Крайние гребни —
    отдельно (`_край`)."""
    Nc = len(sc)
    shag_k = max(float(sc[1] - sc[0]), 1e-3) if Nc > 1 else 2.0
    if vnutri_k is None:
        vnutri_k = with_.dist * W / 2 < W / 2 - 3.0
    hatchline = clamp((_noise(rng, Nc, with_.nr, max(0.35 * W, 9.0) / shag_k) - threshold) / _HATCHLINE[1], 0.0, 1.0)
    return hatchline * hatchline * (3.0 - 2.0 * hatchline) * vnutri_k[None, :] * clamp((sc - 3.0) / 3.0, 0.0, 1.0)[:, None]


def _pick(band, with_, path, ic, p, rng, W, n, shares, rng_d, piece=None, consumption=None):
    """Как густые несмешанные краски набраны на кисть (версия 3, п. 2в). Краски взяты с палитры рядом и не
    размешаны: у прядей одной полосы запас разный, узкая полоса кончается раньше удара или рвётся (её место
    занимает соседняя краска или борозда до лежащего слоя); в прядях есть гребни соседней краски — прожилки;
    слой гребня вдоль хода то толще, то тоньше. На дуге снаружи слой тоньше и рвётся раньше, внутри гуще.
    П. 2г: прожилка — в главной полосе (краска с наибольшей долей в вызове, от 45 %) и уже у входа; тонкое
    место — штрих. доли — доли красок из вызова.

    полоса — номер краски на каждом гребне в начале мазка. Ответ, всё (Nc, nr), кроме соседа:
    жилка — насколько гребень кладёт соседнюю краску вместо своей; сосед — её номер (nr,);
    обрыв — 1, где гребень кладёт, 0 — где его краска кончилась и под ним борозда; тонко — множитель слоя.
    К7б: прядь кончается не срезом поперёк хода, а сходом: краски на волосе становится меньше на той длине, на которой
    пустеющий слой тоньшает (конец запаса — 0,5 ширины, разрыв — край `редеет`, 0,3 ширины; комок — 0,3 его длины), и
    соседняя краска (или борозда) входит по мере того, как своя тает. Сход стоит серединой там, где был срез (`_сход_по`):
    соседней краски в куске столько же, у каждого гребня свой край — по его запасу."""
    nr, ns = with_.nr, with_.ns
    Nc = len(ic)
    s0 = path['s'][int(np.argmax(p > 0.02))]
    sc = path['s'][ic] - s0                                   # px пути от касания
    L = max(float(sc[-1]), 1.0)
    shag_k = max(float(sc[1] - sc[0]), 1e-3) if Nc > 1 else 2.0
    # соседние краски слева и справа: прожилка — чаще ближней
    lev = np.full(nr, -1)
    is_right = np.full(nr, -1)
    len_ = np.full(nr, 1e9)
    dp = np.full(nr, 1e9)
    for r in range(nr):
        i = np.nonzero(band[:r] != band[r])[0]
        if len(i):
            lev[r], len_[r] = band[i[-1]], with_.center[r] - with_.center[i[-1]]
        i = np.nonzero(band[r + 1:] != band[r])[0]
        if len(i):
            is_right[r], dp[r] = band[r + 1 + i[0]], with_.center[r + 1 + i[0]] - with_.center[r]
    vl = np.where(lev >= 0, np.exp(-len_ / (0.3 * W)), 0.0)
    vp = np.where(is_right >= 0, np.exp(-dp / (0.3 * W)), 0.0)
    neighbour_idx = np.where(rng.random(nr) * (vl + vp) < vl, lev, is_right)
    neighbour_idx = np.where(neighbour_idx >= 0, neighbour_idx, band)
    width_half = np.array([2.0 * with_.halfwidth[band == q].sum() for q in range(n)]) / W
    narrow_band = width_half[band] < 0.15
    # дуга: + — внутренняя сторона (гребень сдвинут к центру поворота)
    ds = path['ds']
    kr = _window(np.gradient(path['stroke_t'], ds), int(0.5 * W / ds))
    kr_sr = float(np.mean(kr[p > 0.1])) if (p > 0.1).any() else 0.0
    inwards = kr[ic][:, None] * with_.center[None, :]
    # слой гребня вдоль хода: запас на прядях лежит неровно
    # у входа кисть сыта и кроет; неровность запаса проступает, когда краска с гребней сходит
    convergence = (0.6 + 0.4 * clamp(sc / (3.0 * W), 0.0, 1.0))[:, None]
    thin_factor = 1.0 + convergence * (0.40 * _noise(rng, Nc, ns, W / shag_k)[:, with_.strand] + 0.28 * _noise(rng, Nc, nr, 0.4 * W / shag_k))
    thin_factor *= clamp(1.0 + 1.0 * inwards, 0.55, 1.45)
    # на сколько хватает краски полосы у каждой пряди, px
    u = rng.random(ns)[with_.strand]
    length = np.where(narrow_band, W * (0.6 + 1.6 * u), W * (3.0 + 6.0 * u)) * np.exp(0.15 * rng.standard_normal(nr))
    length *= clamp(1.0 + 2.5 * kr_sr * with_.center, 0.35, 1.3)
    # К7б: своя краска гребня сходит на той же длине, на которой пустеющий слой тоньшает (0,5 ширины), серединой — у конца запаса
    skip = _convergence_along(sc, length, np.inf, 0.5 * W)
    thin_factor *= clamp((length[None, :] - sc[:, None]) / (0.5 * W), 0.3, 1.0)     # пустея, слой тоньше
    # прядь рвётся: узкая полоса где угодно, широкая — когда сытость у входа прошла (больше ширины хода)
    thins = np.zeros((Nc, nr))
    for q in range(ns):
        owns = np.nonzero(with_.strand == q)[0]
        narrow_any = narrow_band[owns].any()
        s_kakogo = 0.15 * L if narrow_any else max(0.15 * L, 1.2 * W)
        if s_kakogo >= 0.8 * L:
            continue
        for _ in range(rng.poisson((0.8 * L - s_kakogo) / (2.0 * W) * (0.7 if narrow_any else 0.3))):
            a = rng.uniform(s_kakogo, 0.8 * L)
            b = min(a + W * rng.uniform(0.15, 0.6), L - 0.3 * W)
            for r in owns:                                    # гребни пряди рвутся не по линейке
                ar, br = a + rng.normal(0.0, 0.12 * W), b + rng.normal(0.0, 0.12 * W)
                skip[:, r] = np.maximum(skip[:, r], _convergence_along(sc, ar, br, 0.3 * W))   # К7б: сходит на краю `редеет`
                thins[:, r] = np.maximum(thins[:, r], _window_along(sc, ar - 0.35 * W, br + 0.15 * W, 0.3 * W))
    thin_factor *= 1.0 - 0.75 * thins                              # к разрыву слой тоньше: сквозь него лежащее
    # где краски нет: у одних прядей соседняя полоса занимает место, у других открывается борозда
    groove = (rng.random(ns) < 0.4)[with_.strand]
    break_ = 1.0 - skip * groove[None, :]
    vein_share = skip * (~groove)[None, :]
    if piece:
        # п. 13б: у кисти, набранной комками, запас пряди кончается не разом на весь остаток хода (нить соседней краски
        # или борозда до конца удара), а комками: за своей длиной комки пряди мельче и реже (ниже)
        break_, vein_share = np.ones((Nc, nr)), np.zeros((Nc, nr))
        # п. 13: краска полосы лежит на ворсе комками, а не ровным слоем по всей длине волоса: комок сошёл на холст —
        # гребень кладёт то, что под ним (краску, набранную раньше, — соседнюю) или ничего (борозда до лежащего слоя),
        # пока по волосу не подошёл следующий. Комок — на всех гребнях своей полосы (п. 13б), у каждого гребня свой край:
        # кусок краски в следе рваный. Длина куска `кусок` (px холста) — в среднем, при обычном нажиме: комок сходит
        # по отданной краске (`расход` — что кисть отдала к шагу, px пути обычной руки), лёгкая рука тянет его дольше
        stroke_t = sc if consumption is None else consumption
        Lh = max(float(stroke_t[-1]), 1.0)
        rim = 0.3 * piece                                  # К7б: комок сходит на трети своей длины, а не срезом
        r = 0
        while r < nr:
            # п. 13б: комок сидит на всей ширине своей полосы — на всех её гребнях подряд
            together = 1
            while r + together < nr and band[r + together] == band[r]:
                together += 1
            # комки полосы вдоль волоса: начало и длина каждого; длина — сколько в комке краски (в среднем `кусок`)
            clumps = []
            a = -piece * rng.uniform(0.0, 1.5)
            enough = float(np.interp(float(np.mean(length[r:r + together])), sc, stroke_t))   # где запас полосы на исходе
            while a < Lh:
                little = float(clamp((a - enough) / (4.0 * piece), 0.0, 1.0))
                exists = piece * float(np.exp(0.5 * rng.standard_normal())) * (1.0 - 0.45 * little)
                clumps.append((a, exists, rng.random() < 0.5))
                a += exists + piece * rng.uniform(0.25, 1.1) * float(np.exp(0.4 * rng.standard_normal())) * (1.0 + 0.8 * little)
            # край комка у каждого гребня свой, спереди и сзади: комок — капля, к бокам полосы короче, лежит на ворсе
            # косо, и каждый гребень несёт свою долю — больше или меньше соседа; крайнему гребню достаётся не всякий комок
            nk = len(clumps)
            across = (with_.center[r:r + together] - with_.center[r:r + together].mean()) / max(with_.halfwidth[r:r + together].sum(), 1e-6)   # −1…1
            shorter = 0.5 * (1.0 - np.sqrt(clamp(1.0 - 0.8 * across ** 2, 0.0, 1.0)))[None, :] * np.array([e_ for _, e_, _ in clumps])[:, None]
            askew = rng.normal(0.0, 0.18 * piece, (nk, 2, 1)) * across[None, None, :]
            before = shorter + askew[:, 0] + rng.normal(0.0, 0.10 * piece, (nk, together))
            rear = -shorter + askew[:, 1] + rng.normal(0.0, 0.10 * piece, (nk, together))
            past = np.zeros((nk, together), dtype=bool)
            if together > 2:
                past[:, [0, -1]] = rng.random((nk, 2)) < 0.2
            for i, j in enumerate(range(r, r + together)):
                end_before = -1e9
                for k, (a, exists, slit) in enumerate(clumps):
                    if past[k, i]:
                        continue
                    start_idx = a + before[k, i]
                    kon = max(a + exists + rear[k, i], start_idx + 0.35 * piece)
                    if start_idx - end_before > 0.0 and end_before > -1e8:
                        w = _convergence_along(stroke_t, end_before, start_idx, rim)
                        if slit:
                            break_[:, j] = break_[:, j] * (1.0 - w)
                        else:
                            vein_share[:, j] = np.maximum(vein_share[:, j], w)
                    end_before = max(kon, end_before)
                if end_before > -1e8 and end_before < Lh:
                    w = _convergence_along(stroke_t, end_before, np.inf, rim)
                    if clumps[-1][2]:
                        break_[:, j] = break_[:, j] * (1.0 - w)
                    else:
                        vein_share[:, j] = np.maximum(vein_share[:, j], w)
            r += together
    # прожилки (п. 2г): краска на кисти не размешана ещё до касания — гребень соседней краски кладёт её с первого
    # пикселя, а не когда своя сошла. У одних прядей примеси почти нет, у других до половины гребней. Прожилка
    # тянется вдоль хода (не короче четырёх своих ширин), начало и конец сходят на нет — на четверти её длины (К7б: не 3 px); потом гребень опять свой
    # в полосе уже трёх гребней чужой гребень или тонкое место — уже разрыв полосы (он считается выше)
    ridges = np.array([np.count_nonzero(band == q) for q in range(n)])[band]
    wide = ridges >= 3
    vnutri_k = (with_.dist * W / 2 < W / 2 - 3.0) & wide        # не у самого края кисти: край — в `_край`
    # прожилки — в главной полосе (краска, которой в вызове больше всех и не меньше 45 % кисти): она набрана
    # поверх прежних красок, и те в ней остались. Прожилка — в гребень (до 3,6 px), не у самого края кисти
    main = (band == int(np.argmax(shares))) & (max(shares) >= 0.45)
    good = (neighbour_idx != band) & (2.0 * with_.halfwidth <= 3.6) & vnutri_k & main
    # краски набраны рядом: чужого больше у границы полос, к середине широкой полосы — меньше
    # (на втором-третьем гребне от неё; сам пограничный гребень чужим — это уже ступенька границы)
    to_gr = np.minimum(len_, dp)
    u_granicy = np.where(to_gr < 3.5, 0.04, np.exp(-np.maximum(to_gr - 7.0, 0.0) / (0.12 * W)))
    neighbour_idx = np.where(len_ < dp, lev, is_right)
    neighbour_idx = np.where(neighbour_idx >= 0, neighbour_idx, band)
    # у одних прядей примеси почти нет, у других до половины гребней; какие гребни — решает место у границы
    admixture = 0.6 * rng.random(ns) ** 1.5
    how_much = sum(int(np.floor(admixture[q] * np.count_nonzero((with_.strand == q) & good) + rng.random())) for q in range(ns))
    owns = np.nonzero(good)[0]
    veins = []
    if len(owns):
        weight = u_granicy[owns] / u_granicy[owns].sum()
        # в главной полосе чужой гребень есть всегда: чистой полосы с палитры не набрать
        n_pr = min(how_much, len(owns))
        veins = [int(r) for r in rng.choice(owns, size=max(n_pr, 1), replace=False, p=weight)]
        if piece:
            veins = []                                         # п. 13б: чужую краску в полосе несут комки, нитью во весь ход она не идёт
    else:
        n_pr = 0
    for i, r in enumerate(veins):
        sh_ = 2.0 * with_.halfwidth[r]
        # гребень набрал чужую краску до касания: прожилка чаще идёт от самого входа
        s_vhoda = i >= n_pr or rng.random() < 0.65
        a = -rng.uniform(0.0, 0.2 * W) if s_vhoda else rng.uniform(0.0, 0.9 * W)
        while a < L:
            dl_zh = max(4.0 * sh_, W * (rng.uniform(0.6, 1.4) if s_vhoda else rng.uniform(0.3, 1.0)))
            vein_share[:, r] = np.maximum(vein_share[:, r], _convergence_along(sc, a, a + dl_zh, 0.25 * dl_zh))   # К7б: чужая на гребне кончается сходом
            a += dl_zh + W * rng.uniform(0.6, 2.5)
            s_vhoda = False
    # тонкое место (п. 2г): запас гребня пустеет и возвращается на длине хода, а не в одном пикселе — слой
    # сходит почти на нет штрихом вдоль хода, и сквозь него видно лежащее. Крайние гребни — отдельно (`_край`)
    thin_factor = clamp(thin_factor, 0.08, 1.5) * (1.0 - _HATCHLINE[2] * _hatchline(with_, sc, rng, W, _HATCHLINE[0], vnutri_k))
    return clamp(vein_share, 0.0, 1.0), neighbour_idx, break_, thin_factor, None if piece else _veins_along_spot(band, with_, sc, rng_d, W, n, main, wide)


def _veins_along_spot(band, with_, sc, rng, W, n, main, wide):
    """Прожилка и тонкое место в часть гребня (версия 3, п. 2д). У узкой кисти на полосу два-три гребня, и чужой
    гребень целиком — уже разрыв полосы; в боковой полосе широкой кисти то же. Здесь прожилка соседней краски
    занимает 1,2–2,6 px поперёк (часть гребня), идёт вдоль хода как у широкой кисти (чаще от самого входа) и лежит
    в ближней к соседке трети полосы, не вплотную к границе; тонкое место — штрих в 1–1,8 px поперёк. Берутся
    полосы шире 5 px, кроме главной полосы широкой кисти (её прожилки — целым гребнем, в `_набор`); крайние 2 px
    кисти — дело `_край`. Ответ: (прожилка (Nc, nm), номер её краски (nm,), тонкое место (Nc, nm)) или None."""
    Nc, nm = len(sc), with_.nm
    L = max(float(sc[-1]), 1.0)
    vein_map = np.zeros((Nc, nm))
    whose = np.zeros(nm, dtype=np.intp)
    thin_map = np.zeros((Nc, nm))
    exists = False

    def across(u0, sh_):
        z = clamp((with_.u - u0) / 0.5 + 0.5, 0.0, 1.0) * clamp((u0 + sh_ - with_.u) / 0.5 + 0.5, 0.0, 1.0)
        return z * z * (3.0 - 2.0 * z)

    for q in range(n):
        owns = np.nonzero(band == q)[0]
        if len(owns) == 0:
            continue
        lev, is_right = float((with_.center - with_.halfwidth)[owns[0]]), float((with_.center + with_.halfwidth)[owns[-1]])
        a, b = max(lev, -W / 2 + 2.0), min(is_right, W / 2 - 2.0)
        if is_right - lev <= 5.0 or b - a < 2.5:
            continue
        if main[owns].any() and wide[owns].all() and len(owns) >= 4:
            continue                                          # главная полоса широкой кисти: прожилки целым гребнем
        neighbour_list = [(int(band[owns[0] - 1]), -1)] if owns[0] > 0 else []
        neighbour_list += [(int(band[owns[-1] + 1]), 1)] if owns[-1] < len(band) - 1 else []
        if neighbour_list and (main[owns].any() or rng.random() < _VEIN_SPOTS[0]):
            kr, side = neighbour_list[int(rng.integers(len(neighbour_list)))]
            sh_ = float(clamp(rng.uniform(0.15, 0.25) * (is_right - lev), 1.0, 2.6))
            indent = rng.uniform(1.0, max(0.4 * (b - a) - sh_, 1.0 + 1e-6))
            u0 = (lev + indent) if side < 0 else (is_right - indent - sh_)
            u0 = float(clamp(u0, a, max(b - sh_, a)))
            window_u = across(u0, sh_)
            # в главной полосе прожилка чаще идёт от самого входа (как у широкой кисти), в боковой — короче и реже от входа
            s_vhoda = rng.random() < (0.65 if main[owns].any() else 0.3)
            x = -rng.uniform(0.0, 0.2 * W) if s_vhoda else rng.uniform(0.0, 0.9 * W)
            while x < L:
                len_ = max(4.0 * sh_, W * (rng.uniform(0.6, 1.4) if s_vhoda and main[owns].any() else rng.uniform(0.3, 0.9)))
                vein_map = np.maximum(vein_map, _convergence_along(sc, x, x + len_, 0.25 * len_)[:, None] * window_u[None, :])   # К7б: сходом
                x += len_ + W * rng.uniform(0.6, 2.5)
                s_vhoda = False
            whose[window_u > 0] = kr
            exists = True
        if not (wide[owns].all() and len(owns) >= 3):
            # тонкое место: у полосы в два-три гребня — часть гребня по ширине и часть хода
            x = rng.uniform(4.0, 4.0 + _VEIN_SPOTS[1] * W)
            while x < L:
                sh_ = rng.uniform(1.0, 1.8)
                len_ = max(0.35 * W, 6.0) * rng.uniform(0.7, 1.5)
                u0 = rng.uniform(a, max(b - sh_, a + 1e-6))
                thin_map = np.maximum(thin_map, _window_along(sc, x, x + len_, 2.0)[:, None] * across(u0, sh_)[None, :])
                x += len_ + rng.uniform(0.5, 1.0) * _VEIN_SPOTS[1] * W
                exists = True
    return (vein_map, whose, thin_map) if exists else None
