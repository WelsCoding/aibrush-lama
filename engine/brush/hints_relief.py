"""v4, М-2 (`ТРЕБОВАНИЯ_палитра.md`, РЕШЕНИЕ DEN 18.11 21:09 +04 «да»): подсказки про рельеф — счёт по слоям холста.

Читает толщину и покрытие слоёв и тон холста без света — только на границе, где холст досчитан (`х.сохранить`,
`х.закрыть`), и только слои, в которые с прошлого счёта легли мазки; на мазке нового счёта по пикселям нет. Факты
(спецификация — `проверка/КАРТА_АБ_подсказки.md`, «Б», строки С10–С12):

    С10 «толстый слой»      — слой там, где под ним лежат нижние, по медиане толще их суммы в `ТОЛЩЕ_В` раз и больше;
    С11 «валы по границам»  — гребни рельефа слоя (выше соседей на `ВАЛ_ГРЕБЕНЬ` его средней толщины) в полосе
                              ±`ВАЛ_ПОЛОСА_ММ` у границ тона занимают долю места в `ВАЛ_ВО_СКОЛЬКО` раз больше, чем в теле;
    С12 «пастозно»          — у объекта (без пометок — у слоя) толщина его слоёв от `ПАСТОЗНО_ММ` на `ПАСТОЗНО_ДОЛЯ`
                              площади и больше.

Пороги — замером (сдача `проверка/СДАЧА_v4_М-2+М-4.md`)."""

import numpy as np

TOLSHCHE_V = 4.0            # С10: пастозная по протирке ×4,5–6,2; обычная по протирке ×2,4–2,5; пастозная жидкая ×2,5
THICKER_LOW_MM = 0.01      # С10: нижние тоньше — отношение не считается (почти голый грунт)
THICKER_SPOTS = 0.25       # С10: нижние лежат хотя бы под четвертью места слоя
RIDGE_RIDGE = 0.3        # С11: гребень — выше обоих соседей (на 0,75 и 1,5 мм поперёк) на эту долю средней толщины слоя
RIDGE_BAND_MM = 2.0      # С11: полоса у границ тона, ± мм
VAL_PEREPAD = 24.0       # С11: граница тона — перепад L на 4 мм (прищур 1 мм клетки, как `края` у `х.виды`)
RIDGE_IN_HOW_MUCH = 2.0     # С11
RIDGE_MIN = 0.05           # С11: гребней в полосе — не меньше 5 % её места
RIDGE_VISIBLE = 0.25         # С11: слой, укрытый слоями выше больше чем на 3/4 своего места, — не считается
IMPASTO_MM = 0.3        # С12: толще любой одной «обычной» (у кисти 80 px p90 0,24 мм)
IMPASTO_SHARE = 0.25     # С12
PX_ON_MM = 4.0           # холст без px_на_мм — считать так


def _cells(a, k):
    from .eye import _cells as k_
    return k_(np.asarray(a, np.float32), k) if k > 1 else np.asarray(a, np.float32)


def _ridges(h, d):
    """Насколько точка выше обоих соседей на расстоянии d (по x или по y — где больше); за краем — сама точка."""
    result = None
    for axis in (0, 1):
        p_ = np.pad(h, [(d, d) if i == axis else (0, 0) for i in (0, 1)], mode='edge')
        forward = np.take(p_, range(2 * d, p_.shape[axis]), axis)
        back_idx = np.take(p_, range(0, p_.shape[axis] - 2 * d), axis)
        a = np.minimum(h - forward, h - back_idx)
        result = a if result is None else np.maximum(result, a)
    return result


def _expand(m_, r):
    """Маска, расширенная кругом радиуса r клеток."""
    p_ = np.pad(m_, r)
    result = np.zeros_like(p_)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy * dy + dx * dx <= r * r:
                result |= np.roll(np.roll(p_, dy, 0), dx, 1)
    return result[r:-r, r:-r]


def _borders_tone(h_, cell, ppm, covers):
    """Клетки (`клетка` px) у границ тона: перепад прищуренного L ≥ `ВАЛ_ПЕРЕПАД`, расширенный на полосу. Граница краски
    с голым грунтом (кромка пятна) — не граница цвета двух красок: в счёт идут только клетки, вокруг которых на 4 клетки
    краска есть везде (`кроет` — наибольшее покрытие по слоям)."""
    from .eye import oklab, _L, _srgb, _blur, _edges
    rice = np.asarray(h_._picture(False, None, None, 0.0, None), np.float32)   # не вывод: С4 его не считает
    lin = np.stack([_cells(rice[..., i], cell) for i in range(3)], -1)
    L = _blur(_L(oklab(_srgb(lin))[..., 0]).astype(np.float32), 2)
    tone_drop = _edges(L, VAL_PEREPAD)[0]
    bare = covers[:L.shape[0], :L.shape[1]] <= 0.5
    edge = (tone_drop >= VAL_PEREPAD) & ~_expand(bare, 4)
    r = max(1, int(round(RIDGE_BAND_MM * ppm / cell)))
    return _expand(edge, r) if edge.any() else edge


def count(h_, layers, subjects):
    """Факты рельефа для слоёв `слои` (имена) и объектов `объекты` ({ключ: (слои объекта, клетки — множество номеров
    y·100000 + x клеток `КЛЕТКА`)}). Ответ — [(вид, ключ, факт, инструменты)]."""
    from .eye import MM_ON_H
    from .hints import CELL, _ch_
    names = list(h_.layers)
    if not names:
        return []
    ppm = float(h_.px_on_mm or PX_ON_MM)
    step = max(1, int(round(ppm / 4.0)))              # ~0,25 мм — для гребней
    cell = 4 * step                                  # ~1 мм
    result = []
    thick, covers = {}, {}

    def t_(and_):
        if and_ not in thick:
            with_ = h_.layers[and_]
            thick[and_] = _cells(with_.thickness[:, :], cell) * MM_ON_H
            covers[and_] = _cells(with_.coverage[:, :], cell)
        return thick[and_], covers[and_]

    band = None
    for and_ in names:
        if and_ not in layers:
            continue
        h, p_ = t_(and_)
        own_part = p_ > 0.5
        if not own_part.any():
            continue
        # С10 — толстый слой
        i = names.index(and_)
        if i:
            low_side = sum(t_(j)[0] for j in names[:i])
            low_covers = np.maximum.reduce([t_(j)[1] for j in names[:i]])
            common_arr = own_part & (low_covers > 0.5)
            if common_arr.sum() >= THICKER_SPOTS * own_part.sum():
                verh_m, niz_m = float(np.median(h[common_arr])), float(np.median(low_side[common_arr]))
                if niz_m >= THICKER_LOW_MM and verh_m >= TOLSHCHE_V * niz_m:
                    result.append(('S_10', 'S_10:with_:' + and_,
                                 f'слой «{and_}» — толщина {_ch_(verh_m, 2)} мм, под ним {_ch_(niz_m, 2)} мм, ×{_ch_(verh_m / niz_m)} '
                                 f'(на {100.0 * common_arr.sum() / own_part.sum():.0f} % его места)',
                                 ["х.виды(область).массивы['layer_thickness']", 'нагрузка_для(кисть, толщина=)', 'х.мазок(…, разбавитель=)']))
        # С11 — валы по границам тона
        H = _cells(h_.layers[and_].thickness[:, :], step) * MM_ON_H
        mean = float(h[own_part].mean())
        if mean > 1e-6:
            gr = np.maximum(_ridges(H, max(1, int(round(0.75 * ppm / step)))), _ridges(H, max(1, int(round(1.5 * ppm / step)))))
            ridge = _cells(gr, 4)[:h.shape[0], :h.shape[1]] > RIDGE_RIDGE * mean     # гребень в среднем по клетке ~1 мм
            if band is None:
                band = _borders_tone(h_, cell, ppm, np.maximum.reduce([t_(j)[1] for j in names]))[:h.shape[0], :h.shape[1]]
            visible = own_part
            if i + 1 < len(names):                       # гребни под чужой краской сверху — не обводы этого слоя
                visible = own_part & (np.maximum.reduce([t_(j)[1] for j in names[i + 1:]]) <= 0.5)
            v_polose, v_tele = visible & band, visible & ~band
            if visible.sum() >= RIDGE_VISIBLE * own_part.sum() and v_polose.sum() >= max(16, 0.01 * visible.sum()) and v_tele.any():
                N, M = float(ridge[v_polose].mean()), float(ridge[v_tele].mean())
                if N >= RIDGE_MIN and N >= RIDGE_IN_HOW_MUCH * M:
                    result.append(('S_11', 'S_11:with_:' + and_,
                                 f'слой «{and_}» — гребни вала на {100 * N:.0f} % места в полосе ±{RIDGE_BAND_MM:.0f} мм у границ тона, '
                                 f'в теле — на {100 * M:.0f} %',
                                 ['х.взгляд(область, свет=)', "х.виды(область).массивы['edges']", 'h_.test']))
    # С12 — пастозно (объект; без пометок — слой)
    large = {}
    for ko, (sl, cells) in subjects.items():
            sl = [s for s in sl if s in h_.layers]
            if not sl or not cells:
                continue
            for s in sl:
                if s not in large:
                    large[s] = _large(h_, s, CELL)
            h = sum(large[s][0] for s in sl)
            p_ = np.maximum.reduce([large[s][1] for s in sl])
            c = np.asarray(sorted(cells), np.int64)
            cy, cx = c // 100000 - h_.y0 // CELL, c % 100000 - h_.x0 // CELL
            m_ = (cy >= 0) & (cx >= 0) & (cy < h.shape[0]) & (cx < h.shape[1])
            hh, pp = h[cy[m_], cx[m_]], p_[cy[m_], cx[m_]]
            hh = hh[pp > 0.5]
            if len(hh) < 4:
                continue
            share = float((hh >= IMPASTO_MM).mean())
            if share >= IMPASTO_SHARE:
                name = f'объект «{ko.split(":", 1)[1]}»' if ko.startswith('resp_:') else f'слой «{ko.split(":", 1)[1]}»'
                result.append(('S_12', 'S_12:' + ko, f'{name} — толще {_ch_(IMPASTO_MM)} мм на {100 * share:.0f} % его площади '
                             f'(медиана {_ch_(float(np.median(hh)), 2)} мм, до {_ch_(float(hh.max()), 2)} мм)',
                             ["х.виды(область).массивы['thickness']", 'нагрузка_для(кисть, толщина=)', 'х.мазок(…, разбавитель=)']))
    return result


def _large(h_, layer, cell):
    """Толщина (мм) и покрытие слоя средними по клеткам `клетка` px (неполная клетка у края — по своим пикселям)."""
    from .eye import MM_ON_H
    with_ = h_.layers[layer]
    V_, SH_ = h_.height, h_.width
    ny, nx = -(-V_ // cell), -(-SH_ // cell)
    result = []
    for a in (with_.thickness[:, :], with_.coverage[:, :]):
        b = np.zeros((ny * cell, nx * cell), np.float32)
        b[:V_, :SH_] = a
        n = np.zeros_like(b)
        n[:V_, :SH_] = 1.0
        s = b.reshape(ny, cell, nx, cell).sum((1, 3))
        result.append(s / np.maximum(n.reshape(ny, cell, nx, cell).sum((1, 3)), 1.0))
    return result[0] * MM_ON_H, result[1]
