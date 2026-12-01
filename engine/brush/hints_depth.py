"""Подсказка С23 «глубина» (РЕШЕНИЕ DEN 26.11 17:38 +04 «Подсказки - решение»): лист без глубины — по картинке.

Только на `х.сохранить` и только по картинке холста со светом рельефа (`СВЕТ`), без нейросети; картинка не вывод:
подсказку С4 не трогает. Объекты — места их
мазков с краской (клетки `подсказки.КЛЕТКА` px, счёт подсказок `о['места']`); клетку, где писали несколько объектов,
берёт меньший из них (предмет поверх фона, подмалёвка). Объект в счёте — от `КЛЕТОК` своих клеток. У каждого:

- **жёстких краёв** — доля жёстких среди краёв (L клетками `КРАЙ_ММ` 0,5 мм, перепад на 2 мм от `КРАЙ_L`, жёсткий — больше 60 %
  перепада на один шаг: `глаз._края`, та же мерка, что «края» у `х.манера`);
- **размах тона** — L серой шкалы, средние по его клеткам (~4 мм) внутри объекта (четыре соседа клетки — тоже его:
  у кромки клетка наполовину чужая): p90 − p10; внутри меньше `ВНУТРИ` клеток — не меряется.

Факт — от `ОБЪЕКТОВ` объектов в счёте, если резкость у всех одна (p10 доли жёстких по объектам — от `ЖЁСТКИХ`) или тон
внутри объектов плоский (медиана размаха — до `РАЗМАХ`): «похоже на аппликацию». Пороги — замером по листам прогонов
(сдача `проверка/СДАЧА_подсказки_прямота_глубина.md`)."""
import numpy as np

SUBJECTS = 3         # объектов в счёте — не меньше
CELLS = 12          # своих клеток (32 px) у объекта — от стольких он в счёте
INSIDE = 4           # клеток внутри объекта (все четыре соседа — его) — от стольких меряется размах тона
EDGES = 0.05         # доля краёв в клетках объекта — меньше: доля жёстких у него не считается
EDGE_MM = 0.5        # мм: клетка мерки краёв
EDGE_L = 8.0         # L: перепад на 2 мм, от которого место — край (как `манера.ПОРОГ_КРАЯ`)
HARD = 0.66       # p10 доли жёстких краёв по объектам — от неё «резкость одна» (портреты 0,57, 0,63; «автопортрет» 0,69–0,75, экспрессии 0,72–0,74)
SPAN = 45.0        # L: медиана размаха тона внутри объекта — до неё «тон плоский» (портреты 48, 49; «автопортрет» 40–43, этюд Нт 43)
STROKES = 300          # новых мазков с прошлой мерки — меньше: мерка не повторяется
PX_ON_MM = 4.0       # холст без px_на_мм — считать так
LIGHT = True          # картинка — со светом рельефа, как её видят: без света края ворса гаснут («автопортрет» 22.11
                     # повтором: жёстких p10 без света 0,63, со светом 0,69; его PNG — 0,75); 2400×3000 — 2,3 с


def _own(subjects):
    """{ключ: множество клеток} -> {ключ: массив своих клеток}: общую клетку берёт объект с меньшим числом клеток."""
    owner = {}
    for ko, cells in sorted(subjects.items(), key=lambda t: (-len(t[1]), t[0])):
        for c in cells:
            owner[c] = ko
    own_part = {}
    for c, ko in owner.items():
        own_part.setdefault(ko, []).append(c)
    return {ko: np.asarray(sorted(v), np.int64) for ko, v in own_part.items()}


def measure(h_, subjects, cell):
    """Мерка по объектам: {ключ: (своих клеток, доля жёстких краёв или None, размах тона L)}. объекты — {ключ: клетки
    (номера y·100000 + x клеток `клетка` px холста целиком)}."""
    from .eye import oklab, _L, _srgb, _edges
    ppm = float(h_.px_on_mm or PX_ON_MM)
    k_ = max(1, int(round(EDGE_MM * ppm)))                     # px на клетку краёв
    lin = h_._picture(LIGHT, None, None, 0.0, None)           # не вывод: С4 его не считает
    V_, SH_ = lin.shape[0] // k_ * k_, lin.shape[1] // k_ * k_
    lin = lin[:V_, :SH_].reshape(V_ // k_, k_, SH_ // k_, k_, 3).mean((1, 3), dtype=np.float32)
    L = _L(oklab(_srgb(lin))[..., 0]).astype(np.float32)
    _, hard, soft = _edges(L, EDGE_L)
    ny, nx = L.shape
    # клетка 0,5 мм -> клетка счёта (её номер в сетке холста целиком)
    gy = (np.arange(ny) * k_ + h_.y0) // cell
    gx = (np.arange(nx) * k_ + h_.x0) // cell
    ky, kx = int(gy.max()) + 1, int(gx.max()) + 1
    number = (gy[:, None] * kx + gx[None, :]).ravel()
    n = np.bincount(number, minlength=ky * kx).astype(np.float64)
    mid = np.bincount(number, L.ravel().astype(np.float64), ky * kx) / np.maximum(n, 1)
    nj = np.bincount(number, hard.ravel().astype(np.float64), ky * kx)
    nm = np.bincount(number, soft.ravel().astype(np.float64), ky * kx)
    result = {}
    for ko, c in _own(subjects).items():
        cy, cx = c // 100000, c % 100000
        m_ = (cy < ky) & (cx < kx)
        i = cy[m_] * kx + cx[m_]
        i = i[n[i] > 0]
        if len(i) < CELLS:
            continue
        j, s = float(nj[i].sum()), float(nm[i].sum())
        share = j / (j + s) if (j + s) >= EDGES * float(n[i].sum()) else None
        exists = set(c.tolist())                              # тон — по клеткам внутри объекта: у кромки клетка
        inside = [v for v in c[m_].tolist()                   # наполовину чужая или голый грунт
                  if {v - 1, v + 1, v - 100000, v + 100000} <= exists]
        t = mid[[(v // 100000) * kx + v % 100000 for v in inside]] if len(inside) >= INSIDE else None
        result[ko] = (int(len(i)), share, None if t is None else float(np.percentile(t, 90) - np.percentile(t, 10)))
    return result


def count(h_, subjects, cell, sample=None):
    """Факт С23 или None: (ключ, факт, инструменты). образец — [жёстких краёв холста, образца] из `х.манера(…, образец=)`
    или None."""
    from .hints import _ch_, _mn
    m_ = measure(h_, subjects, cell)
    if len(m_) < SUBJECTS:
        return None
    shares = np.asarray([v[1] for v in m_.values() if v[1] is not None], np.float64)
    span = np.asarray([v[2] for v in m_.values() if v[2] is not None], np.float64)
    one = len(shares) >= SUBJECTS and float(np.percentile(shares, 10)) >= HARD
    flat = len(span) >= SUBJECTS and float(np.median(span)) <= SPAN
    if not (one or flat):
        return None
    ch_ = []
    if len(shares):
        ch_.append(f'жёстких краёв {100 * np.percentile(shares, 10):.0f}–{100 * np.percentile(shares, 90):.0f} %'
                 + (' — резкость одна' if one else ''))
    if len(span):
        ch_.append(f'тон внутри p50 {np.median(span):.0f} L' + (' — плоский' if flat else ''))
    at_ = ''
    if sample and sample[0] is not None and sample[1] is not None:
        at_ = f'; у образца жёстких {_ch_(100 * sample[1], 0)} %'
    and_ = ['h_.transition(region)', 'край_для(кисть, кайма_мм=)', "Краска(rgb, 'лессировочная')"]
    head = f'{_mn(len(m_), "subject", "subject", "объектов")}: ' + '; '.join(ch_)
    return 'S_23:canvas', head + at_ + '; похоже на аппликацию', and_      # до 230 знаков строкой (5г): 39 объектов, образец — 229
