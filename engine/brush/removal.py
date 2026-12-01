"""К8.4: снятие сырой краски по ходу — тряпка и скребок; К-14а: черенок (в журнале — строка с полем "tool").

Тряпка — комок ткани: прижатая, она касается плёнки верхами нитей и складок, а ложбины между ними до краски не
достают. Нить и складка тащатся вместе с комком, поэтому каждая оставляет полосу вдоль хода: где за проход касание
было чаще, краски снято больше. Сырое впитывается в ткань, пока ткань не напиталась: к концу длинного хода она
снимает слабее. Пигмент, вошедший в грунт, ткань не берёт — на месте остаётся тонкий тон.

Скребок — жёсткая кромка поперёк хода: где она прошла, сырая краска снята до грунта. Снятое копится валом перед
кромкой; вал выдавливается за её концы — по краям следа ложится валик краски, на подъёме остаток вала остаётся
комком. Сухой и схватившийся слой ни то ни другое не трогает: снимается только сырая доля плёнки, несхваченная.

Черенок (К-14а) — круглый твёрдый конец ручки кисти: полушарие поперечником в `ширина`. Краски он не снимает, а
раздвигает: всё сырое, что выше его поверхности, уходит из-под него в стороны и ложится валиками у боков борозды
(объём на холсте тот же). Сечение борозды — дуга конца: до твёрдого он доходит одной линией посередине, к бокам плёнка
толще. Твёрдое — грунт с его зерном, сухая и схватившаяся краска — его не пускает: конец едет по верхам твёрдого, в
ямках под ним краска остаётся. Нажим — зазор: под слабой рукой между концом и твёрдым остаётся плёнка (борозда в
краске), под сильной конец садится на твёрдое."""
import numpy as np

from .fast import clamp

from .paint import v_ks, from_ks
from .grain import Grain
from .strands import _noise
from .numbers import _TAU, _REMOVAL, _SCRAPER, _SHADOW

# К-14а — числа черенка (`черенок`). Лежат здесь, а не в `числа.py`: мазка кисти они не касаются, а `числа.py` входит
# в хеш физики таблиц калибровки (`калибровка._ФИЗИКА`) — новая строка там сделала бы таблицы чужими без причины
_STYLUS = (0.8, 0.1, 0.03, 0.6, 0.02, 0.01)   # нажим, с которого конец садится на твёрдое (плёнка под ним рвётся); зазор между концом и твёрдым, h, у конца 1 мм при половине этого нажима (зазор — как радиус конца и как этот нажим к нажиму руки без единицы: паста из сходящейся щели выжимается тем труднее, чем щель тоньше и конец шире); плёнка над твёрдым, h (12 мкм — зерно пигмента), тоньше которой под концом не остаётся: твёрдое по твёрдому стирает её дочиста; валик за боком конца не шире этой доли поперечника конца и ещё 4 px; нажим, ниже которого конец над холстом; сухая доля слоя, h, с которой он для конца твёрдый (под ним не берётся и нижнее)

TOOLS = ('rag', 'scraper', 'stylus')


def _step(points, step=1.0):
    """Точки (x, y, нажим, …) -> путь через `шаг` px: (x, y, нажим), нажим по прямой между точками."""
    t_ = np.asarray(points, dtype=np.float64)
    if t_.ndim != 2 or t_.shape[1] < 3:
        raise ValueError('снятие: точки — (x, y, нажим, …)')
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(t_[:, :2], axis=0).T))])
    if s[-1] <= 0:
        return t_[:1, :3].copy(), np.array([[1.0, 0.0]])
    n = max(2, int(np.ceil(s[-1] / step)) + 1)
    u = np.linspace(0.0, s[-1], n)
    xy = np.column_stack([np.interp(u, s, t_[:, 0]), np.interp(u, s, t_[:, 1]), np.interp(u, s, clamp(t_[:, 2], 0.0, 1.0))])
    d = np.gradient(xy[:, :2], axis=0)
    d /= np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
    return xy, d


def _syroe(with_, where, remaining):
    """Сколько плёнки слоя можно снять (h): сырая доля, не схваченная, сверх `осталось` — пигмента, вошедшего в грунт
    (тряпка его не берёт, кромка скребка по грунту оставляет его меньше)."""
    h = with_.thickness[where]
    # масляная плёнка снимается целиком, пока влажность не ниже `_СНЯТИЕ[6]`; подсыхающая — по своей сырой доле
    return np.maximum(h * clamp(with_.wetness[where] / _REMOVAL[6], 0.0, 1.0) * (1.0 - clamp(with_.grip[where], 0.0, 1.0)) - remaining, 0.0)


def _remove(with_, where, remove):
    """Убрать из слоя толщину `снять` (h) сырой краски: плёнка тоньше, покрытие — по оставшейся толщине."""
    h = with_.thickness[where]
    h2 = np.maximum(h - remove, 0.0)
    was = 1.0 - np.exp(-h / _TAU)
    became = 1.0 - np.exp(-h2 / _TAU)
    with_.coverage[where] = with_.coverage[where] * clamp(became / np.maximum(was, 1e-9), 0.0, 1.0) ** 0.7
    wet_amount = np.maximum(h * with_.wetness[where] - remove, 0.0)
    with_.wetness[where] = np.where(h2 > 1e-9, clamp(wet_amount / np.maximum(h2, 1e-9), 0.0, 1.0), 0.0)
    with_.thickness[where] = h2


def _put(with_, where, dh, ks):
    """Положить в слой толщину dh (h) сырой краски цвета кс (K/S): смесь с лежащим по толщине."""
    h = with_.thickness[where]
    h2 = h + dh
    share = dh / np.maximum(h2, 1e-9)
    was = v_ks(with_.color[where].astype(np.float64))
    color = np.where((with_.coverage[where] > 1e-4)[..., None], from_ks(was * (1.0 - share[..., None]) + ks * share[..., None]),
                    from_ks(np.broadcast_to(ks, was.shape)))
    with_.color[where] = np.where((dh > 0)[..., None], color, with_.color[where])
    with_.coverage[where] = np.maximum(with_.coverage[where], 1.0 - np.exp(-h2 / _TAU))
    with_.wetness[where] = np.where(h2 > 1e-9, (h * with_.wetness[where] + dh) / np.maximum(h2, 1e-9), with_.wetness[where])
    with_.grip[where] = clamp(np.where(h2 > 1e-9, with_.grip[where] * h / np.maximum(h2, 1e-9), with_.grip[where]), 0.0, 1.0)
    with_.thickness[where] = h2


def _fabric(R, rng, step):
    """Комок ткани в своей рамке (2R+1, 2R+1): высота верхов нитей и складок 0..1."""
    k_ = 2 * R + 1
    z_ = Grain(step, 1.0, int(rng.integers(1 << 30)))
    x0, y0 = (int(v) for v in rng.integers(0, 4096, 2))
    threads = z_.height(x0, y0, x0 + k_, y0 + k_).astype(np.float64)
    # складки смятой ткани: гладкие гребни в 1–3 мм, своя высота у каждого места комка
    folds = _noise(rng, k_, k_, max(R / 2.0, 3.0))
    folds = 0.5 * (folds + _noise(rng, k_, k_, max(R / 2.0, 3.0)).T)
    folds = (folds - folds.min()) / max(float(np.ptp(folds)), 1e-9)
    return _REMOVAL[1] * threads + (1.0 - _REMOVAL[1]) * folds


def _under_clump(t_, R2, dx, dy, d):
    """Высота ткани под пикселями (dx, dy — px от середины комка) у комка, который тащат по `d`: складки и нити
    стоят по ходу (ткань, тянутая по холсту, складывается вдоль тяги), строка ткани — поперёк хода. Ткань `т`
    (2·R2+1 с полем в 1 px); между узлами — по прямой."""
    along, across = dx * d[0] + dy * d[1], -dx * d[1] + dy * d[0]
    r, c = clamp(R2 + 1 + across, 0.0, 2 * R2 + 1.999), clamp(R2 + 1 + along, 0.0, 2 * R2 + 1.999)
    r0, c0 = np.floor(r).astype(np.intp), np.floor(c).astype(np.intp)
    ar, ac = r - r0, c - c0
    return (1 - ar) * ((1 - ac) * t_[r0, c0] + ac * t_[r0, c0 + 1]) + ar * ((1 - ac) * t_[r0 + 1, c0] + ac * t_[r0 + 1, c0 + 1])


def rag(canvas, points, width, seed, layers):
    """Снять сырую краску тряпкой по пути `точки` (x, y, нажим, …); `ширина` — поперечник комка, px.

    Комок мягкий: прижатый, он сминается, и пятно касания растёт с нажимом (радиус — как корень кубический нажима,
    от `_СНЯТИЕ[9]` — весь комок); давление по пятну — горбом, у края пятна верхи едва касаются. Сырое масло липнет
    к ткани и при лёгком касании: где верх нити или складки тронул плёнку, краска уходит; ложбины между верхами до
    плёнки не достают — каждый верх тащит за собой полосу вдоль хода."""
    path, dd = _step(points)
    rng = np.random.default_rng([int(seed), 811])
    R = max(2, int(round(width / 2.0)))
    R2 = int(np.ceil(1.42 * R)) + 1                      # ткань с запасом: комок повёрнут по ходу
    fabric = np.pad(_fabric(R2, rng, max(2.0, _REMOVAL[2] * canvas.px_on_mm / 8.0 if canvas.px_on_mm else _REMOVAL[2])), 1, mode='edge')
    k = np.arange(-R, R + 1, dtype=np.float64)
    # проход комка через пиксель длится ~2R шагов: съём за шаг — доля, чтобы весь проход снимал `_СНЯТИЕ[3]` в логарифме
    # на каждую мягкость касания, на которую верх ткани вошёл в плёнку
    behind_step = _REMOVAL[3] / (2.0 * R)
    capacity = _REMOVAL[4] * (2 * R + 1) ** 2
    absorbed = 0.0
    for (x, y, p), d in zip(path, dd):
        if p <= 0.0:
            continue
        ix, iy = int(round(x)) - canvas.x0, int(round(y)) - canvas.y0
        # К8б: комок тянут по ходу — складки и нити ткани ложатся вдоль тяги, и каждая ведёт свою полосу под любым углом
        # хода (ткань в рамке холста косой ход пересекал наискось: каждый пиксель собирал и верхи, и ложбины — туман);
        # комок стоит в своей доле пикселя, а не на сетке
        dy, dx = k[:, None] - (y - canvas.y0 - iy), k[None, :] - (x - canvas.x0 - ix)
        top = _under_clump(fabric, R2, dx, dy, d)
        r2 = (dx * dx + dy * dy) / max(R, 1) ** 2
        ya, yb, xa, xb = iy - R, iy + R + 1, ix - R, ix + R + 1
        ca, cb, da, db = max(ya, 0), min(yb, canvas.height), max(xa, 0), min(xb, canvas.width)
        if ca >= cb or da >= db:
            continue
        where = (slice(ca, cb), slice(da, db))
        frame = (slice(ca - ya, cb - ya), slice(da - xa, db - xa))
        press = np.sqrt(clamp(1.0 - r2[frame] / min(p / _REMOVAL[9], 1.0) ** (2.0 / 3.0), 0.0, 1.0))
        # К8б: верх ткани, вдавленный в плёнку глубже, давит на неё сильнее и снимает больше; ложбина, что едва тронула
        # плёнку, — меньше (касание не насыщается на верхах: у прижатого комка касается вся середина, и ровный съём по
        # всему пятну давал молочную полосу без полос ткани)
        touch = clamp((top[frame] - (1.0 - (_REMOVAL[7] + _REMOVAL[8] * p) * press)) / _REMOVAL[5], 0.0, None)
        force = behind_step * max(0.0, 1.0 - absorbed / capacity)
        if force <= 0:
            break
        share = 1.0 - np.exp(-force * touch)
        for with_ in layers:
            remove = _syroe(with_, where, _REMOVAL[0]) * share
            if remove.any():
                absorbed += float(remove.sum())
                _remove(with_, where, remove)


def _window(canvas, x, y, d, m_):
    """Окно холста радиусом м px у точки (x, y) хода d: срезы, координаты вдоль и поперёк хода; None — вне холста."""
    ix, iy = int(round(x)) - canvas.x0, int(round(y)) - canvas.y0
    ca, cb, da, db = max(iy - m_, 0), min(iy + m_ + 1, canvas.height), max(ix - m_, 0), min(ix + m_ + 1, canvas.width)
    if ca >= cb or da >= db:
        return None
    Y, X = np.mgrid[ca:cb, da:db].astype(np.float64)
    dx, dy = X + canvas.x0 - x, Y + canvas.y0 - y
    return (slice(ca, cb), slice(da, db)), dx * d[0] + dy * d[1], -dx * d[1] + dy * d[0]


def _hump(t, s):
    """Сечение горба масла полушириной s (px) по t (px от его середины): 1 - (t/s)², вне — 0."""
    return clamp(1.0 - (t / np.maximum(s, 1e-6)) ** 2, 0.0, 1.0)


def _along_neighbour(along, across, path, d, i, j, sdvig):
    """Дл-2б: координата вдоль хода от кромки шага j у пикселей окна шага i (`вдоль`, `поперёк` — от кромки шага i);
    нет шага j (конец пути) — `вдоль + сдвиг`, как на прямом."""
    if j < 0 or j >= len(path):
        return along + sdvig
    dx = along * d[i, 0] - across * d[i, 1] + (path[i, 0] - path[j, 0])
    dy = along * d[i, 1] + across * d[i, 0] + (path[i, 1] - path[j, 1])
    return dx * d[j, 0] + dy * d[j, 1]


def _from_path(along, across, path, d, i, j):
    """Дл-2в: расстояние от пикселей окна шага i до пути середины кромки на половине шага от шага i к шагу j (отрезок
    от точки шага i до середины между i и j). Пиксель, который кромка проходит на этой половине, в миг прохода лежит
    на ней на этом расстоянии от её середины (± четверть шага) — дальше полуширины кромка до него не достаёт, как бы
    она ни повернулась. None — нет шага j (конец пути)."""
    if j < 0 or j >= len(path):
        return None
    ex, ey = 0.5 * (path[j, 0] - path[i, 0]), 0.5 * (path[j, 1] - path[i, 1])
    qx = along * d[i, 0] - across * d[i, 1]
    qy = along * d[i, 1] + across * d[i, 0]
    t = clamp((qx * ex + qy * ey) / max(ex * ex + ey * ey, 1e-18), 0.0, 1.0)
    return np.hypot(qx - t * ex, qy - t * ey)


def _share_across(from_path, W2):
    """Дл-2в: доля пикселя, до которой кромка полуширины W2 достаёт с пути своей середины, — `от_пути` px от центра
    пикселя до пути (`_от_пути`). Пиксель — квадрат в 1 px: ближняя к пути половина на 0,5 px ближе центра, а путь
    берётся на всей половине шага, хотя в миг прохода пикселя середина кромки — в одной её точке, — поэтому доля на
    0,5 px шире, чем `поперёк_доля` в `скребок`: на прямом и на дуге не меньше её (граница — та же доля под кромкой
    шага), на повороте режет только пиксели дальше полуширины. None — 1 (конец пути)."""
    return 1.0 if from_path is None else clamp(W2 + 1.0 - from_path, 0.0, 1.0)


def _overlap(but_, b_):
    """Перекрытие полосы [а, б] (б ≥ а, px от середины пикселя вдоль хода) с пикселем [−0,5; 0,5]."""
    return clamp(np.minimum(b_, 0.5) - np.maximum(but_, -0.5), 0.0, 1.0)


def _turnaround(path, d):
    """Дл-2г: направление хода на шаге точного разворота. Где путь возвращается по себе ровно назад (180°) и вершина
    легла на шаг пути, средняя разность соседних точек (`_шагом`) — ноль: направления нет, у всех пикселей окна шага
    «вдоль» и «поперёк» — ноль, и шаг снимал всё окно (рамка до ~29 px вокруг следа), а снятое уходило в валик, которому
    некуда лечь (краска пропадала). Кромку держат поперёк хода: на повороте на угол чуть больше или меньше 180° в
    вершине она стоит вдоль пути — повёрнута на четверть оборота. На ровно 180° берётся тот же предел — направление
    шага поперёк пришедшего хода, (dy, −dx): как у поворота на 180,01°. Ноль — средняя разность меньше миллионной
    шага; где она больше, направление то же, бит в бит."""
    if len(path) < 3:
        return d
    g_ = np.gradient(path[:, :2], axis=0)
    step = float(np.hypot(*np.diff(path[:, :2], axis=0).T).mean())
    zero = np.nonzero(np.hypot(g_[:, 0], g_[:, 1]) < 1e-6 * step)[0]
    zero = zero[(zero > 0) & (zero < len(path) - 1)]
    if not len(zero):
        return d
    d = d.copy()
    came = path[zero, :2] - path[zero - 1, :2]
    came /= np.maximum(np.hypot(came[:, 0], came[:, 1]), 1e-12)[:, None]
    d[zero] = np.column_stack([came[:, 1], -came[:, 0]])
    return d


def scraper(canvas, points, width, seed, layers):
    """Снять сырую краску скребком по пути `точки`: кромка шириной `ширина` px поперёк хода.

    Снятое копится валом перед кромкой там, где снято: вал — сечения по местам кромки (1 px), у каждого свой объём и
    свои краски. Вал растекается вдоль кромки от высокого к низкому и сползает к одному концу (кромку держат не ровно).
    Масло — паста с пределом текучести: у конца кромки вал течёт наружу, только когда его сечение выше предела, —
    вал, что снял мало, не выдавливается вовсе; подсохшее масло (вал суше точки студня) не течёт совсем. Выдавленное
    ложится валиком горбом той крутизны, что держит масло: полуширина — от объёма порции (больше — шире и выше),
    краски — полосами по местам вала, откуда пришли: крайнее у конца ложится дальше. На подъёме вал остаётся комом:
    каждое место — шапкой по своему объёму.

    Дл-2: кромка снимает по покрытию пикселя ходом — сколько площади пикселя кромка прошла за проход (за шаг — полоса
    в шаг пути поперёк хода, по краям кромки — доля пикселя под ней), а не произведением долей шагов: пройденный
    целиком пиксель снят до грунта, где бы ни лёг ход относительно сетки px (ход не на целом px и косой оставляли
    плёнку: доли шагов не сходятся к нулю). Снято к концу прохода — доля покрытия, умноженная на прижим кромки.
    Проход — шаги подряд, пока кромка касается пикселя: вернувшись на него позже, кромка снимает заново.
    Дл-2б: полоса шага на месте пикселя — от средней линии кромок шагов i−1, i до средней линии i, i+1 (у соседа
    граница та же), а не полоса в шаг пути по середине кромки: на дуге и у вершины ломаной внешний край кромки за шаг
    проходит больше шага пути — полосы смыкаются без щелей, вся кромка снимает до грунта.
    Дл-2в: средняя линия — прямая, а кромка — отрезок: половина полосы шага снимает пиксель только в полуширине кромки
    от пути её середины на этой половине шага — на крутом повороте и ходе туда-обратно кромка не снимает впереди
    вершины, где её не было; след кончается у вершины скруглением в полуширину кромки.
    Дл-2г: на шаге точного разворота (туда-обратно ровно на 180°) направление хода — поперёк пришедшего (`_разворот`):
    без него шаг снимал всё окно и терял снятое. Журнал физики Дл-2 (`холст._скребок_разворот_прежний`, ставит повтор)
    считает этот шаг прежним счётом, бит в бит.
    Журнал прежней физики (`холст._скребок_прежний`, ставит повтор) — прежним счётом, бит в бит."""
    path, d = _step(points, 0.5)
    along_coverage = not getattr(canvas, '_scraper_previous', False)
    if along_coverage and not getattr(canvas, '_scraper_turnaround_previous', False):
        d = _turnaround(path, d)
    rng = np.random.default_rng([int(seed), 812])
    W2 = width / 2.0
    nb = max(2, int(np.ceil(width)))
    shb = width / nb                                         # ширина места вала вдоль кромки, px
    heel_angle = float(clamp(_SCRAPER[0] * rng.standard_normal(), -0.45, 0.45))
    κ, limit, spread, flow, gel = _SCRAPER[2], _SCRAPER[3] * shb, _SCRAPER[4], _SCRAPER[5], _SCRAPER[7]
    s_max = max(1.0, _SCRAPER[6] * width)
    L = len(layers)
    ridge = np.zeros((L, nb))                                  # объём вала по слоям и местам кромки, h·px²
    ridge_ks = np.zeros((L, nb, 24))                           # K/S · объём
    val_vl = np.zeros(nb)                                    # влажность · объём (все слои)
    m_ = int(np.ceil(W2 + 2.0 * s_max + 2.0))
    if along_coverage:
        # покрытие пикселей проходом — в рамке хода; шаг пути (у `_шагом` — не длиннее 0,5 px), у точки — 1 px
        h = float(np.hypot(*np.diff(path[:, :2], axis=0).T).mean()) if len(path) > 1 else 0.0
        h = h if h > 1e-9 else 1.0
        ra, rb = int(np.floor(path[:, 1].min())) - canvas.y0 - m_, int(np.ceil(path[:, 1].max())) - canvas.y0 + m_ + 1
        rv, rg = int(np.floor(path[:, 0].min())) - canvas.x0 - m_, int(np.ceil(path[:, 0].max())) - canvas.x0 + m_ + 1
        ra, rv = max(ra, 0), max(rv, 0)
        rb, rg = max(min(rb, canvas.height), ra), max(min(rg, canvas.width), rv)
        covered = np.zeros((rb - ra, rg - rv))
        last = np.full((rb - ra, rg - rv), -(1 << 30), dtype=np.int64)
    for i, (x, y, p) in enumerate(path):
        if p <= 0.02:
            continue
        resp_ = _window(canvas, x, y, d[i], m_)
        if resp_ is None:
            continue
        where, along, across = resp_
        step_along = clamp(1.0 - np.abs(along) / 0.75, 0.0, 1.0)
        across_share = clamp(W2 + 0.5 - np.abs(across), 0.0, 1.0)
        press = min(p / 0.3, 1.0)
        if along_coverage:
            # за шаг кромка проходит по пикселю полосу: доля пикселя под ней — перекрытие полосы с пикселем вдоль хода,
            # по ширине — доля под кромкой у её концов; за проход доли складываются в покрытие
            # (ровный ход — ровно 1). Снято к шагу — прижим · покрытие от лежавшего в начале прохода: доля
            # оставшегося сырого, что снимает этот шаг, — 1 − (1 − прижим·c₂)/(1 − прижим·c₁)
            lg = (slice(where[0].start - ra, where[0].stop - ra), slice(where[1].start - rv, where[1].stop - rv))
            # Дл-2б: полоса шага — между серединами кромки на шагах i−1, i и i, i+1 на месте самого пикселя: граница
            # с соседним шагом — средняя линия (a_i + a_j)/2 = 0 (a_j — вдоль от кромки шага j), у соседа та же; полосы
            # смыкаются без щелей и на дуге, и у вершины ломаной (внешний край за шаг проходит больше h). На прямом —
            # полоса в h, как было
            until = _along_neighbour(along, across, path, d, i, i - 1, h)
            after = _along_neighbour(along, across, path, d, i, i + 1, -h)
            g1, g2 = -0.5 * (until + along), -0.5 * (along + after)   # границы полосы от середины пикселя
            # Дл-2в: средняя линия — линия кромки посередине между шагами, а сама кромка — отрезок шириной W, не прямая:
            # полоса шага — две половины, от кромки шага до средней линии с каждым соседом, и половина снимает пиксель
            # только в пределах полуширины от пути середины кромки на этой половине шага (`_от_пути`). На крутом
            # повороте средняя линия уходит за вершину, но пиксель впереди вершины далеко от пути — кромка его не
            # касалась. Доля поперёк — меньшая из доли под кромкой шага и под кромкой на половине, не их произведение:
            # на прямом это та же доля под кромкой
            lev, is_right = np.minimum(g1, g2), np.maximum(g1, g2)
            gk = clamp(-along, lev, is_right)                        # кромка шага (перевёрнутая полоса — вне её)
            to_share = _share_across(_from_path(along, across, path, d, i, i - 1), W2)
            after_share = _share_across(_from_path(along, across, path, d, i, i + 1), W2)
            straight = g1 <= g2
            outside = (-along < lev) | (-along > is_right)
            both_sides = np.minimum(to_share, after_share)
            dolya_lev = np.where(outside, both_sides, np.where(straight, to_share, after_share))
            share_right = np.where(outside, both_sides, np.where(straight, after_share, to_share))
            dc = _overlap(lev, gk) * np.minimum(dolya_lev, across_share) + _overlap(gk, is_right) * np.minimum(share_right, across_share)
            exists = dc > 0
            c1 = np.where(i - last[lg] > 2, 0.0, covered[lg])        # кромка ушла и вернулась — новый проход
            c2 = np.minimum(c1 + dc, 1.0)
            rim = np.where(exists, clamp(1.0 - (1.0 - press * c2) / np.maximum(1.0 - press * c1, 1e-12), 0.0, 1.0), 0.0)
            covered[lg] = np.where(exists, c2, c1)
            last[lg] = np.where(exists, i, last[lg])
        else:
            # прежнее (до Дл-2): кромка — полоса в шаг пути, по ширине — до концов с мягким краем в 1 px; за шаг
            # снимает долю лежащего
            rim = step_along * across_share * press
            exists = rim > 0
        spot = clamp(((across + W2) / shb).astype(np.int64), 0, nb - 1)
        for k, with_ in enumerate(layers):
            remove = _syroe(with_, where, _SCRAPER[1]) * rim
            if not remove.any():
                continue
            ks = v_ks(with_.color[where][exists].astype(np.float64)) * remove[exists][:, None]
            ridge[k] += np.bincount(spot[exists], remove[exists], nb)
            val_vl[:] += np.bincount(spot[exists], (remove * with_.wetness[where])[exists], nb)
            for q in range(24):
                ridge_ks[k, :, q] += np.bincount(spot[exists], ks[:, q], nb)
            _remove(with_, where, remove)
        T = ridge.sum(0)
        if T.max() <= 0:
            continue
        # вал растекается вдоль кромки от высокого сечения к низкому и сползает по крену; переносится тем, что лежит в месте
        stream = spread * (T[:-1] - T[1:]) + heel_angle * np.where(heel_angle > 0, T[:-1], T[1:])     # из места j в j+1 (минус — назад)
        stream = clamp(stream, -0.45 * T[1:], 0.45 * T[:-1])
        from_left = clamp(stream, 0, None) / np.maximum(T[:-1], 1e-12)
        from_right = clamp(-stream, 0, None) / np.maximum(T[1:], 1e-12)
        for m0 in (ridge, ridge_ks, val_vl[None]):
            but_ = m0[:, :-1] * (from_left[:, None] if m0.ndim == 3 else from_left)
            b_ = m0[:, 1:] * (from_right[:, None] if m0.ndim == 3 else from_right)
            m0[:, :-1] += b_ - but_
            m0[:, 1:] += but_ - b_
        # у конца кромки вал держится, пока сечение не выше предела текучести; сверх него масло течёт за конец — тем
        # быстрее, чем больше превышение (паста Бингама). Подсыхающее масло густеет: предел растёт как квадрат обратной
        # доли влажности вала над точкой студня `_СКРЕБОК[7]`; вал из масла, схватившегося до студня, не течёт вовсе —
        # липким комом едет перед кромкой до подъёма. Конец кормится тем, что кромка сняла у него: где краски было
        # больше, течёт больше
        for side, j0, step_j in ((0, 0, 1), (1, nb - 1, -1)):
            Tk = ridge[:, j0].sum()
            vl = float(val_vl[j0] / max(Tk, 1e-12))
            txt = (vl - gel) / (1.0 - gel)
            if txt <= 0.0 or Tk <= limit / txt ** 2:
                continue
            before = limit / txt ** 2
            if Tk <= before:
                continue
            # течёт нависшее: у каждого места от конца внутрь — доля превышения, пока превышение есть
            portions = []
            for j in range(j0, j0 + step_j * nb, step_j):
                Tj = ridge[:, j].sum()
                if Tj <= before:
                    break
                share = flow * (1.0 - before / Tj)
                portions.append((ridge[:, j] * share, ridge_ks[:, j] * share))
                ridge[:, j] *= 1.0 - share
                ridge_ks[:, j] *= 1.0 - share
                val_vl[j] *= 1.0 - share
            V = sum(float(p_[0].sum()) for p_ in portions)
            # валик — горб крутизны κ: площадь сечения A = V / шаг пути -> полуширина s = sqrt(3A / (4κ)); лежит
            # от конца кромки наружу
            s = min(np.sqrt(3.0 * (V / 0.5) / (4.0 * κ)), s_max)
            t = (across if side == 1 else -across) - W2         # px за концом кромки
            shape = _hump(t - s, s) * step_along
            total = float(shape.sum())
            if V <= 0 or total <= 0:
                continue
            # полосы: доля объёма валика от внешнего края внутрь — по порядку порций
            poryadok = np.argsort(-t, axis=None)
            accum = np.empty(shape.size)
            accum[poryadok] = np.cumsum(shape.ravel()[poryadok]) / total
            accum = accum.reshape(shape.shape)
            border = 0.0
            for volume, ks in portions:
                dolya_p = float(volume.sum()) / V
                if dolya_p <= 0:
                    continue
                weight = shape * ((accum > border - 1e-9) & (accum <= border + dolya_p + 1e-9))
                border += dolya_p
                sv = float(weight.sum())
                if sv <= 0:
                    weight, sv = shape, total
                for k, with_ in enumerate(layers):
                    if volume[k] > 0:
                        _put(with_, where, weight / sv * volume[k], ks[k] / volume[k])
    # на подъёме вал остаётся у кромки: каждое место вала оседает шапкой той же крутизны κ (радиус — по своему
    # объёму) перед кромкой; шапки сливаются в ком, у концов кромки он круглый, как оплывшее масло
    if ridge.sum() > 0:
        live_ones = np.nonzero(path[:, 2] > 0.02)[0]
        i = int(live_ones[-1]) if len(live_ones) else len(path) - 1
        T = ridge.sum(0)
        s = np.minimum((2.0 * T / (np.pi * κ)) ** (1.0 / 3.0), s_max)
        resp_ = _window(canvas, path[i, 0], path[i, 1], d[i], int(np.ceil(W2 + 2.0 * s.max() + 2.0)))
        if resp_ is not None:
            where, along, across = resp_
            for jm in np.nonzero(T > 0)[0]:
                weight = _hump(np.hypot(along - s[jm], across - (-W2 + (jm + 0.5) * shb)), s[jm])
                sv = float(weight.sum())
                if sv <= 0:
                    continue
                for k, with_ in enumerate(layers):
                    if ridge[k, jm] > 0:
                        _put(with_, where, weight / sv * ridge[k, jm], ridge_ks[k, jm] / ridge[k, jm])


def _polozhit_v_ramke(with_, where, dh, ks):
    """`_положить` только в рамке пикселей, куда краска ложится (dh > 0): итог тот же, счёт — по малому куску."""
    ys, xs = np.nonzero(dh > 0)
    if not len(ys):
        return
    ya, yb, xa, xb = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    _put(with_, (slice(where[0].start + ya, where[0].start + yb), slice(where[1].start + xa, where[1].start + xb)), dh[ya:yb, xa:xb], ks)


class Scratched:
    """Ответ `х.снять(…, 'черенок')`: `прямоугольник` (x0, y0, x1, y1) хода с валиками; `длина` — px пути, где конец
    шёл в краске; `до_дна` — доля этой длины, где под серединой конца сырого не осталось (открыт нижний слой или
    грунт); `осталось` — сырая плёнка под серединой конца после прохода, мм (медиана по ходу; 0 — дно открыто);
    `на_твёрдом` — доля этой длины, где нажим посадил конец на твёрдое (при ней плёнка под концом — краска в ямках
    твёрдого: зерно, рельеф сухого слоя);
    `ширина` — поперечник борозды у поверхности краски, px (медиана по ходу); `глубже` — самая глубокая
    борозда, мм; `сдвинуто` — объём раздвинутой краски, h·px² (остался на холсте валиками), `мм3` — он же в мм³;
    `почему` — слово, если конец краски не тронул."""
    __slots__ = ('rectangle', 'length', 'to_bottom', 'remaining', 'on_hard', 'width', 'deeper', 'shifted', 'mm3', 'why')

    def __init__(self, **fields):
        for name in self.__slots__:
            setattr(self, name, fields.get(name))

    def __bool__(self):
        return bool(self.shifted)

    def __repr__(self):
        if not self.shifted:
            return f'Процарапано(ничего: {self.why})'
        return (f'Процарапано(борозда {self.length:.0f} px, шириной {self.width:.1f} px, до дна {self.to_bottom:.0%} пути'
                + ('' if self.remaining <= 0.004 else f' (конец шёл по верхам твёрдого — зерно, рельеф сухого: в ямках под ним плёнка {self.remaining:.2f} мм)'
                   if self.on_hard > 0.5 else f' (под концом осталась плёнка {self.remaining:.2f} мм: до твёрдого — нажим от {_STYLUS[0]:g})') + ', '
                f'глубже всего {self.deeper:.2f} мм, раздвинуто {self.shifted:.1f} h·px² ({self.mm3:.3f} мм³) — в валиках)')


def stylus(canvas, points, width, layers, all_items=None):
    """Процарапать сырую краску концом черенка по пути `точки` (x, y, нажим, …): `ширина` — поперечник конца, px.

    Конец — полушарие радиуса R = ширина / 2: его поверхность над нижней точкой — R − √(R² − r²). Нижняя точка стоит
    над твёрдым (грунт с зерном, сухая и схватившаяся краска, краска слоёв, что не снимаются) на зазор по нажиму:
    краска — паста, из-под сходящегося с твёрдым конца она выжимается тем труднее, чем тоньше зазор и шире конец
    (зазор — как радиус конца на нажим); с нажима `_ЧЕРЕНОК[0]` плёнка рвётся — конец сел на твёрдое, на его верхи
    под всем полушарием. Всё сырое выше поверхности конца — вал перед ним, по местам поперёк хода. Круглый лоб вала
    не держит: место вала в t от оси уходит к боку на шаг · t / √(a² − t²) (a — радиус касания у поверхности краски),
    у оси — оплывает к соседям. Что дошло до бока, ложится за ним валиком горбом той крутизны, что держит масло
    (как у скребка): где краски было больше, борозда шире и валик выше. На подъёме остаток вала — комом перед концом.
    Объём краски на холсте не меняется: что ушло из борозды, лежит в валиках и коме (кроме ушедшего за край холста).
    Дл-2д: на шаге точного разворота (туда-обратно ровно на 180°, вершина на шаге пути) направление хода до сглаживания —
    поперёк пришедшего (`_разворот`, как у скребка с Дл-2г): без него сглаженное окном направление в вершине — ноль, конец
    раздвигал всё окно шага (рамка до ~28 px вокруг следа) и краска пропадала. Журнал физики до Дл-2д
    (`холст._черенок_разворот_прежний`, ставит повтор) считает этот шаг прежним счётом, бит в бит."""
    path, d = _step(points, 0.5)
    pm = float(canvas.px_on_mm or 8.0)
    if not getattr(canvas, '_stylus_turnaround_previous', False):
        d = _turnaround(path, d)
    # ход — ломаная по точкам: направление (куда смотрят бока конца) ведём средним по длине в поперечник конца —
    # у вершины ломаной валик не рвётся зубцом; сам конец идёт по точкам
    window = 2 * max(2, int(round(width))) + 1
    if len(d) > 2:
        dp = np.pad(d, ((window // 2, window // 2), (0, 0)), mode='edge')
        d = np.column_stack([np.convolve(dp[:, q], np.ones(window) / window, mode='valid') for q in (0, 1)])
        d /= np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
    hih = _SHADOW[0] * pm / 8.0                                # px высоты в единице h
    R = width / 2.0
    nb = max(2, int(np.ceil(width)))
    shb = width / nb
    tj = -R + (np.arange(nb) + 0.5) * shb                     # места вала поперёк хода, px от оси
    κ, spread = _SCRAPER[2] * 8.0 / pm, _SCRAPER[4]          # откос масла — h на px холста 8 px/мм: на своём px — по масштабу
    s_max = _STYLUS[3] * width + 0.5 * pm                  # валик не шире этого за боком конца, px
    tt = (np.arange(int(np.ceil((R + s_max) / 0.25))) + 0.5) * 0.25
    end_points = np.linspace(0.0, R + s_max, 96)
    all_items = layers if all_items is None else all_items
    L = len(all_items)
    ridge, ridge_ks = np.zeros((L, nb)), np.zeros((L, nb, 24))
    m_ = int(np.ceil(R + s_max + 2.0))
    a_side = [min(R, 1.0), min(R, 1.0)]                       # радиус касания слева и справа, px
    length = bottom = hard = shifted = deeper = 0.0
    widths, film = [], []
    x0 = y0 = np.inf
    x1 = y1 = -np.inf
    last = None

    def com(i):
        """Остаток вала — комом перед концом: каждое место оседает шапкой крутизны κ по своему объёму."""
        T = ridge.sum(0)
        if T.sum() <= 0:
            return
        s = np.minimum((2.0 * T / (np.pi * κ)) ** (1.0 / 3.0), s_max)
        resp_ = _window(canvas, path[i, 0], path[i, 1], d[i], int(np.ceil(R + 2.0 * s.max() + 2.0)))
        if resp_ is not None:
            where, along, across = resp_
            a = max(a_side)
            for j in np.nonzero(T > 0)[0]:
                weight = _hump(np.hypot(along - (np.sqrt(max(a * a - tj[j] ** 2, 0.0)) + s[j]), across - tj[j]), s[j])
                sv = float(weight.sum())
                if sv <= 0:
                    continue
                for k, with_ in enumerate(all_items):
                    if ridge[k, j] > 0:
                        _polozhit_v_ramke(with_, where, weight / sv * ridge[k, j], ridge_ks[k, j] / ridge[k, j])
        ridge[:] = 0.0
        ridge_ks[:] = 0.0

    for i, (x, y, p) in enumerate(path):
        if p <= _STYLUS[4]:
            if last is not None:                        # конец поднят: вал остался, где шёл
                com(last)
                last = None
            continue
        resp_ = _window(canvas, x, y, d[i], m_)
        if resp_ is None:
            continue
        where, along, across = resp_
        r2 = along * along + across * across
        under = r2 < R * R
        if not under.any():
            continue
        arc = np.where(under, (R - np.sqrt(np.maximum(R * R - r2, 0.0))) / hih, np.inf)
        # сверху вниз: сырое слоя конец раздвигает, пока над ним нет твёрдого — сухой доли слоя выше или чужого слоя
        h = [np.asarray(with_.thickness[where], np.float64) for with_ in all_items]
        open_ = np.ones(r2.shape, bool)
        wet = []
        for k, with_ in enumerate(all_items):
            w = _syroe(with_, where, 0.0) * open_ if any(with_ is q for q in layers) else np.zeros(r2.shape)
            wet.append(w)
            open_ &= (h[k] - w) <= _STYLUS[5]
        taken = sum(wet)
        S = sum(h)
        grain = getattr(canvas, '_grain', None)
        if grain is not None:
            S = S + canvas._height_grain(where[0].start, where[0].stop, where[1].start, where[1].stop)
        F = S - taken                                      # твёрдое: грунт с зерном и всё, чего конец не берёт
        if not (taken[under] > 0).any():
            continue
        gap = 0.0 if p >= _STYLUS[0] else _STYLUS[1] * (R / pm / 0.5) * (_STYLUS[0] / p - 1.0)
        z0 = float((F - arc)[under].max()) + gap
        # на твёрдом без краски под ним (грунт) остаётся тон пигмента, вошедшего в грунт, — как под скребком; сухая
        # краска не впитывает: с неё конец сдвигает всё
        tone = np.where(S - taken - (0.0 if grain is None else S - sum(h)) > 1e-4, 0.0, _SCRAPER[1])
        # плёнку тоньше зерна пигмента твёрдый конец над твёрдым не оставляет: стирает дочиста (кромка борозды резкая)
        above = z0 + arc
        above = np.where(above - F < _STYLUS[2], F, above)
        excess = np.where(under, np.minimum(np.maximum(S - above, 0.0), np.maximum(taken - tone, 0.0)), 0.0)
        exists = excess > 0
        if not exists.any():
            continue
        first_idx = last is None
        last = i
        length += 0.5
        hard += 0.5 * (p >= _STYLUS[0])
        iy, ix = np.unravel_index(np.argmin(r2), r2.shape)
        film.append(float(taken[iy, ix] - excess[iy, ix]))
        if film[-1] <= tone[iy, ix] + 1e-6:
            bottom += 0.5
        shifted += float(excess.sum())
        deeper = max(deeper, float(excess.max()))
        for side, sign in ((0, -1.0), (1, 1.0)):
            # радиус касания — по краске, в которую лоб входит (впереди оси): позади — свой валик у бока
            on_side = exists & (sign * across > 0) & ((along > 2.0) | first_idx)
            if on_side.any():
                a = float(min(np.abs(across[on_side]).max() + 0.5, R))
                a_side[side] = a if first_idx else 0.5 * (a_side[side] + a)
        widths.append(a_side[0] + a_side[1])
        spot = clamp(((across + R) / shb).astype(np.int64), 0, nb - 1)
        left = excess.copy()
        for k, with_ in enumerate(all_items):
            remove = np.minimum(left, wet[k])
            if not (remove > 0).any():
                continue
            left = left - remove
            here = remove > 0
            ks = v_ks(with_.color[where][here].astype(np.float64)) * remove[here][:, None]
            ridge[k] += np.bincount(spot[here], remove[here], nb)
            for q in range(24):
                ridge_ks[k, :, q] += np.bincount(spot[here], ks[:, q], nb)
            if with_.skip is not None:                         # не кроющая плёнка тоньше — светлее (как под ножом)
                share = np.where(h[k] > 1e-6, clamp((h[k] - remove) / np.maximum(h[k], 1e-6), 0.0, 1.0), 1.0)
                with_.skip[where] = np.power(np.asarray(with_.skip[where], np.float64), share[..., None]).astype(np.float32)
            _remove(with_, where, remove)
        # вал у оси оплывает к соседним местам (от высокого сечения к низкому)
        T = ridge.sum(0)
        stream = clamp(spread * (T[:-1] - T[1:]), -0.45 * T[1:], 0.45 * T[:-1])
        from_left = clamp(stream, 0, None) / np.maximum(T[:-1], 1e-12)
        from_right = clamp(-stream, 0, None) / np.maximum(T[1:], 1e-12)
        for m0 in (ridge, ridge_ks):
            but_ = m0[:, :-1] * (from_left[:, None] if m0.ndim == 3 else from_left)
            b_ = m0[:, 1:] * (from_right[:, None] if m0.ndim == 3 else from_right)
            m0[:, :-1] += b_ - but_
            m0[:, 1:] += but_ - b_
        # круглый лоб гонит вал к бокам: место в t от оси за шаг уходит на шаг · |t| / √(a² − t²); за радиусом касания
        # лоб вала не держит вовсе — всё уходит за бок
        step_along = clamp(1.0 - np.abs(along) / 1.5, 0.0, 1.0)   # на внешней стороне дуги шаги расходятся: полоса шире шага
        for side, sign in ((0, -1.0), (1, 1.0)):
            a = a_side[side]
            spots = [j for j in (range(nb // 2 - 1, -1, -1) if side == 0 else range(nb - nb // 2, nb))]
            if nb % 2 and side == 1:
                spots = [nb // 2] + spots                     # место на оси (нечётное число мест) — к правому боку
            ushlo, ushlo_ks = np.zeros(L), np.zeros((L, 24))
            for j in spots:                                   # от оси к боку: пришедшее из соседа идёт дальше тем же шагом
                ridge[:, j] += ushlo
                ridge_ks[:, j] += ushlo_ks
                t = abs(tj[j])
                share = 1.0 if t >= a else min(0.5 * t / (np.sqrt(a * a - t * t) * shb + 1e-9), 1.0)
                ushlo, ushlo_ks = ridge[:, j] * share, ridge_ks[:, j] * share
                ridge[:, j] -= ushlo
                ridge_ks[:, j] -= ushlo_ks
            V = float(ushlo.sum())
            if V <= 0:
                continue
            # валик привален к боку конца: изнутри его держит круглый бок (просвет под ним над краской — c(t)), снаружи —
            # откос, что держит масло (κ, h на px); сечение A = V / шаг пути — докуда откос дошёл, t_к, по площади
            c = np.where(tt < R, (R - np.sqrt(np.maximum(R * R - tt * tt, 0.0)) - (R - np.sqrt(max(R * R - a * a, 0.0)))) / hih, np.inf)
            c = np.where(tt >= a, c, 0.0)
            area = (clamp(np.minimum(c[None, :], κ * (end_points[:, None] - tt[None, :])), 0.0, None)).sum(1) * (tt[1] - tt[0])
            t_k = float(np.interp(V / 0.5, area, end_points))
            t = sign * across
            tc = clamp(t, 0.0, R)
            gap_map = np.where(t < R, (R - np.sqrt(R * R - tc * tc) - (R - np.sqrt(max(R * R - a * a, 0.0)))) / hih, np.inf)
            shape = clamp(np.minimum(gap_map, κ * (t_k - t)), 0.0, None) * (t >= a) * step_along
            total = float(shape.sum())
            if total <= 0:                                    # валик ушёл за край холста — с ним и краска
                continue
            for k, with_ in enumerate(all_items):
                if ushlo[k] > 0:
                    _polozhit_v_ramke(with_, where, shape / total * ushlo[k], ushlo_ks[k] / ushlo[k])
        x0, y0 = min(x0, x - m_), min(y0, y - m_)
        x1, y1 = max(x1, x + m_ + 1), max(y1, y + m_ + 1)
    if last is not None:
        com(last)
    if shifted <= 0:
        live_ones = path[:, 2] > _STYLUS[4]
        return Scratched(rectangle=None, length=0.0, to_bottom=0.0, remaining=None, on_hard=0.0, width=0.0, deeper=0.0, shifted=0.0, mm3=0.0,
                           why=('нажим 0 по всему ходу: конец над холстом' if not live_ones.any() else
                                   'под концом сырой краски нет или нажим слаб: конец прошёл над ней (зазор — по нажиму, '
                                   f'на твёрдое конец садится с нажима {_STYLUS[0]:g}); сухое и схватившееся черенок не берёт'))
    return Scratched(rectangle=(int(np.floor(x0)), int(np.floor(y0)), int(np.ceil(x1)), int(np.ceil(y1))),
                       length=length, to_bottom=bottom / max(length, 1e-9), remaining=float(np.median(film)) * _SHADOW[0] / 8.0, on_hard=hard / max(length, 1e-9),
                       width=float(np.median(widths)),
                       deeper=deeper * _SHADOW[0] / 8.0, shifted=shifted, mm3=shifted * (_SHADOW[0] / 8.0) / (pm * pm), why=None)


def remove(canvas, points, tool, width, seed, layer=None):
    """Снять сырую краску по ходу (К8.4). инструмент — 'тряпка', 'скребок' или 'черенок' (К-14а: краску не снимает,
    а раздвигает в валики; ответ — `Процарапано`); слой — имя слоя или None (все)."""
    if tool not in TOOLS:
        raise ValueError(f'снятие: инструмент — {", ".join(TOOLS)}, не {tool!r}')
    if not width > 0:
        raise ValueError('снятие: ширина — больше нуля')
    layers = [with_ for name, with_ in canvas.layers.items() if layer is None or name == layer][::-1]     # сверху вниз
    if not layers:
        return
    canvas._to_records(None)
    if tool == 'stylus':                              # чужой слой (при `слой=`) для конца — твёрдое
        return stylus(canvas, points, float(width), layers, list(canvas.layers.values())[::-1])
    (rag if tool == 'rag' else scraper)(canvas, points, float(width), seed, layers)
