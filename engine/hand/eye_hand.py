"""Глаз руки вживую (Рм-4): что рука видит на холсте до хода и дорисовка островов грунта.

Глаз смотрит не весь холст и не каждый ход. Холст он помнит плитками `ПЛИТКА_ММ`: кусок холста (плитку с соседними)
берёт, когда ход впервые заходит в неё (на ядрах ждёт только мазки этой плитки — `Холст._под_рукой`, очередь остальных считается
дальше), и потом дописывает в неё свои ходы сам, по памяти; память сбрасывается, когда холст и так досчитан — модель
посмотрела на него или правит мимо кисти, — и следующий ход берёт плитки заново. Письмо идёт фразами по 3–7 ходов
(`ЖиваяРука.фраза`); между фразами рука отходит глазом; ход дальше `ПОЛЕ_ММ` от места фразы — новая фраза.

До хода: под началом, серединой и концом — грунт, своя краска или чужая. По сырой краске кисть вязнет — рука идёт
медленнее и легче; впереди за концом чужая краска — рука тормозит у границы и целит точнее; перед точным местом
(короткий ход в важном месте) — примерка в воздухе.

Дорисовка: когда фраза кончена и рука отошла глазом, она ищет острова голого грунта внутри того, что уже закрывала
своими ходами (след задуманных путей шириной `СЛЕД` кисти, без кромки `КРОМКА_ММ`), — не зону и не то, что модель
оставила между ходами. Остров от `ОСТРОВ_ММ2` — один ход по его длинной оси (круглый остров — по ходу соседнего
мазка; остров короче ширины кисти — одно короткое касание кистью поперёк него), кистью хода, что там лежит, краской, которая на самом деле лежит вокруг
острова (цвет берётся с холста, не из строки соседнего хода). Волосяные щели уже `2 · ЩЕЛЬ_ММ` — не острова. Ходы
дорисовки идут через ту же руку и в журнал — с пометкой "arm_fill". Когда рука смотрит: по ходу письма — место
фразы, после которой легло `ОТСТАВАНИЕ` ходов, и только крупные острова (от `КРУПНЫЙ_ММ2`); до любого чтения холста
моделью и до правки мимо кисти — всё, что осталось, и мелкое. Взгляд на ядрах ждёт мазки своего места — поэтому
свежие ходы рука по ходу письма не смотрит: очередь мазков не стоит.

Всё считается в клетках `КЛЕТОК_НА_ММ` на мм — от плотности холста не зависит."""
import math

import numpy as np

CELLS_ON_MM = 4.0
FIELD_MM = 30.0            # ход дальше этого от места фразы — рука перешла, новая фраза
TILE_MM = 16.0          # плитка памяти глаза
OUTSKIRTS = 3                # взгляд берёт плитку и столько соседних в каждую сторону (7 × 7 плиток — 112 мм)
LAG = 48           # ходов: по ходу письма рука смотрит дыры фразы, когда после неё легло столько ходов (свежие
                          # ещё считаются на ядрах — взгляд ждал бы их, а очередь стояла бы)
TRACE = 0.8                # доля ширины кисти: что ход «хотел закрыть»
RIM_MM = 0.8           # кромка задуманного — не дыра (край пятна рваный сам по себе)
SLIT_MM = 0.25            # щель уже двух таких — волос между прядями, не остров
OSTROV_MM2 = 2.0          # остров грунта от этой площади дорисовывается
KRUPNYI_MM2 = 8.0         # по ходу письма (фраза назад) — только такие; мельче ждут, пока модель посмотрит на холст
V_KRASKE = 0.75           # доля кольца вокруг острова под краской: меньше — это край пятна, а не остров
BARE = 0.5                # просвет грунта от этого — голо (как порог `х.просвет`)
BEHIND_END_MM = 3.5        # куда глаз смотрит за концом хода
OWN = 0.22               # сумма разниц линейного цвета: ближе — своя краска
ISLANDS_BEHIND_VIEW = 12
CIRCLES = 2                # сколько раз рука возвращается к месту, где дорисовала


def path_intentions(d, seed):
    """Путь, которым ход задуман (px холста, (n, 2)), по строке журнала до руки; None — не ход кисти по пути."""
    from .patch import vid_hoda, path_engine, _points
    kind, _ = vid_hoda(d)
    try:
        if kind in ('targets', 'yadro'):
            return np.asarray(path_engine(d, seed), float)[:, :2]
        if kind == 'wet_rows':
            A = _points(d)
            return None if A is None or len(A) < 2 else np.asarray(A[:, :2], float)
    except (ValueError, TypeError, KeyError):
        return None
    return None


def _own_color(d):
    """Цвет краски хода, линейный, — если в строке одна краска цветом; иначе None (набор, живая краска)."""
    c_ = d.get('color')
    if isinstance(c_, (list, tuple)) and len(c_) == 3 and all(isinstance(v, (int, float)) for v in c_):
        from brush.paint import v_lineinyi
        return np.asarray(v_lineinyi(c_), np.float32)
    return None


def _cells(a, shape):
    """Поле в px -> клетки (среднее по клетке)."""
    from PIL import Image
    if a.ndim == 3:
        return np.dstack([_cells(a[..., i], shape) for i in range(a.shape[2])])
    return np.array(Image.fromarray(np.ascontiguousarray(a, np.float32), 'F').resize((shape[1], shape[0]), Image.BOX))


class Eyehand:
    def __init__(self, h_):
        self.px = float(h_.px_on_mm or 8.0)
        self.g_ = min(CELLS_ON_MM, self.px)                      # клеток на мм
        self.k = self.px / self.g_                                 # px в клетке
        self.V_, self.SH_ = int(math.ceil(h_.full_height / self.k)), int(math.ceil(h_.full_width / self.k))
        self.canvas = (int(h_.full_width), int(h_.full_height))
        self.intended = np.zeros((self.V_, self.SH_), bool)
        self.strokes = []            # задуманные ходы: путь (клетки), ширина (клетки), кисть, поля вызова, этап, объект
        self.frames = []           # их рамки в клетках (x0, y0, x1, y1)
        self.T = int(round(TILE_MM * self.g_))
        self.tiles = {}          # (ty, tx) -> [просвет, цвет, сыро] клетками: что глаз помнит о холсте
        self.goes = False         # фраза начата
        self.when = False         # пора смотреть дыры по ходу письма
        self.stroke_count = 0
        self.phrase = None         # рамка ходов текущей фразы, клетки
        self.to_view = 0
        self.queue = []         # [рамка фразы (клетки), круг]: ждут взгляда на дыры
        self.views = self.finished = 0

    # ------------------------------------------------------------------ взгляд
    def _frame(self, P, field):
        x0, y0 = np.floor(P.min(0) - field).astype(int)
        x1, y1 = np.ceil(P.max(0) + field).astype(int) + 1
        return max(x0, 0), max(y0, 0), min(x1, self.SH_), min(y1, self.V_)

    def _take(self, h_, r):
        """Кусок холста по рамке в клетках -> (просвет, цвет, сыро) клетками."""
        k = self.k
        px = (int(r[0] * k), int(r[1] * k), min(int(math.ceil(r[2] * k)), self.canvas[0]), min(int(math.ceil(r[3] * k)), self.canvas[1]))
        p_, c_, with_ = h_._under_hand(px)
        shape = (r[3] - r[1], r[2] - r[0])
        self.views += 1
        if p_.shape == shape:
            return np.array(p_), np.array(c_), np.array(with_)
        return _cells(p_, shape), _cells(c_, shape), _cells(with_, shape)

    def _tile(self, h_, ty, tx):
        p_ = self.tiles.get((ty, tx))
        if p_ is None:
            # взгляд: плитка и соседние на `ОКРУГА` плиток одним куском — пока рука пишет здесь, глаз холста не ждёт
            T = self.T
            y0, y1 = max(ty - OUTSKIRTS, 0), min(ty + OUTSKIRTS, (self.V_ - 1) // T)
            x0, x1 = max(tx - OUTSKIRTS, 0), min(tx + OUTSKIRTS, (self.SH_ - 1) // T)
            r = (x0 * T, y0 * T, min((x1 + 1) * T, self.SH_), min((y1 + 1) * T, self.V_))
            piece = self._take(h_, r)
            for j in range(y0, y1 + 1):
                for i in range(x0, x1 + 1):
                    if (j, i) not in self.tiles:
                        where = (slice(j * T - r[1], min((j + 1) * T, self.V_) - r[1]), slice(i * T - r[0], min((i + 1) * T, self.SH_) - r[0]))
                        self.tiles[j, i] = [np.array(a[where]) for a in piece]
            p_ = self.tiles[ty, tx]
        return p_

    def forget(self):
        """Холст досчитан или правлен мимо кисти: память глаза — заново с холста."""
        self.tiles.clear()

    def _what(self, h_, p, own_paint):
        """В точке p (клетки холста): (есть ли краска, чужая ли она, сырая ли)."""
        x, y = int(p[0]), int(p[1])
        if not (0 <= x < self.SH_ and 0 <= y < self.V_):
            return False, False, False
        T = self.T
        p_, c_, with_ = self._tile(h_, y // T, x // T)
        x, y = x % T, y % T
        if p_[y, x] >= BARE:
            return False, False, False
        foreign_side = own_paint is not None and float(np.abs(c_[y, x] - own_paint).sum()) >= OWN
        return True, foreign_side, bool(with_[y, x] > 0.05)

    def before_stroke(self, h_, d, path_px, hand):
        """Что глаз видит под задуманным ходом -> функция для `патч.провести_строку` (ход -> поправки руке) или None."""
        P = path_px / self.k
        if self.goes and self.phrase is not None:
            f, field = self.phrase, FIELD_MM * self.g_
            if not (f[0] - field <= P[0, 0] <= f[2] + field and f[1] - field <= P[0, 1] <= f[3] + field):
                self.end_phrases(hand)                             # рука перешла на другое место — новая фраза
        if not self.goes:
            self.goes, self.to_view = True, hand.phrase()
        own_paint = _own_color(d)
        d_ = P[-1] - P[max(len(P) - 4, 0)]
        n = float(np.hypot(*d_))
        behind = P[-1] + (d_ / n if n > 1e-6 else 0.0) * BEHIND_END_MM * self.g_
        under = [self._what(h_, p, own_paint) for p in (P[0], P[len(P) // 2], P[-1])]
        syroe = sum(1 for exists, _, wet_amount in under if exists and wet_amount) / 3.0
        ahead = self._what(h_, behind, own_paint)
        u_kraya = ahead[1] and not under[2][1]
        length = float(np.sum(np.hypot(*np.diff(P, axis=0).T))) / self.g_

        def corrections(stroke_t):
            sq = {'brake': 0.10 * syroe, 'easier': 1.0 - 0.10 * syroe}
            if u_kraya:
                stroke_t['tolerance'] = 0.6 * stroke_t.get('tolerance', 3.0)
                sq['brake'] += 0.12
            if stroke_t.get('interest', 0.5) >= 0.75 and length < 15.0:
                sq['exacter'] = 0.65                                # примерка перед точным местом
            return sq
        return corrections

    def posle_hoda(self, d, path_px, brush, hand):
        """Ход принят: он — задуманное рукой и последнее, что лежит в памяти глаза; фраза идёт к концу."""
        from PIL import Image, ImageDraw
        P = path_px / self.k
        w = float(d.get('size', 16.0)) / self.k
        r = self._frame(P, 0.5 * w + 1)
        covers = (brush is not None and d.get('load') != 'dry' and d.get('reserve') is None
                 and float(d.get('opacity', 1.0)) >= 0.5 and not d.get('medium'))
        if r[2] > r[0] and r[3] > r[1]:
            m_ = Image.new('L', (r[2] - r[0], r[3] - r[1]), 0)
            ImageDraw.Draw(m_).line([(float(x - r[0]), float(y - r[1])) for x, y in P], fill=255,
                                   width=max(1, int(round(TRACE * w))), joint='curve')
            m_ = np.asarray(m_) > 0
            if covers:
                self.intended[r[1]:r[3], r[0]:r[2]] |= m_
                self.strokes.append(dict(P=P, w=w, brush=brush, layer=d.get('layer', 'base'), load=d.get('load'),
                                      stage=d.get('stage'), subject=d.get('object')))
                self.frames.append(r)
                self.phrase = r if self.phrase is None else (min(self.phrase[0], r[0]), min(self.phrase[1], r[1]),
                                                         max(self.phrase[2], r[2]), max(self.phrase[3], r[3]))
            own_paint, T = _own_color(d), self.T                       # свой ход — в память глаза (в плитки, что уже взяты)
            for ty in range(r[1] // T, (r[3] - 1) // T + 1):
                for tx in range(r[0] // T, (r[2] - 1) // T + 1):
                    pl = self.tiles.get((ty, tx))
                    if pl is None:
                        continue
                    a = (max(r[0], tx * T), max(r[1], ty * T), min(r[2], (tx + 1) * T), min(r[3], (ty + 1) * T))
                    part = m_[a[1] - r[1]:a[3] - r[1], a[0] - r[0]:a[2] - r[0]]
                    dest = (slice(a[1] - ty * T, a[3] - ty * T), slice(a[0] - tx * T, a[2] - tx * T))
                    pl[0][dest][part] = 0.0
                    pl[2][dest][part] = 1.0
                    if own_paint is not None:
                        pl[1][dest][part] = own_paint
        self.stroke_count += 1
        self.to_view -= 1
        if self.to_view <= 0:
            self.end_phrases(hand)
        if not self.when and any(z_[1] == 0 and self.stroke_count - z_[2] >= LAG for z_ in self.queue[:4]):
            self.when = True

    def end_phrases(self, hand):
        """Фраза кончилась: рука отходит глазом; место фразы — в очередь на взгляд по дырам."""
        if not self.goes:
            return
        hand.moved_away()
        if self.phrase is not None:
            self.queue.append([self.phrase, 0, self.stroke_count])
        self.phrase, self.goes = None, False

    # ------------------------------------------------------------------ дорисовка
    def islands(self, h_, frame, ploshchad_mm2=OSTROV_MM2):
        """Острова грунта (от `площадь_мм2`) внутри задуманного в рамке (клетки): список ходов дорисовки, крупные первыми."""
        from scipy import ndimage
        g_ = self.g_
        field = int(math.ceil((RIM_MM + 2.0) * g_))
        r = (max(frame[0] - field, 0), max(frame[1] - field, 0), min(frame[2] + field, self.SH_), min(frame[3] + field, self.V_))
        if r[2] - r[0] < 3 or r[3] - r[1] < 3:
            return []
        rear = self.intended[r[1]:r[3], r[0]:r[2]]
        if not rear.any():
            return []
        inside = ndimage.binary_erosion(rear, iterations=max(1, int(round(RIM_MM * g_))))
        if not inside.any():
            return []
        gap_map, color, _ = self._take(h_, r)
        hole = (gap_map >= BARE) & inside
        if not hole.any():
            return []
        slit = int(round(SLIT_MM * g_))
        if slit:
            hole = ndimage.binary_opening(hole, iterations=slit)
        marks, n = ndimage.label(hole, structure=np.ones((3, 3), bool))
        if not n:
            return []
        areas = np.bincount(marks.ravel(), minlength=n + 1)
        closed = gap_map < 0.2
        out = []
        for j in np.argsort(-areas[1:], kind='stable') + 1:
            if areas[j] < ploshchad_mm2 * g_ * g_ or len(out) >= ISLANDS_BEHIND_VIEW:
                break
            stroke_t = self._stroke_t_along_island(marks == j, r, color, closed)
            if stroke_t is not None:
                out.append(stroke_t)
        return out

    def _stroke_t_along_island(self, island, r, color, closed):
        from scipy import ndimage
        g_ = self.g_
        yx = np.argwhere(island)
        p = yx[:, ::-1].astype(float) + 0.5 + np.array([r[0], r[1]])                 # клетки холста, (x, y)
        c_ = p.mean(0)
        # краска — та, что лежит вокруг острова
        around = ndimage.binary_dilation(island, iterations=max(2, int(round(1.5 * g_)))) & ~island
        ring = around & closed
        if int(ring.sum()) < 4 or ring.sum() < V_KRASKE * around.sum():
            return None                                            # вокруг грунт: край пятна, не остров в краске
        paint = _main_color(color[ring])
        # кто здесь работал: последний из задуманных ходов, чей след накрывает остров; нет такого — ближайший
        own, dir_, better = None, None, None
        R = np.asarray(self.frames, float)
        field = 2.0 * g_
        about = np.nonzero((R[:, 0] - field <= c_[0]) & (c_[0] <= R[:, 2] + field) & (R[:, 1] - field <= c_[1]) & (c_[1] <= R[:, 3] + field))[0]
        for i in about[::-1]:
            h = self.strokes[i]
            d2 = np.hypot(*(h['P'] - c_).T)
            k = int(np.argmin(d2))
            measure_kind = float(d2[k]) - 0.5 * h['w']
            if better is None or measure_kind < better:
                a, b = h['P'][max(k - 2, 0)], h['P'][min(k + 2, len(h['P']) - 1)]
                own, dir_, better = h, b - a, measure_kind
            if measure_kind <= 0.0:
                break
        if own is None:
            return None
        n = float(np.hypot(*dir_))
        dir_ = dir_ / n if n > 1e-6 else np.array([1.0, 0.0])
        if len(p) >= 3:
            _, v = np.linalg.eigh(np.cov((p - c_).T))
            axis = v[:, 1]
        else:
            axis = dir_
        along = (p - c_) @ axis
        across = (p - c_) @ np.array([-axis[1], axis[0]])
        L, W = float(np.ptp(along)) + 1.0, float(np.ptp(across)) + 1.0
        if W > 0.7 * L:                                            # остров без длинной оси — по ходу соседнего мазка
            axis = dir_
            along = (p - c_) @ axis
            across = (p - c_) @ np.array([-axis[1], axis[0]])
            L, W = float(np.ptp(along)) + 1.0, float(np.ptp(across)) + 1.0
        elif float(axis @ dir_) < 0:
            axis = -axis
            along = -along
        supply = 0.3 * g_
        if L <= 0.9 * own['w']:
            # остров короче ширины кисти: кисть ставится вдоль него и идёт поперёк, коротко — один мазок-касание
            # (ход вдоль острова тянул бы след на всю длину ворса за его концы)
            pop = np.array([-axis[1], axis[0]])
            if float(pop @ dir_) < 0:
                pop = -pop
            middle = c_ + axis * 0.5 * (along.min() + along.max()) + np.array([-axis[1], axis[0]]) * 0.5 * (across.min() + across.max())
            half = max(0.5 * W + supply, 0.75 * g_)
            a, b = middle - pop * half, middle + pop * half
            share = 1.0
        else:
            a, b = c_ + axis * (along.min() - supply), c_ + axis * (along.max() + supply)
            share = W / own['w']
        # кисть — та, что здесь работала: на ней краска этого места (чужая кисть принесла бы свою грязь)
        h = own
        return dict(a=a * self.k, b=b * self.k, paint=paint, brush=h['brush'], width=h['w'] * self.k, share=share,
                    layer=own['layer'], load=h['load'], stage=own['stage'], subject=own['subject'])

    def views(self, all_items):
        """Места фраз, что пора смотреть. все=True — модель смотрит на холст: вся очередь (и она пустеет). Иначе — по
        ходу письма (`пора`): фразы, которых рука ещё не смотрела; они остаются в очереди — мелкое ждёт модели."""
        if all_items:
            while self.queue:
                yield self.queue.pop(0)[:2]
        else:
            for z_ in self.queue:
                if z_[1] == 0 and self.stroke_count - z_[2] >= LAG // 2:
                    yield z_
        self.when = False


def _main_color(c):
    """Цвета клеток вокруг острова (линейные, (n, 3)) -> sRGB 0–255 краски, которой вокруг больше: остров на стыке
    двух красок берёт одну из них, а не их середину."""
    from brush.paint import from_linear
    c = np.asarray(c, np.float64)
    for _ in range(3):                                             # пока вокруг разные краски — берём ту, которой больше
        m = c.mean(0)
        if len(c) < 8:
            break
        _, v = np.linalg.eigh(np.cov((c - m).T))
        t = (c - m) @ v[:, 2]
        if float(t.std()) <= 0.025:
            break
        border = 0.5 * (float(t.min()) + float(t.max()))
        for _ in range(4):                                         # две кучи по главной оси цвета
            below = t <= border
            if below.all() or not below.any():
                break
            border = 0.5 * (float(t[below].mean()) + float(t[~below].mean()))
        below = t <= border
        if below.all() or not below.any():
            break
        c = c[below] if below.sum() >= (~below).sum() else c[~below]
    m = c.mean(0)
    return tuple(int(round(v)) for v in np.clip(from_linear(m) * 255.0, 0, 255))
