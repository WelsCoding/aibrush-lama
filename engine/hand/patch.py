"""Рука патчем: готовый журнал мазков -> тот же журнал, где ходы проведены рукой (Рм-1 — кисть по опорным точкам; Рм-2 —
сырые точки, инструменты, лента).

    python3 -m рука.патч вход.jsonl выход.jsonl [--сила 0.15] [--человек N] [--зерно N] [--сила-объекта лицо=0.1 …]
                        [--без-сырых] [--лента]

Запуск — из папки `движок/` (как `python3 -m кисть.повтор`). Движок не трогается: на выходе обычный журнал, его кладёт
обычный повтор, руку повтор не считает — точки хода лежат в строке готовыми ("core").

Сила: 0 — журнал как есть, байт в байт; к 0,3 геометрия хода целиком от руки; выше — рука размашистее (потолка нет).
Число — на весь журнал; `--сила-объекта имя=число` (можно несколько раз) — своя сила объекту (поле "object" строки
или последней пометки). «Человек» (постоянное у руки: правша или левша, опора, уклон, размах, хват) и «зерно»
(поток случая этого раза) без ключа берутся случайно, один раз, печатаются и пишутся в строку холста:
    "arm": {"person": N, "seed": N, "strength": 0.15, "by_object": {…}, "who": "patch"}
Те же вход, сила, человек и зерно — тот же выход байт в байт.

Строка хода по опорным точкам, которую провела рука: вместо "ctrl", "end", "entry", "pressure", "path_seed", "path_rng", "angle" — "core"
(готовые точки: x, y, нажим, dt мс, наклон °, азимут рад[, поворот °]) и "arm_from" — исходное намерение: убранные поля
как были и порядок ключей строки. Ход, который рука сделала в два касания, — две строки, вторая с "arm_part": 1.
По "arm_from" журнал патчится заново (патч сперва возвращает строки к исходным) и при силе 0 возвращается к исходному.

Что берётся из строки как намерение: опорные точки (цели), изгиб — по соседним точкам, нажим, ширина кисти (допуск
цели — от неё), вид конца (остановка — приказ «медленно», отрыв и смахивание — «быстро»), объект и этап (интерес к
месту). Вход, тело и конец нажима — всегда те, что выбрала модель: рука нажим только качает.
К ходу движка прибавляется увод руки от её намерения (дуг через цели), а не разница двух ходов: гладкая кривая по
редким опорным точкам остаётся гладкой; у хода в три и больше опорных точек цели руки берутся с кривой движка. Время
шага — как у движка, рука его качает до 1,3 раза в степени силы (у цели медлит, но не встаёт). Точки хода пишутся
реже (`РЕДКО_PX`): без выброшенной точки прямая между соседями уходит от хода не дальше 0,2 px.

Рм-2 — сырые ходы и инструменты. Строка с готовым путём ("core", "points") — намерение целиком: рука берёт из пути
немногие цели (упрощённая ломаная), ведёт к ним свой ход, и к записанным точкам прибавляется только то, чем ход руки
разошёлся с её же намерением: снос, дуга рычага, срез угла, недолёт; темп (dt) и нажим качаются вокруг записанных.
Точек столько же, столбцы наклона, азимута и поворота — как записала модель; мелкая форма пути остаётся её. Исходные
точки — в "arm_from". Ручка `сырые` (`--без-сырых`) — такие строки как есть. Ход по опорным точкам с профилем по ходу
("pressure_along", "rotation_along", "tilt_along", "azimuth_along") сперва считается точками ядра, как их кладёт
повтор, и идёт тем же путём; с отрывом по ходу (множитель 0) — как есть. Увод от записанного пути ограничен: не дальше
4 мм на единицу силы (0,15 — до 0,6 мм), и у хода по опорным точкам тоже.
Инструменты — своя мера силы руки (`МЕРА`): кисть 1; мастихин 0,6; черенок 0,8; тряпка 1; скребок и нож 0,5 (твёрдая
кромка идёт ровнее ворса). Лента скотча (`--лента`, по умолчанию выключено) — малая ошибка места и угла: 2 мм и 2° на
единицу силы (0,15 — 0,3 мм и 0,3°), маска сдвинута и довёрнута вокруг своей середины, исходная — в "arm_from".
Как есть всегда: тычок в одну точку, набор линий ("lines"), ход короче 0,5 мм.
Глаза и дорисовки в патче нет: холста рука не видит. Состояние (разогрев, усталость, уверенность, внимание, скука,
кураж, сеансы) идёт по журналу от мазка к мазку; пометка этапа — пауза. Большой журнал читается строкой за строкой."""
import argparse
import hashlib
import json
import math
import os
import secrets
import shutil
import sys
import time

import numpy as np

_ENGINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ENGINE not in sys.path:
    sys.path.insert(0, _ENGINE)

from .motion import Human, v_tochki          # noqa: E402
from .alive import Livehand                # noqa: E402

FORCE = 0.15                                  # Den 27.11 00:49 +04: «По умолчанию 0.15»
HEADER = 'arm'                            # поле строки холста ("hand" занято нажимом руки)
INTENTION = 'arm_from'                       # поле строки мазка: исходные поля хода
PART = 'arm_part'                           # поле строки мазка: второе и дальше касание того же хода
PATCHED = 'arm_fill'                        # поле строки мазка: ход дорисовки руки вживую (Рм-4) — намерения модели за ним нет
ORDER = {'stop': 0.35, 'lift_off': 0.8, 'swiping': 0.9}
ALONG_STROKE = ('pressure_along', 'load_along', 'rotation_along', 'tilt_along', 'azimuth_along')
V_YADRO = ('pressure_along', 'rotation_along', 'tilt_along', 'azimuth_along')      # эти профили уходят в точки ядра
REMOVE = ('ctrl', 'end', 'entry', 'pressure', 'path_seed', 'path_rng', 'angle')
_STROKE = ('ctrl', 'points', 'core')
# Рм-2: своя мера силы руки у инструмента — твёрдая кромка идёт ровнее ворса, лента ложится почти по месту
MEASURE = {'brush': 1.0, 'palette_knife': 0.6, 'stylus': 0.8, 'rag': 1.0, 'scraper': 0.5, 'knife': 0.5}
DRIFT_MM = 4.0                                # дальше стольких мм на единицу силы рука от записанного пути не уходит
BAND_MM, BAND_GRAD = 2.0, 2.0              # ошибка места и угла ленты на единицу силы
RARELY_PX = 0.2                               # ход руки по опорным точкам пишется точками реже: без выброшенной точки
#                                              прямая между соседями уходит от хода не дальше стольких px (None — все точки)
STEP_TIME = 1.3                            # во сколько раз рука качает время шага хода по опорным точкам (в степени силы);
#                                              при 2 плоская кисть оставляла засечку поперёк хода у каждой цели (стенд 267)
SHORT_MM = 0.5                            # сырой ход короче — касание на месте, как тычок: как есть
# имя объекта — всё, что рука знает о месте, кроме кисти и этапа: фон пишут свободнее, глаз — собраннее
_BACKGROUND = ('background', 'underpaint', 'imprimatura', 'sky', 'fill', 'distance', 'backgr', 'underpaint', 'sky')
_IMPORTANT = ('eye', 'glare', 'accent', 'light', 'face', 'nose', 'mouth', 'thin_map', 'detail', 'highlight', 'eye', 'face', 'detail')


# ---------------------------------------------------------------------------------------------- ход движка
class _Seeds:
    """Сид мазка строки, как его возьмёт повтор (`кисть.повтор._сид_строки`, `Холст.сид_мазка`): "seed"; без него у
    журнала с "seeds": "tree" — из сида листа, этапа, объекта и точек (и счёта строк с теми же точками выше); у
    прежнего — от номера строки. `на_выходе` — тот же счёт по строкам НОВОГО журнала: ход руки несёт свой "seed" и в
    счёт повтора не идёт, поэтому строке «как есть» ниже повтор дал бы другой сид — такой строке сид пишется."""

    def __init__(self):
        self.sheet, self.tree, self.replays, self.out = 0, False, {}, {}

    def canvas(self, d):
        self.sheet, self.tree = int(d.get('seed', 0)), d.get('seeds') == 'tree'

    def _key(self, d, txt):
        eh, resp_ = d.get('stage', txt['stage']), d.get('object', txt['object'])
        try:
            t_ = np.ascontiguousarray(d.get('core', d.get('points', d.get('ctrl'))), dtype=np.float64)
        except (TypeError, ValueError):
            return None
        h = hashlib.blake2b(json.dumps([self.sheet, None if eh is None else str(eh), None if resp_ is None else str(resp_),
                                        list(t_.shape)]).encode('utf-8'), digest_size=8)
        h.update(t_.tobytes())
        return int.from_bytes(h.digest(), 'little') >> 1

    @staticmethod
    def _seed(key, n):
        return int.from_bytes(hashlib.blake2b(key.to_bytes(8, 'little') + n.to_bytes(4, 'little'),
                                              digest_size=4).digest(), 'little') & 0x7FFFFFFF

    def seed(self, d, number, txt):
        if 'seed' in d:
            return int(d['seed'])
        if not self.tree:
            return number
        key = self._key(d, txt)
        if key is None:
            return number
        n = self.replays.get(key, 0)
        self.replays[key] = n + 1
        return self._seed(key, n)

    def on_output(self, d, txt):
        key = self._key(d, txt)
        if key is None:
            return None
        n = self.out.get(key, 0)
        self.out[key] = n + 1
        return self._seed(key, n)


def path_engine(d, seed_stroke):
    """Точки, которыми сам движок кладёт эту строку (как в `кисть.повтор`): x, y, нажим, dt — px журнала."""
    from brush import gesture, path_with_pressure
    from brush.path import generator_hoda
    ctrl = np.asarray(d['ctrl'], float)
    if 'path_rng' in d:
        rng = generator_hoda(d['path_rng'])
    else:
        rng = np.random.default_rng([int(d.get('path_seed', seed_stroke)), 7])
    pressure = float(d.get('pressure', 0.85))
    entry = None if d.get('entry') is None else float(d['entry'])
    size = float(d.get('size', 12.0))
    if 'end' in d:
        return np.asarray(gesture(ctrl, size, d['end'], rng, pressure=pressure, entry=entry), float)
    return np.asarray(path_with_pressure(ctrl, size, rng, pressure=pressure, entry=entry), float)


def yadro_dvizhka(d, seed_stroke):
    """Точки ядра строки с профилями по ходу, как их кладёт повтор: путь движка, углы кисти в руке ("rotation_along",
    "tilt_along", "azimuth_along"), нажим по ходу ("pressure_along"). Отрыв по ходу (множитель 0) — None."""
    from brush.replay import pressure_along, angles_along, sections_touches
    t_ = path_engine(d, seed_stroke)
    if any(d.get(k) is not None for k in ('rotation_along', 'tilt_along', 'azimuth_along')):
        t_ = angles_along(t_, d.get('rotation_along'), d.get('tilt_along'), d.get('azimuth_along'))
    if d.get('pressure_along') is not None:
        t_ = pressure_along(t_, d['pressure_along'])
        if sections_touches(t_, d['pressure_along']) is not None:
            return None
    return np.asarray(t_, float)


def _share(xy):
    s_ = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    return s_ / max(s_[-1], 1e-9)


def _v_predel(dx, dy, limit, drag=None, where=None):
    """Увод (dx, dy) плавно ограничен: не дальше `предел` (None — без предела). `снос` — память глаза (`живая.Снос`):
    среднее увода хода правится по ходам, уже лежащим под путём `где`. Ответ: dx, dy, длины увода."""
    if drag is not None and len(dx):
        m = np.array([dx.mean(), dy.mean()])
        m2 = drag(where, m)
        dx, dy = dx + (m2[0] - m[0]), dy + (m2[1] - m[1])
    r_ = np.hypot(dx, dy)
    if limit is None:
        return dx, dy, r_
    limit = max(float(limit), 1e-9)
    k_ = np.where(r_ > 1e-9, limit * np.tanh(r_ / limit) / np.maximum(r_, 1e-9), 1.0)
    return dx * k_, dy * k_, r_ * k_


def _sway(Hp, u, g):
    """Во сколько раз рука качает нажим в доле пути u (0–1): вокруг своего среднего, у концов хода — 1."""
    body = Hp > 0.5 * Hp.max()
    k_ = np.clip(Hp / max(float(np.median(Hp[body])), 1e-6), 0.6, 1.4)
    u_koncov = np.clip(np.minimum(u, 1 - u) / 0.12, 0, 1)               # вход и конец — как записаны
    return (1 + (k_ - 1) * u_koncov) ** g


def tempo_hand(hand, rec):
    """Во сколько раз этот ход руки дольше её обычного хода той же длины (собранная рука медленнее, беглая быстрее), 0,5–2."""
    f = lambda b: 0.15 + 0.80 * (1 - b) ** 1.6          # noqa: E731 — как `Рука._длительность`
    return float(np.clip(f(rec['b']) / f(hand.ch0.tempo), 0.5, 2.0))


def _support(stroke_t, px_mm, u):
    """Намерение руки — дуги через цели хода (мм) — точками в px в долях пути u (0–1)."""
    C_, bend = np.asarray(stroke_t['points'], float), stroke_t['curvature']
    f = np.linspace(0.0, 1.0, 33)
    O_ = np.vstack([_arc(C_[k], C_[k + 1], bend[k], f[(1 if k else 0):]) for k in range(len(C_) - 1)]) * px_mm
    uO = _share(O_)
    return np.column_stack([np.interp(u, uO, O_[:, 0]), np.interp(u, uO, O_[:, 1])])


def attach(H, E, force, limit=None, lead_away=None, tempo=1.0, drag=None, stroke_t=None, px_mm=8.0):
    """Ход руки H (px, столбцы ядра) привязан к ходу движка E: к силе 0 это ход движка, к силе 0,3 увод руки в полную
    меру, но не дальше `предел` px от хода движка (None — без предела). С `ход` (намерение руки, мм) к ходу движка
    прибавляется то, чем рука разошлась со своим же намерением — дугами через цели (как у сырых точек, `увести`):
    гладкая кривая движка между редкими опорными точками остаётся гладкой, а не ломается в целях; без `ход` —
    прежний счёт: разница хода руки и хода движка. Нажим — всегда профиль движка (вход, тело и
    конец выбрала модель), рука его только качает вокруг своего среднего. Наклон ручки растёт с силой. Время хода —
    как у движка (краска ложится по времени касания, а его выбрала модель), помноженное на `темп` в степени силы; по
    ходу время расходится, как шла рука (разгон, середина, торможение). `увод` — список: в него ложится медиана увода, px.
    `снос` — память глаза в px: f(путь, средний увод) -> средний увод (ходы одного места уходят вместе)."""
    g = float(np.clip(force / 0.3, 0.0, 1.0))
    uH, uE = _share(H[:, :2]), _share(E[:, :2])
    Ex, Ey, Ep = (np.interp(uH, uE, E[:, k]) for k in (0, 1, 2))
    out = H.copy()
    Oh, Ou = (Ex, Ey) if stroke_t is None else _support(stroke_t, px_mm, uH).T
    dx, dy, r_ = _v_predel(g * (H[:, 0] - Oh), g * (H[:, 1] - Ou), limit, drag, np.column_stack([Ex, Ey]))
    out[:, 0] = Ex + dx
    out[:, 1] = Ey + dy
    out[:, 2] = np.clip(Ep * _sway(H[:, 2], uH, g), 0, 1)
    if out.shape[1] > 3:
        if stroke_t is None:
            out[:, 3] = H[:, 3] * (float(E[:, 3].sum()) / max(float(H[:, 3].sum()), 1e-9)) * tempo ** g
        else:
            # время шага — как у движка в этой доле пути; рука его качает до `ШАГ_ВРЕМЕНИ` раз в степени силы:
            # у цели она медлит, но не встаёт — стоячая кисть оставляла шов поперёк хода
            dt = np.diff(np.interp(uH, uE, np.cumsum(E[:, 3])), prepend=0.0)
            ds = np.hypot(*np.diff(H[:, :2], axis=0).T)
            ρ = (H[1:, 3] / np.maximum(ds, 1e-9)) / max(float(H[1:, 3].sum()) / max(float(ds.sum()), 1e-9), 1e-9)
            dt[1:] *= np.clip(ρ, 1.0 / STEP_TIME, STEP_TIME) ** g
            out[:, 3] = dt * (float(E[:, 3].sum()) / max(float(dt.sum()), 1e-9)) * tempo ** g
    if out.shape[1] > 4:
        out[:, 4] *= g
    if lead_away is not None:
        lead_away.append(float(np.median(r_)))
    return out


def _rarer(t_, tolerance=RARELY_PX):
    """Точки хода руки (px; x, y, нажим, dt мс, наклон °, азимут рад, поворот °) — реже: остаются те, без которых
    прямая между соседями уходит от хода дальше `допуск`. Мера одна на все столбцы, в px места: нажим 0,01 — 0,2 px,
    время хода 1 мс — 0,3 px, наклон и поворот 1° — 0,3 px, азимут 0,04 рад — 0,2 px. Время выброшенных точек уходит
    следующей оставленной: время хода то же. Рука ставит точки через 0,4 px — журнал натюрморта рос впятеро; ядро
    между точками идёт по прямой, и на картинке разницы нет (стенд Движка 267: 0,3 из 255 в среднем)."""
    A = np.asarray(t_, float)
    n = len(A)
    if tolerance is None or n < 4:
        return A
    t = np.cumsum(A[:, 3])
    weight = [1.0, 1.0, 20.0, 0.3, 0.3, 5.0, 0.3]
    F = np.column_stack([A[:, 0], A[:, 1], A[:, 2] * weight[2], t * weight[3]] + [A[:, k] * weight[min(k, 6)] for k in range(4, A.shape[1])])
    s_ = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(A[:, :2], axis=0).T))])
    hold = np.zeros(n, bool)
    hold[[0, -1]] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        w = ((s_[a + 1:b] - s_[a]) / max(s_[b] - s_[a], 1e-9))[:, None]
        off = np.abs(F[a + 1:b] - (F[a] + w * (F[b] - F[a]))).max(axis=1)
        i = int(np.argmax(off))
        if off[i] > tolerance:
            m = a + 1 + i
            hold[m] = True
            stack += [(a, m), (m, b)]
    idx = np.nonzero(hold)[0]
    B = A[idx].copy()
    B[:, 3] = np.diff(np.concatenate([[0.0], t[idx]]))
    return B


# ---------------------------------------------------------------------------------------------- намерение
def _bends(P):
    """Опорные точки — гладкая кривая через них: изгиб отрезка = поворот касательной между его концами, °."""
    n = len(P)
    touch_map = np.zeros((n, 2))
    touch_map[0], touch_map[-1] = P[1] - P[0], P[-1] - P[-2]
    for i in range(1, n - 1):
        touch_map[i] = P[i + 1] - P[i - 1]
    cor = np.arctan2(touch_map[:, 1], touch_map[:, 0])
    return [math.degrees((cor[j + 1] - cor[j] + math.pi) % (2 * math.pi) - math.pi) for j in range(n - 1)]


def intention_from_lines(d, px_mm):
    P = np.asarray(d['ctrl'], float)[:, :2] / px_mm
    hold = np.concatenate([[True], np.hypot(*np.diff(P, axis=0).T) > 0.05])     # повтор точки на месте — не цель
    P = P[hold]
    if len(P) < 2:
        return None, None
    W = float(d.get('size', 16.0)) / px_mm
    stroke_t = dict(points=[tuple(p) for p in P], curvature=_bends(P), tolerance=float(np.clip(0.3 * W, 0.6, 4.0)),
               pressure=float(d.get('pressure', 0.8)) / 0.8, role=(d.get('object'), d.get('brush', d.get('tool'))))
    return stroke_t, ORDER.get(d.get('end'))


def _simplify(P, tolerance):
    """Сырой путь — в немногие цели: номера точек, без которых ломаная уходит от пути дальше допуска (мм)."""
    hold = np.zeros(len(P), bool)
    hold[[0, -1]] = True
    stack = [(0, len(P) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        d = P[b] - P[a]
        L = np.hypot(*d)
        Q = P[a + 1:b] - P[a]
        off = np.abs(Q[:, 0] * d[1] - Q[:, 1] * d[0]) / L if L > 1e-9 else np.hypot(*Q.T)
        i = int(np.argmax(off))
        if off[i] > tolerance:
            m = a + 1 + i
            hold[m] = True
            stack += [(a, m), (m, b)]
    return np.nonzero(hold)[0]


def intention_from_wet(A, d, px_mm, width_px):
    """Готовый путь (точки ядра A: x, y, нажим, …, px журнала) — намерение: цели — упрощённая ломаная (от 0,5 мм и
    грубее, пока целей больше десяти), изгиб — по соседним целям. Ответ: ход и номера точек-целей; None — рука не берёт."""
    P = A[:, :2] / px_mm
    tolerance = 0.5
    idx = _simplify(P, tolerance)
    while len(idx) > 10:
        tolerance *= 1.6
        idx = _simplify(P, tolerance)
    hold = np.concatenate([[True], np.hypot(*np.diff(P[idx], axis=0).T) > 0.05])
    if not hold[-1] and len(idx) > 2:                  # ход вернулся в начало: конец остаётся целью, сосед уходит
        hold[-1], hold[-2] = True, False
    idx = idx[hold]
    if len(idx) < 2 or idx[-1] != len(P) - 1 or (np.hypot(*np.diff(P[idx], axis=0).T) <= 0.05).any():
        return None, None
    C_ = P[idx]
    p = A[:, 2]
    pressure = float(np.median(p[p > 0.5 * p.max()])) / 0.8 if p.max() > 0 else 1.0
    W = width_px / px_mm
    stroke_t = dict(points=[tuple(q) for q in C_], curvature=_bends(C_), tolerance=float(np.clip(0.3 * W, 0.6, 4.0)),
               pressure=float(np.clip(pressure, 0.3, 1.25)), role=(d.get('object'), d.get('brush', d.get('tool'))))
    return stroke_t, idx


def _arc(A, B, curvature, f):
    """Точки на дуге от A к B с поворотом касательной на `изгиб`° в долях f (как `движение._на_дуге`, разом)."""
    Δ = math.radians(curvature)
    if abs(Δ) < 1e-4:
        return A + np.outer(f, B - A)
    chord = B - A
    R = np.hypot(*chord) / (2 * math.sin(Δ / 2))
    θ0 = math.atan2(chord[1], chord[0]) - Δ / 2
    C = A + R * np.array([math.cos(θ0 + math.pi / 2), math.sin(θ0 + math.pi / 2)])
    v = A - C
    c, s_ = np.cos(Δ * f), np.sin(Δ * f)
    return C + np.column_stack([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1]])


def lead(A, idx, stroke_t, pieces, force, px_mm, lead_away=None, tempo=1.0, drag=None):
    """Готовый путь A (px) через руку. К каждой записанной точке прибавляется то, чем ход руки (куски касания, мм)
    разошёлся с её же намерением — дугами через цели, — в той же доле пути: снос, дуга рычага, срез угла, недолёт.
    Увод растёт с силой до 0,3 и не дальше `УВОД_ММ`·сила. Нажим качается вокруг записанного (у концов — как записан),
    время шага — по ходу руки вокруг записанного (в 0,5–2 раза) и весь ход — в `темп` раз в степени силы. Точек столько
    же; столбцы от пятого — как были."""
    g = float(np.clip(force / 0.3, 0.0, 1.0))
    H = np.vstack(pieces)
    P = A[:, :2] / px_mm
    C_, bend = np.asarray(stroke_t['points'], float), stroke_t['curvature']
    n, m = len(P), len(idx) - 1
    s_ = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    j = np.clip(np.searchsorted(idx, np.arange(n), side='right') - 1, 0, m - 1)
    f = (s_ - s_[idx[j]]) / np.maximum(s_[idx[j + 1]] - s_[idx[j]], 1e-9)
    chords = np.hypot(*np.diff(C_, axis=0).T)
    half = np.radians(np.asarray(bend, float)) / 2
    Lc = chords * np.where(np.abs(half) > 1e-4, half / np.sin(np.where(np.abs(half) > 1e-4, half, 1.0)), 1.0)
    cum = np.concatenate([[0.0], np.cumsum(Lc)])
    u = (cum[j] + f * Lc[j]) / max(cum[-1], 1e-9)
    support = np.empty((n, 2))
    for k in range(m):
        here = j == k
        if here.any():
            support[here] = _arc(C_[k], C_[k + 1], bend[k], f[here])
    uH = _share(H[:, :2])
    dx, dy, r_ = _v_predel(g * (np.interp(u, uH, H[:, 0]) - support[:, 0]), g * (np.interp(u, uH, H[:, 1]) - support[:, 1]),
                           DRIFT_MM * force if DRIFT_MM else None, drag, P)
    out = A.copy()
    out[:, 0] += dx * px_mm
    out[:, 1] += dy * px_mm
    out[:, 2] = np.clip(A[:, 2] * np.interp(u, uH, _sway(H[:, 2], uH, g)), 0, 1)
    if A.shape[1] > 3 and np.isfinite(A[:, 3]).all():
        tH = np.cumsum(H[:, 3])
        τ = np.interp(u, uH, tH / max(tH[-1], 1e-9))
        du, dτ = np.diff(u), np.diff(τ)
        ρ = np.where(du > 1e-9, dτ / np.maximum(du, 1e-9), 1.0)
        out[1:, 3] = A[1:, 3] * (np.clip(ρ, 0.5, 2.0) * tempo) ** g
    if lead_away is not None:
        lead_away.append(float(np.median(r_)))
    return out


def lead_away_strip(d, force, r, px_mm):
    """Лента скотча с малой ошибкой места и угла: маска сдвинута (σ `ЛЕНТА_ММ`·сила) и довёрнута вокруг своей середины
    (σ `ЛЕНТА_ГРАД`·сила). Ответ: строка маски, сдвиг мм, угол °; пустая маска — None."""
    from scipy import ndimage
    from brush.tape import maska_v_stroku, mask_from_lines
    m_ = mask_from_lines(d['mask'], d['shape'])
    ys, xs = np.nonzero(m_)
    if not len(ys):
        return None
    sdvig = r.standard_normal(2) * BAND_MM * force                       # мм: по x, по y
    angle = float(r.standard_normal()) * BAND_GRAD * force
    c_ = np.array([ys.mean(), xs.mean()])
    c, s_ = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    M = np.array([[c, s_], [-s_, c]])                                   # откуда берётся пиксель выхода: поворот назад
    dest = c_ + np.array([sdvig[1], sdvig[0]]) * px_mm
    fresh = ndimage.affine_transform(m_.astype(np.float32), M, offset=c_ - M @ dest, order=1, mode='nearest') > 0.5
    return maska_v_stroku(fresh), (float(sdvig[0]), float(sdvig[1])), angle


def _points(d):
    """Готовые точки строки ("core" или "points") массивом; None — не числа или не таблица."""
    try:
        A = np.array(d['core'] if 'core' in d else d['points'], dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return A if A.ndim == 2 and len(A) >= 1 else None


def vid_hoda(d):
    """Как рука берёт строку мазка: ('target_', None) — ход по опорным точкам; ('core_', None) — опорные точки с профилем
    по ходу; ('wet_list', None) — готовые точки; (None, почему) — как есть."""
    if 'lines' in d:
        return None, 'lines_set'
    if 'ctrl' in d:
        try:
            c = np.asarray(d['ctrl'], float)
        except (TypeError, ValueError):
            return None, 'jab'
        if not (c.ndim == 2 and c.shape[1] >= 2 and len(c) >= 2 and bool((np.hypot(*np.diff(c[:, :2], axis=0).T) > 1e-6).any())):
            return None, 'jab'
        return ('yadro' if any(d.get(k) is not None for k in ALONG_STROKE) else 'targets'), None
    return 'wet_rows', None


def _hand(d):
    """Строка Рм-1: ход кисти по опорным точкам без профиля по ходу (рука строит весь путь и привязывает к ходу движка)."""
    return 'tool' not in d and any(k in d for k in _STROKE) and vid_hoda(d)[0] == 'targets'


def tool(d, shapes):
    """Чем сделан ход — имя для `МЕРА`: "tool" строки, мастихин (форма кисти или имя пресета) или кисть."""
    if 'tool' in d:
        return str(d['tool'])
    if shapes.get(d.get('brush')) == 'palette_knife' or 'palette_knife' in str(d.get('preset', '')):
        return 'palette_knife'
    return 'brush'


class Interest:
    """Интерес к месту (0 — фон, рука свободна; 1 — важное, рука собрана). Из "object" и "stage" строки (своих или
    последней пометки): чем уже кисти объекта среди кистей картины и чем позже этап, тем место важнее; имя объекта
    («фон», «глаза») — малая поправка. Где объекта и этапа нет — прежняя догадка: ширина кисти хода и счёт пометок.
    Собирается первым проходом журнала (`учесть` каждой строке, затем `готово`). Ширина хода — "size" строки, без
    него — ширина кисти из её строки "def"."""

    def __init__(self, records=None):
        self.Ws, self._along, self._stages, self.marks, self.widths = [], {}, [], 0, {}
        if records is not None:                           # разом: [(строка словарём, текущие этап и объект), …]
            for d, txt in records:
                self.account(d, txt)
            self.ready()

    def width(self, d):
        w = d.get('size')
        if w is None:
            w = self.widths.get(d.get('brush'))
        return None if w is None else float(w)

    def account(self, d, txt):
        if 'mark' in d:
            self.marks += 1
        if 'def' in d and isinstance(d.get('brush'), str):
            try:
                self.widths[d['brush']] = float((d['def'] or {}).get('width'))
            except (TypeError, ValueError):
                pass
            return
        if 'lines' in d or not any(k in d and isinstance(d[k], list) and len(d[k]) >= 2 for k in _STROKE):
            return
        w = self.width(d)
        resp_, eh = d.get('object', txt['object']), d.get('stage', txt['stage'])
        if w is not None:
            self.Ws.append(w)
            if resp_ is not None:
                self._along.setdefault(str(resp_), []).append(w)
        if eh is not None and eh not in self._stages:
            self._stages.append(eh)

    def ready(self):
        self.Ws = sorted(self.Ws) or [16.0]
        stages = self._stages
        if all(isinstance(eh, (int, float)) for eh in stages):
            stages.sort()
        self.stages = {str(eh): i / max(len(stages) - 1, 1) for i, eh in enumerate(stages)}
        self.subjects = {resp_: self._spot(float(np.median(w))) for resp_, w in self._along.items()}
        self.marks = max(1, self.marks)
        self._along = None

    def _spot(self, w):
        return float(np.searchsorted(self.Ws, w) / len(self.Ws))            # 0 — самая узкая кисть картины

    def __call__(self, d, txt, mark):
        w = self.width(d)
        spot = self._spot(self.Ws[len(self.Ws) // 2] if w is None else w)
        resp_, eh = d.get('object', txt['object']), d.get('stage', txt['stage'])
        if resp_ is None and eh is None:
            return float(np.clip(0.75 * (1 - spot) + 0.35 * mark / self.marks, 0, 1))
        word = 0.0
        if resp_ is not None:
            name = str(resp_).lower()
            spot = 0.6 * self.subjects.get(str(resp_), spot) + 0.4 * spot
            word = -0.12 * any(with_ in name for with_ in _BACKGROUND) + 0.12 * any(with_ in name for with_ in _IMPORTANT)
        stage = self.stages.get(str(eh), mark / self.marks) if eh is not None else mark / self.marks
        return float(np.clip(0.75 * (1 - spot) + 0.35 * stage + word, 0, 1))


# ---------------------------------------------------------------------------------------------- журнал
def _line(d):
    return json.dumps(d, ensure_ascii=False)


def _parse(l):
    s = l.strip()
    return json.loads(s) if s and not s.startswith('#') else {}


def _remove(l):
    """Строка журнала после патча -> исходная: (строка или None — строки не было, была ли в ней рука)."""
    if '"arm' not in l or l.lstrip().startswith('#'):
        return l, False
    d = json.loads(l)
    if PART in d or PATCHED in d:
        return None, True
    if INTENTION in d:
        n_ = d[INTENTION]
        fields = {**{k: v for k, v in d.items() if k != INTENTION}, **n_['fields']}
        return _line({k: fields[k] for k in n_['keys']}), True
    if HEADER in d and ('canvas' in d or 'note' in d):
        return (_line({k: v for k, v in d.items() if k != HEADER}) if 'canvas' in d else None), True
    return l, False


def remove_hand(journal_rows):
    """Журнал после патча -> исходный: строки с "arm_from" возвращаются к намерению (поля и порядок ключей — как были),
    строки "arm_part" и ходы дорисовки "arm_fill" (Рм-4) уходят, из строки холста уходит "arm". Журнал без руки
    возвращается как есть (те же строки)."""
    out, was = [], False
    for l in journal_rows:
        x, b_ = _remove(l)
        was = was or b_
        if x is not None:
            out.append(x)
    return out, was


def _forces(force, force_subjects):
    shared = FORCE if force is None else float(force)
    by = {str(k): float(v) for k, v in (force_subjects or {}).items()}
    if shared < 0 or any(v < 0 for v in by.values()) or not all(map(math.isfinite, [shared, *by.values()])):
        raise ValueError('сила руки — число от 0: 0 — журнал как есть, 0,15 — по умолчанию, к 0,3 геометрия хода целиком от руки')
    return shared, by


def _count(shared, by):
    return dict(hand=0, as_is=0, pieces=0, sessions=0, why={}, force=shared, force_subjects=by, removed=False,
                path_frac={}, tools={}, bands=0, drift_mm=None)


def run_line(d, seed_stroke, hand, txt, interest, mark, shapes, px_mm, shared, by, wet_rows, count, lead_away, eye=None):
    """Одна строка мазка или снятия (словарь) через руку — общий ход патча и живого письма (`рука.вживую`). Ответ:
    (новые строки словарями — первая с "arm_from", дальше касания с "arm_part"; None) или (None, почему как есть).
    `тек` — этап и объект от последней пометки, `интерес` — `Интерес`, `пометка` — сколько пометок выше, `формы` —
    {имя кисти: форма}; `счёт` и `увод` (мм) пополняются. `глаз` (Рм-4, только вживую) — функция: ход -> что рука
    делает иначе, увидев холст под ходом (`тормоз`, `точнее`, `легче` для `ЖиваяРука.ход`; допуск правит в самом ходе)."""
    out = []
    path, why = vid_hoda(d)
    than = tool(d, shapes)
    field = A = None
    if path == 'wet_rows':
        field = 'core' if 'core' in d else 'points'
        A = _points(d)
        if not wet_rows:
            path, why = None, 'raw points off'
        elif A is None or A.shape[1] < 3 or not np.isfinite(A[:, :3]).all():
            path, why = None, 'raw points without pressure'
        elif len(A) < 2 or float(np.sum(np.hypot(*np.diff(A[:, :2], axis=0).T))) < SHORT_MM * px_mm:
            path, why = None, 'jab' if len(A) < 2 else 'short stroke'
    if path is None:
        return None, why
    subject = d.get('object', txt['object'])
    with_ = (by.get(str(subject), shared) if subject is not None else shared) * MEASURE.get(than, 0.5)
    if with_ == 0:
        return None, 'force 0'
    if path == 'yadro':                               # профиль по ходу: точки ядра, как их кладёт повтор, дальше — как сырые
        try:
            A = yadro_dvizhka(d, seed_stroke)
        except ValueError:
            A = None
        if A is None or len(A) < 2:
            return None, 'break-off along the stroke'
    hand.force = with_
    idx = order = E = None
    if path == 'targets':
        stroke_t, order = intention_from_lines(d, px_mm)
        if stroke_t is not None:
            E = path_engine(d, seed_stroke)
        if stroke_t is not None and len(stroke_t['points']) >= 3:
            # кривая по редким опорным точкам: цели руки — с гладкой кривой движка, а не сами опорные точки
            # (дуги через них ломаются в точках, и ход выходил с изломом); нажим — как назвала модель
            along_curve, _ = intention_from_wet(E, d, px_mm, float(d.get('size', 16.0)))
            if along_curve is not None:
                stroke_t = {**along_curve, 'pressure': stroke_t['pressure']}
    else:
        stroke_t, idx = intention_from_wet(A, d, px_mm, interest.width(d) or 16.0)
    pieces = []
    if stroke_t is not None:
        if hand.time_step_away():
            hand.with_.novyi_seans()
            hand.hand.where = None
        stroke_t['interest'] = interest(d, txt, mark)
        pieces, rec = hand.stroke_t(stroke_t, order=order, **(eye(stroke_t) if eye is not None else {}))
        hand.saw(rec)
    if not pieces or not all(np.isfinite(k_).all() for k_ in pieces):
        return None, 'рука не провела'
    limit = DRIFT_MM * with_ * px_mm if DRIFT_MM else None
    drift_px = (lambda where, m: hand.drag(where / px_mm, m / px_mm) * px_mm) if hand.drag is not None else None
    if path == 'targets':
        flat = shapes.get(d.get('brush')) == 'flat'
        base = {k: v for k, v in d.items() if k not in REMOVE}
        if 'seed' not in base:
            base['seed'] = seed_stroke                    # ворс — с тем же сидом, что был у хода без руки
        time_ = float(E[:, 3].sum()) / max(sum(float(k_[:, 3].sum()) for k_ in pieces), 1e-9) if E.shape[1] > 3 else 1.0
        if len(pieces) > 1:                               # рука оторвалась по ходу: куски её, время — как у движка
            pieces, E = [np.column_stack([k_[:, :3], k_[:, 3] * time_, k_[:, 4:]]) for k_ in pieces], None
        for k, piece in enumerate(pieces):
            # на малой силе плоскую доворачивает сам движок; инструменту углы кисти не нужны
            t_ = v_tochki(piece[:, :4] if 'tool' in d else piece if (flat and with_ >= 0.3) else piece[:, :6], px_mm)
            if E is not None and len(t_) >= 3:
                at_ = []
                t_ = attach(np.asarray(t_, float), E, with_, limit, at_, tempo_hand(hand, rec), drift_px, stroke_t, px_mm).tolist()
                lead_away.append(at_[0] / px_mm)
            n_ = dict(base)
            n_['core'] = [[round(v, 3) for v in p] for p in _rarer(t_).tolist()]
            if k:
                n_['seed'] = int(base['seed']) + k
                n_[PART] = k
            else:
                n_[INTENTION] = {'keys': list(d), 'fields': {f: d[f] for f in REMOVE if f in d}}
            out.append(n_)
            count['pieces'] += 1
    else:
        B = lead(A, idx, stroke_t, pieces, with_, px_mm, lead_away, tempo_hand(hand, rec), hand.drag)
        if not np.isfinite(B).all():
            return None, 'рука не провела'
        if path == 'yadro':
            remove = REMOVE + V_YADRO
            n_ = {k: v for k, v in d.items() if k not in remove}
            n_['core'] = [[round(v, 3) for v in p] for p in B.tolist()]
            if d.get('pressure_along') is not None and 'hand' not in d and 'tool' not in d:
                n_['hand'] = True                         # с профилем нажима ход клался «нажим ведёт рука» — так и остаётся
            fields = {f: d[f] for f in remove if f in d}
        else:
            src = d[field]
            n_ = dict(d)
            n_[field] = [[round(v, 3) for v in p[:4]] + list(q[4:]) for p, q in zip(B.tolist(), src)]
            fields = {field: src}
        if 'seed' not in n_:
            n_['seed'] = seed_stroke
        n_[INTENTION] = {'keys': list(d), 'fields': fields}
        out.append(n_)
        count['pieces'] += 1
    count['hand'] += 1
    count['path_frac'][path] = count['path_frac'].get(path, 0) + 1
    count['tools'][than] = count['tools'].get(than, 0) + 1
    return out, None


def _run(source, hand, shared, by, header, wet_rows, tape_band, count):
    """Журнал через руку, строкой за строкой. `источник()` — новый проход по строкам исходного журнала (руки в них
    уже нет); проходов два: что за журнал (кисти, объекты, этапы), затем сам патч. Генератор строк нового журнала."""
    interest, txt, is_canvas = Interest(), dict(stage=None, object=None), False
    for l in source():
        d = _parse(l)
        if 'mark' in d:
            txt = {p_: d.get(p_, txt[p_]) for p_ in txt}
        is_canvas = is_canvas or 'canvas' in d
        interest.account(d, txt)
    interest.ready()

    seeds = _Seeds()
    px_mm, shapes, mark, sdvig, inscribed = 8.0, {}, 0, 0, False
    txt = dict(stage=None, object=None)
    lead_away = []
    if not is_canvas:                                 # журнал без строки холста: заголовок руки — заметкой первой строкой
        yield _line({'note': 'hand', HEADER: header})
        sdvig, inscribed = 1, True

    def as_is(l, d, number, own, why):
        count['as_is'] += 1
        count['why'][why] = count['why'].get(why, 0) + 1
        if 'seed' not in d:
            # дерево сидов: повтор считает строки с теми же точками без своего "seed" — ходы руки из счёта ушли;
            # прежний журнал: сид шёл от номера строки, а он сдвинут. Сид пишется, строка возвращается по "arm_from"
            if (seeds.on_output(d, txt) != own) if seeds.tree else bool(sdvig):
                return _line({**d, 'seed': own, INTENTION: {'keys': list(d), 'fields': {}}})
        return l

    for number, l in enumerate(source(), 1):
        d = _parse(l)
        if not d:
            yield l
            continue
        if 'mark' in d:
            txt = {p_: d.get(p_, txt[p_]) for p_ in txt}
        if 'canvas' in d and not inscribed:
            seeds.canvas(d)
            px_mm = float(d.get('px_per_mm') or px_mm)
            yield _line({**d, HEADER: header})
            inscribed = True
            continue
        if 'def' in d and isinstance(d.get('brush'), str):
            shapes[d['brush']] = (d['def'] or {}).get('shape')
        if 'mark' in d:
            mark += 1
            hand.with_.pause(0.5)
            hand.hand.where = None
        if 'tape' in d and 'mask' in d and 'shape' in d:
            if tape_band and shared > 0:
                fresh = lead_away_strip(d, shared, hand.with_.r, px_mm)
                if fresh is not None:
                    count['bands'] += 1
                    yield _line({**d, 'mask': fresh[0], INTENTION: {'keys': list(d), 'fields': {'mask': d['mask']}}})
                    continue
            yield l
            continue
        if not any(k in d for k in _STROKE):
            yield l
            continue
        seed_stroke = seeds.seed(d, number, txt)
        fresh, why = run_line(d, seed_stroke, hand, txt, interest, mark, shapes, px_mm, shared, by, wet_rows, count, lead_away)
        if fresh is None:
            yield as_is(l, d, number, seed_stroke, why)
            continue
        for n_ in fresh:
            yield _line(n_)
        sdvig += len(fresh) - 1
    count['sessions'] = hand.with_.session
    if lead_away:
        count['drift_mm'] = tuple(float(v) for v in np.percentile(lead_away, [50, 95]))


def _header(human, grain, shared, by, who, wet_rows, tape_band):
    return dict(person=human, seed=grain, strength=shared, **({'by_object': by} if by else {}),
                **({} if wet_rows else {'raw': False}), **({'tape': True} if tape_band else {}), who=who)


def rewrite(journal_rows, force=FORCE, human=None, grain=None, force_subjects=None, who='patch', wet_rows=True, tape_band=False):
    """Строки журнала -> (строки нового журнала, счёт, рука). Строки — без перевода строки на конце. `сила` — число на
    весь журнал, `сила_объектов` — {объект: сила}. `человек`, `зерно` — None: случайные, один раз; выбранные — в
    `счёт['human']`, `счёт['grain']` и в строке холста. Сила 0 везде — те же строки (журнал без руки — как есть).
    `сырые=False` — строки с готовыми точками ("core", "points") как есть; `лента=True` — лента с ошибкой места и угла."""
    shared, by = _forces(force, force_subjects)
    journal_rows, was_patch = remove_hand([l.rstrip('\n') for l in journal_rows])
    count = _count(shared, by)
    count['removed'] = was_patch
    if shared == 0 and not any(by.values()):
        return journal_rows, count, None
    human = secrets.randbelow(1_000_000) if human is None else int(human)
    grain = secrets.randbelow(1_000_000) if grain is None else int(grain)
    count.update(human=human, grain=grain)
    hand = Livehand(Human(human), grain=grain, force=shared)
    out = list(_run(lambda: iter(journal_rows), hand, shared, by, _header(human, grain, shared, by, who, wet_rows, tape_band),
                         wet_rows, tape_band, count))
    return out, count, hand


def _lines_file(path):
    """Строки файла без перевода строки, как `текст.split('\\n')`: после последнего перевода строки — пустая."""
    end = False
    with open(path, encoding='utf-8', newline='') as f:
        for l in f:
            end = l.endswith('\n')
            yield l[:-1] if end else l
    if end:
        yield ''


def _write(path, journal_rows):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        for i, l in enumerate(journal_rows):
            f.write(('\n' + l) if i else l)


def rewrite_file(entry, output, force=FORCE, human=None, grain=None, force_subjects=None, who='patch', wet_rows=True, tape_band=False):
    """То же, что `переписать`, из файла в файл строкой за строкой: большой журнал в память не грузится.
    Ответ: (счёт, рука). Сила 0 и журнал без руки — файл копируется байт в байт."""
    shared, by = _forces(force, force_subjects)
    count = _count(shared, by)

    def source():
        for l in _lines_file(entry):
            x, b_ = _remove(l)
            count['removed'] = count['removed'] or b_
            if x is not None:
                yield x

    if shared == 0 and not any(by.values()):
        for _ in source():
            pass
        if count['removed']:
            _write(output, source())
        else:
            shutil.copyfile(entry, output)
        return count, None
    human = secrets.randbelow(1_000_000) if human is None else int(human)
    grain = secrets.randbelow(1_000_000) if grain is None else int(grain)
    count.update(human=human, grain=grain)
    hand = Livehand(Human(human), grain=grain, force=shared)
    _write(output, _run(source, hand, shared, by, _header(human, grain, shared, by, who, wet_rows, tape_band),
                               wet_rows, tape_band, count))
    return count, hand


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python3 -m рука.патч', description='Рука патчем: журнал мазков -> журнал, где ходы проведены рукой (кисть и инструменты, опорные и сырые точки). Движок не трогается; выход кладёт обычный повтор.')
    ap.add_argument('entry', help='journal .jsonl')
    ap.add_argument('output', help='a new journal .jsonl (not the same file)')
    ap.add_argument('--force', type=float, default=FORCE, help='0 — журнал как есть; 0.15 — по умолчанию; к 0.3 геометрия хода целиком от руки; выше — размашистее')
    ap.add_argument('--force-subject', action='append', default=[], metavar='NAME=NUMBER', help='своя сила объекту ("object" строки или пометки); можно несколько раз')
    ap.add_argument('--human', type=int, default=None, help='число руки (постоянное: правша/левша, опора, уклон, размах, хват); без ключа — случайное')
    ap.add_argument('--grain', type=int, default=None, help='поток случая этого раза; без ключа — случайное')
    ap.add_argument('--without-wet', action='store_true', help='строки с готовыми точками ("core", "points") — как есть')
    ap.add_argument('--tape_band', action='store_true', help='лента скотча — с малой ошибкой места и угла (без ключа — как есть)')
    a = ap.parse_args(argv)
    if os.path.abspath(a.entry) == os.path.abspath(a.output):
        ap.error('вход и выход — один файл: журнал без руки нужен, чтобы пропатчить заново')
    by = {}
    for pair in a.force_subject:
        name, sign, value = pair.rpartition('=')
        try:
            by[name] = float(value.replace(',', '.'))
        except ValueError:
            sign = ''
        if not sign or not name:
            ap.error(f'--сила-объекта {pair!r}: нужно ИМЯ=ЧИСЛО, например лицо=0.1')
    t0 = time.time()
    try:
        count, hand = rewrite_file(a.entry, a.output, a.force, a.human, a.grain, by, wet_rows=not a.without_wet, tape_band=a.tape_band)
    except ValueError as e:
        ap.error(str(e))
    if hand is None:
        print(f'{a.output}: сила 0 — ' + ('рука снята, строки возвращены к исходным' if count['removed']
                                         else 'журнал как есть, байт в байт; заголовок руки не пишется'))
        return 0
    zh_ = hand.journal
    print(f'{a.output}: человек {count["human"]}, зерно {count["grain"]}, сила {count["force"]:g}'
          + (', по объектам ' + ', '.join(f'{k}={v:g}' for k, v in count['force_subjects'].items()) if count['force_subjects'] else ''))
    print(f'  рука: {hand.ch0.line()}')
    all_total = count['hand'] + count['as_is']
    names = {'targets': 'by control points', 'wet_rows': 'by raw points', 'yadro': 'with a pressure profile'}
    print(f'  мазков рукой {count["hand"]} из {all_total} ({100 * count["hand"] / max(all_total, 1):.1f} %; строк {count["pieces"]}): '
          + ', '.join(f'{names[k]} {v}' for k, v in count['path_frac'].items()) + '; '
          + ', '.join(f'{k} {v}' for k, v in count['tools'].items()))
    print(f'  как есть {count["as_is"]}' + (' (' + ', '.join(f'{k} {v}' for k, v in count['why'].items()) + ')' if count['why'] else '')
          + (f', лент с ошибкой места {count["bands"]}' if a.tape_band else '')
          + f', сеансов {count["sessions"]}, {time.time() - t0:.1f} с')
    if count['drift_mm']:
        print(f'  увод от записанного пути: медиана {count["drift_mm"][0]:.2f} мм, 95 % ходов — до {count["drift_mm"][1]:.2f} мм')
    if zh_:
        b = [z_['b'] for z_ in zh_]
        print(f'  темп {np.mean(b):.2f} ({min(b):.2f}–{max(b):.2f}), усталость к концу {zh_[-1]["fatigue"]:.2f}')
    print(f'  повтор: python3 -m кисть.повтор {a.output} --out лист.png; тот же журнал снова — те же ключи --человек, --зерно')
    return 0


if __name__ == '__main__':
    sys.exit(main())
