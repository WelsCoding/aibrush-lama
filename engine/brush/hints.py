"""v4, 5б (В-40 «б», РЕШЕНИЕ DEN 18.11 12:35 +04): подсказки по ходу — факт холста или журнала числами и что под рукой.

Спецификация — `проверка/КАРТА_АБ_подсказки.md`, раздел «Б». Подсказка — строка в stderr (`warnings.warn(Подсказка(…))`,
как `ПустойМазок`) вида `подсказка: <факт> — под рукой: <инструмент>, <инструмент>[, …]`: факт без оценки, не меньше
двух инструментов, порядок их переставлен от сида листа и номера подсказки, что делать — не сказано. Всё сказанное и
отложенное — `х.подсказки` (`print(х.подсказки)`).

Только читает: пиксели, сиды и журнал от подсказок не зависят (журнал — продукт, подсказка в него не идёт). Счёт —
на мазок по уже известным полям (доводы мазка, `закрыто`, `цвет`, `сырое` ответа); по пикселям нового счёта нет.

Триггеры (пороги — спецификации):
    С1 «серия»            — в объекте (без пометки — в слое) ≥ 40 ходов одной кистью (поля без имени и ширины; ширина
                            ступенью вдвое), в одном секторе наклона 30° и одной нагрузкой (ступень 0,1); вытертая не в счёт;
    С3 «пуск этапа»       — этап пишется с того же сохранения (или журнал — с той же первой пометкой) в 3-й раз;
    С4 «глаза»            — с последнего `взгляд`, `виды`, `обзор` ≥ 1000 мазков, а холст выведен целиком (`png`,
                            `картинка` без области); раз на этап, на самом выводе; вывод целиком счёт не сбрасывает
                            (М-10 (б): С4 звучит на нём самом) — строка так и говорит;
    С5 «ответы»           — в объекте ≥ 10 мазков без следа, а ответ мазка прочитан меньше чем у 1 % ходов;
    С6 «первый мазок слоя» — первый мазок нового слоя: `закрыто` < 0,1; на своём мазке (на ядрах — на границе);
    С8 «по одному месту»  — мягкая кисть с краской ≥ 20 раз прошла по сырому своего слоя (`о.сырое['on_wet_']` ≥ 0,5)
                            через одну плитку 64 px (центр плитки — под следом кисти); раз на слой;
    С10 «толстый слой», С11 «валы по границам», С12 «пастозно» — (v4, М-2) счёт по слоям, `подсказки_рельеф.py`; только
                            на `х.сохранить` и `х.закрыть` (холст досчитан), только слои с новыми мазками;
    С13 «грязь на кисти»  — (v4, М-4) кисть подобрала сырую краску чужого тона (`о.сырое['to_applied']` ≥ 0,1, тон
                            следа того хода от названного — ΔL ≥ 8 или Δa, b ≥ 0,02) и за `ГРЯЗЬ_ХОДОВ` следующих ходов,
                            не вытертая, легла дальше `ГРЯЗЬ_ШИРИН` ширин от места подбора — в объекте ≥ `ПОРОГ_ГРЯЗИ`
                            таких ходов; в факт — сколько из ходов этой кисти в объекте и тон следа против названного;
    С14 «однообразие места» — (v4, зеркало с адресом) у зоны (объект, без пометки — слой) с прошлой мерки ≥ 30 новых
                            ходов: журнал листа — местами (`однообразие.места_мазков`: зона × клетка 50 мм, от 30 ходов);
                            худшее место с оценкой ≥ 0,6 — рамкой и тем, что узко (кисть, нагрузка, ширина, длина, наклон,
                            вытирание), и сколько таких мест у зоны; холст без журнала — молчит;
    С17 «раскраска точками» — (v4, М-12) у зоны (объект, без пометки — слой) с прошлой мерки ≥ 30 новых ходов, а из всех её
                            ходов по журналу листа от `однообразие.ДОЛЯ_ТОЧЕК` (0,3) короче `однообразие.КОРОТКИЙ` (1,5)
                            своей ширины — сколько и длина/ширина p50; раз на зону; холст без журнала — молчит;
    С22 «прямота»         — (РЕШЕНИЕ DEN 26.11 17:38 +04; мерило — ровность, Den 26.11 20:49 +04: «если линия ровная — это
                            не человек») у зоны (объект, без пометки — слой) с прошлой мерки ≥ 30 новых ходов, а из её ходов по
                            журналу листа длиннее `ПРЯМОТА_ШИРИН` (4) своих ширин — от `ПРЯМОТА_ХОДОВ` (30) — ровные
                            (`ровный`: в 0,05 ширины от гладкой кривой в два куска или правильная волна) от `ПРЯМОТА_ДОЛЯ` (0,9);
                            кривая, горбатая, виляющая, дрожащая — нет, прямая она в целом или дуга. В факт — и доля прямых (путь к хорде до
                            `ПРЯМОЙ_ИЗГИБ`), доля в одном наклоне ±15°, кромки лент скотча (`х.скотч`) по зоне, мм, и, если
                            звали `х.манера(…, образец=)`, прямые края пятен образца и холста: «похоже на чертёж по линейке»
                            (прямых от 0,9) или «по лекалу»; под рукой — свои точки руки, нажим и поворот по ходу; раз на
                            зону; холст без журнала — молчит;
    С23 «глубина»         — (РЕШЕНИЕ DEN 26.11 17:38 +04) на `х.сохранить`, по картинке со светом
                            (`подсказки_глубина.py`): у объектов (от 3, места их мазков) резкость одна (доля жёстких краёв у
                            всех от 0,66) или тон внутри плоский (медиана размаха до 45 L) — «похоже на аппликацию»; раз на
                            лист; мерка — не чаще, чем через 300 мазков;
    С15 «масштаб»         — (v4, М-9) холст не на `мм.РОДНОЙ` (8) px/мм, первый мазок кистью, что держит px
                            (`масштаб.держит_px`: узкая уже 24 px здесь или на 8 px/мм, мягкая, сухая, кромка густой) — раз на
                            холст, на этом мазке (на ядрах — на границе): какие кисти и ширины уходят от настройки и чем эта;
    С16 «цвет формулой»   — (v4, М-1) из первых `ФОРМУЛА_ХОДОВ` ходов объекта (без пометки — слоя) с краской не с палитры
                            (цвет без имени замеса) и разных цветов среди них — от `ФОРМУЛА_ДОЛЯ`; раз на объект, на сотом
                            ходе (на ядрах — на границе); под рукой — `х.палитра_с`, `х.палитра`;
    С19 «сырое чужое», С20 «серый мягкой» — (v4, Г-8) на самом мазке (на ядрах — на границе) по `о.чужое` и `о.серый` ответа
                            (`встреча.py`: пороги и счёт): ход по сырому чужому цвету — подобрано и сдвиг тона; мягкая по
                            сухому в новом слое — доля пути тона; каждая — раз на этап (без этапа — на объект, без него —
                            на слой);
    С21 «под верхним слоем» — (v4, Сл-1) на самом мазке (на ядрах — на границе): ход лёг под краской слоёв выше и виден на
                            листе меньше чем на `под_верхом.ЗАКРЫТ` (0,25) следа (`о.видно`, `о.закрыл`); раз на этап, как С19;
    С9 «разброс цвета»    — (v4, 5г) в объекте ≥ 40 ходов с краской, а названные цвета соседних ходов (центр хода в одной
                            плитке 16 мм) разошлись по a, b OKLab не больше σ 0,010 и по L не больше σ 4 (серая шкала);
                            счёт — по названным цветам (довод `цвет` или набор), не по пикселям; в факт — и мерка
                            `х.манера(…, образец=)` этого листа «цвет в пятне» холста и образца, если её звали.

Когда: на границе — смена объекта или этапа пометкой, `х.сохранить`, `х.закрыть`, конец процесса; С3 — на пуске
(`Холст.загрузить(…, журнал=)` или первая пометка нового журнала), С4 и С6 — на своём вызове. Каждая пара «вид ×
объект (слой, этап)» звучит раз на лист; на границу — одна строка, старшая по порядку `СТАРШИНСТВО` (прочие
ждут, строка кончается «(ещё N: х.подсказки)»); на процесс — не больше трёх строк.

Память: у холста с журналом — файл `<журнал>.подсказки.json` (сказанное, ждущее, пуски, счёт на каждое сохранение:
`загрузить` с этапа берёт счёт того сохранения); файл стёрт — подсказки с начала. Холст без журнала помнит в себе.

Канал (М-2+М-4-2, РЕШЕНИЕ DEN 18.11 23:23 +04 «А»): сказанная строка идёт и в stdout (если stdout — не тот же файл, что
stderr: в терминале строка одна; в конце процесса — только stderr), а все новые с прошлой выдачи — сказанные и ждущие — полем `подсказки` ответа
`х.взгляд` и `х.сохранить` (каждая раз на лист, `Подсказки.новые`). Память сверяется со счётом мазков при пуске
(`загрузить(…, журнал=)` — счётчик сохранения, новый журнал — ноль) и на границе: ждущие и сказанные, чей факт сосчитан по
мазкам, которых в журнале больше нет, забываются (`забыть`; ключ остаётся — пара не звучит чаще прежнего).

Выключатель: `Холст(…, подсказки=False)`, окружение `KIST_HINTS=0`, на ходу `х.подсказки.выключить()` или один вид
`х.подсказки.выключить('series')` (выключенное помнит файл листа); `warnings.filterwarnings('ignore', category=кисть.Подсказка)` в скрипте глушит только stderr (ключ
`-W ignore::кисть.Подсказка` Python отвергает: имя модуля не латиницей). Молчат всегда:
`кисть.повтор`, `х.проба`, участки `варианты` и `перебор`.
"""
import atexit
import copy
import json
import math
import os
import random
import re
import time
import warnings
import weakref

import numpy as np

from . import scale as M_

THRESHOLD_SERIES = 40        # С1
THRESHOLD_START = 3         # С3
THRESHOLD_EYE = 1000       # С4
THRESHOLD_EMPTY = 10       # С5
SHARE_READ = 0.01      # С5: ответ прочитан меньше чем у стольких ходов объекта
THRESHOLD_CLOSED = 0.1     # С6
THRESHOLD_SPOTS = 20        # С8
ALONG_WET = 0.5         # С8
TILE = 64             # С8: px
CELL = 32             # С1: доля холста под серией — клетками столько px
SPREAD_STROKES = 40      # С9: ходов с краской в объекте
SPREAD_AB = 0.010      # С9: σ a, b OKLab (длина) названных цветов в плитке — не больше
SPREAD_L = 4.0         # С9: σ L серой шкалы — не больше
SPREAD_MM = 16.0       # С9: плитка соседства, мм (без px/мм — 128 px)
ON_PROCESS = 3
SNAPSHOTS = 40            # счёт на столько последних сохранений в файле памяти
GRYAZ_K_POLOZHENNOMU = 0.1   # С13: подобрано к положенному — подбор
DIRT_L = 8.0          # С13: тон следа хода-подбора от названного: L серой шкалы
DIRT_AB = 0.02        # С13: … или a, b OKLab (длина)
DIRT_STROKES = 3         # С13: подобранное видно в следе стольких следующих ходов (замер: ΔL 16 → 4 → 2 → 0)
DIRT_WIDTHS = 8.0       # С13: «далеко» — дальше стольких ширин кисти (и не ближе 64 px)
THRESHOLD_DIRT = 2         # С13: ходов с чужим подобранным в объекте
FORMULA_STROKES = 100     # С16: первые столько ходов объекта с краской
CUT_SHARE = 0.10     # С18 (М-3): ножом (`х.прижать`) срезано больше такой доли холста
FORMULA_SHARE = 0.8      # С16: из них не с палитры и разных цветов среди них — не меньше этой доли
STRAIGHTNESS_WIDTHS = 4.0     # С22: в счёт — ходы длиннее стольких своих ширин (короткий ход прям всегда)
STRAIGHTNESS_STROKES = 30      # С22: таких ходов у зоны — не меньше
STRAIGHT_CURVATURE = 1.005    # С22: путь к хорде не длиннее — ход прямой (опоры на одной прямой; сплайн по дуге — от 1,01)
THRESHOLD_EVENNESS = 0.05   # С22 (`ровный`): путь отходит от гладкой кривой (лекало) не дальше такой доли своей ширины — ровный
EVENNESS = (0.1, 2, 0.1, 0.75, 600)   # С22: сглаживание пути, ширин; кусков гладкой кривой; волна — отход до доли размаха;
                        # порог не меньше, px; точек пути не больше (длинный ход — реже W/8)
RIM_MM = 10.0        # С22: кромка ленты по зоне короче — не в факт (клетка 32 px задевает соседнюю зону)
STRAIGHTNESS_SHARE = 0.9      # С22: ровных от этой доли (листы прогонов 18–26.11: ходы `жест` по 2–4 опорам — 0,93–1,0)

KINDS = {'S_1': 'series', 'S_3': 'пуск этапа', 'S_4': 'eyes', 'S_5': 'responses', 'S_6': 'первый мазок слоя', 'S_8': 'по одному месту',
        'S_9': 'разброс цвета', 'S_10': 'толстый слой', 'S_11': 'валы по границам', 'S_12': 'impasto', 'S_13': 'грязь на кисти',
        'S_14': 'однообразие места', 'S_15': 'scale', 'S_16': 'цвет формулой', 'S_17': 'раскраска точками', 'S_18': 'срезано ножом',
        'S_19': 'сырое чужое', 'S_20': 'серый мягкой', 'S_21': 'под верхним слоем', 'S_22': 'straightness', 'S_23': 'depth'}
SENIORITY = ('S_21', 'S_19', 'S_20', 'S_15', 'S_3', 'S_6', 'S_16', 'S_17', 'S_23', 'S_13', 'S_11', 'S_10', 'S_14', 'S_1', 'S_22', 'S_12', 'S_18', 'S_8', 'S_9', 'S_5', 'S_4')
EYES = ('view', 'views', 'overview', 'difference', 'transition', 'mean', 'windows', 'grey', 'darker', 'gap_map', 'grooves',
         'sameness', 'regularity', 'manner', 'sweep', 'grid')
_LOOK = ('view', 'views', 'overview')           # С4: после них счёт мазков — с нуля
_FOLDER = os.path.dirname(os.path.abspath(__file__))
_v_konce = [False]                                  # идёт `_конец_процесса`
_v_processe = [0]                                   # строк, сказанных этим процессом
_live = weakref.WeakSet()


class Hint(UserWarning):
    """5б: подсказка по ходу — факт холста и что под рукой (`х.подсказки`, выключить — `Холст(…, подсказки=False)`)."""


_format_previous = warnings.formatwarning


def _format_hint(message, category, filename, lineno, line=None):
    """5г (хвост 5б): в stderr подсказка — одной своей строкой `подсказка: …`, без «Подсказка:» перед ней и без строки
    исходника под ней; прочие предупреждения — как были."""
    if isinstance(category, type) and issubclass(category, Hint):
        return f'{message}\n'
    return _format_previous(message, category, filename, lineno, line)


warnings.formatwarning = _format_hint


def enabled(hints=None):
    """Довод `подсказки=` холста: None — по окружению `KIST_HINTS` (0 — выключены), иначе как дано."""
    if hints is None:
        return os.environ.get('KIST_HINTS', '1').strip() not in ('0', 'no', 'false', 'False', 'off')
    return bool(hints)


def _reset_process():
    """Для тестов: счёт строк процесса — с нуля (новый процесс)."""
    _v_processe[0] = 0


def _ch_(v, n=1):
    return f'{v:.{n}f}'.replace('.', ',')


def _z_(text):
    """Слово ответа мазка — запятыми в числах, как все подсказки."""
    return re.sub(r'(?<=\d)\.(?=\d)', ',', text)


def _mn(n, one, two, five):
    n = int(n)
    if n % 10 == 1 and n % 100 != 11:
        return f'{n} {one}'
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return f'{n} {two}'
    return f'{n} {five}'


def _hermite_basis(t, k):
    """С22: базис кубики в `k` кусков с гладкой касательной (узлы через 1/k, в узле — точка и касательная) в точках `t`
    (0–1): значения, первые и вторые производные по t — три матрицы N×2(k+1)."""
    h = 1.0 / k
    i = np.minimum((t / h).astype(np.int64), k - 1)
    s = t / h - i
    s2, s3 = s * s, s * s * s
    f_ = [(2 * s3 - 3 * s2 + 1, 6 * s2 - 6 * s, 12 * s - 6), ((s3 - 2 * s2 + s) * h, (3 * s2 - 4 * s + 1) * h, (6 * s - 4) * h),
         (-2 * s3 + 3 * s2, -6 * s2 + 6 * s, -12 * s + 6), ((s3 - s2) * h, (3 * s2 - 2 * s) * h, (6 * s - 2) * h)]
    out = []
    for pr in range(3):
        B = np.zeros((len(t), 2 * (k + 1)))
        r = np.arange(len(t))
        for j, (column, f) in enumerate(zip((2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3), f_)):
            B[r, column] = f[pr] / h ** pr
        out.append(B)
    return out


def _to_template(p, t):
    """С22: наибольшее отклонение точек `p` (N×2, px, по длине `t` 0–1) от гладкой кривой в `РОВНОСТЬ[1]` куска (кубика,
    гладкая касательная: прямая, дуга, клотоида, S с одним перегибом — лекало по 2–3 опорам), px. Подгонка по наименьшим
    квадратам, точка — к основанию своего перпендикуляра (4 шага Ньютона)."""
    k = int(EVENNESS[1])
    for step in range(5):
        B, B1, B2 = _hermite_basis(t, k)
        c = np.linalg.lstsq(B, p, rcond=None)[0]
        f, d1, d2 = B @ c, B1 @ c, B2 @ c
        if step == 4:
            break
        e = p - f
        H = (d1 * d1).sum(1) - (e * d2).sum(1)
        t = np.maximum.accumulate(np.clip(t + np.where(H > 1e-9, (e * d1).sum(1) / np.maximum(H, 1e-9), 0.0), 0.0, 1.0))
    d1 = d1 / np.maximum(np.hypot(*d1.T), 1e-12)[:, None]
    return float(np.abs(((p - f) * np.stack([-d1[:, 1], d1[:, 0]], 1)).sum(1)).max())


def _wave(p, W):
    """С22: правильная ли волна путь `p` (N×2, px) кисти шириной `W`: поперёк хорды — парабола плюс синус с периодом от
    1,5 ширины до хорды, и путь отходит от них не дальше `РОВНОСТЬ[2]` размаха синуса."""
    h_ = p[-1] - p[0]
    Lh = float(np.hypot(*h_))
    if Lh < 3.0 * W:
        return False
    h_ /= Lh
    v, y = (p - p[0]) @ h_, (p - p[0]) @ np.array([-h_[1], h_[0]])
    if np.any(np.diff(v) <= 0.0):
        return False
    Q = np.linalg.qr(np.stack([np.ones_like(v), v / Lh, (v / Lh) ** 2], 1))[0]
    y = y - Q @ (Q.T @ y)

    def sine(P):
        S = np.stack([np.sin(2 * np.pi * v[:, None] / P), np.cos(2 * np.pi * v[:, None] / P)], 1)   # N×2×k
        S = S - np.einsum('ij,jak->iak', Q, np.einsum('ij,iak->jak', Q, S))
        a, b, c = (S[:, 0] ** 2).sum(0), (S[:, 0] * S[:, 1]).sum(0), (S[:, 1] ** 2).sum(0)
        g0, g1 = (S[:, 0] * y[:, None]).sum(0), (S[:, 1] * y[:, None]).sum(0)
        dt = np.maximum(a * c - b * b, 1e-12)
        k0, k1 = (c * g0 - b * g1) / dt, (a * g1 - b * g0) / dt
        return y[:, None] - S[:, 0] * k0 - S[:, 1] * k1, np.hypot(k0, k1)

    PP = np.geomspace(1.5 * W, Lh, 240)
    i = int(np.argmin((sine(PP)[0] ** 2).sum(0)))
    lo, hi = PP[max(i - 1, 0)], PP[min(i + 1, len(PP) - 1)]
    for _ in range(20):
        a, b = lo + (hi - lo) * 0.382, lo + (hi - lo) * 0.618
        ea, eb = ((sine(np.array([a, b]))[0]) ** 2).sum(0)
        lo, hi = (lo, b) if ea < eb else (a, hi)
    r, A = sine(np.array([(lo + hi) / 2]))
    return bool(np.abs(r[:, 0]).max() <= EVENNESS[2] * A[0])


def even_map(m_):
    """С22: ровный ли ход журнала (мазок `однообразие.мазки_журнала`) — по слову Den 26.11 20:49 +04 «подсказка должна
    молчать на кривых, неровных, дрожащих линиях — неважно дуга это или прямая. Если линия ровная — это не человек».
    Ровный — тот, чья кривизна по длине проста: путь (сплайн опор `"ctrl"`, `путь._осевая`, или свои точки `"points"`,
    `"core"`; через W/8, не больше `РОВНОСТЬ[4]` точек, сглажен на `РОВНОСТЬ[0]` ширины, не меньше 1,5 px) отходит от лучшей гладкой кривой в
    `РОВНОСТЬ[1]` куска (`_к_лекалу`: прямая, дуга, клотоида, S с одним перегибом) не дальше `ПОРОГ_РОВНОСТИ` своей ширины
    (не меньше `РОВНОСТЬ[3]` px — мельче глаз не видит), или идёт правильной волной (`_волна`). Горб, вмятина, излом,
    виляние, дрожь — неровный, на прямой основе и на дуге. Помнится в мазке (`м['_р']`)."""
    r_ = m_.get('_r')
    if r_ is not None:
        return r_
    z_, W = m_['record'], max(float(m_['width']), 1e-6)
    if 'ctrl' in z_:
        from .path import _axial
        t_ = _axial(np.asarray([list(q) for q in z_['ctrl']], np.float64)[:, :2], step=max(W / 8, 0.5))[0]
    else:
        a = np.asarray([list(q) for q in z_.get('points', z_.get('core')) or []], np.float64)
        t_ = a.reshape(len(a), -1)[:, :2] if a.size else np.zeros((0, 2))
    r_ = True
    if len(t_) >= 3:
        from scipy.ndimage import gaussian_filter1d
        d = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(t_, axis=0).T))])
        h = max(W / 8, 0.5)
        n = int(d[-1] / h) + 1
        if n >= 12:
            n = min(n, EVENNESS[4])
            u = np.linspace(0.0, d[-1], n)
            p = np.stack([np.interp(u, d, t_[:, 0]), np.interp(u, d, t_[:, 1])], 1)
            p = gaussian_filter1d(p, max(EVENNESS[0] * W, 1.5) / (u[1] - u[0]), axis=0, mode='nearest')
            r_ = _to_template(p, u / u[-1]) <= max(THRESHOLD_EVENNESS * W, EVENNESS[3]) or _wave(p, W)
    m_['_r'] = bool(r_)
    return m_['_r']


LINE = 230            # 5г: строка подсказки — до стольких знаков (без «(ещё N: х.подсказки)»)


def fit(head, parts, tail, tools, leaves=None):
    """Факт: голова, части по порядку, хвост. Пока строка `подсказка: <факт> — под рукой: <инструменты>` длиннее
    `СТРОКА`, части уходят по одной — в порядке `уходят` (номера частей; None — с конца); голова и хвост остаются (С22, С23)."""
    parts = list(parts)
    for i in (reversed(range(len(parts))) if leaves is None else leaves):
        if len(f'подсказка: {head}{"".join(parts)}{tail} — под рукой: ' + ', '.join(tools)) <= LINE:
            break
        parts[i] = ''
    return head + ''.join(parts) + tail


def _time(with_):
    return f'{_ch_(with_ / 60.0)} мин' if with_ >= 90 else f'{with_:.0f} с'


def _fresh_count():
    return {'resp_': {}, 'with_': {}, 'after_eye': 0, 'outputs': 0, 'k_': {}, 'new_cells_layers': {}}


def to_json(v):
    if isinstance(v, set):
        return sorted(v)
    raise TypeError(type(v))


def _from_json(with_):
    for resp_ in with_.get('resp_', {}).values():
        for s in resp_['series_all'].values():
            s[4] = set(s[4])
    return with_


def _difference(old, new_val):
    """Нт-2: что сделать с `новое` (счёт или его часть), чтобы вышло `старое`; поровну — {}, None — проще взять `старое`
    целиком. У dict — {'=': {ключ: значение}, '-': {ключ: 1}, '~': {ключ: разница глубже}} (порядок ключей сохраняется:
    другой — None); у списка той же длины — {'[': {номер: разница}} (поменялась больше половины — None); у множества —
    {'s': что убрать, 'a': что добавить}; целиком — {'*': значение}. Снимки только читаются."""
    if old is new_val:
        return {}
    if type(old) is not type(new_val):
        return None
    if isinstance(old, dict):
        left_out = [k_ for k_ in new_val if k_ not in old]
        if [k_ for k_ in new_val if k_ in old] + [k_ for k_ in old if k_ not in new_val] != list(old):
            return None
        z_, g_ = {}, {}
        for k_, v in old.items():
            if k_ not in new_val:
                z_[k_] = v
                continue
            r_ = _difference(v, new_val[k_])
            if r_ is None:
                z_[k_] = v
            elif r_:
                g_[k_] = r_
        r_ = {}
        if z_:
            r_['='] = z_
        if left_out:
            r_['-'] = {k_: 1 for k_ in left_out}
        if g_:
            r_['~'] = g_
        return r_
    if isinstance(old, (list, tuple)):
        if len(old) != len(new_val):
            return None
        g_ = {}
        for i, (v, n_) in enumerate(zip(old, new_val)):
            r_ = _difference(v, n_)
            if r_ is None:
                g_[i] = {'*': v}
            elif r_:
                g_[i] = r_
        if 2 * len(g_) > len(old):              # поменялась большая часть — целиком короче
            return None
        return {'[': g_} if g_ else {}
    if isinstance(old, (set, frozenset)):
        if old == new_val:
            return {}
        return {'s': _along_order(new_val - old), 'a': _along_order(old - new_val)}
    return {} if old == new_val else None


def _kind_file(v):
    """Нт-2: счёт так, как его прочтёт файл памяти: ключи dict — строкой, как их пишет json (повтор ключа — значение
    последнего), кортежи — списками; множества — множествами (файл пишет их списком по порядку). Разница снимков
    считается на этом виде: развёрнутый снимок — тот же, что прочёлся бы из файла целиком."""
    if isinstance(v, dict):
        d_ = {}
        for k_, x in v.items():
            d_[_key_json(k_)] = _kind_file(x)
        return d_
    if isinstance(v, (list, tuple)):
        return [_kind_file(x) for x in v]
    return v


def _key_json(k_):
    if isinstance(k_, str):
        return k_
    return json.loads(json.dumps({k_: 0})).popitem()[0]


def _along_order(m_):
    try:
        return sorted(m_)
    except TypeError:
        return sorted(m_, key=repr)


def _s_raznicei(new_val, r_):
    """Обратное `_разница`: часть снимка из той же части следующего за ним и своей разницы. Нетронутое — те же объекты
    (снимки не правятся), `новое` не трогается. р — как записан файл памяти (ключи и номера — строками) или как посчитан;
    множество из файла приходит списком — ответ тогда множество."""
    if not r_:
        return new_val
    if '*' in r_:
        return r_['*']
    if '[' in r_:
        with_ = list(new_val)
        for i, ri in r_['['].items():
            with_[int(i)] = _s_raznicei(with_[int(i)], ri)
        return with_
    if 's' in r_ or 'a' in r_:                # как множество пишет файл: списком по порядку (`_в_json`)
        return sorted((set(new_val) - set(r_.get('s', ()))) | set(r_.get('a', ())))
    z_, left_out, g_ = r_.get('=', {}), r_.get('-', {}), r_.get('~', {})
    with_ = {}
    for k_, v in new_val.items():
        if k_ in left_out:
            continue
        with_[k_] = z_[k_] if k_ in z_ else _s_raznicei(v, g_[k_]) if k_ in g_ else v
    for k_, v in z_.items():
        if k_ not in with_:
            with_[k_] = v
    return with_


class _Account:
    """Метка в ответе мазка: первое чтение его полей — в счёт «ответ прочитан» объекта (С5). В pickle не идёт."""
    __slots__ = ('p_', 'subject', 'stage')

    def __init__(self, p_, subject, stage):
        self.p_, self.subject, self.stage = weakref.ref(p_), subject, stage

    def read(self):
        p_ = self.p_()
        if p_ is not None:
            resp_ = p_.count['resp_'].get(self.subject)
            if resp_ is not None:
                resp_['read'] += 1
            eh = p_.count.get('eh', {}).get(self.stage)           # Св-1
            if eh is not None:
                eh['read_back'] += 1
            p_.called('response')

    def __reduce__(self):
        return (type(None), ())


def warn_hint(message, stacklevel=2, prefixes=None):
    """warnings.warn with skip_file_prefixes where the interpreter has it (3.12+) and without it elsewhere."""
    prefixes = (_FOLDER,) if prefixes is None else prefixes
    try:
        warnings.warn(message, stacklevel=stacklevel, skip_file_prefixes=prefixes)
    except TypeError:                                    # python < 3.12: no skip_file_prefixes
        warnings.warn(message, stacklevel=stacklevel)


def function_taken(name):
    """Св-1: позвана функция вне холста (`нагрузка_для`, `смешение_для`, `мерка`) — инструмент подсказок в счёт."""
    for p_ in list(_live):
        if p_.on and p_._pid == os.getpid():
            p_.called(name)


class Hints:
    """`х.подсказки`: что сказано и что ждёт; `выключить()`, `выключить('series')`. `print(х.подсказки)` — всё строками."""

    def __init__(self, canvas=None, on=True, journal=None, novyi=True):
        self._h_ = None if canvas is None else weakref.ref(canvas)
        self.on = bool(on)
        self.off = set()
        self.said = []           # [{'вид', 'ключ', 'текст', 'счётчик'}]: счётчик — мазков холста, когда факт сосчитан
        self.wait = []
        self.forgotten = []            # ключи забытых (`забыть`): пара не звучит снова
        self.given = set()         # ключи, уже отданные полем `подсказки` (`новые`)
        self.starts = {}             # ключ пуска -> {'n', 'прошлый': [мазков, с], 'идёт': [мазков, с]}
        self.snapshots = {}            # 'файл#счётчик' -> счёт на миг сохранения
        self._raznicy = {}          # Нт-2: ключ снимка -> (снимок, следующий, разница к нему) — для файла памяти
        self._vidy = {}             # Нт-2: ключ снимка -> (снимок, он же видом файла, `_вид_файла`)
        self.taken_count = {}             # Св-1: вызовов инструментов подсказок за лист (`взят`)
        self.eyes = {}             # вызовов каждого глаза и мерки за лист
        self.sample = None         # С9: «цвет в пятне» p50 [холст, образец] последней `х.манера(…, образец=)`
        self.sample_edges = None    # С22, С23: {'прямых': [холст, образец], 'жёстких': [холст, образец]} той же мерки
        self.count = _fresh_count()
        self.path = None
        self._journal = None         # С14: зеркало мест читает журнал листа
        self._start = None           # (ключ, счётчик холста, время)
        self._first = False        # новый журнал: пуск считается с первой пометки
        if journal is not None and self.on:
            self._journal = os.path.abspath(os.fspath(journal))
            self.path = self._journal + '.hints.json'   # конец процесса может прийти из другой папки
            self._read()
            self._first = True
            if self.on and novyi:
                self.forget(0)          # журнал пишется с начала: всё сосчитанное по прежним мазкам — стёрто
        self._pid = os.getpid()     # процесс-ветвь (ядра, варианты) с копией холста молчит и файл не пишет
        if self.on:
            _live.add(self)

    # ------------------------------------------------------------ снаружи
    def disable(self, kind=None):
        """Выключить все подсказки (вид None) или один вид: 'series', 'пуск этапа', 'глаза', 'ответы', 'первый мазок
        слоя', 'по одному месту', …, 'срезано ножом' (или 'С1'…'С18'). У холста с журналом выключенное помнит файл листа."""
        if kind is None:
            self.on = False
        else:
            k_ = kind if kind in KINDS else {v: k for k, v in KINDS.items()}.get(kind)
            if k_ is None:
                raise ValueError(f'подсказки.выключить: вида {kind!r} нет (есть: {", ".join(KINDS.values())})')
            self.off.add(k_)
            self.wait = [p_ for p_ in self.wait if p_['kind'] != k_]
        self._write(always=True)

    def new_cells(self):
        """Канал: тексты подсказок (сказанных и ждущих), которых ещё не было в поле `подсказки` ответа; каждая — раз на
        лист. Поле `подсказки` ответа `х.взгляд` и `х.сохранить`."""
        if not self.on:
            return []
        n_ = [p_ for p_ in self.said + self.wait if p_['key'] not in self.given]
        if n_:
            for p_ in n_:
                p_.setdefault('taken_count', self._how_much(p_))
            self.given.update(p_['key'] for p_ in n_)
            self._write()
        return [p_['text'] for p_ in n_]

    # ------------------------------------------------------------ Св-1: сводка этапа
    def called(self, name):
        self.taken_count[name] = self.taken_count.get(name, 0) + 1

    def _how_much(self, p_):
        from .summary import tools
        return sum(self.taken_count.get(and_, 0) for and_ in tools(p_['text']))

    def unanswered(self):
        """Сказанные (или отданные полем `подсказки`), после которых ни одного их инструмента «под рукой» не позвано."""
        return [p_ for p_ in self.said + self.wait if 'taken_count' in p_ and self._how_much(p_) == p_['taken_count']]

    def strokes_sheet(self):
        """Мазки журнала листа (дочитанного) и его мета: (мазки, мета); журнала нет или он не читается — None."""
        if self._journal is None:
            return None
        from . import sameness as O_
        d_ = self.__dict__.get('_reread')
        if d_ is None or d_.path != self._journal:
            d_ = self.__dict__['_reread'] = O_.Readthrough(self._journal)
        try:
            return d_.strokes(), d_.meta
        except (OSError, ValueError):
            self.__dict__.pop('_reread', None)
            return None

    def summary(self, stage, aloud=False):
        """Св-1: сводка этапа (None — без этапа). вслух — и в stdout, если с прошлой сводки этапа легли новые мазки."""
        from . import summary as S_
        key = '' if stage is None else str(stage)
        t_ = S_.assemble(self, key)
        if t_ and aloud:
            eh = self.count['eh'][key]
            if eh['stroke_count'] > eh['said']:
                eh['said'] = eh['stroke_count']
                try:
                    print(t_, flush=True)
                except (OSError, ValueError):
                    pass
        return t_

    def stage_summary(self, h_):
        """Этап, о котором сводка сейчас: текущий; в нём мазков нет (этап дан у самих мазков) — этап последнего мазка, если
        о нём ещё не сказано."""
        eh = self.count.get('eh', {})
        key = '' if h_._stage is None else str(h_._stage)
        if not eh.get(key, {}).get('stroke_count'):
            k_ = self.count.get('э последний')
            if k_ in eh and eh[k_]['stroke_count'] > eh[k_]['said']:
                return k_
        return key

    def forget(self, counter):
        """Сверка с журналом: подсказки, сосчитанные после `счётчик` мазков (или без отметки счёта), — по мазкам, которых
        в журнале больше нет (перезапуск этапа с сохранения, лист с начала): из сказанных и ждущих уходят, ключ — в
        `забыты`; счёт на сохранения позже этого — тоже."""
        erased = lambda p_: p_.get('counter') is None or p_['counter'] > counter
        for sp in (self.said, self.wait):
            for p_ in [p_ for p_ in sp if erased(p_)]:
                sp.remove(p_)
                if p_['key'] not in self.forgotten:
                    self.forgotten.append(p_['key'])
                self.given.discard(p_['key'])
        for k_ in [k_ for k_ in self.snapshots if int(k_.rsplit('#', 1)[1]) > counter]:
            del self.snapshots[k_]

    def __iter__(self):
        return iter([p_['text'] for p_ in self.said + self.wait])

    def __len__(self):
        return len(self.said) + len(self.wait)

    def __str__(self):
        if not self.on and not len(self):
            return 'подсказки выключены'
        ch_ = [f'подсказки: сказано {len(self.said)}, ждут {len(self.wait)}' + ('' if self.on else ' (выключены)')
             + (f'; выключены виды: {", ".join(KINDS[k_] for k_ in sorted(self.off))}' if self.off else '')]
        ch_ += ['  сказана: ' + p_['text'] for p_ in self.said]
        ch_ += ['  ждёт:    ' + p_['text'] for p_ in self.wait]
        return '\n'.join(ch_)

    __repr__ = __str__

    # ------------------------------------------------------------ память
    def _read(self):
        try:
            with open(self.path, encoding='utf-8') as f:
                d_ = json.load(f)
        except (OSError, ValueError):
            return
        self.said, self.wait = list(d_.get('said', [])), list(d_.get('wait', []))
        self.starts, self.eyes = dict(d_.get('starts', {})), dict(d_.get('eyes', {}))
        self.sample = d_.get('sample')
        self.sample_edges = d_.get('sample_edges')
        self.taken_count = dict(d_.get('taken_count', {}))
        self.snapshots = self._snapshots_file(d_)
        self.off = set(d_.get('off', []))
        self.forgotten, self.given = list(d_.get('forgotten', [])), set(d_.get('given', []))
        if d_.get('off_all_items'):
            self.on = False

    def _snapshots_file(self, d_):
        """Нт-2: снимки счёта из файла памяти. "снимки" — последний целиком (у файла до Нт-2 — все целиком),
        "снимки_назад" — [[ключ, разница], …] прежних по порядку: каждый — разницей к следующему за ним (`_разница`)."""
        full = d_.get('snapshots', {})
        back_idx = d_.get('snaps_back', [])
        if not back_idx or len(full) != 1:
            return {k_: _from_json(v) for k_, v in full.items()}
        (k_posl, txt), = full.items()
        chain = [(k_posl, txt)]
        for k_, r_ in reversed(back_idx):
            txt = _s_raznicei(txt, r_)
            chain.append((k_, txt))
        chain.reverse()
        for (k_, with_), (_, sl), (_, r_) in zip(chain, chain[1:], back_idx):
            self._raznicy[k_] = (with_, sl, r_)         # уже посчитаны: запись их не считает заново
        snapshots = {k_: _from_json(with_) for k_, with_ in chain}
        self._vidy = {k_posl: (snapshots[k_posl], snapshots[k_posl])}     # прочтённое из файла — уже его вида
        return snapshots

    def _snimki_v_fail(self):
        """Нт-2: снимки для файла памяти — последний целиком, прежние разницей к следующему (файл не растёт как
        «сохранений × полный счёт»). Разница пары считается раз: снимки после сохранения не правятся."""
        keys = list(self.snapshots)
        if len(keys) < 2:
            self._raznicy, self._vidy = {}, {}
            return {k_: self.snapshots[k_] for k_ in keys}, None
        views = self._vidy

        def kind(k_):                               # вид файла — раз на снимок, и только для пары, что считается
            with_, was = self.snapshots[k_], views.get(k_)
            if was is None or was[0] is not with_:
                was = views[k_] = (with_, _kind_file(with_))
            return was[1]
        back_idx, raznicy = [], {}
        for k_, sl in zip(keys, keys[1:]):
            with_, n_ = self.snapshots[k_], self.snapshots[sl]
            was = self._raznicy.get(k_)
            if was is not None and was[0] is with_ and was[1] is n_:
                r_ = was[2]
            else:
                r_ = _difference(kind(k_), kind(sl))
                if r_ is None:
                    r_ = {'*': with_}
            raznicy[k_] = (with_, n_, r_)
            back_idx.append([k_, r_])
        self._raznicy = raznicy
        self._vidy = {keys[-1]: views[keys[-1]]} if keys[-1] in views else {}    # следующей паре нужен только последний
        return {keys[-1]: self.snapshots[keys[-1]]}, back_idx

    def _write(self, always=False):
        if self.path is None or (not self.on and not always) or self._pid != os.getpid():
            return
        snapshots, back_idx = self._snimki_v_fail()
        d_ = {'said': self.said, 'wait': self.wait, 'starts': self.starts, 'eyes': self.eyes,
             'off': sorted(self.off), 'off_all_items': not self.on, 'snapshots': snapshots, 'sample': self.sample,
             'sample_edges': self.sample_edges, 'forgotten': self.forgotten, 'given': sorted(self.given), 'taken_count': self.taken_count}
        if back_idx:
            d_['snaps_back'] = back_idx
        part = f'{self.path}.part{os.getpid()}'
        try:
            with open(part, 'w', encoding='utf-8') as f:
                json.dump(d_, f, ensure_ascii=False, default=to_json, separators=(',', ':'))
            os.replace(part, self.path)
        except OSError:
            pass

    # ------------------------------------------------------------ служебное
    def _canvas(self):
        return None if self._h_ is None else self._h_()

    def quietly(self, h_):
        return not self.on or self._pid != os.getpid() or h_.__dict__.get('_quiet', 0) or h_.__dict__.get('_quietly', 0)

    def _add(self, kind, key, fact, tools):
        if kind in self.off or key in self.forgotten or any(p_['key'] == key for p_ in self.said + self.wait):
            return
        h_ = self._canvas()
        and_ = list(tools)
        random.Random(f'{0 if h_ is None else h_.seed}:{len(self)}').shuffle(and_)   # правило 3: первый не становится тропинкой
        self.wait.append({'kind': kind, 'key': key, 'text': f'подсказка: {fact} — под рукой: ' + ', '.join(and_),
                          'counter': 0 if h_ is None else int(h_._counter)})

    def _say(self):
        """Граница: одна строка — старшая из ждущих; не больше `НА_ПРОЦЕСС` строк на процесс."""
        if not self.on or not self.wait or _v_processe[0] >= ON_PROCESS:
            return
        self.wait.sort(key=lambda p_: SENIORITY.index(p_['kind']))
        p_ = self.wait.pop(0)
        self.said.append(p_)
        p_.setdefault('taken_count', self._how_much(p_))
        _v_processe[0] += 1
        self._write()               # сказанная — в файл сразу: на конце процесса граница писала файл до строки, и
                                       # следующий процесс говорил её снова
        text = p_['text'] + (f' (ещё {len(self.wait)}: х.подсказки)' if self.wait else '')
        warn_hint(Hint(text), stacklevel=2)
        if not _v_konce[0]:            # конец процесса: stdout скрипта уже кончился (его последнюю строку читают) —
            _to_stdout(text)           # там только stderr, а полю ответа строка достанется в следующем процессе

    @staticmethod
    def _name(key):
        return f'объект «{key.split(":", 1)[1]}»' if key.startswith('resp_:') else f'слой «{key.split(":", 1)[1]}»'

    @staticmethod
    def _selection(key):
        return f'subject={key.split(":", 1)[1]!r}' if key.startswith('resp_:') else f'layer={key.split(":", 1)[1]!r}'

    # ------------------------------------------------------------ мазок
    def stroke_accepted(self, h_, points, brush, load, layer, subject, novyi_sloi, paints, name_brushes=None, mix=False, stage=None):
        """`Холст._принять_мазок`: С1 (серия), С4 (мазков без глаз); слои и места объекта (С10–С12); метка мазка для
        `мазок_лёг` (С5, С6, С8, С13)."""
        with_ = self.count
        with_['after_eye'] += 1
        ko = ('resp_:' + str(subject)) if subject is not None else ('with_:' + str(layer))
        resp_ = with_['resp_'].setdefault(ko, {'stroke_count': 0, 'series_all': {}, 'pustye': {}, 'read': 0})
        resp_['stroke_count'] += 1
        n_ = brush.load if load is None else load
        try:
            wiped = brush.thickness_film(n_) <= 0.0
        except Exception:                                    # noqa: BLE001 — нагрузка, которой мазок всё равно не примет
            wiped = False
        t_ = np.asarray(points, np.float64)
        t_ = t_[:, :2] if t_.ndim == 2 and t_.shape[1] >= 2 else np.zeros((0, 2))
        sh_ = float(brush.width_mm * h_.px_on_mm) if brush.width_mm is not None and h_.px_on_mm else float(brush.width)
        soft = getattr(brush, 'border', 0.0) > 0.0 and brush.shape != 'palette_knife'
        if not wiped and len(t_):
            from dataclasses import asdict
            fields = {k_: v for k_, v in asdict(brush).items() if k_ not in ('name', 'width', 'width_mm')}
            chord = t_[-1] - t_[0]
            if math.hypot(*chord) > 1e-6:
                tilt_val = math.degrees(math.atan2(chord[1], chord[0])) % 180.0
                sector = int(((tilt_val + 15.0) % 180.0) // 30.0)
            else:
                sector = -1
            ng = f'{int(math.floor(float(n_) / 0.1))}' if isinstance(n_, (int, float)) else str(n_)
            key = json.dumps([fields, int(math.floor(math.log2(max(sh_, 1e-3)))), sector, ng], sort_keys=True, ensure_ascii=False)
            s = resp_['series_all'].get(key)
            if s is None:
                slovo_ng = (f'нагрузкой {_ch_(int(ng) / 10)}–{_ch_(int(ng) / 10 + 0.1)}' if isinstance(n_, (int, float))
                            else f'нагрузкой «{n_}»')
                s = resp_['series_all'][key] = [0, f'{"soft" if soft else brush.shape} {sh_:.0f} px', sector, slovo_ng, set()]
            s[0] += 1
            kl = _cells(t_, sh_ / 2.0, h_.full_width, h_.full_height)
            s[4].update(kl)
            if paints:                                         # М-2, С12: места и слои объекта
                nx = math.ceil(h_.full_width / CELL)
                mask = int(resp_.get('spots', '0'), 16)
                for c in kl:
                    mask |= 1 << ((c // 100000) * nx + c % 100000)
                resp_['spots'] = format(mask, 'x')
                resp_.setdefault('layers', {})[str(layer)] = 1
                with_.setdefault('new_cells_layers', {})[str(layer)] = 1
        if paints and not wiped and len(t_):                # С9: названный цвет хода — в плитку его центра
            t_mm = SPREAD_MM * h_.px_on_mm if h_.px_on_mm else 128.0
            c_ = t_.mean(axis=0)
            pl = resp_.setdefault('cveta', {}).setdefault(f'{int(c_[1] // t_mm)}:{int(c_[0] // t_mm)}', [0.0] * 7)
            resp_['with_paint'] = resp_.get('with_paint', 0) + 1
            for x, d_ in _cveta(paints):
                pl[0] += d_
                for i in range(3):
                    pl[1 + i] += d_ * x[i]
                    pl[4 + i] += d_ * x[i] * x[i]
        label = {'resp_': ko, 'layer': str(layer)}
        label['eh'] = '' if stage is None else str(stage)       # Св-1
        if novyi_sloi:
            self.called('новый слой')
        label['stage'] = ('eh:' + str(stage)) if stage is not None else ko      # Г-8: раз на этап
        if paints and not wiped and len(t_) and resp_.get('formula') != 0:     # М-1, С16: первые 100 ходов с краской
            f_ = resp_.setdefault('formula', [0, 0, []])
            f_[0] += 1
            if not mix:
                f_[1] += 1
                klyuch_cveta = ':'.join(f'{float(v):.4f}' for c, d_ in paints for v in (*np.asarray(c).ravel(), d_))
                if klyuch_cveta not in f_[2]:
                    f_[2].append(klyuch_cveta)
            if f_[0] >= FORMULA_STROKES:
                different = len(f_[2])
                if f_[1] >= FORMULA_SHARE * f_[0] and different >= FORMULA_SHARE * f_[1]:
                    self._add('S_16', 'S_16:' + ko, fact_formulas(self._name(ko), f_[0], f_[1], different),
                                   TOOLS_FORMULAS + [f'h_.sameness({self._selection(ko)})'])
                    label['formula'] = 1
                resp_['formula'] = 0                               # раз на объект: первая сотня сосчитана
        if h_.px_on_mm is not None and float(h_.px_on_mm) != M_.NATIVE and 'S_15:canvas' not in self._keys():   # М-9
            what = M_.holds_px(brush, n_, h_.px_on_mm)
            if what:
                self._scale(h_, brush, name_brushes, what, sh_)
                label['scale'] = 1
        if novyi_sloi and not wiped and paints:
            label['novyi'] = _lightness(paints)
        if soft and not wiped and len(t_):
            label['tiles'] = _tiles(t_, sh_ / 2.0)
        if paints and not wiped and len(t_):                # С13: кисть, место хода, названный тон
            from .tool import wet_field
            c_ = _cveta(paints)
            label['brush'] = [id(brush), str(name_brushes or brush.name), wet_field(brush, '_left') is None]
            label['where'] = [float(t_[:, 0].mean()), float(t_[:, 1].mean()), max(DIRT_WIDTHS * sh_, 64.0)]
            label['tone'] = [sum(x[i] * d_ for x, d_ in c_) for i in range(3)]
            k_ = self.__dict__.setdefault('_brushes', {})
            z_ = k_.get(id(brush))
            if z_ is None or z_[0]() is not brush:
                k_[id(brush)] = [weakref.ref(brush), []]
        return label

    def stroke_lay(self, h_, label, meas, emptiness, at_once):
        """Мазок досчитан (`Холст._учесть_пустой`): С5 (пустые, чтение ответа), С6, С8."""
        with_ = self.count
        resp_ = with_['resp_'].get(label['resp_'])
        from . import summary as S_                             # Св-1
        eh = with_.setdefault('eh', {}).setdefault(label['eh'], S_.novyi())
        with_['э последний'] = label['eh']
        S_.account(eh, meas, label.get('tone'), emptiness)
        if meas is None:
            if resp_ is not None and emptiness is not None:
                resp_['pustye'][emptiness] = resp_['pustye'].get(emptiness, 0) + 1
        elif hasattr(meas, '__dict__') and 'closed' in meas.__dict__:
            meas.__dict__['_tally'] = _Account(self, label['resp_'], label['eh'])
        d_ = getattr(meas, '__dict__', {}) if meas is not None else {}
        meeting = self._meeting(h_, label, d_)
        if meeting and at_once:
            self._write()
            self._say()
        if 'novyi' in label and 'closed' in d_ and 'grey' not in d_:     # С6; мазок без следа говорит `ПустойМазок`, без замера (`замер=False`) — не судим
            closed = float(d_['closed'])
            if closed < THRESHOLD_CLOSED:
                layer = label['layer']
                color = d_.get('color')
                wet_amount = (d_.get('wet_data') or {}).get('on_wet', 0.0)
                tone = ('следа не видно' if color is None
                       else f'тон следа L {color["L"]:.0f} при названном {label["novyi"]:.0f}')
                under = 'there is no wet paint under it' if not wet_amount else f'по сырому {_ch_(wet_amount, 2)}'
                self._add('S_6', 'S_6:' + layer, f'первый мазок слоя «{layer}» — закрыто {_ch_(closed, 2)}, {tone}, {under}',
                               ['h_.test', 'print(resp_)', 'х.перебор(мазки, нагрузка=[…])', f'х.взгляд(область, без=[{layer!r}])'])
                if at_once:
                    self._write()
                    self._say()
        if ('scale' in label or 'formula' in label) and at_once:     # М-9: на первом мазке такой кисти; С16 — на сотом
            self._write()
            self._say()
        if 'brush' in label:
            self._dirt(label, d_ if meas is not None else {})
        if 'tiles' in label and meas is not None and d_.get('color') is not None:      # С8
            if (d_.get('wet_data') or {}).get('on_wet', 0.0) >= ALONG_WET:
                p_ = with_['with_'].setdefault(label['layer'], {})
                L = round(float(d_['color']['L']), 1)
                for t_ in label['tiles']:
                    k_ = str(t_)
                    z_ = p_.get(k_)
                    if z_ is None:
                        p_[k_] = [1, L, L]
                    else:
                        z_[0] += 1
                        z_[2] = L

    def _meeting(self, h_, label, d_):
        """Г-8: С19 и С20, Сл-1: С21 — по полям ответа `чужое` и `серый` (`встреча.разобрать`). True — добавлена новая."""
        from . import meeting as V_
        was = len(self.wait)
        if 'foreign' in d_:
            layer = label['layer']
            self._add('S_19', 'S_19:' + label['stage'], f'слой «{layer}» — {_z_(V_.word_foreign(d_["foreign"], True))}',
                           ['смешение_для(к, место, холст=х)', 'х.подсушить(…, область=)', 'х.мазок(…, слой=)'])
        if 'grey' in d_:
            self._add('S_20', 'S_20:' + label['stage'], f'слой «{label["layer"]}» — {_z_(V_.word_grey(d_["grey"], d_["color"]["L"]))}',
                           ['нагрузка_для(к, покрытие=)', 'х.подсушить(…, область=)', 'h_.test'])
        if d_.get('closed_flag') is not None:
            from . import under_top as N_
            if d_['visible'] < N_.CLOSED:
                self._add('S_21', 'S_21:' + label['stage'], f'ход в слой «{label["layer"]}»: {_z_(N_.word(d_["visible"], d_["closed_flag"]))}',
                               ['h_.poryadok_layers(names)', 'х.мазок(…, слой=новый_сверху)', f'х.взгляд(область, без=[{d_["closed_flag"]!r}])'])
        return len(self.wait) > was

    def _keys(self):
        return {p_['key'] for p_ in self.said + self.wait} | set(self.forgotten)

    def _scale(self, h_, brush, name_brushes, what, sh_):
        """С15 «масштаб» (М-9): холст не на `мм.РОДНОЙ` px/мм и первый мазок кистью, которая держит px (`масштаб.держит_px`):
        раз на холст — какие кисти и ширины здесь уходят от настройки и чем эта."""
        p = float(h_.px_on_mm)
        ch_ = lambda v: _ch_(v, 0) if abs(v - round(v)) < 0.05 else _ch_(v)
        name = str(name_brushes or getattr(brush, 'name', '') or brush.shape)
        self._add('S_15', 'S_15:canvas',
                       f'холст {ch_(p)} px/мм, физика на {M_.NATIVE:.0f}: px держат узкая уже {ch_(M_.NARROW_PX / p)} мм '
                       f'({M_.NARROW_PX:.0f} px; при {M_.NATIVE:.0f} px/мм — уже {ch_(M_.NARROW_PX / M_.NATIVE)} мм), мягкая, сухая, '
                       f'кромка густой; «{name}» {ch_(sh_ / p)} мм = {sh_:.0f} px: {", ".join(what)}',
                       ['х.проба(точки, кисть=к)', 'х.взгляд(область, масштаб=4)', 'h_.gap_map(region)'])

    def _dirt(self, label, d_):
        """С13: подбор чужого тона кистью и ходы, что после него легли далеко (по полям ответа: `сырое`, `цвет`)."""
        go, name, clean = label['brush']
        z_ = self.__dict__.get('_brushes', {}).get(go)
        if z_ is None:
            return
        picks = z_[1]
        if clean:                                       # вытерта (или новая) до этого хода
            if picks:
                self.called('brush')                       # Св-1: инструменты С13 `к.вытереть()`, `к.с()`
            picks.clear()
        cx, cy, far = label['where']
        L, a, b = label['tone']
        k_ = self.count.setdefault('k_', {}).setdefault(json.dumps([name, label['resp_']], ensure_ascii=False), [0, 0, 0.0, 0.0, 0.0])
        k_[1] += 1
        color = d_.get('color')
        if color is not None:
            C, h = float(color['C']), math.radians(float(color['h']))
            dL, dab = abs(float(color['L']) - L), math.hypot(C * math.cos(h) - a, C * math.sin(h) - b)
        further = [math.hypot(p[0] - cx, p[1] - cy) for p in picks]
        further = [r for r in further if r > far]
        if further and color is not None:
            k_[0] += 1
            k_[2], k_[3], k_[4] = max(k_[2], dL), max(k_[3], dab), max(k_[4], max(further))
        for p in picks:
            p[2] += 1
        picks[:] = [p for p in picks if p[2] < DIRT_STROKES]
        if color is not None and (d_.get('wet_data') or {}).get('to_applied', 0.0) >= GRYAZ_K_POLOZHENNOMU \
                and (dL >= DIRT_L or dab >= DIRT_AB):
            picks.append([cx, cy, 0])

    # ------------------------------------------------------------ рельеф
    def relief(self, h_):
        """М-2: С10–С12 по слоям, в которые с прошлого счёта легли мазки; `х.сохранить`, `х.закрыть` (холст досчитан)."""
        if not self.on or self._pid != os.getpid() or not {'S_10', 'S_11', 'S_12'} - self.off:
            return
        new_cells = self.count.get('new_cells_layers') or {}
        if not new_cells:
            return
        from . import hints_relief as R_
        was = {p_['key'] for p_ in self.said + self.wait}
        layers = {s for s in new_cells if s in h_.layers and not {'S_10:with_:' + s, 'S_11:with_:' + s} <= was}
        nx = math.ceil(h_.full_width / CELL)
        subjects = {}
        for ko, resp_ in self.count['resp_'].items():
            if 'spots' in resp_ and 'S_12:' + ko not in was and any(s in new_cells for s in resp_.get('layers', {})):
                mask = int(resp_['spots'], 16)
                bits = np.nonzero(np.unpackbits(np.frombuffer(mask.to_bytes((mask.bit_length() + 7) // 8, 'little'), np.uint8),
                                                bitorder='little'))[0]
                subjects[ko] = (list(resp_['layers']), set(((bits // nx) * 100000 + bits % nx).tolist()))
        for kind, key, fact, and_ in R_.count(h_, layers, subjects):
            self._add(kind, key, fact, and_)
        self.count['new_cells_layers'] = {}

    def cut(self, h_, cells):
        """М-3: С18 — какая доля холста срезана ножом (`х.прижать`). клетки — {номер клетки `КЛЕТКА` px: срезано px} этого
        хода; по клетке помнится наибольшее за ход (повторный ход по месту площадь не удваивает)."""
        if not self.on or self._pid != os.getpid() or 'S_18' in self.off:
            return
        with_ = self.count.setdefault('cut', {})
        for k_, n in cells.items():
            with_[str(k_)] = max(int(n), int(with_.get(str(k_), 0)))
        share = sum(with_.values()) / max(h_.full_width * h_.full_height, 1)
        if share > CUT_SHARE:
            self._add('S_18', 'S_18:canvas', f'ножом (`х.прижать`) срезано {share:.0%} холста — срез гладкий, фактуры мазка на нём нет',
                           ['h_.view(region)', 'h_.grooves(region)', 'h_.png_height(path)'])

    # ------------------------------------------------------------ глаза
    def eye(self, name):
        self.eyes[name] = self.eyes.get(name, 0) + 1
        self.called(name)
        if name in _LOOK:
            self.count['after_eye'] = 0
            self.count['outputs'] = 0

    def output(self, h_):
        """Холст выведен целиком (`png`, `картинка` без области): С4 — на этом вызове."""
        with_ = self.count
        with_['outputs'] += 1
        if with_['after_eye'] < THRESHOLD_EYE:
            return
        stage = h_._stage
        count = ', '.join(f'{and_} {self.eyes.get(and_, 0)}' for and_ in EYES if and_ in ('view', 'views', 'overview', 'difference')
                         or self.eyes.get(and_, 0))
        zeros = {'view': 'х.взгляд(область, рядом=)', 'views': 'h_.views(target=)', 'overview': 'h_.overview(target)', 'difference': 'h_.difference(target)'}
        and_ = [in_ for k_, in_ in zeros.items() if not self.eyes.get(k_, 0)]
        for k_, in_ in zeros.items():
            if len(and_) >= 2:
                break
            if in_ not in and_:
                and_.append(in_)
        self._add('S_4', f'S_4:{stage}', f'{_mn(with_["после_глаз"], "stroke", "stroke", "stroke_count")} без взгляд, виды, обзор (png, картинка — не в '   # М-10 (б): что
                       f'счёт); выведен целиком {_mn(with_["outputs"], "raz", "times_", "raz")}; за лист {count}', and_)   # в счёте — словами
        self._write()
        self._say()

    def manner(self, m_):
        """`х.манера(…, образец=)`: «цвет в пятне» p50 холста и образца — в факт С9; прямые края пятен и жёсткие края
        холста и образца — в факты С22, С23."""
        def pair(section, field):
            try:
                a, b = m_.canvas[section][field], m_.sample[section][field]
            except Exception:                                # noqa: BLE001 — мерка без образца или без раздела
                return None
            return None if a is None or b is None else [float(a), float(b)]
        if m_ is None or getattr(m_, 'sample', None) is None:
            return
        k_ = {'of_straight': pair('blot_edges', 'of_straight'), 'hard_share': pair('edges', 'hard_share')}
        if any(k_.values()):
            self.sample_edges = k_
        try:
            self.sample = [float(m_.canvas['color_in_patch']['p50']), float(m_.sample['color_in_patch']['p50'])]
        except Exception:                                    # noqa: BLE001 — мерка без образца или без раздела
            return

    # ------------------------------------------------------------ пуски, сохранения
    def start(self, h_, key, from_where):
        """С3: `Холст.загрузить(…, журнал=)` (ключ — сохранение) или первая пометка нового журнала."""
        z_ = self.starts.setdefault(key, {'n': 0})
        z_['n'] += 1
        if 'goes' in z_:
            z_['previous'] = z_['goes']
        z_['goes'] = [0, 0.0]
        self._start = (key, h_._counter, time.monotonic())
        if z_['n'] >= THRESHOLD_START and 'previous' in z_:
            m_, sec = z_['previous']
            self._add('S_3', 'S_3:' + key, f'{from_where} пишется в {z_["n"]}-й раз; прошлый пуск — '
                           f'{_mn(m_, "stroke", "stroke", "stroke_count")}, {_time(sec)} счёта',
                           ['h_.sweep', 'х.варианты и х.взять', 'х.снимок и х.откатить', 'python -m кисть.повтор … --scale',
                            'python -m кисть.повтор … --resume'])
        self._write()
        self._say()

    def mark(self, h_, text, stage, subject, previous=None):
        if previous != h_._stage:                          # Св-1: этап кончился — его сводка, до строк границы
            self.summary(previous, aloud=True)
        if self._first:
            self._first = False
            self.start(h_, 'start_val#' + json.dumps([str(text), stage, subject], ensure_ascii=False, default=str),
                      f'лист с первой пометкой «{text or stage or subject}»')
        self.border(h_)

    def loaded(self, h_, path, counter):
        self.forget(counter)            # журнал обрезан по этому сохранению: сосчитанное по мазкам после него — стёрто
        name = os.path.basename(os.fspath(path))
        key = f'{name}#{counter}'
        with_ = self.snapshots.get(key)
        self.count = copy.deepcopy(with_) if with_ is not None else _fresh_count()
        self._first = False
        self.start(h_, key, f'с «{name}» лист')

    def saved(self, h_, path):
        """Ответ — сводка этапа (Св-1): сказана до строк границы, по подсказкам, что звучали раньше неё."""
        summary = self.summary(self.stage_summary(h_), aloud=True)
        self.relief(h_)
        self.depth(h_)
        key = f'{os.path.basename(os.fspath(path))}#{h_._counter}'
        self.snapshots.pop(key, None)
        self.snapshots[key] = copy.deepcopy(self.count)
        while len(self.snapshots) > SNAPSHOTS:
            del self.snapshots[next(iter(self.snapshots))]
        self.border(h_)
        return summary

    # ------------------------------------------------------------ С14: зеркало с адресом
    def _spots(self):
        """С14 (зеркало с адресом, РЕШЕНИЕ DEN 18.11 23:33 +04): зоны (объект, без пометки — слой), у которых с прошлой
        мерки легло от `однообразие.МЕСТО_ХОДОВ` ходов, — по журналу листа местами (`однообразие.места_мазков`); худшее
        место зоны с оценкой от `однообразие.ПОРОГ_МЕСТА` — в подсказку. Холст без журнала — молчит."""
        if self._journal is None or {'S_14', 'S_17', 'S_22'} <= self.off:
            return
        from . import sameness as O_
        was = {p_['key'] for p_ in self.said + self.wait} | set(self.forgotten)
        needed = lambda kind, ko: kind not in self.off and f'{kind}:{ko}' not in was
        zones, zony14 = {}, set()
        for ko, resp_ in self.count['resp_'].items():
            if (needed('S_14', ko) or needed('S_17', ko) or needed('S_22', ko)) and resp_['stroke_count'] - resp_.get('measures', 0) >= O_.SPOT_STROKES:
                z_ = ('subject' if ko.startswith('resp_:') else 'layer', ko.split(":", 1)[1])
                zones[z_] = ko
                if needed('S_14', ko):
                    zony14.add(z_)
        if not zones:
            return
        r_ = self.strokes_sheet()
        if r_ is None:
            return
        strokes, meta = r_
        for ko in zones.values():
            self.count['resp_'][ko]['measures'] = self.count['resp_'][ko]['stroke_count']
        self._points(O_, strokes, {z_: ko for z_, ko in zones.items() if needed('S_17', ko)})
        self._straightness(O_, strokes, {z_: ko for z_, ko in zones.items() if needed('S_22', ko)})
        if not zony14:
            return
        spots, subjects, _ = O_.spots_strokes(strokes, O_._cell_px(meta, None), zony14)
        said = set()
        for d_ in spots:                                  # худшие первыми: первое место зоны — её худшее
            z_ = ('subject', d_['subject']) if 'subject' in d_ else ('layer', d_['layer'])
            if z_ in said or d_['score'] < O_.THRESHOLD_SPOTS:
                continue
            said.add(z_)
            ko, ob = zones[z_], subjects[z_]
            narrow_any = ([t_ for t_ in d_['narrow_by'] if t_[0] not in ('wiped', 'points')][:3]     # точки — своей подсказкой С17
                    + [t_ for t_ in d_['narrow_by'] if t_[0] == 'wiped'])
            self._add('S_14', 'S_14:' + ko, f'{self._name(ko)}, рамка {tuple(d_["frame"])}: {d_["stroke_count"]} ходов — '
                           + ', '.join(t_[2] for t_ in narrow_any) + f'; мест от {_ch_(O_.THRESHOLD_SPOTS)} — {ob["worst"]} из {ob["n_spots"]}',
                           ['c.uniformity(path=…)', f'h_.sameness({self._selection(ko)})', 'h_.views(region)'])
            if any(p_['key'] == 'S_1:' + ko for p_ in self.said + self.wait):      # о серии уже говорит С1: адрес —
                p_ = next((p_ for p_ in self.wait if p_['key'] == 'S_14:' + ko), None)   # полем `подсказки` и в
                if p_ is not None:                                                    # `х.подсказки`, без второй
                    self.wait.remove(p_)                                              # строки о той же зоне
                    self.said.append(p_)

    def _points(self, O_, strokes, zones):
        """С17 (М-12): зона (вид, имя) → ключ счёта; у зоны от `О.МЕСТО_ХОДОВ` ходов в журнале доля ходов короче
        `О.КОРОТКИЙ` своей ширины от `О.ДОЛЯ_ТОЧЕК` — факт тем же словом, что у зеркала."""
        if not zones:
            return
        gr = {}
        for m_ in strokes:
            z_ = O_._name_zones(m_)
            if z_ in zones:
                gr.setdefault(z_, []).append(m_)
        for z_, mm in gr.items():
            if len(mm) < O_.SPOT_STROKES:
                continue
            h_ = O_._stroke_t([O_._stroke_features(m_) for m_ in mm])
            share = h_['shorter_than_1.5_width']
            if share < O_.SHARE_POINTS:
                continue
            ko = zones[z_]
            self._add('S_17', 'S_17:' + ko, f'{self._name(ko)} — {O_.word_points(share)} (всего {len(mm)}), '
                           f'длина/ширина p50 {_ch_(h_["length/width"][1], 2)}',
                           [f'h_.sameness({self._selection(ko)})', 'c.uniformity(path=…)', 'х.манера(область, образец=)'])

    def _straightness(self, O_, strokes, zones):
        """С22: зона (вид, имя) → ключ счёта; у зоны от `ПРЯМОТА_ХОДОВ` ходов длиннее `ПРЯМОТА_ШИРИН` своих ширин доля
        прямых (путь к хорде до `ПРЯМОЙ_ИЗГИБ`) от `ПРЯМОТА_ДОЛЯ` — факт: прямых, одного наклона ±15°, кромки лент."""
        if not zones:
            return
        gr = {}
        for m_ in strokes:
            z_ = O_._name_zones(m_)
            if z_ in zones:
                gr.setdefault(z_, []).append(m_)
        for z_, mm in gr.items():
            p_ = [O_._stroke_features(m_) for m_ in mm]
            d_ = [q for q in p_ if q['length'] >= STRAIGHTNESS_WIDTHS * max(q['width'], 1e-6)]
            if len(d_) < STRAIGHTNESS_STROKES:
                continue
            dm = [m_ for m_, q in zip(mm, p_) if q['length'] >= STRAIGHTNESS_WIDTHS * max(q['width'], 1e-6)]
            even_share = float(np.mean([even_map(m_) for m_ in dm]))
            if even_share < STRAIGHTNESS_SHARE:
                continue
            curvature = np.asarray([q['curvature'] for q in d_], np.float64)
            share = float((curvature <= STRAIGHT_CURVATURE).mean())
            ko = zones[z_]
            n_ = np.asarray([q['tilt_val'] for q in d_], np.float64)
            n_ = n_[np.isfinite(n_)]
            tilt_val = ''
            if len(n_):
                h = np.bincount(np.floor(n_ % 180.0).astype(np.int64) % 180, minlength=180)
                windows = np.convolve(np.concatenate([h, h[:29]]), np.ones(30, np.int64), 'valid')[:180]
                i = int(np.argmax(windows))                    # окно 30° с наибольшим числом ходов: [i, i + 30)
                in_ = n_[((n_ - i) % 180.0) < 30.0]
                with_ = math.degrees(math.atan2(np.sin(np.radians(2 * in_)).mean(), np.cos(np.radians(2 * in_)).mean())) / 2 % 180
                tilt_val = f', наклон {with_:.0f}°±15° у {100.0 * len(in_) / len(n_):.0f} %'
            tape_band = self._kromki(ko)
            at_ = ''
            k_ = (self.sample_edges or {}).get('of_straight')
            if k_:
                at_ = f'; прямых краёв у образца {_ch_(100 * k_[1], 0)} %, у холста {_ch_(100 * k_[0], 0)} %'
            and_ = ['х.мазок(точки руки, …)', 'нажим_вдоль(точки, …)', 'углы_вдоль(…, поворот=)']
            than = 'по линейке' if share >= STRAIGHTNESS_SHARE else 'по лекалу'
            hand = self._hand_can()            # Рм-3: рука выключена и модель может её включить — строка о ней
            if hand:
                and_.append('c.hand(…)')
            # слова о руке уходят первыми, если строка длинна (инструмент `х.рука(…)` остаётся)
            fact = fit(f'{self._name(ko)} — ровных {100 * even_share:.0f} % из {len(d_)} длинных ходов, прямых {100 * share:.0f} %',
                          [tilt_val, tape_band, at_, f'; похоже на чертёж {than}', '; ровная линия — не человек' if hand else ''], '', and_,
                          leaves=(4, 0, 1))
            self._add('S_22', 'S_22:' + ko, fact, and_)

    def _hand_can(self):
        """С22 (Рм-3): рука холста выключена, а ручка `рука.json` не запрещает модели её включить."""
        h_ = self._canvas()
        r_ = None if h_ is None else h_.__dict__.get('_hand')
        return r_ is None or (not r_.on and r_.position != 'disabled')

    def _kromki(self, ko):
        """С22: кромки лент скотча по клеткам зоны, мм — словами (пусто — лент по зоне нет)."""
        tapes = self.count.get('tapes') or {}
        resp_ = self.count['resp_'].get(ko) or {}
        if not tapes or 'spots' not in resp_:
            return ''
        spots = int(resp_['spots'], 16)
        mm, n = 0.0, 0
        for mask, length in tapes.values():
            m_ = int(mask, 16)
            all_total = bin(m_).count('1')
            common = bin(m_ & spots).count('1')
            if all_total and length * common / all_total >= RIM_MM:
                mm += length * common / all_total
                n += 1
        return f', скотч по краю {mm:.0f} мм' if n else ''

    def tape_band(self, h_, name, mask):
        """`х.скотч`: кромка ленты — клетками `КЛЕТКА` (номер бита — как у `о['spots']`) и длиной, мм — в счёт С22."""
        if not self.on or self._pid != os.getpid() or 'S_22' in self.off:
            return
        m_ = np.asarray(mask, bool)
        rim = m_.copy()
        rim[1:-1, 1:-1] &= ~(m_[:-2, 1:-1] & m_[2:, 1:-1] & m_[1:-1, :-2] & m_[1:-1, 2:])
        ys, xs = np.nonzero(rim)
        if not len(ys):
            return
        nx = math.ceil(h_.full_width / CELL)
        bits = np.unique((ys // CELL) * nx + xs // CELL)
        b = np.zeros(int(bits.max()) // 8 + 1, np.uint8)
        np.bitwise_or.at(b, bits // 8, (1 << (bits % 8)).astype(np.uint8))
        length = len(ys) / float(h_.px_on_mm or M_.NATIVE)
        self.count.setdefault('tapes', {})[str(name)] = [format(int.from_bytes(b.tobytes(), 'little'), 'x'), round(length, 1)]

    def depth(self, h_):
        """С23: `х.сохранить` — у объектов одна резкость или плоский тон (`подсказки_глубина.py`); мерка — от
        `подсказки_глубина.ХОДОВ` новых мазков с прошлой."""
        if not self.on or self._pid != os.getpid() or 'S_23' in self.off:
            return
        if 'S_23:canvas' in self._keys():
            return
        from . import hints_depth as G_
        if h_._counter - self.count.get('depth', 0) < G_.STROKES:
            return
        self.count['depth'] = int(h_._counter)
        nx = math.ceil(h_.full_width / CELL)
        subjects = {}
        for ko, resp_ in self.count['resp_'].items():
            if ko.startswith('resp_:') and 'spots' in resp_:
                mask = int(resp_['spots'], 16)
                bits = np.nonzero(np.unpackbits(np.frombuffer(mask.to_bytes((mask.bit_length() + 7) // 8, 'little'), np.uint8),
                                                bitorder='little'))[0]
                subjects[ko] = set(((bits // nx) * 100000 + bits % nx).tolist())
        if len(subjects) < G_.SUBJECTS:
            return
        f_ = G_.count(h_, subjects, CELL, (self.sample_edges or {}).get('hard_share'))
        if f_ is not None:
            self._add('S_23', f_[0], f_[1], f_[2])

    # ------------------------------------------------------------ граница
    def border(self, h_=None):
        """Смена объекта или этапа, сохранение, закрытие, конец процесса: С1, С5, С8 — по счёту; одна строка."""
        h_ = self._canvas() if h_ is None else h_
        if h_ is None or not self.on or self._pid != os.getpid():
            return
        self.forget(h_._counter)         # сверка: факт не может быть сосчитан по мазкам, которых у холста нет
        if self._start is not None:
            k_, c0, t0 = self._start
            if k_ in self.starts:
                self.starts[k_]['goes'] = [int(h_._counter - c0), round(time.monotonic() - t0, 1)]
        for ko, resp_ in self.count['resp_'].items():
            if resp_['series_all']:
                s = max(resp_['series_all'].values(), key=lambda s: s[0])
                if s[0] >= THRESHOLD_SERIES:
                    sector = 'без наклона' if s[2] < 0 else f'в секторе {s[2] * 30}°±15°'
                    cell_count = math.ceil(h_.full_width / CELL) * math.ceil(h_.full_height / CELL)
                    share = 100.0 * len(s[4]) / max(cell_count, 1)
                    self._add('S_1', 'S_1:' + ko, f'{self._name(ko)} — {_mn(resp_["stroke_count"], "stroke_t", "of_stroke", "stroke_count")}, из них {s[0]} '
                                   f'одной кистью ({s[1]}), {sector}, {s[3]}; под ними {share:.0f} % холста',
                                   [f'h_.sameness({self._selection(ko)})', 'h_.views(region)', 'х.манера(область, образец=)'])   # 5г: строка до ~220 знаков
            r_ = _spread(resp_)
            if r_ is not None and r_[1] <= SPREAD_AB and r_[2] <= SPREAD_L:
                at_ = ''
                if self.sample:
                    at_ = f'; цвет в пятне (х.манера): холст {_ch_(self.sample[0], 4)}, образец {_ch_(self.sample[1], 4)}'
                self._add('S_9', 'S_9:' + ko, f'{self._name(ko)} — {_mn(resp_["with_paint"], "stroke_t", "of_stroke", "stroke_count")} с краской; '
                               f'σ названных цветов в плитке {SPREAD_MM:.0f} мм: a, b {_ch_(r_[1], 3)}, L {_ch_(r_[2])}{at_}',
                               ['х.манера(область, образец=)', 'measure(picture)', 'h_.difference(target)'])
            empty = sum(resp_['pustye'].values())
            if empty >= THRESHOLD_EMPTY and resp_['read'] < SHARE_READ * resp_['stroke_count']:
                views = sorted(resp_['pustye'].items(), key=lambda t: -t[1])[:2]
                self._add('S_5', 'S_5:' + ko, f'{self._name(ko)} — {_mn(empty, "stroke", "stroke", "stroke_count")} без следа ('
                               + ', '.join(f'{in_[:40]} {n}' for in_, n in views) + f'), ответ мазка прочитан у {resp_["read"]} из {resp_["stroke_count"]}',
                               ['h_.pustye', 'print(resp_)', 'resp_.breaks', 'h_.rectangle_stroke'])
        self._spots()                   # после С1: о зоне, где С1 уже сказала серию, С14 строкой не звучит
        for key, k_ in self.count.get('k_', {}).items():
            if k_[0] >= THRESHOLD_DIRT:
                name, ko = json.loads(key)
                self._add('S_13', 'S_13:' + key, f'кисть «{name}», {self._name(ko)} — подобранное за {k_[4]:.0f} px отсюда '
                               f'в {_mn(k_[0], "ходе", "in_strokes", "in_strokes")} из {k_[1]}; тон следа против названного — до ΔL {_ch_(k_[2])}, '
                               f'Δa, b {_ch_(k_[3], 3)}', ['k_.wipe()', 'h_.view(region)', 'k_.with_()'])
        for layer, p_ in self.count['with_'].items():
            if not p_:
                continue
            k_, z_ = max(p_.items(), key=lambda t: t[1][0])
            if z_[0] >= THRESHOLD_SPOTS:
                tx, ty = int(k_) % 100000, int(k_) // 100000
                from2 = sum(1 for v in p_.values() if v[0] >= THRESHOLD_SPOTS)
                self._add('S_8', 'S_8:' + layer, f'мягкая с краской по сырому слоя «{layer}» через одно место '     # 5г: строка до ~220 знаков
                               f'(плитка {TILE} px у {tx * TILE}, {ty * TILE}) {_mn(z_[0], "raz", "times_", "raz")}, плиток от {THRESHOLD_SPOTS} — {from2}; '
                               f'тон первого хода L {z_[1]:.0f}, последнего L {z_[2]:.0f}',
                               ['resp_.wet_data', 'h_.transition(region)', 'х.подсушить(…, область=)'])
        self._write()
        self._say()


TOOLS_FORMULAS = ['х.палитра_с(область, образец, n)', 'х.палитра({имя: цвет})']


def fact_formulas(zone, stroke_count, not_from_palette, different):
    """С16 (М-1): факт «цвет формулой» — и подсказке, и зеркалу однообразия."""
    return (f'{zone} — из первых {_mn(stroke_count, "of_stroke", "stroke_count", "stroke_count")} с краской не с палитры {not_from_palette}, '
            f'цветов у них {different} разных: цвет формулой на каждый ход, не замесами')


def _to_stdout(text):
    """Канал: сказанная строка — и в stdout, если он не тот же файл, что stderr (иначе строка уже видна)."""
    import sys
    try:
        a, b = os.fstat(sys.stdout.fileno()), os.fstat(sys.stderr.fileno())
        if (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino):
            return
    except (AttributeError, OSError, ValueError):       # stdout подменён (тесты, блокнот) — пишем в него
        pass
    try:
        print(text, flush=True)
    except (OSError, ValueError):
        pass


def _cveta(paints):
    """С9: названные краски хода [(линейный RGB, доля)] -> [((L серой шкалы, a, b OKLab), доля)], доли в сумме 1."""
    from .paint import from_linear
    from .eye import oklab, _L
    in_ = sum(float(d_) for _, d_ in paints) or 1.0
    result = []
    for c, d_ in paints:
        lab = oklab(np.clip(from_linear(np.asarray(c, np.float64)) * 255.0, 0.0, 255.0))
        result.append(((float(_L(lab[0])), float(lab[1]), float(lab[2])), float(d_) / in_))
    return result


def _spread(resp_):
    """С9: σ названных цветов внутри плиток соседства, сведённая по всем плиткам: (ходов с краской, σ a, b, σ L) или None
    (ходов меньше порога, или соседей в плитках меньше четверти ходов — ходы врозь, счёт не о соседях)."""
    n = resp_.get('with_paint', 0)
    if n < SPREAD_STROKES:
        return None
    ss, st = np.zeros(3), 0.0
    for pl in resp_.get('cveta', {}).values():
        w = pl[0]
        if w <= 1.0 + 1e-9:
            continue
        avg = np.asarray(pl[1:4]) / w
        ss += np.maximum(np.asarray(pl[4:7]) - w * avg * avg, 0.0)
        st += w - 1.0
    if st < 0.25 * n:
        return None
    σ = np.sqrt(ss / st)
    return n, float(math.hypot(σ[1], σ[2])), float(σ[0])


def _lightness(paints):
    """Тон названной краски — L серой шкалы (как `цвет['L']` ответа)."""
    from .paint import from_linear
    from .eye import lightness
    try:
        lin = sum(np.asarray(c, np.float64) * float(d_) for c, d_ in paints)
        return float(lightness(np.clip(from_linear(lin) * 255.0, 0.0, 255.0)))
    except Exception:                                        # noqa: BLE001
        return float('nan')


def _along(t_, step):
    """Точки пути через не больше чем `шаг` px."""
    if len(t_) < 2:
        return t_
    d = np.hypot(*np.diff(t_, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(d)])
    if s[-1] <= 0:
        return t_[:1]
    u = np.linspace(0.0, s[-1], max(2, int(math.ceil(s[-1] / step)) + 1))
    return np.column_stack([np.interp(u, s, t_[:, 0]), np.interp(u, s, t_[:, 1])])


def _cells(t_, r, width, height=None):
    """Клетки `КЛЕТКА` px под путём шириной 2r (номер — y · 100000 + x)."""
    p_ = _along(t_, CELL / 2.0)
    k = int(math.ceil(r / CELL))
    o = np.arange(-k, k + 1)
    cx = np.floor(p_[:, 0] / CELL).astype(np.int64)
    cy = np.floor(p_[:, 1] / CELL).astype(np.int64)
    X = (cx[:, None, None] + o[None, None, :]).repeat(len(o), 1)
    Y = (cy[:, None, None] + o[None, :, None]).repeat(len(o), 2)
    m_ = (X >= 0) & (Y >= 0) & (X * CELL < width) & ((Y * CELL < height) if height else True)
    return set(np.unique(Y[m_] * 100000 + X[m_]).tolist())


def _tiles(t_, r):
    """Плитки `ПЛИТКА` px, через которые прошёл след кисти шириной 2r (центр плитки — не дальше r от пути)."""
    p_ = _along(t_, TILE / 4.0)
    k = int(math.ceil(r / TILE)) + 1
    o = np.arange(-k, k + 1)
    cx = np.floor(p_[:, 0] / TILE).astype(np.int64)
    cy = np.floor(p_[:, 1] / TILE).astype(np.int64)
    X = (cx[:, None, None] + o[None, None, :]).repeat(len(o), 1)
    Y = (cy[:, None, None] + o[None, :, None]).repeat(len(o), 2)
    dx = (X + 0.5) * TILE - p_[:, 0, None, None]
    dy = (Y + 0.5) * TILE - p_[:, 1, None, None]
    m_ = (X >= 0) & (Y >= 0) & (dx * dx + dy * dy <= max(r, TILE / 2.0) ** 2)
    return sorted(set((Y[m_] * 100000 + X[m_]).tolist()))


@atexit.register
def _end_process():
    _v_konce[0] = True
    for p_ in list(_live):
        try:
            p_.border()
        except Exception:                                    # noqa: BLE001 — интерпретатор закрывается
            pass


OFF = Hints(None, on=False)
