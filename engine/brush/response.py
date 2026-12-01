"""v4, 3г (К-1): ответ мазка — прямоугольник и замер следа. Только читает: холст, кисть, сиды и журнал не меняются.

`Холст.мазок` отвечает `Ответ` — тем же кортежем (x0, y0, x1, y1), что и раньше, с полями замера. Сразу, в конце
самого мазка (на ядрах — в процессе мазка, числа те же, что на одном ядре), считается дешёвое: `цвет` — тон холста по
закрашенным пикселям следа, `тело`, `закрыто`, `сырое` — из полей мазка (покрытие новой плёнки, касание кисти, снятое
сырое). Дорогое — `ширина`, `просветы`, `разрывы`, `край` — по запросу: считается при первом обращении к любому из
них из полей следа, которые ответ несёт с собой (покрытие и касание в прямоугольнике, 1 байт на пиксель, и путь);
от того, что легло на холст после мазка, не зависит.

Развёртка следа: поля покрытия и касания берутся вдоль хода рядами поперёк него (ряд на 1 px хода, у кисти шире
32 px — на 1/32 ширины; отсчёт поперёк через 0,5 px, у кисти от 24 px — через 1 px); в ней меряются ширина, просветы,
разрывы и край. Уровень тела — 90-й процентиль покрытия под кистью; «краска легла» — покрытие от половины его.
"""
import math

import numpy as np

from . import eye
from .paint import from_linear

UNDER_BRUSH = 0.5        # касание, от которого пиксель — под кистью
BODY = 0.5              # доля уровня тела, от которой краска «легла» (край следа — по ней же)
BORDER_FROM = 0.1          # кайма края: от этой доли уровня тела до ТЕЛО, px
ROWS = 1500            # потолок рядов развёртки: длинный ход берётся реже
TONE_ALONG = 16384          # тон следа: не больше стольких закрашенных пикселей (у большого следа — каждый k-й)
_ALONG_REQUEST = ('width', 'tufts', 'breaks', 'edge')
_READ = _ALONG_REQUEST + ('color', 'body', 'closed', 'wet_data', 'foreign', 'grey', 'visible', 'closed_flag', 'words')


class Response(tuple):
    """Ответ `Холст.мазок`: записанный прямоугольник (x0, y0, x1, y1) — как кортеж, и что вышло:

    цвет      — тон следа на холсте, как у `х.средний`: {'L', 'C', 'h', 'rgb', 'hex'}; среднее тона холста (без света
                рельефа, сквозь слои выше) по закрашенным пикселям следа — где покрытие новой плёнки не ниже половины
                уровня тела (если их больше 16 тыс. — по каждому k-му). None — следа не видно;
    тело      — 0–1: покрытие тела следа (90-й процентиль покрытия новой плёнки под кистью): кроющий ход ~1,
                протирка 0,2–0,4;
    закрыто   — 0–1: насколько новая краска закрыла лежавшее под кистью (среднее покрытие плёнки под кистью):
                кроющий ход ~1, протирка 0,2–0,4, сухая кисть — доля островов;
    просветы  — 0–1: доля места внутри следа (между его кромками, от первой краски хода до последней), где краска не
                легла — покрытие ниже половины уровня тела: борозды до грунта, острова сухой кисти, порванный ход;
    ширина    — px: ширина следа поперёк хода (медиана по ходу, от края до края);
    сырое     — {'on_wet_': доля места под кистью, где лежала сырая краска, 'picked_': какую долю её кисть сняла,
                'to_applied': снятое к положенному этим мазком (по объёму краски)}; у мастихина ещё 'onto_knife' —
                какая доля сырого под ножом срезана на нож и ушла с холста (нажим от 0,85);
    разрывы   — список мест, где ход порвался: {'from_': (x, y), 'to_': (x, y), 'length': px, 'spot': (доля хода от, до),
                'reason': 'pressure' — кисть оторвалась от холста, 'paint' — кисть шла, краска не легла}; вход и подъём
                кисти в начале и конце хода — не разрыв, а краска, что кончилась раньше хода, — разрыв до его конца;
    край      — {'border': px от 10 до 50 % уровня тела поперёк хода (медиана двух сторон), 'left', 'right' — то же
                по сторонам (слева и справа по ходу), 'tornness': px, насколько кромка гуляет вдоль хода, 'word':
                'hard' | 'soft' | 'torn'}; None — следа не видно.
    осталось  — Д-1: сколько живой краски осталось в ворсе кисти после хода, доля полной кисти 0–1 (`к.набрать(цвет,
                количество)`, ход без цвета); None — краска не живая: кисть полна на каждом ходе.

    чужое     — Г-8: ход по сырому чужому цвету — {'picked_': снятое к положенному, 'was_there', 'named': тоны (L, C, h,
                rgb, hex), 'ΔL', 'Δh', 'Δab': тон следа от названного ('Δh' None — у одного из цветов тона нет)};
                None — нет (пороги — `встреча.py`);
    серый     — Г-8: мягкая кроющей краской по сухому в новом слое — {'closed', 'path': какую долю пути от лежащего к
                названному прошёл тон следа, 'was_there', 'named'}; None — нет.
    видно     — Сл-1: доля следа, видная на листе, — не закрытая слоями выше (`под_верхом.py`); 1 — над ходом пусто,
                ход в верхнем слое или следа нет;
    закрыл    — Сл-1: имя слоя, что закрыл больше всех, когда `видно` меньше 0,9; None — нет.

    `цвет`, `тело`, `закрыто`, `сырое`, `чужое`, `серый`, `видно` сочтены вместе с мазком; `ширина`, `просветы`, `разрывы`, `край` — при первом
    обращении к любому из них (или `print(о)`): развёртка следа из его полей, что ответ несёт с собой.
    `print(о)` — строкой словами; `tuple(о)`, `о[0]`, `x0, y0, x1, y1 = о`, `о == (…)` — как у кортежа."""

    remaining = None
    foreign = None
    grey = None
    visible = 1.0
    closed_flag = None

    def __new__(cls, rectangle, **fields):
        resp_ = tuple.__new__(cls, rectangle)
        resp_.__dict__.update(fields)
        return resp_

    def __getnewargs__(self):
        return (tuple(self),)

    def __getattribute__(self, name):
        if name in _READ:                    # 5б: ответ прочитан — в счёт подсказок (С5)
            d_ = tuple.__getattribute__(self, '__dict__')
            at_ = d_.get('_tally')
            if at_ is not None:
                d_['_tally'] = None
                at_.read()
        return tuple.__getattribute__(self, name)

    def __getattr__(self, name):
        if name in _ALONG_REQUEST and '_trace' in self.__dict__:
            self.__dict__.update(_unfold(self.__dict__.pop('_trace')))
            return self.__dict__[name]
        raise AttributeError(name)

    @property
    def words(self):
        ch_ = [f'{tuple(self)}']
        if self.color is None:
            ch_.append('следа не видно')
        else:
            ch_.append(f"цвет L {self.color['L']:.0f} C {self.color['C']:.3f} h {self.color['h']:.0f} {self.color['hex']}")
        ch_.append(f'закрыто {self.closed:.2f}, просветы {self.tufts:.2f}')
        if self.width:
            ch_.append(f'ширина {self.width:.0f} px')
        if self.wet_data['on_wet'] > 0:
            ch_.append(f"по сырому {self.wet_data['on_wet']:.2f}, подобрано {self.wet_data['picked']:.2f}" + (f", на нож {self.wet_data['onto_knife']:.2f}" if self.wet_data.get('onto_knife') else ''))
        if self.foreign is not None:
            from .meeting import word_foreign
            ch_.append(word_foreign(self.foreign))
        if self.grey is not None:
            from .meeting import word_grey
            ch_.append(word_grey(self.grey, self.color['L']))
        if self.closed_flag is not None:
            from .under_top import word
            ch_.append(word(self.visible, self.closed_flag))
        if self.breaks:
            ch_.append('разрывы: ' + '; '.join(f"{r_['from2']}–{r_['until']} {r_['length']:.0f} px ({r_['cause']})" for r_ in self.breaks))
        if self.remaining is not None:
            ch_.append(f'на кисти осталось {self.remaining:.2f}' + (' — краска кончилась, набрать' if self.remaining < 0.02 else ''))
        if self.edge is not None:
            ch_.append(f"край {self.edge['word']} (кайма {self.edge['border']:.1f} px, рваность {self.edge['tornness']:.1f} px)")
        return ' · '.join(ch_)

    def __str__(self):
        return self.words


def _tone(h_, p_, where):
    """Средний тон холста по пикселям `где` прямоугольника `п` — тем же счётом, что `глаз.средний` (L серой шкалы,
    a, b OKLab; тон без света рельефа)."""
    if not where.any():
        return None
    tone = h_.picture(light=False, region=p_)[where]
    if len(tone) > TONE_ALONG:
        tone = tone[::-(-len(tone) // TONE_ALONG)]
    lab = eye.oklab(np.clip(from_linear(tone) * 255.0, 0.0, 255.0))
    L, ma, mb = float(eye._L(lab[:, 0]).mean()), float(lab[:, 1].mean()), float(lab[:, 2].mean())
    C = math.hypot(ma, mb)
    h = math.degrees(math.atan2(mb, ma)) % 360.0 if C >= 1e-6 else 0.0
    rgb = eye.color(L, C, h)
    return {'L': round(L, 2), 'C': round(C, 4), 'h': round(h, 1), 'rgb': rgb, 'hex': eye.hex_(rgb)}


def _take(fields, X, Y):
    """Поля (одной формы) в точках (X, Y) их пикселей (центр пикселя — целое + 0,5), билинейно; вне поля — 0."""
    V_, SH_ = fields[0].shape
    u, v = X - 0.5, Y - 0.5
    j0, i0 = np.floor(u), np.floor(v)
    fu, fv = u - j0, v - i0
    j0, i0 = np.clip(j0.astype(np.int64) + 1, 0, SH_), np.clip(i0.astype(np.int64) + 1, 0, V_)   # в поле с каймой нулей в 1 px
    inside = (u > -1.0) & (u < SH_) & (v > -1.0) & (v < V_)                                     # дальше каймы — ноль, а не край поля
    w00, w01, w10, w11 = (1 - fv) * (1 - fu) * inside, (1 - fv) * fu * inside, fv * (1 - fu) * inside, fv * fu * inside
    result = []
    for a in fields:
        b = np.zeros((V_ + 2, SH_ + 2))
        b[1:-1, 1:-1] = a
        result.append(b[i0, j0] * w00 + b[i0, j0 + 1] * w01 + b[i0 + 1, j0] * w10 + b[i0 + 1, j0 + 1] * w11)
    return result


def _scan(alpha, touch, x, y, W, angle):
    """Поля вдоль хода рядами поперёк: (покрытие, касание — (рядов, отсчётов), x и y рядов, длина хода до ряда px)."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    steps = np.hypot(np.diff(x), np.diff(y))
    length = np.concatenate([[0.0], np.cumsum(steps)])
    n = int(min(max(round(length[-1] / max(1.0, W / 32.0)), 1), ROWS)) + 1
    s = np.linspace(0.0, length[-1], n)
    xs, ys = (np.interp(s, length, x), np.interp(s, length, y)) if length[-1] > 0 else (x[:1].copy(), y[:1].copy())
    s = s[:len(xs)]
    d = max(2.0, 0.1 * W)                                    # касательная — по хорде ±d px: дрожь пути её не качает
    tx = np.interp(s + d, length, x) - np.interp(s - d, length, x) if length[-1] > 0 else np.ones(1)
    ty = np.interp(s + d, length, y) - np.interp(s - d, length, y) if length[-1] > 0 else np.zeros(1)
    norm = np.hypot(tx, ty)
    tx, ty = np.where(norm > 1e-9, tx / np.maximum(norm, 1e-9), 1.0), np.where(norm > 1e-9, ty / np.maximum(norm, 1e-9), 0.0)
    R, dt = 0.65 * W + 6.0, (0.5 if W < 24 else 1.0)         # поперёк: шире следа с запасом; отсчёт 0,5 px, у широкой кисти 1 px
    t = np.arange(-R, R + 0.5 * dt, dt)                      # t > 0 — справа по ходу (y вниз)
    X = xs[:, None] - ty[:, None] * t[None, :] - angle[0]
    Y = ys[:, None] + tx[:, None] * t[None, :] - angle[1]
    A, K = _take((alpha, touch), X, Y)
    return A, K, xs, ys, s, t


def _rows(m_):
    """Участки подряд идущих True: [(от, до включительно), …]."""
    m_ = np.asarray(m_, bool)
    if not m_.any():
        return []
    k_ = np.flatnonzero(np.diff(np.concatenate([[False], m_, [False]]).astype(np.int8)))
    return [(int(a), int(b) - 1) for a, b in zip(k_[::2], k_[1::2])]


def _run_medians(a, window):
    """Бегущая медиана ряда (окно нечётное), края — зеркалом."""
    window = int(window) | 1
    if window <= 1 or len(a) < 3:
        return a.copy()
    r = min(window // 2, len(a) - 1)
    b = np.pad(a, r, mode='reflect')
    return np.median(np.lib.stride_tricks.sliding_window_view(b, 2 * r + 1), axis=1)


def _quantile(a, q):
    """q-й квантиль ряда (ближайший по порядку) — без сортировки всего ряда."""
    k = int(round(q * (a.size - 1)))
    return float(np.partition(a, k)[k])


def measure_trace(h_, rectangle, fields):
    """Ответ мазка по полям следа от `укладка.положить_мазок(замер=…)` и тону холста `х` в его прямоугольнике: дешёвое —
    сразу, развёртка следа (`_развернуть`) — по запросу, из полей, сложенных в ответ."""
    alpha, touch, W = fields['alpha'], fields['touch'], float(fields['W'])
    under = touch > UNDER_BRUSH
    under_brush = alpha[under]
    spot = under_brush.size
    body = _quantile(under_brush, 0.9) if spot else 0.0
    threshold = BODY * body
    visible = spot > 0 and body >= 0.01
    wet_data = fields['wet_data']
    if wet_data is not None and spot:
        lay = wet_data[under]
        along_wet, lay = float((lay > 1e-4).mean()), float(lay.sum())
    else:
        lay, along_wet = 0.0, 0.0
    removed, laid = float(fields['removed']), float(fields['laid'])
    resp_ = dict(color=_tone(h_, rectangle, alpha >= threshold) if visible else None, body=round(body, 4),
             closed=round(float(under_brush.mean()), 4) if spot else 0.0,
             wet_data={'on_wet': round(along_wet, 3), 'picked': round(min(removed / lay, 1.0), 3) if lay > 1e-9 else 0.0,
                    'to_applied': round(removed / laid, 3) if laid > 1e-9 else 0.0})
    if 'on_knife' in fields:                      # «мастихин»: срезанное на нож с холста ушло
        resp_['wet_data']['onto_knife'] = round(min(float(fields['on_knife']) / lay, 1.0), 3) if lay > 1e-9 else 0.0
    if not visible:
        return Response(rectangle, width=0.0, tufts=1.0, breaks=[], edge=None, **resp_)
    x, y = np.asarray(fields['x']), np.asarray(fields['y'])
    k = max(1, int(len(x) / max(float(np.hypot(np.diff(x), np.diff(y)).sum()), 1.0)))      # путь с собой — точка на ~1 px хода
    k8 = lambda a: np.rint(np.clip(a, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Response(rectangle, _trace=dict(alpha=k8(alpha), touch=k8(touch), body=body, W=W, angle=tuple(fields['angle']),
                                           x=np.append(x[:-1:k], x[-1]).astype(np.float32), y=np.append(y[:-1:k], y[-1]).astype(np.float32)), **resp_)


def _unfold(trace):
    """Дорогая часть ответа — развёртка следа: {'width', 'tufts', 'breaks', 'edge'} из полей, что ответ несёт с собой."""
    W, body = trace['W'], trace['body']
    threshold = BODY * body
    resp_ = dict(width=0.0, tufts=1.0, breaks=[], edge=None)
    A, K, xs, ys, s, t = _scan(trace['alpha'] / 255.0, trace['touch'] / 255.0, trace['x'], trace['y'], W, trace['angle'])
    landed, kis = A >= threshold, K > UNDER_BRUSH
    dt, step = float(t[1] - t[0]), (float(s[1] - s[0]) if len(s) > 1 else 1.0)     # отсчёт поперёк и ряд вдоль, px
    f = kis.sum(1) * dt                                       # ширина касания ряда, px
    g = (landed & kis).sum(1) * dt                             # из неё — с краской
    exists = landed.any(1)
    lev = np.where(exists, t[np.argmax(landed, 1)], np.nan)      # кромки следа ряда: первая и последняя точка с краской
    is_right = np.where(exists, t[landed.shape[1] - 1 - np.argmax(landed[:, ::-1], 1)], np.nan)
    span = np.where(exists, is_right - lev + dt, 0.0)
    if exists.any():                                            # просветы — внутри следа: между кромками ряда, от первого ряда с краской до последнего
        a, b = int(np.argmax(exists)), len(exists) - 1 - int(np.argmax(exists[::-1]))
        inside = kis[a:b + 1] & np.where(exists[a:b + 1, None], (t[None, :] >= lev[a:b + 1, None]) & (t[None, :] <= is_right[a:b + 1, None]), True)
        resp_['tufts'] = round(float((inside & ~landed[a:b + 1]).sum() / max(int(inside.sum()), 1)), 4)
    f_body = float(np.median(f[f > 0])) if (f > 0).any() else 0.0
    torn = f < 0.25 * f_body
    share = np.where(f > 0, g / np.maximum(f, dt), 0.0)
    share = _run_medians(share, max(3, min(int(round(0.25 * W / step)), 41)))
    usually = float(np.percentile(share[~torn], 75)) if (~torn).any() else 0.0
    empty = ~torn & (share < min(0.5, 0.5 * usually))
    int_ = ~torn & ~empty
    if int_.any():
        resp_['width'] = round(float(np.median(span[int_])), 1)
    # --- разрывы: кисть оторвалась между касаниями ('нажим') или шла без краски ('краска')
    shorter = max(3.0, 0.2 * W)
    first_idx, last = (int(np.flatnonzero(int_)[0]), int(np.flatnonzero(int_)[-1])) if int_.any() else (len(s), -1)
    L = float(s[-1]) if len(s) > 1 and s[-1] > 0 else 1.0
    for cause, mask in (('pressure', torn), ('paint', empty)):
        for a, b in _rows(mask):
            inside = a > first_idx and b < last
            tail = cause == 'paint' and a > first_idx and s[b] - s[a] + step >= max(shorter, 0.5 * W)   # краска кончилась до конца хода
            if s[b] - s[a] + step < shorter or not (inside or tail):
                continue
            resp_['breaks'].append({'from2': (int(round(xs[a])), int(round(ys[a]))), 'until': (int(round(xs[b])), int(round(ys[b]))),
                                 'length': round(float(s[b] - s[a] + step), 1), 'spot': (round(float(s[a] / L), 3), round(float(s[b] / L), 3)),
                                 'cause': cause})
    resp_['breaks'].sort(key=lambda r_: r_['spot'])
    # --- край: кайма (10–50 % уровня тела) и рваность кромки вдоль хода, по сторонам
    if int_.sum() >= 3:
        low_side = A >= BORDER_FROM * body
        lev10 = t[np.argmax(low_side, 1)]
        prav10 = t[low_side.shape[1] - 1 - np.argmax(low_side[:, ::-1], 1)]
        border_mask, tatters = [], []
        window = max(5, min(int(round(W / step)), 41))
        for rim, outer, sign in ((lev, lev10, 1.0), (is_right, prav10, -1.0)):
            e = rim[int_]
            border_mask.append(float(np.median(sign * (e - outer[int_]))))
            ost = e - _run_medians(e, window)
            tatters.append(float(np.percentile(ost, 90) - np.percentile(ost, 10)) / 2.563)
        border, tornness = max(0.0, 0.5 * (border_mask[0] + border_mask[1])), 0.5 * (tatters[0] + tatters[1])
        word = 'torn' if tornness >= max(1.5, 0.05 * W) else 'soft' if border >= max(2.0, 0.05 * W) else 'hard'
        resp_['edge'] = {'border': round(border, 1), 'left': round(max(border_mask[0], 0.0), 1), 'right': round(max(border_mask[1], 0.0), 1),
                     'tornness': round(tornness, 2), 'word': word}
    return resp_
