"""Н-3: скотч-трафарет — малярная лента на холсте (`Холст.скотч`, `Холст.снять_скотч`).

Лента лежит на холсте там, где маска истинна. Краска мазков поверх неё ложится на ленту: под лентой слои
холста (все или один — `слой`) на это время пусты, а что в них было, лента держит у себя. Кромка ленты — ступенька
её высоты: кисть видит её тем же рельефом, что зерно грунта (`зерно.по_зерну`), — с ленты волосок сходит не
обрывом, у кромки на холсте он до дна не достаёт, пока нажим слаб; густая полная кисть кроет и тут.

Снятие: под лентой — что было до неё, бит в бит; краска на ленте уходит с ней. Физика у кромки:
- затёк — текучая краска (разбавитель, `ровно`), легшая у самой кромки, затекает под ленту на доли мм, тем глубже,
  чем больше нажим; густая и сухая не затекает. Глубину каждый мазок пишет ленте у своей кромки (`Лента.затекло`);
- разрыв — сырой пастоз, лёгший через кромку одной плёнкой, при снятии рвётся: у кромки часть его тела уходит с
  лентой, на глубину по толщине моста; сухое (`подсушить`) и схватившееся режется ровно.

Ни шума формы, ни случайного разброса здесь нет: неровность кромки — от борозд и толщины самой краски."""
import base64
import zlib

import numpy as np

from .canvas import MM_ON_H, Layer
from .mm import NATIVE

HEIGHT_MM = 0.1        # толщина малярной ленты по умолчанию, мм (0,25 h)
_SAG = (0.2, 0.5, 0.5, 0.08)   # затёк: до стольких мм под ленту; доля от нажима (0,5 + 0,5·нажим); текучесть (разбавитель, ровно), с которой затёк полный; столько h свежей краски у кромки — затёк полный
_BREAK = (0.25, 0.30, 0.50, 0.7, 0.5)   # разрыв: до стольких мм от кромки; мост тоньше стольких h не рвётся; на столько h сверх — разрыв полный; столько свежего тела уходит с лентой у самой кромки; на столько падает покрытие там, где тело ушло целиком
_LIFT_OFF = (0.15, 0.7, 0.35, 0.6)   # волосок, сходящий с ленты, касается холста не сразу: на стольких мм за кромкой при нажиме 0,6 и ленте 0,1 мм (с нажимом — короче, как 1,3 − нажим); столько тела и столько покрытия хода нет у самой кромки; густая краска висит на кончиках и мост держит, текучая затягивает щель — на эту долю короче
_ROLLER = (0.2, 0.35, 2.0, 0.15, 0.45)   # кисть, идущая на ленту, о её стенку сгребает краску кончиков: валик шириной столько мм у кромки на холсте; столько краски, что легла бы на ленту в первых px (их столько) за кромкой, сгребается при густой краске и нажиме 1; густота — тело свежей краски сверх стольких h, полная — ещё на столько
_FIELD = 6              # px вокруг ленты, что она держит у себя (сырой разрыв и сверка)
_RING = 2.0          # px снаружи у кромки: краска, легшая сюда, затекает под ленту
_UP = 3.0           # px: откуда пришёл волосок — столько назад по ходу (на ленте ли он был)
_SMOOTH = 1.0        # σ px: кромка ленты — линия, а не лесенка пикселей маски (доля ленты в пикселе кромки)


def _edt(mask, indices=False):
    from scipy import ndimage
    return ndimage.distance_transform_edt(mask, return_indices=indices)


def maska_v_stroku(mask):
    """bool H×W -> строка журнала: zlib(packbits) в base64."""
    return base64.b64encode(zlib.compress(np.packbits(np.asarray(mask, bool), axis=None).tobytes(), 9)).decode('ascii')


def mask_from_lines(line, shape):
    in_, sh_ = (int(v) for v in shape)
    bits = np.frombuffer(zlib.decompress(base64.b64decode(line)), np.uint8)
    return np.unpackbits(bits, count=in_ * sh_).astype(bool).reshape(in_, sh_)


def v_razmer(mask, height, width):
    """Маска журнала другого масштаба (повтор `--scale`) — ближайшим пикселем."""
    if mask.shape == (height, width):
        return mask
    iy = np.minimum((np.arange(height) + 0.5) * mask.shape[0] / height, mask.shape[0] - 1).astype(np.intp)
    ix = np.minimum((np.arange(width) + 0.5) * mask.shape[1] / width, mask.shape[1] - 1).astype(np.intp)
    return mask[iy][:, ix]


class Band:
    """Одна лента: имя, маска (bool, весь холст), слой (None — все слои), высота (h), рамка поля (y0, y1, x0, x1 холста),
    что было в слоях в рамке до ленты (`под`), затёк по кромке (px, в рамке)."""

    def __init__(self, name, mask, layer, height_mm):
        self.name, self.layer = str(name), layer
        self.mask = np.asarray(mask, bool)
        self.height_mm = float(height_mm)
        self.height = self.height_mm / MM_ON_H
        ys, xs = np.nonzero(self.mask)
        in_, sh_ = self.mask.shape
        self.frame = (max(int(ys.min()) - _FIELD, 0), min(int(ys.max()) + 1 + _FIELD, in_),
                      max(int(xs.min()) - _FIELD, 0), min(int(xs.max()) + 1 + _FIELD, sh_))
        y0, y1, x0, x1 = self.frame
        m_ = self.mask[y0:y1, x0:x1]
        d_outside, (iy, ix) = _edt(~m_, indices=True)
        d_under = _edt(m_)
        self.ring = ~m_ & (d_outside <= _RING)
        self.k_lente = (iy.astype(np.int32), ix.astype(np.int32))      # снаружи — ближайший пиксель ленты
        from scipy import ndimage
        b = np.where(m_, -(d_under - 0.5), d_outside - 0.5).astype(np.float32)   # px от кромки: снаружи +, под лентой −
        self.ot_kromki = b
        bs = ndimage.gaussian_filter(b, _SMOOTH, mode='nearest')
        gy, gx = np.gradient(bs)
        n_ = np.maximum(np.hypot(gx, gy), 1e-6)
        self.normal = ((-gx / n_).astype(np.float32), (-gy / n_).astype(np.float32))   # к ленте
        # доля ленты в пикселе кромки — по сглаженной линии, только в пикселях маски: краска за кромкой — вся, а пиксель
        # ленты на лесенке маски — часть его вне ленты, она несёт краску (кромка — линия, а не лесенка)
        self.share = np.where(m_, np.clip(0.5 - bs, 0.0, 1.0), 0.0).astype(np.float32)
        self.sag = np.zeros(m_.shape, np.float32)
        self.under = {}          # имя слоя -> {поле: массив рамки}; слоя, которого не было, нет

    def __repr__(self):
        return (f'лента «{self.name}»: {int(self.mask.sum())} px, высота {self.height_mm:g} мм, '
                + ('все слои' if self.layer is None else f'слой «{self.layer}»'))

    def catches(self, layer):
        return self.layer is None or layer == self.layer

    def m_(self):
        y0, y1, x0, x1 = self.frame
        return self.mask[y0:y1, x0:x1]

    def relief(self, x0, y0, x1, y1):
        """Высота ленты (h) в прямоугольнике холста (может выходить за край)."""
        t = np.zeros((y1 - y0, x1 - x0), np.float32)
        in_, sh_ = self.mask.shape
        xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x1, sh_), min(y1, in_)
        if xb > xa and yb > ya:
            t[ya - y0:yb - y0, xa - x0:xb - x0] = self.mask[ya:yb, xa:xb] * np.float32(self.height)
        return t

    def flowed(self, rectangle, until, after, fluidity, pressure, px_on_mm):
        """После мазка: свежая краска (после − до, h) в прямоугольнике холста (y0, y1, x0, x1) у кромки снаружи
        затекает под ленту — глубина (px) в кольцо кромки."""
        if fluidity <= 0.0:
            return
        y0, y1, x0, x1 = rectangle
        ry0, ry1, rx0, rx1 = self.frame
        ya, yb, xa, xb = max(y0, ry0), min(y1, ry1), max(x0, rx0), min(x1, rx1)
        if yb <= ya or xb <= xa:
            return
        with_ = (slice(ya - y0, yb - y0), slice(xa - x0, xb - x0))
        r_ = (slice(ya - ry0, yb - ry0), slice(xa - rx0, xb - rx0))
        fresh = np.maximum(after[with_] - until[with_], 0.0)
        deep = (_SAG[0] * (px_on_mm or NATIVE) * (0.5 + 0.5 * float(pressure)) * min(float(fluidity) / _SAG[2], 1.0)
                 * np.clip(fresh / _SAG[3], 0.0, 1.0))
        deep = np.where(self.ring[r_], deep, 0.0).astype(np.float32)
        np.maximum(self.sag[r_], deep, out=self.sag[r_])


def _directions(points):
    t_ = np.asarray(points, np.float64)
    if t_.ndim != 2 or len(t_) < 2:
        return None
    d_ = np.gradient(t_[:, :2], axis=0)
    n_ = np.hypot(d_[:, 0], d_[:, 1])
    if not (n_ > 1e-9).any():
        return None
    d_ = np.where(n_[:, None] > 1e-9, d_ / np.maximum(n_, 1e-12)[:, None], 0.0)
    return t_, d_


def u_kromki(tape_band, with_, straight, to_h, to_a, points, px_on_mm, thinner, fluidity=0.0, angle=(0, 0)):
    """После мазка в слой `с`, у кромки ленты на холсте: обрыв — волосок, сошедший с ленты, касается холста не сразу
    (щель короче с нажимом и у густой краски); валик — кисть, идущая на ленту, сгребает краску кончиков о её стенку
    к кромке (больше с нажимом и густотой). Откуда и куда шёл волосок — по ходу кисти у этого места."""
    nd = _directions(points)
    if nd is None:
        return
    t_, d_ = nd
    y0, y1, x0, x1 = straight
    ry0, ry1, rx0, rx1 = tape_band.frame
    ya, yb, xa, xb = max(y0, ry0), min(y1, ry1), max(x0, rx0), min(x1, rx1)
    if yb <= ya or xb <= xa:
        return
    sl = (slice(ya - y0, yb - y0), slice(xa - x0, xb - x0))
    r_ = (slice(ya - ry0, yb - ry0), slice(xa - rx0, xb - rx0))
    m_, b = tape_band.m_()[r_], tape_band.ot_kromki[r_]
    band = ~m_ & (b < 3.0)
    if not band.any():
        return
    oy, ox = angle                                                     # угол массивов слоя на холсте (участок)
    m0 = (slice(ya - oy, yb - oy), slice(xa - ox, xb - ox))
    h = np.array(with_.thickness[m0]); a = np.array(with_.coverage[m0])
    h0, a0 = to_h[sl], to_a[sl]
    fresh = np.maximum(h - h0, 0.0)
    svezhee_a = np.maximum(a - a0, 0.0)
    if not (fresh[band] > 0.0).any():
        return
    mm = px_on_mm or NATIVE
    py, px = np.nonzero(band)
    X, Y = px + xa + 0.5, py + ya + 0.5
    # ближайшая точка хода — его направление и нажим здесь
    near = np.empty(len(X), np.intp)
    for i in range(0, len(X), 4096):
        dx = X[i:i + 4096, None] - t_[None, :, 0]
        dy = Y[i:i + 4096, None] - t_[None, :, 1]
        near[i:i + 4096] = np.argmin(dx * dx + dy * dy, axis=1)
    dx_, dy_ = d_[near, 0], d_[near, 1]
    pressure = t_[near, 2] if t_.shape[1] > 2 else np.full(len(X), 0.85)
    in_, sh_ = tape_band.mask.shape
    def on_band(x, y):
        ix = np.clip(np.floor(x).astype(np.intp), 0, sh_ - 1)
        iy = np.clip(np.floor(y).astype(np.intp), 0, in_ - 1)
        return tape_band.mask[iy, ix] & (x >= 0) & (x < sh_) & (y >= 0) & (y < in_)
    came = on_band(X - dx_ * _UP, Y - dy_ * _UP)      # волосок пришёл с ленты
    leaves = on_band(X + dx_ * _UP, Y + dy_ * _UP)      # волосок идёт на ленту
    nh, well = tape_band.normal[0][r_][py, px], tape_band.normal[1][r_][py, px]
    oblique = np.abs(dx_ * nh + dy_ * well)
    iy_l, ix_l = tape_band.k_lente[0][r_][py, px] - (ya - ry0), tape_band.k_lente[1][r_][py, px] - (xa - rx0)
    est_l = (iy_l >= 0) & (iy_l < yb - ya) & (ix_l >= 0) & (ix_l < xb - xa)
    iy_l, ix_l = np.clip(iy_l, 0, yb - ya - 1), np.clip(ix_l, 0, xb - xa - 1)
    telo_l = np.where(est_l, fresh[iy_l, ix_l], 0.0)                 # краска хода на ленте у этого места
    body = np.maximum(fresh[py, px], telo_l)
    thick = np.clip((body - _ROLLER[3]) / _ROLLER[4], 0.0, 1.0) * (1.0 - float(thinner or 0.0))
    bb = b[py, px]
    dh = np.zeros(len(X)); da = np.zeros(len(X))
    # обрыв: сошедший с ленты волосок касается холста за щелью
    flows = min(float(fluidity) / _SAG[2], 1.0)                  # текучая краска щель затягивает
    slit = (_LIFT_OFF[0] * mm * (tape_band.height_mm / 0.1) * np.clip(1.3 - pressure, 0.1, 1.0) / 0.7 * (1.0 - _LIFT_OFF[3] * thick)
            * (1.0 - _LIFT_OFF[3] * flows))
    s_o = np.where(came & ~leaves, np.clip(1.0 - bb / np.maximum(slit, 1e-6), 0.0, 1.0) * oblique, 0.0)
    dh -= fresh[py, px] * _LIFT_OFF[1] * s_o
    da -= svezhee_a[py, px] * _LIFT_OFF[2] * s_o
    # валик: идущая на ленту кисть сгребает краску о стенку к кромке
    r = max(_ROLLER[0] * mm, 1.0)
    s_v = np.where(leaves & ~came & (bb < r), 2.0 * (1.0 - bb / r) * oblique, 0.0)
    ridge = _ROLLER[1] * thick * np.clip(pressure, 0.0, 1.0) * telo_l * (_ROLLER[2] / r) * s_v
    dh += ridge
    da += (1.0 - a[py, px]) * np.clip(ridge / 0.15, 0.0, 1.0)
    if not (dh != 0.0).any():
        return
    c_ = np.array(with_.color[m0])
    if (ridge > 0).any():
        col = c_[iy_l, ix_l]
        w = (ridge / np.maximum(h[py, px] + ridge, 1e-9))[:, None]
        c_[py, px] = c_[py, px] * (1.0 - w) + col * w
        with_.color[m0] = c_.astype(np.float32)
    h[py, px] = np.maximum(h[py, px] + dh, h0[py, px])
    a[py, px] = np.clip(a[py, px] + da, a0[py, px], 1.0)
    with_.thickness[m0] = h.astype(np.float32)
    with_.coverage[m0] = a.astype(np.float32)


def _fields(with_):
    return [p_ for p_ in Layer._ALL if getattr(with_, p_) is not None]


def put(h_, tape_band):
    """Лента ложится: что было в её слоях в рамке — ей; под маской слои пусты."""
    y0, y1, x0, x1 = (tape_band.frame[0] - h_.y0, tape_band.frame[1] - h_.y0, tape_band.frame[2] - h_.x0, tape_band.frame[3] - h_.x0)
    where = (slice(y0, y1), slice(x0, x1))
    m_ = tape_band.m_()
    for name, with_ in h_._layers.items():
        if not tape_band.catches(name):
            continue
        tape_band.under[name] = {p_: np.array(getattr(with_, p_)[where]) for p_ in _fields(with_)}
        for p_ in _fields(with_):
            a = np.array(getattr(with_, p_)[where])
            empty = Layer._EMPTY.get(p_, 0.0)
            a[m_] = empty
            getattr(with_, p_)[where] = a


def _over(low_side, top, w):
    """Краска `верх` (поля слоя) долей w поверх `низ` — тот же слой: покрытие и цвет «поверх», тело в сумме."""
    a_v = top['coverage'] * w
    a_n = low_side['coverage']
    a = a_v + a_n * (1.0 - a_v)
    resp_ = {'coverage': a, 'thickness': low_side['thickness'] + top['thickness'] * w,
         'color': (top['color'] * a_v[..., None] + low_side['color'] * (a_n * (1.0 - a_v))[..., None]) / np.maximum(a, 1e-6)[..., None],
         'wetness': np.where(a_v > 0.0, np.maximum(low_side['wetness'], top['wetness']), low_side['wetness']),
         'grip': np.where(a_v > 0.0, np.minimum(low_side['grip'], top['grip']), low_side['grip'])}
    resp_['color'] = np.where((a > 0.0)[..., None], resp_['color'], low_side['color'])
    if 'skip' in low_side:
        resp_['skip'] = low_side['skip'] * (1.0 - a_v[..., None]) + top['skip'] * a_v[..., None]
    if 'runny' in low_side:
        resp_['runny'] = np.where(a_v > 0.0, np.maximum(low_side['runny'], top['runny']), low_side['runny'])
    return resp_


def remove(h_, tape_band):
    """Лента уходит: краска на ней — с ней; под ней — что было, бит в бит; у кромки — затёк и разрыв (`скотч.py`).
    Ответ — {'затёк': px площади под лентой с затёком, 'разрыв': px у кромки, где сырой пастоз ушёл с лентой}."""
    ry0, ry1, rx0, rx1 = tape_band.frame
    where = (slice(ry0 - h_.y0, ry1 - h_.y0), slice(rx0 - h_.x0, rx1 - h_.x0))
    m_ = tape_band.m_()
    mm = h_.px_on_mm or NATIVE
    # до снятия: что лежит на ленте и у кромки; расстояния и ближайшие пиксели через кромку
    d_outside, (iy_v, ix_v) = _edt(~m_, indices=True)          # снаружи — до ближайшего пикселя ленты
    d_under, (iy_n, ix_n) = _edt(m_, indices=True)            # под лентой — до ближайшего пикселя снаружи
    result = {'sag': 0, 'break': 0}
    sag = tape_band.sag[iy_n, ix_n]                         # глубина затёка у ближайшей точки кромки снаружи
    v_zateke = m_ & (sag > 0.0) & (d_under - 0.5 < sag)
    force_sag = np.where(v_zateke, np.clip(1.0 - (d_under - 0.5) / np.maximum(sag, 1e-6), 0.0, 1.0), 0.0)
    break_px = _BREAK[0] * mm
    nearby = ~m_ & (d_outside - 0.5 < break_px)
    affected_break = np.zeros(m_.shape, bool)
    affected_sag = np.zeros(m_.shape, bool)
    for name, with_ in h_._layers.items():
        if not tape_band.catches(name):
            continue
        fields = _fields(with_)
        now = {p_: np.array(getattr(with_, p_)[where]) for p_ in fields}
        was = tape_band.under.get(name)
        if was is None:                                     # слой заведён по ленте: под ней не было ничего
            was = {p_: np.full(now[p_].shape, Layer._EMPTY.get(p_, 0.0), np.float32) for p_ in fields}
        else:
            was = {p_: (was[p_] if p_ in was else np.full(now[p_].shape, Layer._EMPTY.get(p_, 0.0), np.float32)) for p_ in fields}
        h, h0 = now['thickness'], was['thickness']
        fresh = np.where(m_, h, np.maximum(h - h0, 0.0))     # что легло после ленты: снаружи — сверх прежнего, на ленте — всё
        svezhee_a = np.where(m_, now['coverage'], (now['coverage'] - was['coverage']).clip(0.0))
        wet_amount = fresh * now['wetness'] * (1.0 - np.clip(now['grip'], 0.0, 1.0))
        new_val = {p_: now[p_].copy() for p_ in fields}
        # разрыв: сырой мост через кромку — тоньше из двух сторон
        if nearby.any():
            bridge = np.minimum(wet_amount, wet_amount[iy_v, ix_v])
            deep = break_px * np.clip((bridge - _BREAK[1]) / _BREAK[2], 0.0, 1.0)
            f = np.where(nearby & (deep > 0.0), np.clip(1.0 - (d_outside - 0.5) / np.maximum(deep, 1e-6), 0.0, 1.0), 0.0)
            if f.any():
                ushlo = _BREAK[3] * f
                new_val['thickness'] = h - fresh * ushlo
                new_val['coverage'] = now['coverage'] - svezhee_a * _BREAK[4] * ushlo * ushlo
                affected_break |= f > 0.0
        # под лентой — что было; пиксель кромки — по доле ленты в нём (кромка — линия, не лесенка маски): его доля
        # вне ленты под маской несёт краску, что легла на ленту, поверх прежнего
        t = tape_band.share
        rim_under = m_ & (t < 1.0)
        if rim_under.any():
            lay = _over(was, now, 1.0)
            for p_ in fields:
                kp = rim_under[..., None] if new_val[p_].ndim == 3 else rim_under
                new_val[p_] = np.where(kp, lay[p_], new_val[p_])
        for p_ in fields:
            tt = t[..., None] if new_val[p_].ndim == 3 else t
            mixture = was[p_] * tt + new_val[p_] * (1.0 - tt)
            new_val[p_] = np.where(tt >= 1.0, was[p_], np.where(tt <= 0.0, new_val[p_], mixture))
        # затёк: свежая краска у кромки снаружи — под ленту, на долю по глубине
        if v_zateke.any():
            w = force_sag
            a_s = svezhee_a[iy_n, ix_n] * w
            h_s = fresh[iy_n, ix_n] * w
            exists = v_zateke & (h_s > 0.0) & (a_s > 0.0)
            if exists.any():
                a = new_val['coverage']
                a_new = a + a_s * (1.0 - a)
                c_s = now['color'][iy_n, ix_n]
                c_ = (new_val['color'] * (a * (1.0 - a_s))[..., None] + c_s * a_s[..., None]) / np.maximum(a_new, 1e-6)[..., None]
                new_val['color'] = np.where(exists[..., None], c_, new_val['color'])
                new_val['coverage'] = np.where(exists, a_new, a)
                new_val['thickness'] = np.where(exists, new_val['thickness'] + h_s, new_val['thickness'])
                new_val['wetness'] = np.where(exists, np.maximum(new_val['wetness'], now['wetness'][iy_n, ix_n]), new_val['wetness'])
                new_val['grip'] = np.where(exists, np.minimum(new_val['grip'], now['grip'][iy_n, ix_n]), new_val['grip'])
                if 'skip' in new_val:
                    p_s = now['skip'][iy_n, ix_n]
                    new_val['skip'] = np.where(exists[..., None], new_val['skip'] * (1.0 - a_s[..., None]) + p_s * a_s[..., None], new_val['skip'])
                if 'runny' in new_val:
                    new_val['runny'] = np.where(exists, np.maximum(new_val['runny'], now['runny'][iy_n, ix_n]), new_val['runny'])
                affected_sag |= exists
        for p_ in fields:
            getattr(with_, p_)[where] = new_val[p_].astype(np.float32)
    result['sag'] = int(affected_sag.sum())
    result['break'] = int(affected_break.sum())
    return result
