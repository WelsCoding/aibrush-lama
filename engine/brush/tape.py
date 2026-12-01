"""H-3: a tape stencil — masking tape on the canvas (`Canvas.tape`, `Canvas.remove_tape`).

The tape lies on the canvas where the mask is true. The paint of passes over it lands on the tape: under the tape the layers
of the canvas (all or one — `layer`) are empty for that time, and what was in them the tape keeps to itself. The edge of the
tape — a step of its height: the brush sees it as the same relief as the grain of the ground (`grain.over_grain`), — the
hair comes off the tape not as a break, at the edge over the canvas it does not reach the bottom while the pressure is weak;
a rich full brush covers here too.

Taking it off: under the tape — what was before it, bit for bit; the paint on the tape goes away with it. The physics at the
edge:
- sag — runny paint (thinner, `medium`) that lay right at the edge seeps under the tape by fractions of a mm, the deeper the
  more the pressure; a rich and dry one does not seep. Every pass writes the depth to the tape at its own edge
  (`Band.sag` for the tape);
- break — a wet impasto that lay across the edge as one film tears when the tape is taken off: at the edge part of its body
  goes away with the tape, to the depth by the thickness of the bridge; a dry one (`dry`) and a set one are cut evenly.

There is neither a shape noise nor a random scatter here: the unevenness of the edge — from the grooves and the thickness of
the paint itself."""
import base64
import zlib

import numpy as np

from .canvas import MM_ON_H, Layer
from .mm import NATIVE

HEIGHT_MM = 0.1        # the thickness of masking tape by default, mm (0.25 h)
_SAG = (0.2, 0.5, 0.5, 0.08)   # sag: up to so many mm under the tape; the share of the pressure (0.5 + 0.5·pressure); the runniness (thinner, medium) at which the sag is full; so many h of fresh paint at the edge — the sag is full
_BREAK = (0.25, 0.30, 0.50, 0.7, 0.5)   # break: up to so many mm from the edge; a bridge thinner than so many h does not tear; so many h beyond — the break is complete; so much fresh body goes away with the tape right at the edge; the coverage falls by so much where the body has gone entirely
_LIFT_OFF = (0.15, 0.7, 0.35, 0.6)   # a hair coming off the tape touches the canvas not at once: at so many mm beyond the edge at a pressure of 0.6 and a tape of 0.1 mm (with pressure — shorter, as 1.3 − pressure); so much of the body and so much of the coverage of the pass is missing right at the edge; rich paint hangs on the tips and holds the bridge, runny one closes the slit — shorter by this share
_ROLLER = (0.2, 0.35, 2.0, 0.15, 0.45)   # a brush going onto the tape scrapes the paint of its tips against its wall: a roller so many mm wide at the edge on the canvas; so much of the paint that would have lain on the tape in the first px (there are so many of them) beyond the edge is scraped up with rich paint and a pressure of 1; the richness — the body of fresh paint beyond so many h, a full one — by so much more
_FIELD = 6              # px around the tape that it keeps to itself (the wet break and the check)
_RING = 2.0          # px outside at the edge: the paint that lay here seeps under the tape
_UP = 3.0           # px: where the hair came from — so far back along the course (whether it was on the tape)
_SMOOTH = 1.0        # σ px: the edge of the tape is a line, not a staircase of mask pixels (the share of the tape in a pixel of the edge)


def _edt(mask, indices=False):
    from scipy import ndimage
    return ndimage.distance_transform_edt(mask, return_indices=indices)


def mask_to_row(mask):
    """bool H×W -> a line of the journal: zlib(packbits) in base64."""
    return base64.b64encode(zlib.compress(np.packbits(np.asarray(mask, bool), axis=None).tobytes(), 9)).decode('ascii')


def mask_from_lines(line, shape):
    in_, sh_ = (int(v) for v in shape)
    bits = np.frombuffer(zlib.decompress(base64.b64decode(line)), np.uint8)
    return np.unpackbits(bits, count=in_ * sh_).astype(bool).reshape(in_, sh_)


def to_size(mask, height, width):
    """A mask of the journal at another scale (a `--scale` replay) — by the nearest pixel."""
    if mask.shape == (height, width):
        return mask
    iy = np.minimum((np.arange(height) + 0.5) * mask.shape[0] / height, mask.shape[0] - 1).astype(np.intp)
    ix = np.minimum((np.arange(width) + 0.5) * mask.shape[1] / width, mask.shape[1] - 1).astype(np.intp)
    return mask[iy][:, ix]


class Band:
    """One band: the name, the mask (bool, the whole canvas), the layer (None — all the layers), the height (h), the frame of
    the field (y0, y1, x0, x1 of the canvas), what was in the layers in the frame before the tape (`under`), the sag along
    the edge (px, in the frame)."""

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
        self.k_lente = (iy.astype(np.int32), ix.astype(np.int32))      # outside — the nearest pixel of the tape
        from scipy import ndimage
        b = np.where(m_, -(d_under - 0.5), d_outside - 0.5).astype(np.float32)   # px from the edge: outside +, under the tape −
        self.ot_kromki = b
        bs = ndimage.gaussian_filter(b, _SMOOTH, mode='nearest')
        gy, gx = np.gradient(bs)
        n_ = np.maximum(np.hypot(gx, gy), 1e-6)
        self.normal = ((-gx / n_).astype(np.float32), (-gy / n_).astype(np.float32))   # towards the tape
        # the share of the tape in a pixel of the edge — by the smoothed line, only in the pixels of the mask: the paint beyond
        # the edge — the whole of it, and a pixel of the tape on the staircase of the mask — the part of it outside the tape
        # carries the paint (the edge is a line, not a staircase)
        self.share = np.where(m_, np.clip(0.5 - bs, 0.0, 1.0), 0.0).astype(np.float32)
        self.sag = np.zeros(m_.shape, np.float32)
        self.under = {}          # the name of a layer -> {field: the array of the frame}; a layer that was not there is not

    def __repr__(self):
        return (f'band "{self.name}": {int(self.mask.sum())} px, {self.height_mm:g} mm high, '
                + ('all layers' if self.layer is None else f'layer "{self.layer}"'))

    def catches(self, layer):
        return self.layer is None or layer == self.layer

    def m_(self):
        y0, y1, x0, x1 = self.frame
        return self.mask[y0:y1, x0:x1]

    def relief(self, x0, y0, x1, y1):
        """The height of the tape (h) in a rectangle of the canvas (it may go beyond the edge)."""
        t = np.zeros((y1 - y0, x1 - x0), np.float32)
        in_, sh_ = self.mask.shape
        xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x1, sh_), min(y1, in_)
        if xb > xa and yb > ya:
            t[ya - y0:yb - y0, xa - x0:xb - x0] = self.mask[ya:yb, xa:xb] * np.float32(self.height)
        return t

    def flowed(self, rectangle, until, after, fluidity, pressure, px_on_mm):
        """After a pass: the fresh paint (after − before, h) in a rectangle of the canvas (y0, y1, x0, x1) at the edge outside
        seeps under the tape — the depth (px) into the ring of the edge."""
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


def at_tape_edge(tape_band, with_, straight, to_h, to_a, points, px_on_mm, thinner, fluidity=0.0, angle=(0, 0)):
    """After a pass into the layer `with_`, at the edge of the tape on the canvas: a break — a hair that came off the tape
    touches the canvas not at once (the slit is shorter with pressure and with rich paint); a roller — a brush going onto
    the tape scrapes the paint of its tips against its wall to the edge (more with pressure and richness). Where the hair
    came from and where it went — by the course of the brush at this place."""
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
    oy, ox = angle                                                     # the angle of the arrays of the layer on the canvas (the piece)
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
    # the nearest point of the pass — its direction and pressure here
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
    came = on_band(X - dx_ * _UP, Y - dy_ * _UP)      # the hair came from the tape
    leaves = on_band(X + dx_ * _UP, Y + dy_ * _UP)      # the hair goes onto the tape
    nh, well = tape_band.normal[0][r_][py, px], tape_band.normal[1][r_][py, px]
    oblique = np.abs(dx_ * nh + dy_ * well)
    iy_l, ix_l = tape_band.k_lente[0][r_][py, px] - (ya - ry0), tape_band.k_lente[1][r_][py, px] - (xa - rx0)
    est_l = (iy_l >= 0) & (iy_l < yb - ya) & (ix_l >= 0) & (ix_l < xb - xa)
    iy_l, ix_l = np.clip(iy_l, 0, yb - ya - 1), np.clip(ix_l, 0, xb - xa - 1)
    telo_l = np.where(est_l, fresh[iy_l, ix_l], 0.0)                 # the paint of the pass on the tape at this place
    body = np.maximum(fresh[py, px], telo_l)
    thick = np.clip((body - _ROLLER[3]) / _ROLLER[4], 0.0, 1.0) * (1.0 - float(thinner or 0.0))
    bb = b[py, px]
    dh = np.zeros(len(X)); da = np.zeros(len(X))
    # a break: a hair that came off the tape touches the canvas beyond the slit
    flows = min(float(fluidity) / _SAG[2], 1.0)                  # runny paint closes the slit
    slit = (_LIFT_OFF[0] * mm * (tape_band.height_mm / 0.1) * np.clip(1.3 - pressure, 0.1, 1.0) / 0.7 * (1.0 - _LIFT_OFF[3] * thick)
            * (1.0 - _LIFT_OFF[3] * flows))
    s_o = np.where(came & ~leaves, np.clip(1.0 - bb / np.maximum(slit, 1e-6), 0.0, 1.0) * oblique, 0.0)
    dh -= fresh[py, px] * _LIFT_OFF[1] * s_o
    da -= svezhee_a[py, px] * _LIFT_OFF[2] * s_o
    # a roller: a brush going onto the tape scrapes the paint against its wall to the edge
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
    """The tape goes on: what was in its layers in the frame — goes to it; under the mask the layers are empty."""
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
    """Paint `top` (the fields of a layer) by the share w over `low_side` — the same layer: the coverage and the colour "over",
    the body in sum."""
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
    """The tape goes away: the paint on it — with it; under it — what was, bit for bit; at the edge — the sag and the break
    (`tape.py`). The answer — {'sag': the px of area under the tape with a sag, 'break': the px at the edge where the wet
    impasto went away with the tape}."""
    ry0, ry1, rx0, rx1 = tape_band.frame
    where = (slice(ry0 - h_.y0, ry1 - h_.y0), slice(rx0 - h_.x0, rx1 - h_.x0))
    m_ = tape_band.m_()
    mm = h_.px_on_mm or NATIVE
    # before taking it off: what lies on the tape and at the edge; the distances and the nearest pixels across the edge
    d_outside, (iy_v, ix_v) = _edt(~m_, indices=True)          # outside — to the nearest pixel of the tape
    d_under, (iy_n, ix_n) = _edt(m_, indices=True)            # under the tape — to the nearest pixel outside
    result = {'sag': 0, 'break': 0}
    sag = tape_band.sag[iy_n, ix_n]                         # the depth of the sag at the nearest point of the edge outside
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
        if was is None:                                     # the layer was set up after the tape: there was nothing under it
            was = {p_: np.full(now[p_].shape, Layer._EMPTY.get(p_, 0.0), np.float32) for p_ in fields}
        else:
            was = {p_: (was[p_] if p_ in was else np.full(now[p_].shape, Layer._EMPTY.get(p_, 0.0), np.float32)) for p_ in fields}
        h, h0 = now['thickness'], was['thickness']
        fresh = np.where(m_, h, np.maximum(h - h0, 0.0))     # what lay after the tape: outside — beyond the former, on the tape — everything
        svezhee_a = np.where(m_, now['coverage'], (now['coverage'] - was['coverage']).clip(0.0))
        wet_amount = fresh * now['wetness'] * (1.0 - np.clip(now['grip'], 0.0, 1.0))
        new_val = {p_: now[p_].copy() for p_ in fields}
        # a break: a wet bridge across the edge — the thinner of the two sides
        if nearby.any():
            bridge = np.minimum(wet_amount, wet_amount[iy_v, ix_v])
            deep = break_px * np.clip((bridge - _BREAK[1]) / _BREAK[2], 0.0, 1.0)
            f = np.where(nearby & (deep > 0.0), np.clip(1.0 - (d_outside - 0.5) / np.maximum(deep, 1e-6), 0.0, 1.0), 0.0)
            if f.any():
                ushlo = _BREAK[3] * f
                new_val['thickness'] = h - fresh * ushlo
                new_val['coverage'] = now['coverage'] - svezhee_a * _BREAK[4] * ushlo * ushlo
                affected_break |= f > 0.0
        # under the tape — what was; a pixel of the edge — by the share of the tape in it (the edge is a line, not a staircase
        # of the mask): its share outside the tape under the mask carries the paint that lay on the tape over the former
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
        # sag: the fresh paint at the edge outside — under the tape, by the share over the depth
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
