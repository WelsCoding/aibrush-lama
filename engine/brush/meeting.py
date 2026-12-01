"""v4, G-8: what the pass met — wet foreign paint under the brush and a soft brush onto dry in a new layer.

Read only: the canvas, the brush, the seeds and the journal stay as they are; the files of the physics are not touched.
`Lay` — what lay on the canvas before the pass: the kind `before_write` of `laying.lay_stroke` (in the rectangle of the
stroke, before the write into the layer). `parse` — after the pass, by the fields of the trace of the response of the
stroke: `r_.foreign` and `r_.grey` (`response.Response`), in words — in `print(r_)` and in the hints C19, C20.

Foreign (C19). The wet with which the pass mixes (of its own layer, with `mix_below` — also of the layers under it; what
has set — as far as its mobility allows, as in the physics of a stroke), under the brush: the mean tone, weighted by the
thickness of the wet. Said when all together: what was picked up against what was laid from `PICKED`, what lay far from
the named colour (`FAR_L` or `FAR_AB`), the tone of the trace departed from the named one towards what lay (`SHIFT_L` or
`SHIFT_AB`).

Grey (C20). A soft brush with covering paint without a thinner where its layer has no paint yet, and there is no wet
under the brush in any layer, with a distant tone of what lay: the tone of the trace has gone towards the named one by
less than `PATH` of the way from what lay (OKLab, a projection). Transparent and semi-opaque paint and a thinner — an
order for a gap: not judged.

The thresholds — from the bench (`tests/test_meeting_G8.py`, the numbers — the reference, "The response of a stroke").
"""
import math

import numpy as np

from . import eye
from .paint import from_linear

PICKED = 0.1         # what was taken off the wet against what was laid (C13 — the same bar)
FAR_L = 20.0         # what lay against the named one: L of the grey scale
FAR_AB = 0.05        # … or a, b OKLab (a length)
SHIFT_L = 8.0           # the tone of the trace from the named one towards what lay: L
SHIFT_AB = 0.02         # … or a, b OKLab
PATH = 0.5              # C20: the trace went towards the named one by less than this share of the way from what lay
WET = 1e-4             # the raw thickness from which paint counts as wet (`response.measure`)
EMPTY = 0.02            # C20: the coverage of its own layer under the brush below which there is no place in it yet
MIN_SHARE = 0.1         # the share of the place under the brush with wet below which the meeting is an edge, not a pass over wet
ALONG = 16384              # the tone of what lay — over no more than this many pixels (as `response.TONE_ALONG`)
NEUTRAL = 0.02         # the saturation below which a colour has no hue (h)


def _lab(lin):
    """Linear RGB (…, 3) -> (L of the grey scale, a, b of OKLab) averaged over the pixels, as `c.mean` does it."""
    lab = eye.oklab(np.clip(from_linear(np.asarray(lin, np.float64).reshape(-1, 3)) * 255.0, 0.0, 255.0))
    return np.stack([eye._L(lab[:, 0]), lab[:, 1], lab[:, 2]], 1)


def named(paints):
    """The named colour of a pass [(linear RGB, a share)] -> (L, a, b)."""
    weight = np.array([float(d_) for _, d_ in paints])
    return (_lab([c for c, _ in paints]) * (weight / max(float(weight.sum()), 1e-12))[:, None]).sum(0)


def _tone(L, a, b):
    C = math.hypot(a, b)
    rgb = eye.color(L, C, math.degrees(math.atan2(b, a)) % 360.0)
    return {'L': round(float(L), 2), 'C': round(C, 4), 'h': round(math.degrees(math.atan2(b, a)) % 360.0 if C >= 1e-6 else 0.0, 1),
            'rgb': rgb, 'hex': eye.hex_(rgb)}


def _Δh(from_, in_):
    """The turn of the hue from → to, °; None — one of the colours has no hue."""
    if math.hypot(from_[1], from_[2]) < NEUTRAL or math.hypot(in_[1], in_[2]) < NEUTRAL:
        return None
    d_ = math.degrees(math.atan2(in_[2], in_[1]) - math.atan2(from_[2], from_[1]))
    return round((d_ + 180.0) % 360.0 - 180.0, 1)


class Lay:
    """What lay in the rectangle of the stroke before the write. `further` — the former kind `before_write` (snapshots, tape): it is called after."""

    def __init__(self, h_, target, lower, soft, further=None):
        self.h_, self.target, self.lower, self.soft, self.further = h_, target, lower, soft, further
        self.p_ = self.wet_amount = self.color = self.own_part = self.until = None
        self.dry_state = False

    def __call__(self, p_):
        self._take(p_)
        if self.further is not None:
            self.further(p_)

    def _take(self, p_):
        from .laying import _GRIP
        h_ = self.h_
        x0, y0, x1, y1 = (int(v) for v in p_)
        where = (slice(y0 - h_.y0, y1 - h_.y0), slice(x0 - h_.x0, x1 - h_.x0))
        total = col = None
        for with_ in (self.target,) + tuple(self.lower):
            in_ = np.asarray(with_.wetness[where])
            if not in_.any():
                continue
            s_n = np.asarray(with_.thickness[where], np.float64) * in_ * (1.0 - _GRIP * np.clip(np.asarray(with_.grip[where]), 0.0, 1.0))
            if s_n.max() <= WET:
                continue
            c = np.asarray(with_.color[where], np.float64) * s_n[..., None]
            total, col = (s_n, c) if total is None else (total + s_n, col + c)
        self.p_ = (x0, y0, x1, y1)
        if total is not None:
            self.wet_amount, self.color = total, col / np.maximum(total, 1e-12)[..., None]
        if self.soft and self.wet_amount is None:
            self.own_part = np.array(self.target.coverage[where])
            self.dry_state = not any((np.asarray(with_.thickness[where]) * np.asarray(with_.wetness[where]) > WET).any()
                                for with_ in h_._layers.values() if with_ is not self.target)
            if self.dry_state and float(self.own_part.min()) < EMPTY:
                self.until = h_._color(where[0].start, where[0].stop, where[1].start, where[1].stop)


def _shares(mask, *fields):
    """The values of the fields at the pixels of the mask — no more than `ALONG` of them (every k-th)."""
    n_ = np.flatnonzero(mask)
    if len(n_) > ALONG:
        n_ = n_[::-(-len(n_) // ALONG)]
    return [a.reshape((-1,) + a.shape[mask.ndim:])[n_] for a in fields]


def parse(l_, resp_, fields, paints, opaque):
    """The response of the stroke `resp_`, the fields of its trace, what lay `l_`: `resp_.foreign`, `resp_.grey` (or None). `opaque` — the paint covers and is not thinned."""
    if l_.p_ is None or resp_.color is None or not paints:
        return
    under = fields['touch'] > 0.5
    h = math.radians(float(resp_.color['h']))
    trace = np.array([float(resp_.color['L']), float(resp_.color['C']) * math.cos(h), float(resp_.color['C']) * math.sin(h)])
    name = named(paints)
    spot = int(under.sum())
    if l_.wet_amount is not None:
        where = under & (l_.wet_amount > WET)
        n = int(where.sum())
        taken_count = float(resp_.wet_data['to_applied'])
        if n < MIN_SHARE * max(spot, 1) or taken_count < PICKED:
            return
        weight, c = _shares(where, l_.wet_amount, l_.color)
        lezh = (_lab(c) * weight[:, None]).sum(0) / float(weight.sum())
        d_, with_ = lezh - name, trace - name
        far = abs(d_[0]) >= FAR_L or math.hypot(d_[1], d_[2]) >= FAR_AB
        # the shift — only towards what lay: the tone of the strands and the gap of another layer do not come here
        k_L = with_[0] * math.copysign(1.0, d_[0]) >= SHIFT_L
        k_ab = (with_[1] * d_[1] + with_[2] * d_[2]) / max(math.hypot(d_[1], d_[2]), 1e-9) >= SHIFT_AB      # a projection onto the way to what lay
        if far and (k_L or k_ab):
            resp_.__dict__['foreign'] = {'picked': taken_count, 'lay': _tone(*lezh), 'named': _tone(*name), 'ΔL': round(float(with_[0]), 1),
                                   'Δh': _Δh(name, trace), 'Δab': round(math.hypot(with_[1], with_[2]), 3)}
        return
    if l_.until is not None and opaque and spot:
        where = under & (l_.own_part < EMPTY)
        if int(where.sum()) < 0.5 * spot:
            return
        c, = _shares(where, l_.until)
        lezh = _lab(c).mean(0)
        d_ = name - lezh
        if not (abs(d_[0]) >= FAR_L or math.hypot(d_[1], d_[2]) >= FAR_AB):
            return
        m_ = np.array([1.0 / 255.0, 1.0, 1.0])            # L of the grey scale — into the units of a, b
        path = float(((trace - lezh) * m_ * (d_ * m_)).sum() / ((d_ * m_) ** 2).sum())
        if path < PATH:
            resp_.__dict__['grey'] = {'closed': resp_.__dict__['closed'], 'path': round(path, 2), 'lay': _tone(*lezh), 'named': _tone(*name)}


def word_foreign(ch_, short=False):
    """The fact C19: in `print(r_)` — in full, in the hint — short (the line of a hint — up to ~220 characters)."""
    Δh = '' if ch_['Δh'] is None else f" / Δh {ch_['Δh']:+.0f}°"
    if short:
        if ch_['Δh'] is None or abs(ch_['Δh']) < 5.0:          # the hue did not turn — a shift of saturation
            Δh = ''
        return (f"a pass over wet foreign colour: picked up {ch_['picked']:.2f}, the tone shifted by ΔL {ch_['ΔL']:+.0f}"
                f"{Δh or ' / Δa, b ' + format(ch_['Δab'], '.3f')} (what lay L {ch_['lay']['L']:.0f}, the named one L {ch_['named']['L']:.0f})")
    return (f"a pass over wet foreign colour: picked up {ch_['picked']:.2f} against what was laid, the tone shifted by ΔL {ch_['ΔL']:+.0f}{Δh}, "
            f"Δa, b {ch_['Δab']:.3f} (what lay L {ch_['lay']['L']:.0f} {ch_['lay']['hex']}, the named one L {ch_['named']['L']:.0f} {ch_['named']['hex']})")


def word_grey(with_, L):
    """The fact C20 — both in `print(r_)` and in the hint. L — the tone of the trace."""
    return (f"a soft brush onto dry in a new layer — grey: closed {with_['closed']:.2f}, the tone of the trace L {L:.0f} — {100 * with_['path']:.0f} % of the way "
            f"from what lay (L {with_['lay']['L']:.0f}) to the named one (L {with_['named']['L']:.0f})")
