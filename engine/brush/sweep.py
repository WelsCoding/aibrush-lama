"""v4, 3d (B-8): a sweep — a batch of strokes with one (or several at once) parameter over several values; a sheet of the
variants side by side and the measures of each; the canvas is not touched.

`c.sweep(strokes, load=[0.006, 0.012, 0.025])` — on top of `c.variants` (2g): each value — a variant of its own in its
own process, on the canvas as it was at the call; the strokes of a variant — the same strokes with the parameter replaced
by this value. A stroke — a dict of the arguments of `c.stroke` (`{'points': …, 'color': …, 'brush': …, 'layer': …,
…}`) or a tuple `(points, color, brush)` / `(points, color, brush, {arguments})`. A parameter — an argument of `c.stroke`
(load, touch, supply, color, brush, layer…) or a field of the brush (width, dryness, border…: then the stroke goes with a
copy of its brush with this field). Several parameters — lists of the same length, the variant k takes the k-th value of
each.

The seeds of the strokes are the same for all the variants (from the seed of the sheet, of the stage, of the subject and
of the points) — the variants differ only by the parameter. The chosen one goes into the canvas and the journal with
`c.take(s[k])`, as if its strokes had been written directly.

The measures of a variant (on its piece, the tone without the light of the relief, as in the measures of "Eyes"):
'average' — `c.mean` of the region; 'trace' — where L changed from 0.5: 'share' of the region, 'dL' (the mean change),
'dL p5', 'dL p95', 'L' (the tone there); 'gap' — `c.gap_map` of the region through the lower layer of the strokes: 'gap',
'share', 'holes'; 'stroke_list' — the responses of the strokes (L, body, closed, tufts; empty — None); with `target` —
'difference' (`c.difference`: the mean, σ, dab); with `measure_kind` — 'own_part' (what `measure_kind(piece, region)`
returned); 'sameness' — the score of the mirror of the strokes of the variant.
"""
import copy
import warnings
from dataclasses import fields

import numpy as np

from .eye import oklab, hex_, _L, _to_8, _sheet as sheet_panels, _scale, _ch_
from .tool import Brush
from .paint import from_linear

_ARGUMENTS = ('points', 'color', 'brush', 'layer', 'seed', 'opacity', 'layout', 'load', 'mix_below', 'touch',
           'bands', 'along_ridges', 'even_const', 'supply', 'polyline', 'load_along', 'fibres', 'pressure_hand', 'stage', 'subject',
           'intention', 'thinner')
_FIELDS_BRUSHES = tuple(f.name for f in fields(Brush))
CHANGED = 0.5          # the trace of a variant — where L changed by at least this much


class Sweep:
    """The answer of `c.sweep`: `.variants` — a variant of 2g (`s[k]` — the same; `c.take(s[k])` puts it into the canvas and
    the journal), `.values` — the dict of the parameters of each, `.measures` — the dict of the measures of each (a
    module), `.region`, `.sheet` — uint8 "before | variant 0 | variant 1 …" three in a row with the caption of the value
    and of the main measures (`path` — a PNG); `print(s)` — a table."""
    __slots__ = ('variants', 'values', 'measures', 'region', 'sheet')

    def __getitem__(self, k):
        return self.variants[k]

    def __len__(self):
        return len(self.variants)

    def __iter__(self):
        return iter(self.variants)

    def __str__(self):
        journal_rows = [f'sweep {self.region}: {len(self)} var.']
        for k, (z_, m_) in enumerate(zip(self.values, self.measures)):
            with_, pr = m_['trace'], m_['gap_map']
            t_ = (f'{k}: {_values(z_)} · L {m_["mean"]["L"]:.1f} · trace {with_["share"]:.3f} dL {with_["dL"]:+.1f} '
                 f'(p5 {with_["dL p5"]:+.1f}, p95 {with_["dL p95"]:+.1f}) · gap {pr["gap_map"]:.3f}, holes {pr["hole_count"]}')
            if 'difference' in m_:
                t_ += f' · to the target dL {m_["difference"]["mean"]:+.1f} σ {m_["difference"]["sigma"]:.1f}'
            journal_rows.append(t_)
        return '\n'.join(journal_rows)

    __repr__ = __str__


def _values(z_):
    def one(v):
        if isinstance(v, Brush):
            return f'{v.name} {v.width:g}'
        if hasattr(v, 'kind'):                           # a paint
            return f'{v.kind} {hex_(tuple(int(round(c)) for c in v))}'
        if isinstance(v, float):
            return f'{v:g}'
        if isinstance(v, tuple) and len(v) == 3 and all(isinstance(c, (int, float)) for c in v):
            return hex_(tuple(int(round(c)) for c in v))
        return str(v)
    return ', '.join(f'{k_}={one(v)}' for k_, v in z_.items())


def _stroke(m_, j):
    """A stroke of the batch -> a dict of the arguments of `c.stroke`."""
    if isinstance(m_, dict):
        d_ = dict(m_)
    elif isinstance(m_, (tuple, list)) and len(m_) in (3, 4) and (len(m_) == 3 or isinstance(m_[3], dict)):
        d_ = {'points': m_[0], 'color': m_[1], 'brush': m_[2], **(m_[3] if len(m_) == 4 else {})}
    else:
        raise TypeError(f'sweep: stroke {j} — a dict of the arguments of c.stroke or (points, color, brush[, {{arguments}}])')
    foreign = [k_ for k_ in d_ if k_ not in _ARGUMENTS]
    if foreign:
        raise TypeError(f'sweep: stroke {j}: the arguments {foreign} are not of c.stroke (there are: {", ".join(_ARGUMENTS)})')
    if 'points' not in d_ or d_.get('brush') is None:
        raise TypeError(f'sweep: stroke {j}: the points and the brush are needed')
    return d_


def _with_value(d_, parameter):
    d_ = dict(d_)
    for name, v in parameter.items():
        if name in _ARGUMENTS:
            d_[name] = v
        else:                                            # a field of the brush: the stroke goes with a copy of its brush with this field
            k_ = copy.copy(d_['brush'])
            setattr(k_, name, v)
            d_['brush'] = k_
    return d_


def _L_regions(at_, region):
    return _L(oklab(np.clip(from_linear(at_.picture(light=False, region=region)) * 255.0, 0.0, 255.0))[..., 0])


def sweep(h_, strokes, region=None, target=None, path=None, scale=1, cores=None, measure_kind=None, **parameter):
    """B-8: in detail — the module."""
    from .gap import gap_map
    if not parameter:
        raise TypeError('sweep: a parameter — an argument of c.stroke or a field of the brush as a list of values: sweep(strokes, load=[0.01, 0.02])')
    for name, zn in parameter.items():
        if name not in _ARGUMENTS and name not in _FIELDS_BRUSHES:
            from .tool import hint
            raise TypeError(f'sweep: {name!r} — neither an argument of c.stroke nor a field of the brush ({hint(name, _ARGUMENTS + _FIELDS_BRUSHES)})')
        if name in ('points',):
            raise TypeError('sweep: the points are not swept — other places are laid by `c.variants` with a piece')
        if isinstance(zn, (str, bytes)) or not hasattr(zn, '__len__') or len(zn) < 1:
            raise TypeError(f'sweep: {name} — a list of values, for example {name}=[a, b, c]')
    lengths = {len(v) for v in parameter.values()}
    if len(lengths) > 1:
        raise ValueError(f'sweep: the lists of the parameters have different lengths {[(k_, len(v)) for k_, v in parameter.items()]} — '
                         'the variant k takes the k-th value of each')
    n = lengths.pop()
    pack = [_stroke(m_, j) for j, m_ in enumerate(strokes)]
    if not pack:
        raise ValueError('sweep: there are no strokes')
    values = [{name: zn[k] for name, zn in parameter.items()} for k in range(n)]
    sets = [[_with_value(d_, z_) for d_ in pack] for z_ in values]
    if region is None:                                  # the frame of all the strokes of all the values: the place they read and write
        frames = []
        hand = h_.__dict__.get('_hand')                   # Rm: a hand switched on leads the pass away from the intention — the frame with its margin
        for pick in sets:
            for d_ in pick:
                how = {k_: v for k_, v in d_.items() if k_ not in ('points', 'brush', 'seed', 'touch', 'color', 'stage', 'subject', 'intention')}
                r_ = h_.rectangle_stroke(d_['points'], d_['brush'], seed=d_.get('seed'), touch=d_.get('touch'),
                                          color=d_.get('color'), **how)
                if r_ is not None:
                    z_ = 0 if hand is None else hand.supply(h_, d_['brush'])
                    frames.append((max(r_[0] - z_, h_.x0), max(r_[1] - z_, h_.y0), min(r_[2] + z_, h_.x0 + h_.width),
                                  min(r_[3] + z_, h_.y0 + h_.height)) if z_ else r_)
        if not frames:
            raise ValueError('sweep: not one stroke will touch the canvas (all are outside the canvas)')
        region = (min(r_[0] for r_ in frames), min(r_[1] for r_ in frames), max(r_[2] for r_ in frames), max(r_[3] for r_ in frames))
    layers = list(h_.layers)
    layer_strokes = None
    for d_ in pack:                                      # the lower layer of the strokes: through it — the gap
        with_ = d_.get('layer', 'base')
        if layer_strokes is None or (with_ in layers and (layer_strokes not in layers or layers.index(with_) < layers.index(layer_strokes))):
            layer_strokes = with_

    def piece(at_, k):
        obl = (max(region[0], at_.x0), max(region[1], at_.y0), min(region[2], at_.x0 + at_.width), min(region[3], at_.y0 + at_.height))
        until = _L_regions(at_, obl)
        responses = []
        for d_ in sets[k]:
            resp_ = at_.stroke(**d_)
            if not resp_ or not hasattr(resp_, 'body'):          # an empty stroke or a canvas without a measure (`measure=False`)
                responses.append(None)
            else:
                responses.append({'L': None if resp_.color is None else resp_.color['L'], 'body': resp_.body, 'closed': resp_.closed,
                               'tufts': resp_.tufts})
        at_.compute()
        after = _L_regions(at_, obl)
        d = after - until
        trace = np.abs(d) >= CHANGED
        if trace.any():
            ds = d[trace]
            with_ = {'share': round(float(trace.mean()), 4), 'dL': round(float(ds.mean()), 2),
                 'dL p5': round(float(np.percentile(ds, 5)), 2), 'dL p95': round(float(np.percentile(ds, 95)), 2),
                 'L': round(float(after[trace].mean()), 2)}
        else:
            with_ = {'share': 0.0, 'dL': 0.0, 'dL p5': 0.0, 'dL p95': 0.0, 'L': None}
        pr = gap_map(at_, obl, layer=layer_strokes if layer_strokes in at_.layers else None, area=4, hole_count=None)
        inside = [d_ for d_ in pr.holes if not d_['at_edge']]   # a hole at the edge of the region — more often a place past the strokes, not a hole
        measure = {'mean': at_.mean(obl), 'trace': with_,
                 'gap_map': {'gap_map': round(float(pr.map_[trace].mean()), 4) if trace.any() else 1.0,
                             'share': round(float((pr.map_[trace] >= pr['threshold']).mean()), 4) if trace.any() else 1.0,
                             'hole_count': len(inside), 'visible': pr['visible'],
                             'holes': [(d_['center'], d_['area']) for d_ in inside[:5]]},
                 'strokes': responses}
        if target is not None:
            r_ = at_.difference(target, obl).summary
            measure['difference'] = {'mean': r_['mean'], 'sigma': r_['sigma'], 'dab': r_['dab']}
        if measure_kind is not None:
            measure['own_part'] = measure_kind(at_, obl)
        return measure

    with warnings.catch_warnings(record=True) as words:
        warnings.simplefilter('always')
        vv = h_.variants(piece, n, region, cores)
    for w in words:                                      # "identical pictures" the variants say about a piece — here comes a word of its own
        if not str(w.message).startswith('variants: identical pictures'):
            warnings.warn(w.message, stacklevel=2)
    identical = {}
    for in_ in vv:
        identical.setdefault(in_.picture.tobytes(), []).append(in_.number)
    pairs = [[_values(values[i]) for i in g_] for g_ in identical.values() if len(g_) > 1]
    if pairs:
        warnings.warn(f'sweep: the values {pairs} gave one picture — {", ".join(parameter)} changes nothing here',
                      stacklevel=2)
    p_ = Sweep()
    p_.variants, p_.values, p_.region = vv, values, vv[0].region
    p_.measures = []
    for in_ in vv:
        z_ = dict(in_.response)
        z_['sameness'] = round(float(in_.sameness.score), 3)
        p_.measures.append(z_)
    from .eye import view
    panels = [view(h_, p_.region, scale=scale)]
    signatures = ['before']
    for in_, z_, m_ in zip(vv, values, p_.measures):
        panels.append(_scale(_to_8(np.clip(from_linear(in_.picture) * 255.0, 0.0, 255.0)), scale))
        with_ = m_['trace']
        signatures.append(f'{in_.number}: {_values(z_)} · dL {_ch_(with_["dL"])} · gap {_ch_(m_["gap_map"]["gap_map"], 3)}')
    p_.sheet = sheet_panels(panels, signatures, path)
    return p_
