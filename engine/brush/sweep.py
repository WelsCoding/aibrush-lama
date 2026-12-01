"""v4, 3д (Б-8): перебор — пачка мазков с одним (или несколькими разом) параметром на нескольких значениях; лист
вариантов рядом и замеры каждого; холст не тронут.

`х.перебор(мазки, нагрузка=[0.006, 0.012, 0.025])` — поверх `х.варианты` (2г): каждое значение — свой вариант в
своём процессе, на холсте, каким он был при вызове; мазки варианта — те же мазки, у которых параметр заменён этим
значением. Мазок — словарь доводов `х.мазок` (`{'points': …, 'color': …, 'brush': …, 'layer': …, …}`) или кортеж
`(точки, цвет, кисть)` / `(точки, цвет, кисть, {доводы})`. Параметр — довод `х.мазок` (нагрузка, касание, запас,
цвет, кисть, слой…) или поле кисти (ширина, сухость, кайма…: тогда мазок идёт копией своей кисти с этим полем).
Несколько параметров — списки одной длины, вариант k берёт k-е значение каждого.

Сиды мазков у всех вариантов одни (из сида листа, этапа, объекта и точек) — варианты различаются только параметром.
Выбранный ложится в холст и журнал `х.взять(п[k])`, как если бы его мазки писались прямо.

Замеры варианта (на его участке, тон без света рельефа, как у мерок «Глаз»): 'average' — `х.средний` области;
'trace' — где L изменилось от 0,5: 'share' области, 'dL' (среднее изменения), 'dL p5', 'dL p95', 'L' (тон там);
'gap' — `х.просвет` области сквозь нижний слой мазков: 'gap', 'share', 'holes'; 'stroke_list' — ответы мазков
(L, тело, закрыто, просветы; пустой — None); с `цель` — 'difference' (`х.разность`: среднее, σ, dab); с `мера` — 'own_'
(что вернула `мера(участок, область)`); 'sameness' — оценка зеркала мазков варианта.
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
CHANGED = 0.5          # след варианта — где L изменилось хотя бы на столько


class Sweep:
    """Ответ `х.перебор`: `.варианты` — `Вариант` 2г (`п[k]` — то же; `х.взять(п[k])` кладёт его в холст и журнал),
    `.значения` — словарь параметров каждого, `.замеры` — словарь замеров каждого (модуль), `.область`, `.лист` —
    uint8 «до | вариант 0 | вариант 1 …» по три в ряд с подписью значения и главных замеров (`путь` — PNG);
    `print(п)` — таблица."""
    __slots__ = ('variants', 'values', 'measures', 'region', 'sheet')

    def __getitem__(self, k):
        return self.variants[k]

    def __len__(self):
        return len(self.variants)

    def __iter__(self):
        return iter(self.variants)

    def __str__(self):
        journal_rows = [f'перебор {self.region}: {len(self)} вар.']
        for k, (z_, m_) in enumerate(zip(self.values, self.measures)):
            with_, pr = m_['trace'], m_['gap_map']
            t_ = (f'{k}: {_values(z_)} · L {m_["mean"]["L"]:.1f} · след {with_["share"]:.3f} dL {with_["dL"]:+.1f} '
                 f'(p5 {with_["dL p5"]:+.1f}, p95 {with_["dL p95"]:+.1f}) · просвет {pr["gap_map"]:.3f}, дыр {pr["hole_count"]}')
            if 'difference' in m_:
                t_ += f' · к цели dL {m_["difference"]["mean"]:+.1f} σ {m_["difference"]["sigma"]:.1f}'
            journal_rows.append(t_)
        return '\n'.join(journal_rows)

    __repr__ = __str__


def _values(z_):
    def one(v):
        if isinstance(v, Brush):
            return f'{v.name} {v.width:g}'
        if hasattr(v, 'kind'):                           # Краска
            return f'{v.kind} {hex_(tuple(int(round(c)) for c in v))}'
        if isinstance(v, float):
            return f'{v:g}'
        if isinstance(v, tuple) and len(v) == 3 and all(isinstance(c, (int, float)) for c in v):
            return hex_(tuple(int(round(c)) for c in v))
        return str(v)
    return ', '.join(f'{k_}={one(v)}' for k_, v in z_.items())


def _stroke(m_, j):
    """Мазок пачки -> словарь доводов `х.мазок`."""
    if isinstance(m_, dict):
        d_ = dict(m_)
    elif isinstance(m_, (tuple, list)) and len(m_) in (3, 4) and (len(m_) == 3 or isinstance(m_[3], dict)):
        d_ = {'points': m_[0], 'color': m_[1], 'brush': m_[2], **(m_[3] if len(m_) == 4 else {})}
    else:
        raise TypeError(f'перебор: мазок {j} — словарь доводов х.мазок или (точки, цвет, кисть[, {{доводы}}])')
    foreign = [k_ for k_ in d_ if k_ not in _ARGUMENTS]
    if foreign:
        raise TypeError(f'перебор: мазок {j}: доводов {foreign} у х.мазок нет (есть: {", ".join(_ARGUMENTS)})')
    if 'points' not in d_ or d_.get('brush') is None:
        raise TypeError(f'перебор: мазок {j}: нужны точки и кисть')
    return d_


def _s_znacheniem(d_, parameter):
    d_ = dict(d_)
    for name, v in parameter.items():
        if name in _ARGUMENTS:
            d_[name] = v
        else:                                            # поле кисти: мазок идёт копией своей кисти с этим полем
            k_ = copy.copy(d_['brush'])
            setattr(k_, name, v)
            d_['brush'] = k_
    return d_


def _L_regions(at_, region):
    return _L(oklab(np.clip(from_linear(at_.picture(light=False, region=region)) * 255.0, 0.0, 255.0))[..., 0])


def sweep(h_, strokes, region=None, target=None, path=None, scale=1, cores=None, measure_kind=None, **parameter):
    """Б-8: подробно — модуль."""
    from .gap_map import gap_map
    if not parameter:
        raise TypeError('перебор: параметр — довод х.мазок или поле кисти списком значений: перебор(мазки, нагрузка=[0.01, 0.02])')
    for name, zn in parameter.items():
        if name not in _ARGUMENTS and name not in _FIELDS_BRUSHES:
            from .tool import hint
            raise TypeError(f'перебор: {name!r} — не довод х.мазок и не поле кисти ({hint(name, _ARGUMENTS + _FIELDS_BRUSHES)})')
        if name in ('points',):
            raise TypeError('перебор: точки не перебираются — другие места кладёт `х.варианты` с куском')
        if isinstance(zn, (str, bytes)) or not hasattr(zn, '__len__') or len(zn) < 1:
            raise TypeError(f'перебор: {name} — список значений, например {name}=[a, b, c]')
    lengths = {len(v) for v in parameter.values()}
    if len(lengths) > 1:
        raise ValueError(f'перебор: списки параметров разной длины {[(k_, len(v)) for k_, v in parameter.items()]} — '
                         'вариант k берёт k-е значение каждого')
    n = lengths.pop()
    pack = [_stroke(m_, j) for j, m_ in enumerate(strokes)]
    if not pack:
        raise ValueError('перебор: мазков нет')
    values = [{name: zn[k] for name, zn in parameter.items()} for k in range(n)]
    sets = [[_s_znacheniem(d_, z_) for d_ in pack] for z_ in values]
    if region is None:                                  # рамка всех мазков всех значений: место, что они читают и пишут
        frames = []
        hand = h_.__dict__.get('_hand')                   # Рм: включённая рука уводит ход от намерения — рамка с её запасом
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
            raise ValueError('перебор: ни один мазок холста не тронет (все вне холста)')
        region = (min(r_[0] for r_ in frames), min(r_[1] for r_ in frames), max(r_[2] for r_ in frames), max(r_[3] for r_ in frames))
    layers = list(h_.layers)
    layer_strokes = None
    for d_ in pack:                                      # нижний слой мазков: сквозь него — просвет
        with_ = d_.get('layer', 'base')
        if layer_strokes is None or (with_ in layers and (layer_strokes not in layers or layers.index(with_) < layers.index(layer_strokes))):
            layer_strokes = with_

    def piece(at_, k):
        obl = (max(region[0], at_.x0), max(region[1], at_.y0), min(region[2], at_.x0 + at_.width), min(region[3], at_.y0 + at_.height))
        until = _L_regions(at_, obl)
        responses = []
        for d_ in sets[k]:
            resp_ = at_.stroke(**d_)
            if not resp_ or not hasattr(resp_, 'body'):          # пустой мазок или холст без замера (`замер=False`)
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
        inside = [d_ for d_ in pr.holes if not d_['at_edge']]   # дыра у края области — чаще место мимо мазков, не дыра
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
    for w in words:                                      # «одинаковые картинки» варианты говорят о куске — здесь своё слово
        if not str(w.message).startswith('варианты: одинаковые картинки'):
            warnings.warn(w.message, stacklevel=2)
    identical = {}
    for in_ in vv:
        identical.setdefault(in_.picture.tobytes(), []).append(in_.number)
    pairs = [[_values(values[i]) for i in g_] for g_ in identical.values() if len(g_) > 1]
    if pairs:
        warnings.warn(f'перебор: значения {pairs} дали одну картинку — {", ".join(parameter)} здесь ничего не меняет',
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
    signatures = ['until']
    for in_, z_, m_ in zip(vv, values, p_.measures):
        panels.append(_scale(_to_8(np.clip(from_linear(in_.picture) * 255.0, 0.0, 255.0)), scale))
        with_ = m_['trace']
        signatures.append(f'{in_.number}: {_values(z_)} · dL {_ch_(with_["dL"])} · просвет {_ch_(m_["gap_map"]["gap_map"], 3)}')
    p_.sheet = sheet_panels(panels, signatures, path)
    return p_
