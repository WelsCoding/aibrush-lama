"""v4, Sv-1: the summary of a stage — the facts of the stage in numbers, no longer than 12 lines: on `c.save` and on a
change of the stage by a mark, as a file next to the save (`<path>.summary.txt`) and by the call `c.summary()`. Read only:
the canvas, the brushes, the seeds and the journal stay as they are.

The count of a stage — per stroke, by the fields of its response (`account`), and it lies in the count of the hints
(`hints.Hints.count['eh']`): a rollback of a snapshot and `load` bring it back with it. The unrolling of the trace
(`width`, `tufts`, `breaks`, `edge`) with the hints switched on is counted together with the stroke — by the same fields
and the same count as the response on request: the numbers of the summary are the same as those of the responses one by
one; the response itself is still lazy. Muted by the same things as the hints: `hints=False`, `KIST_HINTS=0`,
`c.hints.disable()`.
"""
import math
import re

from . import under_top as N_

GAPS = 0.10         # a trace with `r_.tufts` from this much — into the count
ΔL, ΔAB = 8.0, 0.02     # the tone of the trace departed from the named one: L of the grey scale or a, b OKLab (a length) — as in C13
STR = 12
_UNDER_HAND = 'at hand: print(r_), c.empty_strokes, c.gap_map(region), c.view(region, without=[…]), c.sameness(stage=…), c.hints'


class Summary(str):
    """The text of the summary; `.numbers` — its numbers as a dict (an empty summary — an empty dict)."""
    numbers = {}

    def __new__(cls, text='', numbers=None):
        with_ = str.__new__(cls, text)
        with_.numbers = dict(numbers or {})
        return with_


def fresh():
    return {'stroke_count': 0, 'read_back': 0, 'traces': 0, 'no_measure': 0, 'no_trace': {}, 'broken': 0, 'edge_torn': 0,
            'tufts': 0, 'tufts_worst': None, 'with_color': 0, 'ushlo': 0, 'went_further': None, 'invisible': 0, 'covered': {},
            'said': 0}


def account(eh, meas, tone, kind):
    """The stroke is computed: `meas` — a `response.Response`, a rectangle without a measure or None; `tone` — the named one
    (L, a, b) or None; `kind` — the kind of the cause of the empty one. The fields are taken from `__dict__`: the reading
    by the summary does not go into "the response was read"."""
    eh['stroke_count'] += 1
    if meas is None:
        if kind is not None:
            eh['no_trace'][kind] = eh['no_trace'].get(kind, 0) + 1
        return
    d_ = getattr(meas, '__dict__', {})
    if 'closed' not in d_:
        eh['no_measure'] += 1
        return
    frame = [int(v) for v in meas]
    r_ = d_.pop('_sv', d_)                # the unrolling of the trace, counted with the stroke (`Canvas._put`)
    color = d_.get('color')
    if d_.get('visible', 1.0) < N_.CLOSED:
        eh['invisible'] += 1
        if d_.get('closed_flag') is not None:
            eh['covered'][d_['closed_flag']] = eh['covered'].get(d_['closed_flag'], 0) + 1
    if color is None:
        return
    eh['traces'] += 1
    eh['broken'] += bool(r_.get('breaks'))
    eh['edge_torn'] += (r_.get('edge') or {}).get('word') == 'torn'
    p_ = float(r_.get('tufts', 0.0))
    if p_ >= GAPS:
        eh['tufts'] += 1
        if eh['tufts_worst'] is None or p_ > eh['tufts_worst'][0]:
            eh['tufts_worst'] = [p_, frame]
    if tone is None or d_.get('visible', 1.0) < N_.CLOSED:      # invisible: the tone of its place — of a foreign paint on top
        return
    eh['with_color'] += 1
    C, h = float(color['C']), math.radians(float(color['h']))
    dL, dab = float(color['L']) - tone[0], math.hypot(C * math.cos(h) - tone[1], C * math.sin(h) - tone[2])
    if abs(dL) >= ΔL or dab >= ΔAB:
        eh['ushlo'] += 1
        measure_kind = max(abs(dL) / ΔL, dab / ΔAB)
        if eh['went_further'] is None or measure_kind > eh['went_further'][0]:
            eh['went_further'] = [measure_kind, dL, dab, frame]


def _spot(p_, stage):
    """The worst spot of sameness among the passes of the stage by the journal of the sheet (`sameness.spots_strokes`) or None."""
    from . import sameness as O_
    r_ = p_.strokes_sheet()
    if r_ is None:
        return None
    strokes, meta = r_
    owns = [m_ for m_ in strokes if ('' if m_['stage'] is None else str(m_['stage'])) == stage]
    spots = O_.spots_strokes(owns, O_._cell_px(meta, None))[0]
    if not spots:
        return None
    d_ = spots[0]
    return {'frame': tuple(d_['frame']), 'stroke_count': d_['stroke_count'], 'score': float(d_['score']),
            'narrow_any': [t_[2] for t_ in d_['narrow_by'] if t_[0] != 'wiped'][:3]}


def assemble(p_, stage):
    """The summary of a stage (the key of the count) by the count of the hints `p_`; a stage without strokes — empty."""
    from .hints import KINDS, _mn, _ch_
    eh = p_.count.get('eh', {}).get(stage)
    if eh is None or not eh['stroke_count']:
        return Summary()
    empty = sum(eh['no_trace'].values())
    spot, wait = _spot(p_, stage), p_.unanswered()
    ch_ = {k_: eh[k_] for k_ in ('stroke_count', 'read_back', 'traces', 'no_measure', 'broken', 'edge_torn', 'tufts', 'with_color', 'ushlo',
                           'invisible')}
    ch_.update({'stage': stage or None, 'no_trace': empty, 'spot': spot, 'unanswered': [h_['kind'] for h_ in wait]})
    t_ = [f'the summary of the stage "{stage}"' if stage else 'the summary (there is no stage)']
    t_[0] += f': {_mn(eh["stroke_count"], "stroke", "strokes", "strokes")}, responses read {eh["read_back"]} of {eh["stroke_count"] - empty}'
    if eh['no_measure']:
        t_[0] += f', without a measure {eh["no_measure"]}'
    if eh['traces']:
        t_.append(f'torn: the pass torn in {eh["broken"]}, the edge torn in {eh["edge_torn"]} of {eh["traces"]}')
        h_ = eh['tufts_worst']
        t_.append(f'tufts from {_ch_(GAPS, 2)}: {eh["tufts"]} of {eh["traces"]}'
                 + (f', the most {_ch_(h_[0], 2)} — frame {tuple(h_[1])}' if h_ else ''))
    if eh['with_color']:
        h_ = eh['went_further']
        t_.append(f'the tone of the trace against the named one (ΔL from {_ch_(ΔL, 0)} or Δa, b from {_ch_(ΔAB, 2)}): {eh["ushlo"]} of {eh["with_color"]}'
                 + (f', the furthest ΔL {"+" if h_[1] > 0 else "−"}{_ch_(abs(h_[1]), 0)}, Δa, b {_ch_(h_[2], 3)} — frame {tuple(h_[3])}' if h_ else ''))
    layers = sorted(eh['covered'].items(), key=lambda q: (-q[1], q[0]))
    t_.append(f'invisible (visible less than {_ch_(N_.CLOSED, 2)}, under the top layer): {eh["invisible"]}'
             + (' — covered by ' + ', '.join(f'"{and_}" {n}' for and_, n in layers[:3]) if layers else ''))
    t_.append(f'without a trace: {empty}' + (' — ' + ', '.join(
        f'{in_[:40]} {n}' for in_, n in sorted(eh['no_trace'].items(), key=lambda q: (-q[1], q[0]))[:2]) if empty else ''))
    if spot is not None:
        t_.append(f'the most uniform spot: frame {spot["frame"]}, {_mn(spot["stroke_count"], "stroke", "strokes", "strokes")}, a score of '
                 f'{_ch_(spot["score"], 2)}' + (' — ' + ', '.join(spot['narrow_any']) if spot['narrow_any'] else ''))
    if wait:
        names = {}
        for h_ in wait:
            names[KINDS[h_['kind']]] = names.get(KINDS[h_['kind']], 0) + 1
        and_ = [k + (f' ×{n}' if n > 1 else '') for k, n in names.items()]
        t_.append(f'the hints whose tools were not called after them: {len(wait)} — ' + ', '.join(and_[:6]) + ('…' if len(and_) > 6 else ''))
    t_.append(_UNDER_HAND)
    return Summary('\n  '.join(t_[:STR]), ch_)


_TOOL = re.compile(r'\b(c|h_|b|r_)\.(stroke\([^)]*\)|\w+)|\b(print|load_for|blend_for|measure)\(|(brush\.replay)')


def tools(text):
    """The names of the tools of the line of a hint ("at hand: …") — as `Hints.called` counts them."""
    _, _, tail = text.partition(' — at hand: ')
    names = set()
    for m_ in _TOOL.finditer(tail):
        prefix, method, function, _ = m_.groups()
        if method is not None:
            if prefix in ('c', 'h_'):
                names.add('thinner' if method.startswith('stroke') and 'thinner' in method else
                          'new layer' if method.startswith('stroke') else method)
            else:
                names.add('brush' if prefix == 'b' else 'response')
        elif function is not None:
            names.add('response' if function == 'print' else function)
    if 'variants' in names:
        names |= {'take'}
    return names
