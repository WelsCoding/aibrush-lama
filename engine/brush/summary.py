"""v4, Св-1: сводка этапа — факты этапа числами, не длиннее 12 строк: на `х.сохранить` и на смене этапа пометкой, файлом
рядом с сохранением (`<путь>.сводка.txt`) и вызовом `х.сводка()`. Только читает: холст, кисти, сиды и журнал не меняются.

Счёт этапа — на мазок, по полям его ответа (`учесть`), и лежит в счёте подсказок (`подсказки.Подсказки.счёт['э']`): откат
снимка и `загрузить` возвращают его вместе с ним. Развёртка следа (`ширина`, `просветы`, `разрывы`, `край`) при
включённых подсказках считается вместе с мазком — по тем же полям и тем же счётом, что ответу по запросу: числа сводки —
те же, что у ответов по одному; сам ответ по-прежнему ленив. Глушится тем же, чем подсказки: `подсказки=False`, `KIST_HINTS=0`, `х.подсказки.выключить()`.
"""
import math
import re

from . import under_top as N_

GAPS = 0.10         # след с `о.просветы` от стольких — в счёт
ΔL, ΔAB = 8.0, 0.02     # тон следа ушёл от названного: L серой шкалы или a, b OKLab (длина) — как С13
STR = 12
_UNDER_HAND = 'под рукой: print(о), х.пустые, х.просвет(область), х.взгляд(область, без=[…]), х.однообразие(этап=…), х.подсказки'


class Summary(str):
    """Текст сводки; `.числа` — её числа словарём (пустая сводка — пустой словарь)."""
    numbers = {}

    def __new__(cls, text='', numbers=None):
        with_ = str.__new__(cls, text)
        with_.numbers = dict(numbers or {})
        return with_


def novyi():
    return {'stroke_count': 0, 'read_back': 0, 'traces': 0, 'без замера': 0, 'без следа': {}, 'broken': 0, 'край рваный': 0,
            'tufts': 0, 'просветы худший': None, 'с цветом': 0, 'ushlo': 0, 'ушло дальше': None, 'invisible': 0, 'covered': {},
            'said': 0}


def account(eh, meas, tone, kind):
    """Мазок досчитан: изм — `ответ.Ответ`, прямоугольник без замера или None; тон — названный (L, a, b) или None;
    вид — вид причины пустого. Поля берутся из `__dict__`: в «ответ прочитан» чтение сводкой не идёт."""
    eh['stroke_count'] += 1
    if meas is None:
        if kind is not None:
            eh['без следа'][kind] = eh['без следа'].get(kind, 0) + 1
        return
    d_ = getattr(meas, '__dict__', {})
    if 'closed' not in d_:
        eh['без замера'] += 1
        return
    frame = [int(v) for v in meas]
    r_ = d_.pop('_sv', d_)                # развёртка следа, сочтённая с мазком (`Холст._положить`)
    color = d_.get('color')
    if d_.get('visible', 1.0) < N_.CLOSED:
        eh['invisible'] += 1
        if d_.get('closed_flag') is not None:
            eh['covered'][d_['closed_flag']] = eh['covered'].get(d_['closed_flag'], 0) + 1
    if color is None:
        return
    eh['traces'] += 1
    eh['broken'] += bool(r_.get('breaks'))
    eh['край рваный'] += (r_.get('edge') or {}).get('word') == 'torn'
    p_ = float(r_.get('tufts', 0.0))
    if p_ >= GAPS:
        eh['tufts'] += 1
        if eh['просветы худший'] is None or p_ > eh['просветы худший'][0]:
            eh['просветы худший'] = [p_, frame]
    if tone is None or d_.get('visible', 1.0) < N_.CLOSED:      # невидимый: тон его места — чужой краски сверху
        return
    eh['с цветом'] += 1
    C, h = float(color['C']), math.radians(float(color['h']))
    dL, dab = float(color['L']) - tone[0], math.hypot(C * math.cos(h) - tone[1], C * math.sin(h) - tone[2])
    if abs(dL) >= ΔL or dab >= ΔAB:
        eh['ushlo'] += 1
        measure_kind = max(abs(dL) / ΔL, dab / ΔAB)
        if eh['ушло дальше'] is None or measure_kind > eh['ушло дальше'][0]:
            eh['ушло дальше'] = [measure_kind, dL, dab, frame]


def _spot(p_, stage):
    """Худшее место однообразия среди ходов этапа по журналу листа (`однообразие.места_мазков`) или None."""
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
            'narrow_any': [t_[2] for t_ in d_['узко по'] if t_[0] != 'wiped'][:3]}


def assemble(p_, stage):
    """Сводка этапа (ключ счёта) по счёту подсказок `п`; этап без мазков — пустая."""
    from .hints import KINDS, _mn, _ch_
    eh = p_.count.get('eh', {}).get(stage)
    if eh is None or not eh['stroke_count']:
        return Summary()
    empty = sum(eh['без следа'].values())
    spot, wait = _spot(p_, stage), p_.unanswered()
    ch_ = {k_: eh[k_] for k_ in ('stroke_count', 'read_back', 'traces', 'без замера', 'broken', 'край рваный', 'tufts', 'с цветом', 'ushlo',
                           'invisible')}
    ch_.update({'stage': stage or None, 'без следа': empty, 'spot': spot, 'unanswered': [h_['kind'] for h_ in wait]})
    t_ = [f'сводка этапа «{stage}»' if stage else 'сводка (этапа нет)']
    t_[0] += f': {_mn(eh["stroke_count"], "stroke", "stroke", "stroke_count")}, ответов прочитано {eh["read_back"]} из {eh["stroke_count"] - empty}'
    if eh['без замера']:
        t_[0] += f', без замера {eh["без замера"]}'
    if eh['traces']:
        t_.append(f'рваные: порван ход у {eh["broken"]}, рваный край у {eh["край рваный"]} из {eh["traces"]}')
        h_ = eh['просветы худший']
        t_.append(f'просветы от {_ch_(GAPS, 2)}: {eh["tufts"]} из {eh["traces"]}'
                 + (f', больше всех {_ch_(h_[0], 2)} — рамка {tuple(h_[1])}' if h_ else ''))
    if eh['с цветом']:
        h_ = eh['ушло дальше']
        t_.append(f'тон следа от названного (ΔL от {_ch_(ΔL, 0)} или Δa, b от {_ch_(ΔAB, 2)}): {eh["ushlo"]} из {eh["с цветом"]}'
                 + (f', дальше всех ΔL {"+" if h_[1] > 0 else "−"}{_ch_(abs(h_[1]), 0)}, Δa, b {_ch_(h_[2], 3)} — рамка {tuple(h_[3])}' if h_ else ''))
    layers = sorted(eh['covered'].items(), key=lambda q: (-q[1], q[0]))
    t_.append(f'невидимые (видно меньше {_ch_(N_.CLOSED, 2)}, под верхним слоем): {eh["invisible"]}'
             + (' — закрыл ' + ', '.join(f'«{and_}» {n}' for and_, n in layers[:3]) if layers else ''))
    t_.append(f'без следа: {empty}' + (' — ' + ', '.join(
        f'{in_[:40]} {n}' for in_, n in sorted(eh['без следа'].items(), key=lambda q: (-q[1], q[0]))[:2]) if empty else ''))
    if spot is not None:
        t_.append(f'самое однообразное место: рамка {spot["frame"]}, {_mn(spot["stroke_count"], "stroke_t", "хода", "stroke_count")}, оценка '
                 f'{_ch_(spot["score"], 2)}' + (' — ' + ', '.join(spot['narrow_any']) if spot['narrow_any'] else ''))
    if wait:
        names = {}
        for h_ in wait:
            names[KINDS[h_['kind']]] = names.get(KINDS[h_['kind']], 0) + 1
        and_ = [k + (f' ×{n}' if n > 1 else '') for k, n in names.items()]
        t_.append(f'подсказки, чьих инструментов после них не звали: {len(wait)} — ' + ', '.join(and_[:6]) + ('…' if len(and_) > 6 else ''))
    t_.append(_UNDER_HAND)
    return Summary('\n  '.join(t_[:STR]), ch_)


_TOOL = re.compile(r'х\.(мазок\([^)]*\)|\w+)|\b(?:[ок]\.)(\w+)|\b(print|нагрузка_для|смешение_для|мерка)\(|(кисть\.повтор)')


def tools(text):
    """Имена инструментов строки подсказки («под рукой: …») — как их считает `Подсказки.взят`."""
    _, _, tail = text.partition(' — под рукой: ')
    names = set()
    for m_ in _TOOL.finditer(tail):
        h_, field, function, _ = m_.groups()
        if h_ is not None:
            names.add('thinner' if h_.startswith('stroke') and 'thinner' in h_ else 'новый слой' if h_.startswith('stroke') else h_)
        elif field is not None:
            names.add('brush' if m_.group(0).startswith('k_.') else 'response')
        elif function is not None:
            names.add('response' if function == 'print' else function)
    if 'variants' in names:
        names |= {'take'}
    return names
