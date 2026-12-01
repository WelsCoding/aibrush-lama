"""К-3, А-7: правка журнала задним числом — по фильтру, одной командой — и пересборка только затронутого.

    python -m кисть.задним журнал.jsonl --out лист.png [фильтр] [правка]

Фильтр (всё вместе — «и»): `--lines 4-200`, `--layer`, `--stage`, `--object`, `--swatch` (замес), `--area x0 y0 x1 y1`
(точка пути мазка в прямоугольнике, px журнала). Правка: `--delete`; `--color r g b`, `--set-swatch имя`, `--dL`, `--dC`,
`--dh` (градусы), `--warmer` (b OKLab +), `--move dx dy`, `--load`, `--pressure`, `--pressure-mul`, `--size`. Прежний
журнал — рядом, `<журнал>.до_правки` (`.2`, …); удалённая строка становится заметкой {"note": …, "deleted": строка}
(номера строк и сиды прочих те же), в конце журнала — заметка о правке.

Пересборка. Мазок читает и пишет холст только в своей рамке (`ядра.py`); рамки мазков пишет повтор
(`собрать`, `<out>.точки/рамки.json`). Затронуто — правленые строки и всё позднее, что от них зависит по цепи:
рамка пересекает рамку затронутого (у правленой строки — прежнюю и новую), кисть несёт подобранное затронутым мазком
(без вытирания между ними), сушка или размачивание правленой строкой — её область. Чтобы затронутое легло как в
полном повторе, кладутся и мазки, от которых оно зависит (раньше него, рамка пересекает или кисть та же) —
«пересчитано»; прочие мазки только учитываются (сид, счётчик, слой) и не считаются. Основа — контрольная точка до первой
правленой строки (нет — чистый холст). Итог — холст конца прежнего журнала, в рамках затронутого — пересобранный. Мягкой
кисти, которая спрашивает, есть ли в слое сырое, ответ сверяется: не виден вне непосчитанного — честный повтор.
Не взялось (нет точки конца или рамок, скотч, нож и снятие, правка пометки, холста или слоёв, рамка разошлась) —
честный повтор с ближайшей точки (`собрать`), сказано в ответе. Итог бит в бит тот же, что полный повтор правленого
журнала."""
import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np

from . import replay as p0
from .replay import (assemble, points_folders, load_state, save_state, _hashes_str, _read_frames,
                     _write_frames, _case_brushes, _write_point, _remove, PHYSICS)

STROKE = ('ctrl', 'points', 'core')
ALMOST_ALL = 0.9          # доля мазков после основы, с которой пересобирать затронутое дороже честного повтора


class Fix(dict):
    """Ответ правки: 'правлено' (строк), 'пересчитано' (мазков), 'мазков' (после основы), 'доля' (пересчитанных от
    всех мазков журнала), 'площадь' (доля листа под затронутым), 'время' с, 'как' ('затронутое' или 'честный повтор:
    почему'), 'основа' (строка точки или 0), 'рамка' (x0, y0, x1, y1 затронутого), 'путь' — PNG «до | после» 1:1."""

    def __str__(self):
        d_ = self
        return (f'правка: строк правлено {d_["fixed_report"]}, пересчитано {d_["recomputed"]} из {d_["all_total"]} мазков '
                f'({100 * d_["share"]:.1f} %), площадь {100 * d_["area"]:.1f} % листа, {d_["time_"]:.1f} с; {d_["how"]}; '
                f'основа — строка {d_["base"]}').replace('.', ',') + (f'; до | после: {d_["path"]}' if d_.get('path') else '')


# ------------------------------------------------------------------ правка строк по фильтру
def _sdvig_tona(rgb, dL=0.0, dC=0.0, dh=0.0, warmer=0.0):
    from .eye import oklab, from_oklab
    L, a, b = oklab(np.asarray(rgb[:3], np.float64))
    C, h = math.hypot(a, b), math.atan2(b, a) + math.radians(dh)
    C = max(C + dC, 0.0)
    lab = np.array([min(max(L + dL, 0.0), 1.0), C * math.cos(h), C * math.sin(h) + warmer])
    return [round(float(v), 2) for v in from_oklab(lab)]


def _v_oblasti(z_, region, scale=1.0):
    t_ = np.asarray(z_.get('core', z_.get('points', z_.get('ctrl'))), np.float64)
    if t_.ndim != 2 or t_.shape[1] < 2:
        return False
    x0, y0, x1, y1 = region
    return bool(((t_[:, 0] >= x0) & (t_[:, 0] <= x1) & (t_[:, 1] >= y0) & (t_[:, 1] <= y1)).any())


def _lines_range(v):
    if v is None:
        return None
    if isinstance(v, str):
        a, _, b = v.partition('-')
        return int(a), int(b or a)
    if isinstance(v, int):
        return v, v
    return int(v[0]), int(v[1])


def fix_lines(journal_rows, stroki_s=None, layer=None, stage=None, subject=None, mix=None, region=None, delete=False,
                   color=None, novyi_zames=None, dL=0.0, dC=0.0, dh=0.0, warmer=0.0, sdvig=None, load=None,
                   pressure=None, nazhim_v=None, width=None):
    """Правка строк журнала (список строк) у мазков по фильтру. Ответ — (новые строки, номера правленых, описание).
    Мазок — строка с "ctrl", "points" или "core"; фильтр — диапазон строк ("4-200" или (4, 200)), слой, этап и объект
    (без своих полей — от пометки выше), замес ("swatch"), область (точка пути внутри). Тон (dL, dC — OKLab, dh — °,
    теплее — b OKLab) у мазка с замесом — от цвета замеса на его месте журнала, замес снимается."""
    range_ = _lines_range(stroki_s)
    if not any([delete, color is not None, novyi_zames, dL, dC, dh, warmer, sdvig, load is not None, pressure is not None,
                nazhim_v is not None, width is not None]):
        raise ValueError('правка: не сказано, что править (удалить, цвет, замес, dL/dC/dh/теплее, сдвиг, нагрузка, нажим, ширина)')
    new_cells, fixed_report, txt, mixes = list(journal_rows), [], {'stage': None, 'object': None}, {}
    for number, line in enumerate(journal_rows, 1):
        with_ = line.strip()
        if not with_ or with_.startswith('#'):
            continue
        z_ = json.loads(with_)
        if 'mark' in z_:
            txt = {k_: z_.get(k_, txt[k_]) for k_ in txt}
        if 'palette' in z_:
            mixes[z_['palette']] = p0._color(z_)
        if not any(k_ in z_ for k_ in STROKE):
            continue
        if range_ and not range_[0] <= number <= range_[1]:
            continue
        if layer is not None and str(z_.get('layer', 'base')) != str(layer):
            continue
        if stage is not None and str(z_.get('stage', txt['stage'])) != str(stage):
            continue
        if subject is not None and str(z_.get('object', txt['object'])) != str(subject):
            continue
        if mix is not None and z_.get('swatch') != mix:
            continue
        if region is not None and not _v_oblasti(z_, region):
            continue
        was = dict(z_)
        if delete:
            z_ = {'note': 'правка задним числом: мазок удалён', 'deleted': was}
        else:
            if color is not None:
                z_.pop('colors', None)
                z_.pop('swatch', None)
                z_['color'] = [float(v) for v in color]
            if novyi_zames is not None:
                z_['swatch'] = str(novyi_zames)
            if dL or dC or dh or warmer:
                if isinstance(z_.get('swatch'), str):
                    if z_['swatch'] not in mixes:
                        raise ValueError(f'правка, строка {number}: замес {z_["swatch"]} выше не заведён')
                    z_['color'] = [float(v) for v in np.asarray(mixes[z_['swatch']], float)[:3]]
                    del z_['swatch']
                if 'swatch' in z_:
                    raise ValueError(f'правка, строка {number}: тон у набора с замесами — править замесы')
                if 'colors' in z_:
                    z_['colors'] = [[_sdvig_tona(c[0], dL, dC, dh, warmer), c[1]] if isinstance(c[0], (list, tuple))
                                   else _sdvig_tona(c[:3], dL, dC, dh, warmer) + list(c[3:]) for c in z_['colors']]
                elif 'color' in z_:
                    z_['color'] = _sdvig_tona(z_['color'], dL, dC, dh, warmer)
                else:
                    raise ValueError(f'правка, строка {number}: у мазка нет цвета (краска кисти) — тон не сдвинуть')
            if sdvig is not None:
                for k_ in STROKE:
                    if k_ in z_:
                        z_[k_] = [[round(p[0] + sdvig[0], 4), round(p[1] + sdvig[1], 4)] + list(p[2:]) for p in z_[k_]]
            if load is not None:
                z_['load'] = load
            if pressure is not None:
                if 'ctrl' not in z_:
                    raise ValueError(f'правка, строка {number}: нажим числом — у мазка с "ctrl"; у точек — нажим_в (множитель)')
                z_['pressure'] = float(pressure)
            if nazhim_v is not None:
                if 'ctrl' in z_:
                    z_['pressure'] = round(min(float(z_.get('pressure', 0.85)) * nazhim_v, 1.0), 6)
                for k_ in ('points', 'core'):
                    if k_ in z_:
                        z_[k_] = [list(p[:2]) + [round(min(max(p[2] * nazhim_v, 0.0), 1.0), 6)] + list(p[3:]) for p in z_[k_]]
            if width is not None:
                if isinstance(z_.get('brush'), str):
                    raise ValueError(f'правка, строка {number}: ширина именной кисти — в её строке "def"')
                z_['size'] = float(width)
        if z_ != was:
            if load is not None or pressure is not None or nazhim_v is not None or width is not None:
                z_.pop('lines', None)                         # К-14б: линии пучков хода сняты до правки — с новым нажимом они другие; зеркало возьмёт ход целиком
            new_cells[number - 1] = json.dumps(z_, ensure_ascii=False, separators=(',', ':')) + ('\n' if line.endswith('\n') else '')
            fixed_report.append(number)
    what = {k_: v for k_, v in dict(journal_rows=stroki_s, layer=layer, stage=stage, subject=subject, mix=mix, region=region,
                                 delete=delete or None, color=color, novyi_zames=novyi_zames, dL=dL or None, dC=dC or None,
                                 dh=dh or None, warmer=warmer or None, sdvig=sdvig, load=load, pressure=pressure,
                                 nazhim_v=nazhim_v, width=width).items() if v is not None}
    return new_cells, fixed_report, what


def _supply(path):
    for i in range(1, 1000):
        z_ = f'{path}.until_edit' + ('' if i == 1 else f'.{i}')
        if not os.path.exists(z_):
            return z_
    raise RuntimeError(f'{path}: прежних журналов больше 999')


# ------------------------------------------------------------------ зависимость мазков
def _crosses(r, frames):
    return any(q[0] < r[2] and q[2] > r[0] and q[1] < r[3] and q[3] > r[1] for q in frames)


def _analysis(journal_rows, start_val, preset, scale):
    """Строки после основы: номер -> (вид, ключ кисти, вытирает, запись)."""
    response, live_ones = {}, set()
    for number, line in enumerate(journal_rows, 1):
        with_ = line.strip()
        if not with_ or with_.startswith('#'):
            continue
        z_ = json.loads(with_)
        case = _case_brushes(z_)
        if case is not None:
            live_ones.add(z_[case])
        if number < start_val:
            continue
        if any(k_ in z_ for k_ in p0.FREE):
            response[number] = ('mark' if 'mark' in z_ else 'note', None, False, z_)
        elif 'canvas' in z_ or 'physics' in z_:
            response[number] = ('canvas', None, False, z_)
        elif any(k_ in z_ for k_ in ('tape', 'untape', 'layer_drop', 'layer_order')) or ('tool' in z_ and any(k_ in z_ for k_ in STROKE)):
            response[number] = ('border', None, False, z_)
        elif 'palette' in z_:
            response[number] = ('mix', None, False, z_)
        elif case is not None:
            response[number] = ('brush_load', ('name', z_[case]), case != 'load_brush', z_)
        elif isinstance(z_.get('brush'), str) and not any(k_ in z_ for k_ in STROKE):
            # строка кисти: подобранное с холста сбрасывают только "wipe" и "dirt" (вид и набор — нет)
            response[number] = ('brush', ('name', z_['brush']), bool(z_.get('wipe')) or 'dirt' in z_, z_)
        elif not any(k_ in z_ for k_ in STROKE):
            response[number] = ('drying', None, False, z_)
        else:
            if isinstance(z_.get('brush'), str):
                key = ('name', z_['brush'])
            else:
                r_ = round(float(z_.get('size', 12.0)) * scale, 2)
                key = ('cache', z_.get('preset', preset), r_, None if z_.get('brush_tone') is None else float(z_['brush_tone']))
            response[number] = ('stroke', key, bool(z_.get('wipe')), z_)
    for number, (kind, key, wipes, z_) in list(response.items()):      # живая краска: вытирание грязи запаса не трогает
        if kind in ('stroke', 'brush') and key[0] == 'name' and key[1] in live_ones:
            response[number] = (kind, key, False, z_)
    return response


def _affected(analysis, fixed_rows, frames_was, predict, full_brush, scale=1.0):
    """Вперёд по журналу: затронутые мазки (номера), область затронутого (рамки), кисти, грязные к концу."""
    D, dirty, mixes, A = [], set(), set(), set()
    for number in sorted(analysis):
        kind, key, wipes, z_ = analysis[number]
        was_fixed = number in fixed_rows
        if kind == 'mix':
            if was_fixed:
                mixes.add(z_['palette'])
            else:
                mixes.discard(z_['palette'])
        elif kind == 'drying' and was_fixed:
            resp_ = z_.get('area')
            D.append(full_brush if resp_ is None else tuple(int(math.floor(float(v) * scale)) + (1 if i > 1 else 0) for i, v in enumerate(resp_)))
        elif kind in ('brush', 'brush_load'):
            if was_fixed or (kind == 'brush_load' and key in dirty):
                dirty.add(key)
            elif kind == 'brush' and wipes:
                dirty.discard(key)
        elif kind == 'stroke':
            rr = [r for r in frames_was.get(number, []) + predict.get(number, []) if r is not None]
            if 'dry' in z_ or 'set' in z_:
                if was_fixed:
                    D.append(full_brush)
            along_brushes = not wipes and key in dirty
            along_mix = isinstance(z_.get('swatch'), str) and z_['swatch'] in mixes or (
                isinstance(z_.get('swatch'), list) and any(and_ in mixes for and_ in z_['swatch'] if and_))
            if was_fixed or along_brushes or along_mix or _crosses_any(rr, D):
                A.add(number)
                D.extend(rr)
                dirty.add(key)
            else:
                dirty.discard(key)
    return A, D, dirty


def _crosses_any(rr, D):
    return any(_crosses(r, D) for r in rr)


def _dependent(analysis, A, frames):
    """Назад по журналу: что ещё класть, чтобы затронутые легли как в полном повторе (рамки и кисти раньше них)."""
    R, N, needed = set(), [], set()
    for number in sorted(analysis, reverse=True):
        kind, key, wipes, z_ = analysis[number]
        if kind == 'brush':
            if wipes:
                needed.discard(key)
            continue
        if kind == 'removed':                  # удалённый мазок: под его прежней рамкой — то, что лежало до него
            if number in A:
                N.extend(r for r in frames.get(number, []) if r is not None)
            continue
        if kind != 'stroke':
            continue
        rr = [r for r in frames.get(number, []) if r is not None]
        if number in A or key in needed or _crosses_any(rr, N):
            R.add(number)
            N.extend(rr)
            if wipes:
                needed.discard(key)
            else:
                needed.add(key)
    return R


# ------------------------------------------------------------------ пересборка
def _parameters(width, height, ground, scale, preset, seed):
    return {'physics': PHYSICS, 'width': width, 'height': height, 'ground': [float(v) for v in ground],
            'scale': float(scale), 'preset': preset, 'seed': int(seed), 'selection': None}


def _end_lines(journal_rows):
    return max((i for i, with_ in enumerate(journal_rows, 1) if with_.strip() and not with_.strip().startswith('#')), default=0)


class _Honestly(Exception):
    pass


def rebuild(old, new_cells, folder, fixed_rows, width=4800, height=3000, ground=(150, 141, 126), scale=1.0,
                preset=None, seed=0, cores=None, print_=None, end_state=None, frames=None, frame_to=False):
    """Пересобрать правленый журнал (`новые` — строки) после `старые`: затронутое — поверх холста конца прежнего,
    точка конца и рамки — в `папка`. Живой холст (`папка` None): конец прежнего — `конец_сост` (состояние повтора:
    'холст', 'кисти', …), рамки его мазков — `рамки`, основа — чистый холст, точек нет. кадр_до — в числах '_до':
    (рамка, картинка) холста до правки по рамке затронутого с полем 16 px. Ответ — (состояние конца, словарь чисел,
    рамка затронутого или None); рамки мазков правленого журнала — в состоянии, 'рамки_мазков'."""
    t0 = time.perf_counter()
    say = print_ or (lambda s: None)
    hs, hn = _hashes_str(old), _hashes_str(new_cells)
    parameters = _parameters(width, height, ground, scale, preset, seed)
    fixed_rows = sorted(set(fixed_rows))
    f = fixed_rows[0] if fixed_rows else len(new_cells) + 1
    strokes_total = sum(1 for with_ in new_cells if any(f'"{k_}"' in with_ for k_ in STROKE) and '"note"' not in with_)
    numbers = {'fixed_report': len(fixed_rows), 'all_total': strokes_total}

    def honestly(why):
        if folder is None:                # живой холст: повтор правленого журнала целиком, рамки — по пути
            state_dict = {'frames': {}}
            p0.repeat(new_cells, width, height, ground, scale, preset, seed, state=state_dict, cores=cores)
            state_dict['stroke_boxes'] = state_dict.pop('frames')
            start_val = 1
        else:
            h_, n, state_dict, start_val = assemble(new_cells, folder, width, height, ground, scale, preset, seed, continue_=True, cores=cores)
        numbers.update(recomputed=sum(1 for i, with_ in enumerate(new_cells, 1) if i >= start_val and any(f'"{k_}"' in with_ for k_ in STROKE)
                                     and '"note"' not in with_),
                     how=f'честный повтор: {why}', base=start_val - 1, area=1.0)
        return state_dict, None

    points = [] if folder is None else [t_ for t_ in points_folders(folder) if t_[2].get('parameters') == parameters]
    konec_s = _end_lines(old)
    end = [t_ for t_ in points if t_[0] == konec_s and t_[2].get('hash_') == hs[konec_s]]
    if end_state is not None:
        end = [(konec_s, None, None)]
    bases = [t_ for t_ in points if t_[0] < f and t_[0] < len(hn) and t_[2].get('hash_') == hn[t_[0]]]
    base = max(bases, key=lambda t_: t_[0]) if bases else None
    s0 = base[0] if base else 0
    try:
        if not end:
            raise _Honestly('нет точки конца прежнего журнала (собрать его повтором с точками)')
        analysis = _analysis(new_cells, s0 + 1, preset, scale)
        was = _analysis(old, s0 + 1, preset, scale)
        for number, d_ in list(analysis.items()) + list(was.items()):
            if d_[0] == 'border' or (d_[0] in ('mark', 'canvas') and number in fixed_rows):
                raise _Honestly(f'строка {number}: {"скотч, слои, нож или снятие" if d_[0] == "border" else "правка пометки или холста"}'
                              ' — зависимость не по рамкам')
        frames_was = dict(frames) if folder is None else _read_frames(folder, hs)
        no = [n_ for n_, d_ in was.items() if d_[0] == 'stroke' and n_ not in frames_was]
        if no:
            raise _Honestly(f'рамок прежнего повтора нет у {len(no)} мазков (строка {no[0]}) — '
                          + ('холст взят из .npz или мазки легли мимо этого холста' if folder is None else 'повтор с точками их пишет'))
        header = next((json.loads(with_) for with_ in new_cells if '"canvas"' in with_ and not with_.strip().startswith('#')), {})
        sh_, in_ = header.get('canvas', (width, height))
        full_brush = (0, 0, int(sh_ * scale), int(in_ * scale))
        for n_ in fixed_rows:                                   # удалённый мазок — его прежняя рамка и кисть
            if n_ in was and was[n_][0] == 'stroke' and analysis.get(n_, ('',))[0] != 'stroke':
                analysis[n_] = ('removed',) + was[n_][1:]
        predict = {}
        for n_ in fixed_rows:
            if n_ in analysis and analysis[n_][0] == 'stroke':
                rr = [r for r in frames_was.get(n_, []) if r is not None]
                zn, zs = analysis[n_][3], was.get(n_, (None,) * 4)[3] or {}
                sd = _sdvig_stroki(zs, zn, scale)
                if sd is not None and rr:
                    rr = rr + [(r[0] + sd[0], r[1] + sd[1], r[2] + sd[0], r[3] + sd[1]) for r in rr]
                predict[n_] = rr
        for attempt in range(4):
            analysis_A = {n_: (('stroke',) + d_[1:] if d_[0] == 'removed' else d_) for n_, d_ in analysis.items()}
            A, D, dirty = _affected(analysis_A, set(fixed_rows), frames_was, predict, full_brush, scale)
            frames_R = {n_: [r for r in frames_was.get(n_, []) + predict.get(n_, []) if r is not None] for n_ in analysis}
            R = _dependent(analysis, A, frames_R)
            past = {n_ for n_, d_ in analysis.items() if d_[0] == 'stroke' and n_ not in R}
            if attempt == 0 and len(R) >= ALMOST_ALL * max(len(R) + len(past), 1):
                raise _Honestly(f'затронуто почти всё ({len(R)} мазков из {len(R) + len(past)} после основы) — честный повтор '
                              'дешевле прохода со склейкой')
            response = _pass(new_cells, base, s0, past, parameters, cores, frames_was)
            if response is None:
                raise _Honestly('мягкой кисти не видно сырого слоя вне непосчитанного')
            state_res, ramki_n = response
            new_val = False
            for n_ in R:
                fact = [r for r in ramki_n.get(n_, []) if r is not None]
                if n_ in A:
                    if not all(any(q[0] <= r[0] and q[1] <= r[1] and r[2] <= q[2] and r[3] <= q[3] for q in frames_R[n_]) for r in fact):
                        predict[n_] = predict.get(n_, []) + fact
                        new_val = True
                elif fact != [r for r in frames_was.get(n_, []) if r is not None]:
                    raise _Honestly(f'строка {n_}: рамка незатронутого мазка разошлась с прежней')
            if not new_val:
                break
            say(f'правка: рамки затронутого шире прежних — попытка {attempt + 2}')
        else:
            raise _Honestly('рамки затронутого не сошлись за 4 попытки')
        result = end_state if end_state is not None else load_state(end[0][1])
        if frame_to:
            rr = [r for r in D if r[2] > r[0] and r[3] > r[1]]
            if rr:
                numbers['_to'] = _frame(result['canvas'], (min(r[0] for r in rr), min(r[1] for r in rr),
                                                     max(r[2] for r in rr), max(r[3] for r in rr)))
        frame = _fold(result, state_res, D, dirty)
    except _Honestly as e:
        say(f'правка: {e} — честный повтор')
        if frame_to and end and end[0][1] is not None:     # «до» — весь лист с точки конца прежнего, пока она есть
            h0 = load_state(end[0][1])['canvas']
            numbers['_to'] = _frame(h0, (0, 0, h0.width, h0.height), 0)
        state_res, _ = honestly(str(e))
        numbers['time_'] = time.perf_counter() - t0
        numbers['share'] = numbers['recomputed'] / max(strokes_total, 1)
        return state_res, numbers, None
    frames = dict(frames_was)
    for n_ in list(frames):
        if n_ > s0 and (n_ not in analysis or analysis[n_][0] != 'stroke'):
            del frames[n_]
    for n_ in fixed_rows:
        frames.pop(n_, None)
    frames.update({n_: v for n_, v in ramki_n.items() if n_ is not None})
    for n_ in A - set(ramki_n):
        frames.pop(n_, None)
    result['line'] = state_res['line']
    result['stroke_boxes'] = frames
    if folder is not None:
        for row_iter, path, d_ in points_folders(folder):         # точки после правки — не этого журнала
            if row_iter >= f:
                _remove([path[:-4] + '.json', path])
        _write_point(folder, result['line'], {k_: v for k_, v in result.items() if k_ != 'stroke_boxes'}, hn[result['line']],
                        parameters, 'конец журнала (правка)')
        _write_frames(folder, hn, frames)
    area = _area(D, full_brush)
    numbers.update(recomputed=len(R), how='affected', base=s0, area=area, time_=time.perf_counter() - t0,
                 share=len(R) / max(strokes_total, 1))
    return result, numbers, frame


def _sdvig_stroki(zs, zn, scale):
    for k_ in STROKE:
        if k_ in zs and k_ in zn and len(zs[k_]) == len(zn[k_]) and zs[k_]:
            dx, dy = (zn[k_][0][0] - zs[k_][0][0]) * scale, (zn[k_][0][1] - zs[k_][0][1]) * scale
            return (int(math.floor(dx)), int(math.floor(dy))) if (dx or dy) else None
    return None


def _pass(journal_rows, base, s0, past, parameters, cores, frames_was):
    """Повтор правленого журнала с основы: мазки `мимо` — учтены, не положены. Ответ (состояние, рамки) или None —
    мягкой кисти ответ «есть ли в слое сырое» не виден вне рамок непосчитанного."""
    state = load_state(base[1]) if base else {}
    frames, skipped, doubt = {}, [], []
    analysis = {}

    def before(number, h_, brush, layer):
        if getattr(brush, 'border', 0.0) > 0.0 and brush.shape != 'palette_knife' and not doubt:
            h_._border()
            with_ = h_._layers.get(layer)
            w = None if with_ is None else with_._wetness
            if w is None:
                doubt.append(number)
                return
            wet_amount = np.array(w[0:h_.height, 0:h_.width]) > 0
            for k in skipped:
                for r in frames_was.get(k, []):
                    if r is not None:
                        wet_amount[r[1]:r[3], r[0]:r[2]] = False
            if not wet_amount.any():
                doubt.append(number)

    skipped.extend(sorted(past))       # консервативно: рамки всех непосчитанных мазков после основы
    state.update(frames=frames, past=past, before=before)
    p0.repeat(journal_rows, parameters['width'], parameters['height'], parameters['ground'], parameters['scale'],
                 parameters['preset'], parameters['seed'], state=state, start_val=s0 + 1, cores=cores)
    for k_ in ('frames', 'past', 'before'):
        state.pop(k_, None)
    if doubt:
        return None
    return state, frames


def _fold(result, state_res, D, dirty):
    """Холст конца прежнего журнала, в рамках затронутого — пересобранный; кисти, грязные от затронутого, — пересобранные;
    палитра, счётчики и сиды — пересборки (она шла по всем строкам)."""
    from .canvas import Layer
    hi, hp = result['canvas'], state_res['canvas']
    hp._border()
    if list(hi._layers) != list(hp._layers):
        raise _Honestly(f'слои разошлись: {list(hi._layers)} и {list(hp._layers)}')
    rr = [r for r in D if r[2] > r[0] and r[3] > r[1]]
    mask = None
    for name, sp in hp._layers.items():
        si = hi._layers[name]
        for field in Layer._ALL:
            a, b = getattr(si, field), getattr(sp, field)
            if b is None and a is None:
                continue
            if b is None or a is None:
                # массив по надобности (`пропуск`, `текучая`) заводит мазок, которому он нужен. Нет у пересборки, есть у
                # прежнего: его завели мазки вне пересчитанного (тогда вне затронутого он не пуст — берётся прежний, в
                # затронутом пуст) или только прежние затронутые (вне затронутого пуст — у полного повтора его нет).
                # Есть у пересборки, нет у прежнего: завели только затронутые — заводится пустым, в затронутом — новый.
                empty = Layer._EMPTY.get(field)
                if empty is None:
                    raise _Honestly(f'слой «{name}»: массив «{field}» есть только в одном холсте')
                shape = (a if b is None else b).shape[:2]
                if mask is None or mask.shape != shape:
                    mask = np.zeros(shape, bool)
                    for r in rr:
                        mask[max(r[1], 0):r[3], max(r[0], 0):r[2]] = True
                if b is None:
                    outside = np.asarray(a)[~mask]
                    if not (outside != empty).any():
                        setattr(si, field, None)              # завели только прежние затронутые: у полного повтора его нет
                        continue
                    for r in rr:
                        a[r[1]:r[3], r[0]:r[2]] = empty
                    continue
                a = hi._skip(si) if field == 'skip' else hi._runny(si)
            for r in rr:
                a[r[1]:r[3], r[0]:r[2]] = b[r[1]:r[3], r[0]:r[2]]
    for field in ('_replays', '_counter', '_stage', '_subject', '_mixes'):
        if field in hp.__dict__:
            setattr(hi, field, copy.deepcopy(hp.__dict__[field]))
    for key, k_ in state_res['cache'].items():
        my_key = ('cache', key[0], key[1], key[2] if len(key) > 2 else None)
        if my_key in dirty or key not in result['cache']:
            result['cache'][key] = k_
    for name, k_ in state_res.get('brushes', {}).items():
        if ('name', name) in dirty or name not in result.get('brushes', {}):
            result.setdefault('brushes', {})[name] = k_
    if not rr:
        return None
    return (min(r[0] for r in rr), min(r[1] for r in rr), max(r[2] for r in rr), max(r[3] for r in rr))


def _area(D, full_brush):
    if not D:
        return 0.0
    sh_, in_ = full_brush[2], full_brush[3]
    m = np.zeros((in_, sh_), bool)
    for r in D:
        m[max(int(r[1]), 0):int(r[3]), max(int(r[0]), 0):int(r[2])] = True
    return float(m.mean())


def _frame(h_, frame, field=16):
    """Холст в рамке (с полем, по холсту) со светом, sRGB uint8: (рамка с полем, картинка)."""
    from .eye import _kind
    x0, y0, x1, y1 = frame
    r = (max(x0 - field, 0), max(y0 - field, 0), min(x1 + field, h_.width), min(y1 + field, h_.height))
    return r, np.round(_kind(h_, r, True)).astype(np.uint8)


def to_after(until, became, path):
    """PNG «до | после» 1:1: до — (рамка, картинка) от `_кадр`, стало — холст после правки."""
    from .variants import _png
    r, a = until
    b = _frame(became, r, 0)[1]
    seam = np.full((a.shape[0], 4, 3), 255, np.uint8)
    _png(path, np.concatenate([a, seam, b], 1))
    return path


def fix(journal, out=None, folder=None, width=4800, height=3000, ground=(150, 141, 126), scale=1.0, preset=None,
            seed=0, cores=None, print_=None, path_png=None, **retouch):
    """Правка журнала-файла по фильтру и пересборка затронутого (шапка модуля). папка — точки повтора (без неё —
    `<out>.точки/`); out — PNG листа после правки. `**правка` — доводы `править_строки`. Ответ — `Правка`."""
    if folder is None:
        if out is None:
            raise ValueError('правка: нужна папка точек или out (точки — в <out>.точки/)')
        folder = os.path.splitext(out)[0] + '.points'
    with open(journal, encoding='utf-8') as f:
        old = f.readlines()
    new_cells, fixed_rows, what = fix_lines(old, **retouch)
    if not fixed_rows:
        raise ValueError(f'правка: под фильтр {what} не попал ни один мазок — журнал не тронут')
    if new_cells and not new_cells[-1].endswith('\n'):
        new_cells[-1] += '\n'
    new_cells.append(json.dumps({'note': 'правка задним числом', 'edit': what, 'lines': len(fixed_rows)}, ensure_ascii=False) + '\n')
    supply = _supply(journal)
    os.replace(journal, supply)
    with open(journal, 'w', encoding='utf-8') as f:
        f.writelines(new_cells)
    state_res, numbers, frame = rebuild(old, new_cells, folder, fixed_rows, width, height, ground, scale, preset, seed, cores, print_,
                                     frame_to=bool(path_png))
    state_res.pop('stroke_boxes', None)
    until = numbers.pop('_to', None)
    response = Fix(numbers, supply=supply, journal=journal, fixed_rows=fixed_rows)
    response['frame'] = frame
    if out:
        state_res['canvas'].png(out)
    if until is not None:
        response['path'] = to_after(until, state_res['canvas'], path_png)
    response['state'] = state_res
    return response


def _transfer(h_, hp):
    """Честный повтор живого холста: поля слоёв, слои и счёт повтора `хп` — в холст `х` (на месте: его процессы и
    общая память те же)."""
    from .canvas import Layer, _to_common
    h_._border(writing=True)
    hp._border()
    shared = h_.__dict__.get('_core_count', 1) != 1
    layers = {}
    for name, sp in hp._layers.items():
        si = h_._layers.get(name)
        if si is None:
            si = sp
            if shared:
                for field in Layer._ALL:
                    setattr(si, field, _to_common(getattr(si, field)))
        else:
            for field in Layer._ALL:
                a, b = getattr(si, field), getattr(sp, field)
                if b is None:
                    setattr(si, field, None)
                elif a is None or a.shape != b.shape:
                    setattr(si, field, _to_common(b) if shared else b)
                else:
                    a[...] = np.asarray(b)
        layers[name] = si
    h_._layers = layers
    for field in ('_replays', '_counter', '_stage', '_subject', '_mixes', '_bands'):
        if field in hp.__dict__:
            setattr(h_, field, copy.deepcopy(hp.__dict__[field]))
        else:
            h_.__dict__.pop(field, None)


def fix_canvas(h_, cores=None, path_png=None, print_=None, **retouch):
    """`Холст.править`: правка журнала живого холста (`журнал=`) по фильтру и пересборка затронутого на нём самом.
    Рамки мазков холст помнит сам по номеру строки журнала; основа — чистый холст (точек нет), мазки вне затронутого
    только учитываются. Кисти пользователя — те же объекты: что на них после правки, — как в полном повторе."""
    zh_ = getattr(h_, 'journal', None)
    if zh_ is None:
        raise ValueError('править: у холста нет журнала — правка идёт по нему (Холст(…, журнал=путь)); '
                         'журнал-файл — python -m кисть.задним')
    if h_.__dict__.get('_only_in') is not None:
        raise ValueError('править: в куске `варианты` нельзя — править до варианты или после взять')
    h_._border(writing=True)
    zh_._f_.flush()
    with open(zh_.path, encoding='utf-8') as f:
        old = f.readlines()
    new_cells, fixed_rows, what = fix_lines(old, **retouch)
    if not fixed_rows:
        raise ValueError(f'править: под фильтр {what} не попал ни один мазок — журнал не тронут')
    if new_cells and not new_cells[-1].endswith('\n'):
        new_cells[-1] += '\n'
    new_cells.append(json.dumps({'note': 'правка задним числом', 'edit': what, 'lines': len(fixed_rows)}, ensure_ascii=False) + '\n')
    brushes = {z_[1]: z_[0] for z_ in zh_.brushes.values()}
    end = {'canvas': h_, 'cache': {}, 'brushes': dict(brushes), 'scale': 1.0, 'seed': 0, 'preset': None,
             'line': _end_lines(old)}
    frames = {n_: v for n_, v in h_.__dict__.get('_frames', {}).items() if isinstance(n_, int)}
    until = None
    state_res, numbers, frame = rebuild(old, new_cells, None, fixed_rows, h_.full_width, h_.full_height, h_.ground_srgb, 1.0,
                                     None, 0, cores, print_, end_state=end, frames=frames, frame_to=bool(path_png))
    if state_res is not end:                             # честный повтор: его холст — в этот
        if path_png:
            until = _frame(h_, (0, 0, h_.width, h_.height), 0)
        _transfer(h_, state_res['canvas'])
    for name, k_ in state_res.get('brushes', {}).items():      # кисти пользователя — те же объекты, с тем, что на них теперь
        my_brush = brushes.get(name)
        if my_brush is not None and k_ is not my_brush:
            k_._left, k_._picked                       # чтение досчитывает мазки кисти на ядрах
            for field in {p_ for p_ in (*k_.__dict__, *my_brush.__dict__) if p_.startswith('_')}:      # грязь, краска, набор — как лежат
                if field in k_.__dict__:
                    my_brush.__dict__[field] = k_.__dict__[field]
                else:
                    my_brush.__dict__.pop(field, None)
    h_._frames = {n_: v for n_, v in state_res.get('stroke_boxes', {}).items() if n_ is not None}
    h_.__dict__.pop('_mark', None)
    h_._snapshots = []                                    # снимки до правки — не этого журнала
    h_.__dict__['_fixes'] = h_.__dict__.get('_fixes', 0) + 1
    supply = _supply(zh_.path)
    zh_._f_.close()
    os.replace(zh_.path, supply)
    with open(zh_.path, 'w', encoding='utf-8') as f:
        f.writelines(new_cells)
    zh_._f_ = open(zh_.path, 'r+b')
    zh_._f_.seek(0, os.SEEK_END)
    zh_.line_count = len(new_cells)
    if numbers.get('_to') is not None:
        until = numbers.pop('_to')
    numbers.pop('_to', None)
    response = Fix(numbers, supply=supply, journal=zh_.path, fixed_rows=fixed_rows)
    response['frame'] = frame
    if path_png and until is not None:
        response['path'] = to_after(until, h_, path_png)
    return response


def main(argv=None):
    p_ = argparse.ArgumentParser(prog='python -m кисть.задним', description='Правка журнала задним числом и пересборка затронутого.')
    p_.add_argument('journal')
    p_.add_argument('--out', required=True, help='PNG листа; точки повтора — <out>.точки/')
    p_.add_argument('--checkpoints', default=None)
    p_.add_argument('--lines'); p_.add_argument('--layer'); p_.add_argument('--stage'); p_.add_argument('--object')
    p_.add_argument('--swatch'); p_.add_argument('--area', nargs=4, type=float)
    p_.add_argument('--delete', action='store_true'); p_.add_argument('--color', nargs=3, type=float)
    p_.add_argument('--set-swatch'); p_.add_argument('--dL', type=float, default=0.0); p_.add_argument('--dC', type=float, default=0.0)
    p_.add_argument('--dh', type=float, default=0.0); p_.add_argument('--warmer', type=float, default=0.0)
    p_.add_argument('--move', nargs=2, type=float); p_.add_argument('--load'); p_.add_argument('--pressure', type=float)
    p_.add_argument('--pressure-mul', type=float); p_.add_argument('--size', type=float)
    p_.add_argument('--scale', type=float, default=1.0); p_.add_argument('--preset'); p_.add_argument('--seed', type=int, default=0)
    p_.add_argument('--cores', type=int); p_.add_argument('--before-after', default=None, help='PNG «до | после» по рамке затронутого')
    but_ = p_.parse_args(argv)
    load = but_.load
    if load is not None:
        try:
            load = float(load)
        except ValueError:
            pass
    response = fix(but_.journal, out=but_.out, folder=but_.checkpoints, scale=but_.scale, preset=but_.preset, seed=but_.seed, cores=but_.cores,
                    path_png=but_.before_after, print_=lambda s: print(s, file=sys.stderr),
                    stroki_s=but_.lines, layer=but_.layer, stage=but_.stage, subject=but_.object, mix=but_.swatch, region=but_.area,
                    delete=but_.delete, color=but_.color, novyi_zames=but_.set_swatch, dL=but_.dL, dC=but_.dC, dh=but_.dh, warmer=but_.warmer,
                    sdvig=but_.move, load=load, pressure=but_.pressure, nazhim_v=but_.pressure_mul, width=but_.size)
    print(response)


if __name__ == '__main__':
    main()
