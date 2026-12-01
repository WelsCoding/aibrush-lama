"""K-3, A-7: an edit of the journal after the fact — by a filter, with one command — and a rebuild of only what is
touched.

    python -m brush.retroactive journal.jsonl --out sheet.png [filter] [edit]

The filter (all together — 'and'): `--lines 4-200`, `--layer`, `--stage`, `--object`, `--swatch` (a mix), `--area x0 y0 x1
y1` (a point of the path of a pass inside the rectangle, px of the journal). The edit: `--delete`; `--color r g b`,
`--set-swatch name`, `--dL`, `--dC`, `--dh` (degrees), `--warmer` (b OKLab +), `--move dx dy`, `--load`, `--pressure`,
`--pressure-mul`, `--size`. The previous journal — next to it, `<journal>.until_edit` (`.2`, …); a deleted row becomes a note
{"note": …, "deleted": row} (the row numbers and the seeds of the rest are the same), at the end of the journal — a note
about the edit.

The rebuild. A pass reads and writes the canvas only in its own frame (`cores.py`); the frames of the passes are written by
the replay (`repeat`, `<out>.points/frames.json`). Touched — the edited rows and everything later that depends on them by a
chain: a frame crosses the frame of a touched one (at an edited row — the previous one and the new one), a brush carries
what a touched pass picked (without a wipe between them), a drying or a wetting by an edited row — its area. So that the
touched lies as in a full replay, the passes it depends on are laid too (earlier than it, a frame crosses or the brush is
the same) — 'recounted'; the rest of the passes are only taken into account (the seed, the counter, the layer) and are not
counted. The base — a checkpoint before the first edited row (if there is none — a clean canvas). The result — the canvas of
the end of the previous journal, within the frames of the touched — rebuilt. For a soft brush, which asks whether there is
wet in the layer, the answer is checked: not visible outside what is not counted — an honest replay. If it did not work out
(no end point or frames, tape, the knife and a removal, an edit of a mark, the canvas or the layers, a frame diverged) — an
honest replay from the nearest point (`repeat`), said in the answer. The result is bit for bit the same as a full replay of
the edited journal."""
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
ALMOST_ALL = 0.9          # the share of the passes after the base at which rebuilding the touched is dearer than an honest replay


class Fix(dict):
    """The answer of an edit: 'fixed_report' (rows), 'recomputed' (passes), 'all_total' (after the base), 'share' (of the
    recounted out of all the passes of the journal), 'area' (the share of the sheet under the touched), 'time_' in s, 'how'
    ('affected' or 'an honest replay: why'), 'base' (the row of the point or 0), 'frame' (x0, y0, x1, y1 of the touched),
    'path' — a PNG 'before | after' 1:1."""

    def __str__(self):
        d_ = self
        return (f'edit: rows edited {d_["fixed_report"]}, recounted {d_["recomputed"]} of {d_["all_total"]} passes '
                f'({100 * d_["share"]:.1f} %), the area {100 * d_["area"]:.1f} % of the sheet, {d_["time_"]:.1f} s; '
                f'{d_["how"]}; the base — row {d_["base"]}') + (f'; before | after: {d_["path"]}' if d_.get('path') else '')


# ------------------------------------------------------------------ the edit of rows by a filter
def _shift_tone(rgb, dL=0.0, dC=0.0, dh=0.0, warmer=0.0):
    from .eye import oklab, from_oklab
    L, a, b = oklab(np.asarray(rgb[:3], np.float64))
    C, h = math.hypot(a, b), math.atan2(b, a) + math.radians(dh)
    C = max(C + dC, 0.0)
    lab = np.array([min(max(L + dL, 0.0), 1.0), C * math.cos(h), C * math.sin(h) + warmer])
    return [round(float(v), 2) for v in from_oklab(lab)]


def _in_region(z_, region, scale=1.0):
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
                   color=None, new_swatch=None, dL=0.0, dC=0.0, dh=0.0, warmer=0.0, shift=None, load=None,
                   pressure=None, nazhim_v=None, width=None):
    """The edit of the rows of a journal (a list of lines) at the passes by a filter. The answer — (the new lines, the
    numbers of the edited ones, the description). A pass — a row with "ctrl", "points" or "core"; the filter — a range of
    rows ("4-200" or (4, 200)), the layer, the stage and the object (without one's own fields — from the mark above), a mix
    ("swatch"), an area (a point of the path inside). The tone (dL, dC — OKLab, dh — °, warmer — b OKLab) at a pass with a
    mix — from the colour of the mix at its place of the journal, the mix is taken off."""
    range_ = _lines_range(stroki_s)
    if not any([delete, color is not None, new_swatch, dL, dC, dh, warmer, shift, load is not None, pressure is not None,
                nazhim_v is not None, width is not None]):
        raise ValueError('edit: it is not said what to edit (delete, colour, mix, dL/dC/dh/warmer, a shift, the load, the pressure, the width)')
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
        if region is not None and not _in_region(z_, region):
            continue
        was = dict(z_)
        if delete:
            z_ = {'note': 'an edit after the fact: the pass is deleted', 'deleted': was}
        else:
            if color is not None:
                z_.pop('colors', None)
                z_.pop('swatch', None)
                z_['color'] = [float(v) for v in color]
            if new_swatch is not None:
                z_['swatch'] = str(new_swatch)
            if dL or dC or dh or warmer:
                if isinstance(z_.get('swatch'), str):
                    if z_['swatch'] not in mixes:
                        raise ValueError(f'edit, row {number}: the mix {z_["swatch"]} is not set up above')
                    z_['color'] = [float(v) for v in np.asarray(mixes[z_['swatch']], float)[:3]]
                    del z_['swatch']
                if 'swatch' in z_:
                    raise ValueError(f'edit, row {number}: the tone of a picking with mixes — edit the mixes')
                if 'colors' in z_:
                    z_['colors'] = [[_shift_tone(c[0], dL, dC, dh, warmer), c[1]] if isinstance(c[0], (list, tuple))
                                   else _shift_tone(c[:3], dL, dC, dh, warmer) + list(c[3:]) for c in z_['colors']]
                elif 'color' in z_:
                    z_['color'] = _shift_tone(z_['color'], dL, dC, dh, warmer)
                else:
                    raise ValueError(f'edit, row {number}: the pass has no colour (the paint of the brush) — the tone cannot be shifted')
            if shift is not None:
                for k_ in STROKE:
                    if k_ in z_:
                        z_[k_] = [[round(p[0] + shift[0], 4), round(p[1] + shift[1], 4)] + list(p[2:]) for p in z_[k_]]
            if load is not None:
                z_['load'] = load
            if pressure is not None:
                if 'ctrl' not in z_:
                    raise ValueError(f'edit, row {number}: the pressure as a number — at a pass with "ctrl"; at the points — pressure_mul (a factor)')
                z_['pressure'] = float(pressure)
            if nazhim_v is not None:
                if 'ctrl' in z_:
                    z_['pressure'] = round(min(float(z_.get('pressure', 0.85)) * nazhim_v, 1.0), 6)
                for k_ in ('points', 'core'):
                    if k_ in z_:
                        z_[k_] = [list(p[:2]) + [round(min(max(p[2] * nazhim_v, 0.0), 1.0), 6)] + list(p[3:]) for p in z_[k_]]
            if width is not None:
                if isinstance(z_.get('brush'), str):
                    raise ValueError(f'edit, row {number}: the width of a named brush — in its "def" row')
                z_['size'] = float(width)
        if z_ != was:
            if load is not None or pressure is not None or nazhim_v is not None or width is not None:
                z_.pop('lines', None)                         # K-14b: the lines of the tufts of the pass are taken off before the edit — with a new pressure they are different; the mirror will take the pass whole
            new_cells[number - 1] = json.dumps(z_, ensure_ascii=False, separators=(',', ':')) + ('\n' if line.endswith('\n') else '')
            fixed_report.append(number)
    what = {k_: v for k_, v in dict(journal_rows=stroki_s, layer=layer, stage=stage, subject=subject, mix=mix, region=region,
                                 delete=delete or None, color=color, new_swatch=new_swatch, dL=dL or None, dC=dC or None,
                                 dh=dh or None, warmer=warmer or None, shift=shift, load=load, pressure=pressure,
                                 nazhim_v=nazhim_v, width=width).items() if v is not None}
    return new_cells, fixed_report, what


def _supply(path):
    for i in range(1, 1000):
        z_ = f'{path}.until_edit' + ('' if i == 1 else f'.{i}')
        if not os.path.exists(z_):
            return z_
    raise RuntimeError(f'{path}: more than 999 previous journals')


# ------------------------------------------------------------------ the dependence of passes
def _crosses(r, frames):
    return any(q[0] < r[2] and q[2] > r[0] and q[1] < r[3] and q[3] > r[1] for q in frames)


def _analysis(journal_rows, start_val, preset, scale):
    """The rows after the base: the number -> (the kind, the key of the brush, whether it wipes, the entry)."""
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
            # a brush row: only "wipe" and "dirt" throw away what is picked off the canvas (the look and the picking — not)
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
    for number, (kind, key, wipes, z_) in list(response.items()):      # live paint: a wipe of dirt does not touch the supply
        if kind in ('stroke', 'brush') and key[0] == 'name' and key[1] in live_ones:
            response[number] = (kind, key, False, z_)
    return response


def _affected(analysis, fixed_rows, frames_was, predict, full_brush, scale=1.0):
    """Forward along the journal: the touched passes (numbers), the area of the touched (frames), the brushes dirty to the
    end."""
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
    """Back along the journal: what else to lay so that the touched lie as in a full replay (the frames and the brushes
    earlier than them)."""
    R, N, needed = set(), [], set()
    for number in sorted(analysis, reverse=True):
        kind, key, wipes, z_ = analysis[number]
        if kind == 'brush':
            if wipes:
                needed.discard(key)
            continue
        if kind == 'removed':                  # a deleted pass: under its previous frame — what lay before it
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


# ------------------------------------------------------------------ the rebuild
def _parameters(width, height, ground, scale, preset, seed):
    return {'physics': PHYSICS, 'width': width, 'height': height, 'ground': [float(v) for v in ground],
            'scale': float(scale), 'preset': preset, 'seed': int(seed), 'selection': None}


def _end_lines(journal_rows):
    return max((i for i, with_ in enumerate(journal_rows, 1) if with_.strip() and not with_.strip().startswith('#')), default=0)


class _Honestly(Exception):
    pass


def rebuild(old, new_cells, folder, fixed_rows, width=4800, height=3000, ground=(150, 141, 126), scale=1.0,
                preset=None, seed=0, cores=None, print_=None, end_state=None, frames=None, frame_to=False):
    """Rebuild the edited journal (`new_cells` — the lines) after `old`: the touched — over the canvas of the end of the
    previous one, the end point and the frames — into `folder`. A living canvas (`folder` None): the end of the previous —
    `end_state` (the state of the replay: 'canvas', 'of_brush', …), the frames of its passes — `frames`, the base — a clean
    canvas, no points. `frame_to` — into the numbers of '_to': (the frame, the picture) of the canvas before the edit by
    the frame of the touched with a field of 16 px. The answer — (the state of the end, a dict of numbers, the frame of
    the touched or None); the frames of the passes of the edited journal — in the state, 'stroke_boxes'."""
    t0 = time.perf_counter()
    say = print_ or (lambda s: None)
    hs, hn = _hashes_str(old), _hashes_str(new_cells)
    parameters = _parameters(width, height, ground, scale, preset, seed)
    fixed_rows = sorted(set(fixed_rows))
    f = fixed_rows[0] if fixed_rows else len(new_cells) + 1
    strokes_total = sum(1 for with_ in new_cells if any(f'"{k_}"' in with_ for k_ in STROKE) and '"note"' not in with_)
    numbers = {'fixed_report': len(fixed_rows), 'all_total': strokes_total}

    def honestly(why):
        if folder is None:                # a living canvas: a replay of the edited journal entirely, the frames — on the way
            state_dict = {'frames': {}}
            p0.repeat(new_cells, width, height, ground, scale, preset, seed, state=state_dict, cores=cores)
            state_dict['stroke_boxes'] = state_dict.pop('frames')
            start_val = 1
        else:
            h_, n, state_dict, start_val = assemble(new_cells, folder, width, height, ground, scale, preset, seed, continue_=True, cores=cores)
        numbers.update(recomputed=sum(1 for i, with_ in enumerate(new_cells, 1) if i >= start_val and any(f'"{k_}"' in with_ for k_ in STROKE)
                                     and '"note"' not in with_),
                     how=f'an honest replay: {why}', base=start_val - 1, area=1.0)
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
            raise _Honestly('there is no point of the end of the previous journal (replay it with points)')
        analysis = _analysis(new_cells, s0 + 1, preset, scale)
        was = _analysis(old, s0 + 1, preset, scale)
        for number, d_ in list(analysis.items()) + list(was.items()):
            if d_[0] == 'border' or (d_[0] in ('mark', 'canvas') and number in fixed_rows):
                what_ = 'tape, layers, the knife or a removal' if d_[0] == 'border' else 'an edit of a mark or of the canvas'
                raise _Honestly(f'row {number}: {what_} — the dependence is not by frames')
        frames_was = dict(frames) if folder is None else _read_frames(folder, hs)
        no = [n_ for n_, d_ in was.items() if d_[0] == 'stroke' and n_ not in frames_was]
        if no:
            raise _Honestly(f'the frames of the previous replay are not there at {len(no)} passes (row {no[0]}) — '
                          + ('the canvas was taken from .npz or the passes lay past this canvas' if folder is None else
                             'a replay with points writes them'))
        header = next((json.loads(with_) for with_ in new_cells if '"canvas"' in with_ and not with_.strip().startswith('#')), {})
        sh_, in_ = header.get('canvas', (width, height))
        full_brush = (0, 0, int(sh_ * scale), int(in_ * scale))
        for n_ in fixed_rows:                                   # a deleted pass — its previous frame and brush
            if n_ in was and was[n_][0] == 'stroke' and analysis.get(n_, ('',))[0] != 'stroke':
                analysis[n_] = ('removed',) + was[n_][1:]
        predict = {}
        for n_ in fixed_rows:
            if n_ in analysis and analysis[n_][0] == 'stroke':
                rr = [r for r in frames_was.get(n_, []) if r is not None]
                zn, zs = analysis[n_][3], was.get(n_, (None,) * 4)[3] or {}
                sd = _shift_row(zs, zn, scale)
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
                raise _Honestly(f'almost everything is touched ({len(R)} passes of {len(R) + len(past)} after the base) — an honest '
                              'replay is cheaper than a pass with splicing')
            response = _pass(new_cells, base, s0, past, parameters, cores, frames_was)
            if response is None:
                raise _Honestly('a soft brush does not see the wet layer outside what is not counted')
            state_res, ramki_n = response
            new_val = False
            for n_ in R:
                fact = [r for r in ramki_n.get(n_, []) if r is not None]
                if n_ in A:
                    if not all(any(q[0] <= r[0] and q[1] <= r[1] and r[2] <= q[2] and r[3] <= q[3] for q in frames_R[n_]) for r in fact):
                        predict[n_] = predict.get(n_, []) + fact
                        new_val = True
                elif fact != [r for r in frames_was.get(n_, []) if r is not None]:
                    raise _Honestly(f'row {n_}: the frame of an untouched pass has diverged from the previous one')
            if not new_val:
                break
            say(f'edit: the frames of the touched are wider than the previous ones — attempt {attempt + 2}')
        else:
            raise _Honestly('the frames of the touched did not come together in 4 attempts')
        result = end_state if end_state is not None else load_state(end[0][1])
        if frame_to:
            rr = [r for r in D if r[2] > r[0] and r[3] > r[1]]
            if rr:
                numbers['_to'] = _frame(result['canvas'], (min(r[0] for r in rr), min(r[1] for r in rr),
                                                     max(r[2] for r in rr), max(r[3] for r in rr)))
        frame = _fold(result, state_res, D, dirty)
    except _Honestly as e:
        say(f'edit: {e} — an honest replay')
        if frame_to and end and end[0][1] is not None:     # 'before' — the whole sheet from the point of the end of the previous one, while it is there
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
        for row_iter, path, d_ in points_folders(folder):         # the points after the edit — not of this journal
            if row_iter >= f:
                _remove([path[:-4] + '.json', path])
        _write_point(folder, result['line'], {k_: v for k_, v in result.items() if k_ != 'stroke_boxes'}, hn[result['line']],
                        parameters, 'the end of the journal (an edit)')
        _write_frames(folder, hn, frames)
    area = _area(D, full_brush)
    numbers.update(recomputed=len(R), how='affected', base=s0, area=area, time_=time.perf_counter() - t0,
                 share=len(R) / max(strokes_total, 1))
    return result, numbers, frame


def _shift_row(zs, zn, scale):
    for k_ in STROKE:
        if k_ in zs and k_ in zn and len(zs[k_]) == len(zn[k_]) and zs[k_]:
            dx, dy = (zn[k_][0][0] - zs[k_][0][0]) * scale, (zn[k_][0][1] - zs[k_][0][1]) * scale
            return (int(math.floor(dx)), int(math.floor(dy))) if (dx or dy) else None
    return None


def _pass(journal_rows, base, s0, past, parameters, cores, frames_was):
    """A replay of the edited journal from the base: the passes `past` — taken into account, not laid. The answer (the
    state, the frames) or None — at a soft brush the answer 'is there wet in the layer' is not visible outside the frames of
    what is not counted."""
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

    skipped.extend(sorted(past))       # conservatively: the frames of all the passes not counted after the base
    state.update(frames=frames, past=past, before=before)
    p0.repeat(journal_rows, parameters['width'], parameters['height'], parameters['ground'], parameters['scale'],
                 parameters['preset'], parameters['seed'], state=state, start_val=s0 + 1, cores=cores)
    for k_ in ('frames', 'past', 'before'):
        state.pop(k_, None)
    if doubt:
        return None
    return state, frames


def _fold(result, state_res, D, dirty):
    """The canvas of the end of the previous journal, within the frames of the touched — rebuilt; the brushes dirty from the
    touched — rebuilt; the palette, the counters and the seeds — of the rebuild (it went over all the rows)."""
    from .canvas import Layer
    hi, hp = result['canvas'], state_res['canvas']
    hp._border()
    if list(hi._layers) != list(hp._layers):
        raise _Honestly(f'the layers have diverged: {list(hi._layers)} and {list(hp._layers)}')
    rr = [r for r in D if r[2] > r[0] and r[3] > r[1]]
    mask = None
    for name, sp in hp._layers.items():
        si = hi._layers[name]
        for field in Layer._ALL:
            a, b = getattr(si, field), getattr(sp, field)
            if b is None and a is None:
                continue
            if b is None or a is None:
                # an array made as needed (`skip`, `runny`) is made by the pass that needs it. Not there at the rebuild but there
                # at the previous one: the passes outside the recounted made it (then outside the touched it is not empty — the
                # previous one is taken, in the touched it is empty) or only the previous touched ones did (empty outside the
                # touched — a full replay does not have it). There at the rebuild but not at the previous one: only the touched
                # made it — it is made empty, in the touched — a new one.
                empty = Layer._EMPTY.get(field)
                if empty is None:
                    raise _Honestly(f'the layer «{name}»: the array «{field}» is there in only one canvas')
                shape = (a if b is None else b).shape[:2]
                if mask is None or mask.shape != shape:
                    mask = np.zeros(shape, bool)
                    for r in rr:
                        mask[max(r[1], 0):r[3], max(r[0], 0):r[2]] = True
                if b is None:
                    outside = np.asarray(a)[~mask]
                    if not (outside != empty).any():
                        setattr(si, field, None)              # only the previous touched ones made it: a full replay does not have it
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
    """The canvas in a frame (with a field, by the canvas) with light, sRGB uint8: (the frame with the field, the
    picture)."""
    from .eye import _kind
    x0, y0, x1, y1 = frame
    r = (max(x0 - field, 0), max(y0 - field, 0), min(x1 + field, h_.width), min(y1 + field, h_.height))
    return r, np.round(_kind(h_, r, True)).astype(np.uint8)


def to_after(until, became, path):
    """A PNG 'before | after' 1:1: before — (the frame, the picture) from `_frame`, after — the canvas after the edit."""
    from .variants import _png
    r, a = until
    b = _frame(became, r, 0)[1]
    seam = np.full((a.shape[0], 4, 3), 255, np.uint8)
    _png(path, np.concatenate([a, seam, b], 1))
    return path


def fix(journal, out=None, folder=None, width=4800, height=3000, ground=(150, 141, 126), scale=1.0, preset=None,
            seed=0, cores=None, print_=None, path_png=None, **retouch):
    """An edit of a journal file by a filter and a rebuild of the touched (the header of the module). `folder` — the points
    of the replay (without it — `<out>.points/`); `out` — a PNG of the sheet after the edit. `**retouch` — the arguments
    of `fix_lines`. The answer — `Fix`."""
    if folder is None:
        if out is None:
            raise ValueError('edit: a folder of points or out is needed (the points — in <out>.points/)')
        folder = os.path.splitext(out)[0] + '.points'
    with open(journal, encoding='utf-8') as f:
        old = f.readlines()
    new_cells, fixed_rows, what = fix_lines(old, **retouch)
    if not fixed_rows:
        raise ValueError(f'edit: not a single pass fell under the filter {what} — the journal is not touched')
    if new_cells and not new_cells[-1].endswith('\n'):
        new_cells[-1] += '\n'
    new_cells.append(json.dumps({'note': 'an edit after the fact', 'edit': what, 'lines': len(fixed_rows)}, ensure_ascii=False) + '\n')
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
    """An honest replay of a living canvas: the fields of the layers, the layers and the count of the replay `hp` — into the
    canvas `h_` (in place: its processes and the shared memory are the same)."""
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
    """`Canvas.fix`: an edit of the journal of a living canvas (`journal=`) by a filter and a rebuild of the touched on it
    itself. The canvas remembers the frames of the passes by the number of the row of the journal; the base — a clean canvas
    (no points), the passes outside the touched are only taken into account. The brushes of the user — the same objects:
    what is on them after the edit — as in a full replay."""
    zh_ = getattr(h_, 'journal', None)
    if zh_ is None:
        raise ValueError('fix: the canvas has no journal — the edit goes by it (Canvas(…, journal=path)); '
                         'a journal file — python -m brush.retroactive')
    if h_.__dict__.get('_only_in') is not None:
        raise ValueError('fix: not inside a `variants` piece — edit before the variants or take one after')
    h_._border(writing=True)
    zh_._f_.flush()
    with open(zh_.path, encoding='utf-8') as f:
        old = f.readlines()
    new_cells, fixed_rows, what = fix_lines(old, **retouch)
    if not fixed_rows:
        raise ValueError(f'fix: not a single pass fell under the filter {what} — the journal is not touched')
    if new_cells and not new_cells[-1].endswith('\n'):
        new_cells[-1] += '\n'
    new_cells.append(json.dumps({'note': 'an edit after the fact', 'edit': what, 'lines': len(fixed_rows)}, ensure_ascii=False) + '\n')
    brushes = {z_[1]: z_[0] for z_ in zh_.brushes.values()}
    end = {'canvas': h_, 'cache': {}, 'brushes': dict(brushes), 'scale': 1.0, 'seed': 0, 'preset': None,
             'line': _end_lines(old)}
    frames = {n_: v for n_, v in h_.__dict__.get('_frames', {}).items() if isinstance(n_, int)}
    until = None
    state_res, numbers, frame = rebuild(old, new_cells, None, fixed_rows, h_.full_width, h_.full_height, h_.ground_srgb, 1.0,
                                     None, 0, cores, print_, end_state=end, frames=frames, frame_to=bool(path_png))
    if state_res is not end:                             # an honest replay: its canvas — into this one
        if path_png:
            until = _frame(h_, (0, 0, h_.width, h_.height), 0)
        _transfer(h_, state_res['canvas'])
    for name, k_ in state_res.get('brushes', {}).items():      # the brushes of the user — the same objects, with what is on them now
        my_brush = brushes.get(name)
        if my_brush is not None and k_ is not my_brush:
            k_._left, k_._picked                       # reading counts up the passes of the brush on the cores
            for field in {p_ for p_ in (*k_.__dict__, *my_brush.__dict__) if p_.startswith('_')}:      # the dirt, the paint, the picking — as they lie
                if field in k_.__dict__:
                    my_brush.__dict__[field] = k_.__dict__[field]
                else:
                    my_brush.__dict__.pop(field, None)
    h_._frames = {n_: v for n_, v in state_res.get('stroke_boxes', {}).items() if n_ is not None}
    h_.__dict__.pop('_mark', None)
    h_._snapshots = []                                    # the snapshots before the edit — not of this journal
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
    p_ = argparse.ArgumentParser(prog='python -m brush.retroactive', description='An edit of the journal after the fact and a rebuild of the touched.')
    p_.add_argument('journal')
    p_.add_argument('--out', required=True, help='a PNG of the sheet; the points of the replay — <out>.points/')
    p_.add_argument('--checkpoints', default=None)
    p_.add_argument('--lines'); p_.add_argument('--layer'); p_.add_argument('--stage'); p_.add_argument('--object')
    p_.add_argument('--swatch'); p_.add_argument('--area', nargs=4, type=float)
    p_.add_argument('--delete', action='store_true'); p_.add_argument('--color', nargs=3, type=float)
    p_.add_argument('--set-swatch'); p_.add_argument('--dL', type=float, default=0.0); p_.add_argument('--dC', type=float, default=0.0)
    p_.add_argument('--dh', type=float, default=0.0); p_.add_argument('--warmer', type=float, default=0.0)
    p_.add_argument('--move', nargs=2, type=float); p_.add_argument('--load'); p_.add_argument('--pressure', type=float)
    p_.add_argument('--pressure-mul', type=float); p_.add_argument('--size', type=float)
    p_.add_argument('--scale', type=float, default=1.0); p_.add_argument('--preset'); p_.add_argument('--seed', type=int, default=0)
    p_.add_argument('--cores', type=int); p_.add_argument('--before-after', default=None, help="a PNG 'before | after' by the frame of the touched")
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
                    delete=but_.delete, color=but_.color, new_swatch=but_.set_swatch, dL=but_.dL, dC=but_.dC, dh=but_.dh, warmer=but_.warmer,
                    shift=but_.move, load=load, pressure=but_.pressure, nazhim_v=but_.pressure_mul, width=but_.size)
    print(response)


if __name__ == '__main__':
    main()
