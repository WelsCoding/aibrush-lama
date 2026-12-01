"""2g, K-2: the variants of a piece — several attempts at one place at once, in several processes; the chosen one goes
into the canvas and the journal with its own passes, as if the piece had been written straight into the canvas.

`h.variants(piece, n, region)`: the function `piece(section, i)` lays passes on a copy of the section `region`
(`Canvas.section`); n copies are counted in branch processes (fork; no more than the cores of the canvas and 16), each —
with its own number i, on the canvas as it was at the call. The answer — n `Variant`: `picture` (linear, as
`Canvas.picture`, — the section `region`) and `response` (what `piece` returned). `h.take(variant)` lays the chosen one:
the fields of the layers of the region (`fit`), the rows of the journal that the piece would have written (the same
bytes), what became of the brushes (what was picked, what was picked up — and in the journal the brush remembers the
same), the counter and the seeds. The other variants are forgotten. A replay of the journal after `take` — the same `.npz`
as of the canvas.

Why this is the same as writing straight: a pass reads and writes the canvas only in its own frame (`cores.py`); the frame
of every pass of the piece is checked against the region (it went out — the error `variants` with a hint), and the section
carries the answer 'is there wet in the layer outside the section' (a soft brush, `Canvas.section`). A branch starts from
what the parent had at the call: the brushes, the journal (by a copy in memory), the seeds; what the piece changed in the
brushes the branch learns by comparing all the brushes of the process before and after the piece.

Between `variants` and `take` do not touch the canvas: an edit of the canvas (a pass, a drying, a rollback, `fit`…) makes
the variants invalid — `take` will say so. Do not touch the brushes between them either (pick, wipe): `take` will give them
back what was there after the piece.

M-8: `h.variants(…, to_folder='variants/figure')` — every variant also onto disk, into `<folder>/<i>/`: `variant.pkl` (the
fields of the layers of the region, the rows of the journal, the counter and the seeds, the response, the words),
`picture.png` (sRGB 8 bit of the region — for the eyes), `journal.jsonl` (the rows of the piece, as they will lie in the
journal), `variant.json` (what a human and a model are to read); in `<folder>/` — `nearby.png` (the canvas now and all the
variants as one sheet) and `variants.json` (the imprint of the canvas). The choice — in another process:
`h = Canvas.load(<the same .npz>, journal=<the same journal>)`, `h.take('<folder>/<i>')` — the same as piece(h, i) would
have given straight into this canvas: the pixels, the rows of the journal, the `.npz` byte for byte. Not the same canvas
(the imprint: the size, the ground, the grain, the seed, the counter, the stage and the object, the replays, the fields of
the layers in the region and the wet outside it) or the journal not in the same place — a ValueError saying what is wrong.
The variant does not touch the brushes of another process: the piece for the disk makes or picks its own brushes
(the dirt and the paint that were on the brushes before the piece do not travel into another process; in the journal of
the variant they are — with their own rows, the replay is true). The journal of the variant on disk writes the brushes
anew (the `def` rows), as after `load`: so the bytes are the same as of the piece straight in a loaded canvas;
`take(vv[i])` in the same process lays the same rows.

S-1: `variant.pkl` from disk is read by `unpacking.read` — no code from the file is executed, the folder can be someone
else's; something in the file that is not the data of the engine — a ValueError saying which name. `take(path,
own_paint=True)` — an ordinary pickle, for one's own folder with one's own class in the response of the piece. A new field
of a variant of the engine's own class — write the class into `unpacking._tables`.
"""
import copy
import gc
import hashlib
import io
import json
import os
import pickle
import shutil
import zlib
import warnings
from multiprocessing import get_context
from multiprocessing.connection import wait

import numpy as np

from . import unpacking
from .tool import Brush
from .tiles import Tiles

CEILING = 16
_OWN = '\0own_part'           # in the row of the brush of the journal — that very field of the brush that it has now (the same object)
_NE_PERENOSIT = ('_waits_cores',)


class Variant:
    """One variant of a piece: `number` (i in `piece(section, i)`), `picture` — linear float32 (H, W, 3) of the region,
    `response` — what `piece` returned, `region`, `words` — the warnings that sounded in the piece (they will sound again
    at `take`), `sameness` — K-12, the mirror of the sameness of the passes of the piece
    (`brush.sameness.Sameness`: the score, the words, the summary, the regularity; the numbers — the rows of the piece from
    1); it is counted always, also at a canvas without a journal."""
    __slots__ = ('number', 'picture', 'response', 'region', 'words', 'sameness', 'folder', '_data', '_group', '_disk')

    def __repr__(self):
        return f'Variant({self.number}, the region {self.region}' + (f', {self.folder}' if self.folder else '') + ')'


class _Group:
    __slots__ = ('canvas', 'fixes', 'brushes', 'called', '__weakref__')


def _outward(a):
    if isinstance(a, Tiles):
        resp_, oy, ox = a.base()
        return (resp_, oy, ox, a.shape)
    return a


def _inwards(z_):
    if isinstance(z_, tuple):
        resp_, oy, ox, shape = z_
        return resp_.window(slice(oy, oy + shape[0]), slice(ox, ox + shape[1]))
    return z_


def _brushes_process():
    return [o for o in gc.get_objects() if isinstance(o, Brush)]


def _cast(k_):
    """The fields of a brush and their bytes. The mark of a pass of the queue (`cores._Stroke`: a pass of the brush that is
    still being counted or has been counted on the cores of some canvas) is not pickled — it drags the queue and its canvas
    behind it, at someone else's canvas with uncounted passes that is an error in the branch (the cores test before the
    variants test by one process); the piece does not edit it but replaces it — it is compared by `is`."""
    from .cores import _Stroke
    d_ = dict(k_.__dict__)
    return d_, {p_: None if isinstance(v, _Stroke) else pickle.dumps(v, 5) for p_, v in d_.items() if p_ not in _NE_PERENOSIT}


def _changed(v, v0, b0):
    return v is not v0 or (b0 is not None and pickle.dumps(v, 5) != b0)


def _branch(h_, piece, i, region, on_disk=False):
    """In a branch process: the piece on the section, the answer — a pickle of everything `take` needs. `on_disk` (M-8) —
    the registry of the brushes of the journal of the branch is empty, as after `load`: the brushes of the piece are named
    anew with their own rows."""
    from .canvas import Layer
    at_ = h_.section(region)
    at_.__dict__.pop('_fixes', None)
    zh_ = getattr(h_, 'journal', None)
    mirror = None
    if zh_ is None:                            # K-12: a canvas without a journal — the branch writes the rows into memory only for the mirror
        from .journal import Journal
        mirror = Journal.__new__(Journal)
        mirror.path, mirror.pause, mirror.brushes, mirror.number, mirror.line_count = None, 0, {}, 0, 0
        mirror.stage, mirror.subject = h_.__dict__.get('_stage'), h_.__dict__.get('_subject')
        mirror._f_ = io.BytesIO()
        at_.journal = mirror
    if zh_ is not None:                        # the journal of the branch — a copy of the journal of the canvas in memory: the rows go to the parent
        zh2 = copy.copy(zh_)
        zh2._f_ = io.BytesIO()
        zh2.brushes = {} if on_disk else {k: list(z_) for k, z_ in zh_.brushes.items()}
        at_.journal = zh2
        registry_to = {k: tuple(z_) for k, z_ in zh2.brushes.items()}
    at_._outside_journal = False
    at_._only_in = tuple(region)
    at_.empties = dict(getattr(h_, 'empties', {}))
    until = {id(k_): (k_, *_cast(k_)) for k_ in _brushes_process()}
    with warnings.catch_warnings(record=True) as words:
        warnings.simplefilter('always')
        response = piece(at_, i)
        at_.compute()
    if mirror is not None:
        at_.journal = None
    resp_ = _sameness(at_.journal if mirror is None else mirror)
    brushes = []
    for oid, (k_, d0, b0) in until.items():
        d1 = k_.__dict__
        meas = {p_: v for p_, v in d1.items() if p_ not in _NE_PERENOSIT
               and (p_ not in d0 or _changed(v, d0[p_], b0[p_]))}
        removed = [p_ for p_ in d0 if p_ not in d1]
        if meas or removed:
            brushes.append((oid, meas, removed, None))
    journal_rows = None
    if zh_ is not None:
        zh2 = at_.journal
        journal_rows = {'bytes_': zh2._f_.getvalue(), 'number': zh2.number, 'stage': zh2.stage, 'subject': zh2.subject, 'brushes': []}
        for k, z_ in zh2.brushes.items():
            if k in registry_to and all(a is b for a, b in zip(z_, registry_to[k])):
                continue
            k_ = z_[0]
            if k not in until:                  # the brush was made in the piece: it travels whole
                brushes.append((k, {}, [], k_))
            d_ = k_.__dict__
            journal_rows['brushes'].append((k, z_[1], z_[2], _OWN if z_[3] is d_.get('_left·') else z_[3],
                                    _OWN if z_[4] is d_.get('_paint') else z_[4], z_[5] if len(z_) > 5 else None))
    layers = {name: {p_: _outward(getattr(with_, p_)) for p_ in Layer._ALL} for name, with_ in at_._layers.items()}
    data = {'layers': layers, 'counter': at_._counter, 'replays': at_._replays, 'stage': at_._stage, 'subject': at_._subject,
              'empty_strokes': dict(getattr(at_, 'empties', {})), 'brushes': brushes, 'journal': journal_rows}
    try:
        otvet_b = pickle.dumps(response, 5)
    except Exception as e:                   # noqa: BLE001
        raise TypeError(f'variants: what the piece returned ({type(response).__name__}) does not leave the process (pickle): '
                        f'{e}; return numbers, strings, arrays, dicts') from None
    return pickle.dumps((at_.picture(), otvet_b, [(type(w.message).__name__, str(w.message)) for w in words],
                         pickle.dumps(data, 5), resp_), 5)


def _sameness(zh_):
    """K-12: the report of the mirror by the rows that the piece wrote into the journal of the branch; the brushes made
    before the piece — out of the registry."""
    import json
    from dataclasses import asdict
    from .journal import to_json
    from . import sameness as O_
    brushes = {}
    for z_ in zh_.brushes.values():
        fields = z_[2] if z_[2] is not None else asdict(z_[0])
        fields = to_json(fields)
        brushes[z_[1]] = (json.dumps({k_: v for k_, v in fields.items() if k_ not in O_._WITHOUT}, sort_keys=True), fields.get('width'))
    return O_.report(O_.strokes_journal(zh_._f_.getvalue(), brushes), 'piece')


# U-2: the scouting — a pass whose course with a margin (the widths of the brush and the fields of _POLE_R px) is all in
# the region lies into it with its frame: at all the presets, widths of 4–160 px, pressures of 0.1–1 the frame is wider than
# the course by no more than 1.2 widths and 10 px + 0.15 of the width, at a tilt of 70° — 2.4 widths; the rest — with a
# frame by the count of the pass up to the place where it takes the canvas (as `stroke_rectangle`). If the margin is
# wrong — a pass wider than the region will stop the variant at the count all the same (`canvas._Inregion`)
_SUPPLY, _SUPPLY_TILT = 1.6, 3.0
_POLE_R = 12.0


def _stroke_scouting(at_, z_, brush):
    from .canvas import _Frame, _Inregionuntilframe
    x0, y0, x1, y1 = at_._only_in
    t_ = np.asarray(z_['points'], np.float64)
    W = float(brush.v_pikselyah(at_.px_on_mm).width)
    tilt_val = t_.shape[1] >= 5 and bool(np.any(t_[:, 4] != 0.0))
    z0 = _POLE_R + ((_SUPPLY_TILT if tilt_val else _SUPPLY) + 0.15) * W
    if t_.size and x0 <= t_[:, 0].min() - z0 and y0 <= t_[:, 1].min() - z0 and t_[:, 0].max() + z0 <= x1 and t_[:, 1].max() + z0 <= y1:
        return None
    at_.__dict__['_stroke_count_by_box'] = at_.__dict__.get('_stroke_count_by_box', 0) + 1
    try:
        at_._put(z_, brush, _Inregionuntilframe(at_._only_in, at_.full_width, at_.full_height))
    except _Frame:
        pass
    return None


def _scout(h_, piece, n, region):
    """U-2, in a branch process: all n pieces on the section without a count — every pass only with its frame against the
    region. The answer: None — all the frames are in the region (or a piece without passes cannot be passed by the count:
    then the variants will say); the text of the error — the first pass wider than the region."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for i in range(n):
            at_ = h_.section(region)           # every variant — from the canvas as it was at the call: its own count of the seeds, the mark
            at_.__dict__.pop('_fixes', None)
            at_.journal = None
            at_._outside_journal = False
            at_._only_in = tuple(region)
            at_._scouting = _stroke_scouting
            at_._quietly = 1
            try:
                piece(at_, i)
            except ValueError as e:
                if 'шире области' in str(e) or 'wider than the region' in str(e) or str(e).startswith('variants:'):
                    return i, str(e)
                return None
            except Exception:                # noqa: BLE001 — a piece that reads the canvas may go wrong without the count: the variants will say
                return None
    return None


def _scout_child(h_, piece, n, region, pipe):
    try:
        pipe.send_bytes(pickle.dumps(_scout(h_, piece, n, region), 5))
    except BaseException:                    # noqa: BLE001
        pass
    finally:
        pipe.close()


def _worker(h_, piece, i, region, pipe, on_disk=False):
    try:
        pipe.send_bytes(b'+' + _branch(h_, piece, i, region, on_disk))
    except BaseException as e:               # noqa: BLE001 — to the parent: what fell and where
        import traceback
        try:
            pipe.send_bytes(b'-' + pickle.dumps((type(e).__name__, str(e), traceback.format_exc()), 5))
        except Exception:                    # noqa: BLE001
            pass
    finally:
        pipe.close()


def variants(h_, piece, n, region, cores=None, to_folder=None):
    from . import cores as Ya
    n = int(n)
    if n < 1:
        raise ValueError('variants: n — from 1')
    if not callable(piece):
        raise TypeError('variants: the piece — a function piece(section, i)')
    x0, y0, x1, y1 = (int(round(v)) for v in region)
    x0, y0 = max(x0, h_.x0), max(y0, h_.y0)
    x1, y1 = min(x1, h_.x0 + h_.width), min(y1, h_.y0 + h_.height)
    if x1 - x0 < 1 or y1 - y0 < 1:
        raise ValueError(f'variants: the region {tuple(region)} is outside the canvas')
    region = (x0, y0, x1, y1)
    if not Ya.can():
        raise RuntimeError('variants: this process is itself a process of the count (a daemon), it cannot start branches')
    h_.compute()
    if cores is None:
        cores = h_.__dict__.get('_core_count')
        cores = Ya.number_cores(None) if cores is None else cores
    k = max(1, min(int(cores), CEILING, n))
    g_ = _Group()
    g_.canvas, g_.fixes, g_.called = h_, h_.__dict__.get('_fixes', 0), False
    g_.brushes = {id(k_): k_ for k_ in _brushes_process()}     # we hold them: the id of a brush in a branch — the same object here
    medium = get_context('fork')
    scouting, its = medium.Pipe(duplex=False)  # U-2: the frames of all the passes of the piece — by the scouting next to the count: wider than the region — a stop at once
    scout = medium.Process(target=_scout_child, args=(h_, piece, n, region, its), daemon=True)
    scout.start()
    its.close()
    wait, go, ready, error = list(range(n)), {}, {}, None
    while (wait and error is None) or go:
        while wait and len(go) < k - (scouting is not None and k >= CEILING) and error is None:   # with the scouting — no more than 16 processes
            i = wait.pop(0)
            our, its = medium.Pipe(duplex=False)
            p_ = medium.Process(target=_worker, args=(h_, piece, i, region, its, to_folder is not None), daemon=True)
            p_.start()
            its.close()
            go[our] = (i, p_, [])
        for pipe in wait(list(go) + ([scouting] if scouting is not None else [])):
            if pipe is scouting:
                try:
                    result = pickle.loads(scouting.recv_bytes())
                except EOFError:
                    result = None
                scouting.close()
                scout.join()
                scouting = None
                if result is not None:
                    error = (result[0], ('ValueError', result[1] + ' (the frames of the passes were checked before the count of the variants)', ''))
                    break
                continue
            i, p_, pieces = go[pipe]
            try:
                pieces.append(pipe.recv_bytes())
            except EOFError:
                pass
            else:
                continue
            pipe.close()
            p_.join()
            del go[pipe]
            if not pieces:
                error = error or (i, ('RuntimeError', f'the process of the variant fell (code {p_.exitcode})', ''))
            elif pieces[0][:1] == b'-':
                error = error or (i, pickle.loads(pieces[0][1:]))
            else:
                ready[i] = pieces[0][1:]
            if error is not None:
                break
        if error is not None:               # U-2: do not finish counting the other variants — the error at once
            for t_, (_, p2, _) in list(go.items()):
                p2.terminate()
                p2.join()
                t_.close()
            go.clear()
    if scouting is not None:
        scout.terminate()
        scout.join()
        scouting.close()
    if error is not None:
        i, (name, text, trace) = error
        type_ = {'ValueError': ValueError, 'TypeError': TypeError, 'KeyError': KeyError}.get(name, RuntimeError)
        raise type_(f'variants: the variant {i}: {name}: {text}' + (f'\n--- in the process of the variant:\n{trace}' if trace else ''))
    response = []
    for i in range(n):
        picture, otvet_b, words, data, resp_ = pickle.loads(ready.pop(i))
        in_ = Variant()
        in_.number, in_.picture, in_.response, in_.region, in_.words = i, picture, pickle.loads(otvet_b), region, words
        in_.sameness, in_.folder, in_._disk = resp_, None, None
        in_._data, in_._group = data, g_
        response.append(in_)
    identical = {}
    for in_ in response:
        identical.setdefault(in_.picture.tobytes(), []).append(in_.number)
    if n > 1 and len(identical) < n:
        pairs = [v for v in identical.values() if len(v) > 1]
        warnings.warn(f'variants: identical pictures at the variants {pairs} — the piece does not tell i apart (the seeds of the '
                      'passes — out of the seed of the sheet, the stage, the object of the mark and the points: different i — '
                      'different points, colours or object of the mark)', stacklevel=3)
    if to_folder is not None:
        _on_disk(h_, response, to_folder)
    return response


# ------------------------------------------------------------------ M-8: the variants on disk
FORMAT = 2                  # variant.pkl — a pickle of a dict, compressed by zlib; 2 (M-8-2) — the imprint by the region


def _hash(a):
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(f'{a.dtype.str}{a.shape}'.encode() + a.tobytes()).hexdigest()[:20]


def _json(v):
    return json.loads(json.dumps(v, ensure_ascii=False, default=str))


def imprint(h_, region=None):
    """M-8: the imprint of the canvas — what the passes of the piece depend on and what `save` puts into the `.npz`: the
    size, the ground, the scale, the grain, the seed, the counter of the passes, the stage and the object of the mark, the
    replays of the seeds, the layers in order and the hash of every field of theirs. M-8-2: with a `region` (x0, y0, x1,
    y1) the fields of the layers are hashed only in it — the piece does not read or write outside the region (the frames
    are checked before the count), `take` lays only it; outside the region one thing is taken from a layer — whether there
    is wet there (the answer of the section of a soft brush, `Canvas.section`). Without a `region` — the fields whole. The
    same canvas after `save` and `load` — the same imprint. A dict (JSON)."""
    from .canvas import Layer
    h_.compute()
    replays = sorted((h_._replays or {}).items())
    if region is None:
        layers = [[name, {p_: (None if getattr(with_, p_) is None else _hash(getattr(with_, p_))) for p_ in Layer._ALL}]
                for name, with_ in h_.layers.items()]
    else:
        at_ = h_.section(region)          # the slices of the tiles of the same grid — the memory and the time of the region only
        layers = [[name, dict({p_: (None if getattr(with_, p_) is None else _hash(getattr(with_, p_))) for p_ in Layer._ALL},
                           wet_outside=bool(getattr(with_, '_wet', False)))]
                for name, with_ in at_.layers.items()]
    return _json({'size': [h_.full_width, h_.full_height], 'ground': list(h_.ground_srgb), 'px_on_mm': h_.px_on_mm,
                  'grain': None if h_.grain is None else list(h_.grain), 'seed': h_.seed, 'counter': h_._counter,
                  'stage': h_._stage, 'subject': h_._subject,
                  'replays': _hash(np.array(replays, np.uint64).reshape(-1, 2)), 'region': region and list(region),
                  'layers': layers})


_WORDS = {'size': 'the size of the canvas', 'ground': 'ground', 'px_on_mm': 'px_on_mm', 'grain': 'grain',
          'seed': 'the seed of the sheet', 'counter': 'the counter of the passes', 'stage': 'the stage of the mark',
          'subject': 'the object of the mark', 'replays': 'the replays of the seeds'}


def _difference(was, exists):
    """What is wrong in words: at the variants … — at the canvas …"""
    r_ = []
    for k_, word in _WORDS.items():
        if was.get(k_) != exists.get(k_):
            r_.append(f'{word}: at the variants {was.get(k_)!r}, at the canvas {exists.get(k_)!r}' if k_ != 'replays' else word + ' are other')
    sb, se = dict((and_, p_) for and_, p_ in was['layers']), dict((and_, p_) for and_, p_ in exists['layers'])
    if list(sb) != list(se):
        r_.append(f'the layers: at the variants {list(sb)}, at the canvas {list(se)}')
    for name in sb:
        if name in se and sb[name] != se[name]:
            r_.append(f'the layer «{name}»: other fields ' + ', '.join('the wet outside the region' if p_ == 'wet_outside' else p_
                                                           for p_ in sb[name] if sb[name][p_] != se[name].get(p_)))
    return r_


def _write_atomically(path, bytes_):
    with open(path + '.part', 'wb') as f:
        f.write(bytes_)
    os.replace(path + '.part', path)


def _png(path, a8):
    from PIL import Image
    Image.fromarray(a8).save(path + '.part.png')
    os.replace(path + '.part.png', path)


def _briefly(v, n=40):
    t_ = repr(v)
    return t_ if len(t_) <= n else t_[:n - 1] + '…'


def _on_disk(h_, vv, to_folder):
    """M-8: the variants — into `<folder>/<i>/`, the sheet `nearby.png` and `variants.json` — into the folder."""
    from .eye import _to_8, _sheet, view
    from .paint import from_linear
    folder = os.path.abspath(os.path.expanduser(os.fspath(to_folder)))
    os.makedirs(folder, exist_ok=True)
    for name in os.listdir(folder):           # the previous variants of this folder with a number ≥ n — to remove: the sheet and the numbers — of one call
        if name.isdigit() and int(name) >= len(vv) and os.path.isfile(os.path.join(folder, name, 'variant.pkl')):
            shutil.rmtree(os.path.join(folder, name))
    rep = imprint(h_, vv[0].region)
    zh_ = getattr(h_, 'journal', None)
    journal_to = None if zh_ is None else _json({'brushes': zh_.number, 'stage': zh_.stage, 'subject': zh_.subject})
    empty_before = dict(getattr(h_, 'empties', {}))
    panels, signatures = [view(h_, vv[0].region)], ['the canvas now']
    for in_ in vv:
        dest = os.path.join(folder, str(in_.number))
        os.makedirs(dest, exist_ok=True)
        journal_rows = pickle.loads(in_._data)['journal']
        _write_atomically(os.path.join(dest, 'variant.pkl'), zlib.compress(pickle.dumps(
            {'format': FORMAT, 'number': in_.number, 'region': in_.region, 'picture': in_.picture,
             'response': pickle.dumps(in_.response, 5), 'words': in_.words, 'sameness': in_.sameness, 'data': in_._data,
             'imprint': rep, 'journal_to': journal_to, 'empty_before': empty_before}, 5), 3))
        a8 = _to_8(np.clip(from_linear(in_.picture) * 255.0, 0.0, 255.0))
        _png(os.path.join(dest, 'picture.png'), a8)
        zh_fail = os.path.join(dest, 'journal.jsonl')
        if journal_rows is not None:
            _write_atomically(zh_fail, journal_rows['bytes_'])
        elif os.path.exists(zh_fail):
            os.remove(zh_fail)
        resp_ = in_.sameness
        _write_atomically(os.path.join(dest, 'variant.json'), json.dumps(_json(
            {'number': in_.number, 'region': list(in_.region), 'response': in_.response, 'words': [t_ for _, t_ in in_.words],
             'sameness': None if resp_ is None else round(float(resp_.score), 3),
             'line_count_journal': None if journal_rows is None else journal_rows['bytes_'].count(b'\n'),
             'take': f"h = Canvas.load(<the same .npz>, journal=<the same journal>); h.take({dest!r})"}),
            ensure_ascii=False, indent=1).encode('utf-8'))
        in_.folder = dest
        panels.append(a8)
        signatures.append(f'{in_.number}' + ('' if in_.response is None else ': ' + _briefly(in_.response)))
    _sheet(panels, signatures, os.path.join(folder, 'nearby.png'))
    _write_atomically(os.path.join(folder, 'variants.json'), json.dumps(_json(
        {'n': len(vv), 'region': list(vv[0].region), 'nearby': 'nearby.png', 'journal_to': journal_to, 'imprint': rep}),
        ensure_ascii=False, indent=1).encode('utf-8'))


def _from_disk(bytes_, what, file_name, own_paint):
    """S-1: the pickle out of the file of a variant. Someone else's folder (`own_paint=False`) — by the reader
    `unpacking`: only what the engine writes into a variant itself; another name or a call in the file — a ValueError
    before it is executed. `own_paint=True` — an ordinary pickle (it executes what is named in the file): only for a folder
    it has counted itself."""
    if own_paint:
        return pickle.loads(bytes_)
    try:
        return unpacking.read(bytes_)
    except unpacking.Foreign as e:
        raise ValueError(
            f'take: {file_name} — {what}: {e}; the engine does not write such a thing into a variant, the file is not '
            'read: an ordinary pickle read would have executed code from the file. The folder was counted by yourself (the '
            'piece returned an object of its own class or put it into a brush) — h.take(path, own_paint=True); the folder is '
            'someone else\'s (sent, downloaded, out of an archive) — do not take it, count the variants at yourself'
        ) from None


def read(path, own_paint=False):
    """M-8: a variant from disk (`<folder>/<i>` from `variants(…, to_folder=)`) — a `Variant` with the picture, the
    response, the words and the sameness, as in that process; to lay it — `h.take(path)` or `h.take(read(path))`.
    S-1: the file is read without executing code from it — someone else's folder can be taken too; something in the file
    besides the data of the engine (numbers, strings, arrays, dicts, brushes, paints, responses of passes) — a ValueError
    saying which name. `own_paint=True` — read with an ordinary pickle: for one's own folder, where the piece returned an
    object of its own class; do not trust someone else's folder that way."""
    dest = os.path.abspath(os.path.expanduser(os.fspath(path)))
    file_name = os.path.join(dest, 'variant.pkl') if os.path.isdir(dest) else dest
    if not os.path.isfile(file_name):
        raise FileNotFoundError(f'take: there is no variant — {file_name} is not found (the folder — `<to_folder>/<number>`, as '
                                'at variants(…, to_folder=))')
    with open(file_name, 'rb') as f:
        try:
            z_ = _from_disk(zlib.decompress(f.read()), 'in the file', file_name, own_paint)
        except (zlib.error, pickle.UnpicklingError, EOFError):
            z_ = None
    if not isinstance(z_, dict) or z_.get('format') != FORMAT:
        raise ValueError(f'take: {file_name} — not a variant of this engine (the format '
                         f'{z_.get("format") if isinstance(z_, dict) else "?"}, {FORMAT} is needed); count the variants anew')
    in_ = Variant()
    try:
        in_.number, in_.region, in_.picture, in_.words = z_['number'], tuple(z_['region']), z_['picture'], z_['words']
        in_.response, in_.sameness, in_.folder = _from_disk(z_['response'], 'in the response of the piece', file_name, own_paint), z_['sameness'], os.path.dirname(file_name)
        in_._data, in_._group = z_['data'], None
        in_._disk = {'imprint': z_['imprint'], 'journal_to': z_['journal_to'], 'empty_before': z_['empty_before'],
                   'own_paint': bool(own_paint), 'file_name': file_name}
        if not isinstance(in_._data, bytes):
            raise TypeError('data')
    except (KeyError, TypeError, pickle.UnpicklingError, EOFError) as e:
        raise ValueError(f'take: {file_name} — the file of the variant is not whole ({type(e).__name__}: {e}); count the variants anew') from None
    return in_


def _v_holst(h_, in_, d_):
    """The fields of the layers of the region and the counter of the seeds of the variant — into the canvas (`fit`)."""
    from .canvas import Canvas, Layer
    at_ = Canvas.__new__(Canvas)
    x0, y0, x1, y1 = in_.region
    at_.x0, at_.y0, at_.width, at_.height = x0, y0, x1 - x0, y1 - y0
    at_._layers = {}
    for name, fields in d_['layers'].items():
        with_ = Layer.__new__(Layer)
        for p_, z_ in fields.items():
            if z_ is not None or p_ in Layer._FIELDS:
                setattr(with_, p_, _inwards(z_))
        at_._layers[name] = with_
    at_._counter, at_._replays, at_._stage, at_._subject = d_['counter'], d_['replays'], d_['stage'], d_['subject']
    at_._outside_journal = False
    h_.fit(at_)


def _say(in_):
    from .canvas import Emptystroke
    for kind, text in in_.words:
        warnings.warn(Emptystroke(text) if kind == 'Emptystroke' else UserWarning(text), stacklevel=4)


def _take_from_disk(h_, in_):
    z_ = in_._disk
    various = _difference(z_['imprint'], imprint(h_, in_.region))
    if various:
        raise ValueError(f'take: the variant {in_.folder} was counted from another canvas — ' + '; '.join(various) +
                         '. Count the variants onto disk from a saved canvas (`save`, then `variants(…, to_folder=)`) and take '
                         'them into a canvas loaded from the same .npz, before new passes; otherwise — count the variants anew')
    try:
        d_ = _from_disk(in_._data, 'in the data of the variant (the layers, the brushes of the piece)', z_['file_name'], z_['own_paint'])
    except (pickle.UnpicklingError, EOFError) as e:
        raise ValueError(f'take: {z_["file_name"]} — the file of the variant is not whole ({e}); count the variants anew') from None
    zh_ = getattr(h_, 'journal', None)
    journal_rows, until = d_['journal'], z_['journal_to']
    if zh_ is not None:
        if journal_rows is None:
            raise ValueError('take: the variants were counted from a canvas without a journal, and this canvas writes a journal — '
                             'the passes of the variant will not be in it and the replay will diverge; count the variants with a '
                             'canvas that writes a journal')
        exists = _json({'brushes': zh_.number, 'stage': zh_.stage, 'subject': zh_.subject})
        if exists != until:
            raise ValueError(f'take: the journal of the canvas is not where it was at the variants (brushes named, the stage, the '
                             f'object: at the variants {until}, at the journal {exists}) — `load` with the journal that the '
                             'canvas wrote and take before new passes and marks')
    elif journal_rows is not None:
        warnings.warn('take: the canvas does not write a journal (loaded without journal=) — the rows of the variant will not be '
                      'in the journal; to write the journal further — Canvas.load(…, journal=)', UserWarning, stacklevel=3)
    _v_holst(h_, in_, d_)
    p_ = dict(getattr(h_, 'empties', {}))     # the passes without a trace that the piece gave — to the count of this canvas
    for kind, k in d_['empty_strokes'].items():
        p_[kind] = p_.get(kind, 0) + k - z_['empty_before'].get(kind, 0)
    h_.empties = {kind: k for kind, k in p_.items() if k}
    if zh_ is not None:
        zh_._f_.write(journal_rows['bytes_'])
        zh_._f_.flush()
        zh_.line_count += journal_rows['bytes_'].count(b'\n')      # K-3: the number of the row of the journal; the canvas does not know the frames of the passes of the variant
        zh_.number, zh_.stage, zh_.subject = journal_rows['number'], journal_rows['stage'], journal_rows['subject']
    _say(in_)
    return None


def take(h_, in_, own_paint=False):
    if isinstance(in_, (str, os.PathLike)):
        in_ = read(in_, own_paint)
    if not isinstance(in_, Variant):
        raise TypeError('take: a variant from h.variants(…) or the folder of a variant on disk (`<to_folder>/<i>`) is needed')
    if in_._group is None:
        return _take_from_disk(h_, in_)
    g_ = in_._group
    if g_.canvas is not h_:
        if in_.folder is not None:
            raise ValueError(f'take: the variant is not of this canvas — from disk it is taken by its path: h.take({in_.folder!r})')
        raise ValueError('take: the variant is not of this canvas')
    if g_.called:
        raise ValueError('take: one of these variants has already been taken — the rest are forgotten; new ones — h.variants(…) anew')
    if h_.__dict__.get('_fixes', 0) != g_.fixes:
        raise ValueError('take: the canvas changed after the variants (a pass, a drying, a rollback, fit…) — the variants were '
                         'counted from the previous canvas; count them anew')
    d_ = pickle.loads(in_._data)
    g_.called = True
    _v_holst(h_, in_, d_)
    h_.empties = d_['empty_strokes']
    brushes = {}
    for oid, meas, removed, new_drop in d_['brushes']:
        k_ = new_drop if new_drop is not None else g_.brushes[oid]
        for p_ in removed:
            k_.__dict__.pop(p_, None)
        k_.__dict__.update(meas)
        brushes[oid] = k_
    zh_ = getattr(h_, 'journal', None)
    if zh_ is not None and d_['journal'] is not None:
        with_ = d_['journal']
        zh_._f_.write(with_['bytes_'])
        zh_._f_.flush()
        zh_.number, zh_.stage, zh_.subject = with_['number'], with_['stage'], with_['subject']
        for oid, name, fields, ost, paint, *wipes in with_['brushes']:      # the tail of Nt-3: the sixth — the wipes on the previous pass (the previous variants do not have it)
            k_ = brushes.get(oid) or g_.brushes[oid]
            zh_.brushes.pop(oid, None)
            zh_.brushes[id(k_)] = [k_, name, fields, k_.__dict__.get('_left·') if isinstance(ost, str) and ost == _OWN else ost,
                             k_.__dict__.get('_paint') if isinstance(paint, str) and paint == _OWN else paint,
                             wipes[0] if wipes else None]
    g_.brushes = {}
    _say(in_)
    return None
