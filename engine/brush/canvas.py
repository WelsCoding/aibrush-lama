"""The canvas: the layers of paint in linear light (float32), the ground, the saving, a 16-bit PNG."""
import copy
import hashlib
import json
import mmap
import os
import warnings
import struct
import weakref
import zipfile
import zlib
from collections.abc import Mapping

import numpy as np

from .fast import clamp

from . import light as _light
from .grain import Grain
from .soft import recoil_along
from .tool import Loaded
from .pick import MIXED_IN, mix_in
from .paint import to_linear, from_linear, thin, check_thinner, Paint
from .numbers import _GRAIN, _SHADOW
from .tiles import Tiles, TILE, elementwise
from .mm import in_mm, NATIVE
from .hints import Hint, Hints, enabled as _hints_enabled, OFF as _WITHOUT_HINTS, warn_hint

_WIPED = (128, 128, 128)   # U-1: the stub paint of a pass without colour by a wiped brush (a load of 0): it does not go into the track (`soft.shares`, `empty_mask`)

SCALE_THICKNESS = 4.0   # the thickness h to which white (65535) answers in the PNG of thickness
MM_ON_H = _SHADOW[0] / 8.0   # mm of paint in a unit of the thickness h — 0.4 (as `eye.MM_ON_H`: 3.2 px of height per h at 8 px/mm)
SCALE_THICKNESS_MM = SCALE_THICKNESS * MM_ON_H   # M-10 (v): 1.6 mm — white of the map of thickness, one scale for all canvases
MM_ON_LEVEL_HEIGHTS = 0.001   # M-10 (g): the map of heights — 1 µm per level of 16 bits, up to 65.5 mm
FILL = 0.7   # how much the top layer smooths the relief of the lower ones under itself
_BAND = 256   # the height of a band at the output: the memory does not depend on the size of the canvas
_REGION_ENTIRELY = 2_000_000   # M-9: px up to which the picture with the light is counted on one thread as one piece
_REGION_STREAMS = 1_000_000   # M-9: px above which the picture with the light goes in bands in threads (`_picture_bands`)
_THREADS_OUTPUT = 4   # M-9: the ceiling of the threads of the output and of the compression (`Canvas._threads`)
_BAND_GRAIN = 64   # M-9: the band of the margin of the height of the grain (`Canvas._grain_height`), rows
def _common(shape, than=0.0):
    """An array of float32 in shared memory (an anonymous mmap, full of zeros or of `than`): the processes that count the passes (`cores.py`) write
    into it as well. It takes memory like an ordinary one: the pages are taken when they are written to."""
    n = 4 * int(np.prod(shape))
    if n == 0:
        return np.zeros(shape, np.float32)
    a = np.frombuffer(mmap.mmap(-1, n), dtype=np.float32).reshape(shape)
    if than:
        a[...] = than
    return a


def _in_common(a):
    if isinstance(a, Tiles):
        return a.shared
    while isinstance(a, np.ndarray):   # a view of a view …: at the end of the chain — the owner of the memory
        a = a.base
    if isinstance(a, memoryview):
        a = a.obj
    return isinstance(a, mmap.mmap)


def _to_common(a):
    """A copy of the array in shared memory (itself — if it is already there)."""
    if isinstance(a, Tiles):
        return a if a.shared else a.own_paint(shared=True)
    if a is None or _in_common(a) or a.nbytes == 0 or a.dtype != np.float32:
        return a
    n_ = _common(a.shape)
    n_[...] = a
    return n_


def _field_layer(name, along_need=False, doc=None):
    """The array of a layer — by a property: while the passes of the canvas are being counted on the cores (`cores.py`), reading the array first finishes
    them (at a layer of the canvas with a queue — `_wait`); at the other layers — just the array."""
    slot = '_' + name

    def take(self):
        try:
            wait = self._wait
        except AttributeError:
            wait = None
        if wait is not None:
            wait()
        return getattr(self, slot, None) if along_need else getattr(self, slot)

    def give(self, a):
        setattr(self, slot, a)

    return property(take, give, doc=doc)


def write_frame(h_, r):
    """K-3: the frame of a stroke — into `h_._frames` by the label of the row of the journal (`h_._label`), if the replay gathers them; cut to the
    canvas, empty — None (the pass has not touched the canvas)."""
    frames = h_.__dict__.get('_frames')
    if frames is None:
        return
    if r is not None:
        r = (max(int(r[0]), 0), max(int(r[1]), 0), min(int(r[2]), h_.full_width), min(int(r[3]), h_.full_height))
        if r[2] <= r[0] or r[3] <= r[1]:
            r = None
    frames.setdefault(h_.__dict__.get('_mark'), []).append(None if r is None else list(r))


class _Frame(Exception):
    """The stroke has reached its frame and is stopped: it was asked for without the stroke itself (`Canvas.rectangle_stroke`, `cores.py`)."""


class _Onlyframe(dict):
    """The dict of 'why empty' of a stroke that is counted only up to its frame: as the stroke has named it — a stop, before reading and writing the canvas."""

    def __setitem__(self, key, v):
        if key == 'frame':
            raise _Frame(v)
        super().__setitem__(key, v)


class _In_region(dict):
    """2g: the 'why empty' of a stroke of a variant (`variants`): the frame of the stroke (what it will read and write) — only inside the region of the piece."""

    def __init__(self, region, sh_, in_):
        super().__init__()
        self.region, self.sh_, self.in_ = region, sh_, in_

    def __setitem__(self, key, v):
        if key == 'frame':
            x0, y0, x1, y1 = self.region
            r = (max(v[0], 0), max(v[1], 0), min(v[2], self.sh_), min(v[3], self.in_))
            if r[2] > r[0] and r[3] > r[1] and not (x0 <= r[0] and y0 <= r[1] and r[2] <= x1 and r[3] <= y1):
                raise ValueError(f'variants: a pass of the piece reads and writes {r} (the trace with the margins: the mixing, the roll, the wet under it) — '
                                 f'this is wider than the region {self.region}; the region — wider by the margin of a pass (`h.rectangle_stroke` '
                                 'with the arguments of the pass), or the passes — inside')
        super().__setitem__(key, v)


class _Inregionuntilframe(_In_region):
    """U-2: the scouting of `variants` — the frame of a stroke is checked against the region of the piece (it has gone out — ValueError), and the stroke stands: further than the
    frame it is not counted, the canvas is not read and not written."""

    def __setitem__(self, key, v):
        super().__setitem__(key, v)
        if key == 'frame':
            raise _Frame(v)


def _force_shadows(shadow):
    """Item 20: None, False and 0 — there is no shadow; True — the working strength; a number — itself."""
    if shadow is True:
        return float(_light.SHADOW_WORKING)
    shadow = float(shadow or 0.0)
    if not 0.0 <= shadow <= 1.0:
        raise ValueError('the shadow — a strength from 0 to 1')
    return shadow


_SPOTS_ABOVE = 8   # Nt-4: the places above the ceiling of the map of heights in the answer — the largest ones


def _relief_transparent_thin(h_, y0, y1, full_level):
    """Nt-4 (v): `relief(y0, y1, full_level, grain=False)`, where the thickness of a layer where non-covering paint lies in it (`skip`
    less than 1 in at least one channel) goes with the weight of the coverage of the layer: the covering power of paint is its turbidity, and the coverage of a layer is
    what the turbidity has laid (a turbidity of 0 — the thickness without the coverage). Where there is no non-covering paint — the thickness as it is, by the same count."""
    h = np.zeros((y1 - y0, h_.width), np.float32)
    for i, with_ in enumerate(h_.layers.values()):
        a = with_.coverage[y0:y1, 0:h_.width]
        if i and not full_level:
            h *= 1.0 - FILL * a
        t = with_.thickness[y0:y1, 0:h_.width]
        p_ = with_.skip
        if p_ is not None:
            exists = (p_[y0:y1, 0:h_.width] < 1.0).any(-1)
            if exists.any():
                t = np.where(exists, t * np.clip(a, 0.0, 1.0), t).astype(np.float32)
        h += t
    return h


class Layer:
    """One layer of paint: the colour (H,W,3), the coverage, the thickness h, the wetness, the grip — all float32.

    the wetness — how much of the wet is in the film (0 — dry: the pass lies on top and takes nothing);
    the grip — how far the wet film has set (0 — fresh, 1 — a dried-out crust): over a set one
    the pass lies sharply and only slightly catches the laid paint."""
   # `_wet` — 2b: at a cut of a layer in a process — the answer given in advance "is there wet in the layer"; `_wait` — at a layer of the canvas whose
   # passes are counted on the cores: it is called before reading any array of the layer and finishes the passes (`cores.py`)
    __slots__ = ('_color', '_coverage', '_thickness', '_wetness', '_grip', '_skip', '_runny', '_wet', '_wait')
    _FIELDS = ('color', 'coverage', 'thickness', 'wetness', 'grip')      # the arrays are always there; `skip` and `runny` — as needed
    _ALL = _FIELDS + ('skip', 'runny')
    _EMPTY = {'skip': 1.0, 'runny': 0.0}                          # what the array by need is full of until something is written into it

    color, coverage, thickness, wetness, grip = (_field_layer(p_) for p_ in _FIELDS)
    runny = _field_layer('runny', True, """K4: (H,W) — the track of a fluid brush (the field of a pass "level"): how far its pile reached the canvas in this place (0 — there was
        none of it); None while there have been no fluid passes in the layer. By it the wet fluid passes find each other and close up.""")
    skip = _field_layer('skip', True, """Item 10, instrument 3: (H,W,3) — the passing of light through the non-covering paint of a layer (1 — there is none of it); None while there has been no such paint in the layer.""")

    def __init__(self, height, width, shared=False):
        """shared=True — the arrays are in shared memory: the processes that count the passes write them too (`cores.py`)."""
        zero = lambda shape: Tiles(shape, shared=shared)   # 2v: the fields — in tiles (`tiles.py`), on the cores — in shared memory
        self.color = zero((height, width, 3))
        self.coverage = zero((height, width))
        self.thickness = zero((height, width))
        self.wetness = zero((height, width))
        self.grip = zero((height, width))

    def __getstate__(self):
        return {p_: getattr(self, p_) for p_ in self._ALL}   # without `_wait`: the queue of passes — of this process

    def __setstate__(self, d_):
        for p_, a in d_.items():
            if a is not None or p_ in self._FIELDS:
                setattr(self, p_, a)


def _write_png(path, height, width, channels, bands, text=None):
    """An own writer of a 16-bit PNG (Pillow does not write a 16-bit RGB/RGBA).
    bands — a generator of arrays of uint16 (rows, width, channels). text — {key: value} ASCII: the pieces of tEXt (M-10: mm per
    level of grey at the maps of thickness and heights); the pixels do not change from them."""
    type_ = {1: 0, 2: 4, 3: 2, 4: 6}[channels]

    def piece(name, data):
        return (struct.pack('>I', len(data)) + name + data
                + struct.pack('>I', zlib.crc32(name + data) & 0xffffffff))

    bpp = 2 * channels
    with open(path, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n')
        f.write(piece(b'IHDR', struct.pack('>IIBBBBB', width, height, 16, type_, 0, 0, 0)))
        f.write(piece(b'gAMA', struct.pack('>I', 45455)))
        f.write(piece(b'sRGB', b'\x00'))
        for k_, v in (text or {}).items():
            f.write(piece(b'tEXt', str(k_).encode('latin-1') + b'\x00' + str(v).encode('latin-1')))
        compression = zlib.compressobj(4)
        for p_ in bands:
            p_ = np.ascontiguousarray(p_, dtype=np.uint16).reshape(p_.shape[0], width * channels)
            b_ = p_.astype('>u2').view(np.uint8).reshape(p_.shape[0], width * bpp)
            journal_rows = np.empty((b_.shape[0], b_.shape[1] + 1), np.uint8)
            journal_rows[:, 0] = 1   # the Sub filter
            journal_rows[:, 1:bpp + 1] = b_[:, :bpp]
            journal_rows[:, bpp + 1:] = b_[:, bpp:] - b_[:, :-bpp]
            d_ = compression.compress(journal_rows.tobytes())
            if d_:
                f.write(piece(b'IDAT', d_))
        d_ = compression.flush()
        if d_:
            f.write(piece(b'IDAT', d_))
        f.write(piece(b'IEND', b''))


def _along_order(f, pieces, n):
    """M-9: f(*piece) for every piece — in n threads (numpy releases the GIL), the answers — in the order of the pieces; ahead are counted
    not more than n + 1 pieces (the memory — as at n + 1 bands). n = 1 — one at a time on this thread, as before. While the caller
    compresses a ready band, the threads count the next ones: the file is the same byte for byte — the compression goes in order, on one thread."""
    if n <= 1:
        for k_ in pieces:
            yield f(*k_)
        return
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(n) as pool:
        queue = deque()
        for k_ in pieces:
            queue.append(pool.submit(f, *k_))
            if len(queue) > n:
                yield queue.popleft().result()
        while queue:
            yield queue.popleft().result()


class _Compressed:
    """M-9: a field of .npy, already compressed (`_compress_npy`): the pieces of deflate, the crc32 and the length of the uncompressed one."""
    __slots__ = ('pieces', 'crc', 'length', '_z')

    def __init__(self):
        self.pieces, self.crc, self.length = [], 0, 0

    def write(self, data):
        m_ = memoryview(data)
        self.crc = zlib.crc32(m_, self.crc)
        self.length += m_.nbytes
        self.pieces.append(self._z.compress(m_))
        return m_.nbytes


def _compress_npy(a):
    """M-9: an array -> `_Compressed`: a .npy (`np.lib.format.write_array`) with the same deflate that zipfile writes at ZIP_DEFLATED
    (the default level, a raw stream) — on its own thread while the other fields are being written. zlib releases the GIL."""
    with_ = _Compressed()
    with_._z = zlib.compressobj(zlib.Z_DEFAULT_COMPRESSION, zlib.DEFLATED, -15)
    np.lib.format.write_array(with_, np.asanyarray(a), allow_pickle=False)
    with_.pieces.append(with_._z.flush())
    del with_._z
    return with_



class _Give:
    """Instead of the compressor of a zipfile record: on closing it gives out the ready compressed bytes."""
    def __init__(self, pieces):
        self._pieces = pieces

    def compress(self, data):   # not called: the record is written already compressed
        raise RuntimeError('M-9: the field of the record is already compressed')

    def flush(self):
        k_, self._pieces = self._pieces, []
        return b''.join(k_)


def _fit_compressed(f, ready):
    """M-9: into an open zipfile record — an already compressed field. The internals of a record are not in view in zipfile of CPython: if they are not the
    ones we expect (another version of Python) — False, and the field is written the former way (the same, only longer)."""
    if not (isinstance(ready, _Compressed) and type(getattr(f, '_compressor', None)) is _TYPE_COMPRESSION
            and getattr(f, '_crc', None) == 0 and getattr(f, '_file_size', None) == 0 and getattr(f, '_compress_size', None) == 0):
        return False
    f._compressor, f._crc, f._file_size = _Give(ready.pieces), ready.crc, ready.length
    return True


_TYPE_COMPRESSION = type(zlib.compressobj(zlib.Z_DEFAULT_COMPRESSION, zlib.DEFLATED, -15))


def v_16(gamma01):
    return (clamp(gamma01, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)


class Snapshot:
    """A snapshot of the canvas for `Canvas.rollback` (item 11b): the list of the layers, the counter of the seeds, what is on the brushes, and the former pixels
    of all the layers where something has been written since. The pixels are not copied at once but before every write (a pass, the drying, the setting,
    `write_in`) — only the touched rectangle: a snapshot of the whole canvas costs nothing while nothing is written on the canvas."""
    __slots__ = ('canvas', 'number', 'names', 'removed', 'counter', 'seeds', 'brushes', 'at_once', 'records', 'senior', 'journal',
                 'hints', 'mixes', 'tapes', 'hand', '__weakref__')


class _Layers(Mapping):
    """`Canvas.layers` — read only: an edit past the journal would silently part the sheet and the replay (1v)."""
    ERROR = ('Canvas.layers is read only: to take a layer away — h.remove_layer(name), the order — h.layer_order([names from the bottom '
              'up]) (both write a row into the journal); to look without a layer — h.view(…, without=[name]), h.views(…, without=[name])')
    __slots__ = ('_d_',)

    def __init__(self, d_):
        self._d_ = d_

    def __getitem__(self, name):
        return self._d_[name]

    def __iter__(self):
        return iter(self._d_)

    def __len__(self):
        return len(self._d_)

    def __repr__(self):
        return f'layers({list(self._d_)})'

    def __setitem__(self, *_):
        raise TypeError(self.ERROR)

    __delitem__ = __setitem__

    def __getattr__(self, name):
        if name in ('pop', 'popitem', 'clear', 'update', 'setdefault'):
            raise AttributeError(self.ERROR)
        raise AttributeError(name)


class Emptystroke(UserWarning):
    """E-7: the pass has left no trace — with a reason."""


class Row(np.ndarray):
    """M-2+M-4-2: the answer of `h.view` — the same array of uint8 (a view, not a copy) and the field `hints`: the texts of the hints that are new since
    the last output (`Hints.new`); empty — there are no new ones or the hints are switched off. At the answer of `h.grid` — `layout` too (M-6)."""
    hints = ()
    laying = None


class Saved:
    """M-2+M-4-2: the answer of `h.save` — the path, the passes in the canvas (`counter`), `hints`: the new ones since the last
    output and `summary` (Sv-1) — the summary of the stage as a string, empty — there are no passes in the stage or the hints are switched off."""
    __slots__ = ('path', 'counter', 'hints', 'summary')

    def __init__(self, path, counter, hints, summary=''):
        self.path, self.counter, self.hints, self.summary = path, int(counter), list(hints), summary

    def __repr__(self):
        return (f'Saved({os.fspath(self.path) if isinstance(self.path, (str, os.PathLike)) else self.path!r}, '
                f'passes {self.counter}' + ''.join(f'\n  {t_}' for t_ in self.hints) + ')')


class _Eye:
    """5b: a call of the eye or of a measure — into the count of the hints (C4); inside it the output of the canvas whole does not count."""
    __slots__ = ('h_', 'name')

    def __init__(self, h_, name):
        self.h_, self.name = h_, name

    def __enter__(self):
        d_ = self.h_.__dict__
        if not d_.get('_in_eye'):
            p_ = self.h_._p_()
            if p_ is not None:
                p_.eye(self.name)
        d_['_in_eye'] = d_.get('_in_eye', 0) + 1

    def __exit__(self, *_):
        self.h_.__dict__['_in_eye'] -= 1


def _find_journal(record, path_npz):
    """M-10 (a): the journal named in `<.npz>.journal_path` — next to the file (by the same relative path, the folder can be moved), otherwise
    by the full path. Neither of the two — None (the error — in words at reading, `Canvas._journal_path`)."""
    if not isinstance(path_npz, (str, os.PathLike)):
        return None
    nearby = os.path.join(os.path.dirname(os.path.abspath(path_npz)), record.get('nearby', ''))
    for p_ in (nearby, record.get('path')):
        if p_ and os.path.isfile(p_):
            return os.path.normpath(p_)
    return None


def _to_save(path_journal, path_npz, counter):
    """M-10 (a): the byte of the end of a line {"saved": <this file>, "counter": the counter} in the journal, if there are
    more lines in the journal after it (the sheet was written on past this saving) — it must be read up to it; otherwise None (the journal as it is)."""
    name = os.path.basename(os.fspath(path_npz))
    end, spot = None, 0
    with open(path_journal, 'rb') as f:
        for s in f:
            spot += len(s)
            if s.startswith(b'{"saved"') and b'"counter"' in s:
                try:
                    z_ = json.loads(s)
                except ValueError:
                    continue
                if z_.get('saved') == name and int(z_.get('counter', -1)) == counter:
                    end = spot
    return None if end is None or end >= spot else end


def _hand_along_handle(journal=None):
    """Rm-3: the hand of the canvas by `hand.json` (the module `hand/` next to `brush/`); None — there is no file or no module."""
    try:
        from hand.live import Canvashand
    except ImportError:
        return None
    return Canvashand.s_ruchki(journal)


class Canvas:
    measure = True     # 3g (K-1): a pass answers with a measure of the trace (`Answer`); False — only with a rectangle (`Canvas(…, measure=)`)

    def __init__(self, width, height, ground=(150, 141, 126), px_on_mm=None, grain=None, journal=None, seed=0, cores=None, measure=True,
                 hints=None):
        """cores (E-1) — how many processes count the passes of this canvas: passes whose rectangles do not intersect go at once,
        the result (all the fields of the layers, the brushes, the journal) — bit for bit as on one; None — `KIST_CORES` or the cores of the machine, not more than 16;
        1 — everything in this process, as before. A pass on the cores is counted later than the call: `stroke` answers with a deferred
        answer, and any reading of the canvas, of a layer or of a brush first counts the passes up (`wait_done`, `brush/cores.py`).
        journal (A-1) — the path of a .jsonl file: every pass, removal, drying, setting, wiping and loading of a brush write a line
        into it themselves, in the form in which `brush.replay` reads it (`brush/journal.py`); the first line — the canvas. The file
        is written anew. The rollback of a snapshot cuts the journal too. None — there is no journal.
        px_on_mm — the scale of the canvas (item 9): needed if the width or the step of the brush are given in millimetres
        (`Brush(..., width_mm=, step_mm=)`); None — the brush only in pixels, as before.
        grain (item 5b) — the relief of the ground, the interweaving of the threads: (the step of a thread in mm, the depth in thicknesses of the film[, seed]) — needs
        `px_on_mm`; None — the ground is smooth, everything as before.
        seed (A-9) — the seed of the sheet: a pass without its own seed takes the seed from the sheet, the stage and the subject (`mark`) and its points, and
        not from the number of the pass — an insertion or a removal of a pass does not change the seeds of the others (`pass_seed`).
        measure (3g, K-1) — a pass answers with a measure of the trace (`Answer`: the colour, the covered, the gaps, the width, the wet, the breaks,
        the edge); False (or `h.measure = False` for the time of a batch) — only the rectangle, as before: the counting is 5–10 % faster.
        It does not affect the pixels, the brush or the journal.
        hints (5b) — the hints along the way: the line `hint: <fact> — at hand: <tool>, <tool>` in stderr (`Hint`)
        at a border (mark, save, close, the end of the process); None — by the environment `KIST_HINTS` (0 — none), otherwise
        on; False — no. The memory — `<journal>.hints.json`. It does not affect the pixels, the brush or the journal (`h.hints`)."""
        self.measure = bool(measure)
        self.width = int(width)
        self.height = int(height)
        self.ground_srgb = tuple(float(v) for v in ground)
        self.ground = to_linear(ground).astype(np.float32)
        self._layers = {}   # name -> Layer, in the order of creation: the first — the bottom one; outside — `layers`, read only
        self._counter = 0
        self.seed = int(seed)
        self._stage = self._subject = None   # from the last `mark`: the seed of a pass that has none of its own (A-9)
        self._replays = {}        # A-9: how many passes with the same stage, subject and points have already landed; None — no counting
                                  # (a replay of a journal without "seeds": "tree": the seeds from the number of the row, a `.npz` — the former one)
        self.px_on_mm = None if px_on_mm is None else float(px_on_mm)
   # the cut (item 9): the arrays — a rectangle of the canvas with the corner (x0, y0); the coordinates everywhere — of the whole canvas
        self.x0 = self.y0 = 0
        self.full_width, self.full_height = self.width, self.height
        self._snapshots = []         # item 11b: the live snapshots (weak references) — they get a copy of the pixels before every write
        self.grain = None         # item 5b: (the step of a thread, mm; the depth in thicknesses of the film; the seed) or None
        self._grain = None
        if grain is not None:
            if self.px_on_mm is None:
                raise ValueError('grain: the step of the thread is given in mm — the canvas needs px_on_mm')
            step, depth, seed = (tuple(grain) + (0,))[:3]
            self.grain = (float(step), float(depth), int(seed))
            self._grain = Grain(float(step) * self.px_on_mm, float(depth) * _GRAIN[0], int(seed))
        self.journal = None
        self._outside_journal = False  # a copy of the canvas in another process: its passes do not get into the journal
        self._core_count = None if cores is None else int(cores)   # 2b: None — it will be decided by the first pass (`cores.core_count`)
        self._cores = None   # the queue of passes on the cores (`cores.Cores`); it is started by the first pass
        if self._core_count is not None and self._core_count < 1:
            raise ValueError('cores: the number of processes from 1')
        self._hand = _hand_along_handle() if journal is not None else None   # Rm-3: hand.json — before the header of the journal
        if journal is not None:
            from .journal import Journal
            self.journal = Journal(journal, self)
        self._hints = Hints(self, _hints_enabled(hints), journal)

    def _writes(self):
        zh_ = getattr(self, 'journal', None)
        return zh_ if zh_ is not None and not zh_.pause else None

    @property
    def hints(self):
        """5b: the hints along the way (`brush/hints.py`) — what has been said and what waits: `print(h.hints)`; to switch off —
        `h.hints.off()` or one kind `h.hints.off('series')`."""
        p_ = self.__dict__.get('_hints')
        return _WITHOUT_HINTS if p_ is None else p_

    def _p_(self):
        """The hints, if they are listening to this canvas now (not a cut, not a probe, not a replay), otherwise None."""
        p_ = self.__dict__.get('_hints')
        return None if p_ is None or p_.quietly(self) else p_

    def _taken(self, name):
        """Sv-1: the instrument that stands "at hand" by the hints has been called (the eye is counted by `_Eye`)."""
        p_ = self._p_()
        if p_ is not None and not self.__dict__.get('_in_eye'):
            p_.called(name)

    def summary(self, stage=None):
        """Sv-1: the summary of the stage in lines (not more than 12): the passes and the answers read, the ragged ones, the gaps, the tone of the trace from the named one,
        the invisible under the top layer, the ones without a trace, the most monotonous place with a frame, the hints whose instruments have not been called.
        stage — a name; None — the stage that is being written now. The answer — a string with `.numbers`; empty — there are no passes in the stage or the hints are
        switched off. It prints itself at `save` and at a change of the stage by a mark. It only reads."""
        from .summary import Summary
        self._border()
        p_ = self._p_()
        if p_ is None:
            return Summary()
        return p_.summary(p_.stage_summary(self) if stage is None else stage)

    def _eye(self, name):
        return _Eye(self, name)

    def mark(self, text='', stage=None, subject=None, intention=None, **more):
        """A-6: a row-mark of the journal {"mark": the text, "stage", "object", "intent", …}: the beginning of a stage or of a subject. The stage and the
        subject of a mark go as the fields "stage" and "object" into all the lines after it until the next mark changes them
        (at a pass, a removal and a note you can give your own). more — any fields of JSON (the intention, the measure). The replay does not execute the row."""
        was = (self._stage, self._subject)
        if stage is not None:
            self._stage = stage
        if subject is not None:
            self._subject = subject
        if self.__dict__.get('_hand') is not None:
            self._hand.mark()   # Rm-3: a new stage or subject — the hand pauses
        p_ = self._p_()
        if p_ is not None and (p_._first or was != (self._stage, self._subject)):
            if was[0] != self._stage:
                self._border()   # Sv-1: the summary of the former stage — by the passes counted up
            p_.mark(self, text, stage, subject, was[0])   # 5b: a change of the stage or of the subject — a border of the hints
        zh_ = self._writes()
        if zh_ is None:
            return
        if stage is not None:
            zh_.stage = stage
        if subject is not None:
            zh_.subject = subject
        from .journal import to_json
        d_ = zh_._intention({'mark': str(text)}, intention=intention)
        for k_, v in more.items():
            if k_ in d_:
                raise ValueError(f'mark: the field {k_} is already there')
            d_[k_] = to_json(v)
        zh_.line(d_)

    def note(self, what, stage=None, subject=None):
        """A-6, K-11: the row {"note": what} — anything of JSON: the rejected variants, the measures before and after, what was seen on
        the crop and what was changed. The replay skips it; `python -m brush.replay --list` shows it."""
        zh_ = self._writes()
        if zh_ is not None:
            from .journal import to_json
            zh_.line(zh_._intention({'note': to_json(what)}, stage, subject))

   # ------------------------------------------------------------------ cores
    def _queue(self):
        """The queue of passes on the cores (`cores.Cores`) or None — the canvas counts itself: one core, the canvas — a cut or a copy in a
        child process. It is started by the first pass."""
        ya = self.__dict__.get('_cores')
        if ya is not None and ya.h_ is not self:   # the canvas has been assembled by a copy of the fields of another (`__dict__.update`): the queue — not its own
            ya = self._cores = None
        if ya is not None:
            if ya.pid == os.getpid():
                return ya
            self.in_child()
            return None
        n = self.__dict__.get('_core_count', 1)
        if n == 1:
            return None
        from . import cores as Ya
        n = Ya.number_cores(n) if Ya.can() else 1
        self._core_count = n
        if n == 1:
            return None
        self._cores = Ya.Cores(self, n)
        return self._cores

    def in_child(self):
        """The canvas with a queue has turned out in a child process (fork): the queue — of the parent, the layers — in memory shared with it. Before
        a write the child takes the layers to itself (by a copy) and counts itself, on one core: its passes are not seen by the parent, as before."""
        ya = self._cores
        if ya._waiting:
            raise RuntimeError('the canvas in a child process: at the branch the parent had passes not counted up — before '
                               'the branch call h.wait_done()')
        self._cores, self._core_count = None, 1
        for with_ in self._layers.values():
            with_._wait = None
            for field in Layer._ALL:
                a = getattr(with_, '_' + field, None)
                if _in_common(a):
                    setattr(with_, '_' + field, a.own_paint() if isinstance(a, Tiles) else np.array(a))

    def _border(self, writing=False):
        """Before what reads or changes the canvas past a pass: the passes of the queue are counted up. writing=True — and in a child process
        the layers are its own (`_in_child`)."""
        r_ = self.__dict__.get('_hand')
        if r_ is not None and r_.waits:   # Rm-4: the finishing of the hand — before a reading and before an edit past a pass
            r_.examine(self)
        ya = self.__dict__.get('_cores')
        if ya is None or ya.h_ is not self:
            return
        if ya.pid == os.getpid():
            ya.border()
        elif writing or ya._waiting:
            self.in_child()

    def compute(self):
        """E-1: to count up the passes that are still being counted on the cores. The canvas, the layers and the brushes do this themselves before any reading
        (`picture`, `h.layers[…].thickness`, `probe`, `save`, the drying, `brush.copy()`…); to call it yourself — before a measure of
        the time, before a branch of the process and if you hold an array of a layer taken before the passes (it does not wait for the counted up one)."""
        self._border()

    def close(self):
        """To count up the passes and to stop the processes of counting (they will be started again by the next pass); the journal — to close."""
        ya = self.__dict__.get('_cores')
        if ya is not None and ya.h_ is self and ya.pid == os.getpid():
            ya.close()
        p_ = self._p_()
        if p_ is not None:
            p_.relief(self)   # M-2: the canvas is counted up
            p_.border(self)
        if getattr(self, 'journal', None) is not None:
            self.journal.close()

    def __del__(self):
        ya = self.__dict__.get('_cores')
        if ya is not None and ya.h_ is self and ya.pid == os.getpid():
            try:
                ya._stop()
            except Exception:   # noqa: BLE001 — the interpreter is closing
                pass

   # ------------------------------------------------------------------ layers
    def _layer(self, name):
        if name not in self._layers:
            self._layers[name] = Layer(self.height, self.width, shared=self.__dict__.get('_core_count', 1) != 1)
        return self._layers[name]

    def layer(self, name):
        self._border(writing=True)
        return self._layer(name)

    def memory(self):
        """How much memory the fields of every layer take in reality, in bytes (name -> bytes): at a layer in tiles — only the
        touched tiles (an even tile — one number); the same at a layer of the canvas on the cores (the tiles in shared memory)."""
        self._border()
        return {name: sum(getattr(a, 'byte', a.nbytes if isinstance(a, np.ndarray) else 0)
                         for a in (getattr(with_, p_) for p_ in Layer._ALL) if a is not None)
                for name, with_ in self._layers.items()}

    @property
    def layers(self):
        """The layers from the bottom up (name -> Layer), read only: to take a layer away — `remove_layer`, the order — `layer_order` (both
        write a row into the journal; an edit past them the journal would not see, and the replay would silently part)."""
        r_ = self.__dict__.get('_hand')
        if r_ is not None and r_.waits:   # Rm-4: the finishing of the hand — before any reading of the canvas
            r_.examine(self)
        return _Layers(self._layers)

    @layers.setter
    def layers(self, v):
        raise AttributeError(_Layers.ERROR)

    def remove_layer(self, name):
        """To take a layer away with all its paint; in the journal — the row {"layer_drop": name}. The rollback of a snapshot taken before this
        will put the layer back in its place with its pixels (the journal will come back too). To look without a layer, changing nothing —
        `h.view(…, without=['forest'])`, `h.views(…, without=['forest'])`."""
        if name not in self._layers:
            raise KeyError(f'remove_layer: there is no layer {name!r} (there are: {list(self._layers)})')
        if (self.x0, self.y0, self.width, self.height) != (0, 0, self.full_width, self.full_height):
            raise ValueError('remove_layer: a layer cannot be taken away on a cut — `write_in` will not take it away; take it away on the canvas')
        self.__dict__['_fixes'] = self.__dict__.get('_fixes', 0) + 1   # 2g: an edit of the canvas — the variants read before it are no good
        self._border(writing=True)
        zh_ = self._writes()
        if zh_ is not None:
            zh_.line(zh_._intention({'layer_drop': str(name)}))
        for r in getattr(self, '_snapshots', []):   # the snapshot in which the layer was — the layer itself: after this nothing is written into it
            with_ = r()
            if with_ is not None and with_.canvas is self and name in with_.names and name not in with_.removed:
                with_.removed[name] = self._layers[name]
        del self._layers[name]

    def poryadok_sloev(self, names):
        """A new order of the layers from the bottom up — all the names, each once; in the journal — the row {"layer_order": the names}."""
        self._taken('poryadok_sloev')
        names = [str(and_) for and_ in names]
        if sorted(names) != sorted(self._layers) or len(set(names)) != len(names):
            raise ValueError(f'layer_order: all the layers are needed once each — there are {list(self._layers)}, given {names}')
        self._border(writing=True)
        self.__dict__['_fixes'] = self.__dict__.get('_fixes', 0) + 1   # 2g: an edit of the canvas — the variants read before it are no good
        zh_ = self._writes()
        if zh_ is not None:
            zh_.line(zh_._intention({'layer_order': names}))
        self._layers = {and_: self._layers[and_] for and_ in names}

    def stroke(self, points, color=None, brush=None, layer='base', seed=None, opacity=1.0,
              layout='bands', load=None, mix_below=False, touch=None, bands=None, along_ridges=None, even_const=None, supply=None, polyline=False, load_along=None, fibres=None, pressure_hand=False,
              stage=None, subject=None, intention=None, thinner=None):
        """To lay a pass.

        stage, subject, intention (A-6) — into the journal by the fields "stage", "object", "intent" (the stage and the subject without them — from
        the last `mark`); they do not affect the pixels. A pass that has left no trace — the warning `EmptyPass` with a reason.

        points — (x, y, pressure 0–1, dt_ms[, tilt_°, azimuth_rad, turn_°]); only (x, y) is possible —
        then the pressure "the entry — the body — the exit" is built by itself.
        color — sRGB 0..255: one paint (r, g, b) or several [(rgb, the share), ...]; None — the paint
        loaded by the brush (`brush.load`). the laying out of the paints on the brush: 'bands', 'row', 'mix' (strands of hairs by the
        paints — bands already), 'tip', 'mixed_in' (Nt-5: the paints mixed on the brush, every hair carries the mixture by the shares).
        load — 'wipe', 'usual', 'impasto_' or a number; None — as at the brush.
        mix_below — to mix also with the wet paint of the layers under this one (by default only its own layer).
        bands (item 13) — the loading of several thick paints in pieces: (the width of a band, the length of a piece of paint in it), px of the canvas;
        either of the two — None (as it was: a band per paint, a band for the whole stroke).
        even_const (item 15) — 0–1: the fluid covering paint behind the pile closes up into an even layer (a flat body over the wet); None — no.
        supply (item 17) — for how many widths of the brush the paint lasts: the stroke starts densely and breaks into islands (a dry break-off);
        None — as at the brush (a full one: it does not run out along the stroke).
        fibres (K6) — 0–1, only with the load 'dry': the pile of a half-empty brush is combed — the body of the stroke is dense, the edge breaks
        with fibres along the stroke (in the journal "fibers"); None — as it was; with another load — ValueError.
        pressure_hand (K8.1) — the pressure of the points is led by the hand (in the journal — at "pressure_along"): a flat brush flat touches
        with the width by the pressure itself — one set weakly lands with the middle of the ferrule and opens up to the whole width by the pressure
        0.55; False — as it was: the brush lies flat with the whole width even at a light hand.
        touch — how a flat brush is set: 1 — flat (the whole width even at a light pressure), 0 — on the edge:
        a narrow trace, the width grows with the pressure; None — as at the brush (flat).
        polyline (K2) — the points — the raw path of the hand: it is led along the polyline itself, the angle stays an angle, the pressure and the angles between
        the points along a straight line, there is no entry and no exit (`brush.polyline`); it needs a pressure at the points. In the journal — "points".
        thinner (G-1) — 0–1, in the journal "medium": paint with oil and solvent — it lies thinner, more transparently, it flows
        (the grooves close up, as with `even_const`, and at non-covering paint too; the holes by the grain of the canvas are drawn in), the dry break-off (`supply`)
        is drawn out longer; a thick one (None, 0) holds the relief. With the load 'dry' and 0 — ValueError.
        The same seed and the same history of the brush — the same pixels."""
        r_ = self.__dict__.get('_hand')
        if r_ is None:
            return self._stroke(points, color, brush, layer, seed, opacity, layout, load, mix_below, touch, bands, along_ridges, even_const, supply, polyline, load_along, fibres, pressure_hand, stage, subject, intention, thinner)
        r_.before(self)   # Rm-4: the eye of the hand — the finishing of the last phrase up to the stroke, not in the middle of it
        try:
            return self._stroke(points, color, brush, layer, seed, opacity, layout, load, mix_below, touch, bands, along_ridges, even_const, supply, polyline, load_along, fibres, pressure_hand, stage, subject, intention, thinner)
        finally:
            r_.after(self)

    def _stroke(self, points, color, brush, layer, seed, opacity, layout, load, mix_below, touch, bands, along_ridges, even_const, supply, polyline, load_along, fibres, pressure_hand, stage, subject, intention, thinner):
        """`stroke` after the hand (Rm-4): the palette, the accepting of the stroke, the count, the second touch of the hand."""
        color = self._along_palette(color)   # M-1: the name of a mixture — its colour (`h.palette`)
        z_, zh_ = self._accept_stroke(points, color, brush, layer, seed, opacity, layout, load, mix_below, touch, bands,
                                   along_ridges, even_const, supply, polyline, load_along, fibres, pressure_hand, stage, subject, intention,
                                   thinner)
        more = self.__dict__.pop('_hand_more', None)
        if self.__dict__.get('_past'):          # K-3: the reassembly of what is touched — a pass outside it is only counted (the seed, the counter, the layer)
            return None
        ya = self._queue()
        response = ya.stroke(z_, brush, zh_) if ya is not None else self._compute_stroke(z_, brush, zh_)
        for line in more or ():               # Rm-3: the hand has torn the brush off along the stroke — the next touch is its row
            self.__dict__['_line_hand'] = line
            self.stroke(np.array(line['core'], np.float64), color, brush, layer, line['seed'], opacity, layout, load,
                       mix_below, touch, bands, along_ridges, even_const, supply, False, load_along, fibres, pressure_hand, stage,
                       subject, intention, thinner)
        return response

    def hand(self, on=True, force=None, who='model', finishing=None):
        """Rm-3: the hand leads the strokes like a human (the module `hand/`): a pass by the support points (`gesture`, `path_with_pressure`) and
        by ready points, a removal, a cut with a knife — the stroke is laid by its points, into the journal — its row ("core" and the intention in
        "arm_from"; the replay lays it itself, without the module). It is off by default. on — True / False; force — 0.15 by
        default, towards 0.3 the geometry of the stroke is wholly of the hand, above — sweeping (the ceiling — only from `hand.json`); who —
        'model' (itself) or 'order_' (by the word of a human). The handle of a human — `hand.json` (the launch folder, then `engine/`):
        "on" / "off" the model will not switch. A journal is needed: at a canvas without a journal the handle is not read, and the call —
        a refusal in a string. The answer — a string: what came out or why not.
        Rm-4: an enabled hand has an eye — it takes a piece of the canvas under the stroke once per place (when the stroke first enters
        a tile of 16 mm with its neighbours), after that it remembers its strokes itself (over wet paint it goes slower and lighter, at paint of another
        it slows down), and it finishes the islands of the ground inside what it has already covered with its strokes: a stroke along the long
        axis of an island (an island shorter than the width of the brush — one touch across it), the paint — the one lying next to it; such strokes
        in the journal — with "arm_fill". finishing — True / False (None — as it was; by default and in the handle — on).
        `h.rollback` brings the hand back too: whether it is on, the force, the finishing, who — as they were at the snapshot (the stream of the case of the hand —
        no: it leads the same piece otherwise)."""
        r_ = self.__dict__.get('_hand')
        if r_ is None:
            try:
                from hand.live import Canvashand
            except ImportError:
                return 'hand: there is no module hand/ next to brush/ — the hand is not on'
            r_ = self._hand = Canvashand(journal=getattr(self.journal, 'path', None))
        return r_.enable(self, on, force, who, finishing)

    def _under_hand(self, region):
        """Rm-4 (the eye of the hand, `hand/hand_eye.py`): what lies in a rectangle of the canvas (x0, y0, x1, y1) — (the showing through of the ground
        through the paint, as at `h.through`; the colour without light, linear; the wet — the greatest wetness of the layers where the paint
        is), float32. It only reads; on the cores it waits for the passes of this place (`Cores.wait_region`), not for the whole queue."""
        gy, gx = self._region(region)
        ya = self.__dict__.get('_cores')
        if ya is not None and ya.h_ is self:
            if ya.pid == os.getpid():
                ya.compute_region((gx.start, gy.start, gx.stop, gy.stop))
            elif ya._waiting:
                self.in_child()
        gap_map = np.ones((gy.stop - gy.start, gx.stop - gx.start), np.float32)
        color = np.empty(gap_map.shape + (3,), np.float32)
        color[:] = self.ground
        wet_amount = np.zeros_like(gap_map)
        for with_ in self._layers.values():
            a = np.asarray(with_._coverage[gy, gx], np.float32)
            p_ = getattr(with_, '_skip', None)
            if p_ is not None:
                p_ = np.asarray(p_[gy, gx], np.float32)
                color *= p_
                gap_map *= p_ @ np.array([0.2126, 0.7152, 0.0722], np.float32)
            color += (np.asarray(with_._color[gy, gx], np.float32) - color) * a[..., None]
            gap_map *= 1.0 - a
            np.maximum(wet_amount, np.asarray(with_._wetness[gy, gx], np.float32) * (a > 0.0), out=wet_amount)
        return gap_map, color, wet_amount

   # ------------------------------------------------------------------ the palette (M-1)
    @property
    def palette(self):
        """M-1: the palette of the mixtures of the canvas (`brush.palette.Palette`): `h.palette({name: colour})`, `h.palette.add(name,
        colour)`, `h.palette['name']`; a pass by a name — `color='name'` or by a list of names (a set)."""
        self._taken('palette')
        from .palette import Palette
        return Palette(self)

    def pick(self, brush, color, amount=None, layout='bands'):
        """D-1: the brush loads paint — a colour (r, g, b), a set [(rgb, the share), …] or the name of a mixture of the palette (a list of names);
        the amount — the share of a full brush (0–1]: the paint is alive, a stroke without a colour spends it (`Brush.load`); None — the brush is full
        at every stroke. The answer — the brush."""
        return self.palette.pick(brush, color, amount, layout)

    def _along_palette(self, color):
        if color is None or not isinstance(color, (str, list, tuple)):
            return color
        from .palette import allow, Nomix, from_file
        try:
            return allow(color, self.__dict__.get('_mixes', {}))
        except Nomix as e:
            raise from_file(e, self) from None

    def palette_from(self, region=None, sample=None, n=12, path=None, light=False):
        """M-1: n mixtures by a sample in a region of the canvas (the sample — as the target of the eye: a picture in the coordinates of the canvas, a path,
        a canvas; `lay_down`) — the draft `Draft` "name -> (r, g, b)" with the shares of the area and the paving of the sample with the mixtures;
        it starts nothing and lays nothing: `h.palette(d)` or your own edit. path — a PNG "the sample | the paving | the plates"."""
        self._taken('palette_from')
        from .eye import _frame, _target
        from .palette import palette_from
        if sample is None:
            raise ValueError('palette_from: a sample is needed (a picture, a path, a canvas) — in the coordinates of the canvas, as the target of the eye')
        frame = _frame(self, region)
        return palette_from(_target(sample, frame, light), n, path)

    @staticmethod
    def _parse_stroke(points, color, brush, layout, load, polyline, fibres):
        """The arguments of `stroke` -> (the points, the paints, the layout): a polyline — into core points, the colour — into paints; the canvas does not change."""
        from .brush import parse_color, polyline as _polyline
        if polyline:
            points = _polyline(points)
        if brush is None:
            raise ValueError('stroke: no brush given')
        if fibres and ((brush.load if load is None else load) != 'dry' or brush.shape == 'palette_knife'):
            raise ValueError('stroke: fibres ("fibers") — only with the load \'dry\' (a half-empty brush, not a palette knife)')
        if color is None:
            if brush._paint is None:
                if brush.thickness_film(brush.load if load is None else load) > 0.0:
                    raise ValueError('a pass without a colour: first brush.load(colour) (without a colour — only a wiped brush, load=0)')
                paints = parse_color(_WIPED, to_linear)   # U-1: a wiped brush (load 0) has no paint of its own — the colour is not needed and does not go into the trace
            else:
                paints, layout = brush._paint
        else:
            paints = parse_color(color, to_linear)
        return points, paints, layout

    def _accept_stroke(self, points, color, brush, layer, seed, opacity, layout, load, mix_below, touch, bands,
                       along_ridges, even_const, supply, polyline, load_along, fibres, pressure_hand, stage, subject, intention,
                       thinner=None):
        """Everything that `stroke` does with the canvas and the journal before the counting, in the order of the calls: the seed, the count of the repetitions of the seed, the counter,
        the layer, the rows of the journal (the brush and the pass). The answer: (the record of the pass for `_put` — the process of counting takes the same one, the journal
        or None)."""
        polyline_given = bool(polyline)
        given = points
        self.__dict__['_fixes'] = self.__dict__.get('_fixes', 0) + 1   # 2g: an edit of the canvas — the variants read before it are no good
        points, paints, layout = self._parse_stroke(points, color, brush, layout, load, polyline, fibres)
        if layout == MIXED_IN and bands is not None and any(v is not None for v in bands):
            warn_hint("stroke: bands= with the layout 'mixed_in' does nothing — the paints of the set are mixed on the brush into "
                          "one, there are no bands; in bands — the layout 'bands' or 'row'", stacklevel=2,
                          prefixes=(os.path.dirname(os.path.abspath(__file__)),))   # debt 4 Nt-5
        thinner = check_thinner(thinner, brush.load if load is None else load)
        seed_sheet = self.seed_stroke(points, stage, subject, take=True)   # and a pass with its own seed goes into the count of the repetitions
        if seed is None:
            seed = seed_sheet
        if thinner:
            self._taken('thinner')
        zh_ = self._writes()
        if zh_ is not None:
            name_brushes = zh_.brush(brush)
        elif getattr(self, '_outside_journal', False):
            self._outside_journal = 'strokes'
        self._counter += 1
        new_layer = layer not in self._layers
        self._layer(layer)
        p_ = self._p_()
        if p_ is not None:
            from .palette import color_names
            pick = brush._pick
            c_ = color if color is not None else (pick[0] if pick is not None and pick[2] is brush._paint else None)
            mix = color_names(c_) is not None
        label = None if p_ is None else p_.stroke_accepted(self, points, brush, load, layer, self._subject if subject is None else subject,
                                                       new_layer, paints, name_brushes if zh_ is not None else None, mix,
                                                       self._stage if stage is None else stage)
        if (brush.width_mm is not None or brush.step_mm is not None) and self.px_on_mm is None:
            raise ValueError('a brush in mm: px_on_mm is not set at the canvas')
        if zh_ is not None:
            from .journal import color_lines, to_json
            d_ = {'brush': name_brushes, 'layer': str(layer)}
            d_.update(color_lines(color))
            stroke_t = None if polyline_given or not hasattr(given, 'line') else given.line()
            if stroke_t is None:
                d_['core'] = to_json(np.asarray(points, np.float64))
            else:   # A-3: the points from `gesture` / `path_with_pressure` / `jab` — by support points
                if stroke_t.get('path_seed') == int(seed):
                    del stroke_t['path_seed']   # the seed of the path is the same as of the pass: the replay takes "seed"
                d_.update(stroke_t)
            d_['seed'] = int(seed)
            for field, v, as_no in (('opacity', opacity, 1.0), ('layout', layout, 'bands'), ('load', load, None),
                                     ('mix_below', bool(mix_below), False), ('touch', touch, None), ('ridges', along_ridges, None),
                                     ('level', even_const, None), ('reserve', supply, None), ('load_along', load_along, None),
                                     ('fibers', fibres, None), ('hand', bool(pressure_hand), False), ('medium', thinner, None)):
                if v is not as_no and v != as_no:
                    d_[field] = to_json(v)
            if 'pressure_along' in d_:   # Nt-2: the stroke `pressure_along` by support points — the replay leads the pressure by the hand and without "hand";
                if pressure_hand:   # the hand does not lead — "hand": false
                    del d_['hand']
                else:
                    d_['hand'] = False
            if bands is not None:
                for field, v in zip(('stripe', 'stripe_len'), bands):
                    if v is not None:
                        d_[field] = to_json(v)
            if getattr(brush, 'tufts', 0.0) > 0 and brush.shape != 'palette_knife':
   # K-14b: a stroke with a brush of tufts — not one band but the lines of the tufts; which — into the row of the stroke by the field "lines"
   # (the length of the touch, the width, the pressure of a tuft): they are read by the mirror of sameness. The counting is dry — the canvas is not touched
                from .laying import linii_hoda
                with in_mm(self.px_on_mm):
                    lines = linii_hoda(points, brush.v_pikselyah(self.px_on_mm), int(seed), hand=bool(pressure_hand), touch=touch,
                                       load=thin(thinner, brush.load if load is None else load, 1.0, None, None)[0] if thinner else load)
                if lines:
                    d_['lines'] = lines
            line = self.__dict__.pop('_line_hand', None)   # Rm-3: the touch of the hand after the first — the row is ready
            if line is None:
                line = zh_._intention(d_, stage, subject, intention)
                r_ = self.__dict__.get('_hand')
                fresh = None if r_ is None else r_.stroke(self, line, brush)   # the hand leads the stroke: its points and the row
                if fresh:
                    line, points = fresh[0], np.array(fresh[0]['core'], np.float64)
                    if len(fresh) > 1:
                        self.__dict__['_hand_more'] = fresh[1:]
            zh_.line(line)
            self.__dict__.setdefault('_frames', {})   # K-3: the frame of a pass — by the number of its row in the journal (`correct`)
            self._mark = zh_.line_count
        return dict(points=points, paints=paints, layout=layout, layer=layer, seed=int(seed), opacity=float(opacity),
                    load=load, mix_below=mix_below, touch=touch, bands=bands, along_ridges=along_ridges, even_const=even_const,
                    supply=supply, load_along=load_along, fibres=fibres, pressure_hand=bool(pressure_hand), thinner=thinner,
                    measure=bool(getattr(self, 'measure', True)), **({} if label is None else {'_p_': label}),
                    **({'alive': True} if color is None and isinstance(brush._paint, Loaded) else {})), zh_   # D-1: a stroke without a colour with live paint spends it

    def _put(self, z_, brush, why):
        """The counting of a pass by the record of `_accept_stroke` on this canvas (at the process of counting — on a cut of the canvas): the pixels of the layers and
        what is left on the brush. The answer: (the written rectangle with the measure of the trace — `Answer` — or None, the brush in pixels)."""
        from .brush import put_stroke
        layer, paints, even_const = z_['layer'], z_['paints'], z_['even_const']
        if z_['layout'] == MIXED_IN and len(paints) > 1:   # Nt-5: the paints of the set are mixed on the brush — every hair
            paints = mix_in(paints)   # carries their mixture by the shares; in the journal — the set and "layout" as given
        target = self._layers[layer]
        names = list(self._layers)
        below = tuple(self._layers[and_] for and_ in names[:names.index(layer)])
        lower = below[::-1] if z_['mix_below'] else ()
        k_ = brush.v_pikselyah(self.px_on_mm)
        lies = tuple(with_ for with_ in self._layers.values() if with_ is not target)   # item 13: the relief of the paint lying in other layers — of a half-empty brush
        turbidity = getattr(paints, 'turbidity', 1.0)
        load, turbidity, even_const, supply = thin(z_.get('thinner'), k_.load if z_['load'] is None else z_['load'],
                                                     turbidity, even_const, z_['supply']) if z_.get('thinner') else (z_['load'], turbidity, even_const, z_['supply'])
        if turbidity < 1.0:   # item 10, instrument 3: non-covering paint — it needs the relief of what lies under the layer
            kind = {'turbidity': turbidity, 'under': below, 'skip': lambda: self._skip(target)}
        else:
            kind = {}
        if k_.shape == 'palette_knife':   # "palette_knife": the knife stands on the hard under its layer — it needs the relief of the layers below
            kind['under'] = below
        if even_const:   # item 15: the fluid paint floods the relief of the layers under its own — the one seen through it in `relief`
            kind['even_low'] = (below, 1.0 - FILL)
        grain = {} if self._grain is None else {'grain': lambda x0, y0, x1, y1: self._grain_under(layer, x0, y0, x1, y1)}
        tapes = self._tapes_for(layer) if self.__dict__.get('_bands') else ()
        before = self._to_records if getattr(self, '_snapshots', None) else None
        if tapes:   # N-3: the edge of the tape — a step of the relief under the brush; what has landed by the edge — a sag
            grain = {'grain': lambda x0, y0, x1, y1: self._relief_bands(tapes, layer, x0, y0, x1, y1)}
            to_bands, snapshots = {}, before

            def before(p_, _s_=snapshots):
                if _s_ is not None:
                    _s_(p_)
                x0, y0, x1, y1 = (int(v) for v in p_)   # of the whole canvas; the arrays of a cut — from its corner
                to_bands['p_'] = (max(y0, self.y0), min(y1, self.y0 + self.height), max(x0, self.x0), min(x1, self.x0 + self.width))
                ya, yb, xa, xb = to_bands['p_']
                exists = yb > ya and xb > xa
                to_bands['h'] = np.array(target.thickness[ya - self.y0:yb - self.y0, xa - self.x0:xb - self.x0]) if exists else None
                to_bands['a'] = np.array(target.coverage[ya - self.y0:yb - self.y0, xa - self.x0:xb - self.x0]) if exists else None
        fields = {}   # 3g (K-1): the fields of the trace — to the answer of the pass (`answer.measure`)
        lay = None
        if z_.get('measure', True) and k_.thickness_film(k_.load if z_['load'] is None else z_['load']) > 0.0:
            from .meeting import Lay   # G-8: what lay under the brush — before the writing of the stroke (read only)
            lay = before = Lay(self, target, lower, getattr(k_, 'border', 0.0) > 0.0 and k_.shape != 'palette_knife', before)
        brush_load = k_._paint if z_.get('alive') else None   # D-1: the live paint of the brush — for a moment of the counting (on the cores such a stroke goes in the main one, in order)
        undermix = k_.spread_tone   # F-2: a medium without pigment — it has no undermixing, the strands of the brush do not paint it
        if getattr(paints, 'medium', False): k_.spread_tone = 0.0
        with in_mm(self.px_on_mm):   # D-8: the numbers of the physics — in px of this canvas (`mm.py`)
            try:
                meas = put_stroke(target, z_['points'], paints, k_, z_['seed'], z_['opacity'], why=why,
                                      layout=z_['layout'], load=load, lower=lower, touch=z_['touch'], bands=z_['bands'], neighbouring=lies, along_ridges=z_['along_ridges'], even_const=even_const, supply=supply, thinner=z_.get('thinner') or 0.0, fibres=z_['fibres'], hand=z_['pressure_hand'], recoil=recoil_along(z_['load_along'], k_), brush_load=brush_load, **grain, **kind,
                                      window=(self.x0, self.y0, self.full_width, self.full_height),
                                      before_record=before,
                                      measure=fields.update if z_.get('measure', True) else None)
                if tapes and to_bands.get('h') is not None:
                    from .tape import at_tape_edge
                    ya, yb, xa, xb = to_bands['p_']
                    t_ = np.asarray(z_['points'])
                    fluidity = max(float(z_.get('thinner') or 0.0), float(even_const or 0.0))
                    for l_ in tapes:
                        at_tape_edge(l_, target, to_bands['p_'], to_bands['h'], to_bands['a'], t_, self.px_on_mm, z_.get('thinner'), fluidity,
                                 (self.y0, self.x0))
                    after = np.array(target.thickness[ya - self.y0:yb - self.y0, xa - self.x0:xb - self.x0])
                    pressure = float(np.mean(t_[:, 2])) if t_.ndim == 2 and t_.shape[1] > 2 else 0.85
                    for l_ in tapes:
                        l_.flowed(to_bands['p_'], to_bands['h'], after, fluidity, pressure, self.px_on_mm)
                consumption = k_.__dict__.pop('_consumption', None)
                if consumption is not None:   # D-1: what is left after the stroke — of the brush (and of the one given in mm)
                    brush._change(brush_load.after(None, *consumption))
                if meas is not None and fields:
                    from .response import measure_trace
                    meas = measure_trace(self, meas, fields)
                    if lay is not None:
                        from .meeting import parse
                        parse(lay, meas, fields, paints, turbidity >= 1.0 and not z_.get('thinner') and z_['opacity'] >= 1.0)
                    from .response import BODY
                    from .under_top import under_top
                    under_top(self, layer, meas, fields, BODY * meas.__dict__['body'])   # Sl-1: what the layers above have covered (read only)
                    if '_p_' in z_ and '_trace' in meas.__dict__:   # Sv-1: the summary of the stage — the unfolding of the trace at once, by the same count; at the answer — on demand, as it was
                        from .response import _unfold
                        meas.__dict__['_sv'] = _unfold(meas.__dict__['_trace'])
                    if brush_load is not None:
                        meas.__dict__['remaining'] = brush.remaining
            finally:
                k_.spread_tone = undermix
                if k_ is not brush:
                    brush._left = k_._left
                    brush._picked = getattr(k_, '_picked', None)
                    brush._balance = getattr(k_, '_balance', None)   # 4v-5: the balance of the paint of the brush (`soft.Exchange.balance`) — and at a brush given in mm
        return meas, k_

    def _compute_stroke(self, z_, brush, zh_):
        """A pass accepted by `_accept_stroke` — at once, in this process."""
        scouting = self.__dict__.get('_scouting')
        if scouting is not None:   # U-2: the scouting of `variants` — only the frame of the pass against the region of the piece
            return scouting(self, z_, brush)
        why = {} if self.__dict__.get('_only_in') is None else _In_region(self._only_in, self.full_width, self.full_height)
        try:
            meas, k_ = self._put(z_, brush, why)
        finally:
            if zh_ is not None:
                zh_.after_stroke(brush)
        write_frame(self, why.get('frame'))
        self._account_empty(meas, z_['points'], k_, z_['opacity'], z_['load'], why, level=4, z_=z_)
        return meas

    def _account_empty(self, meas, points, k_, opacity, load, why, level=3, z_=None, at_once=True):
        """A pass without a trace — into the count of `empty` and with the word `Emptystroke` at the first of every kind (v4, 1d). z — the record of the pass:
        with the tag of the hints (`_p`) the pass goes into their count (5b: S5, S6, S8); at once — the pass is counted up at its own call."""
        kind = None
        if meas is None and not getattr(self, '_quietly', 0):
            cause = self._why_empty(points, k_, opacity, load, why)
            if cause is not None:
                kind = cause.split(':')[0].split(' — ')[0]
                if kind.startswith('pressure up to'):
                    kind = 'pressure below the threshold of touch'
                empty_strokes = self.__dict__.setdefault('empties', {})
                empty_strokes[kind] = empty_strokes.get(kind, 0) + 1
                if empty_strokes[kind] == 1:   # v4, 1d: one word per kind of reason, after that — the count (`h.empty`)
                    warnings.warn(Emptystroke('the pass has left no trace: ' + cause + f' (then "{kind}" — without words, the count — h.empty)'), stacklevel=level)
        if z_ is not None and '_p_' in z_:
            p_ = self._p_()
            if p_ is not None:
                p_.stroke_lay(self, z_['_p_'], meas, kind, at_once)

    @property
    def empty_strokes(self):
        """v4, 1d: how many passes of this canvas have left no trace — by the kind of the reason {kind: number}. The word `Emptystroke`
        sounds at the first pass of every kind, after that — only the count."""
        self._taken('empty_strokes')
        self._border()
        return dict(getattr(self, 'empties', {}))

    def seed_stroke(self, points, stage=None, subject=None, take=False):
        """A-9: the seed that `stroke(points, …)` will take without its own: from the seed of the sheet, the stage and the subject (its own or from the last
        `mark`), the points themselves and the one that this pass with such points is in the subject. It does not depend on the number of the pass:
        a pass inserted or taken away elsewhere does not touch the seeds of the others. take=True — that is what `stroke` does."""
        eh = self._stage if stage is None else stage
        resp_ = self._subject if subject is None else subject
        t_ = np.ascontiguousarray(points, dtype=np.float64)
        h = hashlib.blake2b(json.dumps([self.seed, None if eh is None else str(eh), None if resp_ is None else str(resp_),
                                        list(t_.shape)]).encode('utf-8'), digest_size=8)
        h.update(t_.tobytes())
        key = int.from_bytes(h.digest(), 'little') >> 1
        replays = self._replays if self._replays is not None else {}
        n = replays.get(key, 0)
        if take and self._replays is not None:
            self._replays[key] = n + 1
        return int.from_bytes(hashlib.blake2b(key.to_bytes(8, 'little') + n.to_bytes(4, 'little'),
                                              digest_size=4).digest(), 'little') & 0x7FFFFFFF

    def _why_empty(self, points, k_, opacity, load, why):
        """E-7: why a pass has left no trace — by where the pass ended (`why` from `put_pass`), and by the call.
        None — to be silent: the trace of the brush has all landed beyond the edge of the canvas, but the stroke came nearer to the edge than the width of the brush (a going
        beyond the edge — an ordinary thing, a piece is covered with a margin)."""
        t_ = np.asarray(points, np.float64).reshape(-1, np.shape(points)[-1] if np.ndim(points) == 2 else 2)
        x0, y0, x1, y1 = self.x0, self.y0, self.x0 + self.width, self.y0 + self.height
        W = float(k_.width)
        load_at = k_.load if load is None else load
        what = why.get('what')
        if float(opacity) <= 0.0:
            return f'opacity {opacity}'
        if not isinstance(load_at, str) and float(load_at) <= 0.0 and what != 'outside':
            return ('load 0: there is no paint of its own on the brush — it only disturbs the wet paint under itself (a blending), '
                    'and there is no wet paint of this layer under the stroke')
        if what == 'pressure 0' or (t_.shape[1] >= 3 and float(t_[:, 2].max()) <= 0.0):
            return 'pressure 0 along the whole stroke: the brush is above the canvas'
        if what == 'outside':
            far = t_[:, 0].max() < x0 - W or t_[:, 0].min() > x1 + W or t_[:, 1].max() < y0 - W or t_[:, 1].min() > y1 + W
            if not far:
                return None
            sl = why.get('trace')
            where = (f'the trace of the brush x {sl[0]}…{sl[2]}, y {sl[1]}…{sl[3]}' if sl is not None else
                   f'x {t_[:, 0].min():.0f}…{t_[:, 0].max():.0f}, y {t_[:, 1].min():.0f}…{t_[:, 1].max():.0f}')
            return f'the stroke outside the canvas: {where} at a canvas x {x0}…{x1}, y {y0}…{y1}'
        if what == 'empty':
            return 'the brush has touched but no paint has landed: the paint on the brush has run out (the supply, a dry brush; the live paint — `b.left`, to reload — `load`)'
        if t_.shape[1] >= 3:
            return f'pressure up to {float(t_[:, 2].max()):.3f} — below the threshold of touch of the strands of a brush {W:.1f} px wide'
        return 'the brush has not touched the canvas (the path is shorter than the step)'

   # the probe of a pass (item 9)
    def remove(self, points, tool='rag', width=40.0, seed=0, layer=None, stage=None, subject=None, intention=None):
        """K8.4: to take wet paint off along the stroke. points — (x, y, pressure[, …]), as at a pass (`path_with_pressure`, `gesture`, raw
        points); tool — 'rag' (a lump of cloth: it takes the wet, leaves a thin tone and bands of threads and folds along the
        stroke, once soaked — weaker) or 'scraper' (a hard edge across the stroke: down to the ground, what is taken — in a roll past the ends
        of the edge and in a lump at the lift), or 'stylus' (K-14a: the round hard end of the handle of the brush scratches a groove —
        the wet is not taken off but pushed aside into rolls at the sides, the volume the same; a pressure from 0.8 sits the end on the hard — a dry layer
        or the ground, weaker — the film under it, a groove in the paint; it takes no seed; the answer — `removal.Scratched`);
        width — the diameter of the lump, the length of the edge or the diameter of the end of the handle, px; layer — a name or None (all the layers).
        What is dry and set is not touched. In the journal — a row with "tool"."""
        from .removal import remove
        r_ = self.__dict__.get('_hand')
        if r_ is not None and r_.waits:   # Rm-4: the finishing of the hand — before the row of the removal in the journal
            r_.examine(self)
        if self.__dict__.get('_only_in') is not None:
            raise ValueError('variants: a removal cannot be made in a piece (the frame of a removal cannot be matched with a region) — remove before variants or take after')
        self.__dict__['_fixes'] = self.__dict__.get('_fixes', 0) + 1   # 2g: an edit of the canvas — the variants read before it are no good
        zh_ = self._writes()
        if zh_ is not None:
            from .journal import to_json
            d_ = {'tool': tool, 'size': to_json(width), 'core': to_json(np.asarray(points, np.float64)), 'seed': int(seed)}
            if layer is not None:
                d_['layer'] = str(layer)
            d_ = zh_._intention(d_, stage, subject, intention)
            fresh = None if self.__dict__.get('_hand') is None else self._hand.stroke(self, d_, None)   # Rm-3: the hand leads the stroke
            if fresh:
                d_, points = fresh[0], np.array(fresh[0]['core'], np.float64)
            zh_.line(d_)
        elif getattr(self, '_outside_journal', False):
            self._outside_journal = 'strokes'
        return remove(self, points, tool, width, seed, layer)

    def _grain_under(self, layer, x0, y0, x1, y1):
        """Item 5b: the grain of the ground in a rectangle of the canvas (it may go beyond the edge) — as a pass into the layer `layer` sees it:
        (the height of the grain under the paint of the layers below this one, the depth of the grain, the function of filling) — its own layer a pass will fill itself."""
        g = self._grain.height(x0, y0, x1, y1)
        xa, ya, xb, yb = max(x0, self.x0), max(y0, self.y0), min(x1, self.x0 + self.width), min(y1, self.y0 + self.height)
        if xb > xa and yb > ya:
            h = None
            for name, with_ in self.layers.items():
                if name == layer:
                    break
                t_ = with_.thickness[ya - self.y0:yb - self.y0, xa - self.x0:xb - self.x0]
                h = t_ if h is None else h + t_
            if h is not None:
                g[ya - y0:yb - y0, xa - x0:xb - x0] = self._grain.filled_area(g[ya - y0:yb - y0, xa - x0:xb - x0], h)
        return g, self._grain.depth, self._grain.filled_area

    def _relief_bands(self, tapes, layer, x0, y0, x1, y1):
        """N-3: the relief under a pass into the layer `layer`, as `_grain_under` gives it — with the step of the tapes: (the height, the depth,
        the filling); the own paint of a pass on the tape fills the step, like the grain, by the height of the tape."""
        t = tapes[0].relief(x0, y0, x1, y1)
        for l_ in tapes[1:]:
            t = t + l_.relief(x0, y0, x1, y1)
        gl_l = max(l_.height for l_ in tapes)
        if self._grain is None:
            return t, gl_l, lambda g, h: g * np.exp(-h / (_GRAIN[6] * gl_l))
        g, gl, filled_area = self._grain_under(layer, x0, y0, x1, y1)
        return g + t, max(gl, gl_l), lambda g, h: filled_area(g - t, h) + t * np.exp(-h / (_GRAIN[6] * gl_l))

    def rectangle_stroke(self, points, brush, seed=None, touch=None, color=None, exactly=None, **how):
        """The rectangle (x0, y0, x1, y1) of the canvas outside which a pass of the canvas neither reads nor writes; None — a pass of the canvas
        will not touch it. With the arguments of a pass (the colour and `**how` — the same as will go into `stroke`: the layer, the load, even_const, the layout,
        the supply…; without them — a pass with the default arguments, as with `exactly=True`) it is the frame of the pass itself: counted by its own count —
        the path, the brush, the strands, their lagging and their going aside — up to the place where the pass takes the canvas (7–14 % of the time of the pass), it does not touch
        the pixels; a pass with these arguments will never go outside it. It is wider than the trace of the strands by the margins of a pass: 8 px and a roll of wet
        paint (2 px + 0.15 of the width of the brush); at a soft brush — and the place of its hairs on the axis of the stroke (there it looks at the wet under
        itself). The seed — the same as will go into `stroke` (None — the seed of the sheet, `pass_seed`). A pass with other arguments (the load,
        the paint, the layout…) will lie otherwise: ask for its frame with its arguments."""
        self._taken('rectangle_stroke')
        if brush is None:
            raise ValueError('stroke_rect: no brush given')
        if exactly is False:
            raise ValueError('rectangle_stroke: exactly=False is gone — the frame is always by the count of the pass')
        self._border()
        how = dict(how)
        stage, subject = how.pop('stage', None), how.pop('subject', None)
        how.pop('intention', None)
        layer = how.pop('layer', 'base')
        color = self._along_palette(color)
        if color is None and brush._paint is None:
            color = (128, 128, 128)
        d_ = dict(opacity=1.0, layout='bands', load=None, mix_below=False, bands=None, along_ridges=None, even_const=None,
                 supply=None, polyline=False, load_along=None, fibres=None, pressure_hand=False, thinner=None)
        excess = [k_ for k_ in how if k_ not in d_]
        if excess:
            raise TypeError(f'rectangle_stroke: there is no argument {excess[0]} (the arguments — as at `stroke`)')
        d_.update(how)
        points, paints, layout = self._parse_stroke(points, color, brush, d_['layout'], d_['load'], d_.pop('polyline'), d_['fibres'])
        if seed is None:
            seed = self.seed_stroke(points, stage, subject)
        d_.update(points=points, paints=paints, layout=layout, layer=layer, seed=int(seed), touch=touch,
                 opacity=float(d_['opacity']), pressure_hand=bool(d_['pressure_hand']))
        h_ = self
        if layer not in self._layers:   # there is no layer yet: a pass would have started it empty, the top one
            h_ = Canvas.__new__(Canvas)
            h_.__dict__.update(self.__dict__)
            h_._layers = dict(self._layers)
            h_._layers[layer] = Layer(0, 0)
            h_._snapshots, h_._cores, h_._core_count = [], None, 1
        try:
            h_._put(d_, brush.copy(), _Onlyframe())
        except _Frame as e:
            r = e.args[0]
        else:
            return None
        if r[2] - r[0] < 3 or r[3] - r[1] < 3:
            return None
        p_ = (max(r[0], self.x0), max(r[1], self.y0), min(r[2], self.x0 + self.width), min(r[3], self.y0 + self.height))
        return p_ if p_[2] > p_[0] and p_[3] > p_[1] else None

    def section(self, region):
        """A cheap copy of a rectangle (x0, y0, x1, y1) of the canvas: all the layers (the colour, the coverage, the thickness, the wetness, the grip),
        the ground, the scale, the counter of the seeds. The fields of a section — in tiles of the same grid: the memory — only its tiles. The passes and the pictures on a section — in the coordinates of the canvas; a pass that is wholly
        inside the section (`rectangle_stroke` with the arguments of this pass) gives on it the same pixels as on the canvas. The canvas
        does not touch the section."""
        gy, gx = self._region(region)
        at_ = Canvas.__new__(Canvas)
        at_.__dict__.update(self.__dict__)
        at_.x0, at_.y0 = self.x0 + gx.start, self.y0 + gy.start
        at_._snapshots = []   # the journal — the same: the passes of the section are written into the journal of the canvas
        at_._cores, at_._core_count = None, 1   # the section counts itself, on one core
        at_._hints = None   # 5b: the section (variants, the search) is silent
        at_._replays = None if self._replays is None else dict(self._replays)
        at_.width, at_.height = gx.stop - gx.start, gy.stop - gy.start
        at_._layers = {}
        for name, with_ in self.layers.items():
            n_ = Layer.__new__(Layer)
            for field in Layer._ALL:
                a = getattr(with_, field)
                if a is not None or field in Layer._FIELDS:
                    setattr(n_, field, a.cutout(gy, gx) if isinstance(a, Tiles) else Tiles.from_(a[gy, gx], Layer._EMPTY.get(field, 0.0)))
            wet_amount = getattr(with_, '_wet', None)
            if wet_amount or (wet_amount is None and (with_.wetness.is_outside(gy, gx) if isinstance(with_.wetness, Tiles)
                                          else bool(np.asarray(with_.wetness).any()))):
                n_._wet = True   # 2g: there is wet in a layer outside the section too — a soft brush on the section gives the same answer as on the canvas
            at_._layers[name] = n_
        return at_

    def fit(self, section):
        """To put a section back into the canvas: its layers (and the new ones) lie in their place, the counter of the seeds — its own. A section written in
        another process, at a canvas with a journal — a warning: its passes are not in the journal."""
        if getattr(self, 'journal', None) is not None and getattr(section, '_outside_journal', False) == 'strokes':
            warnings.warn(Emptystroke('fit: the passes of the section have landed in another process — they are not in the journal; '
                                      'to put sections in processes — without a journal, or the passes — in this process'), stacklevel=2)
        p_ = (section.x0, section.y0, section.x0 + section.width, section.y0 + section.height)
        self._border(writing=True)
        self._to_records(p_)
        gy, gx = self._region(p_)
        for name, with_ in section.layers.items():
            c_ = self._layer(name)
            for field in Layer._FIELDS:
                getattr(c_, field)[gy, gx] = getattr(with_, field)
            if with_.skip is not None or c_.skip is not None:
                self._skip(c_)[gy, gx] = 1.0 if with_.skip is None else with_.skip
            if with_.runny is not None or c_.runny is not None:
                self._runny(c_)[gy, gx] = 0.0 if with_.runny is None else with_.runny
        self._counter = section._counter
        self._replays = section._replays
        self._stage, self._subject = section._stage, section._subject

    def variants(self, piece, n, region, cores=None, to_folder=None):
        """n attempts of one piece at once. piece(section, i) lays passes on a copy of the section `region` (x0, y0,
        x1, y1) — every copy in its own process (not more than the cores of the canvas and 16; the cores — their own number), from the canvas as it
        was at the call; i — the number of the variant 0…n-1: how the variants differ is decided by the piece (the points, the colours, the subject of the mark —
        the seeds of the passes — from the seed of the sheet, the stage, the subject of the mark and the points). The answer — a list of `Variant` (`brush/variants.py`): .picture (linear, as
        `picture` — the region), .response (what the piece returned), .number. The canvas and the brushes are not touched; the chosen one is laid by
        `take`. A pass of the piece whose frame (the trace with the margins) goes outside the region — ValueError with a hint.
        to_folder (M-8) — every variant also onto the disk, `<to_folder>/<i>/` (picture.png, journal.jsonl, variant.json,
        variant.pkl), and the sheet `<to_folder>/beside.png`: it can be chosen in another process — `load` the same .npz with the same
        journal and `take('<to_folder>/<i>')`. The canvas before this — `save`."""
        self._taken('variants')
        from .variants import variants
        return variants(self, piece, n, region, cores, to_folder)

    def take(self, variant, own_paint=False):
        """The chosen variant of `variants` — into the canvas and into the journal by its passes: the fields of the region, the rows of the journal,
        the brushes (the picked, the loaded), the counter and the seeds — the same as piece(h, i) would have given, written straight into the canvas; the other
        variants are forgotten. Between `variants` and `take` do not touch the canvas and the brushes — an edit of the canvas: ValueError.
        variant — a path too `<to_folder>/<i>` (M-8): into a canvas loaded from the same .npz (the fingerprint of the canvas is checked:
        not that one — ValueError, what is wrong); the pixels, the journal and the .npz — as at a piece straight in this canvas; the brushes of this process
        are not touched. C-1: the file of a variant is read without executing code from it — the folder can be someone else's; in it not
        the data of the engine — ValueError. own_paint=True — for its own folder, where the piece returned an object of its own class (an ordinary pickle:
        do not trust another's folder that way)."""
        self._taken('take')
        from .variants import take
        return take(self, variant, own_paint)

    def snapshot(self, region=None, brushes=()):
        """To remember the canvas for `rollback` (item 11b): the list of the layers, the counter of the seeds and all that the passes, the drying,
        the setting and `fit` will write afterwards — over the whole canvas, however many passes land. brushes — their memory (the picked, the loaded)
        comes back too. region — a rectangle that is copied at once (if the layers are written past `stroke`); without it the
        snapshot is free: the pixels are copied before a write, only the touched rectangle. A snapshot is good for
        many rollbacks; the snapshots taken after it are put out by its rollback. A dropped snapshot (no references) the canvas forgets. A rollback to it cuts the records of the senior
        snapshots to their length at the moment of its taking: the canvas after the rollback is the same as then."""
        self._taken('snapshot')
        self._border(writing=True)
        with_ = Snapshot()
        with_.canvas = self
        with_.number = getattr(self, '_number_snapshot', 0) + 1
        self._number_snapshot = with_.number
        with_.names = list(self.layers)
        with_.removed = {}
        with_.counter = self._counter
        with_.seeds = (None if self._replays is None else dict(self._replays), self._stage, self._subject)
        with_.brushes = [(k_, copy.deepcopy(k_._left), copy.deepcopy(k_._paint)) for k_ in brushes]
        with_.mixes = dict(self.__dict__.get('_mixes', {}))   # M-1: the rollback will bring the palette back too
        with_.tapes = [(l_, l_.sag.copy()) for l_ in self.__dict__.get('_bands', ())]   # N-3: and the tapes of the adhesive tape
        with_.at_once = [] if region is None else [self._copy(region, with_.names)]
        with_.records = []
        live_ones = [r for r in getattr(self, '_snapshots', []) if r() is not None]
        with_.senior = [(r, len(r().records)) for r in live_ones]   # the length of the records of the senior ones at the moment of taking (item 14 (b))
        with_.journal = None if getattr(self, 'journal', None) is None else self.journal.spot()   # A-5: the rollback will cut the journal too
        p_ = self._p_()
        with_.hints = None if p_ is None else copy.deepcopy(p_.count)   # 5b: the rollback will bring the count of the hints back too
        r_ = self.__dict__.get('_hand')
        with_.hand = None if r_ is None else r_.state()   # Rm: the rollback will bring the hand back too (on, the force, the finishing, who)
        self._snapshots = live_ones + [weakref.ref(with_)]
        return with_

    def _copy(self, region, names):
        where = self._region(region)
        return where, {name: tuple(None if getattr(self.layers[name], field) is None else getattr(self.layers[name], field)[where].copy()
                                for field in Layer._ALL) for name in names}

    @staticmethod
    def _skip(layer):
        """The array of the passing of a layer (item 10, instrument 3) — it is started with the first non-covering paint in the layer (in shared memory,
        if the layer is there)."""
        if layer.skip is None:
            layer.skip = Tiles(layer.color.shape, 1.0, shared=_in_common(layer.color))
        return layer.skip

    @staticmethod
    def _runny(layer):
        """The array of the track of the fluid brush of a layer (K4) — it is started with the first fluid stroke in the layer."""
        if layer.runny is None:
            layer.runny = Tiles(layer.thickness.shape, shared=_in_common(layer.thickness))
        return layer.runny

    def _to_records(self, region):
        """Before a write into a rectangle of the canvas: the former pixels — to every live snapshot (the layers that were at it)."""
        self.__dict__['_fixes'] = self.__dict__.get('_fixes', 0) + 1   # 2g: an edit of the canvas — the variants read before it are no good
        if not getattr(self, '_snapshots', None):
            return
        if region is None:
            region = (self.x0, self.y0, self.x0 + self.width, self.y0 + self.height)
        live_ones = []
        for r in self._snapshots:
            with_ = r()
            if with_ is None or with_.canvas is not self:
                continue
            live_ones.append(r)
            where = self._region(region)
            if where[0].stop > where[0].start and where[1].stop > where[1].start:
                with_.records.append(self._copy(region, [and_ for and_ in with_.names if and_ in self._layers and and_ not in with_.removed]))
        self._snapshots = live_ones

    def fix(self, cores=None, path=None, **retouch):
        """K-3, A-7: an edit after the fact — the rows of the journal of this canvas (`journal=`) are edited by a filter, on the canvas
        only what is touched is reassembled: after the call the canvas and the brushes — bit for bit as a full replay of the edited journal.
        The filter and the edit — the arguments of `brush.retroactive.fix_lines`: stroki_s ("4-200"), layer, stage, subject, mix,
        region (x0, y0, x1, y1); delete, color, new_swatch, dL, dC, dh, warmer, shift (dx, dy), load, pressure,
        nazhim_v, width. The former journal — `<journal>.before_fix`; the snapshots before the edit go out. path — a PNG "before | after" by
        the frame of what is touched 1:1. The answer — `brush.retroactive.Fix` (the rows edited, recounted, the share, the area, the time, how)."""
        from .retroactive import fix_canvas
        return fix_canvas(self, cores=cores, path_png=path, **retouch)

    def rollback(self, snapshot):
        """To bring the canvas back to a snapshot bit for bit: all the touched pixels of all the layers, the new layers taken away, the counter and the brushes of the snapshot
        former. The snapshot stays good (one can lay and roll back again); the snapshots taken after it go out."""
        self._taken('rollback')
        with_ = snapshot
        if not isinstance(with_, Snapshot) or with_.canvas is not self:
            raise ValueError('rollback: the snapshot is of another canvas')
        if not any(r() is with_ for r in self._snapshots):   # taken after the snapshot to which a rollback has already been made
            raise ValueError('rollback: the snapshot is gone')
        self._border(writing=True)
        self.__dict__['_fixes'] = self.__dict__.get('_fixes', 0) + 1   # 2g: an edit of the canvas — the variants read before it are no good
        for name in [and_ for and_ in self._layers if and_ not in with_.names or and_ in with_.removed]:
            del self._layers[name]   # the new layers; and a new layer of the same name as one taken away after the snapshot
        self._layers.update(with_.removed)   # the ones taken away after the snapshot — back in place, with their paint
        self._layers = {and_: self._layers[and_] for and_ in with_.names}   # the order of the snapshot
        with_.removed = {}
        ne_bylo = set()
        for where, arrays in reversed(with_.at_once + with_.records):
            for name, fields in arrays.items():
                for field, a in zip(Layer._ALL, fields):
                    if a is not None:
                        getattr(self.layers[name], field)[where] = a
                    elif getattr(self.layers[name], field) is not None:   # skip, runny: at the snapshot there was no such array in the layer
                        ne_bylo.add((name, field))
        for name, field in ne_bylo:   # and there is none again (2b): a layer with an empty `skip` the light would count as non-covering, `save` would write an extra array
            setattr(self.layers[name], field, None)
        with_.records = []
        for r, length in with_.senior:   # the canvas — as at the moment of taking: the records of the senior ones,
            senior = r()   # taken later, are not needed (item 14 (b))
            if senior is not None:
                del senior.records[length:]
        self._counter = with_.counter
        if getattr(with_, 'mixes', None) is not None and (with_.mixes or self.__dict__.get('_mixes')):
            self._mixes = dict(with_.mixes)
        self._replays, self._stage, self._subject = (None if with_.seeds[0] is None else dict(with_.seeds[0])), with_.seeds[1], with_.seeds[2]
        if getattr(with_, 'tapes', None):
            self._bands = [l_ for l_, _ in with_.tapes]
            for l_, sag in with_.tapes:
                l_.sag = sag.copy()
        else:
            self.__dict__.pop('_bands', None)
        if with_.journal is not None and getattr(self, 'journal', None) is not None:
            self.journal.rollback(with_.journal)
            r_ = self.__dict__.get('_frames')
            if r_ is not None:   # K-3: the frames of passes whose rows the rollback has taken away
                for n_ in [n_ for n_ in r_ if isinstance(n_, int) and n_ > self.journal.line_count]:
                    del r_[n_]
        p_ = self._p_()
        if p_ is not None and getattr(with_, 'hints', None) is not None:
            p_.count = copy.deepcopy(with_.hints)
        for k_, left, paint in with_.brushes:
            k_._left, k_._paint = copy.deepcopy(left), copy.deepcopy(paint)
        r_ = self.__dict__.get('_hand')
        if r_ is not None:   # Rm: the hand — as at the snapshot; the journal does not lie about it
            r_.restore(getattr(with_, 'hand', None))
        self._snapshots = [r for r in self._snapshots if r() is not None and r().number <= with_.number]

    def __getstate__(self):
        self._border()
        d_ = dict(self.__dict__)
        d_['_snapshots'] = []   # the snapshots — of this canvas in this process: they do not go into a copy or into a pickle
        d_['_cores'] = None   # the queue of passes and its processes — too: a copy will start its own
        d_['_hints'] = None   # 5b: the hints — of this canvas in this process
        d_.pop('_supply_grain', None)   # M-9: the supply of the height of the grain — of this process, counted anew
        if d_.get('journal') is not None:   # the file of the journal — of this process: a copy in another process writes past it
            d_['journal'], d_['_outside_journal'] = None, True
        return d_

    def __deepcopy__(self, memo):
        self._border()
        n_ = Canvas.__new__(Canvas)
        memo[id(self)] = n_
        for k_, v in self.__dict__.items():
            setattr(n_, k_, [] if k_ == '_snapshots' else None if k_ in ('journal', '_cores', '_hints', '_supply_grain') else copy.deepcopy(v, memo))
        if n_.__dict__.get('_core_count', 1) != 1:   # the copy counts on the cores, like the canvas: its layers — in shared memory
            for with_ in n_._layers.values():
                for field in Layer._ALL:
                    setattr(with_, field, _to_common(getattr(with_, field)))
        return n_

    def test(self, points, color=None, brush=None, region=None, light=True, **how):
        """A trial pass with a rollback: to lay it, to take the picture of the region (by default — of the changed rectangle),
        to return the canvas as it was. The brush is not dirtied (the pass goes with a copy of it). The answer: (the rectangle, the picture) —
        the picture linear float32 (`picture`), None — if the pass has not touched the canvas."""
        self._taken('test')
        if brush is None:
            raise ValueError('probe: no brush given')
        self._border(writing=True)
        seed = how.pop('seed', None)
        seed = self.seed_stroke(points, how.get('stage'), how.get('subject')) if seed is None else seed
        p_ = self.rectangle_stroke(points, brush, seed, color=color, exactly=True, **how)
        if p_ is None:
            return None, None
        self.__dict__['_quiet'] = self.__dict__.get('_quiet', 0) + 1   # 5b: the probe is silent
        with_ = self.snapshot()   # 11b: it copies only what the pass will touch
        zh_ = getattr(self, 'journal', None)
        if zh_ is not None:
            zh_.pause += 1   # the probe does not go into the journal
        try:
            meas = self.stroke(points, color, brush.copy(), seed=seed, **how)
            if meas is None:
                return None, None
            return meas, self.picture(light=light, region=region or meas)
        finally:
            if zh_ is not None:
                zh_.pause -= 1
            self.rollback(with_)
            self.__dict__['_quiet'] -= 1

    def _region(self, region):
        """A rectangle of the canvas (x0, y0, x1, y1) -> the slices of the arrays (at a section — shifted by its corner)."""
        if region is None:
            return slice(0, self.height), slice(0, self.width)
        x0, y0, x1, y1 = (int(round(v)) for v in region)
        x0, x1, y0, y1 = x0 - self.x0, x1 - self.x0, y0 - self.y0, y1 - self.y0
        x0, y0 = min(max(x0, 0), self.width), min(max(y0, 0), self.height)
        return slice(y0, max(min(y1, self.height), y0)), slice(x0, max(min(x1, self.width), x0))

   # ------------------------------------------------------------------ adhesive tape, a stencil (N-3)
    @property
    def tapes(self):
        """N-3: the tapes of the adhesive tape that lie on the canvas, in order (`brush.tape.Band`: the name, the mask, the layer, height_mm)."""
        return list(self.__dict__.get('_bands', ()))

    def _tapes_for(self, layer):
        return [l_ for l_ in self.__dict__.get('_bands', ()) if l_.catches(layer)]

    def tape(self, mask, layer=None, name=None, height_mm=None, stage=None, subject=None, intention=None):
        """N-3: a masking tape where `mask` (bool H×W of the canvas) is true. The paint of passes over the tape lies on the tape,
        and not on the canvas and not on the layer under it; the edge — a step of the height of the tape (0.1 mm — `height_mm`), the brush goes through it
        by the relief, as over a crest of dry paint: off the tape it does not come off as a break, at the edge over the canvas it reaches the bottom by the
        pressure and the thickness. layer — None: the tape on all the layers; a name — the tape only for passes into this layer (the others do not
        see it). name — the name of the tape (`remove_tape(name)`); None — "tape N". While the tape lies, `picture` under it — the colour
        of the ground and the paint on the tape; a stroke far from the tape is counted on the cores, a stroke whose frame touches the frame of the tape (with a margin of 6 px),
        — in this process, in its turn (Nt-3). In the journal — the row {"tape": …}. The answer — the tape."""
        from . import tape as S_
        if (self.x0, self.y0, self.width, self.height) != (0, 0, self.full_width, self.full_height):
            raise ValueError('tape: only on the whole canvas (not on a section and not in a variant)')
        mask = np.asarray(mask)
        if mask.shape != (self.height, self.width):
            raise ValueError(f'tape: the mask {mask.shape} — (height, width) of the canvas is needed ({self.height}, {self.width})')
        mask = mask.astype(bool)
        if not mask.any():
            raise ValueError('tape: the mask is empty, the band has nowhere to go')
        if layer is not None and not isinstance(layer, str):
            raise ValueError('tape: layer — the name of a layer or None (all the layers)')
        tapes = self.__dict__.setdefault('_bands', [])
        if name is None:
            n = len(tapes) + 1
            while any(l_.name == f'tape {n}' for l_ in tapes):
                n += 1
            name = f'tape {n}'
        if any(l_.name == str(name) for l_ in tapes):
            raise ValueError(f'tape: the tape "{name}" already lies (the tapes: {", ".join(l_.name for l_ in tapes)})')
        height_mm = S_.HEIGHT_MM if height_mm is None else float(height_mm)
        if not 0.0 < height_mm <= 1.0:
            raise ValueError('tape: height_mm — from 0 to 1 mm (a masking tape — 0.1)')
        self._border(writing=True)
        zh_ = self._writes()
        if zh_ is not None:
            d_ = {'tape': str(name), 'shape': [self.height, self.width], 'mask': S_.mask_to_row(mask)}
            if layer is not None:
                d_['layer'] = layer
            if height_mm != S_.HEIGHT_MM:
                d_['height'] = height_mm
            zh_.line(zh_._intention(d_, stage, subject, intention))
        l_ = S_.Band(name, mask, layer, height_mm)
        y0, y1, x0, x1 = l_.frame
        self._to_records((x0, y0, x1, y1))
        S_.put(self, l_)
        tapes.append(l_)
        p_ = self._p_()
        if p_ is not None:
            p_.tape_band(self, l_.name, mask)   # S22: the edge of the tape — into the fact "straightness"
        return l_

    def remove_tape(self, name=None, stage=None, subject=None, intention=None):
        """N-3: to take the tape `name` away (None — all, from the top down): the paint on it goes with it; under it — what was there before it, bit for
        bit; beyond the edge — the paint as it lay. At the edge — physics: fluid paint (the thinner, `even_const`) that has landed at the edge
        has crept under the tape by fractions of a mm (deeper with pressure), a thick one — no; the wet impasto that has landed across the edge breaks (a part
        of the body at the edge goes with the tape), the dry one (`dry_out`) is cut evenly. A tape under another tape — ValueError: first
        the upper one. In the journal — the row {"untape": …}. The answer — {name: {'bleed': px, 'break': px}}."""
        from . import tape as S_
        if (self.x0, self.y0, self.width, self.height) != (0, 0, self.full_width, self.full_height):
            raise ValueError('remove_tape: only on the whole canvas (not on a section and not in a variant)')
        tapes = self.__dict__.get('_bands') or []
        if not tapes:
            raise ValueError('remove_tape: there are no bands on the canvas')
        if name is None:
            remove = list(reversed(tapes))
        else:
            found = [l_ for l_ in tapes if l_.name == str(name)]
            if not found:
                raise ValueError(f'remove_tape: there is no tape "{name}" (the tapes: {", ".join(l_.name for l_ in tapes)})')
            l_ = found[0]
            above = [in_ for in_ in tapes[tapes.index(l_) + 1:] if (in_.mask & l_.mask).any() and (in_.layer is None or l_.layer is None or in_.layer == l_.layer)]
            if above:
                raise ValueError(f'remove_tape: on the tape "{l_.name}" lies "{above[0].name}" — it first')
            remove = [l_]
        self._border(writing=True)
        zh_ = self._writes()
        if zh_ is not None:
            zh_.line(zh_._intention({'untape': None if name is None else str(name)}, stage, subject, intention))
        result = {}
        for l_ in remove:
            y0, y1, x0, x1 = l_.frame
            self._to_records((x0, y0, x1, y1))
            result[l_.name] = S_.remove(self, l_)
            tapes.remove(l_)
        if not tapes:
            del self.__dict__['_bands']
        return result

    def _v_kuske(self, what, region):
        """2g: on a section of a variant the drying and the setting — only in the region of the piece (on the canvas without a region they would go over the whole)."""
        resp_ = self.__dict__.get('_only_in')
        if resp_ is None:
            return
        if region is None or not (resp_[0] <= region[0] and resp_[1] <= region[1] and region[2] <= resp_[2] and region[3] <= resp_[3]):
            raise ValueError(f'variants: {what} in a piece — only with region= inside the region of the piece {resp_} (without it on the canvas '
                             'it would go over the whole canvas); to dry the whole canvas — before variants or take after')

    def _v_zhurnal(self, what, share, layer, region):
        zh_ = self._writes()
        if zh_ is None:
            return
        from .journal import to_json
        d_ = {what: to_json(share)}
        if layer is not None:
            d_['layer'] = str(layer)
        if region is not None:
            d_['area'] = to_json(list(region))
        zh_.line(zh_._intention(d_))

    def dry(self, share=1.0, layer=None, region=None):
        """To take the wetness down by a share (1.0 — dry to the bottom). The time of the drying is set by the caller.
        region = (x0, y0, x1, y1) — to dry only this rectangle."""
        self._taken('dry')
        self._v_kuske('dry', region)
        self._v_zhurnal('dry', share, layer, region)
        self._to_records(region)
        where = self._region(region)
        for name, with_ in self.layers.items():
            if layer is None or name == layer:
                elementwise(with_.wetness, where, lambda w: clamp(np.subtract(w, np.float32(share)), 0.0, 1.0))

    def grab(self, share=0.5, layer=None, region=None):
        """To let wet paint set by a share (1.0 — a crust): the wetness is the same, but over such a layer
        a pass lies sharply and only slightly catches the laid paint. Fresh paint on top is not set."""
        self._v_kuske('grab', region)
        self._v_zhurnal('set', share, layer, region)
        self._to_records(region)
        where = self._region(region)
        for name, with_ in self.layers.items():
            if layer is None or name == layer:
                elementwise(with_.grip, where, lambda s: clamp(np.add(s, np.float32(share)), 0.0, 1.0))

    def soften(self, share=1.0, layer=None, region=None):
        """M-3: the partner of `dry` — oil over the dry: the top of the dried paint is wet again, and the blending (`load=0`),
        the rag, the scraper and the knife take this place as wet. share 0–1 (0 — nothing). Only the skin of the film soaks — not
        deeper than 0.25 h (0.1 mm) from the surface: thin writing comes alive wholly, at an impasto roll the body under the skin stands
        hard; a second call does not go deeper. The grip (`grab`) is taken off in the same measure. layer — a name or None (all of them,
        the depth — from the surface); region = (x0, y0, x1, y1). This is an edit of a place, not of the sheet: what is soaked again mixes
        with what is laid on top. In the journal — the row {"wet": …}. The answer — the area where the wetness has grown, px."""
        from .retouch import soften
        self._v_kuske('soften', region)
        self._v_zhurnal('wet', share, layer, region)
        self._to_records(region)
        return soften(self, share, layer, region)

    def press(self, points, brush=None, width=None, layer=None, depth=None, stage=None, subject=None, intention=None):
        """M-3: a stroke of the palette knife flat over the dried paint — to cut off what is above the plane of the knife: the tops of the dry roll,
        the crests of the impasto, a sharp bump. points — (x, y, pressure[, …]), as at a pass (`gesture`, `path_with_pressure`, raw points);
        brush — a palette knife (its width is taken) or width — the length of the edge, px. A pressure up to 0.3 — the knife goes over the tops and
        takes nothing; 0.6 — halfway to the body; from 0.9 the blade sits on the body of the paint under it (the median of the heights of the paint under
        the sole of 4 mm × the edge; the bare ground next to it does not count) and does not go lower: the crests of the impasto are cut down to its middle,
        and on an oblique stroke at the edge of the roll too; a roll on an even thin layer is cut down to the layer.
        depth — mm (None — without a limit): a careful stroke, the blade does not sit down in one pass more than that below the highest point under the knife.
        What is cut off (dry and wet) goes onto the knife and off the canvas; the colour of the layer stays in place, the ground and the grain are not cut. layer — a name
        (only it is cut, and not under whole paint of another layer) or None (all of them, from the top down). A brush of pile still does not crush what is dry. This is an edit of a place:
        the cut area is smooth, many of them — the sheet is like plastic (the hint "cut with a knife"). In the journal — a row with
        "tool": "knife". The answer — `Pressed`: `cut` px, `on_knife` (the volume), `share`, `deeper` mm, `why` — if it is empty."""
        from .retouch import press
        if self.__dict__.get('_only_in') is not None:
            raise ValueError('variants: a press cannot be made in a piece (the frame of a stroke cannot be matched with a region) — press before variants or take after')
        if (brush is None) == (width is None):
            raise ValueError('press: a knife is needed — brush=Brush(palette_knife) or width= (the length of the edge, px), one of the two')
        if brush is not None:
            if brush.shape != 'palette_knife':
                raise ValueError(f'press: this is a stroke of the knife — a brush of the shape "palette_knife", not "{brush.shape}" (pile does not cut what is dry)')
            if (brush.width_mm is not None or brush.step_mm is not None) and self.px_on_mm is None:
                raise ValueError('a brush in mm: px_on_mm is not set at the canvas')
            width = brush.v_pikselyah(self.px_on_mm).width
        r_ = self.__dict__.get('_hand')
        if r_ is not None and r_.waits:   # Rm-4: the finishing of the hand — before the row of the cut in the journal
            r_.examine(self)
        self.__dict__['_fixes'] = self.__dict__.get('_fixes', 0) + 1   # 2g: an edit of the canvas — the variants read before it are no good
        zh_ = self._writes()
        if zh_ is not None:
            from .journal import to_json
            d_ = {'tool': 'knife', 'size': to_json(width), 'core': to_json(np.asarray(points, np.float64)), 'seed': 0}
            if depth is not None:
                d_['depth'] = to_json(depth)
            if layer is not None:
                d_['layer'] = str(layer)
            d_ = zh_._intention(d_, stage, subject, intention)
            fresh = None if self.__dict__.get('_hand') is None else self._hand.stroke(self, d_, None)   # Rm-3: the hand leads the stroke
            if fresh:
                d_, points = fresh[0], np.array(fresh[0]['core'], np.float64)
            zh_.line(d_)
        elif getattr(self, '_outside_journal', False):
            self._outside_journal = 'strokes'
        resp_ = press(self, points, float(width), layer, depth)
        p_ = self._p_()
        if p_ is not None and resp_.cut:
            p_.cut(self, resp_._cells)
        return resp_

   # ------------------------------------------------------------ saving
    def save(self, path, over=None):
        """The state of the canvas into a .npz: the layers whole (and the track of the fluid brush, K4), the counter of the passes, the ground, the grain.
        over (K3) — (a dict, arrays) of the one who writes the file: the dict (JSON) — into the meta, the arrays — next to it under the names
        `x_<name>`; that is how `brush.replay` puts the brushes and the place in the journal into the file. The same canvas — the same file byte for byte.
        The answer — `Saved`: the path, the counter of the passes, `hints` — the new ones since the last output (M-2+M-4-2)."""
        self._border()
        meta = {'width': self.width, 'height': self.height, 'ground': self.ground_srgb,
                'layers': list(self.layers), 'counter': self._counter}
        if self._replays is not None and (self.seed or self._stage is not None or self._subject is not None):
            meta.update(seed=self.seed, stage=self._stage, subject=self._subject)
        if self.grain is not None:
            meta.update(grain=self.grain, px_on_mm=self.px_on_mm)
        elif self.px_on_mm is not None:
            meta.update(px_on_mm=self.px_on_mm)
        if self.__dict__.get('_mixes'):   # M-1: the palette — with the canvas (a replay from the point, `load`)
            from .journal import color_lines
            meta['palette'] = [[and_, color_lines(Paint(tuple(z_), z_.kind))] for and_, z_ in self._mixes.items()]
        if self._writes() is not None:
            self.journal.saved(path, self._counter)   # A-1: the row {"saved": …} — `load(…, journal=)` will continue from it
        p_, summary = self._p_(), ''
        if p_ is not None:
            summary = p_.saved(self, path)   # 5b: the count of the hints for this saving; the border
        if over is not None:
            meta['over'] = over[0]
        if self.__dict__.get('_bands'):   # N-3: the tapes — with the canvas: the mask, what is under it, the sag
            meta['tapes'], lenty_m = [], {}
            names = list(self.layers)
            for j, l_ in enumerate(self._bands):
                meta['tapes'].append({'name': l_.name, 'layer': l_.layer, 'height_mm': l_.height_mm,
                                      'under': {and_: sorted(fields) for and_, fields in l_.under.items() if and_ in names}})   # the layer is taken away — it is not there
                lenty_m[f'L{j}m'] = l_.mask
                lenty_m[f'L{j}z'] = l_.sag
                for and_, fields in l_.under.items():
                    for field, a in (sorted(fields.items()) if and_ in names else ()):
                        lenty_m[f'L{j}_{names.index(and_)}_{field}'] = a
        arrays = {'meta': np.array(json.dumps(meta, ensure_ascii=False))}
        if self._replays:   # A-9: the passes that have already landed with the same points in the subject
            k_ = np.array(sorted(self._replays), dtype=np.uint64)
            arrays['replays'] = np.column_stack([k_, np.array([self._replays[int(v)] for v in k_], dtype=np.uint64)])
        for i, with_ in enumerate(self.layers.values()):
            arrays[f'c{i}'] = with_.color
            arrays[f'a{i}'] = with_.coverage
            arrays[f'h{i}'] = with_.thickness
            arrays[f'w{i}'] = with_.wetness
            arrays[f's{i}'] = with_.grip
            if with_.skip is not None:
                arrays[f't{i}'] = with_.skip
            if with_.runny is not None:
                arrays[f'l{i}'] = with_.runny
        if meta.get('tapes'):
            arrays.update(lenty_m)
        if over is not None:
            arrays.update((f'x_{name}', a) for name, a in over[1].items())
        response = Saved(path, self._counter, [] if p_ is None else p_.new_cells(), summary)
   # like np.savez_compressed, but the time of the writing does not go into the archive: one canvas — one file. It is written next to it and takes its
   # place whole (1g): a break does not leave a broken file, and a file that a hard link looks at (the point of the replay
   # under the same `--save`) is not rewritten in place — the link breaks, the point stays as it was
        target = os.fspath(path) if isinstance(path, (str, os.PathLike)) else None
        dest = path if target is None else f'{target}.part{os.getpid()}'
        try:
            with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED, allowZip64=True) as z:
   # M-9: the fields are compressed in threads, in order and with the same zlib as at zipfile, — the file is the same byte for byte
                compressed = _along_order(_compress_npy, ((a,) for a in arrays.values()), self._threads())
                for (name, a), ready in zip(arrays.items(), compressed):
                    record = zipfile.ZipInfo(name + '.npy', date_time=(1980, 1, 1, 0, 0, 0))
                    record.compress_type = zipfile.ZIP_DEFLATED
                    with z.open(record, 'w', force_zip64=True) as f:
                        if not _fit_compressed(f, ready):
                            np.lib.format.write_array(f, np.asanyarray(a), allow_pickle=False)
            if target is not None:
                os.replace(dest, target)
        except BaseException:
            if target is not None and os.path.exists(dest):
                os.remove(dest)
            raise
        self._write_path_journal(path)
        if p_ is not None and target is not None:   # Sv-1: the summary — as a file next to it; an empty one — the former file next to it is removed
            nearby = target + '.summary.txt'
            try:
                if summary:
                    with open(nearby, 'w', encoding='utf-8') as f:
                        f.write(summary + '\n')
                elif os.path.exists(nearby):
                    os.remove(nearby)
            except OSError:
                pass
        return response

    def _write_path_journal(self, path):
        """M-10 (a): the path of the journal that describes the canvas — into a file next to it `<path>.path_journal` (full and relative to the `.npz`):
        `load` without `journal=` will take it for reading. Not into the `.npz` itself: the same canvas — the same file byte for byte, with whatever
        journal and wherever it was written (a replay, two processes). There is no journal — the former file next to it is removed."""
        if not isinstance(path, (str, os.PathLike)):
            return
        nearby = os.fspath(path) + '.path_journal'
        zh_ = self.journal_path
        if zh_ is None:
            if os.path.exists(nearby):
                os.remove(nearby)
            return
        z_ = {'path': os.path.abspath(zh_), 'nearby': os.path.relpath(os.path.abspath(zh_), os.path.dirname(os.path.abspath(path))),
             'counter': self._counter}
        with open(nearby + '.part', 'w', encoding='utf-8') as f:
            json.dump(z_, f, ensure_ascii=False)
        os.replace(nearby + '.part', nearby)

    @classmethod
    def load(cls, path, over=False, journal=None, cores=None, hints=None):
        """A canvas from a file of `save`. over=True (K3) — the answer (canvas, dict, arrays): what the writer has put into the file
        (`save(…, over=)`); the dict None — there is none of it in the file. journal (A-1) — the path of the journal with which the canvas was written:
        the journal is cut to the row {"saved": …} of this file and written on (an edit of stage 5 from `stage4.npz` — the rows of
        stages 5… go away). Without `journal=` (M-10 (a)) — the journal from `<path>.path_journal` only for reading (`journal_path`). There is no such row in the journal — ValueError. cores, hints — as at `Canvas(…)`; with a journal the hints
        take their count at this saving (`<journal>.hints.json`)."""
        with np.load(path) as d_:
            meta = json.loads(str(d_['meta']))
            fields = {}
            if 'px_on_mm' in meta:
                fields['px_on_mm'] = meta['px_on_mm']
            if 'grain' in meta:
                fields['grain'] = meta['grain']
            h_ = cls(meta['width'], meta['height'], meta['ground'], cores=cores, hints=False if journal is not None else hints, **fields)
            shared = lambda a, empty=0.0: Tiles.from_(a, empty, shared=h_._core_count != 1)   # 2v: in tiles; 2b: on the cores — in shared memory
            h_._counter = meta.get('counter', 0)
            h_.seed, h_._stage, h_._subject = int(meta.get('seed', 0)), meta.get('stage'), meta.get('subject')
            if 'replays' in d_:
                h_._replays = {int(k_): int(n) for k_, n in d_['replays']}
            if meta.get('palette'):
                from .palette import mix
                from .replay import _color
                h_._mixes = {and_: mix(and_, _color(polya_cveta)) for and_, polya_cveta in meta['palette']}
            for i, name in enumerate(meta['layers']):
                with_ = Layer.__new__(Layer)
                with_.color = shared(d_[f'c{i}'])
                with_.coverage = shared(d_[f'a{i}'])
                with_.thickness = shared(d_[f'h{i}'])
                with_.wetness = shared(d_[f'w{i}'])
                with_.grip = shared(np.clip(d_[f's{i}'], 0.0, 1.0)) if f's{i}' in d_ else shared(np.zeros(with_.wetness.shape, np.float32))
                with_.skip = shared(d_[f't{i}'], 1.0) if f't{i}' in d_ else None
                with_.runny = shared(d_[f'l{i}']) if f'l{i}' in d_ else None
                h_._layers[name] = with_
            if meta.get('tapes'):   # N-3: the tapes
                from .tape import Band
                h_._bands = []
                for j, resp_ in enumerate(meta['tapes']):
                    l_ = Band(resp_['name'], d_[f'L{j}m'], resp_['layer'], resp_['height_mm'])
                    l_.sag = np.array(d_[f'L{j}z'])
                    l_.under = {and_: {p_: np.array(d_[f'L{j}_{meta["layers"].index(and_)}_{p_}']) for p_ in fields} for and_, fields in resp_['under'].items()}
                    h_._bands.append(l_)
            h_._loaded_from = os.path.basename(os.fspath(path)) if isinstance(path, (str, os.PathLike)) else None
            if journal is not None:
                from .journal import Journal
                h_.journal = Journal(journal, h_, continue_=(path, h_._counter))
                h_._stage, h_._subject = h_.journal.stage, h_.journal.subject
                h_._hand = _hand_along_handle(journal)   # Rm-3: hand.json; the human and the grain — from the journal, if there are some
                if h_._hand is not None:
                    h_.journal.line({'note': 'hand', 'arm': h_._hand.header()})
                h_._hints = Hints(h_, _hints_enabled(hints), journal, fresh=False)
                if h_._hints.on:
                    h_._hints.loaded(h_, path, h_._counter)   # 5b: S3 — the start from this saving
            elif isinstance(path, (str, os.PathLike)) and os.path.isfile(os.fspath(path) + '.path_journal'):
                with open(os.fspath(path) + '.path_journal', encoding='utf-8') as f:   # M-10 (a): only for reading
                    record = json.load(f)
                zh_ = _find_journal(record, path)
                h_._journal_read = (zh_, h_._counter, record.get('path'),
                                    None if zh_ is None else _to_save(zh_, path, h_._counter))
            if over:
                return h_, meta.get('over'), {name[2:]: d_[name] for name in d_.files if name.startswith('x_')}
        return h_

    @property
    def journal_path(self):
        """M-10 (a): the path of the journal that describes the canvas — the one it writes (`journal=`), or the one taken for reading from the `.npz`
        (`load` without `journal=`, while no new passes have landed on the canvas); None — there is no journal. By it are read
        `sameness`, `regularity`, `views`, `manner`; the same for it — `python3 -m brush.replay <path>`."""
        zh_ = getattr(self, 'journal', None)
        if zh_ is not None:
            return zh_.path
        ch_ = self.__dict__.get('_journal_read')
        if ch_ is None or ch_[0] is None or ch_[1] != self._counter:
            return None
        return ch_[0]

   # ----------------------------------------------------------------- assembly
    def relief(self, y0=0, y1=None, x0=0, x1=None, full_level=False, grain=True):
        """The total thickness of the paint over the layers: the thickness accumulates from layer to layer.

        The top layer fills the unevenness of the lower one: under its paint the relief of the lower layers is taken
        weakened (at FILL = 70 % at full coverage) — otherwise the grooves of the lower pass
        show through the upper one and it seems transparent. full_level=True — a simple sum."""
        y1 = self.height if y1 is None else y1
        x1 = self.width if x1 is None else x1
        h = np.zeros((y1 - y0, x1 - x0), np.float32)
        for i, with_ in enumerate(self.layers.values()):
            if i and not full_level:
                h *= 1.0 - FILL * with_.coverage[y0:y1, x0:x1]
            h += with_.thickness[y0:y1, x0:x1]
        if grain and getattr(self, '_grain', None) is not None:
   # item 5b: the grain of the ground under the paint — a thin film goes by the threads, a thick one fills the pits
            all_total = sum(with_.thickness[y0:y1, x0:x1] for with_ in self.layers.values()) if self.layers else 0.0
            h += self._grain.filled_area(self._height_grain(y0, y1, x0, x1), all_total)
        return h

    def _height_grain(self, y0, y1, x0, x1):
        """M-9: the height of the grain of the ground under the rows y0:y1, the columns x0:x1 of the array of the canvas — from the supply in bands of
        `_BAND_GRAIN` rows over the whole width: the grain does not change, and the output of a large canvas counted it anew for every
        band and every look. The values are the same bit for bit (`Grain.height` is pointwise). The supply — of this process: it does not go into a copy and
        not into a pickle."""
        z_ = self.__dict__.get('_supply_grain')
        if z_ is None or z_[0] is not self._grain or z_[1] != (self.x0, self.y0, self.width, self.height):
            z_ = self._supply_grain = (self._grain, (self.x0, self.y0, self.width, self.height), {})
        bands, P_ = z_[2], _BAND_GRAIN
        parts = []
        for p_ in range(y0 // P_, -(-y1 // P_)):
            a = bands.get(p_)
            if a is None:
                a = bands[p_] = self._grain.height(self.x0, self.y0 + p_ * P_, self.x0 + self.width,
                                                   self.y0 + min(self.height, (p_ + 1) * P_))
            parts.append(a[max(y0 - p_ * P_, 0):min(y1 - p_ * P_, P_), x0:x1])
        return parts[0].copy() if len(parts) == 1 else np.concatenate(parts)

    def _without_ditches(self, y0, y1, x0, x1):
        """K9. A correction to the slope of the relief (by x, by y) for the light, or None if the layers do not lie on each other.

        `relief` takes the thickness of the lower layers under the paint of the upper one weakened — that is how their grooves are filled. But at the edge
        of the upper layer a step rises from this that the canvas does not have: a thin film seems to dig in the thick layer a ditch
        of its whole width, and the wall of the ditch under the light — a white contour around a pale stroke. The slope of the relief is the
        slope of the thickness of the layers (weakened under the paint above) and that very step: the thickness of a layer at a fall of its
        being covered. The step is counted here so that the light subtracts it; under the paint itself and in an open place it is
        exactly zero, there the light is the former bit for bit. The field of the count — the same 1 px as at the light. The step from the edge of a non-covering layer
        (the layer has `skip`) is not subtracted."""
        layers = list(self.layers.values())
        open_, veil, kx, ky = None, None, None, None   # the share of the relief not filled by the covering layers above and by the non-covering ones
        for i in range(len(layers) - 1, 0, -1):
            a = layers[i].coverage[y0:y1, x0:x1]
            if layers[i].skip is not None:   # a non-covering layer (a glazing, a veil): its step stays as it was —
                if a.any():   # with it the thresholds of item 10, instrument 3 are measured (`test_glazing`); the debt
                    veil = 1.0 - FILL * a if veil is None else veil * (1.0 - FILL * a)
            elif open_ is not None or a.any():
                open_ = 1.0 - FILL * a if open_ is None else open_ * (1.0 - FILL * a)
            t = layers[i - 1].thickness[y0:y1, x0:x1]
            if open_ is None or not t.any():
                continue
            if kx is None:
                kx, ky = np.zeros(t.shape, np.float32), np.zeros(t.shape, np.float32)
   # the same differences as in `light.factors`: the middle — the half-difference of the neighbours, the edge of the array — one-sided
            in_ = t if veil is None else t * veil
            kx[:, 1:-1] += (in_[:, 2:] + in_[:, :-2]) * (open_[:, 2:] - open_[:, :-2]) * 0.25
            kx[:, 0] += (in_[:, 1] + in_[:, 0]) * (open_[:, 1] - open_[:, 0]) * 0.5
            kx[:, -1] += (in_[:, -1] + in_[:, -2]) * (open_[:, -1] - open_[:, -2]) * 0.5
            ky[1:-1] += (in_[2:] + in_[:-2]) * (open_[2:] - open_[:-2]) * 0.25
            ky[0] += (in_[1] + in_[0]) * (open_[1] - open_[0]) * 0.5
            ky[-1] += (in_[-1] + in_[-2]) * (open_[-1] - open_[-2]) * 0.5
        return None if kx is None else (kx, ky)

    def picture(self, light=True, force=None, region=None, shadow=0.0, surface=None):
        """A ready picture, linear light, float32 (H, W, 3). region = (x0, y0, x1, y1) of the canvas: only it is counted
        (with the light — with a margin of 2 · `light.bleed_field()` + 1 px), and it equals the same place of the full picture. At a section the light
        at its edge is counted without neighbours: take a region not nearer than this margin to the edge of the section (if that is not the edge of the canvas).
        shadow — the strength of the cast shadow by the relief (item 20): 0 — none, the picture as it was; True — the working strength
        (`light.SHADOW_WORKING`); with the shadow the margin of the region — `light.SHADOW_FIELD` px bigger.
        G-2: with the light light paint returns the light that has left the slopes (`light.REFLECTION`), and light above white
        bleeds over to the neighbours (`light.bleed`) — white lead under the light does not grey. surface — the key of the output
        ('matte', 'semi_matte', 'varnish'; None — the default: a weak narrow specular without a haze): the specular and the saturation under a film of oil; without the light the key
        changes nothing; it does not touch the journal, the layers and the canvas."""
        _light.surface_output(surface)
        if region is None and not self.__dict__.get('_in_eye'):
            p_ = self._p_()
            if p_ is not None:
                p_.output(self)   # 5b: S4 — the canvas is output whole
        return self._picture(light, force, region, shadow, surface)

    def _picture(self, light, force, region, shadow, surface, in_bands=True):
        """`picture` without the hint of the output; in_bands=False — the region in one piece (the band of `png`)."""
        gy, gx = self._region(region)
        x0, y0, x1, y1 = gx.start, gy.start, gx.stop, gy.stop
        if not (light and (self.layers or getattr(self, '_grain', None) is not None)):
            return self._color(y0, y1, x0, x1)
        shadow = _force_shadows(shadow)
        bands = self._bands_pictures(y0, y1, x1 - x0) if in_bands else None
        if bands is not None:   # M-9: a large region — in bands in threads: the memory of a band, not of the canvas
            self._border()
            k_ = np.empty((y1 - y0, x1 - x0, 3), np.float32)

            def band(a, b):
                return self._picture_light(x0, a, x1, b, force, shadow, surface)
            with in_mm(self.px_on_mm):
                for (a, b), p_ in zip(bands, _along_order(band, bands, self._threads())):
                    k_[a - y0:b - y0] = p_
            return k_
        return self._picture_light(x0, y0, x1, y1, force, shadow, surface)

    def _picture_light(self, x0, y0, x1, y1, force, shadow, surface):
        """The picture with the light of the rows y0:y1, the columns x0:x1 of the array of the canvas in one piece (`picture`)."""
        with in_mm(self.px_on_mm):   # D-8: the height of the relief and the bleed in px of this canvas
            pp = _light.field_flow()
            field = (_light.FIELD_SHADOWS if shadow else 1) + 2 * pp
            ya, yb = max(0, y0 - field), min(self.height, y1 + field)
            xa, xb = max(0, x0 - field), min(self.width, x1 + field)
            h = self.relief(ya, yb, xa, xb)
            m_, b_ = _light.factors(h, _light.FORCE_ALONG_DEFAULT if force is None else force, shadow,
                                    self._without_ditches(ya, yb, xa, xb), surface)
            D = _light.shortfall(m_)
   # the bleed takes neighbours not farther than `pp` px: it is counted on the region with this margin, then cut out
            ca, cb = max(ya, y0 - pp), min(yb, y1 + pp)
            da, db = max(xa, x0 - pp), min(xb, x1 + pp)
            in_ = (slice(ca - ya, cb - ya), slice(da - xa, db - xa))
            k_ = _light.pour(_light.derive(self._color(ca, cb, da, db), m_[in_], b_[in_], D[in_], surface))
        return np.ascontiguousarray(k_[y0 - ca:y0 - ca + (y1 - y0), x0 - da:x0 - da + (x1 - x0)])

    def _color(self, y0, y1, x0, x1):
        """The colour of the paints without light, linear, float32 (H, W, 3), the rows y0:y1, the columns x0:x1 of the array of the canvas."""
        k_ = np.empty((y1 - y0, x1 - x0, 3), np.float32)
        k_[:] = self.ground
        for with_ in self.layers.values():
            a = with_.coverage[y0:y1, x0:x1, None]
            if with_.skip is not None:   # item 10, instrument 3: the non-covering paint of a layer darkens what is under it, at the showing through
                k_ *= with_.skip[y0:y1, x0:x1]
            k_ += (with_.color[y0:y1, x0:x1] - k_) * a
        return k_

   # -------------------------------------------------------------------- the eyes (brush/eye.py): they only read
    def view(self, region=None, scale=1.0, light=True, force=None, nearby=None, path=None, without=None, until=None,
               surface=None):
        """The canvas through the eyes: sRGB 8 bits (uint8) of the region, enlarged `scale` times; next to it — the sample with the same place and
        scale; path — a PNG of 8 bits; without=[layers] / until='layer' — as without these layers or only below a layer (B-5);
        surface — G-2, the key of the output ('matte', 'semi_matte', 'varnish'). The answer — `Row` (the same uint8) with the field `hints`:
        the new ones since the last output (M-2+M-4-2). In detail — `brush.eye.view`."""
        from . import eye
        top = not self.__dict__.get('_in_eye')
        with self._eye('view'):
            row = eye.view(self, region, scale, light, force, nearby, path, without, until, surface)
        if not top:
            return row
        row = row.view(Row)   # M-2+M-4-2: the same bytes, and the field `hints` — the new ones since the last output
        p_ = self._p_()
        row.hints = [] if p_ is None else p_.new_cells()
        return row

    def grid(self, sample=None, step=None, region=None, scale=1.0, laying='as_is', nearby=False, path=None, light=True):
        """M-6: a grid in px of the canvas with labels over the canvas or over a sample laid on the canvas (the laying 'as_is' — as
        `nearby` at `view`, 'fit', 'crop', 'stretch'); nearby=True — "the canvas | the sample". With the same scale and
        region as `view`. Only a picture. The answer — `Row` uint8 with the field `laying`. In detail — `brush.eye.grid`."""
        from . import eye
        with self._eye('grid'):
            return eye.grid(self, sample, step, region, scale, laying, nearby, path, light)

    def views(self, region=None, journal=None, without=None, until=None, size=500, path=None, light=True, target=None):
        """K-6: one sheet of the views of the canvas — the squint, the tone, the saturation, the warm-cold, the edges, the thickness, the wetness, the directions and
        the sizes of the passes (from the journal) — and a dict of their arrays; the target — its squint next to it. In detail — `brush.eye.views`."""
        from . import eye
        with self._eye('views'):
            return eye.views(self, region, journal, without, until, size, path, light, target)

    def overview(self, target, region=None, crop_count=4, window=300, size=800, path=None, light=True, without=None, until=None):
        """B-10: a sheet — the region from afar with frames of the places of the greatest difference with the target and these places 1:1 "the canvas | the target".
        In detail — `brush.eye.overview`."""
        from . import eye
        with self._eye('overview'):
            return eye.overview(self, target, region, crop_count, window, size, path, light, without, until)

    def sameness(self, subject=None, stage=None, region=None, strokes=None, layer=None, sample=None, journal=None,
                    path=None, cell=None):
        """K-12: the mirror of sameness — what is alike at the passes of a zone (the lengths, the tilts, the widths, the profiles of pressure, the brushes,
        the colours, the load) and the score "one technique with a tremor" 0–1 with a string in words; B-9 — whether the places are like a grid or
        like an even chance. The zone — by the journal of the canvas (or `journal` — the path of a .jsonl): the subject, the stage, the layer, the region
        (the centre of a pass), the passes (the numbers of the rows or the rows). Without a selection (a region — it is possible) — and the places: every subject by cells
        of `cell` mm (50), the worst with a frame and the words of what is narrow; `path` — a PNG map of the places over the canvas. In detail —
        `brush.sameness`."""
        from . import sameness as O_
        from . import eye
        with self._eye('sameness'):
            background = None
            if path is not None and subject is None and stage is None and layer is None and strokes is None:
                background = eye._kind(self, eye._frame(self, None), True)
            return O_.sameness(self._path_journal(journal, 'sameness'), subject, stage, region, strokes, layer, sample,
                                 path, cell, background)

    def regularity(self, subject=None, stage=None, region=None, strokes=None, layer=None, journal=None):
        """B-9: a measure of the regularity of the places, the tilts, the lengths and the step of the passes of a zone — 'grid', 'chance' 0–1 and 'word'.
        In detail — `brush.sameness.regularity_strokes`."""
        from . import sameness as O_
        with self._eye('regularity'):
            return O_.regularity(self._path_journal(journal, 'regularity'), subject, stage, region, strokes, layer)

    def _journal_for_reading(self):
        """The path of the journal of the canvas or, if the canvas has taken the journal from a `.npz` and the sheet was written on past this saving, — the bytes
        of the journal up to the row of this saving (the passes that the canvas does not have, the measures do not see). None — there is no journal."""
        zh_ = self.journal_path
        ch_ = self.__dict__.get('_journal_read')
        if zh_ is None or getattr(self, 'journal', None) is not None or ch_ is None or ch_[3] is None:
            return zh_
        with open(zh_, 'rb') as f:
            return f.read(ch_[3])

    def _path_journal(self, journal, what):
        if journal is not None:
            return journal
        zh_ = self._journal_for_reading()
        if zh_ is None:
            ch_ = self.__dict__.get('_journal_read')
            why = ''
            if ch_ is not None and ch_[0] is None:
                why = f' (the file <name>.npz.path_journal next to the .npz names the journal {ch_[2]}, and there is no such file — neither by this path nor next to the .npz)' if len(ch_) > 2 else ''
            elif ch_ is not None and ch_[1] != self._counter:
                why = (f' (the journal {ch_[0]} is taken from the .npz for reading and describes {ch_[1]} passes, and after the loading {self._counter - ch_[1]} more have landed '
                          f'without a journal — Canvas.load(…, journal=) writes them)')
            raise ValueError(f'{what}: the canvas has no journal{why} — Canvas(…, journal=\'sheet.jsonl\') or {what}(journal=the path of a .jsonl)')
        return zh_

    def gap_map(self, region=None, layer=None, threshold=0.5, area=4, hole_count=50, path=None, scale=1, without=None, until=None):
        """B-3: the map of the showing through — the share of the ground (or of what is under the layer `layer`) seen through the paint, per pixel — and the holes
        (a place from `threshold`, from `area` px) in a list with a frame, a centre and an area; `path` — a PNG "the canvas | the map".
        In detail — `brush.gap`."""
        from .gap import gap_map
        with self._eye('gap_map'):
            return gap_map(self, region, layer, threshold, area, hole_count, path, scale, without, until)

    def sweep(self, strokes, region=None, target=None, path=None, scale=1, cores=None, measure_kind=None, **parameter):
        """B-8: a batch of passes at several values of a parameter (`load=[0.006, 0.012, 0.025]`) — the variants in processes
        (`variants`), the sheet "before | the variants" and the measures of each; the canvas is not touched, the chosen one — `h.take(p[k])`.
        In detail — `brush.sweep`."""
        from .sweep import sweep
        with self._eye('sweep'):
            return sweep(self, strokes, region, target, path, scale, cores, measure_kind, **parameter)

    def manner(self, region=None, sample=None, region_sample=None, px_on_mm_sample=None, subject=None, stage=None,
               layer=None, journal=None, light=True, window=8.0, path=None, without=None, until=None):
        """K-4: a measure of the manner of a region by the picture — the palette and the mixtures, the spread of the tone and the colour in a spot, the edges hard and
        soft, the directions and the size of the texture; the passes — by the journal; with `sample` — its measure by the same ruler and the difference.
        In detail — `brush.manner`."""
        from .manner import manner
        with self._eye('manner'):
            m_ = manner(self, region, sample, region_sample, px_on_mm_sample, subject, stage, layer, journal, light,
                       window, path, without, until)
        p_ = self.__dict__.get('_hints')
        if sample is not None and p_ is not None:
            p_.manner(m_)   # 5g: S9 names "the colour in a spot" of the canvas and of the sample
        return m_

    def mean(self, region=None, light=False):
        """The mean colour of a region: {'L', 'C', 'h', 'rgb', 'hex'}, L — the grey scale 0–255. In detail — `brush.eye.mean`."""
        from . import eye
        with self._eye('mean'):
            return eye.mean(self, region, light)

    def transition(self, region, axis='x', step=8, light=False):
        """The fall of the tone across a joint (U-1): the profile L, the width 10–90 %, the greatest step at `step` px. In detail — `brush.eye.transition`."""
        from . import eye
        with self._eye('transition'):
            return eye.transition(self, region, axis, step, light)

    def difference(self, target, region=None, light=False, window=None, worst=5, path=None, palette_scale=10.0):
        """The canvas against a target (a picture, a canvas, a `.npz`, a function f(x, y)): a map of dL and a summary — the mean, σ, the worst windows.
        In detail — `brush.eye.difference`."""
        from . import eye
        with self._eye('difference'):
            return eye.difference(self, target, region, light, window, worst, path, palette_scale)

    def windows(self, target, width, n=3, region=None, tolerance=2.0, light=False):
        """The measure "a window of N widths" against a target. In detail — `brush.eye.windows`."""
        from . import eye
        with self._eye('windows'):
            return eye.windows(self, target, width, n, region, tolerance, light)

    def grey(self, target, n=200, region=None, light=False):
        """The measure "grey N" against a target. In detail — `brush.eye.grey`."""
        from . import eye
        with self._eye('grey'):
            return eye.grey(self, target, n, region, light)

    def darker(self, region, background, light=False, until=None):
        """The measure "the subject darker than the background by X": the background — a rectangle of the canvas or the target; until='layer' — the background on the canvas only with
        the layers below it (U-2). In detail — `brush.eye.darker`."""
        from . import eye
        with self._eye('darker'):
            return eye.darker(self, region, background, light, until)

    def grooves(self, region=None, width=12, light=True, force=None):
        """The measure "grooves, L": what is already `width` px, with the light of the relief. In detail — `brush.eye.grooves`."""
        from . import eye
        with self._eye('grooves'):
            return eye.grooves(self, region, width, light, force)

    def _in_bands(self):
        for y0 in range(0, self.height, _BAND):
            yield y0, min(self.height, y0 + _BAND)

    # -------------------------------------------------------------------- PNG
    def png(self, path, light=True, force=None, shadow=0.0):
        """A ready picture, a PNG RGB of 16 bits (sRGB). shadow — the strength of the cast shadow (item 20), 0 — none."""
        p_ = self._p_()
        if p_ is not None and not self.__dict__.get('_in_eye'):
            p_.output(self)   # 5b: S4 — the canvas is output whole
        self._border()
        def band(y0, y1):
            return v_16(from_linear(self._picture(light, force, (self.x0, self.y0 + y0, self.x0 + self.width, self.y0 + y1), shadow,
                                                   None, in_bands=False)))
        with in_mm(self.px_on_mm):   # M-9: the numbers of the scale — once here, the bands in threads do not substitute them
            _write_png(path, self.height, self.width, 3, _along_order(band, self._in_bands(), self._threads()))

    def _bands_pictures(self, y0, y1, width):
        """M-9: the rows of the region of the picture with the light — in bands [(a, b), …] or None (in one piece, as before). In bands —
        if the region is bigger than `_REGION_ENTIRELY` px (the count of the light holds about 180 bytes per px in memory: a canvas 6400×4000
        whole — 4.6 GB) or, with more than one thread, bigger than `_REGION_STREAMS` (a smaller one is quicker to count in one
        piece: every band has its own margin of light). A band — the same picture of the same place (it takes the margins of light itself),
        the values bit for bit."""
        line_count, n = y1 - y0, self._threads()
        if line_count < 2 or width < 1 or line_count * width <= (_REGION_ENTIRELY if n == 1 else _REGION_STREAMS):
            return None
        h = max(_BAND // 2, min(_REGION_ENTIRELY // width, -(-line_count // n)))
        if h >= line_count:
            return None
        return [(a, min(y1, a + h)) for a in range(y0, y1, h)]

    def _threads(self):
        """M-9: how many threads count the bands of the output and compress the fields — the cores of the canvas (as at the passes), not more than the cores that
        are given to the process, and not more than `_THREADS_OUTPUT`: every one holds the working arrays of its band (and the arena of memory),
        and beyond four the output runs into the compression, which goes on one thread."""
        n = self.__dict__.get('_core_count')
        if n is None:
            from .cores import number_cores
            n = number_cores(None)
        try:
            n = min(n, len(os.sched_getaffinity(0)))
        except (AttributeError, OSError):
            pass
        return max(1, min(int(n), _THREADS_OUTPUT))

    def png_layer(self, path, layer):
        """A layer of colour with alpha (the coverage), a PNG RGBA of 16 bits, the alpha straight."""
        with_ = self.layers[layer]

        def bands():
            for y0, y1 in self._in_bands():
                p_ = np.empty((y1 - y0, self.width, 4), np.uint16)
                p_[..., :3] = v_16(from_linear(with_.color[y0:y1]))
                p_[..., 3] = v_16(with_.coverage[y0:y1])
                yield p_
        _write_png(path, self.height, self.width, 4, bands())

    def png_thickness(self, path, layer=None, legend=True):
        """The map of thickness, a PNG grey of 16 bits, the scale absolute — one for all canvases: 0 — no paint, 65535 =
        `SCALE_THICKNESS` units of h = `SCALE_THICKNESS_MM` (1.6 mm); thicker — white. Mm per level — in a piece of tEXt
        `kist:mm_per_level`. layer=None — the relief of all the layers (the one by which the light is counted), otherwise the thickness of one layer.
        legend (M-10 (v)) — a file next to it `<name>.legend.png` (8 bits, for the eyes): the same map by the same scale and a band of the scale with
        labels in mm, how much of the place is thicker than the scale and the greatest thickness. The answer — the path of the legend or None (legend=False)."""
        sheets = [] if legend else None

        def bands():
            for y0, y1 in self._in_bands():
                h = self.relief(y0, y1) if layer is None else self.layers[layer].thickness[y0:y1]
                p_ = v_16(h / SCALE_THICKNESS)
                if sheets is not None:
                    sheets.append((p_, float(h.max()) if h.size else 0.0, int((h > SCALE_THICKNESS).sum())))
                yield p_[..., None]
        _write_png(path, self.height, self.width, 1, bands(),
                    {'kist:mm_per_level': f'{SCALE_THICKNESS_MM / 65535:.9g}', 'kist:mm_at_white': f'{SCALE_THICKNESS_MM:g}',
                     'kist:what': 'paint relief, all layers' if layer is None else 'layer thickness'})
        if sheets is None:
            return None
        from .eye import legend_thickness
        return legend_thickness(path, np.concatenate([p_ for p_, _, _ in sheets]) if sheets else np.zeros((0, self.width), np.uint16),
                               max([m_ for _, m_, _ in sheets] + [0.0]) * MM_ON_H, sum(n for _, _, n in sheets),
                               'the relief of all the layers' if layer is None else f'the layer "{layer}"')

    def png_heights(self, path, without=None, until=None, full_level=False, ceiling=None, transparent_thin=False):
        """M-10 (g), the map of heights for printing (THE DECISION OF DEN 19.11 00:23 +04 "ok"): a PNG grey of 16 bits, pixel for pixel with
        `h.png(path)` — the height of the paint above the ground in mm, `MM_ON_LEVEL_HEIGHTS` (0.001 mm) per level of grey, 0 — the ground
        (up to 65.5 mm). The height — the one the light sees (`h.relief`: a layer above fills the grooves of the lower ones), without the grain of the ground;
        full_level=True — a simple sum of the thicknesses of the layers. without=[layers] / until='layer' — as without these layers (B-5). Mm per level and
        `px_on_mm` — in the pieces of tEXt of the PNG and in the neighbouring `<name>.json` (there too the size in px and mm, the greatest height, the layers).
        No printer is given — a common format. It does not touch the canvas, the journal or the seeds. The answer — a dict of the same `.json`.
        Nt-4: the ceiling — mm (above 0, not above the scale 65.535): above it the map is exactly at the ceiling; in the answer and in the `.json` —
        how many pixels are above the ceiling and above the scale, their share, the rectangle [x0, y0, x1, y1] px (x1, y1 — beyond the edge) of all of them
        and up to `_SPOTS_ABOVE` of the largest places (connected, 8 neighbours: where, px, until_mm) and the number of places.
        transparent_thin=True — where non-covering paint lies in the layer (`skip` of the layer is less than 1), its thickness goes onto
        the map with the weight of the coverage of the layer: a glazing (a turbidity of 0 — it lays no coverage) gives no relief, a half-covering one — a share,
        a covering one under it in the same layer — its own thickness; where there is no non-covering one — as without the key. The pixels above the ceiling — one
        warning with the number and the place; without a ceiling — the same about the pixels above the scale. Without the new keys the file and the `.json` —
        the former ones byte for byte."""
        self._taken('png_heights')
        from .eye import without_layers
        palette_scale = 65535 * MM_ON_LEVEL_HEIGHTS
        if ceiling is not None:
            if isinstance(ceiling, bool) or not isinstance(ceiling, (int, float, np.integer, np.floating)) or not 0.0 < float(ceiling) <= palette_scale:
                raise ValueError(f'png_heights: the ceiling — mm of height, above 0 and not above the scale {palette_scale:g} mm, and not {ceiling!r}')
            ceiling = float(ceiling)
        h_ = without_layers(self, without, until)
        px_mm = NATIVE if self.px_on_mm is None else float(self.px_on_mm)
        naib = [0.0]
        top = palette_scale if ceiling is None else ceiling
        above = [0, 0, None]   # above the ceiling (or the scale), above the scale, [x0, y0, x1, y1]
        all_ = None if ceiling is None else np.zeros((self.height, self.width), np.float32)   # the heights in mm — for the places above the ceiling

        def bands():
            for y0, y1 in self._in_bands():
                h = (h_.relief(y0, y1, full_level=full_level, grain=False) if not transparent_thin
                     else _relief_transparent_thin(h_, y0, y1, full_level)) * MM_ON_H
                if all_ is not None:
                    all_[y0:y1] = h
                if h.size:
                    naib[0] = max(naib[0], float(h.max()))
                    behind = h > top
                    if behind.any():
                        ys, xs = np.nonzero(behind)
                        g_ = [int(xs.min()), y0 + int(ys.min()), int(xs.max()) + 1, y0 + int(ys.max()) + 1]
                        above[0] += int(behind.sum())
                        above[1] += int((h > palette_scale).sum())
                        above[2] = g_ if above[2] is None else [min(above[2][0], g_[0]), min(above[2][1], g_[1]),
                                                            max(above[2][2], g_[2]), max(above[2][3], g_[3])]
                at_ = h / MM_ON_LEVEL_HEIGHTS
                if ceiling is not None:
                    at_ = np.minimum(at_, ceiling / MM_ON_LEVEL_HEIGHTS)
                yield (np.clip(at_, 0.0, 65535.0) + 0.5).astype(np.uint16)[..., None]
        _write_png(path, self.height, self.width, 1, bands(),
                    {'kist:mm_per_level': f'{MM_ON_LEVEL_HEIGHTS:g}', 'kist:px_per_mm': f'{px_mm:g}',
                     'kist:what': 'paint height above ground, mm; 0 = ground'})
        layers = [and_ for and_ in h_.layers]
        d_ = {'mm_on_level': MM_ON_LEVEL_HEIGHTS, 'px_on_mm': px_mm, 'width_px': self.width, 'height_px': self.height,
             'width_mm': round(self.width / px_mm, 3), 'height_mm': round(self.height / px_mm, 3),
             'tallest_height_mm': round(naib[0], 4), 'above_scale': naib[0] > palette_scale,
             'layers': layers, 'height': 'a simple sum of the thicknesses' if full_level else 'as for the light (a layer above fills the grooves of the lower ones)',
             'grain_ground': 'it does not enter', 'file_name': os.path.basename(os.fspath(path))}
        spots = []
        if ceiling is not None:
            if above[0]:
                from scipy import ndimage
                behind = all_ > ceiling
                lab, n = ndimage.label(behind, np.ones((3, 3), bool))
                indexes = np.arange(1, n + 1)
                px = ndimage.sum_labels(behind, lab, indexes)
                max_ = ndimage.maximum(all_, lab, indexes)
                frames = ndimage.find_objects(lab)
                for i in sorted(range(n), key=lambda i: (-px[i], frames[i][0].start, frames[i][1].start))[:_SPOTS_ABOVE]:
                    ys, xs = frames[i]
                    spots.append({'where': [xs.start, ys.start, xs.stop, ys.stop], 'px': int(px[i]), 'until_mm': round(float(max_[i]), 4)})
                spots = [n] + spots
            del all_
            d_.update(ceiling_mm=ceiling, above_ceiling_px=above[0], above_ceiling_share=round(above[0] / max(self.width * self.height, 1), 6),
                     above_ceiling_where=above[2], above_ceiling_count=spots[0] if spots else 0, above_ceiling_spots=spots[1:],
                     above_scales_px=above[1])
        if transparent_thin:
            d_['transparent'] = 'thin: the thickness of a layer where non-covering paint lies in it — with the weight of the coverage of the layer'
        with open(os.path.splitext(os.fspath(path))[0] + '.json', 'w', encoding='utf-8') as f:
            json.dump(d_, f, ensure_ascii=False, indent=1)
        if above[0]:
            share = above[0] / max(self.width * self.height, 1)
            kr = (f'; places {spots[0]}, the largest — {spots[1]["where"]} ({spots[1]["px"]} px, up to {spots[1]["until_mm"]:g} mm)'
                  if spots else '')
            warnings.warn(f'png_heights: {above[0]} px ({share:.3%} of the canvas) above ' + (f'the ceiling {ceiling:g} mm' if ceiling is not None else f'the scale {palette_scale:g} mm')
                          + f', up to {naib[0]:.3f} mm{kr}; all — in [x0, y0, x1, y1] = {above[2]} px; on the map they are exactly at '
                          + ('the ceiling' if ceiling is not None else 'the scale (65.535 mm; ceiling= — its own)'), stacklevel=2)
        return d_

    def png_light(self, path, force=None, shadow=0.0):
        """The light layer separately: grey of 16 bits, a neutral of 50 %, for the mode "Hard light". shadow — the strength of the cast
        shadow (item 20), 0 — none: the shadow goes into the same layer."""
        force = _light.FORCE_ALONG_DEFAULT if force is None else force
        shadow = _force_shadows(shadow)
        field = _light.FIELD_SHADOWS if shadow else 1

        def bands():
            for y0, y1 in self._in_bands():
                ya, yb = max(0, y0 - field), min(self.height, y1 + field)
                with in_mm(self.px_on_mm):
                    with_ = _light.layer_light(self.relief(ya, yb), force, shadow, self._without_ditches(ya, yb, 0, self.width))
                yield v_16(with_[y0 - ya:y0 - ya + (y1 - y0)])[..., None]
        _write_png(path, self.height, self.width, 1, bands())
