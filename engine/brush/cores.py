"""E-1 (v4, 2b): passes on the cores — bit for bit as on one. Both in the replay of a journal and in writing from Python
(`c.stroke`).

A pass reads and writes the canvas only in its own frame (`Canvas.stroke_rectangle`: the track of the strands with the
margins — the mixing, the wet under it, the relief of the neighbouring layers, the bank; at a soft brush — and the place of
its hairs on the axis of the pass). Two passes whose frames do not intersect do not see each other — they may be counted at
once. `Cores` keeps a queue of the passes in the order of the calls and gives a pass to a process when its frame does not
intersect a single earlier pass that is not counted yet; the order of the passes that intersect stays the former. The
result — the same bytes of all the fields of the canvas and of the brushes as on one core, because every pass sees under
itself exactly what it would have seen in its turn.

The frame of a pass is not an estimate in advance but a number of the pass itself: the lag of the strands along the pass
and the sideways drift in a pass are normally distributed, a formula with a margin does not cover them. That is why a pass
goes to a process twice: first — the count up to the frame (it does not touch the canvas; 7–14 % of the time of a pass),
then, when the frame is known and free, — the pass itself on a cut of the canvas by this frame. While the frame of a pass is
unknown the passes after it are not laid (their frames are being counted). A pass before which there is not a single
uncounted one in the queue has nobody to wait for: it goes to a process once, for the whole canvas, — it names its frame to
the main process and is laid further (so go the passes over one place — a halo, an underpainting overlapping: they have no
second count up to the frame).

What else a pass takes not out of the frame — and how it is held:
- a brush carries what the last pass picked up (`_left`): a pass with the same brush waits for the last one if the brush
  between them is not wiped (a wiped one, with a given dirt — does not wait); the count up to the frame takes no picked-up
  paint and does not wait;
- a soft brush asks whether there is wet in the layer at all (`soft.wet_under`): the answer is given to a pass in advance,
  when the frames of all the earlier passes of its layer are known (before the answer a pass does not count its frame, and
  so the passes after it are not laid). 'Yes' — if there is a wet witness pixel in the layer outside the frames of all the
  passes of this layer that stand in the queue (they will not touch it, and the counted ones are all earlier than this
  pass): the witnesses are taken by a rare grid over the layer and decrease when the frame of a new pass of the layer lies
  on them. There is no witness — the pass waits until the earlier passes of the layer are counted, and the answer — whether
  there is a wet pixel in the layer. Over a wet layer it looks at the wet under the hairs on the axis of the pass before the
  frame too: its count up to the frame goes on a cut of the canvas by this axis and waits for the earlier passes whose
  frames the axis intersects;
- the arrays of a layer made as needed (`_skip`, `_runny`) are started only by the main process: such a pass is counted in
  it; a new layer or array — the processes are started anew (they see only the canvas as it was at their birth);
- a band of tape (`Canvas.tape`, Ht-3): a pass whose frame catches the frame of the tape of its layer (`Tape.frame` — with
  a margin for the flow) writes the flow to the tape and measures its rim — it is counted in the main process (there the
  tapes are real), in its turn in the queue: when the earlier passes whose frames it intersects are counted, and the last
  pass of its brush. It names its frame on the cores like everyone; a pass that went to a process once, having named such a
  frame, stops there — before reading and writing. The passes far from the tapes — on the cores (they do not see the rim of
  a tape: its relief outside the mask is zero, the flow — only in its frame). The tape is laid or removed — everything is
  counted up to it (`Canvas._border`), the processes are started anew: they see the tapes as they are now;
- the layers lie in shared memory (an anonymous mmap), the processes are by forking; a pass in a process sees only its own
  frame (cuts of the arrays), and the frame it will name is checked against the cut: it has gone beyond it — an error, and
  not 'almost equal'.

The border (`border`, `compute`) — any reading or correction of the canvas past a pass: everything is counted up to it. The
canvas calls it itself (`Canvas._border`, a reading of an array of a layer, a reading of what a brush picked up). Memory: as
on one core (the layers — the same, shared) plus, per process, the working arrays of one pass; in the queue — points of not
more than `QUEUE` passes.
"""
import copy
import multiprocessing
import os
import pickle
import time
import traceback
import warnings
from multiprocessing import get_context
from multiprocessing.connection import wait

import numpy as np

from .paint import thin
from .tool import wet_field
from .tiles import along_grid

CEILING = 16            # processes — not more (the rule of the machine)
QUEUE = 512           # passes in the queue: further a call of a pass waits for the count
_GRID = 16             # px: the step of the grid by which the wet witness pixels of a layer are looked for
_WITNESSES = 256       # this many witnesses are held per layer
STROKES_IN_MAIN = 48            # the first passes of a canvas — in the main process: a short sheet does not start the processes
_PREVIOUS = '\0previous'   # a field of a brush (`_left`, `_picked`, `_balance`) that the pass did not touch
_NO = object()         # the frame of a pass is not counted yet
_WAITS = object()        # the soft brush has not been told yet whether there is wet in the layer
_SLOTS = ('_color', '_coverage', '_thickness', '_wetness', '_grip', '_skip', '_runny')


def number_cores(cores=None):
    """How many processes to take: the number from the call; None — the environment variable `KIST_CORES`, without it — the
    cores of the machine, not more than 16. 1 — the count on one core, as before."""
    if cores is None:
        cores = os.environ.get('KIST_CORES') or os.cpu_count() or 1
    cores = int(cores)
    if cores < 1:
        raise ValueError('cores: the number of processes is from 1')
    return min(cores, CEILING)


def can():
    """Whether this process may start the counting processes: a daemon child (a process of a pool) — may not, it counts
    itself."""
    return not multiprocessing.current_process().daemon


class TightRectangle(RuntimeError):
    """A pass named a frame wider than the cut of the canvas given to it by its own frame: on the cores it is not bit for
    bit."""


class _AtTape(Exception):
    """A pass that went to a process once has named a frame at a band of tape (Ht-3): a stop before reading and writing, the
    pass — to the main process."""


class _Why(dict):
    """The dict 'why empty' of a pass in a process: the frame of the pass (outside it a pass neither reads nor writes the
    canvas) is checked against the cut of the canvas as soon as the pass has named it — before the first write. Wider than
    the cut — the pass is thrown untouched."""

    def __init__(self, h_, at_):
        super().__init__()
        self.canvas = (h_.x0, h_.y0, h_.x0 + h_.width, h_.y0 + h_.height)
        self.cut = (at_.x0, at_.y0, at_.x0 + at_.width, at_.y0 + at_.height)

    def __setitem__(self, key, v):
        if key == 'frame':
            h_, with_ = self.canvas, self.cut
            r = (max(v[0], h_[0]), max(v[1], h_[1]), min(v[2], h_[2]), min(v[3], h_[3]))
            if r[2] > r[0] and r[3] > r[1] and (r[0] < with_[0] or r[1] < with_[1] or r[2] > with_[2] or r[3] > with_[3]):
                raise TightRectangle(f'the frame of the pass {r} is wider than the cut {with_}')
        super().__setitem__(key, v)


class _Sayframe(dict):
    """The dict 'why empty' of a pass that goes to a process once, without a count up to the frame in advance: the frame,
    as soon as the pass has named it, — to the main process (by it the passes after this one are let through), and the pass
    is laid further."""

    def __init__(self, pipe, number, h_, layer):
        super().__init__()
        self.pipe, self.number, self.h_, self.layer = pipe, number, h_, layer

    def __setitem__(self, key, v):
        if key == 'frame':
            if at_tape(self.h_, self.layer, v):      # Ht-3: a pass at a tape — in the main process; here a stop, before reading and writing the canvas
                raise _AtTape(v)
            self.pipe.send_bytes(pickle.dumps({'number': self.number, 'frame': v, 'further': True}, pickle.HIGHEST_PROTOCOL))
        super().__setitem__(key, v)


def at_tape(h_, layer, r):
    """Ht-3: whether the frame of a pass r (x0, y0, x1, y1 of the canvas) catches the frame of a tape that catches the
    passes of the layer `layer`."""
    if r is None or r is _NO or r[2] <= r[0] or r[3] <= r[1]:
        return False
    for l_ in h_.__dict__.get('_bands', ()):
        if l_.catches(layer):
            y0, y1, x0, x1 = l_.frame
            if r[0] < x1 and r[2] > x0 and r[1] < y1 and r[3] > y0:
                return True
    return False


class _Stroke:
    """A pass of the queue. `frame`: `_NO` — not counted; None — the pass ended before the frame (it did not touch the
    canvas); otherwise — a rectangle of the canvas. `until` — what was on the brush before the pass: the picked-up paint or
    an earlier pass of the queue (then this one waits for it); `after` — what is on the brush after (when counted). `axis`
    — at a soft brush over the wet: where its count up to the frame reads the canvas."""
    __slots__ = ('queue', 'number', 'z_', 'layers', 'layer', 'brush', 'owner', 'until', 'after', 'wet_amount', 'axis', 'frame', 'frame_goes',
                 'goes', 'ready', 'response', 'label', 'mix', 'komu', 'main')      # mix — the earlier uncounted passes whose frames intersect this one; komu — whom this one hinders; main — at a tape: it is counted in the main process (Ht-3)

    @property
    def waits_brush(self):
        return self.until if isinstance(self.until, _Stroke) and not self.until.ready else None


class Deferred:
    """The answer of `Canvas.stroke` on the cores: the pass is accepted (the journal, the seed, the counter — as on one
    core), the pixels will be counted later. `take()` — to count this pass and give its answer: the written rectangle
    (x0, y0, x1, y1) or None (there is no track). As a tuple — the same: `tuple(m)`, `m[0]`, `x0, y0, x1, y1 = m`,
    `bool(m)`, `m == (…)`. Only `m is None` will not work: an empty pass — `not m` or `m.take() is None`."""
    __slots__ = ('_m_',)

    def __init__(self, m_):
        self._m_ = m_

    def take(self):
        m_ = self._m_
        while not m_.ready:
            m_.queue._accept()
        return m_.response['meas']

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        meas = self.take()                 # 3g (K-1): the measurement of the track — `m.colour`, `m.closed`… — will count this pass
        if meas is None:
            raise AttributeError(f'the pass left no track: its answer is None, there is no field "{name}" (check — `not m`)')
        return getattr(meas, name)

    def __str__(self):
        return str(self.take())

    def _tuple(self):
        meas = self.take()
        if meas is None:
            raise TypeError('the pass left no track: its answer is None (check — `not m` or `m.take() is None`)')
        return meas

    def __bool__(self):
        return self.take() is not None

    def __iter__(self):
        return iter(self._tuple())

    def __len__(self):
        return len(self._tuple())

    def __getitem__(self, i):
        return self._tuple()[i]

    def __eq__(self, other):
        if isinstance(other, Deferred):
            other = other.take()
        return self.take() == other

    def __ne__(self, other):
        return not self == other

    __hash__ = None

    def __repr__(self):
        return repr(self.take())


def _kind(h_, p_, layers, wet_amount, target):
    """A cut of the canvas: the rectangle `p` of the canvas `h` without a copy — a pass on it writes straight into the
    shared memory, but only here."""
    from .canvas import Canvas, Layer
    from .tiles import Tiles
    gy, gx = h_._region(p_)
    if gy.stop <= gy.start or gx.stop <= gx.start:
        # The frame (the axis) past the canvas — the pass does not touch the canvas but goes for the sake of the brush. On
        # one core it goes on the whole canvas and reads under the hairs by the mask 'inside the canvas' with the index 0
        # instead of foreign places; an empty cut has no index 0. The cut — one pixel of the canvas at the corner: the hairs
        # outside the canvas are outside it too, it is read only under the mask and is not written.
        y0, x0 = min(gy.start, h_.height - 1), min(gx.start, h_.width - 1)
        gy, gx = slice(y0, y0 + 1), slice(x0, x0 + 1)
    at_ = Canvas.__new__(Canvas)
    at_.__dict__.update(h_.__dict__)
    at_.x0, at_.y0 = h_.x0 + gx.start, h_.y0 + gy.start
    at_.width, at_.height = gx.stop - gx.start, gy.stop - gy.start
    at_._snapshots, at_._replays, at_.journal, at_._outside_journal, at_._quietly, at_.empties, at_._cores, at_._core_count = [], None, None, False, 1, {}, None, 1
    at_._hints = None
    at_._layers = {}
    for name in layers:
        with_ = h_._layers[name]
        n_ = Layer.__new__(Layer)
        for slot in _SLOTS:
            a = getattr(with_, slot, None)
            if a is not None:
                setattr(n_, slot, a.window(gy, gx) if isinstance(a, Tiles) else a[gy, gx])
        if name == target and wet_amount is not None:
            n_._wet = wet_amount
        at_._layers[name] = n_
    return at_


def _count(h_, task, pipe=None):
    """The count of a pass by a task (`Cores._task`) on a cut of the canvas `h` — up to the frame (the answer — the frame)
    or wholly (what has become of the brush). It goes in a process (`_worker`) and in the main one — a pass at a band of
    tape (Ht-3, the pipe None). The answer — a dict."""
    from .canvas import _Frame, _Onlyframe
    number, to_frames, p_, layers, wet_amount, brush, z_ = pickle.loads(task)
    response = {'number': number, 'to_frames': to_frames}
    t0 = time.perf_counter()
    try:
        at_ = _kind(h_, p_, layers, wet_amount, z_['layer'])
        arrays = [(with_, slot, getattr(with_, slot, None)) for with_ in at_._layers.values() for slot in _SLOTS]
        why = _Onlyframe() if to_frames else _Sayframe(pipe, number, h_, z_['layer']) if p_ is None else _Why(h_, at_)
        brush._picked = brush._balance = _PREVIOUS
        with warnings.catch_warnings(record=True) as words:
            warnings.simplefilter('always')
            try:
                meas, _ = at_._put(z_, brush, why)
            except (_Frame, _AtTape) as e:
                response['frame'] = e.args[0]
                if isinstance(e, _AtTape):     # it went once and named a frame at a tape: that was the count up to the frame, the pass — to the main process
                    response['to_frames'] = True
            else:
                for with_, slot, a in arrays:
                    if getattr(with_, slot, None) is not a:
                        raise TightRectangle(f'the pass started or substituted the array of the layer "{slot}" in a process')
                response.update(meas=meas, why=dict(why), left=wet_field(brush, '_left'), picked=wet_field(brush, '_picked'),
                             balance=wet_field(brush, '_balance'), words=[(str(w.message), w.category) for w in words])
    except BaseException as e:      # noqa: BLE001 — the error of a pass goes to the main process and sounds there
        response['error'] = (e if isinstance(e, (ValueError, TightRectangle)) else None, traceback.format_exc())
    response['sec'] = time.perf_counter() - t0       # how long the count went: for the measurements of the queue
    return response


def _worker(h_, pipe, foreign=()):
    """A process: it takes a pass and counts it on a cut of the canvas — up to the frame (it gives the frame back) or wholly
    (it gives back what has become of the brush). A pass that ended before the frame is counted by the first count
    already."""
    for t_ in foreign:               # the pipe ends of the main process taken by the fork: without them the death of the main one is seen as the end of a pipe
        t_.close()
    while True:
        try:
            task = pipe.recv_bytes()
        except (EOFError, OSError):
            return
        if task == b'':
            return
        response = _count(h_, task, pipe)
        try:
            pipe.send_bytes(pickle.dumps(response, pickle.HIGHEST_PROTOCOL))
        except (BrokenPipeError, OSError):
            return


class Cores:
    """The queue of the passes of a canvas on the cores. `stroke(z, brush, journal)` — a pass accepted by the canvas
    (`Canvas._accept_stroke`): it is counted when its turn comes; `border()` — after it the canvas and the brushes are as
    after the same passes on one core. The replay of a journal gives the canvas `_ready(label, meas, words)` — it is called
    in the order of the passes when a pass is counted (the label — `canvas._mark` at the moment of the call of the pass,
    the words — the warnings of the pass, [(the text, the kind)])."""

    def __init__(self, canvas, cores=None):
        self.h_ = canvas
        self.cores = number_cores(cores)
        self.pid = os.getpid()
        self._waiting = []           # the passes in the order of the calls: not given and going; the counted ones leave from the head
        self._processes = []       # [the process, the pipe, the pass or None]
        self._signature = None      # the layers and their arrays as the processes see them
        self._bands = ()          # Ht-3: the bands of tape as the processes see them
        self._number = 0
        self._wet_film = {}          # layer -> (ys, xs): the wet witness pixels that no pass of the layer has touched since
        self._tail = {}          # id(brush) -> its last pass in the queue
        self._brushes = {}         # id(brush) -> how many of its passes are in the queue
        self._broken = None
        self.stroke_count = self.at_once = 0     # how many passes went to the processes and how many of them — when another was already going
        self.v_glavnom = 0               # Ht-3: how many passes at the tapes were counted in the main process out of the queue

    # ------------------------------------------------------------ the processes
    def _layers_those_same(self):
        layers = self.h_._layers
        if len(layers) != len(self._signature):
            return False
        tapes = self.h_.__dict__.get('_bands', ())
        if len(tapes) != len(self._bands) or any(but_ is not b_ for but_, b_ in zip(tapes, self._bands)):
            return False                                  # Ht-3: a tape has been laid or removed — the processes do not see it
        for (name, with_), (was, layer, arrays) in zip(layers.items(), self._signature):
            if name != was or with_ is not layer or any(getattr(with_, slot, None) is not a for slot, a in zip(_SLOTS, arrays)):
                return False
        return True

    def _release_processes(self):
        if self._processes:
            return
        from .canvas import _to_common
        for with_ in self.h_._layers.values():
            for slot in _SLOTS:
                a = getattr(with_, slot, None)
                if a is not None:
                    setattr(with_, slot, _to_common(a))
            with_._wait = self.border
        self._signature = [(name, with_, [getattr(with_, slot, None) for slot in _SLOTS]) for name, with_ in self.h_._layers.items()]
        self._bands = tuple(self.h_.__dict__.get('_bands', ()))
        medium = get_context('fork')
        for _ in range(self.cores):
            our, its = medium.Pipe()
            p_ = medium.Process(target=_worker, args=(self.h_, its, [z_[1] for z_ in self._processes] + [our]), daemon=True)
            p_.start()
            its.close()
            self._processes.append([p_, our, None])

    def _stop(self):
        for p_, pipe, _ in self._processes:
            try:
                pipe.send_bytes(b'')
            except (BrokenPipeError, OSError):
                pass
            pipe.close()
        for p_, _, _ in self._processes:
            p_.join(5)
            if p_.is_alive():
                p_.kill()
        self._processes = []

    # --------------------------------------------------------------- a pass
    def stroke(self, z_, brush, zh_=None):
        """To put an accepted pass into the queue. The answer — `Deferred`; a pass counted at once (the first
        `STROKES_IN_MAIN`, at a live snapshot, a new array of a layer) — its answer as on one core. A pass at a band of tape
        — in the queue but counted in the main process, in its turn (Ht-3)."""
        h_ = self.h_
        if self._broken:
            raise RuntimeError(self._broken)
        self._number += 1
        layer = z_['layer']
        target = h_._layers[layer]
        _, turbidity, even_const, _ = thin(z_.get('thinner'), 0.0, getattr(z_['paints'], 'turbidity', 1.0), z_['even_const'], None)
        if (self._number <= STROKES_IN_MAIN or z_.get('alive') or h_._snapshots or (h_.x0, h_.y0, h_.width, h_.height) != (0, 0, h_.full_width, h_.full_height)
                or (turbidity < 1.0 and getattr(target, '_skip', None) is None)      # G-1: a thinner — also non-covering and runny
                or (even_const and getattr(target, '_runny', None) is None)):
            return self._self(z_, brush, zh_)                 # a new array of a layer, a snapshot of the canvas — in the main process; D-1: and a pass with live paint — it starts from the left of the last pass of the brush and goes in order
        if self._processes and not self._layers_those_same():     # a new layer or array: the processes do not see it — start them anew
            self.compute(leave=True)
            self._stop()
        until = wet_field(brush, '_left')
        if isinstance(until, _Stroke) and until.queue is not self:
            until = brush._left                           # a brush with an uncounted pass of another canvas: count it
        m_ = _Stroke()
        m_.queue, m_.number, m_.z_, m_.layer, m_.label = self, self._number, z_, layer, h_.__dict__.get('_mark')
        m_.layers = tuple(h_._layers)
        m_.frame, m_.frame_goes, m_.goes, m_.ready, m_.response, m_.after, m_.wet_amount, m_.axis = _NO, False, False, False, None, None, None, None
        m_.mix, m_.komu, m_.main = set(), [], False
        if getattr(brush, 'border', 0.0) > 0.0 and brush.shape != 'palette_knife':        # a soft one: whether there is wet in the layer at all — the answer is later
            m_.wet_amount = _WAITS
        m_.until = until
        m_.owner = brush
        m_.brush = copy.copy(brush)                  # the brush as it is at this call; the picked-up paint — before the count
        m_.brush.__dict__.pop('_waits_cores', None)
        m_.brush._left = _PREVIOUS
        brush._left = m_                          # before the count: 'what will be left after this pass'
        brush.__dict__['_waits_cores'] = self
        self._tail[id(brush)] = m_
        self._brushes[id(brush)] = self._brushes.get(id(brush), 0) + 1
        if zh_ is not None:
            zh_.after_stroke(brush)
        self._waiting.append(m_)
        self._distribute()
        while len(self._waiting) >= QUEUE:
            self._accept()
        return Deferred(m_)

    def _wet_whether(self, i):
        """To answer the soft brush of the pass `_waiting[i]` whether there is wet in its layer at its turn (the head of the
        module). The answer: whether it was given."""
        m_, h_ = self._waiting[i], self.h_
        layer = m_.layer
        earlier = [d_ for d_ in self._waiting[:i] if d_.layer == layer and not d_.ready]
        if any(d_.frame is _NO for d_ in earlier):      # the frames of the earlier passes of the layer are not all known yet: the witnesses under them are not taken away
            return False
        with_ = self._wet_film.get(layer)
        w = h_._layers[layer]._wetness
        if with_ is None or not len(with_[0]):
            ys, xs = np.nonzero(np.array(w[::_GRID, ::_GRID]))      # a copy: under the frames of the uncounted passes the layer is being written right now
            ys, xs = ys * _GRID, xs * _GRID
            for d_ in self._waiting:                      # under the frame of a pass of the layer from the queue — it is being written or will be: not a witness
                if d_.layer == layer and d_.frame is not _NO and d_.frame is not None and not (d_.ready and d_.number < m_.number) and len(ys):
                    r = d_.frame
                    outside = (xs < r[0]) | (xs >= r[2]) | (ys < r[1]) | (ys >= r[3])
                    ys, xs = ys[outside], xs[outside]
            step = len(ys) // _WITNESSES + 1
            with_ = self._wet_film[layer] = (ys[::step], xs[::step])
        if len(with_[0]):
            m_.wet_amount = True
        elif earlier:                                  # there is no witness: wait until the earlier passes of the layer are counted
            return False
        else:                                         # all the passes of the layer before this one are counted, after it none were laid: the layer as at its turn
            m_.wet_amount = bool(w.any())
        if m_.wet_amount:                                    # over the wet a soft brush reads the canvas under the hairs on the axis of the pass before the frame
            from .path import _path
            k_ = m_.brush.v_pikselyah(h_.px_on_mm)
            path = _path(m_.z_['points'], k_, np.random.default_rng(m_.z_['seed']))
            r = 0.5 * float(k_.width) + 1.0
            m_.axis = (max(int(np.floor(path['x'].min() - r)), 0), max(int(np.floor(path['y'].min() - r)), 0),
                     min(int(np.ceil(path['x'].max() + r)) + 1, h_.width), min(int(np.ceil(path['y'].max() + r)) + 1, h_.height))
            if m_.axis[2] <= m_.axis[0] or m_.axis[3] <= m_.axis[1]:
                m_.axis = (0, 0, 0, 0)
        return True

    def _link(self, m_):
        """The frame of a pass has become known: which of the earlier uncounted ones hinders it, whom of the later ones it
        hinders; the wet witnesses of the layer under the frame are taken away."""
        r = m_.frame
        m_.main = at_tape(self.h_, m_.layer, r)        # Ht-3: at a tape — count in the main process (it sees the tapes real)
        with_ = self._wet_film.get(m_.layer)
        if with_ is not None and len(with_[0]):
            outside = (with_[1] < r[0]) | (with_[1] >= r[2]) | (with_[0] < r[1]) | (with_[0] >= r[3])
            self._wet_film[m_.layer] = (with_[0][outside], with_[1][outside])
        if r[2] <= r[0] or r[3] <= r[1]:
            return
        r = along_grid(r)                  # 2v: the passes that go at once do not share the tiles of the fields (a tile is started by the one that writes into it)
        earlier = True
        for d_ in self._waiting:
            if d_ is m_:
                earlier = False
                continue
            q = d_.frame
            if d_.ready or q is _NO or q is None:
                continue
            q = along_grid(q)
            if q[0] < r[2] and q[2] > r[0] and q[1] < r[3] and q[3] > r[1]:
                if earlier:
                    m_.mix.add(d_)
                    d_.komu.append(m_)
                else:
                    d_.mix.add(m_)
                    m_.komu.append(d_)

    def _self(self, z_, brush, zh_):
        """A pass in the main process, as on one core (everything is counted up to it)."""
        self.compute(leave=True)
        h_ = self.h_
        ready = h_.__dict__.get('_ready')
        why = {}
        try:
            with warnings.catch_warnings(record=True) as words:
                warnings.simplefilter('always')
                try:
                    meas, k_ = h_._put(z_, brush, why)
                finally:
                    if zh_ is not None:
                        zh_.after_stroke(brush)
                from .canvas import write_frame
                write_frame(h_, why.get('frame'))
                h_._account_empty(meas, z_['points'], k_, z_['opacity'], z_['load'], why, z_=z_)
        finally:
            self._wet_film.clear()
        if ready is not None:
            ready(h_.__dict__.get('_mark'), meas, [(w.message, w.category) for w in words])
        else:
            for w in words:
                warnings.warn(w.message, w.category, stacklevel=4)
        return meas

    def _task(self, m_, to_frames):
        brush = m_.brush
        if to_frames:
            p_ = m_.axis if m_.axis is not None else (0, 0, 0, 0)
            syroe_do = _PREVIOUS
        else:
            p_ = None if m_.frame is _NO else m_.frame       # the frame is not counted: the pass goes once, for the whole canvas
            syroe_do = m_.until.after if isinstance(m_.until, _Stroke) else m_.until
        brush._left = syroe_do
        return pickle.dumps((m_.number, to_frames, p_, m_.layers, m_.wet_amount, brush, m_.z_), pickle.HIGHEST_PROTOCOL)

    def _distribute(self):
        """To give out the work: to the processes (`_give`), and a pass at a tape whose turn has come — to count here
        (Ht-3); after it — to the processes again. The answer — how many passes were counted here."""
        here = 0
        while True:
            self._give()
            m_ = self._to_main()
            if m_ is None:
                return here
            self.in_main(m_)
            here += 1

    def _to_main(self):
        """Ht-3: a pass at a tape that it is time for in the main process: the frames of all the earlier uncounted ones are
        known, not one of them intersects its frame, the last pass of its brush is counted. No such one — None."""
        for m_ in self._waiting:
            if m_.ready:
                continue
            if m_.frame is _NO:                       # further on the frames are not known for all
                return None
            if m_.main and not m_.goes and not m_.mix and m_.waits_brush is None:
                return m_
        return None

    def in_main(self, m_):
        """Ht-3: a pass at a tape — here, by the same count as in a process (`_count` on a cut by its frame), but the tapes
        of the canvas are real: it writes the flow and the rim to them. The answer goes as from a process."""
        m_.goes = True
        self.v_glavnom += 1
        self._response(m_, _count(self.h_, self._task(m_, False)))

    def _give(self):
        """To give the work to the free processes: the count up to the frame — to the passes in order; a pass — to the one
        whose frame is known, as are the frames of all the earlier uncounted ones, and it intersects none of them (a pass at
        a tape — not to them, Ht-3)."""
        if not self._waiting:
            return
        if not self._processes:
            self._release_processes()
        free = [z_ for z_ in self._processes if z_[2] is None]
        if not free:
            return
        wait = self._waiting
        n = len(wait)
        known = n                                   # up to this place of the queue the frames of all the uncounted ones are known
        wait_response = set()
        for i, m_ in enumerate(wait):
            if m_.ready or m_.frame is not _NO:
                continue
            if known == n:
                known = i
            if m_.frame_goes:
                continue
            if m_.wet_amount is _WAITS and (m_.layer in wait_response or not self._wet_whether(i)):      # the answers to the soft brushes of a layer — in order
                wait_response.add(m_.layer)
                continue
            if m_.axis is not None:                      # it reads the canvas by the axis of the pass: all before it have frames, and the axis is free
                if known != i:
                    continue
                resp_ = m_.axis
                if any(not d_.ready and d_.frame is not None and d_.frame[0] < resp_[2] and d_.frame[2] > resp_[0] and d_.frame[1] < resp_[3]
                       and d_.frame[3] > resp_[1] for d_ in wait[:i]):
                    continue
            z_ = free.pop()
            if all(d_.ready for d_ in wait[:i]):         # there are no uncounted ones before it: the whole pass at once, it will name the frame on the way
                z_[1].send_bytes(self._task(m_, False))
                self.stroke_count += 1
                self.at_once += any(d_[2] is not None and not d_[2].frame_goes for d_ in self._processes)
                z_[2], m_.goes, m_.frame_goes = m_, True, True
            else:
                z_[1].send_bytes(self._task(m_, True))
                z_[2], m_.frame_goes = m_, True
            if not free:
                return
        for i in range(known):
            m_ = wait[i]
            if m_.ready or m_.goes or m_.mix or m_.frame is None or m_.main or m_.waits_brush is not None:
                continue
            z_ = free.pop()
            z_[1].send_bytes(self._task(m_, False))
            self.stroke_count += 1
            self.at_once += any(d_[2] is not None and not d_[2].frame_goes for d_ in self._processes)
            z_[2], m_.goes = m_, True
            if not free:
                return

    def _computed(self, m_):
        """The pass is counted: what is left on the brush — to the brush (if it was not touched after it) and to the
        journal."""
        resp_ = m_.response['left']
        if isinstance(resp_, str) and resp_ == _PREVIOUS:
            resp_ = m_.until.after if isinstance(m_.until, _Stroke) else m_.until
        m_.after, m_.goes, m_.ready = resp_, False, True
        for d_ in m_.komu:
            d_.mix.discard(m_)
        m_.komu = []
        owner = m_.owner
        if wet_field(owner, '_left') is m_:
            owner._left = resp_
        zh_ = getattr(self.h_, 'journal', None)
        if zh_ is not None:
            zh_.computed(owner, m_, resp_)
        if self._tail.get(id(owner)) is m_:
            del self._tail[id(owner)]

    def _accept(self):
        """To wait for the answer of a process: the frame of a pass or a counted pass; to say `ready` in order."""
        if self._broken:
            raise RuntimeError(self._broken)
        go = {z_[1]: z_ for z_ in self._processes if z_[2] is not None}
        if not go:
            was = len(self._waiting)
            self._output()                             # Ht-3: a pass at a tape counted here could have finished the head of the queue
            here = self._distribute()
            go = {z_[1]: z_ for z_ in self._processes if z_[2] is not None}
            if not go:
                if not here and len(self._waiting) == was:
                    raise RuntimeError('cores: the queue stands — the passes wait and not one is going')
                self._output()
                return
        for pipe in (wait(list(go)) if go else ()):
            z_ = go[pipe]
            m_ = z_[2]
            try:
                response = pickle.loads(pipe.recv_bytes())
            except (EOFError, OSError):
                self._broken = f'cores: the process of the pass {m_.number} died (memory?) — the canvas is not counted; write anew with cores=1'
                self._stop()
                raise RuntimeError(self._broken) from None
            if not response.get('further'):
                z_[2] = None
            self._response(m_, response)
        self._output()
        if self._distribute():                            # Ht-3: what was counted here — at once and in order
            self._output()

    def _response(self, m_, response):
        """The answer of the count of a pass (of a process or of the main one): the frame, the counted pass or an
        error."""
        h_ = self.h_
        if response.get('further'):                        # a pass that goes once has named its frame and is laid further
            r = response['frame']
            r = (max(r[0], 0), max(r[1], 0), min(r[2], h_.width), min(r[3], h_.height))
            m_.frame, m_.frame_goes = (r if r[2] > r[0] and r[3] > r[1] else (0, 0, 0, 0)), False
            self._link(m_)
            return
        if 'error' in response:
            e, trace = response['error']
            m_.frame, m_.frame_goes, m_.goes, m_.main = None, False, False, False       # a pass with an error left no track: the queue goes on without it
            m_.response = dict(meas=None, why={}, left=_PREVIOUS, picked=_PREVIOUS, balance=_PREVIOUS, words=[], error=True)
            if isinstance(e, TightRectangle):
                self._broken = f'{e}: on the cores this sheet is not bit for bit — count with cores=1 and tell the engine'
                self._stop()
                raise TightRectangle(self._broken) from None
            if e is not None:
                e.label = m_.label
                if m_.label is None:           # writing from Python: the error sounds later than the call of the pass — to say which one
                    e.args = (f'{e} — this is pass No {m_.number} of the canvas (layer "{m_.layer}"), it was counted on the cores, so the error sounds after '
                              'its call; with Canvas(…, cores=1) — at once on it',) + e.args[1:]
                raise e
            self._broken = f'cores: the pass {m_.number} fell in a process:\n{trace}'
            self._stop()
            raise RuntimeError(self._broken)
        if response['to_frames']:
            if m_.goes:                                # Ht-3: a pass that went once stopped at a tape — it did not go to a process but was the count up to the frame
                self.stroke_count -= 1
            m_.frame_goes = m_.goes = False
            if 'frame' in response:
                r = response['frame']
                r = (max(r[0], 0), max(r[1], 0), min(r[2], h_.width), min(r[3], h_.height))
                m_.frame = r if r[2] > r[0] and r[3] > r[1] else (0, 0, 0, 0)
                self._link(m_)
            else:                                 # the pass ended before the frame: it did not touch the canvas and is counted
                m_.frame, m_.response = None, response
        else:
            if m_.frame is _NO:                   # it went once and ended before the frame: it did not touch the canvas
                m_.frame, m_.frame_goes = None, False
            m_.response = response
            self._computed(m_)

    def _output(self):
        """The counted ones from the head of the queue — to the canvas and the brushes, in the order of the passes:
        `ready`, the frame, whether the track is empty."""
        h_ = self.h_
        for m_ in self._waiting:                          # the ones that ended before the frame: counted when the last pass of their brush is counted
            if not m_.ready and m_.frame is None and m_.response is not None and m_.waits_brush is None:
                self._computed(m_)
        ready = h_.__dict__.get('_ready')
        while self._waiting and self._waiting[0].ready:
            m_ = self._waiting.pop(0)
            resp_ = m_.response
            self._brushes[id(m_.owner)] -= 1
            if not self._brushes[id(m_.owner)]:           # there are no more passes of this brush in the queue
                del self._brushes[id(m_.owner)]
                if m_.owner.__dict__.get('_waits_cores') is self:
                    del m_.owner.__dict__['_waits_cores']
            for field in ('picked', 'balance'):       # what the pass left in the brush besides the left — in the order of the calls
                if not (isinstance(resp_[field], str) and resp_[field] == _PREVIOUS):
                    setattr(m_.owner, '_' + field, resp_[field])
            if resp_.get('error'):
                continue
            if h_.__dict__.get('_frames') is not None:     # K-3: the frame of a pass — to the replay, by the label of the row, in the order of the passes
                from .canvas import write_frame
                label, h_._mark = h_.__dict__.get('_mark'), m_.label
                write_frame(h_, None if m_.frame is None or m_.frame is _NO else m_.frame)
                h_._mark = label
            k_ = m_.brush.v_pikselyah(h_.px_on_mm)
            with warnings.catch_warnings(record=True) as words:
                warnings.simplefilter('always')
                h_._account_empty(resp_['meas'], m_.z_['points'], k_, m_.z_['opacity'], m_.z_['load'], resp_['why'], z_=m_.z_, at_once=False)
            words = list(resp_['words']) + [(w.message, w.category) for w in words]
            if ready is not None:
                ready(m_.label, resp_['meas'], words)
            else:
                for text, kind in words:
                    warnings.warn(text, kind, stacklevel=5)     # from `_output` under `_accept`: the place — the same as before

    def k_kisti(self, brush):
        """To count the passes of this brush: its picked-up paint, its load and its balance — as after them on one
        core."""
        if os.getpid() != self.pid:
            raise RuntimeError('the brush is in a child process: at the fork its passes were still being counted — call c.compute() before the fork')
        while self._brushes.get(id(brush)):          # the load and the balance go to the brush in the order of the calls: up to its last pass
            self._accept()
        if brush.__dict__.get('_waits_cores') is self:
            del brush.__dict__['_waits_cores']

    def compute(self, leave=False):
        """All the passes of the queue are counted, the brushes — with their left. `leave=False` — and the processes are
        stopped too (they will be started with the next pass)."""
        while self._waiting:
            self._accept()
        if not leave:
            self._stop()

    close = compute

    def compute_region(self, frame):
        """Rm-4 (the eye of the hand, `Canvas._under_hand`): the passes of the queue whose frames (by the grid of tiles)
        catch the rectangle `frame` (x0, y0, x1, y1) or are not counted yet are counted; the rest are counted further. After
        this the place may be read by the raw fields of the layers (`layer._coverage[…]`; the property `layer.coverage`
        would count the whole queue)."""
        if os.getpid() != self.pid:
            return self.border()
        r = along_grid(tuple(int(v) for v in frame))

        def hinders(m_):
            q = m_.frame
            if m_.ready or q is None:
                return False
            if q is _NO:
                return True
            q = along_grid(q)
            return q[0] < r[2] and q[2] > r[0] and q[1] < r[3] and q[3] > r[1]
        while any(hinders(m_) for m_ in self._waiting):
            self._accept()

    def border(self):
        """Before what reads or corrects the canvas past a pass (a picture, an array of a layer, drying, a removal, a
        saving): everything is counted, the count of the wet of the layers is forgotten."""
        if os.getpid() != self.pid:
            if self._waiting:
                raise RuntimeError('the canvas is in a child process: at the fork the parent had uncounted passes — call '
                                   'c.compute() before the fork')
            return
        if self._waiting:
            self.compute(leave=True)
        if self._wet_film:
            self._wet_film.clear()
