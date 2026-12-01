"""S-1: reading a pickle from disk without running somebody else's code — for `variant.pkl` (`variants.read`, M-8).

A plain `pickle.loads` calls everything named in the file when it reads: a planted file runs any code. `read(bytes_)`
reads the same stream but lets through only what the engine itself writes into a variant:

- the simple types of the stream (numbers, strings, bytes, lists, tuples, dicts, sets) — they carry no names in pickle;
- a name (GLOBAL) — only from the list `_tables()`: numpy (array, dtype, scalar) and the data classes of the engine;
- a call (REDUCE) — only from that same list: building a numpy array, `Paint`, `Mix`, `complex`, `slice`, `range`…;
  a class that does something in its constructor (`Journal(path)`, `Canvas`…) is not on the list and is not called;
- a new object (NEWOBJ) — only `cls.__new__` of a data class of the engine, without `__init__`;
- state (BUILD) — only for an object of an allowed class (not for a class and not for a function: otherwise the engine
  itself could be edited);
- INST, OBJ, EXT, PERSID and buffers outside the stream — refused.

Anything else is `Foreign` (a ValueError) in words: which name. A class of your own in the answer of a piece is read by
plain pickle under an explicit word (`c.take(path, own=True)`). The reader is the Python `pickle._Unpickler`: the C one
does not know in `find_class` why a name is being taken (as a value, for a call, or for `__new__`), and an allowed class
could be called with arguments that are not ours."""
import io
import pickle

import numpy as np


class Foreign(ValueError):
    """A pickle from disk held a name or an action the engine does not write into a variant."""


_TABLES = None


def _tables():
    """(names, calls, classes, arrays): what the reader lets through. Built on the first read — the classes of the engine pull in modules."""
    global _TABLES
    if _TABLES is not None:
        return _TABLES
    import collections
    from .tool import Brush, Loaded, _Paints
    from .paint import Paint
    from .sameness import Sameness
    from .response import Response
    from .palette import Mix
    from .tiles import Tiles
    from .path import Stroke_t
    from .canvas import Row
    try:
        from numpy._core import multiarray as M_, numeric as CH_
        core_paths = ('numpy._core', 'numpy.core')
    except ImportError:                              # numpy 1.x
        from numpy.core import multiarray as M_, numeric as CH_
        core_paths = ('numpy.core', 'numpy._core')
    # the data classes of the engine: an object goes through __new__ and its state, the constructor is not called
    classes = (Brush, Loaded, _Paints, Sameness, Response, Tiles)
    arrays = (np.ndarray, Stroke_t, Row)                 # are built only through `_reconstruct`
    names = {(k_.__module__, k_.__qualname__): k_ for k_ in classes + arrays + (Paint, Mix)}
    names[('numpy', 'dtype')] = np.dtype
    for p_ in core_paths:                                   # the file may have been written by another numpy: the name of the core module differs between 1.x and 2.x
        names[(p_ + '.multiarray', '_reconstruct')] = M_._reconstruct
        names[(p_ + '.multiarray', 'scalar')] = M_.scalar
        if hasattr(CH_, '_frombuffer'):
            names[(p_ + '.numeric', '_frombuffer')] = CH_._frombuffer
    for t_ in (complex, slice, range, float, set, frozenset, bytearray, type(None)):
        names[('builtins', t_.__name__)] = t_
    names[('collections', 'OrderedDict')] = collections.OrderedDict
    # what may be called (REDUCE): building arrays, paints (the constructor only checks and counts), simple types;
    # float — `Load`, NoneType — the tally mark in `Response` (`hints._Account`)
    calls = {id(in_): in_ for in_ in (M_._reconstruct, M_.scalar, getattr(CH_, '_frombuffer', None), np.dtype, Paint, Mix,
                                 complex, slice, range, float, set, frozenset, bytearray, type(None),
                                 collections.OrderedDict) if in_ is not None}
    _TABLES = (names, calls, frozenset(classes), frozenset(arrays), M_._reconstruct)
    return _TABLES


def _name(resp_):
    t_ = resp_ if isinstance(resp_, type) else type(resp_)
    return f'{getattr(resp_, "__module__", None) or t_.__module__}.{getattr(resp_, "__qualname__", None) or t_.__qualname__}'


class _Reader(pickle._Unpickler):
    def find_class(self, module, name):
        try:
            return _tables()[0][(module, name)]
        except KeyError:
            raise Foreign(f'name {module}.{name}') from None

    def persistent_load(self, pid):
        raise Foreign('a reference outside the file (PERSID)')

    def _call(self):
        _, calls, _, arrays, assemble = _tables()
        stack = self.stack
        arg, f_ = stack[-1], stack[-2]
        try:
            can = calls.get(id(f_)) is f_
        except TypeError:
            can = False
        if not can:
            raise Foreign(f'call {_name(f_)}')
        if f_ is assemble and not (isinstance(arg, tuple) and arg and type(arg[0]) is type and arg[0] in arrays):
            raise Foreign(f'array of class {_name(arg[0]) if isinstance(arg, tuple) and arg else "?"}')
        pickle._Unpickler.load_reduce(self)

    def _novyi(self):
        k_ = self.stack[-2]
        if not (isinstance(k_, type) and k_ in _tables()[2]):
            raise Foreign(f'object of class {_name(k_)}')
        pickle._Unpickler.load_newobj(self)

    def _novyi_s_imenami(self):
        k_ = self.stack[-3]
        if not (isinstance(k_, type) and k_ in _tables()[2]):
            raise Foreign(f'object of class {_name(k_)}')
        pickle._Unpickler.load_newobj_ex(self)

    def _state(self):
        _, _, classes, arrays, _ = _tables()
        resp_ = self.stack[-2]
        t_ = type(resp_)
        if isinstance(resp_, type) or not (t_ in classes or t_ in arrays or t_ is np.dtype or isinstance(resp_, np.dtype)):
            raise Foreign(f'state for {_name(resp_)}')
        pickle._Unpickler.load_build(self)

    def _cannot(self):
        raise Foreign('an old class call (INST, OBJ) or an extension (EXT)')

    dispatch = dict(pickle._Unpickler.dispatch)
    dispatch[pickle.REDUCE[0]] = _call
    dispatch[pickle.NEWOBJ[0]] = _novyi
    dispatch[pickle.NEWOBJ_EX[0]] = _novyi_s_imenami
    dispatch[pickle.BUILD[0]] = _state
    for _code in (pickle.INST, pickle.OBJ, pickle.EXT1, pickle.EXT2, pickle.EXT4):
        dispatch[_code[0]] = _cannot
    del _code


def read(bytes_):
    """An object from the pickle `bytes_` the engine wrote into a variant. A foreign name, call or action raises `Foreign`
    (saying exactly what) before it is carried out; a broken stream raises `pickle.UnpicklingError`."""
    try:
        return _Reader(io.BytesIO(bytes_)).load()
    except (Foreign, MemoryError, RecursionError):
        raise
    except Exception as e:                           # noqa: BLE001 — a broken stream can raise anything at all in the Python reader
        raise pickle.UnpicklingError(f'{type(e).__name__}: {e}') from None
