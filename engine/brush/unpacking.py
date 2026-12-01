"""С-1: чтение pickle с диска без выполнения чужого кода — для `вариант.pkl` (`варианты.прочесть`, М-8).

Обычный `pickle.loads` при чтении зовёт всё, что названо в файле: подложный файл выполняет любой код. `прочесть(байты)`
читает тот же поток, но пускает только то, что движок сам пишет в вариант:

- простые типы потока (числа, строки, байты, списки, кортежи, словари, множества) — они в pickle без имён;
- имя (GLOBAL) — только из списка `_имена()`: numpy (массив, dtype, скаляр) и классы-данные движка;
- вызов (REDUCE) — только из `_вызовы()`: сборка массива numpy, `Краска`, `Замес`, `complex`, `slice`, `range`…;
  класс с действием в конструкторе (`Журнал(путь)`, `Холст`…) в списке не стоит и не зовётся;
- новый объект (NEWOBJ) — только `cls.__new__` класса-данных движка, без `__init__`;
- состояние (BUILD) — только объекту разрешённого класса (не классу и не функции: иначе правился бы сам движок);
- INST, OBJ, EXT, PERSID и буферы вне потока — отказ.

Прочее — `Чужое` (ValueError) словами: какое имя. Свой класс в ответе куска читается обычным pickle по явному слову
(`х.взять(путь, своя=True)`). Чтец — питоновский `pickle._Unpickler`: у сишного `find_class` не знает, зачем имя взято
(значением, под вызов или под `__new__`), и разрешённый класс можно было бы позвать с чужими аргументами."""
import io
import pickle

import numpy as np


class Foreign(ValueError):
    """В pickle с диска — имя или действие, которых движок в вариант не пишет."""


_TABLES = None


def _tables():
    """(имена, вызовы, классы, массивы): что пускает чтец. Собирается при первом чтении — классы движка тянут модули."""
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
    # классы-данные движка: объект — через __new__ и состояние, конструктор не зовётся
    classes = (Brush, Loaded, _Paints, Sameness, Response, Tiles)
    arrays = (np.ndarray, Stroke_t, Row)                 # собираются только через `_reconstruct`
    names = {(k_.__module__, k_.__qualname__): k_ for k_ in classes + arrays + (Paint, Mix)}
    names[('numpy', 'dtype')] = np.dtype
    for p_ in core_paths:                                   # файл мог писать другой numpy: имя модуля ядра у 1.x и 2.x разное
        names[(p_ + '.multiarray', '_reconstruct')] = M_._reconstruct
        names[(p_ + '.multiarray', 'scalar')] = M_.scalar
        if hasattr(CH_, '_frombuffer'):
            names[(p_ + '.numeric', '_frombuffer')] = CH_._frombuffer
    for t_ in (complex, slice, range, float, set, frozenset, bytearray, type(None)):
        names[('builtins', t_.__name__)] = t_
    names[('collections', 'OrderedDict')] = collections.OrderedDict
    # что можно позвать (REDUCE): сборка массивов, краски (конструктор только проверяет и считает), простые типы;
    # float — `Нагрузка`, NoneType — метка учёта в `Ответ` (`подсказки._Учёт`)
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
            raise Foreign(f'имя {module}.{name}') from None

    def persistent_load(self, pid):
        raise Foreign('ссылка вне файла (PERSID)')

    def _call(self):
        _, calls, _, arrays, assemble = _tables()
        stack = self.stack
        arg, f_ = stack[-1], stack[-2]
        try:
            can = calls.get(id(f_)) is f_
        except TypeError:
            can = False
        if not can:
            raise Foreign(f'вызов {_name(f_)}')
        if f_ is assemble and not (isinstance(arg, tuple) and arg and type(arg[0]) is type and arg[0] in arrays):
            raise Foreign(f'массив класса {_name(arg[0]) if isinstance(arg, tuple) and arg else "?"}')
        pickle._Unpickler.load_reduce(self)

    def _novyi(self):
        k_ = self.stack[-2]
        if not (isinstance(k_, type) and k_ in _tables()[2]):
            raise Foreign(f'объект класса {_name(k_)}')
        pickle._Unpickler.load_newobj(self)

    def _novyi_s_imenami(self):
        k_ = self.stack[-3]
        if not (isinstance(k_, type) and k_ in _tables()[2]):
            raise Foreign(f'объект класса {_name(k_)}')
        pickle._Unpickler.load_newobj_ex(self)

    def _state(self):
        _, _, classes, arrays, _ = _tables()
        resp_ = self.stack[-2]
        t_ = type(resp_)
        if isinstance(resp_, type) or not (t_ in classes or t_ in arrays or t_ is np.dtype or isinstance(resp_, np.dtype)):
            raise Foreign(f'состояние для {_name(resp_)}')
        pickle._Unpickler.load_build(self)

    def _cannot(self):
        raise Foreign('старый вызов класса (INST, OBJ) или расширение (EXT)')

    dispatch = dict(pickle._Unpickler.dispatch)
    dispatch[pickle.REDUCE[0]] = _call
    dispatch[pickle.NEWOBJ[0]] = _novyi
    dispatch[pickle.NEWOBJ_EX[0]] = _novyi_s_imenami
    dispatch[pickle.BUILD[0]] = _state
    for _code in (pickle.INST, pickle.OBJ, pickle.EXT1, pickle.EXT2, pickle.EXT4):
        dispatch[_code[0]] = _cannot
    del _code


def read(bytes_):
    """Объект из pickle `байты`, записанного движком в вариант. Чужое имя, вызов или действие — `Чужое` (сказано, что
    именно), до того, как оно выполнено; битый поток — `pickle.UnpicklingError`."""
    try:
        return _Reader(io.BytesIO(bytes_)).load()
    except (Foreign, MemoryError, RecursionError):
        raise
    except Exception as e:                           # noqa: BLE001 — битый поток у питоновского чтеца падает чем угодно
        raise pickle.UnpicklingError(f'{type(e).__name__}: {e}') from None
