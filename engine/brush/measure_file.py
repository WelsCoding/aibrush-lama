"""Мн-4: мерка образца — файлом рядом с картинкой: `<картинка>.мерка-<ключ>.npz`. Второй вызов `мерка(путь, …)` не считает.

Ключ имени — доводы мерки (px/мм, окно, область, предел, сторона); внутри — хеш файла картинки и хеш кода мерки: сменилось
что-то одно — мерка считается заново и файл переписывается. В файле — числа и массивы без pickle: чужой файл кода не
выполнит. Карты, что из снимка считаются за доли секунды ('картинка', 'тон в пятне'), не пишутся — считаются, когда их
спросят. Папка только для чтения — мерка считается без файла."""
import hashlib
import json
import os
import tempfile
import zipfile
import zlib

import numpy as np

_CODE = []
_MODULES = ('manner', 'analysis', 'hand', 'quick', 'eye', 'measure_file')
_NE_TOT = (OSError, ValueError, KeyError, TypeError, IndexError, EOFError, zipfile.BadZipFile, zlib.error)


def _code():
    """Хеш кода мерки: числа от прежнего кода не берутся."""
    if not _CODE:
        h = hashlib.sha256()
        for and_ in _MODULES:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), and_ + '.py'), 'rb') as f:
                h.update(f.read())
        _CODE.append(h.hexdigest())
    return _CODE[0]


class File:
    """Место мерок одной картинки: `взять(что, доводы)` — записанное или None, `записать(что, доводы, данные)`."""

    def __init__(self, path):
        self.path = os.path.abspath(os.path.expanduser(str(path)))
        with open(self.path, 'rb') as f:
            self.hash_ = hashlib.sha256(f.read()).hexdigest()

    def name(self, what, arguments):
        key = hashlib.sha256(json.dumps([what, arguments], ensure_ascii=False).encode()).hexdigest()[:12]
        return f'{self.path}.{what}-{key}.npz'

    def take(self, what, arguments):
        try:
            with open(self.name(what, arguments), 'rb') as f, np.load(f, allow_pickle=False) as z:
                d_ = json.loads(str(z['inventory']))
                if d_['picture'] != self.hash_ or d_['code'] != _code():
                    return None
                return _back(d_['data'], z)
        except _NE_TOT:
            return None

    def write(self, what, arguments, data):
        arrays, t_span = {}, None
        inventory = json.dumps({'picture': self.hash_, 'code': _code(), 'arguments': arguments, 'data': _kind(data, arrays)}, ensure_ascii=False)
        try:
            d_, t_span = tempfile.mkstemp('.npz', '.measure-', os.path.dirname(self.path))
            with os.fdopen(d_, 'wb') as f:
                np.savez_compressed(f, inventory=np.array(inventory), **arrays)
            os.chmod(t_span, 0o644)
            os.replace(t_span, self.name(what, arguments))
        except OSError:
            if t_span is not None and os.path.exists(t_span):
                os.unlink(t_span)


def _kind(resp_, arrays):
    """Данные для JSON: тип, которого у JSON нет, — [имя типа, значение]; массивы — отдельно, под номером."""
    if isinstance(resp_, np.ndarray):
        name = f'm_{len(arrays)}'
        journal_rows = resp_.dtype == object
        arrays[name] = resp_.astype(str) if journal_rows else _already(resp_)
        return ['arr', name, 'object' if journal_rows else resp_.dtype.str]
    if isinstance(resp_, np.generic):
        return ['numpy', resp_.dtype.str, resp_.item()]
    if isinstance(resp_, dict):
        return ['dict', [[_kind(k, arrays), _kind(v, arrays)] for k, v in resp_.items()]]
    if isinstance(resp_, (list, tuple)):
        return ['list_' if isinstance(resp_, list) else 'tuple', [_kind(v, arrays) for v in resp_]]
    if resp_ is None or isinstance(resp_, (bool, int, float, str)):
        return resp_
    raise TypeError(f'мерка файлом: {type(resp_).__name__}')


def _already(a):
    """Целые — в самом узком типе, куда они входят."""
    if a.dtype == np.int64 and a.size:
        for t_ in (np.uint8, np.uint16, np.int32):
            if a.min() >= np.iinfo(t_).min and a.max() <= np.iinfo(t_).max:
                return a.astype(t_)
    return a


def _back(resp_, z):
    if not isinstance(resp_, list):
        return resp_
    if resp_[0] == 'arr':
        return z[resp_[1]].astype(object if resp_[2] == 'object' else np.dtype(resp_[2]))
    if resp_[0] == 'numpy':
        return np.dtype(resp_[1]).type(resp_[2])
    if resp_[0] == 'dict':
        return {_back(k, z): _back(v, z) for k, v in resp_[1]}
    if resp_[0] in ('list_', 'tuple'):
        v = [_back(v, z) for v in resp_[1]]
        return v if resp_[0] == 'list_' else tuple(v)
    raise ValueError(resp_[0])
