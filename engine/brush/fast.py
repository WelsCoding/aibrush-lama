"""Е-3: те же действия numpy без обёрток — на мазок их тысячи, и в ¼ обёртка стоит дороже счёта.

`зажать(a, lo, hi)` — `np.clip(a, lo, hi)` бит в бит: тот же ufunc `clip`, что зовёт `np.clip` (и `minimum` / `maximum`,
когда граница None), без проверок `_wrapfunc` и `_clip`. Целые массивы — через `np.clip` (у него свои правила границ)."""
import numpy as np

try:
    from numpy._core.umath import clip as _clip
except ImportError:                       # numpy 1.x
    from numpy.core.umath import clip as _clip


def clamp(a, lo, hi):
    if lo is None or hi is None or (type(a) is np.ndarray and a.dtype.kind in 'iub'):
        return np.clip(a, lo, hi)
    return _clip(a, lo, hi)


def _pairs(sh_, n):
    if np.ndim(sh_) == 0:
        return ((int(sh_), int(sh_)),) * n
    sh_ = tuple(sh_)
    if np.ndim(sh_[0]) == 0:
        return ((int(sh_[0]), int(sh_[1])),) * n
    return tuple((int(d_), int(p_)) for d_, p_ in sh_)


def cover(a, sh_, value=0, edge=False):
    """`np.pad(a, ш)` (`constant_values=значение`) или `np.pad(a, ш, mode='edge')` при `край` — бит в бит, без разбора
    режимов `np.pad`: на мазок их сотни."""
    a = np.asarray(a)
    sh_ = _pairs(sh_, a.ndim)
    shape = tuple(n + d_ + p_ for n, (d_, p_) in zip(a.shape, sh_))
    b = np.empty(shape, a.dtype) if edge else np.full(shape, value, a.dtype)
    b[tuple(slice(d_, d_ + n) for n, (d_, _) in zip(a.shape, sh_))] = a
    if edge:
        for axis, (n, (d_, p_)) in enumerate(zip(a.shape, sh_)):
            until = [slice(None)] * a.ndim
            if d_:
                until[axis] = slice(0, d_)
                with_ = list(until); with_[axis] = slice(d_, d_ + 1)
                b[tuple(until)] = b[tuple(with_)]
            if p_:
                until[axis] = slice(d_ + n, None)
                with_ = list(until); with_[axis] = slice(d_ + n - 1, d_ + n)
                b[tuple(until)] = b[tuple(with_)]
    return b


# Е-2: выборка полей хода по отсчётам следа (ii, jj — `np.nonzero` следа (N, nm), г — гребень волоска, i0/i1 — шаг
# переноса шага пути). `A[ii, jj]`, `A[i[ii], г[jj]]` и `(A[i0] * f0 + A[i1] * f1)[:, г][ii, jj]` — те же числа одним
# `take` по плоскому номеру, без промежуточного поля (N, nm): копия, а не счёт — бит в бит. Плоские номера одного хода
# считаются раз на ход (сверка по самим массивам, `is`; держится не больше 24 наборов).
_REP = {}


def _numbers(ii, jj, key, arrays, count):
    k_ = (id(ii), id(jj)) + key
    z_ = _REP.get(k_)
    if z_ is None or z_[0] is not ii or z_[1] is not jj or any(a is not b for a, b in zip(z_[2], arrays)):
        if len(_REP) >= 24:
            _REP.clear()
        z_ = _REP[k_] = (ii, jj, arrays, count())
    return z_[3]


def along_counts(A, ii, jj):
    """`A[ii, jj]` поля (N, m) или (N, m, C)."""
    if type(A) is not np.ndarray or A.ndim < 2 or A.shape[0] * A.shape[1] == 0:
        return A[ii, jj]
    m = A.shape[1]
    f_, outside = _numbers(ii, jj, ('ind', m), (), lambda: (ii * m + jj, len(jj) and (int(jj.max()) >= m or int(jj.min()) < 0)))
    if outside:
        return A[ii, jj]
    if A.ndim == 2:
        return np.ravel(A).take(f_)
    return A.reshape((A.shape[0] * m,) + A.shape[2:]).take(f_, axis=0)


def along_ridge(A, i, g_, ii, jj):
    """`A[i[ii], г[jj]]` поля шагов переноса (Nc, nr) или (Nc, nr, C)."""
    if type(A) is not np.ndarray or A.ndim < 2:
        return A[i[ii], g_[jj]]
    nr = A.shape[1]
    f_, outside = _numbers(ii, jj, ('gr', nr, id(i), id(g_)), (i, g_), lambda: (lambda gj: (i[ii] * nr + gj, len(gj) and (int(gj.max()) >= nr or int(gj.min()) < 0)))(g_[jj]))
    if outside:
        return A[i[ii], g_[jj]]
    if A.ndim == 2:
        return np.ravel(A).take(f_)
    return A.reshape((A.shape[0] * nr,) + A.shape[2:]).take(f_, axis=0)


def between_steps(A, i0, i1, f0, f1, g_, ii, jj):
    """`(A[i0] * f0 + A[i1] * f1)[:, г][ii, jj]` поля шагов переноса A (Nc, nr): шаг пути — меж двух шагов переноса."""
    return along_hairs(A[i0] * f0 + A[i1] * f1, g_, ii, jj)


def along_hairs(T, g_, ii, jj):
    """`T[:, г][ii, jj]` поля шагов пути по гребням T (N, nr)."""
    if type(T) is not np.ndarray or T.ndim != 2:
        return T[:, g_][ii, jj]
    nr = T.shape[1]
    f_, outside = _numbers(ii, jj, ('between', nr, id(g_)), (g_,), lambda: (lambda gj: (ii * nr + gj, len(gj) and (int(gj.max()) >= nr or int(gj.min()) < 0)))(g_[jj]))
    return T[:, g_][ii, jj] if outside else np.ravel(T).take(f_)
