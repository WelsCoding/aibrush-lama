"""E-3: the same numpy work without wrappers — one stroke makes thousands of such calls, and at a quarter of the cost a
wrapper costs more than the work itself.

`clamp(a, lo, hi)` is `np.clip(a, lo, hi)` bit for bit: the same `clip` ufunc that `np.clip` calls (and `minimum` /
`maximum` when a bound is None), without the `_wrapfunc` and `_clip` checks. Integer arrays go through `np.clip`
(it has its own rules for bounds)."""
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
    """`np.pad(a, sh)` (`constant_values=value`) or `np.pad(a, sh, mode='edge')` when `edge` — bit for bit, without
    numpy looking at the pad modes: a stroke makes hundreds of them."""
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


# E-2: gather stroke fields by trace samples (ii, jj — `np.nonzero` of the trace (N, nm), g — the hair ridge, i0/i1 —
# the transfer step of a path step). `A[ii, jj]`, `A[i[ii], g[jj]]` and `(A[i0] * f0 + A[i1] * f1)[:, g][ii, jj]` give the
# same numbers with one flat-index `take`, without an intermediate (N, nm) field: a copy, not maths — bit for bit. Indices
# of one stroke are computed once per stroke (checked against the arrays by `is`; at most 24 sets are kept).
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
    """`A[ii, jj]` for a field of shape (N, m) or (N, m, C)."""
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
    """`A[i[ii], g[jj]]` for a transfer-step field (Nc, nr) or (Nc, nr, C)."""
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
    """`(A[i0] * f0 + A[i1] * f1)[:, g][ii, jj]` for the transfer-step field A (Nc, nr): a path step lies between two transfer steps."""
    return along_hairs(A[i0] * f0 + A[i1] * f1, g_, ii, jj)


def along_hairs(T, g_, ii, jj):
    """`T[:, g][ii, jj]` for the path-step field over ridges T (N, nr)."""
    if type(T) is not np.ndarray or T.ndim != 2:
        return T[:, g_][ii, jj]
    nr = T.shape[1]
    f_, outside = _numbers(ii, jj, ('between', nr, id(g_)), (g_,), lambda: (lambda gj: (ii * nr + gj, len(gj) and (int(gj.max()) >= nr or int(gj.min()) < 0)))(g_[jj]))
    return T[:, g_][ii, jj] if outside else np.ravel(T).take(f_)
