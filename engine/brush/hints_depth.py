"""The hint C23 "depth" (DECISION DEN 26.11 17:38 +04 "Hints - decision"): a sheet without depth — by the picture.

Only on `c.save` and only by the picture of the canvas with the light of the relief (`LIGHT`), without a neural network;
the picture is not an output: it does not touch the hint C4. The subjects — the places of their strokes with paint (the
cells of `hints.CELL` px, the count of the hints `r_['spots']`); a cell several subjects painted into is taken by the
smaller of them (an object over the background, an underpainting). A subject in the count — from `CELLS` of its cells.
For each:

- **hard edges** — the share of hard ones among the edges (L in cells of `EDGE_MM` 0.5 mm, a drop over 2 mm from
  `EDGE_L`, hard — more than 60 % of the drop per one step: `eye._edges`, the same measure as "edges" in `c.manner`);
- **the spread of the tone** — L of the grey scale, averaged over its cells (~4 mm) inside the subject (the four
  neighbours of a cell are also its own: at the rim a cell is half foreign): p90 − p10; with fewer than `INSIDE` cells
  inside — not measured.

The fact — from `SUBJECTS` subjects in the count, if the sharpness is the same for all (the p10 of the share of hard
edges over the subjects — from `HARD`) or the tone inside the subjects is flat (the median of the spread — up to `SPAN`):
"it looks like an appliqué". The thresholds — by measurement over the sheets of the runs (the delivery
`spec/DELIVERY_hints_straightness_depth.md`)."""
import numpy as np

SUBJECTS = 3         # subjects in the count — no fewer
CELLS = 12          # its own cells (32 px) of a subject — from this many it is in the count
INSIDE = 4           # cells inside the subject (all four neighbours its own) — from this many the spread of the tone is measured
EDGES = 0.05         # the share of edges in the cells of a subject below this — the share of hard ones is not counted for it
EDGE_MM = 0.5        # mm: the cell of the measure of the edges
EDGE_L = 8.0         # L: the drop over 2 mm from which a place is an edge (as `manner.THRESHOLD_EDGES`)
HARD = 0.66       # the p10 of the share of hard edges over the subjects — from it "the sharpness is one" (portraits 0.57, 0.63; "self-portrait" 0.69–0.75, expressions 0.72–0.74)
SPAN = 45.0        # L: the median of the spread of the tone inside the subject — up to it "the tone is flat" (portraits 48, 49; "self-portrait" 40–43, the study Nt 43)
STROKES = 300          # new strokes since the last measure — fewer than this: the measure is not repeated
PX_ON_MM = 4.0       # a canvas without px_on_mm — count it so
LIGHT = True          # the picture — with the light of the relief, as it is seen: without light the edges of the pile fade ("self-portrait"
                     # 22.11 by a replay: the p10 of hard without light 0.63, with light 0.69; its PNG — 0.75); 2400×3000 — 2.3 s


def _own(subjects):
    """{key: a set of cells} -> {key: an array of its own cells}: a common cell is taken by the subject with fewer cells."""
    owner = {}
    for ko, cells in sorted(subjects.items(), key=lambda t: (-len(t[1]), t[0])):
        for c in cells:
            owner[c] = ko
    own_part = {}
    for c, ko in owner.items():
        own_part.setdefault(ko, []).append(c)
    return {ko: np.asarray(sorted(v), np.int64) for ko, v in own_part.items()}


def measure(h_, subjects, cell):
    """The measure over the subjects: {key: (its own cells, the share of hard edges or None, the spread of the tone L)}.
    `subjects` — {key: the cells (the numbers y·100000 + x of `cell` px cells of the canvas whole)}."""
    from .eye import oklab, _L, _srgb, _edges
    ppm = float(h_.px_on_mm or PX_ON_MM)
    k_ = max(1, int(round(EDGE_MM * ppm)))                     # px per cell of the edges
    lin = h_._picture(LIGHT, None, None, 0.0, None)           # not an output: C4 does not count it
    V_, SH_ = lin.shape[0] // k_ * k_, lin.shape[1] // k_ * k_
    lin = lin[:V_, :SH_].reshape(V_ // k_, k_, SH_ // k_, k_, 3).mean((1, 3), dtype=np.float32)
    L = _L(oklab(_srgb(lin))[..., 0]).astype(np.float32)
    _, hard, soft = _edges(L, EDGE_L)
    ny, nx = L.shape
    # a cell of 0.5 mm -> a cell of the count (its number in the grid of the canvas whole)
    gy = (np.arange(ny) * k_ + h_.y0) // cell
    gx = (np.arange(nx) * k_ + h_.x0) // cell
    ky, kx = int(gy.max()) + 1, int(gx.max()) + 1
    number = (gy[:, None] * kx + gx[None, :]).ravel()
    n = np.bincount(number, minlength=ky * kx).astype(np.float64)
    mid = np.bincount(number, L.ravel().astype(np.float64), ky * kx) / np.maximum(n, 1)
    nj = np.bincount(number, hard.ravel().astype(np.float64), ky * kx)
    nm = np.bincount(number, soft.ravel().astype(np.float64), ky * kx)
    result = {}
    for ko, c in _own(subjects).items():
        cy, cx = c // 100000, c % 100000
        m_ = (cy < ky) & (cx < kx)
        i = cy[m_] * kx + cx[m_]
        i = i[n[i] > 0]
        if len(i) < CELLS:
            continue
        j, s = float(nj[i].sum()), float(nm[i].sum())
        share = j / (j + s) if (j + s) >= EDGES * float(n[i].sum()) else None
        exists = set(c.tolist())                              # the tone — by the cells inside the subject: at the rim a cell
        inside = [v for v in c[m_].tolist()                   # is half foreign or bare ground
                  if {v - 1, v + 1, v - 100000, v + 100000} <= exists]
        t = mid[[(v // 100000) * kx + v % 100000 for v in inside]] if len(inside) >= INSIDE else None
        result[ko] = (int(len(i)), share, None if t is None else float(np.percentile(t, 90) - np.percentile(t, 10)))
    return result


def count(h_, subjects, cell, sample=None):
    """The fact C23 or None: (a key, a fact, the tools). `sample` — [the hard edges of the canvas, of the sample] from
    `c.manner(…, sample=)` or None."""
    from .hints import _ch_, _mn
    m_ = measure(h_, subjects, cell)
    if len(m_) < SUBJECTS:
        return None
    shares = np.asarray([v[1] for v in m_.values() if v[1] is not None], np.float64)
    span = np.asarray([v[2] for v in m_.values() if v[2] is not None], np.float64)
    one = len(shares) >= SUBJECTS and float(np.percentile(shares, 10)) >= HARD
    flat = len(span) >= SUBJECTS and float(np.median(span)) <= SPAN
    if not (one or flat):
        return None
    ch_ = []
    if len(shares):
        ch_.append(f'hard edges {100 * np.percentile(shares, 10):.0f}–{100 * np.percentile(shares, 90):.0f} %'
                 + (' — the sharpness is one' if one else ''))
    if len(span):
        ch_.append(f'the tone inside p50 {np.median(span):.0f} L' + (' — flat' if flat else ''))
    at_ = ''
    if sample and sample[0] is not None and sample[1] is not None:
        at_ = f'; the sample has hard edges {_ch_(100 * sample[1], 0)} %'
    and_ = ['c.transition(region)', 'edge_for(brush, border_mm=)', "Paint(rgb, 'glazing')"]
    head = f'{_mn(len(m_), "subject", "subjects", "subjects")}: ' + '; '.join(ch_)
    return 'S_23:canvas', head + at_ + '; it looks like an appliqué', and_      # up to 230 characters as a line (5d): 39 subjects, a sample — 229
