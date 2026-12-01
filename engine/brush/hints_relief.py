"""v4, M-2 (`REQUIREMENTS_palette.md`, DECISION DEN 18.11 21:09 +04 "yes"): the hints about the relief — counted per
layer of the canvas.

It reads the thickness and the coverage of the layers and the tone of the canvas without light — only at the border,
where the canvas is computed (`c.save`, `c.close`), and only the layers into which strokes landed since the last count;
there is no new count over pixels on a stroke. The facts (the specification — `spec/CARD_AB_hints.md`, "B", the lines
C10–C12):

    C10 "thick layer"       — a layer where the lower ones lie under it, thicker by the median than their sum by
                              `THICKER_RATIO` times and more;
    C11 "rollers at the borders" — the ridges of the relief of a layer (higher than the neighbours by `RIDGE_RIDGE` of
                              its mean thickness) in a band of ±`RIDGE_BAND_MM` at the borders of the tone take a share
                              of the place `RIDGE_IN_HOW_MUCH` times greater than in the body;
    C12 "impasto"           — for a subject (without marks — for a layer) the thickness of its layers from `IMPASTO_MM`
                              over `IMPASTO_SHARE` of the area and more.

The thresholds — by measurement (the delivery `spec/DELIVERY_v4_M-2+M-4.md`)."""

import numpy as np

THICKER_RATIO = 4.0            # C10: impasto against a wipe ×4.5–6.2; ordinary against a wipe ×2.4–2.5; impasto, fluid ×2.5
THICKER_LOW_MM = 0.01      # C10: the lower ones are thinner — the ratio is not counted (almost bare ground)
THICKER_SPOTS = 0.25       # C10: the lower ones lie under at least a quarter of the place of the layer
RIDGE_RIDGE = 0.3        # C11: a ridge — higher than both neighbours (at 0.75 and 1.5 mm across) by this share of the mean thickness of the layer
RIDGE_BAND_MM = 2.0      # C11: the band at the borders of the tone, ± mm
TONE_STEP = 24.0       # C11: the border of the tone — a drop of L over 4 mm (the squint in cells of 1 mm, as `edges` in `c.views`)
RIDGE_IN_HOW_MUCH = 2.0     # C11
RIDGE_MIN = 0.05           # C11: the ridges in the band — no less than 5 % of its place
RIDGE_VISIBLE = 0.25         # C11: a layer covered by the layers above by more than 3/4 of its place — not counted
IMPASTO_MM = 0.3        # C12: thicker than any one "ordinary" layer (for a brush of 80 px the p90 is 0.24 mm)
IMPASTO_SHARE = 0.25     # C12
PX_ON_MM = 4.0           # a canvas without px_on_mm — count it so


def _cells(a, k):
    from .eye import _cells as k_
    return k_(np.asarray(a, np.float32), k) if k > 1 else np.asarray(a, np.float32)


def _ridges(h, d):
    """How much a point is higher than both neighbours at the distance d (in x or in y — whichever is more); beyond the edge — the point itself."""
    result = None
    for axis in (0, 1):
        p_ = np.pad(h, [(d, d) if i == axis else (0, 0) for i in (0, 1)], mode='edge')
        forward = np.take(p_, range(2 * d, p_.shape[axis]), axis)
        back_idx = np.take(p_, range(0, p_.shape[axis] - 2 * d), axis)
        a = np.minimum(h - forward, h - back_idx)
        result = a if result is None else np.maximum(result, a)
    return result


def _expand(m_, r):
    """The mask expanded by a disc of radius r cells."""
    p_ = np.pad(m_, r)
    result = np.zeros_like(p_)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy * dy + dx * dx <= r * r:
                result |= np.roll(np.roll(p_, dy, 0), dx, 1)
    return result[r:-r, r:-r]


def _borders_tone(h_, cell, ppm, covers):
    """The cells (`cell` px) at the borders of the tone: a drop of the squinted L ≥ `TONE_STEP`, expanded into a band. The
    border of paint with bare ground (the rim of a blot) is not the border of the colours of two paints: only the cells
    are counted around which, 4 cells away, there is paint everywhere (`covers` — the greatest coverage over the
    layers)."""
    from .eye import oklab, _L, _srgb, _blur, _edges
    rice = np.asarray(h_._picture(False, None, None, 0.0, None), np.float32)   # not an output: C4 does not count it
    lin = np.stack([_cells(rice[..., i], cell) for i in range(3)], -1)
    L = _blur(_L(oklab(_srgb(lin))[..., 0]).astype(np.float32), 2)
    tone_drop = _edges(L, TONE_STEP)[0]
    bare = covers[:L.shape[0], :L.shape[1]] <= 0.5
    edge = (tone_drop >= TONE_STEP) & ~_expand(bare, 4)
    r = max(1, int(round(RIDGE_BAND_MM * ppm / cell)))
    return _expand(edge, r) if edge.any() else edge


def count(h_, layers, subjects):
    """The facts of the relief for the layers `layers` (names) and the subjects `subjects` ({key: (the layers of the
    subject, the cells — a set of the numbers y·100000 + x of `CELL` cells)}). The answer — [(a kind, a key, a fact,
    the tools)]."""
    from .eye import MM_ON_H
    from .hints import CELL, _ch_
    names = list(h_.layers)
    if not names:
        return []
    ppm = float(h_.px_on_mm or PX_ON_MM)
    step = max(1, int(round(ppm / 4.0)))              # ~0.25 mm — for the ridges
    cell = 4 * step                                  # ~1 mm
    result = []
    thick, covers = {}, {}

    def t_(and_):
        if and_ not in thick:
            with_ = h_.layers[and_]
            thick[and_] = _cells(with_.thickness[:, :], cell) * MM_ON_H
            covers[and_] = _cells(with_.coverage[:, :], cell)
        return thick[and_], covers[and_]

    band = None
    for and_ in names:
        if and_ not in layers:
            continue
        h, p_ = t_(and_)
        own_part = p_ > 0.5
        if not own_part.any():
            continue
        # C10 — a thick layer
        i = names.index(and_)
        if i:
            low_side = sum(t_(j)[0] for j in names[:i])
            low_covers = np.maximum.reduce([t_(j)[1] for j in names[:i]])
            common_arr = own_part & (low_covers > 0.5)
            if common_arr.sum() >= THICKER_SPOTS * own_part.sum():
                verh_m, niz_m = float(np.median(h[common_arr])), float(np.median(low_side[common_arr]))
                if niz_m >= THICKER_LOW_MM and verh_m >= THICKER_RATIO * niz_m:
                    result.append(('S_10', 'S_10:with_:' + and_,
                                 f'layer "{and_}" — thickness {_ch_(verh_m, 2)} mm, under it {_ch_(niz_m, 2)} mm, ×{_ch_(verh_m / niz_m)} '
                                 f'(over {100.0 * common_arr.sum() / own_part.sum():.0f} % of its place)',
                                 ["c.views(region).arrays['layer_thickness']", 'load_for(brush, thickness=)', 'c.stroke(…, thinner=)']))
        # C11 — the rollers at the borders of the tone
        H = _cells(h_.layers[and_].thickness[:, :], step) * MM_ON_H
        mean = float(h[own_part].mean())
        if mean > 1e-6:
            gr = np.maximum(_ridges(H, max(1, int(round(0.75 * ppm / step)))), _ridges(H, max(1, int(round(1.5 * ppm / step)))))
            ridge = _cells(gr, 4)[:h.shape[0], :h.shape[1]] > RIDGE_RIDGE * mean     # a ridge on average over a cell of ~1 mm
            if band is None:
                band = _borders_tone(h_, cell, ppm, np.maximum.reduce([t_(j)[1] for j in names]))[:h.shape[0], :h.shape[1]]
            visible = own_part
            if i + 1 < len(names):                       # the ridges under foreign paint on top — not the contours of this layer
                visible = own_part & (np.maximum.reduce([t_(j)[1] for j in names[i + 1:]]) <= 0.5)
            v_polose, v_tele = visible & band, visible & ~band
            if visible.sum() >= RIDGE_VISIBLE * own_part.sum() and v_polose.sum() >= max(16, 0.01 * visible.sum()) and v_tele.any():
                N, M = float(ridge[v_polose].mean()), float(ridge[v_tele].mean())
                if N >= RIDGE_MIN and N >= RIDGE_IN_HOW_MUCH * M:
                    result.append(('S_11', 'S_11:with_:' + and_,
                                 f'layer "{and_}" — the ridges of a roller over {100 * N:.0f} % of the place in the band ±{RIDGE_BAND_MM:.0f} mm at the borders of the tone, '
                                 f'in the body — over {100 * M:.0f} %',
                                 ['c.view(region, light=)', "c.views(region).arrays['edges']", 'c.test']))
    # C12 — impasto (a subject; without marks — a layer)
    large = {}
    for ko, (sl, cells) in subjects.items():
            sl = [s for s in sl if s in h_.layers]
            if not sl or not cells:
                continue
            for s in sl:
                if s not in large:
                    large[s] = _large(h_, s, CELL)
            h = sum(large[s][0] for s in sl)
            p_ = np.maximum.reduce([large[s][1] for s in sl])
            c = np.asarray(sorted(cells), np.int64)
            cy, cx = c // 100000 - h_.y0 // CELL, c % 100000 - h_.x0 // CELL
            m_ = (cy >= 0) & (cx >= 0) & (cy < h.shape[0]) & (cx < h.shape[1])
            hh, pp = h[cy[m_], cx[m_]], p_[cy[m_], cx[m_]]
            hh = hh[pp > 0.5]
            if len(hh) < 4:
                continue
            share = float((hh >= IMPASTO_MM).mean())
            if share >= IMPASTO_SHARE:
                name = f'subject "{ko.split(":", 1)[1]}"' if ko.startswith('resp_:') else f'layer "{ko.split(":", 1)[1]}"'
                result.append(('S_12', 'S_12:' + ko, f'{name} — thicker than {_ch_(IMPASTO_MM)} mm over {100 * share:.0f} % of its area '
                             f'(the median {_ch_(float(np.median(hh)), 2)} mm, up to {_ch_(float(hh.max()), 2)} mm)',
                             ["c.views(region).arrays['thickness']", 'load_for(brush, thickness=)', 'c.stroke(…, thinner=)']))
    return result


def _large(h_, layer, cell):
    """The thickness (mm) and the coverage of a layer averaged over cells of `cell` px (an incomplete cell at the edge — by its own pixels)."""
    from .eye import MM_ON_H
    with_ = h_.layers[layer]
    V_, SH_ = h_.height, h_.width
    ny, nx = -(-V_ // cell), -(-SH_ // cell)
    result = []
    for a in (with_.thickness[:, :], with_.coverage[:, :]):
        b = np.zeros((ny * cell, nx * cell), np.float32)
        b[:V_, :SH_] = a
        n = np.zeros_like(b)
        n[:V_, :SH_] = 1.0
        s = b.reshape(ny, cell, nx, cell).sum((1, 3))
        result.append(s / np.maximum(n.reshape(ny, cell, nx, cell).sum((1, 3)), 1.0))
    return result[0] * MM_ON_H, result[1]
