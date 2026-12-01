"""v4, 3d (B-3): the map of the gap — what share of the ground or of the lower layer shows through the paint, pixel by
pixel; the holes come as a list.

Read only: the canvas, brushes, seeds and journal stay as they are. The count is the same as in `Canvas.picture`: a
layer is laid onto what is beneath it as `k = k · skip; k = k + (color − k) · coverage` — so the light of what lies
under a layer reaches the eye by the share `(1 − coverage) · skip`, and through several layers by the product of those
shares. That is the map: 1 — only the lower one is visible (there is no paint), 0 — the lower one is covered
completely. A `skip` (non-covering paint: glazing, veil) that is three-coloured — its lightness is taken (the weights of
the channels of linear light are 0.2126, 0.7152, 0.0722).

`layer=None` — through all the layers, the ground is visible; `layer='meadow'` — through that layer and all above it:
what lies under it is visible. A hole is a connected (8 neighbours) place where the map is not below `threshold`, with an
area of at least `area` px.
"""
import numpy as np

BRIGHTNESS = np.array([0.2126, 0.7152, 0.0722], np.float32)


class Gap:
    """The answer of `c.gap_map`: `.map_` — float32 (H, W) of the region, 0–1; `.holes` — a list of dicts by falling area:
    'frame' (x0, y0, x1, y1 of the canvas), 'center' (x, y), 'area' px, 'gap' (the mean of the map inside the hole),
    'at_edge' (the hole touches the edge of the region — it may be just the edge of the zone); `.summary` — 'gap_map'
    (the mean of the map), 'share' (the share of pixels from the threshold on), 'hole_count', 'in_holes' px, 'through'
    (the layers), 'visible' ('ground' or the name of the layer under them), 'threshold', 'area', 'region';
    `.sheet` — uint8 "canvas | map" with the frames of the holes (`path` — a PNG)."""
    __slots__ = ('map_', 'holes', 'summary', 'region', '_sheet')

    def __getitem__(self, key):
        return self.summary[key]

    @property
    def sheet(self):
        return self._sheet() if callable(self._sheet) else self._sheet

    def __repr__(self):
        with_ = self.summary
        return (f'Gap({with_["region"]}: visible {with_["visible"]} {with_["gap_map"]:.3f} on average, from {with_["threshold"]} — '
                f'{with_["share"]:.3f} of the place, {with_["hole_count"]} holes' +
                (f', the largest {self.holes[0]["area"]} px at {self.holes[0]["center"]})' if self.holes else ')'))


def map_(h_, region=None, layer=None):
    """The gap map of the region (float32 (H, W)) and the layers it was taken through, and what is visible under them."""
    from .eye import _frame
    h_.compute()
    x0, y0, x1, y1 = _frame(h_, region)
    names = list(h_.layers)
    if layer is not None and layer not in names:
        raise KeyError(f'gap: there is no layer {layer!r} (layers bottom to top: {names})')
    through = names[names.index(layer):] if layer is not None else names
    visible = 'ground' if layer is None or names.index(layer) == 0 else f'under "{layer}"'
    ly, lx = slice(y0 - h_.y0, y1 - h_.y0), slice(x0 - h_.x0, x1 - h_.x0)
    k_ = np.ones((y1 - y0, x1 - x0), np.float32)
    for and_ in through:
        with_ = h_.layers[and_]
        k_ *= 1.0 - np.asarray(with_.coverage[ly, lx], np.float32)
        if with_.skip is not None:
            k_ *= np.asarray(with_.skip[ly, lx], np.float32) @ BRIGHTNESS
    np.clip(k_, 0.0, 1.0, out=k_)
    return k_, (x0, y0, x1, y1), through, visible


def gap_map(h_, region=None, layer=None, threshold=0.5, area=4, hole_count=50, path=None, scale=1, without=None, until=None):
    """B-3: the gap map of the region and the holes. In detail — the module and `Gap`."""
    from scipy import ndimage
    from .eye import without_layers
    if not 0.0 < threshold <= 1.0:
        raise ValueError('gap: the threshold runs from 0 (exclusive) to 1')
    h_ = without_layers(h_, without, until)
    k_, frame, through, visible = map_(h_, region, layer)
    x0, y0 = frame[:2]
    marks, n = ndimage.label(k_ >= threshold, structure=np.ones((3, 3), bool))
    holes = []
    if n:
        areas = np.bincount(marks.ravel(), minlength=n + 1)
        sums = np.bincount(marks.ravel(), weights=k_.ravel().astype(np.float64), minlength=n + 1)
        spots = ndimage.find_objects(marks)
        for j in np.argsort(-areas[1:], kind='stable') + 1:
            s = int(areas[j])
            if s < area:
                break
            sy, sx = spots[j - 1]
            yy, xx = np.nonzero(marks[sy, sx] == j)
            holes.append({'frame': (x0 + sx.start, y0 + sy.start, x0 + sx.stop, y0 + sy.stop),
                         'center': (round(x0 + sx.start + float(xx.mean()), 1), round(y0 + sy.start + float(yy.mean()), 1)),
                         'area': s, 'gap_map': round(float(sums[j] / s), 3),
                         'at_edge': bool(sy.start == 0 or sx.start == 0 or sy.stop == k_.shape[0] or sx.stop == k_.shape[1])})
    p_ = Gap()
    p_.map_, p_.holes, p_.region = k_, holes[:hole_count] if hole_count is not None else holes, frame
    p_.summary = {'gap_map': round(float(k_.mean()), 4), 'share': round(float((k_ >= threshold).mean()), 4), 'hole_count': len(holes),
                'in_holes': int(sum(d_['area'] for d_ in holes)), 'through': through, 'visible': visible, 'threshold': threshold,
                'area': area, 'region': frame}
    p_._sheet = lambda: _sheet(h_, p_, scale, None)
    if path is not None:
        p_._sheet = _sheet(h_, p_, scale, path)
    return p_


def _sheet(h_, p_, scale, path):
    """"canvas | map": the map in grey (white — the lower one is visible), the frames of the holes in red — on both halves."""
    from PIL import Image, ImageDraw
    from .eye import view, _scale, _sheet as sheet_panels
    left = view(h_, p_.region, scale=scale)
    right = _scale((np.repeat(p_.map_[..., None], 3, -1) * 255.0 + 0.5).astype(np.uint8), scale)
    right = right[:left.shape[0], :left.shape[1]]
    x0, y0 = p_.region[:2]
    m = left.shape[1] / max(1, p_.map_.shape[1])
    panels = []
    for a in (left, right):
        im = Image.fromarray(np.ascontiguousarray(a))
        d_ = ImageDraw.Draw(im)
        for dd in p_.holes[:20]:
            a0, b0, a1, b1 = dd['frame']
            d_.rectangle([(a0 - x0) * m - 2, (b0 - y0) * m - 2, (a1 - x0) * m + 1, (b1 - y0) * m + 1], outline=(230, 30, 30))
        panels.append(np.asarray(im))
    with_ = p_.summary
    signatures = [f'canvas {p_.region}, ×{scale}',
               f'gap: visible {with_["visible"]} (white) · mean {with_["gap_map"]:.3f} · holes {with_["hole_count"]}'.replace('.', ',')]
    return sheet_panels(panels, signatures, path)
