"""M-7, M-9: what, on a canvas that is not at `mm.NATIVE` px/mm, still holds px and so departs from the physics tuning — for
the draft line of `brush.replay --scale` < 1 and hint C15 "scale". Reads the brush only; it does not touch the physics
(`mm.py`, `numbers.py`) and is not part of the calibration hash."""
from .mm import NATIVE, _k

NARROW_PX = 24.0     # px: at this many canvas px and narrower the narrow-brush physics kicks in, and its thresholds are in px (`numbers._JAB`
                    # 24, `_EDGE_ONE` 24, `_EDGE_NARROW` 20, `_OSTRAYA` 16, `_HALF_FILM` 14, `_THREE_NAR` 12, `_SLIT_NAR` 8)
THICK = 0.6        # load (a number): from here on the edge is that of a thick brush (`_SIDE` 1.3 px, `_ANGLE`) in px; 'impasto' — 0.9
HOLDS_PX = ('narrow_band', 'soft', 'dry', 'thick_brush_edge')


def width_px(brush, px_on_mm):
    """Brush width in px of a canvas at `px_on_mm` (a brush in mm follows it, a brush in px stays as it is)."""
    if getattr(brush, 'width_mm', None) is not None and px_on_mm:
        return float(brush.width_mm) * float(px_on_mm)
    return float(brush.width)


def holds_px(brush, load=None, px_on_mm=None):
    """M-7, M-9: in what way a stroke of this brush on a canvas at `px_on_mm` departs from the physics tuning (8 px/mm) — a tuple
    of words from `HOLDS_PX`; at the native scale (and without `px_on_mm`) — empty. 'narrow_band' — the brush is narrower
    than `NARROW_PX` px on this canvas or at the native scale (the width in mm is the same); 'soft' — `border` > 0 and not
    a palette knife; 'dry' — the load is 'dry'; 'thick_brush_edge' — the load is 'impasto' or a number from `THICK`.
    Reads the brush only."""
    k = _k(px_on_mm)
    if k == 1.0:
        return ()
    n_ = getattr(brush, 'load', None) if load is None else load
    sh_ = width_px(brush, px_on_mm)
    what = []
    if min(sh_, sh_ / k) < NARROW_PX:
        what.append('narrow_band')
    if getattr(brush, 'border', 0.0) > 0.0 and getattr(brush, 'shape', '') != 'palette_knife':
        what.append('soft')
    if n_ == 'dry':
        what.append('dry')
    if n_ == 'impasto_paint' or (isinstance(n_, (int, float)) and not isinstance(n_, bool) and float(n_) >= THICK):
        what.append('thick_brush_edge')
    return tuple(what)
