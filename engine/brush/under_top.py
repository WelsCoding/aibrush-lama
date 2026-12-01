"""v4, Sl-1: how much of the trace is visible on the sheet, i.e. not covered by the layers above. Read only: the canvas,
brushes, seeds and journal stay as they are.

The count is the same as in `Canvas._color`: every layer above lays its colour down by a share of its coverage, and what
lies beneath reaches the eye by the share `1 − coverage`; through several layers it is a product. It is taken over the
pixels of the trace (the same place `o.color` is measured; for a wiped stroke, under the brush where it took paint off),
the mean is `o.visible`. A skip of non-covering paint (glazing) does not cover and does not count, however dark it is:
only coverage covers. `covered` — the layer that took the most (counted top down, as the eye sees) — `o.covered`.
"""
import numpy as np

ALONG = 16384             # no more than this many pixels of the trace (for a big one, every k-th)
CLOSED = 0.25          # "covered": less than this share of the trace is visible — hint C21
WORD = 0.9            # below that the word in `print(o)` and the name of the covering layer appear


def under_top(h_, layer, resp_, fields, threshold):
    """The response `o` of a stroke into the layer `layer`, the fields of its trace: sets `o.visible` and `o.covered` when the
    layers above covered something. `threshold` — the coverage level from which a pixel counts as trace
    (`response.BODY` of the body)."""
    names = list(h_._layers)
    above = names[names.index(layer) + 1:]
    if not above:
        return
    gy, gx = h_._region(tuple(resp_))
    where = None
    light = None                                     # the share of light from this place to the eye: top down
    took = []
    for name in reversed(above):
        with_ = h_._layers[name]
        a = np.asarray(with_.coverage[gy, gx])
        if not a.any():
            continue
        if where is None:
            mask = fields['alpha'] >= threshold if resp_.__dict__['color'] is not None else fields['touch'] > 0.5
            if resp_.__dict__['color'] is None and float(fields['removed']) <= 0.0:
                return
            where = np.flatnonzero(mask)
            if not len(where):
                return
            if len(where) > ALONG:
                where = where[::-(-len(where) // ALONG)]
            light = np.ones(len(where))
        p_ = np.clip(a.ravel()[where], 0.0, 1.0)
        took.append((float((light * p_).sum()), name))
        light = light * (1.0 - p_)
    if where is None:
        return
    visible = round(float(light.mean()), 4)
    if visible < 1.0:
        resp_.__dict__['visible'] = visible
        if visible < WORD:
            resp_.__dict__['closed_flag'] = max(took, key=lambda p: p[0])[1]


def word(visible, closed_flag):
    """ The fact C21 — both in `print(o)` and in the hint."""
    return f'visible on the sheet {visible:.2f} — covered by the layer "{closed_flag}"'
