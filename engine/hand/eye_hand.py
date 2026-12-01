"""The eye of the hand live (Rm-4): what the hand sees on the canvas before a pass, and the finishing of the islands of
ground.

The eye does not look at the whole canvas and not at every pass. It remembers the canvas by tiles of `TILE_MM`: a piece of
the canvas (a tile with its neighbours) is taken when a pass first comes into it (on the cores it waits only for the
passes of this tile — `Canvas._under_hand`, the queue of the rest is counted further), and then it writes its own passes
into it itself, from memory; the memory is dropped when the canvas is counted anyway — the model looked at it or corrects
past the brush — and the next pass takes the tiles anew. The writing goes in phrases of 3–7 passes
(`Livehand.phrase`); between the phrases the hand steps away with the eye; a pass further than `FIELD_MM` from the place of
the phrase — a new phrase.

Before a pass: under the start, the middle and the end — the ground, its own paint or somebody's. Over wet paint the brush
sticks — the hand goes slower and lighter; ahead past the end somebody's paint — the hand brakes at the border and aims
more exactly; before an exact place (a short pass in an important place) — a try in the air.

The finishing: when a phrase is over and the hand has stepped away with the eye, it looks for islands of bare ground
inside what it has already closed with its own passes (the track of the intended paths of the width `TRACE` of the
brush, without the rim `RIM_MM`) — not a zone and not what the model left between the passes. An island from `OSTROV_MM2`
— one pass along its long axis (a round island — along the pass of the neighbouring stroke; an island shorter than the
width of the brush — one short touch with the brush across it), with the brush of the pass that lies there, with the paint
that really lies around the island (the colour is taken from the canvas and not from the row of the neighbouring pass).
Hair gaps already `2 · SLIT_MM` — not islands. The passes of the finishing go through the same hand and into the journal —
with the mark "arm_fill". When the hand looks: along the writing — the place of the phrase after which `LAG` passes have
lain down, and only the big islands (from `KRUPNYI_MM2`); before any reading of the canvas by the model and before a
correction past the brush — everything that is left, and the small ones. The look on the cores waits for the passes of
its place — that is why the hand does not look at the fresh passes along the writing: the queue of the passes does not
stand.

Everything is counted in cells of `CELLS_ON_MM` per mm — it does not depend on the density of the canvas."""
import math

import numpy as np

CELLS_ON_MM = 4.0
FIELD_MM = 30.0            # a pass further than this from the place of the phrase — the hand moved, a new phrase
TILE_MM = 16.0          # a tile of the memory of the eye
OUTSKIRTS = 3                # the look takes a tile and this many neighbours to each side (7 × 7 tiles — 112 mm)
LAG = 48           # passes: along the writing the hand looks at the holes of a phrase when this many passes have
                          # lain down after it (the fresh ones are still counted on the cores — the look would wait for
                          # them, and the queue would stand)
TRACE = 0.8                # the share of the width of the brush: what a pass 'wanted to close'
RIM_MM = 0.8           # the rim of the intended — not a hole (the edge of a spot is torn by itself)
SLIT_MM = 0.25            # a gap narrower than two of these — a hair between the strands, not an island
OSTROV_MM2 = 2.0          # an island of ground from this area is finished
KRUPNYI_MM2 = 8.0         # along the writing (a phrase back) — only such ones; the smaller ones wait until the model looks at the canvas
V_KRASKE = 0.75           # the share of the ring around an island under paint: less — it is the edge of a spot and not an island
BARE = 0.5                # the gap of the ground from this — bare (as the threshold of `c.gap`)
BEHIND_END_MM = 3.5        # where the eye looks past the end of a pass
OWN = 0.22               # the sum of the differences of a linear colour: nearer — its own paint
ISLANDS_BEHIND_VIEW = 12
CIRCLES = 2                # how many times the hand comes back to a place it has finished


def path_intentions(d, seed):
    """The path with which a pass is intended (px of the canvas, (n, 2)), by the row of the journal before the hand;
    None — not a pass of a brush along a path."""
    from .patch import vid_hoda, path_engine, _points
    kind, _ = vid_hoda(d)
    try:
        if kind in ('targets', 'core'):
            return np.asarray(path_engine(d, seed), float)[:, :2]
        if kind == 'wet_rows':
            A = _points(d)
            return None if A is None or len(A) < 2 else np.asarray(A[:, :2], float)
    except (ValueError, TypeError, KeyError):
        return None
    return None


def _own_color(d):
    """The colour of the paint of a pass, linear — if the row has one paint as a colour; otherwise None (a picking, live
    paint)."""
    c_ = d.get('color')
    if isinstance(c_, (list, tuple)) and len(c_) == 3 and all(isinstance(v, (int, float)) for v in c_):
        from brush.paint import to_linear
        return np.asarray(to_linear(c_), np.float32)
    return None


def _cells(a, shape):
    """A field in px -> cells (the mean over a cell)."""
    from PIL import Image
    if a.ndim == 3:
        return np.dstack([_cells(a[..., i], shape) for i in range(a.shape[2])])
    return np.array(Image.fromarray(np.ascontiguousarray(a, np.float32), 'F').resize((shape[1], shape[0]), Image.BOX))


class Eyehand:
    def __init__(self, h_):
        self.px = float(h_.px_on_mm or 8.0)
        self.g_ = min(CELLS_ON_MM, self.px)                      # cells per mm
        self.k = self.px / self.g_                                 # px in a cell
        self.V_, self.SH_ = int(math.ceil(h_.full_height / self.k)), int(math.ceil(h_.full_width / self.k))
        self.canvas = (int(h_.full_width), int(h_.full_height))
        self.intended = np.zeros((self.V_, self.SH_), bool)
        self.strokes = []            # the intended passes: the path (cells), the width (cells), the brush, the fields of the call, the stage, the object
        self.frames = []           # their frames in cells (x0, y0, x1, y1)
        self.T = int(round(TILE_MM * self.g_))
        self.tiles = {}          # (ty, tx) -> [the gap, the colour, the wet] in cells: what the eye remembers of the canvas
        self.goes = False         # a phrase is begun
        self.when = False         # it is time to look at the holes along the writing
        self.stroke_count = 0
        self.phrase = None         # the frame of the passes of the current phrase, cells
        self.to_view = 0
        self.queue = []         # [the frame of the phrase (cells), the round]: they wait for a look at the holes
        self.views = self.finished = 0

    # ------------------------------------------------------------------ the look
    def _frame(self, P, field):
        x0, y0 = np.floor(P.min(0) - field).astype(int)
        x1, y1 = np.ceil(P.max(0) + field).astype(int) + 1
        return max(x0, 0), max(y0, 0), min(x1, self.SH_), min(y1, self.V_)

    def _take(self, h_, r):
        """A piece of the canvas by a frame in cells -> (the gap, the colour, the wet) in cells."""
        k = self.k
        px = (int(r[0] * k), int(r[1] * k), min(int(math.ceil(r[2] * k)), self.canvas[0]), min(int(math.ceil(r[3] * k)), self.canvas[1]))
        p_, c_, with_ = h_._under_hand(px)
        shape = (r[3] - r[1], r[2] - r[0])
        self.views += 1
        if p_.shape == shape:
            return np.array(p_), np.array(c_), np.array(with_)
        return _cells(p_, shape), _cells(c_, shape), _cells(with_, shape)

    def _tile(self, h_, ty, tx):
        p_ = self.tiles.get((ty, tx))
        if p_ is None:
            # the look: a tile and its neighbours of `OUTSKIRTS` tiles in one piece — while the hand writes here, the eye
            # does not wait for the canvas
            T = self.T
            y0, y1 = max(ty - OUTSKIRTS, 0), min(ty + OUTSKIRTS, (self.V_ - 1) // T)
            x0, x1 = max(tx - OUTSKIRTS, 0), min(tx + OUTSKIRTS, (self.SH_ - 1) // T)
            r = (x0 * T, y0 * T, min((x1 + 1) * T, self.SH_), min((y1 + 1) * T, self.V_))
            piece = self._take(h_, r)
            for j in range(y0, y1 + 1):
                for i in range(x0, x1 + 1):
                    if (j, i) not in self.tiles:
                        where = (slice(j * T - r[1], min((j + 1) * T, self.V_) - r[1]), slice(i * T - r[0], min((i + 1) * T, self.SH_) - r[0]))
                        self.tiles[j, i] = [np.array(a[where]) for a in piece]
            p_ = self.tiles[ty, tx]
        return p_

    def forget(self):
        """The canvas is counted or corrected past the brush: the memory of the eye — anew from the canvas."""
        self.tiles.clear()

    def _what(self, h_, p, own_paint):
        """At the point p (cells of the canvas): (whether there is paint, whether it is somebody's, whether it is wet)."""
        x, y = int(p[0]), int(p[1])
        if not (0 <= x < self.SH_ and 0 <= y < self.V_):
            return False, False, False
        T = self.T
        p_, c_, with_ = self._tile(h_, y // T, x // T)
        x, y = x % T, y % T
        if p_[y, x] >= BARE:
            return False, False, False
        foreign_side = own_paint is not None and float(np.abs(c_[y, x] - own_paint).sum()) >= OWN
        return True, foreign_side, bool(with_[y, x] > 0.05)

    def before_stroke(self, h_, d, path_px, hand):
        """What the eye sees under the intended pass -> a function for `patch.run_line` (a pass -> the corrections to the
        hand) or None."""
        P = path_px / self.k
        if self.goes and self.phrase is not None:
            f, field = self.phrase, FIELD_MM * self.g_
            if not (f[0] - field <= P[0, 0] <= f[2] + field and f[1] - field <= P[0, 1] <= f[3] + field):
                self.end_phrases(hand)                             # the hand moved to another place — a new phrase
        if not self.goes:
            self.goes, self.to_view = True, hand.phrase()
        own_paint = _own_color(d)
        d_ = P[-1] - P[max(len(P) - 4, 0)]
        n = float(np.hypot(*d_))
        behind = P[-1] + (d_ / n if n > 1e-6 else 0.0) * BEHIND_END_MM * self.g_
        under = [self._what(h_, p, own_paint) for p in (P[0], P[len(P) // 2], P[-1])]
        wet_data = sum(1 for exists, _, wet_amount in under if exists and wet_amount) / 3.0
        ahead = self._what(h_, behind, own_paint)
        u_kraya = ahead[1] and not under[2][1]
        length = float(np.sum(np.hypot(*np.diff(P, axis=0).T))) / self.g_

        def corrections(stroke_t):
            sq = {'brake': 0.10 * wet_data, 'easier': 1.0 - 0.10 * wet_data}
            if u_kraya:
                stroke_t['tolerance'] = 0.6 * stroke_t.get('tolerance', 3.0)
                sq['brake'] += 0.12
            if stroke_t.get('interest', 0.5) >= 0.75 and length < 15.0:
                sq['exacter'] = 0.65                                # a try before an exact place
            return sq
        return corrections

    def posle_hoda(self, d, path_px, brush, hand):
        """A pass is accepted: it is the intended of the hand and the last thing that lies in the memory of the eye; the
        phrase goes towards its end."""
        from PIL import Image, ImageDraw
        P = path_px / self.k
        w = float(d.get('size', 16.0)) / self.k
        r = self._frame(P, 0.5 * w + 1)
        covers = (brush is not None and d.get('load') != 'dry' and d.get('reserve') is None
                 and float(d.get('opacity', 1.0)) >= 0.5 and not d.get('medium'))
        if r[2] > r[0] and r[3] > r[1]:
            m_ = Image.new('L', (r[2] - r[0], r[3] - r[1]), 0)
            ImageDraw.Draw(m_).line([(float(x - r[0]), float(y - r[1])) for x, y in P], fill=255,
                                   width=max(1, int(round(TRACE * w))), joint='curve')
            m_ = np.asarray(m_) > 0
            if covers:
                self.intended[r[1]:r[3], r[0]:r[2]] |= m_
                self.strokes.append(dict(P=P, w=w, brush=brush, layer=d.get('layer', 'base'), load=d.get('load'),
                                      stage=d.get('stage'), subject=d.get('object')))
                self.frames.append(r)
                self.phrase = r if self.phrase is None else (min(self.phrase[0], r[0]), min(self.phrase[1], r[1]),
                                                         max(self.phrase[2], r[2]), max(self.phrase[3], r[3]))
            own_paint, T = _own_color(d), self.T                       # its own pass — into the memory of the eye (into the tiles already taken)
            for ty in range(r[1] // T, (r[3] - 1) // T + 1):
                for tx in range(r[0] // T, (r[2] - 1) // T + 1):
                    pl = self.tiles.get((ty, tx))
                    if pl is None:
                        continue
                    a = (max(r[0], tx * T), max(r[1], ty * T), min(r[2], (tx + 1) * T), min(r[3], (ty + 1) * T))
                    part = m_[a[1] - r[1]:a[3] - r[1], a[0] - r[0]:a[2] - r[0]]
                    dest = (slice(a[1] - ty * T, a[3] - ty * T), slice(a[0] - tx * T, a[2] - tx * T))
                    pl[0][dest][part] = 0.0
                    pl[2][dest][part] = 1.0
                    if own_paint is not None:
                        pl[1][dest][part] = own_paint
        self.stroke_count += 1
        self.to_view -= 1
        if self.to_view <= 0:
            self.end_phrases(hand)
        if not self.when and any(z_[1] == 0 and self.stroke_count - z_[2] >= LAG for z_ in self.queue[:4]):
            self.when = True

    def end_phrases(self, hand):
        """The phrase is over: the hand steps away with the eye; the place of the phrase — into the queue for a look at the
        holes."""
        if not self.goes:
            return
        hand.moved_away()
        if self.phrase is not None:
            self.queue.append([self.phrase, 0, self.stroke_count])
        self.phrase, self.goes = None, False

    # ------------------------------------------------------------------ the finishing
    def islands(self, h_, frame, area_mm2=OSTROV_MM2):
        """The islands of ground (from `area_mm2`) inside the intended in a frame (cells): a list of the passes of the
        finishing, the big ones first."""
        from scipy import ndimage
        g_ = self.g_
        field = int(math.ceil((RIM_MM + 2.0) * g_))
        r = (max(frame[0] - field, 0), max(frame[1] - field, 0), min(frame[2] + field, self.SH_), min(frame[3] + field, self.V_))
        if r[2] - r[0] < 3 or r[3] - r[1] < 3:
            return []
        rear = self.intended[r[1]:r[3], r[0]:r[2]]
        if not rear.any():
            return []
        inside = ndimage.binary_erosion(rear, iterations=max(1, int(round(RIM_MM * g_))))
        if not inside.any():
            return []
        gap_map, color, _ = self._take(h_, r)
        hole = (gap_map >= BARE) & inside
        if not hole.any():
            return []
        slit = int(round(SLIT_MM * g_))
        if slit:
            hole = ndimage.binary_opening(hole, iterations=slit)
        marks, n = ndimage.label(hole, structure=np.ones((3, 3), bool))
        if not n:
            return []
        areas = np.bincount(marks.ravel(), minlength=n + 1)
        closed = gap_map < 0.2
        out = []
        for j in np.argsort(-areas[1:], kind='stable') + 1:
            if areas[j] < area_mm2 * g_ * g_ or len(out) >= ISLANDS_BEHIND_VIEW:
                break
            stroke_t = self._stroke_t_along_island(marks == j, r, color, closed)
            if stroke_t is not None:
                out.append(stroke_t)
        return out

    def _stroke_t_along_island(self, island, r, color, closed):
        from scipy import ndimage
        g_ = self.g_
        yx = np.argwhere(island)
        p = yx[:, ::-1].astype(float) + 0.5 + np.array([r[0], r[1]])                 # cells of the canvas, (x, y)
        c_ = p.mean(0)
        # the paint — the one that lies around the island
        around = ndimage.binary_dilation(island, iterations=max(2, int(round(1.5 * g_)))) & ~island
        ring = around & closed
        if int(ring.sum()) < 4 or ring.sum() < V_KRASKE * around.sum():
            return None                                            # ground around: the edge of a spot, not an island in paint
        paint = _main_color(color[ring])
        # who worked here: the last of the intended passes whose track covers the island; no such one — the nearest
        own, dir_, better = None, None, None
        R = np.asarray(self.frames, float)
        field = 2.0 * g_
        about = np.nonzero((R[:, 0] - field <= c_[0]) & (c_[0] <= R[:, 2] + field) & (R[:, 1] - field <= c_[1]) & (c_[1] <= R[:, 3] + field))[0]
        for i in about[::-1]:
            h = self.strokes[i]
            d2 = np.hypot(*(h['P'] - c_).T)
            k = int(np.argmin(d2))
            measure_kind = float(d2[k]) - 0.5 * h['w']
            if better is None or measure_kind < better:
                a, b = h['P'][max(k - 2, 0)], h['P'][min(k + 2, len(h['P']) - 1)]
                own, dir_, better = h, b - a, measure_kind
            if measure_kind <= 0.0:
                break
        if own is None:
            return None
        n = float(np.hypot(*dir_))
        dir_ = dir_ / n if n > 1e-6 else np.array([1.0, 0.0])
        if len(p) >= 3:
            _, v = np.linalg.eigh(np.cov((p - c_).T))
            axis = v[:, 1]
        else:
            axis = dir_
        along = (p - c_) @ axis
        across = (p - c_) @ np.array([-axis[1], axis[0]])
        L, W = float(np.ptp(along)) + 1.0, float(np.ptp(across)) + 1.0
        if W > 0.7 * L:                                            # an island without a long axis — along the pass of the neighbouring stroke
            axis = dir_
            along = (p - c_) @ axis
            across = (p - c_) @ np.array([-axis[1], axis[0]])
            L, W = float(np.ptp(along)) + 1.0, float(np.ptp(across)) + 1.0
        elif float(axis @ dir_) < 0:
            axis = -axis
            along = -along
        supply = 0.3 * g_
        if L <= 0.9 * own['w']:
            # an island shorter than the width of the brush: the brush is set along it and goes across, short — one pass
            # of a touch (a pass along the island would drag the track by the whole length of the hair past its ends)
            pop = np.array([-axis[1], axis[0]])
            if float(pop @ dir_) < 0:
                pop = -pop
            middle = c_ + axis * 0.5 * (along.min() + along.max()) + np.array([-axis[1], axis[0]]) * 0.5 * (across.min() + across.max())
            half = max(0.5 * W + supply, 0.75 * g_)
            a, b = middle - pop * half, middle + pop * half
            share = 1.0
        else:
            a, b = c_ + axis * (along.min() - supply), c_ + axis * (along.max() + supply)
            share = W / own['w']
        # the brush — the one that worked here: it carries the paint of this place (somebody's brush would bring its own dirt)
        h = own
        return dict(a=a * self.k, b=b * self.k, paint=paint, brush=h['brush'], width=h['w'] * self.k, share=share,
                    layer=own['layer'], load=h['load'], stage=own['stage'], subject=own['subject'])

    def views(self, all_items):
        """The places of the phrases it is time to look at. `all_items=True` — the model looks at the canvas: the whole
        queue (and it empties). Otherwise — along the writing (`when`): the phrases the hand has not looked at yet; they
        stay in the queue — the small ones wait for the model."""
        if all_items:
            while self.queue:
                yield self.queue.pop(0)[:2]
        else:
            for z_ in self.queue:
                if z_[1] == 0 and self.stroke_count - z_[2] >= LAG // 2:
                    yield z_
        self.when = False


def _main_color(c):
    """The colours of the cells around an island (linear, (n, 3)) -> sRGB 0–255 of the paint there is more of around: an
    island at the seam of two paints takes one of them and not their middle."""
    from brush.paint import from_linear
    c = np.asarray(c, np.float64)
    for _ in range(3):                                             # while there are different paints around — take the one there is more of
        m = c.mean(0)
        if len(c) < 8:
            break
        _, v = np.linalg.eigh(np.cov((c - m).T))
        t = (c - m) @ v[:, 2]
        if float(t.std()) <= 0.025:
            break
        border = 0.5 * (float(t.min()) + float(t.max()))
        for _ in range(4):                                         # two heaps along the main axis of the colour
            below = t <= border
            if below.all() or not below.any():
                break
            border = 0.5 * (float(t[below].mean()) + float(t[~below].mean()))
        below = t <= border
        if below.all() or not below.any():
            break
        c = c[below] if below.sum() >= (~below).sum() else c[~below]
    m = c.mean(0)
    return tuple(int(round(v)) for v in np.clip(from_linear(m) * 255.0, 0, 255))
