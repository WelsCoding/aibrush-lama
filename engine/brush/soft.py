"""The soft brush (item 10, instrument 4, parts 4a and 4a-2): the edge of a pass fades out, the body — without bare slits.

A tuft of soft hair (squirrel, kolinsky) is not a ferrule of bristle: its tip is a dome, and towards the edge of the tuft the
hairs are shorter, rarer and carry less paint. From this comes the edge of the track too: the outermost hair touches the canvas
weaker than the middle (or does not reach it at all), lays a line narrower than its own place and a thinner film, and it has
little paint. Under a dense hand the tuft is pressed down, and almost the whole hair reaches the canvas — the border is narrow,
it is held only by the burden of the edge; under a light one the short hair barely touches — the border is wide. The entry and
the exit of the pressure go the same way: the brush touches first with the middle of the dome, the film gathers with the
pressure.

The body (part 4a-2). Soft hair is thin and frequent, the paint is held not by the hair with its own thread but by the tuft
between the hairs. Therefore: a clot of the stock lies on several neighbouring hairs, the burden and the density at the
neighbours are close (`supply`); the neighbouring tips share the drop (`share`); a crest poor in paint does not narrow into a
thread with a bare slit beside it but lays a thinner film on the same width (`mask`); the tuft does not part into strands with
slits (`tuft`). A hair of the border is not pressed stronger than its neighbour from within and goes sideways together with the
neighbour — it does not go as a separate thread through a slit. The numbers — `numbers._SOFT_BODY`.

Nothing is blurred and nothing is painted by the distance from the axis: the length of a hair, its pressure on the canvas and
its burden are counted; the track is laid by the same transfer of paint over the crests as at bristle
(`laying.put_stroke`). It is switched on by the field of the brush `border` (the share of the width from each side); 0 —
bristle, bit for bit as it was. The numbers — `numbers._SOFT`."""
import numpy as np

from .fast import clamp, between_steps

from .numbers import _CLEAN, _SOFT, _SOFT_BODY as _BODY, _SOFT_SEAM as _SEAM, _MYAGKAYA_SYROE as _SYROE, _SOFT_JOINT as _JOINT, _SOFT_STRAND as _STRAND
from .strands import _noise

_UNDER_TUFT = 0.01     # Z-1: thinner than this share of the film of a pass the wet paint under the tip of a wiped (Debt-f: and a nearly empty) brush is not paint: the colour is taken by the tuft (`_color_under_tuft`)
_PATH_MAX = 100.0    # K5: how many times the path of a hair may be longer than the step of the axis (a brush across the pass on the arc of a radius smaller than its half-width)


class Soft:
    """The edge of the tuft for one pass: `touch_map` (N, nr) — how far a hair of a crest reaches the canvas; `lays` (N, nr) — the
    share of the full film that it leaves at its pressure; `aside` (N, nr) — by how many px the outermost hair has gone
    sideways."""
    __slots__ = ('touch_map', 'lays', 'aside', 'depth', 'between3', 'case', 'deep', 'recoil')

    @staticmethod
    def for_(k_, with_, rng, p, ds, N, W, wet=None, recoil=None):
        """The edge of a soft brush or None — at bristle. The burden of the edges is taken away right here (`s.burden`). Its own
        stream of chance is started only at a soft brush: the passes of the former brushes are not shifted."""
        if getattr(k_, 'border', 0.0) <= 0.0 or k_.shape == 'palette_knife':
            return None
        rng = np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0])
        dome, shorter, degree, variety, tremor, transition, full_level, gamma, nosha_st, burden_half, divorce, edge, clamped = _SOFT
        m_ = Soft()
        m_.recoil = None if recoil is None else np.interp(np.arange(N) / max(N - 1, 1), recoil[:, 0], recoil[:, 1])[:, None]   # K5: (N, 1)
        nr = with_.nr
        from_edges = np.maximum(W / 2 - np.abs(with_.center), 0.0)
        t = clamp(1.0 - from_edges / max(k_.border * W, 1e-6), 0.0, 1.0)        # 0 — the body of the tuft, 1 — the very edge
        m_.depth = t
        # towards the edge a hair is shorter (a dome over the whole width, steeper at the edge) and stands at random: the closer to the edge, the rarer it reaches
        lacks = dome * with_.dist ** 2 + shorter * t ** degree + edge[0] * t ** edge[1] + (variety[0] + variety[1] * t) * _together(rng.standard_normal(nr))
        # a hair along the pass is now pressed, now lifted (at the edge — stronger): the rim lives, it does not go by a ruler
        # (the edge of the tuft swings whole — the hand does not hold the brush evenly: each side has its own pass; a hair — a little by itself too.
        # One noise per hair tore the border into islands a crest wide)
        flank = _noise(rng, N, 2, max(0.7 * W, 16.0) / ds)[:, (with_.center > 0).astype(np.intp)]
        wanders = (tremor[1] * t)[None, :] * flank + (tremor[0] + tremor[2] * t)[None, :] * _together(_noise(rng, N, nr, max(0.5 * W, 12.0) / ds))
        q = q_bottom = p[:, None] - lacks[None, :] - wanders                  # the pressure of the tip of a hair on the canvas
        if wet is not None:
            # 4b: the wet film under a hair (the border of the neighbouring pass of the same layer) — not a bare canvas: a tip that
            # barely fails to reach the canvas touches it, and the paint goes from it into the film — a border on a border folds, there is no hollow.
            # A hair lifted higher (the entry, the exit, the far edge of the tuft) does not touch it either
            q = q + _SEAM[0] * clamp(wet / _SEAM[1], 0.0, 1.0)
        # 4a-2: the tuft — a dome, a hair outwards is shorter and leans on the neighbour from within: the outermost hair is not pressed stronger than it —
        # it does not go as a separate thread through a bare slit but melts together with the edge (in the body of the tuft, where there is no border, — as it was)
        # 5a-2: `floor_pressure` — the same pressure without the addition of `_SEAM`: a hair reaches the wet film, and goes into the layer at its own pressure on the canvas
        for bok_g in (np.nonzero((with_.center > 0) & (t > 0))[0], np.nonzero((with_.center < 0) & (t > 0))[0][::-1]):
            if len(bok_g):
                inner_side = bok_g[0] - 1 if with_.center[bok_g[0]] > 0 else bok_g[0] + 1
                for a in ((q,) if q_bottom is q else (q, q_bottom)):
                    row = a[:, bok_g] if not 0 <= inner_side < nr else np.concatenate([a[:, inner_side:inner_side + 1], a[:, bok_g]], axis=1)
                    a[:, bok_g] = np.minimum.accumulate(row, axis=1)[:, -len(bok_g):]
        z = clamp(q / transition, 0.0, 1.0)
        m_.touch_map = z * z * (3.0 - 2.0 * z)
        m_.lays = clamp(q / full_level, 0.0, 1.0) ** gamma                     # a weakly pressed soft hair leaves a thinner film
        m_.deep = m_.lays if q_bottom is q else clamp(q_bottom / full_level, 0.0, 1.0) ** gamma   # 5a-2: how far the hair goes into the laid wet layer (`Exchange` of a wiped brush)
        # towards the edge of the tuft the hairs are rarer — and it carries less paint (it does not reach zero: an empty crest has nothing to count with)
        # 4a-2: and a loaded soft hair is evener than bristle: the paint is between the hairs, the burden and the stock of the neighbours are close
        with_.load_side, with_.supply = _along_neighbours(with_.load_side, _BODY[4]), np.exp(_along_neighbours(np.log(with_.supply), _BODY[0]))
        with_.load_side = with_.load_side * (burden_half + (1.0 - burden_half) * (1.0 - t ** nosha_st))
        # a rare outermost hair is not squeezed by its neighbours: sideways it is driven by a pixel (at a wide brush — more) — by the whole edge of the tuft and a little apart
        # 4b-3: only a weakly pressed hair goes apart. Under a dense hand the tuft is pressed down, the hair is pressed stronger than needed
        # for a full film, and is squeezed by its neighbours — by itself it does not go sideways: the tracks of the neighbouring hairs do not gather into a crest
        # and do not part with a hollow (there was a crest 1,1–2 of the body at 6–9 px from the rim), the edge is driven only by the whole side of the tuft
        m_.aside = divorce * float(clamp(W / 48.0, 0.5, 1.0)) ** 0.5 * float(clamp(W / 48.0, 1.0, 2.5)) ** _BODY[5] * t[None, :] * (0.7 * _noise(rng, N, 2, max(0.8 * W, 20.0) / ds)[:, (with_.center > 0).astype(np.intp)] + 0.5 * (1.0 - clamp((q - full_level) / clamped, 0.0, 1.0)) * _noise(rng, N, nr, max(1.2 * W, 30.0) / ds))
        # 4a-2: sideways a hair goes not one by one but smoothly by its place on the brush — between the neighbouring hairs the track is drawn out, the slit
        # under the outermost does not open: at the samples of the profile the drift — between the drifts of the two nearest crests
        k = clamp(np.searchsorted(with_.center, with_.u) - 1, 0, max(nr - 2, 0))
        m_.between3 = (k, clamp((with_.u - with_.center[k]) / np.maximum(with_.center[np.minimum(k + 1, nr - 1)] - with_.center[k], 1e-6), 0.0, 1.0))
        m_.case = rng                         # 4v-4: the same own stream — further only `Exchange` takes from it (passes without an exchange are not shifted)
        return m_

    def touch_fn(self, touch_map, supply):
        """The touch of the crests (N, nr) with the edge of the tuft. supply — the pressure of a crest above its threshold of touching, as the laying
        counts it (the touchdown, the lift onto the tip, the break-off): a hair that leaves the canvas at the exit of the pressure lays a thinner
        film too — the end of a pass melts, it does not end with a wedge with a hard edge."""
        leaves = clamp(supply / _SOFT[6], 0.0, 1.0) ** _SOFT[7]
        self.lays, self.deep = self.lays * leaves, self.deep * leaves
        return touch_map * self.touch_map


def wet_under(k_, layer, x, y, angle, center, ox, oy, tau):
    """The wet paint of the layer under the hairs of a soft brush before the pass (part 4b): (N, nr), in the thicknesses of the film `tau` (a coverage of 63 %
    None — at bristle and on a layer without wet. It is taken by the place of the hair on the axis of the brush, without the sideways drift and the lag."""
    if getattr(k_, 'border', 0.0) <= 0.0 or k_.shape == 'palette_knife':
        return None
    wet_amount = getattr(layer, '_wet', None)      # 2b: at a cut of a layer in a process the answer about the whole layer is given in advance (`cores.py`)
    if not (layer.wetness.any() if wet_amount is None else wet_amount):
        return None
    ix = np.floor(x[:, None] - np.sin(angle)[:, None] * center[None, :]).astype(np.intp) - ox
    iy = np.floor(y[:, None] + np.cos(angle)[:, None] * center[None, :]).astype(np.intp) - oy
    V_, SH_ = layer.thickness.shape
    inside = (ix >= 0) & (ix < SH_) & (iy >= 0) & (iy < V_)
    ix, iy = np.where(inside, ix, 0), np.where(inside, iy, 0)
    return np.where(inside, layer.thickness[iy, ix] * layer.wetness[iy, ix], 0.0) / tau


def with_axis(k_, frame, x, y):
    """2b: the frame of a pass (x0, y0, x1, y1) — the rectangle outside which the pass neither reads nor writes the canvas. At bristle it is the track of the
    strands with the margins; a soft brush reads the wet of the layer under its hairs on the axis of the pass before the track too (`wet_under`), and the track
    with the lag of the strands may lie aside from the axis — its frame covers the axis too."""
    if getattr(k_, 'border', 0.0) <= 0.0 or k_.shape == 'palette_knife':
        return frame
    r = 0.5 * float(k_.width)
    return (min(frame[0], int(np.floor(x.min() - r))), min(frame[1], int(np.floor(y.min() - r))),
            max(frame[2], int(np.floor(x.max() + r)) + 1), max(frame[3], int(np.floor(y.max() + r)) + 1))


def rubs(m_, threshold, pad, wet):
    """Part 4v, a soft brush over the wet: the threshold of pressure from which the tip reaches the laid wet paint. `threshold`
    — that of bristle, `pad` (nr,) — how far the pad of its own paint under the tip raises it, `wet` (nr,) — the wet paint under
    the crests in the thicknesses of a pass. Bristle is springy and rides on its pad: with a light hand a full brush lays a plate
    of its colour over the wet. Soft hair does not hold a pad: its paint is between the hairs, and it lies into the laid wet
    layer, paint into paint. Therefore over a wet layer its own paint does not raise the threshold at the soft brush but lowers
    it (`_SYROE[0]`): a full brush takes the laid paint and mixes it with its own in strands even under a light hand; the denser
    the hand, the more. A nearly empty one (a halo, a half-shadow: there is no pad) does not take off what it has laid. Over a
    thin wet film (the border of the neighbouring pass: a seam, 4b) there is nothing to lie into — there the threshold is the
    former one (`_SYROE[2:]`: from what thickness of the laid and by how much thickness the transition goes).
    At bristle (m — None) — as it was."""
    if m_ is None:
        return threshold
    return threshold - _SYROE[0] * pad * clamp((wet - _SYROE[2]) / _SYROE[3], 0.0, 1.0)


class Exchange:
    """Part 4v-2: a nearly empty soft brush in a thick wet layer (the joint of two wet fills). Its own paint is a thin film, there
    is no pad: the tuft goes in the laid layer, and the paint between the hairs is the one that lies. Per step the tip exchanges
    with the layer: so much laid paint goes into the drop, the same amount of the paint of the drop lies in its place — the volume
    of the layer and of the drop are the same, the colour changes. So the brush carries the paint of one fill into another, and
    does not lay a film of its own on top.
    How much is exchanged — the share `_JOINT[2]` of what lies under a crest, more with pressure; whether the tuft is in the layer
    — by the layer under the neighbouring hairs (`_JOINT[3]` times levelled: at the joint itself the fills are thinner, and the
    tuft is held by its neighbours), from the thickness `_JOINT[0]` of a pass, the transition `_JOINT[1]`: over a thin film (a
    halo, a seam 4b) there is no exchange. Nothing is blurred: the paint is carried by the drop of a crest, across the tuft it is
    spread by the exchange of the neighbouring tips (`share`)."""
    __slots__ = ('settled', 'empty_flag', 'thickness', 'mt', 'sinks', 'lays', 'picked', 'on_spot', 'wet', 'ks_canvas', 'carries', 'capacity', 'own_part', 'own_side', 'ushlo', 'apart')

    @staticmethod
    def for_(m_, lean, Nc, nr, mt, ic, wet_film, ks_canvas, step_k, W, clean=False):
        """Exchange or None — at bristle and at a loaded brush. `lean` — how many times the film of its own paint is thinner than
        the one from which the brush no longer takes foreign paint onto the tip (`merging.Ridge`); `ic` — the steps of the path
        under the steps of the transfer; `wet_film`, `ks_canvas` — the laid wet paint under the crests, the thickness and the
        colour.
        Part 4v-4: a hair has its own length and its own pressure along the pass (`_STRAND`), its neighbours do not level them:
        from them — what share of the stirred paint the hair carries with it (`carries`, the rest is kneaded in place) and how
        much paint it holds between itself and its neighbours (`capacity`, in the drops of the tip): a long hair carries what it
        has gathered further than a short one."""
        if m_ is None or lean <= 1.0:
            return None
        resp_ = Exchange()
        resp_.empty_flag, resp_.thickness, resp_.sinks, resp_.on_spot, resp_.mt = float(clamp(lean - 1.0, 0.0, 1.0)), np.zeros((Nc, nr)), np.zeros((Nc, nr)), np.zeros((Nc, nr)), mt
        resp_.picked, resp_.wet, resp_.ks_canvas = np.zeros(nr), wet_film, ks_canvas
        resp_.settled = None
        if clean: resp_.picked, resp_.settled = np.ones(nr), np.zeros(nr, bool)   # 5a: a wiped brush has no film of its own on the tip — between the hairs the laid paint at once
        _color_under_tuft(ks_canvas, wet_film, mt)   # Z-1; Debt-f: and at a nearly empty brush with paint — the empty place of a layer and a film in the thousandths of a pass do not give a colour to the drop
        resp_.lays = (m_.deep * (_CLEAN[6] * (1.0 - _CLEAN[4] * m_.depth ** _CLEAN[5]))[None, :] if clean else m_.lays)[ic]   # 4v-3: a barely touching hair exchanges weaker — by the same law by which it lays its own film; 5a-2: at a wiped brush — by the pressure of the hair on the canvas, without the addition of `_SEAM`
        share, r_dliny, r_hoda, wave, e0, r_emk = _STRAND[:6]
        length = m_.case.standard_normal(nr)
        resp_.carries = clamp(share + r_dliny * length[None, :] + r_hoda * _noise(m_.case, Nc, nr, wave * W / step_k), 0.0, 1.0)
        resp_.capacity = e0 * np.exp(r_emk * length)
        resp_.apart = 1.0
        if clean and len(_CLEAN) > 1:        # 5a-2: a wiped tuft holds the paint not evenly — in strands, and the paint of a strand hardly goes to the neighbouring one
            resp_.capacity, resp_.apart = e0 * np.exp(_CLEAN[1] * _along_neighbours(length, _CLEAN[2]) / 0.61 ** min(_CLEAN[2], 1)), _CLEAN[3]
        resp_.own_part, resp_.own_side, resp_.ushlo = np.ones(nr), np.ones(nr), np.zeros(nr)
        return resp_

    @staticmethod
    def feed(resp_, c, ks_s, coef_drop, path, own_paint):
        """The paint that at the step c comes onto the tip out of the pile; at the same time — how far the tuft goes in the laid
        layer (`sinks`, (nr,)). Part 4v-3: between the hairs of a flooded tuft the laid paint stands, its own from the stock
        spreads in it — a nearly empty brush does not serve its own paint onto the tip for the whole pass (there was a plate
        over the whole width of the brush).
        Part 4v-4: the pigment of the brush does not disappear. Its own paint reaches the tip in the share `own_part`: all of it
        while the tuft is not flooded, and ever less as the pass goes in the layer (over the length `_STRAND[6]` px, at a hair
        with a bigger capacity — longer); the rest of the volume of the serving — the laid paint, as in 4v-3. The stock is spent
        only on its own share (`consumption`): what has gone from the stock has lain in the track, the rest has stayed in the
        brush. Without an exchange — `ks_s`."""
        if resp_ is None:
            return ks_s
        under = _along_neighbours(resp_.wet[c], _JOINT[3])
        t_ = resp_.sinks[c] = resp_.empty_flag * clamp((under / resp_.mt - _JOINT[0]) / _JOINT[1], 0.0, 1.0)
        if resp_.settled is not None:                  # 5a: a wiped tuft that has settled into the wet for the first time is flooded with the paint that lies here (the volume of the layer is the same)
            # Z-1: it has settled — so the tuft goes in the layer (`sinks`), and this is not a hair that has touched a film thinner than the one
            # from which the exchange begins; and where under the tip itself the film is thinner than this, the hair is flooded with the paint that lies under the tuft at this hair —
            # by the volume (with the same weight of the neighbours by which the tuft sinks), and not the colour of one pixel under the tip. It was: a hair
            # entering the layer from an empty place 'settled' on the first pixel with paint of any thickness and took its colour for the whole
            # drop; at the edge of a layer a film in the thousandths of a pass carries a random colour (up to black — the colour of the empty place of
            # the layer), and a drop of grey went further into the thick light — grey tails along the pass. In the thick wet — bit for bit as it was
            new_cells = ~resp_.settled & (path * resp_.wet[c] > 0.0) & (t_ > 0.0)
            if new_cells.any():
                coef_drop[new_cells] = resp_.ks_canvas[c][new_cells]
                thin_factor = new_cells & (resp_.wet[c] < _JOINT[0] * resp_.mt)      # under the tip itself the film is thinner than the one with which the exchange goes
                if thin_factor.any():
                    coef_drop[thin_factor] = (_along_neighbours((resp_.ks_canvas[c] * resp_.wet[c][:, None]).T, _JOINT[3]).T / np.maximum(under, 1e-12)[:, None])[thin_factor]
                resp_.settled |= new_cells
            if not resp_.settled.all():                # U-1: on a hair that has not settled there is no paint — its 'colour' is the one under it, so that at no
                coef_drop[~resp_.settled] = resp_.ks_canvas[c][~resp_.settled]   # count (the readings between the steps, the neighbours) the paint of the load went into the track
        resp_.own_side = 1.0 - t_ * (1.0 - resp_.own_part)
        resp_.own_part = resp_.own_part * np.exp(-t_ * path / (_STRAND[6] * resp_.capacity))
        resp_.ushlo += own_paint * resp_.own_side
        return ks_s * resp_.own_side[:, None] + resp_.ks_canvas[c] * (1.0 - resp_.own_side)[:, None]

    @staticmethod
    def consumption(resp_):
        """The share of the serving that comes from the stock of its own paint (nr,) or 1 — without an exchange."""
        return 1.0 if resp_ is None else resp_.own_side

    @staticmethod
    def remember(resp_, k_, spots, coef_drop):
        """What has stayed on the tips — into the memory of the brush (`Brush._remember`). U-1: at a wiped brush — only the hairs that have settled
        into the wet: on the others there is no paint (the colour of the load up to `load=0` or the stub of a pass without colour); if none has
        settled — the memory of the brush is the same. Otherwise — as it was."""
        if resp_ is None or resp_.settled is None or resp_.settled.all():
            k_._remember(spots, coef_drop)
        elif resp_.settled.any():
            k_._remember(spots[resp_.settled], coef_drop[resp_.settled])

    @staticmethod
    def balance(resp_, k_, supply, charge0, charge, drop0, sh_g):
        """The balance of the paint of the brush after a pass with an exchange — into `k_._balance`, the volumes in the units of a layer
        (h · px²): gathered (the stock and the first drop), what has stayed in the stock, what has been served of its own onto the tip."""
        if resp_ is not None:
            k_._balance = dict(picked=float(((supply * charge0 + drop0) * sh_g).sum()), v_zapase=float((supply * charge * sh_g).sum()), served=float((resp_.ushlo * sh_g).sum()), drop0=float((drop0 * sh_g).sum()))

    def step(self, c, wet, pressure, path, drop, coef_drop, ks_canvas, full_brush, served):
        """The step of the transfer c; `served` — the volume that has come onto the tip at this step. The answer — for `share`: the paint of
        the drop after the exchange, the full drop, the tuft in the layer (nr,) 0–1.
        Part 4v-3: the paint of the drop that is gathered along the pass (`gathered`, the share of the drop) exchanges with the layer: at the
        beginning of the pass there is only its own film on the tip, of the laid paint between the hairs there is none yet — the brush lays
        its own thin film, as over dry ground, and begins to carry the laid as it is flooded by it. The share grows with the serving from
        the layer and with the exchange itself.
        Part 4v-4: through the tip goes the share `carries` of a hair, the rest it kneads in place; what is gathered is held not by one drop
        of the tip but by the paint between the hairs — `capacity` drops: a hair is flooded and forgets what it has gathered over its length
        of the pass."""
        sinks = self.sinks[c]
        kneads = _JOINT[2] * sinks * (0.4 + 0.6 * pressure) * wet * self.lays[c]      # so much of the laid the tip stirs under itself
        n_ = self.picked * self.carries[c]
        self.thickness[c], self.on_spot[c] = kneads * n_, kneads * (1.0 - n_)
        q, retains = self.thickness[c] * path, drop * self.capacity
        self.picked = clamp((self.picked * retains + served * sinks + q) / np.maximum(retains + served + q, 1e-12), 0.0, 1.0)
        q = q[:, None]
        return (coef_drop * retains[:, None] + ks_canvas * q) / np.maximum(retains[:, None] + q, 1e-12), full_brush, sinks * self.lays[c] * self.apart, None if self.settled is None else ~self.settled

    @staticmethod
    def ne_iz_nichego(resp_, wiped, not_removed, landed, V, V_r):
        """V4, 2a: paint does not arise. The exchange lays as much of the paint of the drop as the tip has replaced of the laid, and the tip
        carries what it has picked into the drop, while the laid under the pass is counted before the pass: a pass that goes over its own
        track (the spiral of a halo — a step of a coil 8 px at a brush of 48) asks for it from one place on every coil, and only what lies
        can be taken. What has not come off (`not_removed`, by the pixels, after its own layer and the layers below) has not lain in the
        track either: the film `V` and its relief `V_r` are reduced by this share of what has landed (`landed`). At a wiped brush the same is
        done by `reduced`. It was: one piece of the spiral of a halo over a wet layer of 0.2 added 16 thousand units of paint at a brush
        loaded to 900 — a hump 300–760 thick in the centre of a halo R 440, a grey disc under the light ('a target'). Where the request is
        taken off whole, the multiplier — exactly 1: bit for bit. Without an exchange (bristle, a loaded brush) — as it was."""
        if resp_ is None or wiped or not (not_removed > 0.0).any():
            return V, V_r
        k = clamp(1.0 - not_removed / np.maximum(landed, 1e-12), 0.0, 1.0)
        return V * k, V_r * k

    @staticmethod
    def v_sled(resp_, c_kapli, c_holsta, film, i0, i1, f0, f1, g_, ii, jj, weight):
        """The readings of a film `film` (d, colour, …) with an exchange: in place of a crest so much of the paint of the drop has lain as of the
        laid it has replaced there, and the laid paint that it has stirred in place (`c_holsta()` — its colour by the readings): its own film
        does not lie on top but spreads in it. The answer — the film and the volume taken off the laid layer, by the readings; without an
        exchange — 0."""
        if resp_ is None:
            return (*film, 0.0)
        d, c_ = film[:2]
        along_counts = lambda a: between_steps(a, i0, i1, f0, f1, g_, ii, jj)
        obm, mes = along_counts(resp_.thickness) * weight, along_counts(resp_.on_spot) * weight
        all_area = d + obm + mes
        return (all_area, (c_ * d[:, None] + c_kapli * obm[:, None] + c_holsta() * mes[:, None]) / np.maximum(all_area, 1e-12)[:, None], *film[2:], obm + mes)


def _color_under_tuft(ks_canvas, wet, mt):
    """Z-1: the colour of the laid paint under a hair of a wiped brush (Debt-f: and of a nearly empty brush with paint — the exchange is the
    same) where under the tip itself there is none or almost none (thinner than `_UNDER_TUFT` of the film of a pass) — the colour of the wet
    paint under the tuft at this hair, by volume (the neighbours — with the same weight by which the tuft sinks, `_JOINT[3]`); under the whole
    tuft it is empty — the mean colour of the wet paint under the pass. It is written in place, into `ks_canvas` (Nc, nr, coats). An empty place
    of a layer has no colour (in the array — black), a film in the thousandths of a pass has a random one; such a hair lays no volume, but its
    'colour' went into the track by the count between the neighbouring hairs and steps — a dark rim at the edge of the paint of a layer. Where
    there is paint under the tip — it is not touched: in a wet layer bit for bit as it was."""
    thin_factor = wet < _UNDER_TUFT * mt
    if not thin_factor.any() or thin_factor.all():
        return
    sh_ = np.nonzero(thin_factor.any(axis=1))[0]
    ob = ks_canvas[sh_] * wet[sh_][:, :, None]
    weight = _along_neighbours(wet[sh_], _JOINT[3])
    nearby = np.swapaxes(_along_neighbours(np.swapaxes(ob, 1, 2), _JOINT[3]), 1, 2)
    common = (ks_canvas * wet[:, :, None]).sum(axis=(0, 1)) / max(float(wet.sum()), 1e-30)
    exists = weight > 1e-9 * mt
    color = np.where(exists[:, :, None], nearby / np.where(exists, weight, 1.0)[:, :, None], common)
    ks_canvas[sh_] = np.where(thin_factor[sh_][:, :, None], color, ks_canvas[sh_])


def clean(k_, load):
    """Part 5a (blending): (the thickness of the film of a full pass, whether the brush is wiped). A load of 0 — the brush is wiped: there is
    no paint of its own either in the stock or on the tip, and between the hairs it holds as much as the film of a nearly empty brush
    `_CLEAN[0]` — that is only the capacity of the tuft. A wiped soft brush lays no film and takes none off the canvas: having settled into
    a wet layer, the tuft is flooded with the laid paint and further exchanges with the layer (`Exchange`) — there is as much paint on the
    canvas as before. Over dry ground and over a bare priming it does nothing."""
    H = k_.thickness_film(load)
    return (H, False) if H > 0.0 else (k_.thickness_film(_CLEAN[0]), True)


def stroke_t_hair(m_, wiped, profile, ii, jj):
    """G-3 (the pile of blending): a wiped soft hair in wet paint drags the laid paint behind itself along its own groove — what it has
    stirred (`Exchange.on_spot`) lies by the transverse profile of the grooves (`groove.profile_grooves`): thinner under the tip of the
    leading hair, a crest between the hairs. The volume of the section is the same (the profile is divided by its own mean over the width
    of the brush). Without this the laid paint lay evenly under the whole width of the tuft — the middle of the blending smooth, as if
    blurred. A brush with paint and bristle — 1: as it was."""
    if m_ is None or not wiped:
        return 1.0
    return (profile / np.maximum(profile.mean(axis=1, keepdims=True), 1e-9))[ii, jj]


def plough(m_, wiped, weight_hair):
    """G-3: the readings for the field 'the profile of the grooves under a hair' of a wiped soft brush — one field is added to the weights of
    the raster (the touch × the profile, `hair_track`); at the other brushes — nothing, the fields are the former ones."""
    return [weight_hair] if m_ is not None and wiped else []


def along_hair(m_, wiped, fields, touch):
    """G-3: what a wiped soft brush levels the laid paint under itself into (a multiplier to the smoothed relief, around 1).
    A soft hair strokes the large relief of bristle but itself goes in the wet paint in grooves: thinner under the tip of the leading hair,
    a crest between the hairs (`groove.profile_grooves`; the field — the last in `fields`, `plough`). Where the brush has not touched — 1.
    The volume of the levelling is held by `evener`. The other brushes — 1: they level to the smooth, as it was."""
    if m_ is None or not wiped:
        return 1.0
    return np.where(touch > 1e-6, fields[-1] / np.maximum(touch, 1e-6), 1.0)


def spot_lift(k_, wiped, center, ferrule):
    """Part 5a-2: the place of a crest on the brush from which its threshold of touching goes at the entry and the lift. At bristle the
    threshold goes more by the place of a strand (`ferrule`): a strand of the ferrule tears off at once. A wiped soft tuft does not hold
    the strands of the ferrule (`tuft`): it leaves the canvas as a dome, hair by hair by its own place — the track has no straight side
    along the border of a strand. A soft brush with paint (a load > 0) — as it was."""
    return center if wiped and getattr(k_, 'border', 0.0) > 0.0 and k_.shape != 'palette_knife' else ferrule


def even_const(wiped, evener, touches, wet_data=None, window=None):
    """Part 5a: by how much the brush has levelled the relief of the laid paint under itself. A wiped brush adds no paint: what is taken off
    the humps has lain in the hollows. Otherwise — as it was.
    Z-1: the brush moves only the wet paint that it touches (`wet` — its thickness under the pass before it, a field; `window` — the mean
    over the window of levelling). (1) The remainder of the volume is brought by the places where wet paint lies, and not over the whole track
    of the brush. It was: a pass begun in paint and gone beyond its edge spread the remainder as an even film over the whole track — and over
    the empty place of a layer hundreds of px from the paint: a film without colour (the colour of an empty place of a layer — black) with a
    coverage up to 2–3 % over the pass, a grey spot on the light lower layer. (2) Onto a bare place beside paint the brush drives paint in
    the measure of the share of the paint in the window that it touches: the paint it has passed without touching it does not pour onto the
    bare (it was: a film out of nothing and without colour along the rim of the spot). Where wet paint lies under the whole track — bit for
    bit as it was."""
    if not wiped:
        return evener
    if wet_data is not None:
        exists = wet_data > 0.0
        bare = ~exists & (evener > 0.0)
        if bare.any():
            evener = np.where(bare, evener * clamp(window(wet_data * (touches > 0.0)) / np.maximum(window(wet_data), 1e-12), 0.0, 1.0), evener)
        touches = touches * exists
    return evener - touches * (evener.sum() / max(float(touches.sum()), 1e-9))


def reduced(wiped, h_was, h_became, remove, ask, V, V_r, weight):
    """Part 5a: the laid layer after a take-off and the film of the pass. A wiped brush returns exactly as much as it has stirred: where
    there is less of the laid paint under it than the exchange has asked, it lays less; and the smoothing of the jets
    (`merging.Jets.even`) does not change the volume. Otherwise — as it was."""
    if not wiped:
        return h_became, V, V_r
    V = V * (remove / np.maximum(ask, 1e-12))
    return h_became - weight * ((float(h_became.sum()) - float(h_was.sum()) + float(remove.sum())) / max(float(weight.sum()), 1e-9)), V, V


def recoil_along(profile, k_=None):
    """K5, the field of the journal "load_along": the profile of the giving of paint along the pass [[share of the path 0–1, multiplier 0–1], …]
    -> an array (n, 2) or None. The shares strictly ascending. Only at a soft brush (`Brush.border` > 0): bristle does not lay a thinner film —
    its poor crest narrows into a thread. A bent profile and bristle — ValueError."""
    if profile is None:
        return None
    try:
        p_ = np.asarray(profile, dtype=np.float64)
    except (TypeError, ValueError):
        p_ = None
    if p_ is None or p_.ndim != 2 or p_.shape[1] != 2 or len(p_) < 1 or not np.isfinite(p_).all():
        raise ValueError('load_along: a list of pairs [share of the path, multiplier]')
    if (p_[:, 0] < 0).any() or (p_[:, 0] > 1).any() or (np.diff(p_[:, 0]) <= 0).any():
        raise ValueError('load_along: the shares of the path — in 0–1, strictly ascending')
    if (p_[:, 1] < 0).any() or (p_[:, 1] > 1).any():
        raise ValueError('load_along: a multiplier outside 0–1')
    if k_ is not None and (getattr(k_, 'border', 0.0) <= 0.0 or k_.shape == 'palette_knife'):
        raise ValueError('load_along: only at a soft brush (the border is above zero)')
    return p_


def _along_neighbours(a, raz):
    """A row over the crests (…, nr) levelled between the neighbouring hairs `raz` times (the edges — with themselves)."""
    for _ in range(raz):
        q = np.concatenate([a[..., :1], a, a[..., -1:]], axis=-1)
        a = 0.25 * q[..., :-2] + 0.5 * q[..., 1:-1] + 0.25 * q[..., 2:]
    return a


def _together(a):
    """Chance over the hairs (…, nr) — shared with the neighbours (4a-2): frequent soft hair does not go
    one by one but with its neighbour. The spread — the former one (one pass leaves 0.61 of the readings in place)."""
    return _along_neighbours(a, _BODY[2]) / 0.61 ** min(_BODY[2], 1) if _BODY[2] else a


# ---- the body of a soft brush (part 4a-2). Everything is called by `laying.put_stroke`; m None (bristle) — the answer is the one they gave.
def tuft(m_, sticky, leaving):
    """The strands of a soft brush (N, ns): thin frequent hair with paint is held as one tuft — to the axes of the strands under a light pressure it does
    not gather, and sideways it goes all at once, and not strand by strand: the slits between the strands do not open."""
    if m_ is None:
        return sticky, leaving
    return np.ones_like(sticky), np.broadcast_to(leaving.mean(axis=1, keepdims=True), leaving.shape)


def without_slits(m_, gap_map):
    """The gap between the strands (`merging.Gap`): at a soft brush there are no slits between the strands — there is nothing to open and to flow in."""
    if m_ is not None:
        gap_map.exists = False
    return gap_map


def supply(m_, uneven, density):
    """The uneven stock of the crests and the density of paint on them (Nc, nr, around 1) at a soft hair: the hair is frequent and thin, the paint is
    held not by every hair with its own thread but by the tuft between the hairs — a clot of the stock lies on several neighbours, and they empty
    together; the density at the neighbours is close."""
    if m_ is None:
        return uneven, density
    return 1.0 + _along_neighbours(uneven - 1.0, _BODY[0]), 1.0 + _along_neighbours(density - 1.0, _BODY[4])


def grooves(m_, bor):
    """The life of the grooves (`groove.grooves`) under a soft hair: a thin flexible hair does not scrape the film to the bottom and leaves no clot
    when it tears off — the groove and the drop are smaller than those of bristle by so many times (`_BODY[3]`). The place and the course of the grooves are the same."""
    if m_ is None or bor is None:
        return bor
    deeper, wider, drop, stuck = bor
    return deeper * _BODY[3], wider, drop * _BODY[3], stuck


def shares(m_, drop, coef_drop, full_brush, v_sloe=None, empty_mask=None):
    """The neighbouring hairs of a soft brush share the drop on the tips: the paint between them — one body, and the fullness of the tips
    (the drop to the full) over a step of the transfer is levelled by the share `_BODY[1]`. The volume and the colour are not lost: what has gone
    from a full hair has come to the neighbour with its paint. The answer — the drop (nr,) and its paint (nr, coats).
    U-1: `empty_mask` (nr,) — the hairs of a wiped brush that have not yet settled into the wet (`Exchange.settled`): there is no paint between them, and with a
    neighbour they exchange nothing — the colour with which the brush was loaded up to `load=0` does not go into the track. None — as it was."""
    if m_ is None or len(drop) < 2:
        return drop, coef_drop
    bridge = 1.0 if empty_mask is None or not empty_mask.any() else (~(empty_mask[1:] | empty_mask[:-1])).astype(np.float64)
    r = drop / np.maximum(full_brush, 1e-12)
    stream = 0.5 * _BODY[1] * (r[1:] - r[:-1]) * np.minimum(full_brush[1:], full_brush[:-1]) * bridge     # > 0 — from the right to the left
    ot_pr, ot_lev = np.maximum(stream, 0.0), np.maximum(-stream, 0.0)
    ask = np.zeros_like(drop)
    ask[1:] += ot_pr
    ask[:-1] += ot_lev
    gives = np.minimum(1.0, drop / np.maximum(ask, 1e-12))                           # a hair will not give more than its own drop
    ot_pr, ot_lev = ot_pr * gives[1:], ot_lev * gives[:-1]
    new_drop = drop.copy()
    new_drop[1:] -= ot_pr
    new_drop[:-1] -= ot_lev
    ks = coef_drop * new_drop[:, None]
    new_drop[:-1] += ot_pr
    ks[:-1] += coef_drop[1:] * ot_pr[:, None]
    new_drop[1:] += ot_lev
    ks[1:] += coef_drop[:-1] * ot_lev[:, None]
    ks = np.where((new_drop > 1e-12)[:, None], ks / np.maximum(new_drop, 1e-12)[:, None], coef_drop)
    # part 4v: the paint between soft hairs — one body and at an equal fullness: the neighbouring tips over a step of the transfer exchange
    # by the share `_SYROE[1]` of the smaller of the two drops. The volume of each is the same, the paint — is kneaded across the tuft (one paint — without change)
    exchange = _SYROE[1] * np.minimum(new_drop[1:], new_drop[:-1]) * bridge
    various = (ks[1:] - ks[:-1]) * exchange[:, None]
    ks2 = ks.copy()
    ks2[:-1] += various / np.maximum(new_drop[:-1], 1e-12)[:, None]
    ks2[1:] -= various / np.maximum(new_drop[1:], 1e-12)[:, None]
    if v_sloe is not None and v_sloe.any():
        # part 4v-2: in a thick wet layer the tuft is full of the laid paint, and across it spreads faster — `_JOINT[4]` times more
        # by the share `_JOINT[5]` per step (between the hairs, both of which are in the layer)
        exchange = _JOINT[5] * np.minimum(v_sloe[1:], v_sloe[:-1]) * np.minimum(new_drop[1:], new_drop[:-1]) * bridge
        for _ in range(_JOINT[4]):
            various = (ks2[1:] - ks2[:-1]) * exchange[:, None]
            ks2[:-1] += various / np.maximum(new_drop[:-1], 1e-12)[:, None]
            ks2[1:] -= various / np.maximum(new_drop[1:], 1e-12)[:, None]
    return new_drop, ks2


def mask(m_, touch_values, filled, x, bristle):
    """What the reading of a crest lays (N, nm). At bristle (`bristle` — the answer of its count) a crest poor in paint narrows into a thread under its
    hair, and between the threads — a bare slit a hair wide. Soft hairs stand close and close up: the width of the track of a crest is held by the
    touch (`touch_values`), and a poor crest lays a thinner film on the same width — the same volume as if narrowing (`filled`)."""
    if m_ is None:
        return bristle()
    width = clamp((touch_values * 1.2 - x[None, :]) * 10.0, 0.0, 1.0)
    if m_.recoil is not None:
        # K5, the field of the journal "load_along": the hand releases the brush along the pass — the hair touches the canvas on the same width, and the film
        # it gives thinner by so many times. The width of the track and the border are the same; it is the film that thins, and not the track that thins out
        width = width * m_.recoil
    return width * clamp((filled * 1.2 - 0.05) / np.maximum(np.minimum(touch_values * 1.2 - 0.05, 0.95), 1e-6), 0.0, 1.0)


def along_path(m_, X, Y, u, ds):
    """K5, with the field of the journal "load_along": the film lies on the path of a hair, and not on the step of the axis of the brush. A reading of the profile per step
    sweeps its own area on the canvas: on an arc the inner side of the brush goes shorter than the outer, near the centre of the turn the tip almost
    stands, the lagging oblique pile goes further; where a hair goes along the row of its neighbours, it does not sweep its own band.
    The answer (N, nm) — this area to the area on a straight pass (`width * ds`): the thickness of the film over the width of the track comes out the same as
    on the straight, and not thicker towards the centre of the arc (there were coils). The area — the step of the tip along the path to the distance to the path of a neighbour; the tips
    stand in their own tracks (`behind_brush`), and the different places of the tips of neighbouring strands do not enter it. Without the field — 1: the former
    journals bit for bit."""
    if m_ is None or m_.recoil is None or X.shape[0] < 2 or X.shape[1] < 2:
        return 1.0
    xi, yi, du = np.gradient(X, axis=0), np.gradient(Y, axis=0), np.gradient(u)[None, :]
    return clamp(np.abs(xi * np.gradient(Y, axis=1) - yi * np.gradient(X, axis=1)) / (du * ds), 0.0, _PATH_MAX)


def behind_brush(m_, bx, by, vd, qx, qy):
    """The places of the tips on the canvas (N, n): the roots of the hairs (bx, by) and the place of the tip along the pile `vd` (N, n), px (behind the root —
    less than zero, ahead — more), qx, qy (N,) — where the pile looks. Without the field "load_along" — as it was: the tip stands from the
    root in the direction of the pass of the axis of the brush. On the straight this is true; on an arc already at the half-width of the brush the roots on different sides of
    the centre of the turn go in different directions, and the tips 'along the pass of the axis' all come out from the centre — in the centre of the coils a pit
    of the radius `vd` (4–8 px): not one hair reaches it. K5, with the field: the pile lies in the track of its own hair — the tip
    stands on the path of its root, at |vd| px of this path behind it or ahead. On the straight — the same place as it was; on an arc
    the tip goes the same circle as the root, and at a hair in the centre of the turn it stands in place: the centre is closed. Beyond the beginning and the end of
    the path of the root — by the straight, as it was."""
    X, Y = bx + vd * qx[:, None], by + vd * qy[:, None]
    if m_ is None or m_.recoil is None or len(bx) < 2:
        return X, Y
    σ = np.concatenate([np.zeros((1, bx.shape[1])), np.cumsum(np.hypot(np.diff(bx, axis=0), np.diff(by, axis=0)), axis=0)])
    for j in range(bx.shape[1]):
        target = σ[:, j] + vd[:, j]
        behind = target - clamp(target, 0.0, σ[-1, j])                       # it has gone beyond the ends of the path of the root — this remainder goes by the straight
        edge = np.where(behind < 0.0, 0, len(bx) - 1)
        X[:, j] = np.interp(target, σ[:, j], bx[:, j]) + behind * qx[edge]
        Y[:, j] = np.interp(target, σ[:, j], by[:, j]) + behind * qy[edge]
    return X, Y


def release_val(m_, clot):
    """K5, "load_along": the clot and the drift of the stop (N, nm) come off the brush with the same giving as the film: a released brush
    (a multiplier of 0) leaves nothing. By the same the touch (N, nm) is multiplied: a released brush does not take off the laid wet paint,
    does not knead in and does not level. Without the field — as it was."""
    return clot if m_ is None or m_.recoil is None else clot * m_.recoil


def released_fn(m_, ic):
    """K5, "load_along": the giving at the steps of the transfer (Nc,) — by it are multiplied the serving from the stock onto the tip, the spending of the stock, the coming off
    of the drop and the take-off of the laid wet paint: a released brush (a multiplier of 0) does not spend the paint, does not pick it up, and further along the pass
    lays as a fresh one. Without the field — ones."""
    return np.ones(len(ic)) if m_ is None or m_.recoil is None else m_.recoil[ic, 0]


def spread_fn(m_, X, Y, ax, ay, ridge_center=None):
    """The places on the canvas (N, …) — with the drift of the outermost hairs of a soft brush sideways, along the wide axis; m None (bristle) — as they were."""
    if m_ is None:
        return X, Y
    if ridge_center is None:
        in_ = m_.aside
    else:
        k, w = m_.between3
        in_ = m_.aside[:, k] * (1.0 - w)[None, :] + m_.aside[:, np.minimum(k + 1, m_.aside.shape[1] - 1)] * w[None, :]
    return X + in_ * ax[:, None], Y + in_ * ay[:, None]
