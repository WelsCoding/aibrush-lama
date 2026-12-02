"""The growing together of neighbouring passes (version 3, item 6a): the gap between the strands opens and closes (by the
filling of the slit, the strands and the grooves in place); the wet paint that did not fit on the tips goes as a bank past
the rim of the track. The dragging of a wet strip along the pass — `Burden`: the picked-up paint lies on the tip outside
and goes off first (`_MERGE_PULLS`)."""
import numpy as np

from .fast import clamp, cover, along_counts, along_ridge, between_steps, along_hairs

from .paint import from_ks, to_ks, BANDS
from . import numbers as CH_
from .numbers import _TAPE_STEP
from .strands import _noise


def _bridges(rng, N, m, ds, slit, bridge):
    """(N, m), 0–1: along the pass the slit lives `slit` px (from and to), then the paint pulls it over for `bridge` px —
    and again. Every column has its own count; the edges of a bridge are smooth (a couple of px)."""
    r = np.zeros((N, m))
    s = np.arange(N) * ds
    for j in range(m):
        x = -rng.uniform(0.0, slit[1])
        while x < s[-1]:
            x += rng.uniform(*slit)
            d_ = rng.uniform(*bridge)
            r[:, j] = np.maximum(r[:, j], clamp(np.minimum(s - x, x + d_ - s) / 2.0 + 0.5, 0.0, 1.0))
            x += d_
    return r


class Gap:
    """The gap between the strands opens and closes — by paint and not by the place of a strand: the strands and the
    grooves stand where they stood. The thin wet paint of two neighbouring strands now closes over the slit with a film
    (the slit has filled: the paint is taken from the end ridges of these strands, the colour — theirs too), now is pulled
    each to its own strand, and the edges at the slit lay thinner (the slit is open) — the slit lives from a half to one
    and a half widths of the brush, then a bridge pulls it over. The same at the side of the brush: the end strand that has
    moved inwards is returned by the paint to the line of the brush, no further. A thick paint holds the strands in a
    clamp: it has none of this."""

    both_edges = False   # K8b: the film of the slit — not thicker than the poorer of the two strands lays (at a brush the hand opens)

    def __init__(self, rng, with_, sticky, leaving, thick, N, ds, W):
        slit, bridge, opening, threshold, self.share, self.overlap = CH_._MERGE_GAP
        self.exists = with_.ns >= 2 and thick < 1.0 and (self.share > 0.0 or opening > 0.0)
        if not self.exists:
            return
        ns = with_.ns
        self.lev = np.array([(with_.center - with_.halfwidth)[with_.strand == j].min() for j in range(ns)])
        self.is_right = np.array([(with_.center + with_.halfwidth)[with_.strand == j].max() for j in range(ns)])
        self.kr_l = np.array([np.nonzero(with_.strand == j)[0].min() for j in range(ns)])      # the end ridges of a strand
        self.kr_p = np.array([np.nonzero(with_.strand == j)[0].max() for j in range(ns)])
        axis = with_.axis_strands
        # by how much the side of the brush has gone inwards from its line, px (left, right)
        self.moved_away = np.stack([clamp((axis[0] + (self.lev[0] - axis[0]) * sticky[:, 0] + leaving[:, 0]) - self.lev[0], 0.0, None),
                                clamp(self.is_right[-1] - (axis[-1] + (self.is_right[-1] - axis[-1]) * sticky[:, -1] + leaving[:, -1]), 0.0, None)], axis=1)
        # the width of the film, px: the slit between the strands (as they stood) and the overlap on both edges; at the side — from the edge to the line of the brush
        gap = clamp((axis[None, 1:] + (self.lev[1:] - axis[1:])[None, :] * sticky[:, 1:] + leaving[:, 1:])
                        - (axis[None, :-1] + (self.is_right[:-1] - axis[:-1])[None, :] * sticky[:, :-1] + leaving[:, :-1]), 0.0, None)
        self.width = np.concatenate([gap + 2.0 * self.overlap, self.moved_away + self.overlap], axis=1)
        thin_factor = 1.0 - thick
        # ns − 1 slits and two sides of the brush. It pulls over the slit that is there: to closed strands and to a side that has come onto the line there is nothing
        is_slit = np.concatenate([clamp(gap / 0.4, 0.0, 1.0), clamp(self.moved_away / 0.3, 0.0, 1.0)], axis=1)
        self.numb = _bridges(rng, N, ns + 1, ds, (slit[0] * W, slit[1] * W), (max(bridge[0] * W, 3.0), max(bridge[1] * W, 5.0))) * is_slit * thin_factor
        # between the bridges the edges of the strands are pulled again and again each to its own strand — the slit is wider
        self.seam_open = clamp((-_noise(rng, N, ns + 1, max(0.4 * W, 6.0) / ds) - threshold) / 0.6, 0.0, 1.0) * (1.0 - self.numb) * thin_factor
        opening = max(opening, 1e-6)
        # the edges at an open slit lay thinner: over `opening` px from the border of the strand
        pr_m = with_.strand[with_.ridge_center]
        u_p = clamp(1.0 - (self.is_right[pr_m] - with_.u) / opening, 0.0, 1.0)
        u_l = clamp(1.0 - (with_.u - self.lev[pr_m]) / opening, 0.0, 1.0)
        shch_p = np.where(pr_m < ns - 1, pr_m, ns)                    # the number of the slit to the right of a sample (at the last strand — the right side)
        shch_l = np.where(pr_m > 0, pr_m - 1, ns - 1)                 # to the left (at the first — the left side)
        self.thinner = clamp(1.0 - self.seam_open[:, shch_p] * u_p[None, :] - self.seam_open[:, shch_l] * u_l[None, :], 0.0, 1.0)

    def open_seam(self, D, with_, wid, tau_ds, touched_flag=None):
        """The samples of the track D (N, nm): at an open slit thinner; at a filled one the end ridges give paint to the
        film. K6, "ridges": `touched_flag` (N, nm) — how much the top of the lying ridge caught the sample of the profile
        (`grain.Tears.filled`). The top takes the paint off the hair as a piece, and the piece is wider than the slit
        between the strands: where the top caught the edges of both neighbouring strands, the slit under it is closed by the
        paint of these edges, of the same thickness — the piece on the ridge is not cut across by the slit of the brush."""
        if not self.exists:
            return D
        piece = None
        if touched_flag is not None:
            left_side, right_side = np.searchsorted(with_.ridge_center, self.kr_p[:-1], side='right') - 1, np.searchsorted(with_.ridge_center, self.kr_l[1:])
            piece = np.concatenate([np.minimum(touched_flag[:, left_side], touched_flag[:, right_side]), np.zeros((len(touched_flag), 2))], axis=1)
            self.numb = np.maximum(self.numb, piece)
        D = D * self.thinner
        g_ = with_.ridge_center
        n = np.maximum(np.bincount(g_, minlength=with_.nr), 1)
        total = (np.add.reduceat(D, np.searchsorted(g_, np.arange(with_.nr)), axis=1) if np.all(np.diff(g_) >= 0) and len(np.unique(g_)) == with_.nr
                 else np.stack([D[:, g_ == q].sum(axis=1) for q in range(with_.nr)], axis=1))   # (N, nr)
        a = np.concatenate([self.kr_p[:-1], [self.kr_l[0], self.kr_p[-1]]])               # the ridges on the sides of a slit; at the side — one
        b = np.concatenate([self.kr_l[1:], [self.kr_l[0], self.kr_p[-1]]])
        # the film per px of the width of a slit: thin, it hardly covers (`self.share` of the thicknesses of a full cover) — and not thicker than the neighbours lay
        # (per sample — the mean of the two end ridges): dry strands will not pull the slit over, the groove at the bottom of the slit stays
        neighbours = np.minimum(total[:, a] / n[a], total[:, b] / n[b]) if self.both_edges else 0.5 * (total[:, a] / n[a] + total[:, b] / n[b])
        # (K8b, `both_edges`: the edges of both strands pull the slit over; a strand the pressure has not yet brought to the canvas gives no edge, and
        # the film does not go from its neighbour to it — otherwise a pale patch stood at an unpressed edge)
        self.on_px = self.numb * np.minimum(self.share * tau_ds, neighbours / wid)
        if piece is not None:
            self.on_px = np.maximum(self.on_px, piece * 0.5 * (total[:, a] / n[a] + total[:, b] / n[b]) / wid)
        self.a, self.b = a, b
        # what went as a film the end ridges did not report (in equal parts from the two sides of a slit; at the side — one ridge)
        taken_count = 0.5 * self.on_px * self.width
        share = np.zeros_like(total)
        np.add.at(share, (slice(None), a), taken_count / np.maximum(total[:, a], 1e-12))
        np.add.at(share, (slice(None), b), taken_count / np.maximum(total[:, b], 1e-12))
        return D * (1.0 - clamp(share, 0.0, 0.6))[:, g_]

    def v_rastr(self, xs, ys, weights, with_, D, on_canvas, lag, fin, cveta, i0, ax, ay, width_share, bx0, by0, width_share0=None, along=None, askew=None):
        """To add the samples of the film into the filled slits; as much as lay down as a film, so much the end ridges did
        not report. A slit — between the tracks of two strands, across their pass. The tips of the strands lag behind the
        brush each by its own (`along(lag, fin)`, px along the hair), and at a brush whose axis is not across the hair
        (turned by the hand, K1; an arc) the difference of the lags lies on the axis of the brush by the part `askew` (N,)
        — the cosine of the angle between the axis and the hair. This is not the width of the slit: the film would go along
        the axis of the brush by the whole difference of the lags — as an even patch across the strands in the tail of the
        exit, where the strands lag apart. It is subtracted from the distance along the axis; the film goes from the edge
        of a strand along the axis of the brush to the track of the neighbouring one."""
        if not self.exists:
            return xs, ys, weights
        ns = with_.ns
        # the borders of the strands on the canvas: the right edge of the strand j and the left edge of the strand j+1; at the sides — the edge of the brush
        u = np.concatenate([self.is_right[:-1], self.lev[1:], [self.lev[0], self.is_right[-1]]])
        pr = np.concatenate([np.arange(ns - 1), np.arange(1, ns), [0, ns - 1]])
        gr = np.concatenate([self.kr_p[:-1], self.kr_l[1:], [self.kr_l[0], self.kr_p[-1]]])
        X, Y = on_canvas(u, pr, lag[gr], fin[gr])
        m = ns - 1
        apart = None if along is None or m < 1 else (lambda vd: (vd[:, m:2 * m] - vd[:, :m]) * askew[:, None])(along(lag[gr], fin[gr]))   # (N, m): the share of the difference of the lags of the edges of a slit on the axis of the brush
        Xa, Ya, Xb, Yb = X[:, :m], Y[:, :m], X[:, m:2 * m], Y[:, m:2 * m]
        # item 18v: the number of samples of the film in a slit is counted by the pass as it would be without the flat tail (`width_share0`): otherwise the tail
        # would change it for the whole pass, and the film of the bridges in the body would lie 1e-4 otherwise
        X0, Y0 = (X, Y) if width_share0 is None else on_canvas(u, pr, lag[gr], fin[gr], was=True)
        step = 0.5
        add = ([], [], [], [])
        for q in range(ns + 1):
            if q < m:
                x0, y0 = Xa[:, q], Ya[:, q]
                gap = clamp((Xb[:, q] - x0) * ax + (Yb[:, q] - y0) * ay - (0.0 if apart is None else apart[:, q]), 0.0, None)
                from2, until = -self.overlap * np.ones(len(gap)), gap + self.overlap
            else:
                # the side of the brush: from the moved-away edge to the line of the brush, inwards — by the same overlap
                sign = -1.0 if q == m else 1.0
                x0, y0 = X[:, 2 * m + (q - m)], Y[:, 2 * m + (q - m)]
                outside = self.moved_away[:, q - m] * width_share
                from2, until = (-outside, self.overlap * np.ones(len(outside))) if sign < 0 else (-self.overlap * np.ones(len(outside)), outside)
            ii = np.nonzero(self.on_px[:, q] > 0.0)[0]
            if len(ii) == 0:
                continue
            wider = (until - from2) if width_share0 is None else ((clamp((X0[:, m + q] - X0[:, q]) * ax + (Y0[:, m + q] - Y0[:, q]) * ay - (0.0 if apart is None else apart[:, q]), 0.0, None) + 2.0 * self.overlap) if q < m else self.moved_away[:, q - m] * width_share0 + self.overlap)
            k = int(np.ceil(float(wider[ii].max()) / step)) + 1
            t = (np.arange(k) + 0.5) / k
            pos = from2[ii, None] + (until - from2)[ii, None] * t[None, :]                            # px across from the edge of the strand
            d = np.broadcast_to((self.on_px[ii, q] * (until - from2)[ii] / k)[:, None], pos.shape)
            c_ = 0.5 * (cveta[i0[ii], self.a[q]] + cveta[i0[ii], self.b[q]])
            add[0].append((x0[ii, None] + pos * ax[ii, None] - bx0).ravel())
            add[1].append((y0[ii, None] + pos * ay[ii, None] - by0).ravel())
            add[2].append(d.ravel())
            add[3].append(np.repeat(c_, k, axis=0))
        if not add[0]:
            return xs, ys, weights
        d, c_ = np.concatenate(add[2]), np.concatenate(add[3])
        owns = [d, d * c_[:, 0], d * c_[:, 1], d * c_[:, 2]]
        weights = [np.concatenate([w, owns[i] if i < 4 else np.zeros(len(d))]) for i, w in enumerate(weights)]
        return np.concatenate([xs, np.concatenate(add[0])]), np.concatenate([ys, np.concatenate(add[1])]), weights


class Jets:
    """The jets of the lying paint in the body of a pass over the wet (6a-1). A ridge lays its own paint; a hair that goes
    with its tip in the lying wet paint leaves none of its own under itself: in its groove the colour of the lying paint
    stays — as a jet along the hair. Which hair goes in the lying paint and which over the cushion of its own paint — from
    its stiffness (for the whole pass) and wanders slowly along the pass; in the air (a skip) a hair scrapes nothing. What
    the tip picked up (`Burden`) goes off into the same jet and does not paint the ridge. Only at a thin paint: a pasty one
    covers with its body."""

    def __init__(self, rng, with_, bor, N, ds, W, thick):
        threshold, transition, hard, slow, length, wider = CH_._MERGE_JET[:6]
        self.exists = with_.led is not None and bor is not None and thick < 1.0 and with_.nr >= 3
        if not self.exists:
            return
        nv = with_.nr - 1
        z = (clamp(with_.presses, 0.75, 1.25) - 1.0) / 0.25
        force = clamp((hard * z[None, :] + slow * _noise(rng, N, nv, length * W / ds) - threshold) / transition + 0.5, 0.0, 1.0)
        force = force * force * (3.0 - 2.0 * force) * clamp(bor[0] / 0.3, 0.0, 1.0)      # in the air the depth of the groove is 0
        force[:, 0] = force[:, -1] = 0.0                            # the rim of the track is led by the side and the edge, not by a jet
        t = clamp(with_.d_led[None, :] / (with_.halfb[None, :] * bor[1] * wider)[:, with_.led], 0.0, 1.0)
        self.L = force[:, with_.led] * (1.0 - t * t * (3.0 - 2.0 * t)) * (1.0 - thick)        # (N, nm): 1 — a jet, 0 — a ridge
        n = np.maximum(np.bincount(with_.ridge_center, minlength=with_.nr), 1)
        self.share = np.stack([np.bincount(with_.ridge_center, weights=r, minlength=with_.nr) for r in self.L]) / n[None, :]   # (N, nr)
        self.equal = max(thick, CH_._MERGE_JET[8])                                        # this share of the former law (the burden paints the ridge) stays

    @staticmethod
    def rim(thick):
        """By how many times smaller the 'rim on wet paint' is: at a thin paint it went for the whole brush, and the ridges
        gave none of their own."""
        return thick + (1.0 - thick) * CH_._MERGE_JET[6] if CH_._MERGE_JET_ON else 1.0

    @staticmethod
    def for_(rng, with_, bor, N, ds, W, thick, ridge, ic):
        """The jets of a pass or None: switched off, over the dry, a palette knife, a pasty paint."""
        if not CH_._MERGE_JET_ON or ridge is None or ridge.burden is None:
            return None
        jets = Jets(np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0]), with_, bor, N, ds, W, thick)
        if not jets.exists:
            return None
        jets.steps(ic, with_.nr)
        return jets

    def holds(self, c, takes, burden, lays):
        """How much lying paint a ridge takes off the canvas per step. In a jet the lying paint stays in place, between the
        jets the tip takes it as it took it: how much it takes is decided by the place on the tip (`Ridge.flow`) and not by
        the jets. The jets decide where the taken paint goes: as a burden — not more than will go off into the jets of the
        ridge in the term of the burden (`lays` — what the ridge lays per step; `self.spot`), the rest is mixed into the
        drop (a dirty brush), does not stay on the canvas and does not go past the rim."""
        self.spot = np.maximum(burden.step_count * self.dolya_k[c] * lays - burden.volume, 0.0)
        return takes * (1.0 - self.dolya_k[c])

    def v_plenku(self, d, c_, i0, i1, f0, f1, g_, ii, jj, edge):
        """The samples of the film: in a jet under a hair there is no own paint — there is the lying one (in place) or the
        picked-up one (as a burden)."""
        no_own, burden_fn = self.on_path(i0, i1, f0, f1, g_)
        d_n = d * along_counts(burden_fn, ii, jj)
        self.exchange = d_n                                          # as much burden as lay into the jet, so much lying paint the hair took off there
        d = d * (1.0 - along_counts(no_own, ii, jj))
        # the colour of the burden between two steps of the transfer — with the weight of how much of it went off at every step: at a step without a burden there is no colour
        # (its K-S are zeros, and that is white), and without the weight it mixed white into the start and the end of every jet of the burden (Dv103, D1)
        c_n, v0, v1 = from_ks(self.ks), along_hairs(self.burden_fn[i0] * f0, g_, ii, jj)[:, None], along_hairs(self.burden_fn[i1] * f1, g_, ii, jj)[:, None]
        c_n = (along_ridge(c_n, i0, g_, ii, jj) * v0 + along_ridge(c_n, i1, g_, ii, jj) * v1) / np.maximum(v0 + v1, 1e-300)
        d = d if edge is None else d * edge.lays(i0, i1, f0, f1, g_, ii, jj)
        krai_v = [] if edge is None else [d * edge.share(i0, i1, f0, f1, g_, ii, jj)]
        return d + d_n, (c_ * d[:, None] + c_n * d_n[:, None]) / np.maximum(d + d_n, 1e-12)[:, None], edge, krai_v

    def removed(self, removed, i0, i1, f0, f1, g_, ii, jj, edge):
        """The taking off by the samples: in a jet the lying paint is not taken, between the jets — the same as at all; at
        the side — by the burden of the hair (`Edge.s_tela`); in a jet the burden lies instead of the lying paint
        (`exchange`)."""
        removed = removed / np.maximum(1.0 - between_steps(self.dolya_k, i0, i1, f0, f1, g_, ii, jj), 0.05) * (1.0 - along_counts(self.L, ii, jj))
        return (removed if edge is None else edge.s_tela(removed, ii, jj)) + self.exchange

    @staticmethod
    def level(h, touches, blur):
        """The lying wet paint under the brush after the taking off: a hair in a jet goes in it and smooths it — the jet
        stays a colour and not a ridge of thickness (the brush took off between the jets, in a jet it did not). The volume
        is the same."""
        return h + (blur(h, 2) - h) * touches

    @staticmethod
    def under_brush(touches):
        """A slit between the strands narrower than 2 px lies under the brush: the hairs go on both its sides and move the
        wet paint in it just as under themselves. Without this, over the wet, an untouched wall of lying paint of 1 px stood
        in the slit (on the sides a quarter of the film was taken off) and, at an angle to the raster, broke into a dotted
        line along the ridge (6a-2, the engine 24). It does not go outwards, past the rim of the track: first the maximum
        over 3×3, then the minimum."""
        def window(a, f, edge):
            p = cover(a, 1, edge)
            r = p[1:-1, 1:-1]
            for dy in range(3):
                for dx in range(3):
                    r = f(r, p[dy:dy + a.shape[0], dx:dx + a.shape[1]])
            return r
        return np.maximum(touches, window(window(touches, np.maximum, 0.0), np.minimum, 0.0))

    def steps(self, ic, nr):
        self.dolya_k = self.share[ic]
        self.v_syrom = np.zeros((len(ic), nr))                    # the jet is open: the hair is in the lying wet paint or carries it
        self.burden_fn = np.zeros((len(ic), nr))                      # this share of the jet is filled with the picked-up paint
        self.ks = np.zeros((len(ic), nr, 2 * BANDS))

    def on_path(self, i0, i1, f0, f1, g_):
        """(N, nm): the share of its own paint that the hair did not leave; the share of the film that lay into the jet as
        picked-up paint."""
        a = (self.v_syrom[i0] * f0 + self.v_syrom[i1] * f1)[:, g_]
        g = (self.burden_fn[i0] * f0 + self.burden_fn[i1] * f1)[:, g_]
        return self.L * a, self.L * g


class Edge:
    """The edges of a pass over the wet (6a-2): the entry, the side and the lift without the little board. A tip that has
    sat down into wet paint carries it on itself for the first shares of the width of the brush: what it lays changes places
    with the lying paint (the film in this place is the lying paint, its own stayed on the tip), its own tone is gathered
    along the pass — at every ridge over its own length. The end hairs carry little paint and are pressed weaker: they go
    in the lying paint and move it, and lay none of their own over it. A ridge that the hand lifts goes into the lying paint
    from the pressure it has left above the threshold of the touch — at every ridge from its own. The volume of the layer
    is the same: as much film as is replaced by the lying paint, so much lying paint is taken off this place (`laying.py`,
    'the edges over the wet'). Only with the jets; over the ground and over the dry the edges are the former ones; a pasty
    paint at the lift and at the side covers with its body."""

    def __init__(self, rng, with_, N, Nc, ds, W, thick, step_k, kas_k, wet_films, share_pressure, reserve, ic):
        """`kas_k` (Nc, nr) — the touch of the ridges by the steps of the transfer (the step `step_k` px); `wet_films` —
        the lying wet paint under a ridge in the thicknesses of the film of a pass; `share_pressure` (N,) and `reserve`
        (N, nr) — the pressure of the hand and the reserve of the pressure of a ridge above the threshold of the touch by
        the steps of the path; `ic` — the steps of the path at which the transfer is counted."""
        entry, flank, kon, stroke_t = CH_._MERGE_EDGE[:4]
        along_canvas = step_k * np.cumsum(kas_k, axis=0)             # how much a ridge has gone touching the canvas, px
        wet_amount = clamp(wet_films / 0.06, 0.0, 1.0)              # 1 — under the ridge there is wet paint
        # the reserve of the pressure of a ridge at the last lift of the hand against what it was in the body: 1 — before the lift, 0 — the ridge has gone
        lift = np.arange(N) > N - 1 - int(np.argmax((share_pressure >= 0.97)[::-1]))
        supply = np.where(lift[:, None], reserve / np.maximum(reserve.max(axis=0), 1e-6), 1.0)[ic]
        nr = with_.nr
        thin_factor = 1.0 - thick
        # the entry: a ridge gathers its own tone over 0.35–0.85 of the width of the brush from its first touch; a short jab —
        # not longer than a third of its pass over the canvas: otherwise it stays wholly in the lying paint and brings none of its own tone
        L = np.minimum(W * rng.uniform(*entry, nr), stroke_t * along_canvas[-1])
        g = clamp(1.0 - along_canvas / np.maximum(L, 1e-6)[None, :], 0.0, 1.0)
        # the lift: the hand is raised, the pressure of the ridge falls towards the threshold of the touch — the tip no longer presses its paint into the canvas,
        # but goes into the lying paint; from what share of its reserve of pressure (`reserve`: 1 — before the lift, 0 — the ridge has gone) —
        # every ridge has its own: the ends at odds and not as a line
        g2 = clamp(1.0 - supply / rng.uniform(*kon, nr)[None, :], 0.0, 1.0)
        g2 = g2 * g2 * (3.0 - 2.0 * g2) * (along_canvas > 0.0) * float(clamp(2.0 * thin_factor, 0.0, 1.0))
        self.ridge_center = 1.0 - (1.0 - g * thin_factor) * (1.0 - g2)                              # (Nc, nr); the wetness — in `share`
        # the lift, the relief (the engine 24): in the body the ridge presses through the cushion of its own paint, takes off the lying paint and lays its own;
        # at the lift of the hand it stops pressing through (`rub` falls) — and lays its own by as much less: a weakly pressed
        # tip leaves none of its own on wet paint. Without this, over the last 10 px a ridge no longer took the lying paint off but laid its own
        # as a full film over it: a swell of +0.4 of the film breaking off after the groove of the body — a hook and a dark spot of light.
        # A ridge that lay on top in the body too (there was no rubbing in) lays as it laid
        self.lift = (supply < 1.0) * float(clamp(2.0 * thin_factor, 0.0, 1.0))
        # the entry, the relief (the engine 24): a tip that has sat down into wet paint already carries it on itself and takes no more — it begins to take the
        # lying paint off as it gathers its own tone (the same length at a ridge). Without this the groove of the body
        # began with a step at the line of the first touch: a dark line of light across the entry
        self.takes = 1.0 - g * thin_factor * wet_amount
        # the side: the end hairs carry up to a fifth of the paint (the same law as at the drop: `laying.py`, 'full') and
        # lay their own only while pressed; the threshold of the burden below which a hair goes into the lying paint wanders along the pass
        m_ = float(clamp(W / 40.0, 0.6, 1.0))
        self.threshold = 0.2 + m_ * (flank[0] - 0.2 + (flank[1] - flank[0]) * clamp(0.5 + 0.6 * _noise(rng, N, 2, max(0.5 * W, 8.0) / ds), 0.0, 1.0))   # (N, 2)
        # item 13 (the tail of 11zh): at a brush narrower than 16 px the side is smaller together with the width (as the rim over the wet, `laying._narrow`): otherwise a brush
        # of 6 px — all 'side' — laid a thread of 2 px with three ridges, and with two ridges (without the jets and the edges) a bar, by the seed
        self.carries = CH_.carry_at_edge((with_.half_width - np.abs(with_.u)) / min(W / CH_._SHARP[0], 1.0))    # (nm,)
        self.st = (with_.u > 0).astype(np.intp)
        self.wet_amount = wet_amount
        self.thin_factor = thin_factor

    @staticmethod
    def for_(is_paint, rng, *but_):
        """The edges of a pass or None: over bare ground (without the jets and over the dry it does not come here)."""
        if not is_paint:
            return None
        return Edge(np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0]), *but_)

    @staticmethod
    def on_spot(ask, V, h, loosely, c_nov, C):
        """By pixels: this much of its own film is replaced by the lying paint of this place (not more than there is wet of
        it there); the same amount of the lying paint is taken off — the volume of the layer is the same. The answer — the
        colour of the film and the thickness of the lying paint."""
        changes = np.minimum(np.minimum(ask, V), np.maximum(h, 0.0) * loosely * 0.9)
        m = changes > 1e-7
        if m.any():
            g = (changes[m] / np.maximum(V[m], 1e-9))[:, None]
            c_nov[m] = from_ks(to_ks(c_nov[m]) * (1.0 - g) + to_ks(C[m]) * g)
            h = h - changes
        return c_nov, h

    def s_tela(self, removed, ii, jj):
        """The side, the relief (the engine 25). The taking off of the lying paint by the samples: an end hair carries up to
        a fifth of the burden and is pressed weakly — it does not scrape the lying paint but takes off as much as it carries
        (the same law `burden_at_edge`); what the brush lifted it lifted with its body: the taking off of every step of the
        path is the same, across the brush it is divided by the burden of the hairs. It was: the end 3 px laid 0.3–0.5 of
        the film of their own and took off 2–2.8 of the lying paint as the full ones did — a ditch under the rim deeper
        than the body, and the bank that came out of it stood past the rim as a wall of 1 px."""
        w = self.carries[jj] ** self.thin_factor
        n = int(ii.max()) + 1
        return removed * w * (np.bincount(ii, weights=removed, minlength=n) / np.maximum(np.bincount(ii, weights=removed * w, minlength=n), 1e-12))[ii]

    def k_plenke(self, touch, rub, sharp=1.0):
        """After the transfer of the paint: the touch by the samples; `rub` (Nc, nr) — how the ridge pressed through the
        cushion of its own paint; `sharp` — the share of a sharp tip at the brush (item 12: 1 — the hair is gathered into a
        point, there is no cushion under it, the side goes into the lying paint always)."""
        half = CH_._MERGE_EDGE[6]
        self.touch, self.reaches = touch, sharp + (1.0 - sharp) * (half + (1.0 - half) * clamp(rub / CH_._MERGE_EDGE[5], 0.0, 1.0))
        c0 = np.maximum(np.argmax(self.lift > 0.0, axis=0) - 1, 0)
        self.melts = clamp(rub[c0, np.arange(rub.shape[1])][None, :] - rub, 0.0, 1.0) * self.lift
        return self

    def lays(self, i0, i1, f0, f1, g_, ii, jj):
        """By the samples: what share of its own film a ridge still lays at the lift of the hand over the wet."""
        return 1.0 - along_hairs((self.melts[i0] * f0 + self.melts[i1] * f1) * (self.wet_amount[i0] * f0 + self.wet_amount[i1] * f1), g_, ii, jj)

    def share(self, i0, i1, f0, f1, g_, ii, jj):
        """By the samples: what share of its own film is replaced by the lying paint in place."""
        gr = between_steps(self.ridge_center, i0, i1, f0, f1, g_, ii, jj)
        wet_amount = between_steps(self.wet_amount, i0, i1, f0, f1, g_, ii, jj)
        flank = clamp((self.threshold[ii, self.st[jj]] - self.carries[jj] * self.touch) / CH_._MERGE_EDGE[4] + 0.5, 0.0, 1.0) * self.thin_factor
        flank = flank * between_steps(self.reaches, i0, i1, f0, f1, g_, ii, jj)   # item 12: at a bristle laid flat the end hair goes into the lying paint as far as the brush reaches it; lying on the cushion of its own paint — the side lies over it in its own colour (a trim)
        return (1.0 - (1.0 - gr) * (1.0 - flank)) * wet_amount


class Burden:
    """The dragging: the picked-up wet paint lies on the tip outside and goes off first — before its own, which is under
    it. A pass wears the burden off the tip over `_MERGE_PULLS[2]` widths of the brush (however much of it there is: a thick
    strip the track carries denser and not further), and the ridge lays it instead of its own paint — not more than the
    share `[3]` of what it lays: a thin place of the track is not painted by a burden alone; it is over — its own goes. So
    a pass drags a wet strip for a width and a half of the brush and does not paint the whole rest of the pass with
    it."""

    def __init__(self, nr, step_count):
        self.volume = np.zeros(nr)
        self.ks = np.zeros((nr, 2 * BANDS))
        self.behind_step = np.zeros(nr)
        self.step_count = step_count                                       # the steps of the transfer over which the burden goes off
        self.up = np.zeros(nr)                                # 6a-1: the picked-up paint that went up along the hair, into the supply of the brush
        self.up_ks = np.zeros((nr, 2 * BANDS))

    def take(self, foreign_side, ks_canvas, spot=None, into_drop=1.0):
        """What is picked up per step: the share `_MERGE_PULLS[0]` — into the burden; the answer — what goes into the drop,
        as before. 6a-1 (the jets): as a burden — not more than `spot` (what will go off into the jets). What has not fitted
        at a lean brush is mixed into the drop (the share `into_drop`: there is room on the tip), at a full one — it goes up
        along the hair and is mixed with the supply (`from_supply`)."""
        v_noshu = CH_._MERGE_PULLS[0] * foreign_side if spot is None else np.minimum(CH_._MERGE_PULLS[0] * foreign_side, spot)
        fresh = self.volume + v_noshu
        self.ks = (self.ks * self.volume[:, None] + ks_canvas * v_noshu[:, None]) / np.maximum(fresh, 1e-12)[:, None]
        self.volume = fresh
        self.behind_step = np.where(v_noshu > 0.0, fresh / self.step_count, self.behind_step)
        if spot is None:
            return foreign_side - v_noshu
        up = (1.0 - into_drop) * (CH_._MERGE_PULLS[0] * foreign_side - v_noshu)
        fresh = self.up + up
        self.up_ks = (self.up_ks * self.up[:, None] + ks_canvas * up[:, None]) / np.maximum(fresh, 1e-12)[:, None]
        self.up = fresh
        return foreign_side - v_noshu - up

    def from_supply(self, own_paint, ks_own, supply):
        """6a-1: its own paint goes from the supply of the brush together with what has gone into it from the canvas (in
        their share). The answer — its colour."""
        g = self.up / np.maximum(self.up + supply, 1e-12)
        self.up = self.up - np.minimum(g * own_paint, self.up)
        return ks_own * (1.0 - g[:, None]) + self.up_ks * g[:, None]

    def v_strui(self, c, leaves, jets, wet_amount):
        """6a-1, a thin paint: the picked-up paint goes off into the jets under the hairs (as many as there are at the
        ridge), the ridge leaves none of its own paint in a jet. `wet` — the hair goes in the lying wet paint (0–1). The
        answer — what the ridge lays of its own."""
        spot = jets.dolya_k[c] * leaves
        from_burdens = np.minimum(np.minimum(self.volume, self.behind_step), spot)
        self.volume = self.volume - from_burdens
        g = from_burdens / np.maximum(spot, 1e-12)
        jets.burden_fn[c] = g
        jets.v_syrom[c] = np.maximum(wet_amount, g)
        jets.ks[c] = self.ks
        # what has not gone off into the jets in its term (a jet has closed, the ridge lays little) stays on the tip under its own
        # paint: it is mixed into the drop (`into_drop`), it does not go past the rim
        self.erased = np.minimum(self.volume, np.maximum(self.behind_step - from_burdens, 0.0))
        self.volume = self.volume - self.erased
        return leaves * (1.0 - jets.dolya_k[c] * jets.v_syrom[c])

    def into_drop(self, drop, coef_drop):
        """6a-1: the burden that has not gone off is mixed into the drop of the tip (the volume and the colour are the
        same). The answer — the drop and its paint."""
        new_drop = drop + self.erased
        ks = (coef_drop * drop[:, None] + self.ks * self.erased[:, None]) / np.maximum(new_drop, 1e-12)[:, None]
        self.erased = np.zeros_like(self.erased)
        return new_drop, np.where((self.volume + new_drop > 1e-9)[:, None] & (new_drop > 1e-9)[:, None], ks, coef_drop)

    def step_off(self, leaves, coef_drop, share=1.0):
        """The ridge lays `leaves`: as much as it can — as a burden. The answer: the colour of what lay down and how much
        of it is taken from the drop."""
        from_burdens = np.minimum(np.minimum(self.volume, self.behind_step), CH_._MERGE_PULLS[3] * share * leaves)
        self.volume = self.volume - from_burdens
        g = (from_burdens / np.maximum(leaves, 1e-12))[:, None]
        return coef_drop * (1.0 - g) + self.ks * g, leaves - from_burdens


class Ridge:
    """The wet paint that the brush lifted and did not carry away: the tip holds a drop not bigger than `_MERGE_RIDGE[0]`
    of a full one, the surplus flows round the brush and lies as a bank right past the rim of the track — on the side the
    ridge is nearer to. The volume — the one taken off the canvas; the colour — of the lying paint."""

    def __init__(self, Nc, with_, lean, steps_on_width):
        self.burden = Burden(with_.nr, CH_._MERGE_PULLS[2] * steps_on_width) if CH_._MERGE_PULLS[0] > 0 else None
        self.retains = CH_._MERGE_RIDGE[0] * max(1.0, lean)         # a lean brush (little of its own paint) holds more of somebody's: there is room
        self.into_drop = float(clamp(lean - 1.0, 0.0, 1.0))    # 6a-1: at a lean brush what has not fitted into the jets — into the drop
        self.is_left = with_.center < 0
        self.width = 2.0 * with_.halfwidth
        self.volume = np.zeros((Nc, 2))
        self.ks = np.zeros((Nc, 2, 2 * BANDS))

    def flow(self, c, new_drop, full_brush, foreign_side, ks_canvas, spot=None):
        """The step of the transfer c: the picked-up paint that has not fitted on the tip is written into the bank. The
        answer — the drop and the picked-up paint without it. `spot` (6a-1, the jets) — how much of the picked-up paint the
        tip carries as a burden; the rest — into the drop."""
        carries = 0.0 if self.burden is None else self.burden.volume + self.burden.up   # the burden (and what went up along the hair) — on the same brush: it takes up room
        excess = clamp(new_drop + carries - self.retains * full_brush, 0.0, foreign_side)
        new_drop, foreign_side = new_drop - excess, foreign_side - excess
        if self.burden is not None:
            into_drop = self.burden.take(foreign_side, ks_canvas, spot, self.into_drop)
            new_drop, foreign_side = new_drop - foreign_side + into_drop, into_drop
        if excess.any():
            v = excess * self.width
            for st, m in ((0, self.is_left), (1, ~self.is_left)):
                self.volume[c, st] = v[m].sum()
                self.ks[c, st] = (ks_canvas[m] * v[m, None]).sum(axis=0) / max(self.volume[c, st], 1e-12)
        return new_drop, foreign_side

    def step_off(self, c, leaves, coef_drop, jets, wet_amount):
        """The ridge lays `leaves`: the burden goes off first — onto the ridge (as it was) or, at a thin paint over the
        wet, into the jets."""
        if jets is None:
            return self.burden.step_off(leaves, coef_drop)
        own_side = self.burden.v_strui(c, leaves, jets, wet_amount)
        return self.burden.step_off(own_side, coef_drop, jets.equal)

    def v_rastr(self, xs, ys, weights, with_, W, on_canvas, lag, i0, bx0, by0):
        """To add the samples of the bank to the samples of a pass: the places, the volume and the colour; the bank has no
        touch and no taking off."""
        if not self.volume.any():
            return xs, ys, weights
        width = CH_._MERGE_RIDGE[1] + CH_._MERGE_RIDGE[2] * W
        # the bank lies as a slope on both sides of the rim (the engine 25): outwards it dies away over its width, inwards — over
        # those 7 px where the hairs carry less than a full burden and are pressed weakly (`burden_at_edge`): they do not crush it.
        # It was: the bank began at full height right past the rim — a wall of 1 px, a dark line of light along the side
        inwards = min(7.0, 0.5 * with_.half_width)
        n = max(int(np.ceil((width + inwards) / 0.5)), 2)
        behind = -inwards + (np.arange(n) + 0.5) * ((width + inwards) / n)   # px past the edge of the brush (minus — under the edge)
        weight = np.where(behind > 0.0, 1.0 - behind / width, 1.0 + behind / inwards)   # the bank is higher at the rim and dies away
        weight = weight / weight.sum()
        rim = with_.half_width - CH_._CORE                         # the rim of the track: the very edge of the brush lays no paint
        u = np.concatenate([-rim - behind, rim + behind])
        st = np.repeat([0, 1], n)
        edge = np.where(st == 0, 0, with_.nr - 1)
        X, Y = on_canvas(u, with_.strand[edge], lag[edge], np.zeros(2 * n))
        d = self.volume[i0][:, st] * (np.tile(weight, 2) / _TAPE_STEP)[None, :]     # the volume of a step of the transfer — in equal parts over its steps of the path
        ii, jj = np.nonzero(d > 0.0)
        d = along_counts(d, ii, jj)
        c_ = from_ks(self.ks)[i0[ii], st[jj]]
        owns = [d, d * c_[:, 0], d * c_[:, 1], d * c_[:, 2]]
        weights = [np.concatenate([w, owns[q] if q < 4 else np.zeros(len(d))]) for q, w in enumerate(weights)]
        return np.concatenate([xs, along_counts(X, ii, jj) - bx0]), np.concatenate([ys, along_counts(Y, ii, jj) - by0]), weights
