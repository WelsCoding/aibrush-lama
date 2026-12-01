"""Light over the relief of the paint: the normal from the slope of the thickness map, the light from the upper left, the
matte part and a weak glare; G-2 — the re-reflection of light paint, the overflow of the light that is above white to the
neighbours, and the surface (matte, semi-matte, varnish) by an output key. Everything in linear light."""
import numpy as np

from .numbers import _SHADOW

FORCE_ALONG_DEFAULT = 0.40   # restrained: on thin paint the relief is barely seen, on impasto it reads
HEIGHT_RELIEF = 2.4       # into how many px of height a unit of thickness h goes
_LIGHT = np.array([-0.55, -0.62, 0.56])       # from the upper left (y grows downwards)
_LIGHT = _LIGHT / np.linalg.norm(_LIGHT)
_HALFVECTOR = _LIGHT + np.array([0.0, 0.0, 1.0])
_HALFVECTOR = _HALFVECTOR / np.linalg.norm(_HALFVECTOR)
_SHEEN = 24.0
_GLARE_FLAT = float(_HALFVECTOR[2] ** _SHEEN)
# p. 20, the cast shadow: the ray goes from the point to the light; in the plane of the canvas — by 1 px, upwards — by so many px of height
_K_SVETU = (float(_LIGHT[0] / np.hypot(_LIGHT[0], _LIGHT[1])), float(_LIGHT[1] / np.hypot(_LIGHT[0], _LIGHT[1])))
_LIFT_RAY = float(_LIGHT[2] / np.hypot(_LIGHT[0], _LIGHT[1]))
SHADOW_ALONG_DEFAULT = 0.0    # off; the working force when it is called without a number — `SHADOW_WORKING`
SHADOW_WORKING = _SHADOW[7]
_STEPS = 4              # steps of smoothing of the relief for far obstacles: σ, 2σ, 4σ, 8σ
# G-2, white lead under light. A rough facet gives the viewer above less light than a flat one: from a slope the light goes
# aside, onto the neighbouring facets, and at the facets turned to the light the matte factor runs into white. Light paint
# gives back what went away: the shortfall of the light of the window D = 1 − (the matte factor, smoothed by a gaussian of σ
# FLOW px) (not less than 0) comes back by the share of the albedo — the colour c shines c · (m + RE_REFLECTION · c · D).
# RE_REFLECTION 1 — white gives back the whole shortfall (the light of the window is kept, a rough one will not become
# lighter than a flat one); dark paint (c → 0) almost nothing, the shadow of the grooves stays as it was.
RE_REFLECTION = 1.0
# Light above white (1 in linear) a screen will not show; clipped, it went away, and the dark facets stayed — white lead
# went grey (−6.4 L under a light of 0.4, dabs in three layers −12). The excess of every channel overflows equally into
# the neighbouring pixels where there is room up to white (a gaussian of σ FLOW px; on a canvas of 8 px/mm — 1 mm): the
# difference of tones between them is not squeezed, the dabs stay separate, the light of the window is kept, white is not
# above white.
FLOW = 8.0
# G-2, the surface by an output key: (sheen — the exponent of the glare, the share of the glare per the force of the light,
# saturation — the exponent of the colour in linear (oil and varnish take the scattering off the surface: the colour is
# deeper), haze — the share of the scattering off a dry surface (the whitish film of a matte one)). None — the default: a
# weak narrow glare without haze (to the eye dry, like 'matte'); the journal and the layers are not touched by the key.
SURFACE = {
    None: (24.0, 0.10, 1.0, 0.0),
    'matte': (6.0, 0.02, 1.0, 0.035),
    'semi_matte': (16.0, 0.40, 1.06, 0.0),
    'varnish': (40.0, 1.20, 1.12, 0.0),
}
FIELD_SHADOWS = int(_SHADOW[6]) + sum(int(np.ceil(3.0 * v)) for v in [_SHADOW[1]] + [_SHADOW[1] * 2 ** k * np.sqrt(3.0) for k in range(_STEPS - 1)]) + 1   # px: so many neighbours a point needs for its shadow not to depend on the crop


def _smooth(a, σ):
    """Gaussian smoothing (H, W) with the edge repeated; the kernel is cut at 3σ.
    M-9: the sums are accumulated in pieces of `_STR` rows — a piece with the kernel lies in the cache of the processor; the
    order of addition at every pixel is the former one, the values are the same bit for bit, and counting a wide band is
    four times faster."""
    r = int(np.ceil(3.0 * σ))
    if r < 1:
        return a
    ya = np.exp(-0.5 * (np.arange(-r, r + 1) / σ) ** 2)
    ya = (ya / ya.sum()).astype(np.float32)
    V_, SH_ = a.shape
    p_ = np.pad(a, ((0, 0), (r, r)), mode='edge')
    b = np.zeros_like(a)
    for y in range(0, V_, _STR):
        bb, pp = b[y:y + _STR], p_[y:y + _STR]
        for i in range(2 * r + 1):
            bb += pp[:, i:i + SH_] * ya[i]
    p_ = np.pad(b, ((r, r), (0, 0)), mode='edge')
    a = np.zeros_like(b)
    for y in range(0, V_, _STR):
        aa = a[y:y + _STR]
        n_ = aa.shape[0]
        for i in range(2 * r + 1):
            aa += p_[y + i:y + i + n_] * ya[i]
    return a


_STR = 8     # M-9: rows in a piece of `_smooth`


def shadow_relief(h, force):
    """P. 20. The factor of the cast shadow over the thickness map h (H, W): 1 — the point sees the light, 1 − force — in full
    shadow.

    A point darkens when on the ray from it to the light (`_LIGHT`) the relief stands above the ray; the penumbra — by how
    much the obstacle is above the ray, and wider with the distance to the obstacle. It is counted from h only; on a flat
    one — exactly 1. Beyond the edge of the array there are no obstacles; for a piece to match the same place of the whole,
    the caller gives a field of `FIELD_SHADOWS` px (or the edge of the canvas)."""
    h = np.asarray(h, dtype=np.float32)
    one = np.ones(h.shape, np.float32)
    if not force or h.size == 0:
        return one
    px_on_thickness, σ, threshold, softness, growth, aside, limit = _SHADOW[:7]
    H = _smooth(h * np.float32(px_on_thickness), σ)
    step_count = min(int(limit), int(np.ceil(float(H.max() - H.min()) / _LIFT_RAY)))
    if step_count < 1:
        return one
    V_, SH_ = H.shape
    # the light source is not a point: the farther the obstacle, the wider its penumbra and to the side — far obstacles are
    # taken from the relief smoothed more strongly (σ, 2σ, 4σ, …; between the steps — linearly)
    grade_count, fields = [H], []
    while σ * 2 ** (len(grade_count) - 1) < σ + aside * step_count and len(grade_count) < _STEPS:
        k = len(grade_count)
        grade_count.append(_smooth(grade_count[-1], σ * 2 ** (k - 1) * np.sqrt(3.0)))
    for a in grade_count:
        fields.append(np.pad(a, step_count + 1, mode='constant', constant_values=-1e6))   # beyond the edge there are no obstacles
    above = np.zeros_like(H)                     # the greatest share of the shadow along the ray
    for t in range(1, step_count + 1):
        ox, oy = t * _K_SVETU[0], t * _K_SVETU[1]
        ix, iy = int(np.floor(ox)), int(np.floor(oy))
        fx, fy = np.float32(ox - ix), np.float32(oy - iy)
        y0, x0 = step_count + 1 + iy, step_count + 1 + ix
        ur = min(float(np.log2(1.0 + aside * t / σ)), len(grade_count) - 1.0)
        k = min(int(ur), len(grade_count) - 2) if len(grade_count) > 1 else 0
        with_ = None
        for p_, weight in ((fields[k], 1.0 - (ur - k)),) + (((fields[k + 1], ur - k),) if len(grade_count) > 1 else ()):
            if weight <= 0.0:
                continue
            v = (p_[y0:y0 + V_, x0:x0 + SH_] * ((1 - fx) * (1 - fy)) + p_[y0:y0 + V_, x0 + 1:x0 + 1 + SH_] * (fx * (1 - fy))
                 + p_[y0 + 1:y0 + 1 + V_, x0:x0 + SH_] * ((1 - fx) * fy) + p_[y0 + 1:y0 + 1 + V_, x0 + 1:x0 + 1 + SH_] * (fx * fy))
            v *= np.float32(weight)
            with_ = v if with_ is None else with_ + v
        with_ -= H
        with_ -= np.float32(t * _LIFT_RAY + threshold)   # by so much the obstacle is above the ray, px of height; below the threshold it casts no shadow
        with_ *= np.float32(1.0 / (softness + growth * t))   # the penumbra is wider with the distance
        np.clip(with_, 0.0, 1.0, out=with_)
        with_ *= np.float32(1.0 - t / (limit + 1.0))   # the far shadow is weaker, it fades to nothing towards the limit
        np.maximum(above, with_, out=above)
    above = above * above * (3.0 - 2.0 * above)
    return (1.0 - np.float32(force) * above).astype(np.float32)


def surface_output(surface):
    """G-2: (sheen, the share of the glare, the saturation, the haze) of a surface key; an unknown key — a ValueError with the
    list."""
    if surface not in SURFACE:
        raise ValueError(f"surface={surface!r}: one of {[k_ for k_ in SURFACE if k_]} or None (the default: a weak narrow glare without haze)")
    return SURFACE[surface]


def factors(h, force=FORCE_ALONG_DEFAULT, shadow=SHADOW_ALONG_DEFAULT, without=None, surface=None):
    """Over the thickness map h (H, W) — the matte factor (1 on a flat one) and the addition of the glare (0 on a flat one).
    shadow — the force of the cast shadow (p. 20): 0 — there is none, everything as it was; more — the matte factor and the
    glare darken where the relief casts a shadow (`light.shadow_relief`; the piece needs a field of `FIELD_SHADOWS` px).
    without — (in x, in y), C9: the slope that must not be in h (the step at the edge of the upper layer over the body of
    the lower ones, `Canvas._without_ditches`), — is subtracted from the slope of h; None — there is nothing to subtract.

    surface — G-2, an output key (`SURFACE`): the sheen and the share of the glare; None — the default: a weak narrow glare
    without haze.

    The edges of the array are counted by a one-sided difference; the caller gives a field of 1 px if it cuts the picture
    into bands."""
    h = np.asarray(h, dtype=np.float32)
    gx = np.empty_like(h)
    gy = np.empty_like(h)
    gx[:, 1:-1] = (h[:, 2:] - h[:, :-2]) * 0.5
    gx[:, 0] = h[:, 1] - h[:, 0]
    gx[:, -1] = h[:, -1] - h[:, -2]
    gy[1:-1] = (h[2:] - h[:-2]) * 0.5
    gy[0] = h[1] - h[0]
    gy[-1] = h[-1] - h[-2]
    if without is not None:
        gx -= without[0]
        gy -= without[1]
    gx *= HEIGHT_RELIEF
    gy *= HEIGHT_RELIEF
    norm = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
    nx = -gx * norm
    ny = -gy * norm
    nz = norm
    matte = (nx * _LIGHT[0] + ny * _LIGHT[1] + nz * _LIGHT[2]) / _LIGHT[2]
    np.clip(matte, 0.0, 3.0, out=matte)
    matte = 1.0 + force * (matte - 1.0)
    np.clip(matte, 0.05, None, out=matte)
    nh = nx * _HALFVECTOR[0] + ny * _HALFVECTOR[1] + nz * _HALFVECTOR[2]
    np.clip(nh, 0.0, 1.0, out=nh)
    if surface is None:
        glare = (nh ** _SHEEN - _GLARE_FLAT) * (0.10 * force)
    else:
        sheen, share = surface_output(surface)[:2]
        glare = (nh ** sheen - float(_HALFVECTOR[2] ** sheen)) * (share * force)
    np.clip(glare, 0.0, None, out=glare)
    if shadow:
        t_ = shadow_relief(h, shadow)
        matte = matte * t_
        glare = glare * t_
    return matte.astype(np.float32), glare.astype(np.float32)


def field_flow():
    """px: the radius of the gaussian `FLOW` (by the present value). A picture of a piece needs a field of two such radii beyond
    the field of the light (`shortfall` — the shortfall of the window, `pour` — the overflow), for the piece to match the
    same place of the whole."""
    return int(np.ceil(3.0 * FLOW))


def pour(k_):
    """G-2. k_ (H, W, 3) linear light -> the same, but not above 1: the excess over white of every channel goes equally into
    the neighbouring pixels of that channel where there is room up to 1 (a gaussian of σ `FLOW` px). The light in the window
    is kept while the room lasts; the difference of tones of the not-overfilled ones does not change. Without an excess —
    the same array; farther than `field_flow()` px from the excess — bit for bit."""
    if not (k_ > 1.0).any():
        return k_
    resp_ = np.minimum(k_, np.float32(1.0))
    for i in range(k_.shape[2]):
        e = k_[..., i] - resp_[..., i]
        if not e.any():
            continue
        E = _smooth(e, FLOW)
        exists = resp_[..., i] < 1.0
        N = _smooth(exists.astype(np.float32), FLOW)
        d_ = np.zeros_like(E)
        np.divide(E, N, out=d_, where=(E > 0.0) & (N > 1e-6) & exists)
        np.minimum(resp_[..., i] + d_, np.float32(1.0), out=resp_[..., i])
    return resp_


def shortfall(m_):
    """G-2. The shortfall of the light of the window over the matte factor m_ (H, W): 1 − m_, smoothed by a gaussian of σ
    `FLOW` px, not less than 0 (less than 1e-5 — 0: on a flat one exactly 0)."""
    D = np.float32(1.0) - _smooth(np.asarray(m_, np.float32), FLOW)
    D[D < 1e-5] = 0.0
    return D


def derive(color, m_, b_, D, surface=None):
    """G-2. The lit colour before the overflow: the colour (H, W, 3) linear, m_, b_ — from `factors`, D — `shortfall(m_)`.
    The re-reflection of light paint (`RE_REFLECTION`), the saturation and the haze of the surface, the glare."""
    saturation, haze = surface_output(surface)[2:]
    if saturation != 1.0:
        color = np.power(np.clip(color, 0.0, None), np.float32(saturation))
    m3 = m_[..., None]
    if RE_REFLECTION and D.any():
        m3 = m3 + color * (np.float32(RE_REFLECTION) * D)[..., None]
    k_ = color * m3
    if haze:
        k_ = k_ * np.float32(1.0 - haze) + (np.float32(haze) * m_)[..., None]
    k_ = k_ + b_[..., None]
    return k_.astype(np.float32)


def light_up(color, h, force=FORCE_ALONG_DEFAULT, shadow=SHADOW_ALONG_DEFAULT, surface=None):
    """The colour (H, W, 3) linear, h (H, W) -> the lit colour, not above white (G-2: the re-reflection, the overflow, the
    surface). shadow — the force of the cast shadow (p. 20), 0 — none. As `Canvas.picture`, but the edges of the array
    without neighbours."""
    m_, b_ = factors(h, force, shadow, surface=surface)
    return pour(derive(np.asarray(color, np.float32), m_, b_, shortfall(m_), surface))


def layer_light(h, force=FORCE_ALONG_DEFAULT, shadow=SHADOW_ALONG_DEFAULT, without=None):
    """A grey layer of light in the sRGB gamma 0..1, the neutral 0.5 — to be laid over the colour in the Hard Light mode:
    below 0.5 — multiplication (exactly our matte factor), above — lightening (exactly on the middle tone, approximately
    on the others). shadow — the force of the cast shadow (p. 20), 0 — none: the shadow enters the same layer. without —
    as in `factors` (C9)."""
    m_, b_ = factors(h, force, shadow, without)
    full_level = m_ + b_ * 4.0                       # the glare on the middle tone
    gamma = np.power(np.clip(full_level, 0.0, None), 1.0 / 2.2)
    return np.clip(0.5 * gamma, 0.0, 1.0).astype(np.float32)
