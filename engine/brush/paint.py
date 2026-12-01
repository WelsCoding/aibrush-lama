"""Mixing pigments: colour -> a reflection curve (12 bands) -> Kubelka–Munk -> colour.

A model of its own, with no foreign tables:
  * three smooth basis spectra (the blue, green and red stretches of 400–700 nm) that add up to one: white is an even
    curve, any RGB is their weighted sum;
  * every paint is described by a pair (K, S) per band: absorption and scattering. The scattering grows with the
    reflection (a light pigment scatters more — like white lead), so black does not "eat" white from the first drop;
  * K and S mix linearly by the shares of the paints, the reflection of the mix by Kubelka–Munk;
  * back into RGB — least squares against the same basis spectra (the trip "colour -> spectrum -> colour" with no mix
    returns the colour exactly).
"""
import numpy as np

from .fast import clamp

from .numbers import _KIND, _THINNER

BANDS = 12
_LAMBDA = np.linspace(400.0, 700.0, BANDS)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


_B_BLUE = _sigmoid((492.0 - _LAMBDA) / 13.0)
_B_RED = _sigmoid((_LAMBDA - 588.0) / 13.0)
_B_GREEN = 1.0 - _B_BLUE - _B_RED
BASIS = np.stack([_B_RED, _B_GREEN, _B_BLUE], axis=1)          # (12, 3)
BACK = np.linalg.pinv(BASIS)                              # (3, 12)

_HALF = 0.008      # the darkest reflection (there is no ideally black paint)
_CEILING = 0.985  # the lightest
_SCATTER0 = 0.15  # the scattering of the darkest paint (white has 1 + this)


def to_linear(srgb):
    """sRGB 0..255 (or an array) -> linear light 0..1."""
    c = np.asarray(srgb, dtype=np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def from_linear(lin):
    """linear light 0..1 -> sRGB 0..1 (gamma)."""
    c = clamp(np.asarray(lin, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1.0 / 2.4) - 0.055)


def reflection(rgb):
    """linear RGB (..., 3) -> a reflection curve (..., 12)."""
    rgb = clamp(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    return _HALF + (_CEILING - _HALF) * (rgb @ BASIS.T)


def to_ks(rgb):
    """linear RGB (..., 3) -> the state of the pigment (..., 24): K over 12 bands and S over 12 bands."""
    r = reflection(rgb)
    s = r + _SCATTER0
    k = (1.0 - r) ** 2 / (2.0 * r) * s
    return np.concatenate([k, s], axis=-1)


def from_ks(ks):
    """the state of the pigment (..., 24) -> linear RGB (..., 3)."""
    ks = np.asarray(ks, dtype=np.float64)
    q = np.maximum(ks[..., :BANDS], 0.0) / np.maximum(ks[..., BANDS:], 1e-9)
    r = 1.0 + q - np.sqrt(q * q + 2.0 * q)
    rgb = ((r - _HALF) / (_CEILING - _HALF)) @ BACK.T
    return clamp(rgb, 0.0, 1.0)


def mix(a, b, share_b=0.5):
    """A mix of two paints (linear RGB). share_b — the share of the second paint, a number or an array (...)."""
    t = np.asarray(share_b, dtype=np.float64)[..., None]
    return from_ks(to_ks(a) * (1.0 - t) + to_ks(b) * t)


def mix_srgb(a, b, share_b=0.5):
    """The same for sRGB colours 0..255; the answer is sRGB 0..255 (fractional)."""
    return from_linear(mix(to_linear(a), to_linear(b), share_b)) * 255.0


# ---------------------------------------------------------------- the kind of paint (10, tool 3)
KINDS = {'opaque': 1.0, 'semi_opaque': _KIND[0], 'transparent': _KIND[1], 'glazing': 0.0, 'medium': 0.0}   # turbidity: the share of the film that covers with its own colour; F-1: glazing — a pure glaze, it does not cover at all


class Paint(tuple):
    """Paint with a kind: `Paint((r, g, b), 'transparent')` — it goes anywhere a colour does (`stroke`, `pick`, a list of paints).

    The kind is 'opaque' (like a plain (r, g, b)), 'semi_opaque', 'transparent', 'glazing' (turbidity 0: a dark paint
    does not lighten), 'medium' (F-2: oil or varnish without pigment — a film without colour, `MEDIUM`; it does not
    change the colour of what lies there, it only adds thickness) or a turbidity number 0..1. How much of the lower one
    shows through the layer is decided by the thickness of the film in that place: the turbid share covers with its own
    colour (coverage grows with thickness), the transparent one darkens what lies there against the light — the light
    goes through the layer twice, the skip = colour ** (thickness / `_KIND[2]`)."""
    def __new__(cls, rgb=(255, 255, 255), kind='opaque'):
        with_ = super().__new__(cls, (255.0, 255.0, 255.0) if kind == 'medium' else (float(v) for v in tuple(rgb)[:3]))
        if isinstance(kind, str):
            if kind not in KINDS:
                raise ValueError(f'the kind of paint: {sorted(KINDS)} or a number 0..1, not {kind!r}')
            with_.turbidity = KINDS[kind]
        else:
            with_.turbidity = float(clamp(kind, 0.0, 1.0))
        with_.kind = kind
        return with_

    def __reduce__(self):
        return (Paint, (tuple(self), self.kind))


MEDIUM = Paint(kind='medium')      # F-2: a film with no colour — `c.stroke(path, MEDIUM, brush, thinner=1)`


def skip_film(color, thickness, turbidity):
    """The skip of light through the film of a non-covering paint (both ways): the colour (..., 3) linear, the thickness (...) in units of h."""
    return np.power(clamp(color, _HALF, 1.0), ((1.0 - turbidity) / _KIND[2]) * np.maximum(thickness, 0.0)[..., None])


def thin(thinner, load, turbidity, even_const, supply):
    """G-1: paint with a thinner (0–1) — the arguments of the stroke it is laid with: (thickness-load as a number,
    turbidity, even_const, supply). The load is 'wipe', 'usual', 'impasto_' or a number (as in a stroke; None never
    comes here — that is the load of the brush). A thin film is thinner and more transparent, it flows as with
    `even_const` (non-covering paint too), the dry break-off stretches longer; 0 — everything as given."""
    from .tool import LOADS
    m_ = float(thinner or 0.0)
    if m_ <= 0.0:
        return load, turbidity, even_const, supply
    n_ = LOADS[load] if isinstance(load, str) else float(load)
    return (n_ * (1.0 - _THINNER[0] * m_), float(turbidity) * (1.0 - _THINNER[1] * m_), max(float(even_const or 0.0), m_),
            None if supply is None else float(supply) * (1.0 + _THINNER[2] * m_))


def check_thinner(thinner, load):
    """G-1: the thinner of a stroke — 0–1, not with a half-empty ('dry') brush and not with a wiped one (0); otherwise a ValueError."""
    if thinner is None:
        return None
    m_ = float(thinner)
    if not 0.0 <= m_ <= 1.0:
        raise ValueError(f'stroke: the thinner ("medium") runs from 0 to 1, not {thinner!r}')
    if m_ and (load == 'dry' or (not isinstance(load, str) and float(load) <= 0.0)):
        raise ValueError('stroke: the thinner ("medium") belongs to the paint on the brush; it does not go with the load \'dry\' (half-empty) or 0 (wiped)')
    return m_
