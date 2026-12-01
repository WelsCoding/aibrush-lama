"""v4, M-1: the palette of mixes — the named colours of the canvas; a pass takes a colour by the name of a mix.

`c.palette` — the palette of the canvas (`Palette`): `c.palette({'ochre_light': (214, 168, 96), 'shadow': color(60, 0.03,
40)})` — to set up or correct mixes at once, `c.palette.add(name, color)` — one at a time; every correction — a line of the
journal {"palette": name, "color": [r, g, b], "paint": …} (the stage and the subject — from the mark), which the replay
performs. A mix — any colour of a pass with one paint: (r, g, b), `Paint(rgb, kind)`, `color(L, C, h)`, `mix_srgb(…)`.

A pass by name: `color='ochre_light'` in `stroke`, `test`, `sweep`, `variants` (a piece has the same palette); a list of names
— a set (a mixture of mixes on the brush, `layout` — as in a set); the elements of the list — a name, (a name, a share), rgb,
(rgb, a share). `b.pick(c.palette['ochre_light'])` or `c.palette.pick(brush, 'ochre_light')` — the brush picks the mix. No such
name — a KeyError with the nearest names. A pass by name lies in the same pixels as the same colour directly: the name changes
only the journal — the line of the pass carries both the colour and "swatch" (a name or a list of names, null — paint without
a name), and the replay takes the colour from the palette line above: a correction of the line of a mix and `--resume` rebuild
the passes of that mix, the rest — bit for bit.

`c.palette_from(region, sample, n)` — n mixes by a sample as a draft (`Draft`: the dict "name → (r, g, b)", the shares of the
area, the paving of the sample with the mixes in a squint); it sets up and lays down nothing. It is counted so: the sample in
the region is slightly blurred, k means over the area in the lightness of the grey scale (/255) and in a, b of OKLab; the
start — the steps of lightness equally from the dark edge to the light one, so a dark and a light spot of a small area keep
their own mixes.

The palette does not change the colour of a pass by itself: the shade is given by the brush (dirt, `spread_tone`, the wet
under the pass).
"""
import difflib
import math
import os

import numpy as np

from .paint import Paint


class Mix(Paint):
    """The colour of a palette mix: a `Paint` with a name (`name`). It goes wherever a colour does; the journal writes the name
    beside the colour."""
    def __new__(cls, rgb, kind='opaque', name=''):
        with_ = super().__new__(cls, rgb, kind)
        with_.name = str(name)
        return with_

    def __reduce__(self):
        return (Mix, (tuple(self), self.kind, self.name))

    def __repr__(self):
        return f'Mix({self.name!r}, ({", ".join(_number_line(v) for v in self)}))'


def _number_line(v):
    return str(int(v)) if float(v).is_integer() else repr(float(v))


def mix(name, color):
    """A colour with one paint -> `Mix` with a name (the kind of the paint — from `Paint`). A set and a non-colour — a
    ValueError."""
    if isinstance(name, str) is False or not name.strip():
        raise ValueError(f'palette: the name of a mix — a non-empty string, not {name!r}')
    if isinstance(color, str):
        raise ValueError(f'palette: the mix "{name}" — a colour (r, g, b), a Paint or color(L, C, h), not the name {color!r}')
    try:
        c_ = [float(v) for v in np.asarray(color, np.float64).ravel()]
    except (TypeError, ValueError):
        c_ = []
    if len(c_) != 3 or np.ndim(color) != 1:
        raise ValueError(f'palette: the mix "{name}" — one paint (r, g, b) 0–255, not {color!r} (a mixture of two mixes — by '
                         'a list of names in the pass)')
    if not all(-1e-9 <= v <= 255.0 + 1e-9 for v in c_):
        raise ValueError(f'palette: the mix "{name}" — sRGB 0–255, not {tuple(c_)}')
    return Mix(c_, getattr(color, 'kind', 'opaque'), name)


def nearest(name, names, n=3):
    """The names of the palette close to a name (for the error)."""
    names = list(names)
    b_ = difflib.get_close_matches(str(name), names, n=n, cutoff=0.4)
    if not b_:
        b_ = [and_ for and_ in names if str(name).split()[0] in and_][:n] if str(name).split() else []
    return b_


class Nomix(KeyError):
    """There is no such name in the palette of the canvas (a KeyError with the nearest names)."""
    def __str__(self):
        return str(self.args[0])


def from_file(e, h_):
    """A `Nomix` at a canvas from `Canvas.load`: to say which `.npz` the palette was taken from (its mixes — as they were at
    `save`; new names from the script will not appear there)."""
    from_where = h_.__dict__.get('_loaded_from')
    if not from_where:
        return e
    return Nomix(f'{e}; the palette was taken from {from_where} — as it was at save; new mixes — c.palette({{…}}) after loading')


def _no(name, mixes):
    b_ = nearest(name, mixes)
    if not mixes:
        return Nomix(f'palette: there is no mix "{name}" — the palette is empty (c.palette({{name: color}}), a draft — '
                         'c.palette_from(region, sample, n))')
    return Nomix(f'palette: there is no mix "{name}"' + (f'; the nearest: {", ".join(repr(and_) for and_ in b_)}' if b_ else '')
                     + f' ({len(mixes)} in the palette: c.palette)')


def is_names(color):
    """The colour of a pass has the name of a mix (a string or a list with names)."""
    if isinstance(color, str):
        return True
    if isinstance(color, (list, tuple)) and not isinstance(color, Paint):
        for eh in color:
            if isinstance(eh, str) or (isinstance(eh, (list, tuple)) and len(eh) == 2 and isinstance(eh[0], str)):
                return True
    return False


def allow(color, mixes):
    """The colour of a pass with the names of mixes -> the same colour with mixes (`Mix`); without names — as it is (the same
    object)."""
    if not is_names(color):
        return color

    def one(name):
        z_ = mixes.get(name)
        if z_ is None:
            raise _no(name, mixes)
        return z_
    if isinstance(color, str):
        return one(color)
    result = []
    for eh in color:
        if isinstance(eh, str):
            result.append(one(eh))
        elif isinstance(eh, (list, tuple)) and len(eh) == 2 and isinstance(eh[0], str):
            result.append((one(eh[0]), eh[1]))
        else:
            result.append(eh)
    return result


def color_names(color):
    """The name of the mix of one paint (str), the list of names of a set by paints (None — a paint without a name) or None —
    there are no names."""
    if color is None:
        return None
    if isinstance(color, Mix):
        return color.name
    if isinstance(color, Paint):
        return None
    c_ = list(color)
    from .tool import _number
    if c_ and _number(c_[0]):
        return None
    names = []
    for eh in c_:
        if isinstance(eh, Mix):
            names.append(eh.name)
        elif isinstance(eh, (list, tuple)) and len(eh) == 2 and isinstance(eh[0], Mix):
            names.append(eh[0].name)
        else:
            names.append(None)
    return names if any(and_ is not None for and_ in names) else None


def color_from_lines(z_, mixes, color):
    """A replay: the colour of the line of a pass or of a set with "swatch" — the mixes of the palette of the replay by name;
    the shares and the paints without a name — from the line (`color` — what `replay._color` read)."""
    names = z_.get('swatch')
    if names is None:
        return color
    if isinstance(names, str):
        if names not in mixes:
            raise _no(names, mixes)
        return mixes[names]
    if not isinstance(color, list) or len(color) != len(names):
        raise ValueError(f'"swatch" as a list — by a name (or null) for every paint of "colors" ({len(names)} names)')
    result = []
    for eh, name in zip(color, names):
        if name is None:
            result.append(eh)
            continue
        if name not in mixes:
            raise _no(name, mixes)
        if isinstance(eh, (list, tuple)) and len(eh) == 2 and not isinstance(eh[0], (int, float)):
            share = eh[1]
        elif isinstance(eh, (list, tuple)) and len(eh) == 4:
            share = eh[3]
        else:
            share = 1.0
        result.append((mixes[name], share))
    return result


class Palette:
    """`c.palette`: the mixes of the canvas by name. `c.palette({name: color, …})` — to set up or correct at once (lines of the
    journal), `add(name, color)` — one, `c.palette['name']` — a `Mix` (it goes in `stroke`, `b.pick`), `pick(brush, a name or
    [names])` — the brush picks the mix; `names`, `len`, `in`; `print(c.palette)` — a table: the name, rgb, L C h."""

    def __init__(self, canvas):
        self._h_ = canvas

    @property
    def _mixes(self):
        return self._h_.__dict__.setdefault('_mixes', {})

    def __call__(self, mixes, stage=None, subject=None):
        if not isinstance(mixes, dict):
            raise ValueError('palette: the mixes — a dict {name: color}')
        ready = [mix(name, c_) for name, c_ in mixes.items()]     # first all are checked: with a bad one not a single one is set up
        for z_ in ready:
            self._start(z_, stage, subject)
        return self

    def add(self, name, color, stage=None, subject=None):
        """Set up a mix or correct it: a line of the journal {"palette": name, "color": …}; passes after it — with the new colour,
        those that lay earlier — with the former one (the replay takes the colour from the line above the pass)."""
        self._start(mix(name, color), stage, subject)
        return self._mixes[str(name)]

    def _start(self, z_, stage, subject):
        h_ = self._h_
        self._mixes[z_.name] = z_          # the passes taken earlier have already taken their colour: they need no recounting
        zh_ = h_._writes()
        if zh_ is not None:
            from .journal import color_lines
            d_ = {'palette': z_.name}
            fields = color_lines(Paint(tuple(z_), z_.kind))
            d_.update(fields)
            zh_.line(zh_._intention(d_, stage, subject))

    def __getitem__(self, name):
        z_ = self._mixes.get(name)
        if z_ is None:
            raise from_file(_no(name, self._mixes), self._h_)
        return z_

    def __contains__(self, name):
        return name in self._mixes

    def __len__(self):
        return len(self._mixes)

    def __iter__(self):
        return iter(list(self._mixes))

    @property
    def names(self):
        return list(self._mixes)

    def items(self):
        return list(self._mixes.items())

    def pick(self, brush, color, amount=None, layout='bands'):
        """`Brush.pick` by the name of a mix or by a list of names (a set); the amount (D-1) — the share of a full brush, the paint
        live (the same — `c.pick(brush, color, amount)`)."""
        if isinstance(amount, str):       # a former call: the third argument was the layout
            amount, layout = None, amount
        try:
            color = allow(color, self._mixes)
        except Nomix as e:
            raise from_file(e, self._h_) from None
        return brush.pick(color, amount, layout)

    def __repr__(self):
        if not self._mixes:
            return 'the palette is empty: c.palette({name: color}); a draft by a sample — c.palette_from(region, sample, n)'
        from .eye import lch
        with_ = [f'palette: {len(self._mixes)} mixes']
        for name, z_ in self._mixes.items():
            L, C, h = lch(np.asarray(tuple(z_)))
            kind = '' if z_.kind == 'opaque' else f', {z_.kind}'
            with_.append(f'  {name}: ({", ".join(_number_line(round(v, 2)) for v in z_)}) L {L:.0f} C {C:.3f} h {h:.0f}{kind}')
        return '\n'.join(with_)

    __str__ = __repr__


# ---------------------------------------------------------------- a draft by a sample

WEIGHT_L = 1.0          # the lightness of the grey scale / 255 against a, b of OKLab: the tone and the shade equally
POINTS = 40000        # the sample for the count — no more than so many pixels (reduced by the mean)
ITERATIONS = 40


class Draft(dict):
    """The answer of `palette_from`: the dict "name → (r, g, b)", the light ones first (a mix that got no area in the sample is
    not there: there are fewer mixes than n at times); `shares` — the share of the area of the region for each one,
    `paving` — (H, W, 3) the sample of the region where every pixel is the nearest mix, `squint_dL` — the mean difference of
    the tone of the sample and of the paving in a squint (as in `c.views`), L; `sheet` — uint8 "sample | paving | plaques"
    (`path` — a PNG). Into the palette — `c.palette(draft)` or by a correction of your own."""

    def __repr__(self):
        from .eye import lch
        with_ = [f'palette draft: {len(self)} mixes, the paving of the sample in a squint |dL| {self.squint_dL:.1f}']
        for name, c_ in self.items():
            L, C, h = lch(np.asarray(c_, np.float64))
            with_.append(f'  {name!r}: {tuple(c_)},  L {L:.0f} C {C:.3f} h {h:.0f}, area {100 * self.shares[name]:.0f} %')
        return '\n'.join(with_)

    __str__ = __repr__


_TONE = ((20, 'red'), (45, 'orange'), (75, 'ochre'), (110, 'yellow'), (165, 'green'), (215, 'turquoise'),
         (290, 'blue'), (335, 'violet'), (361, 'red'))


def color_name(rgb):
    """A name by the tone and the shade: "dark grey-blue 54" (the number — L of the grey scale)."""
    from .eye import lch
    L, C, h = lch(np.asarray(rgb, np.float64))
    light = 'dark_t' if L < 85 else 'mean' if L < 170 else 'light_t'
    if C < 0.025:
        tint = 'grey_warm' if (C > 0.008 and (h < 110 or h > 335)) else 'grey_cold' if C > 0.008 else 'grey'
    else:
        tint = next(word for limit, word in _TONE if h < limit)
        if C < 0.06:
            tint = 'grey-' + tint
    return f'{light} {tint} {L:.0f}'


def _reduce(a, k):
    if k <= 1:
        return a
    in_, sh_ = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    return a[:in_, :sh_].reshape(in_ // k, k, sh_ // k, k, a.shape[2]).mean(axis=(1, 3))


def _squint_L(rgb):
    """L of a squint, as in `c.views`: the lightness blurred three times by ~1/120 of the long side."""
    from .eye import oklab, _L, _blur
    L = _L(oklab(rgb)[..., 0])
    r = max(1, int(round(max(L.shape) / 120)))
    for _ in range(3):
        L = _blur(L, r)
    return L


def _to_points(rgb):
    """sRGB -> the points of the clusters: L of the grey scale / 255 (with the weight `WEIGHT_L`), a, b of OKLab."""
    from .eye import oklab, _L
    lab = oklab(rgb)
    return np.concatenate([_L(lab[..., :1]) / 255.0 * WEIGHT_L, lab[..., 1:]], -1)


def clusters(p, n, iterations=ITERATIONS):
    """k means over the points of `_to_points` (N, 3); the start — n steps of lightness equally from p1 to p99 (not by area: a
    light and a dark spot of a small area get their own centre); an empty cluster takes the point farthest from its centres.
    The answer — the centres (n, 3), the number of the centre of every point."""
    L = p[:, 0]
    lo, hi = np.percentile(L, [1, 99])
    grade_count = lo + (hi - lo) * (np.arange(n) + 0.5) / n
    c_ = np.empty((n, 3))
    for k, s in enumerate(grade_count):                    # the centre of a step — the mean point at this lightness
        m_ = np.abs(L - s) <= max((hi - lo) / (2 * n), 1e-3)
        c_[k] = p[m_].mean(0) if m_.any() else p[np.abs(L - s).argmin()]
    for _ in range(iterations):
        d = ((p[:, None, :] - c_[None, :, :]) ** 2).sum(-1)
        j = d.argmin(1)
        new_cells = c_.copy()
        for k in range(n):
            m_ = j == k
            if m_.any():
                new_cells[k] = p[m_].mean(0)
            else:
                far = int(d[np.arange(len(p)), j].argmax())
                new_cells[k] = p[far]
                j[far] = k
        if np.allclose(new_cells, c_, atol=1e-6):
            c_ = new_cells
            break
        c_ = new_cells
    d = ((p[:, None, :] - c_[None, :, :]) ** 2).sum(-1)
    return c_, d.argmin(1)


def _to_rgb(c_):
    from .eye import from_oklab, _from_L
    lab = np.concatenate([_from_L(np.clip(c_[..., :1] / WEIGHT_L, 0, 1) * 255.0), c_[..., 1:]], -1)
    return np.clip(np.round(from_oklab(lab)), 0, 255).astype(int)


def palette_from(sample, n=12, path=None):
    """A palette draft: n mixes by the picture of a sample (sRGB 0–255 (H, W, 3)) — a `Draft`. It sets up nothing."""
    from .eye import oklab, _blur
    a = np.asarray(sample, np.float64)[..., :3]
    n = int(n)
    if a.ndim != 3 or a.shape[0] < 2 or a.shape[1] < 2:
        raise ValueError(f'palette_from: the sample — a picture (H, W, 3), not {a.shape}')
    if not 1 <= n <= 64:
        raise ValueError(f'palette_from: n — from 1 to 64 mixes, not {n}')
    k = max(1, int(math.ceil(math.sqrt(a.shape[0] * a.shape[1] / POINTS))))
    m_ = _reduce(a, k)
    r = max(1, int(round(max(m_.shape[:2]) / 240)))      # fine noise makes no mix: blurred four times weaker than a squint
    m_ = np.stack([_blur(m_[..., i], r) for i in range(3)], -1)
    centres, _ = clusters(_to_points(m_).reshape(-1, 3), min(n, m_.shape[0] * m_.shape[1]))
    rgb = _to_rgb(centres)
    t_c = _to_points(rgb.astype(np.float64))
    j = np.empty(a.shape[:2], np.intp)
    for y0 in range(0, a.shape[0], 256):                # the nearest mix for every pixel of the sample — in pieces
        j[y0:y0 + 256] = ((_to_points(a[y0:y0 + 256])[..., None, :] - t_c) ** 2).sum(-1).argmin(-1)
    shares = np.bincount(j.ravel(), minlength=len(rgb)) / j.size
    order_ = sorted(range(len(rgb)), key=lambda i: -float(oklab(rgb[i].astype(np.float64))[0]))
    ch_ = Draft()
    ch_.shares = {}
    for i in order_:
        if shares[i] <= 0 and len(ch_) >= 1:
            continue
        name = color_name(rgb[i])
        while name in ch_:
            name += "'"
        ch_[name] = tuple(int(v) for v in rgb[i])
        ch_.shares[name] = round(float(shares[i]), 4)
    ch_.paving = rgb[j].astype(np.float64)
    ch_.squint_dL = round(float(np.abs(_squint_L(a) - _squint_L(ch_.paving)).mean()), 2)
    ch_.sheet = sheet_draft(a, ch_)
    if path is not None:
        from PIL import Image
        Image.fromarray(ch_.sheet).save(os.path.expanduser(os.fspath(path)))
    return ch_


def sheet_draft(a, ch_, width_plaques=260):
    """uint8: the sample 1:1 | the paving with the mixes 1:1 | plaques of the mixes, the height by the area (not narrower than
    18 px), with the name."""
    from PIL import Image, ImageDraw
    from .eye import _font, lightness
    V_, SH_ = a.shape[:2]
    sheet = Image.new('RGB', (2 * SH_ + width_plaques + 16, max(V_, 18 * len(ch_) + 8)), (128, 128, 128))
    sheet.paste(Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8)), (0, 0))
    sheet.paste(Image.fromarray(np.clip(ch_.paving + 0.5, 0, 255).astype(np.uint8)), (SH_ + 8, 0))
    d_ = ImageDraw.Draw(sheet)
    font = _font(12)
    heights = [max(18.0, ch_.shares[and_] * (sheet.height - 8)) for and_ in ch_]
    s = (sheet.height - 8) / max(sum(heights), 1.0)
    y = 4.0
    for (name, c_), h in zip(ch_.items(), heights):
        h *= s if sum(heights) > sheet.height - 8 else 1.0
        d_.rectangle((2 * SH_ + 16, int(y), 2 * SH_ + 16 + width_plaques - 4, int(y + h) - 2), fill=tuple(c_))
        tone = (0, 0, 0) if lightness(np.asarray(c_, np.float64)) > 140 else (255, 255, 255)
        d_.text((2 * SH_ + 20, int(y) + 2), f'{name} {100 * ch_.shares[name]:.0f}%', fill=tone, font=font)
        y += h
    return np.asarray(sheet)


# ---------------------------------------------------------------- Brush.pick by a name
def _wrap_pick():
    """`b.pick('name')` — a ValueError in words (the canvas knows the name). The wrapper is here and not in `tool.py`: that one
    enters the hash of the physics of the calibration (`calibration._PHYSICS`), a correction of its code would make the
    tables foreign."""
    import functools
    from .tool import Brush
    previous = Brush.pick
    if getattr(previous, '_palette', False):
        return

    @functools.wraps(previous)
    def pick(self, color, amount=None, layout='bands'):
        if is_names(color):
            raise ValueError(f'pick: the name of a mix {color!r} — at the canvas: c.pick(brush, a name or [names][, amount]) or '
                             'k_.pick(h_.palette[name])')
        return previous(self, color, amount, layout)
    pick._palette = True
    Brush.pick = pick


_wrap_pick()
