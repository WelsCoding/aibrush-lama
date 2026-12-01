"""v4, М-1: палитра замесов — именованные цвета холста; мазок берёт цвет именем замеса.

`х.палитра` — палитра холста (`Палитра`): `х.палитра({'ochre_light': (214, 168, 96), 'shadow': цвет(60, 0.03, 40)})` —
завести или поправить замесы разом, `х.палитра.добавить(имя, цвет)` — один; каждая правка — строка журнала
{"palette": имя, "color": [r, g, b], "paint": …} (этап и объект — от пометки), её исполняет повтор. Замес — любой цвет
мазка одной краской: (r, g, b), `Краска(rgb, вид)`, `цвет(L, C, h)`, `смешать_srgb(…)`.

Мазок именем: `цвет='ochre_light'` в `мазок`, `проба`, `перебор`, `варианты` (у участка — та же палитра); список имён —
набор (смесь замесов на кисти, `раскладка` — как у набора); элементы списка — имя, (имя, доля), rgb, (rgb, доля).
`к.набрать(х.палитра['ochre_light'])` или `х.палитра.набрать(к, 'ochre_light')` — кисть набирает замес. Нет имени —
KeyError с ближайшими именами. Мазок именем ложится теми же пикселями, что тем же цветом напрямую: имя меняет только
журнал — строка мазка несёт и цвет, и "swatch" (имя или список имён, null — краска без имени), а повтор берёт цвет
из строки палитры выше: правка строки замеса и `--resume` пересобирают мазки этого замеса, остальные — бит в бит.

`х.палитра_с(область, образец, n)` — n замесов по образцу черновиком (`Черновик`: словарь «имя → (r, g, b)»,
доли площади, замощение образца замесами в прищуре); ничего не заводит и не кладёт. Считается так: образец в
области слегка размыт, k средних по площади в светлоте серой шкалы (/255) и a, b OKLab; начало — ступени
светлоты поровну от тёмного края до светлого, так тёмное и светлое пятно малой площади остаются своими замесами.

Палитра не меняет цвет мазка сама: оттенок даёт кисть (грязь, `разброс_тона`, сырое под ходом).
"""
import difflib
import math
import os

import numpy as np

from .paint import Paint


class Mix(Paint):
    """Цвет замеса палитры: `Краска` с именем (`имя`). Идёт везде, где цвет; журнал пишет рядом с цветом имя."""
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
    """Цвет одной краской -> `Замес` с именем (вид краски — от `Краска`). Набор и не цвет — ValueError."""
    if isinstance(name, str) is False or not name.strip():
        raise ValueError(f'палитра: имя замеса — непустая строка, а не {name!r}')
    if isinstance(color, str):
        raise ValueError(f'палитра: замес «{name}» — цвет (r, g, b), Краска или цвет(L, C, h), а не имя {color!r}')
    try:
        c_ = [float(v) for v in np.asarray(color, np.float64).ravel()]
    except (TypeError, ValueError):
        c_ = []
    if len(c_) != 3 or np.ndim(color) != 1:
        raise ValueError(f'палитра: замес «{name}» — одна краска (r, g, b) 0–255, а не {color!r} (смесь двух замесов — '
                         'списком имён в мазке)')
    if not all(-1e-9 <= v <= 255.0 + 1e-9 for v in c_):
        raise ValueError(f'палитра: замес «{name}» — sRGB 0–255, а не {tuple(c_)}')
    return Mix(c_, getattr(color, 'kind', 'opaque'), name)


def nearest(name, names, n=3):
    """Имена палитры, похожие на имя (для ошибки)."""
    names = list(names)
    b_ = difflib.get_close_matches(str(name), names, n=n, cutoff=0.4)
    if not b_:
        b_ = [and_ for and_ in names if str(name).split()[0] in and_][:n] if str(name).split() else []
    return b_


class Nomix(KeyError):
    """Имени нет в палитре холста (KeyError с ближайшими именами)."""
    def __str__(self):
        return str(self.args[0])


def from_file(e, h_):
    """`НетЗамеса` у холста из `Холст.загрузить`: сказать, из какого `.npz` взята палитра (её замесы — какими были при
    `сохранить`; новые имена из скрипта там не появятся)."""
    from_where = h_.__dict__.get('_loaded_from')
    if not from_where:
        return e
    return Nomix(f'{e}; палитра взята из {from_where} — какой была при сохранить; новые замесы — х.палитра({{…}}) после загрузки')


def _no(name, mixes):
    b_ = nearest(name, mixes)
    if not mixes:
        return Nomix(f'палитра: замеса «{name}» нет — палитра пуста (х.палитра({{имя: цвет}}), черновик — '
                         'х.палитра_с(область, образец, n))')
    return Nomix(f'палитра: замеса «{name}» нет' + (f'; ближайшие: {", ".join(repr(and_) for and_ in b_)}' if b_ else '')
                     + f' (в палитре {len(mixes)}: х.палитра)')


def is_names(color):
    """В цвете мазка есть имя замеса (строка или список с именами)."""
    if isinstance(color, str):
        return True
    if isinstance(color, (list, tuple)) and not isinstance(color, Paint):
        for eh in color:
            if isinstance(eh, str) or (isinstance(eh, (list, tuple)) and len(eh) == 2 and isinstance(eh[0], str)):
                return True
    return False


def allow(color, mixes):
    """Цвет мазка с именами замесов -> тот же цвет замесами (`Замес`); без имён — как есть (тот же объект)."""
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


def imena_cveta(color):
    """Имя замеса одной краски (str), список имён набора по краскам (None — краска без имени) или None — имён нет."""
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
    """Повтор: цвет строки мазка или набора с "swatch" — замесы палитры повтора по имени; доли и краски без имени — из
    строки (`цвет` — то, что прочёл `повтор._цвет`)."""
    names = z_.get('swatch')
    if names is None:
        return color
    if isinstance(names, str):
        if names not in mixes:
            raise _no(names, mixes)
        return mixes[names]
    if not isinstance(color, list) or len(color) != len(names):
        raise ValueError(f'"swatch" списком — по имени (или null) на каждую краску "colors" ({len(names)} имён)')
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
    """`х.палитра`: замесы холста по имени. `х.палитра({имя: цвет, …})` — завести или поправить разом (строки журнала),
    `добавить(имя, цвет)` — один, `х.палитра['name']` — `Замес` (годится в `мазок`, `к.набрать`), `набрать(к, имя
    или [имена])` — кисть набирает замес; `имена`, `len`, `in`; `print(х.палитра)` — таблица: имя, rgb, L C h."""

    def __init__(self, canvas):
        self._h_ = canvas

    @property
    def _mixes(self):
        return self._h_.__dict__.setdefault('_mixes', {})

    def __call__(self, mixes, stage=None, subject=None):
        if not isinstance(mixes, dict):
            raise ValueError('палитра: замесы — словарь {имя: цвет}')
        ready = [mix(name, c_) for name, c_ in mixes.items()]     # сперва все проверены: кривой — ни один не заведён
        for z_ in ready:
            self._start(z_, stage, subject)
        return self

    def add(self, name, color, stage=None, subject=None):
        """Завести замес или поправить: строка журнала {"palette": имя, "color": …}; мазки после неё — новым цветом,
        легшие раньше — прежним (повтор берёт цвет из строки выше мазка)."""
        self._start(mix(name, color), stage, subject)
        return self._mixes[str(name)]

    def _start(self, z_, stage, subject):
        h_ = self._h_
        self._mixes[z_.name] = z_          # мазки, принятые раньше, уже взяли свой цвет: досчитывать их не нужно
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
        """`кисть.набрать` именем замеса или списком имён (набор); количество (Д-1) — доля полной кисти, краска живая
        (то же — `х.набрать(кисть, цвет, количество)`)."""
        if isinstance(amount, str):       # прежний вызов: третий довод был раскладкой
            amount, layout = None, amount
        try:
            color = allow(color, self._mixes)
        except Nomix as e:
            raise from_file(e, self._h_) from None
        return brush.pick(color, amount, layout)

    def __repr__(self):
        if not self._mixes:
            return 'палитра пуста: х.палитра({имя: цвет}); черновик по образцу — х.палитра_с(область, образец, n)'
        from .eye import lch
        with_ = [f'палитра: {len(self._mixes)} замесов']
        for name, z_ in self._mixes.items():
            L, C, h = lch(np.asarray(tuple(z_)))
            kind = '' if z_.kind == 'opaque' else f', {z_.kind}'
            with_.append(f'  {name}: ({", ".join(_number_line(round(v, 2)) for v in z_)}) L {L:.0f} C {C:.3f} h {h:.0f}{kind}')
        return '\n'.join(with_)

    __str__ = __repr__


# ---------------------------------------------------------------- черновик по образцу

WEIGHT_L = 1.0          # светлота серой шкалы / 255 против a, b OKLab: тон и оттенок поровну
POINTS = 40000        # образец для счёта — не больше стольких пикселей (уменьшен средним)
ITERATIONS = 40


class Draft(dict):
    """Ответ `палитра_с`: словарь «имя → (r, g, b)», светлые первыми (замеса, которому в образце не досталось площади, —
    нет: замесов бывает меньше n); `доли` — доля площади области у каждого,
    `замощение` — (В, Ш, 3) образец области, где каждый пиксель — ближайший замес, `прищур_dL` — средняя разность
    тона образца и замощения в прищуре (как `х.виды`), L; `лист` — uint8 «образец | замощение | плашки» (`путь` —
    PNG). В палитру — `х.палитра(ч)` или своей правкой."""

    def __repr__(self):
        from .eye import lch
        with_ = [f'черновик палитры: {len(self)} замесов, замощение образца в прищуре |dL| {self.squint_dL:.1f}'.replace('.', ',')]
        for name, c_ in self.items():
            L, C, h = lch(np.asarray(c_, np.float64))
            with_.append(f'  {name!r}: {tuple(c_)},  L {L:.0f} C {C:.3f} h {h:.0f}, площадь {100 * self.shares[name]:.0f} %')
        return '\n'.join(with_)

    __str__ = __repr__


_TONE = ((20, 'red'), (45, 'orange'), (75, 'ochre'), (110, 'yellow'), (165, 'green'), (215, 'turquoise'),
         (290, 'blue'), (335, 'violet'), (361, 'red'))


def imya_cveta(rgb):
    """Имя по тону и оттенку: «тёмный серо-синий 54» (число — L серой шкалы)."""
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
    """L прищура, как у `х.виды`: светлота, трижды размытая на ~1/120 длинной стороны."""
    from .eye import oklab, _L, _blur
    L = _L(oklab(rgb)[..., 0])
    r = max(1, int(round(max(L.shape) / 120)))
    for _ in range(3):
        L = _blur(L, r)
    return L


def _to_points(rgb):
    """sRGB -> точки кластеров: L серой шкалы / 255 (весом `ВЕС_L`), a, b OKLab."""
    from .eye import oklab, _L
    lab = oklab(rgb)
    return np.concatenate([_L(lab[..., :1]) / 255.0 * WEIGHT_L, lab[..., 1:]], -1)


def clusters(p, n, iterations=ITERATIONS):
    """k средних по точкам `_в_точки` (N, 3); начало — n ступеней светлоты поровну от p1 до p99 (не по площади: светлое
    и тёмное пятно малой площади получают свой центр); пустой кластер берёт точку, дальнюю от своих центров. Ответ —
    центры (n, 3), номер центра каждой точки."""
    L = p[:, 0]
    lo, hi = np.percentile(L, [1, 99])
    grade_count = lo + (hi - lo) * (np.arange(n) + 0.5) / n
    c_ = np.empty((n, 3))
    for k, s in enumerate(grade_count):                    # центр ступени — средняя точка у этой светлоты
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
    """Черновик палитры: n замесов по картинке образца (sRGB 0–255 (В, Ш, 3)) — `Черновик`. Ничего не заводит."""
    from .eye import oklab, _blur
    a = np.asarray(sample, np.float64)[..., :3]
    n = int(n)
    if a.ndim != 3 or a.shape[0] < 2 or a.shape[1] < 2:
        raise ValueError(f'палитра_с: образец — картинка (В, Ш, 3), а не {a.shape}')
    if not 1 <= n <= 64:
        raise ValueError(f'палитра_с: n — от 1 до 64 замесов, а не {n}')
    k = max(1, int(math.ceil(math.sqrt(a.shape[0] * a.shape[1] / POINTS))))
    m_ = _reduce(a, k)
    r = max(1, int(round(max(m_.shape[:2]) / 240)))      # мелкий шум не делает замеса: размыто вчетверо слабее прищура
    m_ = np.stack([_blur(m_[..., i], r) for i in range(3)], -1)
    centres, _ = clusters(_to_points(m_).reshape(-1, 3), min(n, m_.shape[0] * m_.shape[1]))
    rgb = _to_rgb(centres)
    t_c = _to_points(rgb.astype(np.float64))
    j = np.empty(a.shape[:2], np.intp)
    for y0 in range(0, a.shape[0], 256):                # ближайший замес каждому пикселю образца — кусками
        j[y0:y0 + 256] = ((_to_points(a[y0:y0 + 256])[..., None, :] - t_c) ** 2).sum(-1).argmin(-1)
    shares = np.bincount(j.ravel(), minlength=len(rgb)) / j.size
    poryadok = sorted(range(len(rgb)), key=lambda i: -float(oklab(rgb[i].astype(np.float64))[0]))
    ch_ = Draft()
    ch_.shares = {}
    for i in poryadok:
        if shares[i] <= 0 and len(ch_) >= 1:
            continue
        name = imya_cveta(rgb[i])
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
    """uint8: образец 1:1 | замощение замесами 1:1 | плашки замесов высотой по площади (не уже 18 px) с именем."""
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


# ---------------------------------------------------------------- кисть.набрать с именем
def _wrap_pick():
    """`к.набрать('name')` — ValueError словами (имя знает холст). Обёртка здесь, а не в `инструмент.py`: тот входит в
    хеш физики калибровки (`калибровка._ФИЗИКА`), правка его кода сделала бы таблицы чужими."""
    import functools
    from .tool import Brush
    previous = Brush.pick
    if getattr(previous, '_palette', False):
        return

    @functools.wraps(previous)
    def pick(self, color, amount=None, layout='bands'):
        if is_names(color):
            raise ValueError(f'набрать: имя замеса {color!r} — у холста: х.набрать(к, имя или [имена][, количество]) или '
                             'k_.pick(h_.palette[name])')
        return previous(self, color, amount, layout)
    pick._palette = True
    Brush.pick = pick


_wrap_pick()
