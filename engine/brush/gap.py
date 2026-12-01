"""v4, 3д (Б-3): карта просвета — какая доля грунта или нижнего слоя видна сквозь краску, по пикселю; дыры списком.

Только читает: холст, кисти, сиды и журнал не меняются. Счёт — тот же, что у `Холст.картинка`: слой кладётся на то,
что под ним, как `к = к · пропуск; к = к + (цвет − к) · покрытие`, — значит, свет того, что лежит под слоем, доходит
до глаза долей `(1 − покрытие) · пропуск`, а сквозь несколько слоёв — произведением этих долей. Это и есть карта:
1 — видно только нижнее (краски нет), 0 — нижнее закрыто целиком. `пропуск` (не кроющая краска: лессировка, вуаль)
трёхцветный — берётся его яркость (вес каналов линейного света 0,2126, 0,7152, 0,0722).

`слой=None` — сквозь все слои, видно грунт; `слой='meadow'` — сквозь этот слой и все выше: видно то, что лежит под
ним. Дыра — связное (8 соседей) место, где карта не ниже `порог`, площадью от `площадь` px.
"""
import numpy as np

BRIGHTNESS = np.array([0.2126, 0.7152, 0.0722], np.float32)


class Gap:
    """Ответ `х.просвет`: `.карта` — float32 (В, Ш) области, 0–1; `.дыры` — список словарей по убыванию площади:
    'frame' (x0, y0, x1, y1 холста), 'centre' (x, y), 'area' px, 'gap' (среднее карты в дыре), 'at_edge' (дыра
    касается края области — может быть просто краем зоны); `.сводка` — 'gap' (среднее карты), 'share' (доля
    пикселей от порога), 'holes', 'в дырах' px, 'through' (слои), 'visible' ('ground' или имя слоя под ними), 'threshold',
    'area', 'area_'; `.лист` — uint8 «холст | карта» с рамками дыр (`путь` — PNG)."""
    __slots__ = ('map_', 'holes', 'summary', 'region', '_sheet')

    def __getitem__(self, key):
        return self.summary[key]

    @property
    def sheet(self):
        return self._sheet() if callable(self._sheet) else self._sheet

    def __repr__(self):
        with_ = self.summary
        return (f'Gap({with_["region"]}: видно {with_["visible"]} {with_["gap_map"]:.3f} в среднем, от {with_["threshold"]} — '
                f'{with_["share"]:.3f} места, дыр {with_["hole_count"]}' +
                (f', крупная {self.holes[0]["area"]} px у {self.holes[0]["center"]})' if self.holes else ')'))


def map_(h_, region=None, layer=None):
    """Карта просвета области (float32 (В, Ш)) и слои, сквозь которые она взята, и что под ними видно."""
    from .eye import _frame
    h_.compute()
    x0, y0, x1, y1 = _frame(h_, region)
    names = list(h_.layers)
    if layer is not None and layer not in names:
        raise KeyError(f'просвет: слоя {layer!r} нет (слои снизу вверх: {names})')
    through = names[names.index(layer):] if layer is not None else names
    visible = 'ground' if layer is None or names.index(layer) == 0 else f'под «{layer}»'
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
    """Б-3: карта просвета области и дыры. Подробно — модуль и `Просвет`."""
    from scipy import ndimage
    from .eye import without_layers
    if not 0.0 < threshold <= 1.0:
        raise ValueError('просвет: порог — от 0 (не включая) до 1')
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
                'в дырах': int(sum(d_['area'] for d_ in holes)), 'through': through, 'visible': visible, 'threshold': threshold,
                'area': area, 'region': frame}
    p_._sheet = lambda: _sheet(h_, p_, scale, None)
    if path is not None:
        p_._sheet = _sheet(h_, p_, scale, path)
    return p_


def _sheet(h_, p_, scale, path):
    """«холст | карта»: карта серым (белое — видно нижнее), рамки дыр красным — на обеих половинах."""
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
    signatures = [f'холст {p_.region}, ×{scale}',
               f'просвет: видно {with_["visible"]} (белое) · среднее {with_["gap_map"]:.3f} · дыр {with_["hole_count"]}'.replace('.', ',')]
    return sheet_panels(panels, signatures, path)
