"""«Кисть» — движок масляного мазка, версия 3: считает каждый волосок и пишет пиксели сам."""
from .canvas import Canvas, Layer
from .hints import Hint
from .brush import Brush, path_with_pressure, gesture, pressure_along, sections_touches, polyline, jab, LOADS
from .paint import mix, mix_srgb, Paint, KINDS, MEDIUM
from .eye import color, lch, lightness, hex_, difference_colors
from . import palette as _palette     # М-1: `к.набрать('имя')` — ошибка словами (`палитра._обернуть_набрать`)
from .enough import enough as _enough
Brush.enough = _enough    # О-1: `к.хватит(…)` — здесь, а не в `инструмент.py`: прогноз, а не физика (хеш таблиц тот же)


def load_for(brush, coverage=None, pressure=0.6, kind=None, thinner=None, thickness=None, px_on_mm=None, color=None,
                length=None):
    """5е, 5е-2 (В-2): нагрузка под покрытие или толщину одиночного хода по сухому — по таблице; не кроющей краске нужен
    `цвет=`. Подробно — `кисть.калибровка.нагрузка_для`, справочник «Калибровка покрытия». О-1: у кисти с живой краской
    (`к.набрать(цвет, количество)`) ответ — то же число с полями `.хватит_мм` (на сколько мм пути хватит остатка этой
    нагрузкой и нажимом — `к.хватит`), `.хватит` (весь ответ) и, с `длина=` (мм хода), `.на_ход` (True — хватит);
    px холста — `px_на_мм` (без него 8). У кисти без живой краски — прежнее число, как было."""
    from .calibration import load_for as n_
    from .enough import with_remainder
    from .hints import function_taken
    function_taken('load_for')
    response = n_(brush, coverage=coverage, pressure=pressure, kind=kind, thinner=thinner, thickness=thickness, px_on_mm=px_on_mm,
              color=color)
    return with_remainder(response, brush, pressure, thinner, px_on_mm, length)


def along_table(brush, load, pressure=0.6, kind=None, thinner=None, px_on_mm=None, color=None):
    """5е, 5е-2 (В-1): что даст нагрузка одиночным ходом по сухому — покрытие, толщина, доля, разброс — по таблице; не
    кроющей краске нужен `цвет=`. Подробно — `кисть.калибровка.по_таблице`."""
    from .calibration import along_table as p_
    return p_(brush, load, pressure=pressure, kind=kind, thinner=thinner, px_on_mm=px_on_mm, color=color)


def plan_coverage(brush, coverage, step_rows=0.8, drying=False, pressure=0.6, kind=None, thinner=None, color=None,
                  px_on_mm=None, passes=None, length=None):
    """В-3: сколько проходов серии параллельных рядов и какая нагрузка дадут покрытие — по таблице одиночного хода и
    закону накопления; ничего не кладёт. Подробно — `кисть.ряды.план_покрытия`, справочник «Калибровка покрытия».
    О-1: у кисти с живой краской в ответе ещё 'хватит_мм' (путь остатка нагрузкой плана — `к.хватит`), 'хватит' и, с
    `длина=` (мм ряда), 'рядов_до_добора'; px холста — `px_на_мм` (без него 8). Без живой краски — ответ прежний."""
    from .rows import plan_coverage as p_
    from .enough import with_remainder
    response = p_(brush, coverage, step_rows=step_rows, drying=drying, pressure=pressure, kind=kind, thinner=thinner, color=color,
              px_on_mm=px_on_mm, passes=passes)
    return with_remainder(response, brush, pressure, thinner, px_on_mm, length, plan=True)



def grooves_for(brush, σ=None, load=None, pressure=0.6, kind=None, thinner=None, even_const=None, force=None, color=None,
                light=True, px_on_mm=None):
    """В-5: σ и размах борозд одного хода (`х.борозды`, со светом и без) до кладки — по таблице фактуры; с σ= —
    нагрузка (или `ровно`, разбавитель) под заказ; ничего не кладёт. Подробно — `кисть.фактура.борозды_для`,
    справочник «Борозды числом»."""
    from .texture import grooves_for as b_
    return b_(brush, σ=σ, load=load, pressure=pressure, kind=kind, thinner=thinner, even_const=even_const, force=force,
             color=color, light=light, px_on_mm=px_on_mm)


def blend_for(brush, lies, color=None, share=None, load=None, pressure=None, kind=None, thinner=None, even_const=None,
                 thickness=None, underpainting=None, length=None, canvas=None, px_on_mm=None, layer=None, mix_below=False,
                 lies_in=None):
    """В-4: один ход по лежащей сырой краске числом до кладки — доля тона лежащего в следе, цвет тела следа, `о.сырое`
    и `о.цвет`; с доля= — нагрузка (и нажим) под заказ; слой= и мешать_ниже= — как у мазка (В-4-2); холст модели не трогает. Подробно — `кисть.смешение.смешение_для`,
    справочник «Смешение по сырому числом»."""
    from .blending import blend_for as with_
    from .hints import function_taken
    function_taken('blend_for')
    return with_(brush, lies, color=color, share=share, load=load, pressure=pressure, kind=kind, thinner=thinner,
             even_const=even_const, thickness=thickness, underpainting=underpainting, length=length, canvas=canvas, px_on_mm=px_on_mm,
             layer=layer, mix_below=mix_below, lies_in=lies_in)


def edge_for(brush, border_mm=None, load=None, pressure=None, along_wet=None, canvas=None, spot=None, layer=None,
             field=True, length=None, px_on_mm=None, thinner=None, color=None):
    """К-5: край одного хода (`о.край`: кайма в мм и px, рваность, слово) до кладки — прогноз с нагрузкой и нажимом;
    с кайма_мм= — нагрузка, нажим и, если нужно, поле `кайма` кисти под заказ; по сухому и по сырому; ничего не
    кладёт. Подробно — `кисть.край.край_для`, справочник «Край числом»."""
    from .edge import edge_for as k_
    return k_(brush, border_mm=border_mm, load=load, pressure=pressure, along_wet=along_wet, canvas=canvas, spot=spot,
             layer=layer, field=field, length=length, px_on_mm=px_on_mm, thinner=thinner, color=color)


def limit_lightness(brush, color, underlayer, load=None, pressure=0.6, passes=1, wet=False, L=None, light=False,
                    px_on_mm=None, limit=False):
    """З-2 (В-6): L поля плотных рядов краски этой кистью по подложке — до кладки, живым стендом (16 полей: среднее,
    разброс поля, ошибка среднего); с предел=True — и предел (светлее у светлой, темнее у тёмной не выйдет); с L= —
    нагрузка и проходы под заказ или `ValueError` с ближайшим. Подробно — `кисть.предел.предел_светлоты`, справочник
    «Калибровка покрытия», «Предел светлоты»."""
    from .limit import limit_lightness as p_
    return p_(brush, color, underlayer, load=load, pressure=pressure, passes=passes, wet=wet, L=L, light=light,
             px_on_mm=px_on_mm, limit=limit)


__all__ = ['Canvas', 'Layer', 'Hint', 'Brush', 'path_with_pressure', 'gesture', 'pressure_along', 'sections_touches', 'polyline', 'jab', 'LOADS', 'mix', 'mix_srgb', 'Paint', 'MEDIUM', 'KINDS', 'color', 'lch', 'lightness', 'hex_', 'difference_colors', 'load_for', 'along_table', 'plan_coverage', 'grooves_for', 'blend_for', 'edge_for', 'limit_lightness']
