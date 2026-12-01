"""Мастихин: пять проб ножа на чистом холсте. Лист проб инструмента, не кусок картины.

    python3 примеры/нож.py [папка]        # из папки «движок»; пишет нож.png и печатает мерки

Холст 8 px/мм, нож 5,5 мм (44 px). Пробы слева направо:
1. `плоскость` — нож с краской по голому грунту: гладкая лента, валики по бокам, ком там, где нож оторван;
2. `размазать` — нож без краски (`нагрузка=0`, цвет `None`) поперёк двух сырых пастозных ходов, нажим 0,8: сырое срезано
   до тонкой плёнки и протянуто по ходу, краски в слое столько же;
3. `по_сухому` — те же ходы высушены, нож с краской поперёк: нажим 0,3 садит краску на вершины, 0,95 оставляет в низинах;
4. `срезать` — нож без краски с нажимом 1 по толстому сырому: слой снят до следа, краска ушла на нож (`о.на_ноже`);
5. `ребро` — `касание=0`: с краской — линия-валик, без краски по сырому — борозда с валиками.
Импорт ничего не кладёт: `from примеры.нож import плоскость, размазать, по_сухому, срезать, ребро` (из «движок»)."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # папка «движок»

import numpy as np

from brush import Canvas, Brush, gesture

PRESETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'presets')
GROUND = (150, 141, 126)
RED, BLUE, LIGHT, OCHRE = (200, 60, 40), (40, 70, 160), (240, 235, 220), (210, 190, 150)


def _knife(**fields):
    return Brush.from_file(os.path.join(PRESETS, 'palette_knife.json'), **fields)


def _canvas(sh_=400, in_=200, px=8.0):
    h_ = Canvas(sh_, in_, ground=GROUND, px_on_mm=px)
    h_.measure = False
    return h_


def _dva_hoda(h_, dry=False):
    """Два пастозных хода щетиной — что нож размазывает или по чему идёт."""
    k_ = Brush.from_file(os.path.join(PRESETS, 'flat.json'), width=40)
    for j, (y, c_) in enumerate(((60, RED), (140, BLUE))):
        h_.stroke(gesture([[30, y], [370, y + 3]], 40, 'stop', seed=30 + j, pressure=0.7), c_, k_, load=0.9)
        k_.wipe()
    if dry:
        h_.dry(1.0)


def plane(load=0.6, pressure=0.7, px=8.0):
    """Нож с краской по голому грунту. Ответ — холст."""
    k = px / 8.0
    h_ = _canvas(int(400 * k), int(120 * k), px)
    h_.stroke(gesture([[40 * k, 60 * k], [360 * k, 60 * k]], 44 * k, 'lift', seed=10, pressure=pressure), OCHRE, _knife(width=44 * k), load=load)
    return h_


def smear(pressure=0.8):
    """Нож без краски поперёк двух сырых пастозных ходов. Ответ — холст и толщина слоя до хода ножа."""
    h_ = _canvas()
    _dva_hoda(h_)
    until = np.array(h_.layers['base'].thickness[0:200, 0:400], np.float64)
    h_.stroke(gesture([[200, 20], [205, 185]], 44, 'lift', seed=40, pressure=pressure), None, _knife(), load=0)
    return h_, until


def along_dry(pressure=0.5, load=0.3):
    """Нож с краской поперёк двух высохших пастозных ходов. Ответ — холст и толщина слоя до хода ножа."""
    h_ = _canvas()
    _dva_hoda(h_, dry=True)
    until = np.array(h_.layers['base'].thickness[0:200, 0:400], np.float64)
    h_.stroke(gesture([[200, 20], [205, 185]], 44, 'stop', seed=40, pressure=pressure), LIGHT, _knife(), load=load)
    return h_, until


def cut(pressure=1.0):
    """Нож без краски с полным нажимом по толстому сырому слою. Ответ — холст, толщина до и ответ мазка ножа."""
    h_ = _canvas()
    h_.stroke(gesture([[30, 100], [370, 103]], 120, 'stop', seed=50, pressure=0.8), RED,
            Brush.from_file(os.path.join(PRESETS, 'flat.json'), width=60), load=1.0)
    until = np.array(h_.layers['base'].thickness[0:200, 0:400], np.float64)
    h_.measure = True
    resp_ = h_.stroke(gesture([[120, 30], [280, 170]], 44, 'stop', seed=60, pressure=pressure), None, _knife(), load=0)
    return h_, until, resp_


def rib():
    """Ребро ножа (`касание=0`): с краской по грунту и сырому, без краски по сырому. Ответ — холст и толщина до ножа."""
    h_ = _canvas()
    h_.stroke(gesture([[30, 100], [370, 103]], 120, 'stop', seed=50, pressure=0.8), RED,
            Brush.from_file(os.path.join(PRESETS, 'flat.json'), width=60), load=1.0)
    until = np.array(h_.layers['base'].thickness[0:200, 0:400], np.float64)
    h_.stroke(gesture([[120, 20], [120, 180]], 44, 'stop', seed=41, pressure=0.6), LIGHT, _knife(), load=0.6, touch=0)
    h_.stroke(gesture([[280, 40], [280, 160]], 44, 'stop', seed=42, pressure=0.8), None, _knife(), load=0, touch=0)
    return h_, until


def _frame(h_):
    k_ = h_.picture(surface='semi_matte')
    return (np.clip(np.where(k_ <= 0.0031308, k_ * 12.92, 1.055 * np.power(np.maximum(k_, 1e-9), 1 / 2.4) - 0.055), 0, 1) * 255 + 0.5).astype(np.uint8)


if __name__ == '__main__':
    from PIL import Image
    dest = sys.argv[1] if len(sys.argv) > 1 else '.'
    frames = []
    h_ = plane()
    h = np.asarray(h_.layers['base'].thickness)
    print(f'плоскость: плёнка {np.median(h[40:80, 100:300]):.2f}, валик у бока {h[30:50, 150].max():.2f}, ком на отрыве {h[60, 300:390].max():.2f}')
    frames.append(np.pad(_frame(h_), ((40, 40), (0, 0), (0, 0)), constant_values=255))
    h_, until = smear()
    h = np.asarray(h_.layers['base'].thickness)
    print(f'размазать: объём {until.sum():.0f} → {h.sum():.0f}; под ножом на ходе {until[60, 190:215].mean():.2f} → {h[60, 190:215].mean():.2f}; в щели между ходами {h[100, 190:215].mean():.2f}')
    frames.append(_frame(h_))
    for pressure in (0.3, 0.95):
        h_, until = along_dry(pressure)
        h = np.asarray(h_.layers['base'].thickness)
        print(f'по сухому, нажим {pressure}: покрыто новым на ходе {float(((h - until)[45:75, 185:220] > 0.05).mean()):.2f}; наименьший прирост {float((h - until).min()):.3f}')
        frames.append(_frame(h_))
    h_, until, resp_ = cut()
    print(f'срезать: объём {until.sum():.0f} → {np.asarray(h_.layers["base"].thickness).sum():.0f}; {resp_}')
    frames.append(_frame(h_))
    h_, until = rib()
    frames.append(_frame(h_))
    Image.fromarray(np.concatenate([np.pad(k, ((0, 0), (0, 6), (0, 0)), constant_values=255) for k in frames], 1)).save(os.path.join(dest, 'knife.png'))
