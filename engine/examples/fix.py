"""Правка высохшей краски: «прижать» и «размочить» на чистом холсте (М-3). Лист проб инструмента, не кусок картины.

    python3 примеры/правка.py [папка]      # из папки «движок»; пишет правка.png и печатает мерки

Холст 8 px/мм. Две пробы:
1. `срезать_вал` — пастозный ход высушен; мастихин плашмя поперёк него, нажим 1, два хода (`х.прижать`): гребни под
   ножом срезаны до тела мазка — ровная площадка с кромкой от ножа, цвет тот же, срезанное ушло на нож;
2. `смягчить_границу` — два цвета встык высушены: растушёвка их не берёт; `х.размочить(1.0, область=…)` — и та же
   растушёвка вытертой мягкой кистью вяжет границу, как сырую.
Импорт ничего не кладёт: `from примеры.правка import срезать_вал, смягчить_границу` (из «движок»)."""
import os
import sys
import warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # папка «движок»

import numpy as np

from brush import Canvas, Brush, gesture

PRESETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'presets')
GROUND = (150, 141, 126)


def _brush(name, **fields):
    return Brush.from_file(os.path.join(PRESETS, name + '.json'), **fields)


def _canvas():
    h_ = Canvas(400, 200, ground=GROUND, px_on_mm=8.0)
    h_.measure = False
    return h_


def cut_ridge(stroke_count=2, depth=None):
    """Ответ: (холст, гребни до, гребни после, [ответы `Прижато`]); гребни — p99 − медиана рельефа под ножом, h."""
    h_ = _canvas()
    h_.stroke(gesture([[30, 100], [370, 103]], 120, 'stop', seed=50, pressure=0.8), (200, 60, 40), _brush('flat', width=60), load=1.0)
    h_.dry(1.0)
    ridges = lambda: float(np.percentile(h_.relief(70, 130, 180, 220), 99) - np.median(h_.relief(70, 130, 180, 220)))   # noqa: E731
    until = ridges()
    knife = _brush('palette_knife')
    responses = [h_.press(gesture([[200, 30], [205, 170]], 44, 'lift', seed=60 + k, pressure=1.0), knife, depth=depth) for k in range(stroke_count)]
    return h_, until, ridges(), responses


def soften_border(soften=True):
    """Ответ: (холст, наибольший шаг тона на px поперёк границы в долях перепада): сухая ~0,8, размоченная ~0,2."""
    h_ = _canvas()
    k_ = _brush('flat', width=60)
    h_.stroke(gesture([[30, 70], [370, 70]], 60, 'stop', seed=5, pressure=0.8), (40, 70, 160), k_, load='normal')
    k_.wipe()
    h_.stroke(gesture([[30, 128], [370, 128]], 60, 'stop', seed=6, pressure=0.8), (220, 190, 60), k_, load='normal')
    h_.dry(1.0)
    if soften:
        h_.soften(1.0, region=(100, 60, 300, 140))
    m_ = _brush('soft', width=40)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')                      # по сухому растушёвка пуста — `ПустойМазок`
        for i, x in enumerate(range(120, 290, 14)):
            h_.stroke(gesture([[x, 75 if i % 2 else 125], [x + 6, 125 if i % 2 else 75]], 40, 'lift', seed=20 + i, pressure=0.6), None, m_, load=0)
    L = np.asarray(h_.picture(light=False), float)[80:120, 150:250].mean(axis=(1, 2))
    return h_, float(np.abs(np.diff(L)).max() / abs(L[-1] - L[0]))


if __name__ == '__main__':
    folder = sys.argv[1] if len(sys.argv) > 1 else '.'
    h_, until, after, responses = cut_ridge()
    print(f'прижать: гребни под ножом {until:.2f} → {after:.2f} h')
    for resp_ in responses:
        print('  ', resp_)
    h_.png(os.path.join(folder, 'fix.png'))
    for word, wet in (('dry', False), ('soaked', True)):
        print(f'граница {word}: шаг тона {soften_border(wet)[1]:.2f} перепада на px')
