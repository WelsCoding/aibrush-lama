"""Растушёвка за край краски слоя (З-1): вытертая мягкая кисть идёт из сырого пятна своего слоя на пустое место слоя
и обратно. Лист проб кисти, не кусок картины.

    python3 примеры/за_край.py [папка]   # из папки «движок»: кропы ×4 до и после, числа в окно

Холст 460×220. Слой «низ» — светлые ходы `плоская` 100, высушен. Слой «пятно» — одна светлая краска `мягкая` 48,
стоячими ходами: плотно у x 40–110 (нагрузка 0,4), дальше плёнка сходит на нет (0,2 → 0,08 → 0,02, до x ≈ 215) — край
без шва, как у второго сеанса по сухому. Растушёвка — `мягкая` 48, `нагрузка=0`, цвет `None`, нажим 0,45, `'подъём'`:
ходы через 14 px, чётные — из пятна за край (x 70 → 430), нечётные — с пустого места в пятно (430 → 70).

Что должно быть (и что мерит `мерка`): вне краски слоя ход не делает ничего — нижний слой тот же, в слое «пятно» там
пусто; в самой краске слоя нет цвета темнее её самой — у слоя одна краска, тёмному взяться неоткуда. До З-1 было
иначе: за краем краски ложилась плёнка без цвета (серое на светлом), а ход, входящий в пятно с пустого места, вёл
в светлое серые хвосты.
Импорт ничего не кладёт: `from примеры.за_край import лист, мерка` (из «движок»)."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # папка «движок»

import numpy as np

from brush import Canvas, Brush, gesture

PRESETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'presets')
GROUND = (166, 146, 129)
LOW, PAINT = (243, 240, 235), (255, 255, 251)
SH_, V_ = 460, 220
OUTSIDE = (320, 20, 440, 200)        # область, где краски слоя «пятно» нет: дальше двух ширин кисти от края пятна
V_KRASKE = (40, 30, 200, 190)    # область пятна с его сходящим краем


def blot(h_, seed=0):
    """Высохший светлый «низ» и сырое пятно слоя «пятно», сходящее на нет к x ≈ 215."""
    pl = Brush.from_file(os.path.join(PRESETS, 'flat.json'), width=100)
    for i, y in enumerate(range(20, V_ + 40, 60)):
        h_.stroke(gesture([[-40, y], [SH_ + 40, y]], 100, 'stop', seed=seed + i, pressure=0.7), LOW, pl.with_(), layer='low_side', load=0.6)
    h_.dry(1.0)
    mg = Brush.from_file(os.path.join(PRESETS, 'soft.json'), width=48)
    n = 0
    for x, load_at in ((40, 0.4), (75, 0.4), (110, 0.4), (140, 0.2), (165, 0.08), (190, 0.02)):
        for y0 in (15, 110):
            h_.stroke(gesture([[x, y0], [x, y0 + 95]], 48, 'stop', seed=seed + 100 + n, pressure=0.5), PAINT, mg.with_(), layer='blot', load=load_at)
            n += 1
    return mg


def blend(h_, mg, seed=0):
    """Вытертая мягкая 48 поперёк края пятна: из краски на пустое место слоя и обратно."""
    for j, y in enumerate(range(30, V_ - 20, 14)):
        a, b = (70, 430) if j % 2 == 0 else (430, 70)
        h_.stroke(gesture([[a, y], [b, y]], 48, 'lift', seed=seed + 300 + j, pressure=0.45), None, mg.with_(), layer='blot', load=0)


def _state(h_):
    """Картинка (серое sRGB, без света) и поля слоя «пятно» — для мерки."""
    x0, y0, x1, y1 = V_KRASKE
    sl = h_.layers['blot']
    return dict(kind=np.asarray(h_.view(light=False), dtype=np.float64).mean(axis=2),
                color=np.array(sl.color)[y0:y1, x0:x1].mean(axis=2), coverage=np.array(sl.coverage),
                thickness=np.array(sl.thickness))


def measure(until, after):
    """Что сделала растушёвка: вне краски слоя — среднее |ΔL| картинки (серое sRGB 0–255), наибольшее потемнение
    пикселя, пиксели слоя с плёнкой; в краске слоя — самый тёмный цвет плёнки, что кроет (покрытие ≥ 0,3; линейный
    свет 0–1), до и после, и пиксели с тёмной плёнкой (цвет ниже 0,6 при покрытии ≥ 0,01)."""
    x0, y0, x1, y1 = OUTSIDE
    d = (after['kind'] - until['kind'])[y0:y1, x0:x1]
    a0, b0, a1, b1 = V_KRASKE
    def dark(with_):
        A = with_['coverage'][b0:b1, a0:a1]
        return float(with_['color'][A >= 0.3].min()), int(((with_['color'] < 0.6) & (A >= 0.01)).sum())
    return dict(outside_dL=float(np.abs(d).mean()), outside_darker=float(-d.min()),
                outside_film=int((after['thickness'][y0:y1, x0:x1] > 0).sum()),
                color_to=dark(until)[0], color_after=dark(after)[0], dark_to=dark(until)[1], dark_after=dark(after)[1])


def sheet(seed=0, cores=1, journal=None):
    """Холст с пятном и растушёвкой за край. Ответ — (холст, мерка)."""
    h_ = Canvas(SH_, V_, ground=GROUND, px_on_mm=8.0, cores=cores, journal=journal)
    mg = blot(h_, seed)
    until = _state(h_)
    blend(h_, mg, seed)
    return h_, measure(until, _state(h_)), until


if __name__ == '__main__':
    dest = next((a for a in sys.argv[1:] if not a.startswith('--')), '.')
    os.makedirs(dest, exist_ok=True)
    for seed in (0, 1000, 2000):
        h_, m_, _ = sheet(seed)
        print(f"сид {seed}: вне краски слоя |ΔL| {m_['outside_dL']:.2f}, темнее всего на {m_['outside_darker']:.1f}, пикселей с плёнкой {m_['outside_film']}; "
              f"в краске: самый тёмный цвет {m_['color_to']:.3f} → {m_['color_after']:.3f}, тёмной плёнки {m_['dark_to']} → {m_['dark_after']} px")
        if seed == 0:
            h_.view((120, 30, 270, 180), 4, light=False, path=os.path.join(dest, 'beyond_edge_x4.png'))
            h_.view((0, 0, SH_, V_), 2, light=False, path=os.path.join(dest, 'beyond_edge.png'))
