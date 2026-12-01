"""Гладкий переход тона по сырому (У-1): два сырых пятна одного слоя и растушёвка стыка вытертой мягкой кистью.
Лист проб кисти, не кусок картины. Замер — `х.переход(…)`: ширина спада 10–90 % и наибольшая ступень L на 8 px.

    python3 примеры/переход.py [папка] [--до]   # из папки «движок»; --до — прежний рецепт (короткие ходы в одну сторону)

Холст 1200×400. Пятна — `плоская` 90, нагрузка 0,6, ряды через 55 px: слева L 75, справа L 90 (C 0,03, h 250), стык
у x = 600 внахлёст на 30 px; правое кладётся справа налево — к стыку, кончая ход на сыром левом. Растушёвка —
`мягкая` 90, `нагрузка=0`, без цвета (кисть вытерта: своей краски нет, пучок заливается лежащей и носит её), нажим 0,35,
`'подъём'`, ряды через 24 px, шесть проходов со сдвигом 5 px; ход 200–500 px, середина хода у стыка ± 80 px, каждый
следующий — в другую сторону, `к.вытереть()` перед каждым. Мерка 18.11, сид примера: переход ~240 px, ступень ~1,6 L;
прежний рецепт (ход 120 px в одну сторону, `'остановка'`, 4 прохода через 12 px) — ~10 px, ступень ~12 L.
Импорт ничего не кладёт: `from примеры.переход import пятна, растушевать` (из «движок»)."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # папка «движок»

import numpy as np

from brush import Canvas, Brush, gesture, color

PRESETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'presets')
GROUND = (150, 141, 126)
DARK, LIGHT = color(75, 0.03, 250), color(90, 0.03, 250)
SH_, V_, SEAM = 1200, 400, 600


def blots(h_, layer='sky'):
    """Два сырых пятна плоской 90 в одном слое, стык у x = СТЫК внахлёст."""
    k_ = Brush.from_file(os.path.join(PRESETS, 'flat.json'), width=90)
    for i, y in enumerate(range(-10, V_ + 60, 55)):
        for j, (a, b, c_) in enumerate(((-80, SEAM + 30, DARK), (SH_ + 80, SEAM - 30, LIGHT))):
            h_.stroke(gesture([[a, y], [(a + b) / 2, y + 2], [b, y]], 90, 'stop', seed=100 + 10 * i + j, pressure=0.65),
                    c_, k_, layer=layer, seed=100 + 10 * i + j, load=0.6)
            k_.wipe()


def blend(h_, layer='sky', width=90, pressure=0.35, lengths=(200, 500), spread=80, passes=6, step=24,
                end='lift', there_here=True, seed=7000):
    """Растушёвка стыка у x = СТЫК вытертой мягкой кистью: ходы поперёк стыка, разной длины и места, туда и обратно.
    Ответ — сколько ходов."""
    k_ = Brush.from_file(os.path.join(PRESETS, 'soft.json'), width=width)
    r = np.random.default_rng(seed)                       # места ходов — от сида примера; мазки — своими сидами
    n = 0
    for p in range(passes):
        for y in np.arange(-20 + (p * 5) % step, V_ + 20, step):
            k_.wipe()
            d_, c = r.uniform(*lengths), SEAM + r.uniform(-spread, spread)
            a, b = c - d_ / 2, c + d_ / 2
            if there_here and n % 2:
                a, b = b, a
            yy = y + r.uniform(-3, 3)
            h_.stroke(gesture([[a, yy], [b, yy + r.uniform(-4, 4)]], width, end, seed=seed + n, pressure=pressure),
                    None, k_, layer=layer, seed=seed + n, load=0)          # без цвета: кисть вытерта
            n += 1
    return n


PREVIOUS = dict(width=48, pressure=0.45, lengths=(120, 120), spread=0, passes=4, step=12, end='stop', there_here=False)


def sheet(previous=False, cores=None, journal=None):
    """Холст с пятнами и растушёвкой. Ответ — (холст, мерка стыка до растушёвки, мерка после)."""
    h_ = Canvas(SH_, V_, ground=GROUND, px_on_mm=8.0, cores=cores, journal=journal)
    blots(h_)
    region = (SEAM - 400, 100, SEAM + 400, 300)          # 200 px по высоте — среднее поперёк
    until = h_.transition(region)
    blend(h_, **(PREVIOUS if previous else {}))
    return h_, until, h_.transition(region)


if __name__ == '__main__':
    dest = next((a for a in sys.argv[1:] if not a.startswith('--')), '.')
    os.makedirs(dest, exist_ok=True)
    h_, until, after = sheet('--until' in sys.argv, journal=os.path.join(dest, 'transition.jsonl'))
    for name, m_ in (('blots', until), ('smudge', after)):
        print(f"{name}: L {m_['L_from']} → {m_['L_to']}, переход 10–90 % {m_['width']} px ({m_['from_10']}–{m_['to_90']}), "
              f"ступень {m_['grade']} L у x {m_['where']}")
    h_.view((SEAM - 300, 0, SEAM + 300, V_), path=os.path.join(dest, 'transition.png'))
