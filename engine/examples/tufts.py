"""Веерная и растрёпанная кисть (К-14б): ход кладёт не полосу, а пучок линий. Лист проб кистей, не кусок картины.

    python3 примеры/пучки.py [папка]   # из папки «движок»: лист 1:1 и кропы ×4, числа в окно

Холст 100×50 мм (800×400 px при 8 px/мм). Левая половина — сухой грунт, правая — сырой слой охры. Верхний ряд —
`веерная`, нижний — `растрёпанная`. В каждой четверти: пять тычков (нажим 0,4–0,9) и десять одинаково заданных
протяжек (та же длина, наклон, нажим и кисть — разные только место и сид).

- у веерной ворс стоит редкими пучками в один ряд, кончики — дугой (`просветы`, `в_пучке`, `веер`): протяжка — линии
  разной длины и толщины, лёгкая рука — только середина веера; тычок — дуга чёрточек;
- у растрёпанной ворс торчит клоками разной длины и жёсткости: протяжка — полосы с просветами, тычок — пятна клоков с голым между ними;
- по сырому линии берут лежащую краску: цвет каждой — свой;
- соседние ходы с тем же вызовом и разными сидами — разные раскладки пучков, а не сдвиг одной картинки.

`серия(имя)` — 30 одинаково заданных ходов кистью пресета на чистом холсте и зеркало однообразия этой серии
(`х.однообразие`): у кисти из пучков длина, ширина и нажим считаются по линиям пучков (в журнале — "lines").
Импорт ничего не кладёт: `from примеры.пучки import лист, серия` (из «движок»)."""
import os
import sys
import tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # папка «движок»

from brush import Canvas, Brush, gesture, jab

PRESETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'presets')
GROUND = (214, 204, 184)
OCHRE, GREEN = (196, 150, 70), (40, 62, 30)
BRUSHES = ('fan', 'ragged')
PRESSURES = (0.4, 0.55, 0.7, 0.8, 0.9)


def _brush(name, **fields):
    return Brush.from_file(os.path.join(PRESETS, name + '.json'), **fields)


def sheet(journal=None):
    """Лист проб. Ответ: (холст, места) — в `места` по кисти и половине ('dry_', 'wet_') ответы тычков и протяжек."""
    h_ = Canvas(800, 400, ground=GROUND, px_on_mm=8.0, journal=journal)
    pl = _brush('flat', width_mm=7.5)
    for i in range(8):                                          # сырой слой справа: ряды внахлёст
        y = 28.0 + 50.0 * i
        h_.stroke(gesture([[395, y + 4], [810, y - 3]], 60, 'stop', seed=500 + i, pressure=0.7), OCHRE, pl.with_(), layer='low_side', seed=500 + i, load=0.45)
    spots = {}
    for r, name in enumerate(BRUSHES):
        k_ = _brush(name)
        for h, half in enumerate(('dry', 'wet_data')):
            x0, y0 = 400 * h, 200 * r
            jabs, stretch = [], []
            for j in range(5):
                x = x0 + 40 + 80 * j
                seed = 1000 * r + 100 * h + j
                jabs.append(h_.stroke(jab(x, y0 + 28, PRESSURES[j], angle=-90), GREEN, k_.with_(), layer='top', seed=seed))
                for q in range(2):
                    y = y0 + 122 + 72 * q
                    seed = 1000 * r + 100 * h + 10 + 5 * q + j
                    stretch.append(h_.stroke(gesture([[x - 4, y], [x + 4, y - 56]], k_.width, 'lift', seed=seed, pressure=0.7), GREEN, k_.with_(), layer='top', seed=seed))
            spots[name, half] = {'jabs': jabs, 'stretch': stretch}
    return h_, spots


def series(name, n=30, pressure=0.7, folder=None):
    """n одинаково заданных протяжек кистью пресета по чистому холсту (разные только место и сид) и зеркало этой серии.
    Ответ: (холст, `Однообразие`)."""
    folder = folder or tempfile.mkdtemp(prefix='tufts_')
    os.makedirs(folder, exist_ok=True)
    h_ = Canvas(800, 400, ground=GROUND, px_on_mm=8.0, journal=os.path.join(folder, f'series_{name}.jsonl'))
    k_ = _brush(name)
    for i in range(n):
        x, y = 44 + 79 * (i % 10), 110 + 125 * (i // 10)
        h_.stroke(gesture([[x - 5, y], [x + 5, y - 70]], k_.width, 'lift', seed=i, pressure=pressure), GREEN, k_.with_(), layer='top', seed=i)
    return h_, h_.sameness()


if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else None
    h_, spots = sheet()
    for (name, half), m_ in spots.items():
        print(f'{name}, {half}: тычков со следом {sum(resp_ is not None for resp_ in m_["jabs"])} из 5, протяжек {sum(resp_ is not None for resp_ in m_["stretch"])} из 10')
    series_all = {}
    for name in ('flat_narrow',) + BRUSHES:
        series_all[name] = series(name, folder=dest)
        resp_ = series_all[name][1]
        print(f'серия 30 одинаковых ходов, {name}: зеркало {resp_.score:.3f}; узость {resp_.summary["narrowness"]}; линии {resp_.summary["lines"]}')
    if dest:
        os.makedirs(dest, exist_ok=True)
        h_.view((0, 0, 800, 400), 1, path=os.path.join(dest, 'tufts_1x1.png'))
        for name, (x0, y0) in (('fan_dry', (0, 0)), ('fan_wet', (400, 0)), ('ragged_dry', (0, 200)), ('ragged_wet', (400, 200))):
            h_.view((x0, y0, x0 + 200, y0 + 200), 4, path=os.path.join(dest, f'tufts_{name}_x4.png'))
            h_.view((x0 + 200, y0, x0 + 400, y0 + 200), 4, path=os.path.join(dest, f'tufts_{name}_x4b_.png'))
        for name, (hs, _) in series_all.items():
            hs.view((0, 0, 800, 400), 1, path=os.path.join(dest, f'series_{name}_1k_1.png'))
            hs.view((0, 20, 240, 200), 4, path=os.path.join(dest, f'series_{name}_x4.png'))
