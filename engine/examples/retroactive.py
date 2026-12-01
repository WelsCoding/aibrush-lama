"""Правка задним числом (К-3, А-7) на чистом холсте: низ 30 ходов, верх 60 поверх, низ одного места теплее на 0,02 —
`х.править` пересобирает только то, что лежит над этим местом и рядом. Лист проб инструмента, не кусок картины.

    python3 примеры/задним.py [папка]      # из папки «движок»; пишет задним_до_после.png и печатает ответ правки

Импорт ничего не кладёт: `from примеры.задним import низ_и_верх, теплее_место` (из «движок»)."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # папка «движок»

from brush import Canvas, Brush, gesture

PRESETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'presets')
SPOT = (0, 0, 100, 80)           # px: клетка левого верха — её низ станет теплее


def niz_i_verh(journal, cores=None):
    """Холст 600×400, 8 px/мм, с журналом: низ — 30 ходов плоской 40 px, по ходу в клетке 100×80 (6 × 5), сушка, верх —
    60 ходов плоской 24 px по сырому верхнему слою, по два в клетке. Ответ — (холст, кисть низа, кисть верха)."""
    h_ = Canvas(600, 400, ground=(166, 146, 129), px_on_mm=8.0, journal=journal, cores=cores)
    low_side = Brush.from_file(os.path.join(PRESETS, 'flat.json'), width=40)
    top = Brush.from_file(os.path.join(PRESETS, 'flat.json'), width=24)
    cells = [(100 * i, 80 * j) for j in range(5) for i in range(6)]
    for k, (x, y) in enumerate(cells):
        low_side.wipe()
        h_.stroke(gesture([[x + 22, y + 40], [x + 78, y + 42]], 40, 'stop', seed=k, pressure=0.7), (120 + 2 * k, 140, 170),
                low_side, layer='low_side')
    h_.dry(0.3)
    for k, (x, y) in enumerate(cells * 2):
        top.wipe()
        dy = 30 if k < 30 else 50
        h_.stroke(gesture([[x + 35, y + dy], [x + 65, y + dy + 2]], 24, 'stop', seed=100 + k, pressure=0.7),
                (200, 180 - k, 150), top, layer='top')
    return h_, low_side, top


def warmer_spot(h_, path=None):
    """Низ места `МЕСТО` теплее на 0,02 (b OKLab): одна команда, холст после неё — уже пересобранный."""
    return h_.fix(layer='low_side', region=SPOT, warmer=0.02, path=path)


if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else '.'
    os.makedirs(dest, exist_ok=True)
    h_, *_ = niz_i_verh(os.path.join(dest, 'retroactive.jsonl'))
    resp_ = warmer_spot(h_, path=os.path.join(dest, 'retro_before_after.png'))
    print(resp_)
    h_.close()
