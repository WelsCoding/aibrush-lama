"""Ребро плоской кисти (Д-7): у пучка есть толщина — на ребре след сплошной полосой в 1–2 мм. Лист проб кисти, не
кусок картины.

    python3 примеры/ребро.py [папка]   # из папки «движок»: лист 1:1 и кропы ×4, числа в окно

Холст 75×50 мм (600×400 px при 8 px/мм; при других px/мм — те же мм). `плоская` 5 мм:

1. три хода на ребре (`касание=0`) с нажимом 0,3 / 0,6 / 0,9 — полоса 1,1–1,6 мм без щелей, шире с нажимом;
2. та же кисть плашмя, тот же ход — 5 мм: одна кисть кладёт и плоскость, и линию;
3. ход с поворотом кисти в пальцах (`углы_вдоль(точки, поворот=…)`, 0 → 90°): плашмя — и сходит в ребро;
4. вход нажимом: свои точки, нажим 0,15 → 0,6 на первых 40 % хода, без `нажим_вдоль` — след начинается узко и
   раскрывается за нажимом;
5. тычки плоской 0,5–1,5 мм (4–12 px) — отпечаток в размер кисти, плашмя и на ребре один и тот же;
6. прежнее ребро — кисть без толщины (`пучок_мм=0`): след идёт за нажимом от нити до всей ширины, с `нажим_вдоль`
   и `нажим_руки=True` — клин.

`мерка(х)` — ширины полос в мм и щели, отпечатки тычков в долях кисти, вход в долях ширины тела.
Импорт ничего не кладёт: `from примеры.ребро import лист, мерка` (из «движок»)."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # папка «движок»

import numpy as np

from brush import Canvas, Brush, gesture, pressure_along, jab
from brush.replay import angles_along

PRESETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'presets')
GROUND = (200, 190, 170)
PAINT = (60, 50, 70)
PRESSURES = (0.3, 0.6, 0.9)
JABS_MM = (0.5, 0.75, 1.0, 1.5)      # 4, 6, 8, 12 px при 8 px/мм


def _flat(width_mm, **replacements):
    return Brush.from_file(os.path.join(PRESETS, 'flat.json'), width_mm=width_mm, **replacements)


def sheet(seed=0, px_on_mm=8.0):
    """Лист проб. Ответ: (холст, места) — места проб в px холста, для `мерка`."""
    k = px_on_mm                                               # px в мм
    h_ = Canvas(int(75 * k), int(50 * k), ground=GROUND, px_on_mm=px_on_mm)
    W = 5.0 * k
    spots = {'k': k, 'rib': [], 'jabs': []}
    # 1. ребро: касание 0, три нажима
    for i, n_ in enumerate(PRESSURES):
        y = (4 + 4 * i) * k
        h_.stroke(gesture([[5 * k, y], [45 * k, y]], W, 'lift', seed=seed + i, pressure=n_), PAINT, _flat(5.0, touch=0), load=0.5)
        spots['rib'].append((y, 14 * k, 32 * k))             # ось, тело хода от x до x
    # 2. та же кисть плашмя
    y = 19 * k
    h_.stroke(gesture([[5 * k, y], [45 * k, y]], W, 'lift', seed=seed + 5, pressure=0.6), PAINT, _flat(5.0), load=0.5)
    spots['flat'] = (y, 14 * k, 32 * k)
    # 3. поворот кисти в пальцах: плашмя -> ребром
    y = 27 * k
    h_.stroke(angles_along(gesture([[5 * k, y], [45 * k, y]], W, 'lift', seed=seed + 6, pressure=0.6), rotation=[[0, 0], [0.25, 0], [0.7, 90]]),
            PAINT, _flat(5.0), load=0.5)
    spots['rotation'] = (y, 5 * k, 45 * k)
    # 4. вход нажимом: свои точки, без нажим_вдоль
    y = 35 * k
    s = np.linspace(0.0, 1.0, max(int(40 * k / 3), 40))
    p = np.where(s < 0.4, 0.15 + 0.45 * s / 0.4, 0.6) * np.clip((1.0 - s) / 0.15, 0.0, 1.0)
    h_.stroke(np.column_stack([(5 + 40 * s) * k, np.full(len(s), y), p]), PAINT, _flat(5.0), load=0.5, seed=seed + 7)
    spots['entry'] = (y, 5 * k, 45 * k)
    # 5. тычки 0,5–1,5 мм: плашмя (верхний ряд) и на ребре (нижний)
    for r, touch_map in enumerate((1, 0)):
        for j, mm in enumerate(JABS_MM):
            x, y = (52 + 6 * j) * k, (5 + 5 * r) * k
            h_.stroke(jab(x, y, pressure=0.85, angle=0), PAINT, _flat(mm, touch=touch_map), load=0.5, seed=seed + 20 + j)
            spots['jabs'].append((x, y, mm, touch_map))
    # 6. прежнее ребро: кисть без толщины пучка — клин по нажиму руки
    y = 44 * k
    h_.stroke(pressure_along(gesture([[5 * k, y], [45 * k, y]], W, 'lift', seed=seed + 8, pressure=0.9), [[0, 1], [0.45, 0.9], [1, 0.3]]),
            PAINT, _flat(5.0, touch=0, tuft_mm=0), load=0.5, pressure_hand=True)
    spots['wedge'] = (y, 5 * k, 45 * k)
    return h_, spots


def _coverage(h_):
    return np.asarray(next(iter(h_.layers.values())).coverage) > 0.5


def _band(A, y, x0, x1, half_width):
    """Ширина следа по столбцам (px) и наибольшая щель внутри следа (px) на участке хода."""
    body = A[int(y - half_width):int(y + half_width) + 1, int(x0):int(x1)]
    wid, slit = body.sum(axis=0), 0
    for c in range(body.shape[1]):
        exists = np.nonzero(body[:, c])[0]
        if len(exists):
            slit = max(slit, int(exists[-1] - exists[0] + 1 - len(exists)))
    return wid, slit


def measure(h_, spots):
    """Числа листа: 'ребро_мм' — медиана ширины полосы на ребре по трём нажимам, 'slit' — наибольшая щель в них, px,
    'empty' — доля столбцов тела без следа; 'плашмя_мм'; 'поворот_мм' — ширина в начале и в конце хода с поворотом;
    'entry_' — ширина через 1 мм от начала следа в долях ширины тела; 'jabs' — [(мм кисти, касание, поперёк, вдоль
    в долях кисти)]; 'клин_мм' — ширина клина прежнего ребра в четверти хода и у конца."""
    k, A = spots['k'], _coverage(h_)
    response = {'rib_mm': [], 'slit': 0, 'empty': 0.0}
    for y, x0, x1 in spots['rib']:
        wid, slit = _band(A, y, x0, x1, 1.9 * k)
        response['rib_mm'].append(float(np.median(wid)) / k)
        response['slit'] = max(response['slit'], slit)
        response['empty'] = max(response['empty'], float((wid == 0).mean()))
    y, x0, x1 = spots['flat']
    response['flat_mm'] = float(np.median(_band(A, y, x0, x1, 3.9 * k)[0])) / k
    y, x0, x1 = spots['rotation']
    wid = _band(A, y, x0, x1, 3.9 * k)[0]
    response['rotation_mm'] = (float(np.median(wid[int(4 * k):int(8 * k)])) / k, float(np.median(wid[int(30 * k):int(34 * k)])) / k)
    y, x0, x1 = spots['entry']
    wid = _band(A, y, x0, x1, 3.9 * k)[0]
    start_val = int(np.nonzero(wid > 0)[0][0])
    response['entry'] = float(wid[start_val + int(k)]) / max(float(np.median(wid[int(22 * k):int(30 * k)])), 1.0)
    response['jabs'] = []
    for x, y, mm, touch_map in spots['jabs']:
        blot = A[int(y - 2.4 * k):int(y + 2.4 * k), int(x - 2.4 * k):int(x + 2.4 * k)]
        ys, xs = np.nonzero(blot)
        W = mm * k
        response['jabs'].append((mm, touch_map, (ys.max() - ys.min() + 1) / W if len(ys) else 0.0, (xs.max() - xs.min() + 1) / W if len(xs) else 0.0))
    y, x0, x1 = spots['wedge']
    wid = _band(A, y, x0, x1, 3.9 * k)[0]
    response['wedge_mm'] = (float(np.median(wid[int(8 * k):int(12 * k)])) / k, float(np.median(wid[int(30 * k):int(33 * k)])) / k)
    return response


if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else None
    h_, spots = sheet()
    m_ = measure(h_, spots)
    print('ребро, нажим 0,3 / 0,6 / 0,9: ' + ' / '.join(f'{v:.2f}' for v in m_['rib_mm']) + f" мм; щель {m_['slit']} px; плашмя {m_['flat_mm']:.2f} мм")
    print(f"поворот 0 → 90°: {m_['rotation_mm'][0]:.2f} → {m_['rotation_mm'][1]:.2f} мм; вход нажимом: {m_['entry']:.2f} ширины тела")
    print('тычки (мм кисти, касание: поперёк × вдоль, в ширинах кисти): ' + '; '.join(f'{mm} мм, {touch_map}: {a:.2f} × {b:.2f}' for mm, touch_map, a, b in m_['jabs']))
    print(f"прежнее ребро (пучок_мм=0), клин: {m_['wedge_mm'][0]:.2f} → {m_['wedge_mm'][1]:.2f} мм")
    if dest:
        os.makedirs(dest, exist_ok=True)
        k = int(spots['k'])
        h_.view((0, 0, 75 * k, 50 * k), 1, path=os.path.join(dest, 'rib_1x1.png'))
        h_.view((3 * k, 1 * k, 22 * k, 15 * k), 4, path=os.path.join(dest, 'rib_x4.png'))
        h_.view((49 * k, 1 * k, 74 * k, 14 * k), 4, path=os.path.join(dest, 'jabs_x4.png'))
        h_.view((3 * k, 30 * k, 22 * k, 48 * k), 4, path=os.path.join(dest, 'entry_wedge_x4.png'))
