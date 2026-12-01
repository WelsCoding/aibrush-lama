"""Рабочий цикл на чистом холсте: пробник → кладка → кроп → замер → правка. Лист проб кисти, не кусок картины.
Замер — ответом самого мазка (`о = х.мазок(…)`: `о.цвет`, `о.закрыто`, `о.просветы`, `о.ширина`, `о.сырое`, `о.край`)
и вызовами холста (`х.борозды`); своего счёта по пикселям в примере нет.

    python3 примеры/цикл.py [папка] [--мал] [--попытка N]   # из папки «движок»; --мал — лист вдвое меньше (для теста)

Лист 640×400 px на сером грунте, четыре пробы, каждая — своим слоем:
1. заливка — плоская 100 px, ряды внахлёст, нагрузка от пробника; замер — просветы хода (грунт в бороздах) и борозды σ L;
2. шкала нажима — круглая 32 px, четыре хода нажимом 0,2…0,8; замер — ширина следа и L хода;
3. сырое в сырое — светлые ходы поперёк тёмной полосы: по сырому своего слоя и по высохшему в новом слое; замер — L хода
   и сколько сырого он подобрал;
4. край — мягкая 48 px нажимом 0,35 и 0,85; замер — кайма (от 10 до 50 % уровня тела следа поперёк хода).
Один прогон — одна попытка (без номера — последняя в ПОПЫТКИ). После прогона открыть кроп `цикл_N.png` глазами,
решить, что не так, и дописать в ПОПЫТКИ строку: что увидел → что меняю. Число подтверждает глаз, а не решает.
В живой сессии (`python3 -i примеры/цикл.py …`) — `х.откатить(снимок)` и `писать_лист(…)` с новым.
Импорт ничего не кладёт: `from примеры.цикл import пробник, писать_лист, кроп, замер` (из «движок»).
Журнал пишет холст сам: `цикл.jsonl` рядом; `python -m кисть.повтор цикл.jsonl --out повтор.png` — те же пиксели.
Нужны numpy и Pillow (кроп)."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # папка «движок»

from brush import Canvas, Brush, gesture

GROUND = (150, 141, 126)
DARK, LIGHT = (52, 60, 78), (226, 220, 200)


# ---------- 1. пробник: какая нагрузка кроет грунт ----------
def probe(ground, loads=(0.24, 0.45, 0.6), width=100):
    """Ход плоской на пробу (`х.проба`: положить, взять ответ мазка, откатить) — какая нагрузка кроет грунт.
    Ответ — наименьшая, при которой просветов (места под кистью, где краска не легла) меньше 0,5 %."""
    test, k_ = Canvas(500, 200, ground=ground, px_on_mm=8.0), Brush.from_file('presets/flat.json', width=width)
    tufts = {}
    for load_at in loads:
        resp_, _ = test.test(gesture([[40, 100], [250, 102], [460, 100]], width, 'stop', seed=1, pressure=0.65),
                           DARK, k_, seed=1, load=load_at, light=False)    # о — ответ мазка: что вышло
        tufts[load_at] = 100 * resp_.tufts
        print(f'пробник: нагрузка {load_at}: просветы {tufts[load_at]:.2f} %, закрыто {resp_.closed:.2f}, L {resp_.color["L"]:.0f}')
    return min((n_ for n_, g_ in tufts.items() if g_ < 0.5), default=max(loads))


# ---------- 2. кладка: четыре пробы ----------
def write_sheet(h_, m_, load, spread, even_const=None):
    """Лист проб на холсте `х`; `м` — масштаб листа (1 или 0,5). Ответ — ответы мазков по пробам: {проба: [о, …]}."""
    SH_, resp_ = h_.width, {'fill': [], 'palette_scale': [], 'wet_data': [], 'edge': []}
    h_.mark('fill', stage=1, subject='fill')
    k_ = Brush.from_file('presets/flat.json', width=100 * m_, spread_tone=spread)
    for i, y in enumerate((50, 110)):                       # ряды внахлёст на 40 %, ход за края холста
        resp_['fill'].append(h_.stroke(gesture([[-80 * m_, y * m_], [SH_ / 2, (y + 3) * m_], [SH_ + 80 * m_, y * m_]], 100 * m_, 'stop', seed=10 + i, pressure=0.65),
                                    DARK, k_, layer='fill', seed=10 + i, load=load, even_const=even_const))

    h_.mark('pressure scale', stage=2, subject='palette_scale')
    k_ = Brush.from_file('presets/round.json', width=32 * m_)
    for i, press in enumerate(PRESSURES):
        x = (20 + 156 * i) * m_
        resp_['palette_scale'].append(h_.stroke(gesture([[x, 210 * m_], [x + 130 * m_, 210 * m_]], 32 * m_, 'stop', seed=20 + i, pressure=press),
                                  LIGHT, k_, layer='palette_scale', seed=20 + i, load=0.6))
        k_.wipe()

    h_.mark('wet into wet', stage=3, subject='wet_data')
    k_ = Brush.from_file('presets/flat.json', width=64 * m_)
    for i, x0 in enumerate((20, 340)):                      # две тёмные полосы в одном слое; правая — досуха
        h_.stroke(gesture([[x0 * m_, 290 * m_], [(x0 + 280) * m_, 290 * m_]], 64 * m_, 'stop', seed=30 + i, pressure=0.65),
                DARK, k_, layer='wet_data', seed=30 + i, load=0.8)
        k_.wipe()
    h_.dry(1.0, region=(int(330 * m_), int(240 * m_), SH_, int(340 * m_)))
    k_ = Brush.from_file('presets/flat.json', width=24 * m_)
    for i, (x, layer) in enumerate(((160, 'wet_data'), (480, 'along_dry'))):   # светлый ход поперёк: по сырому — тем же слоем
        resp_['wet_data'].append(h_.stroke(gesture([[x * m_, 250 * m_], [x * m_, 330 * m_]], 24 * m_, 'stop', seed=40 + i, pressure=0.75),
                                  LIGHT, k_, layer=layer, seed=40 + i, load=0.3))
        k_.wipe()

    h_.mark('край мягкой', stage=4, subject='edge')
    k_ = Brush.from_file('presets/soft.json', width=48 * m_)
    for i, (x0, press) in enumerate(((20, 0.35), (340, 0.85))):
        resp_['edge'].append(h_.stroke(gesture([[x0 * m_, 365 * m_], [(x0 + 280) * m_, 365 * m_]], 48 * m_, 'stop', seed=50 + i, pressure=press),
                                 LIGHT, k_, layer='edge', seed=50 + i, load=0.05))
        k_.wipe()
    return resp_


PRESSURES = (0.2, 0.4, 0.6, 0.8)


# ---------- 3–4. глаз: кроп и замер ----------
def crop(h_, dest, name):
    """Кроп листа со светом, ×2 у малого листа, PNG 8 бит в `куда` — `х.взгляд`."""
    path = os.path.join(dest, name)
    h_.view(scale=2 if h_.width < 400 else 1, path=path)
    return path


def measure(h_, resp_, m_):
    """Числа проб — из ответов мазков `о` (`писать_лист`) и мерки холста: заливка (просветы хода %, борозды σ L), шкала
    (ширина следа и L по нажиму), сырое (L хода, доля подобранного сырого), край (кайма, px)."""
    z_ = {'fill ground %': round(100 * max(but_.tufts for but_ in resp_['fill']), 2),
         'заливка фактура σ L': round(h_.grooves((int(20 * m_), int(20 * m_), h_.width - int(20 * m_), int(140 * m_)), width=12 * m_)['sigma'], 1)}
    for press, but_ in zip(PRESSURES, resp_['palette_scale']):
        z_[f'шкала {press}: ширина px, L'] = (round(but_.width / m_), round(but_.color['L']))
    for name, but_ in zip(('on_wet', 'onto_dry'), resp_['wet_data']):
        z_[f'сырое: L хода {name}'] = but_.color['L']
        z_[f'сырое: подобрано {name}'] = but_.wet_data['picked']
    for press, but_ in zip((0.35, 0.85), resp_['edge']):
        z_[f'край {press}: кайма px'] = round(but_.edge['border'] / m_, 1)
    return z_


# Попытки листа: каждая следующая дописана после взгляда на кроп прошлой — что увидел и что меняю.
ATTEMPTS = [
    {'spread': 1.0, 'even_const': None, 'saw': '', 'changing': 'brush as it is'},
    {'spread': 1.0, 'even_const': 0.4, 'saw': 'цикл_1.png: в заливке борозды, по ним нитями светит грунт',
     'changing': 'заливка ровнее: ровно 0.4'},
]   # цикл_2.png: борозды ушли, грунта нет; шкала, сырое и край — как в первой: правка тронула только заливку

# ---------- попытка: кладка, кроп, замер; правка — следующей строкой ПОПЫТКИ после взгляда на кроп ----------
if __name__ == '__main__':
    small = '--small' in sys.argv
    dest = next((a for a, until in zip(sys.argv[1:], sys.argv) if not a.startswith('--') and until != '--attempt'), '.')
    os.makedirs(dest, exist_ok=True)
    m_ = 0.5 if small else 1.0
    attempt = int(sys.argv[sys.argv.index('--attempt') + 1]) if '--attempt' in sys.argv else len(ATTEMPTS)
    LOAD = probe(GROUND)

    h_ = Canvas(int(640 * m_), int(400 * m_), ground=GROUND, px_on_mm=8.0, journal=os.path.join(dest, 'cycle.jsonl'))   # журнал пишется сам
    p_ = ATTEMPTS[attempt - 1]
    snapshot = h_.snapshot()                                  # до куска: откат вернёт холст и журнал
    resp_ = write_sheet(h_, m_, LOAD, p_['spread'], p_['even_const'])     # ответы мазков: что вышло у каждого хода
    print(resp_['wet_data'][0])                                 # ответ мазка словами: цвет, закрыто, ширина, сырое, край
    print(f'попытка {attempt} — кроп:', crop(h_, dest, f'цикл_{attempt}.png'), '· замер:', measure(h_, resp_, m_))
    h_.note({'attempt': attempt, 'saw': p_['saw'], 'changing': p_['changing'], 'measure': measure(h_, resp_, m_)}, stage=4, subject='edge')
    h_.save(os.path.join(dest, 'cycle.npz'))
    print('journal:', h_.journal.path)
