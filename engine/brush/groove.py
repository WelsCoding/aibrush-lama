"""Живая борозда (версия 3, пункт 4): глубина и наполнение борозды меняются вдоль хода, место её — нет.

Борозда — след кончика ведущего волоска. Ровной лентой она выходит, когда волосок всю дорогу давит одинаково
и несёт одинаково. Здесь у каждого ведущего волоска вдоль хода своя жизнь, и вся она — из кисти и из того, что
лежит на холсте, а не шум поверх картинки:

  запас кончика   краска на кончике кончается и возобновляется из запаса выше по волоску. Под полным кончиком
                  краска затекает за волоском — борозда мелкая и узкая; под пустым волосок скребёт — глубокая
                  и широкая, у жёсткого волоска до дна своей плёнки. Расход идёт с нажимом и касанием, поэтому
                  счёт ведётся не в px пути, а в израсходованной краске (`_запас_кончика`);
  проскок         волосок цепляется, гнётся и срывается вперёд: 1,5–4,5 px он холста не касается (борозда на этом
                  месте закрыта — короткий срыв), а приземлившись, оставляет каплю — светлую точку под светом.
                  Чаще в густой краске и под лёгкой рукой; на гребне лежащей краски — всегда (`_проскок`);
  слипание        соседние волоски слипаются и расходятся: гребень между ними проседает, две борозды читаются
                  одной широкой. Прижатая щетина расходится — под нажимом слипаний нет (`_слипание`).

`положить_мазок` зовёт `неровный_запас` (запас гребней, перенесён из укладки как был), `борозды` (один раз на мазок)
и `профиль_борозд` (поперечный профиль плёнки на каждом шаге пути). Числа — `числа.py`, блок «пункт 4».
"""
import numpy as np

from .fast import clamp, cover

from .numbers import (_GROOVE_DEEP, _GROOVE_RIDGE, _GROOVE_LIVE, _GROOVE_SUPPLY, _GROOVE_DROP, _GROOVE_FINE, _GROOVE_LIFT, _GROOVE_SKIP, _GROOVE_STRAND,
                    _GROOVE_STICK, _GROOVE_TONE, _GROOVE_TONE_WEIGHT, _GROOVE_WIDER, _DRY)
from .strands import _noise


def uneven_supply(with_, k_, rng, Nc, step_k, W, palette_knife, half_empty=False):
    """Неровный запас гребней: шум вытянут вдоль хода и свой у каждого гребня — сухая кисть рвётся линиями.
    Ответ: неровн (Nc, nr) — запас гребня вдоль хода; густота (Nc, nr) — гребень то гуще, то тоньше: краска
    на волоске лежит неровно."""
    nr, ns = with_.nr, with_.ns
    if palette_knife:
        nk = max(3, int(W / 9.0) + 2)
        base = _noise(rng, Nc, nk, 60.0 / step_k) * 0.38 + _noise(rng, Nc, nk, 20.0 / step_k) * 0.28
        t = (with_.center / W + 0.5) * (nk - 1)
        i0 = clamp(t.astype(np.intp), 0, nk - 2)
        f = t - i0
        f = f * f * (3 - 2 * f)
        uneven = 1.0 + base[:, i0] * (1 - f)[None, :] + base[:, i0 + 1] * f[None, :]
        return uneven, np.ones((Nc, nr))
    uneven = (1.0 + 0.30 * _noise(rng, Nc, nr, 170.0 / step_k) + 0.26 * _noise(rng, Nc, nr, 55.0 / step_k)
              + 0.14 * _noise(rng, Nc, nr, 16.0 / step_k)
              + 0.20 * k_.clumps * _noise(rng, Nc, ns, 90.0 / step_k)[:, with_.strand])
    if k_.irregularity_supply != 1.0:      # К8.3: мягкий длинный волос (лайнер) держит краску вдоль хода ровнее щетины
        uneven = 1.0 + (uneven - 1.0) * float(k_.irregularity_supply)
    density = clamp(1.0 + 0.16 * _noise(rng, Nc, nr, 38.0 / step_k) + 0.12 * _noise(rng, Nc, nr, 9.0 / step_k), 0.4, 1.7)
    if half_empty:
        # п. 10, инструмент 2: на полупустом ворсе краска лежит комками в несколько волосков, а не нитью вдоль каждого
        # гребня — разрыв следа выходит пятном разного размера, вытянутым по ходу, а не щелью-рельсой на весь ход
        rng_s = np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0])

        def clumps(length, passes):
            sh_ = _noise(rng_s, Nc, nr, max(length, 2.0 * step_k) / step_k)
            for _ in range(passes):
                q = cover(sh_, ((0, 0), (1, 1)), edge=True)
                sh_ = 0.25 * q[:, :-2] + 0.5 * q[:, 1:-1] + 0.25 * q[:, 2:]
            return sh_ / max(float(sh_.std()), 1e-6)

        uneven = (1.0 + _DRY[3] * clumps(0.9 * W, 2 * _DRY[6]) + _DRY[4] * clumps(0.3 * W, _DRY[6]) + _DRY[5] * clumps(5.0, 0)
                  + 0.20 * k_.clumps * _noise(rng_s, Nc, ns, 90.0 / step_k)[:, with_.strand])
    return uneven, density


def _segments(q, lengths):
    """Счёт q (N, n), растущий вдоль хода, разбит у каждого столбца на отрезки своей длины (K, n).
    Ответ: номер отрезка (N, n) и сколько пройдено от его начала (в единицах q)."""
    K, n = lengths.shape
    end_points = np.cumsum(lengths, axis=0)
    large = float(max(end_points[-1].max(), q.max())) * 2.0 + 1.0
    shift = np.arange(n) * large
    k = np.searchsorted((end_points + shift[None, :]).T.ravel(), (q + shift[None, :]).ravel()).reshape(q.shape) - np.arange(n) * K
    k = clamp(k, 0, K - 1)
    columns = np.arange(n)[None, :]
    start_val = np.where(k > 0, end_points[np.maximum(k - 1, 0), columns], 0.0)
    return k, q - start_val


def _supply_tip(with_, rashod_v, ds, jerky, jerky_avg, fine, rng):
    """Полнота кончика каждого ведущего волоска вдоль хода, 0..1 (N, nv). Кончик пустеет, пока кладёт, и наполняется
    из запаса выше по волоску; на сколько его хватает и до какой доли он пустеет — у каждого раза своё. Тонкая
    краска под прижатой кистью стекает на кончик плавно, густая под лёгкой рукой сходит комком — разом.
    Половина запаса — общая у волосков пряди (`_БОР_ПРЯДЬ`): прядь набрана одним комком."""
    N, nv = rashod_v.shape
    enough = (_GROOVE_SUPPLY[0] + (_GROOVE_SUPPLY[1] - _GROOVE_SUPPLY[0]) * jerky) * fine         # (N,) px
    fills = _GROOVE_SUPPLY[5] + (_GROOVE_SUPPLY[6] - _GROOVE_SUPPLY[5]) * jerky_avg

    def wave(consumption, supply):
        n = consumption.shape[1]
        q = np.cumsum(consumption / enough[:, None], axis=0) * ds / supply[None, :] ** 0.5   # в «запасах кончика»
        K = int(q.max() * 3.2) + 4
        lengths = np.exp(clamp(_GROOVE_SUPPLY[2] * rng.standard_normal((K, n)), -1.0, 1.0))
        until = rng.uniform(_GROOVE_SUPPLY[3], _GROOVE_SUPPLY[4], (K, n))
        k, from_start = _segments(q + lengths[0] * rng.uniform(0.0, 1.0, n), lengths)      # кончики встают на холст разными
        columns = np.arange(n)[None, :]
        t = clamp(from_start / lengths[k, columns], 0.0, 1.0)
        was = np.where(k > 0, until[np.maximum(k - 1, 0), columns], until[K - 1, columns])
        z = clamp(t / fills, 0.0, 1.0)
        grows = was + (1.0 - was) * z * z * (3.0 - 2.0 * z)
        falls = 1.0 - (1.0 - until[k, columns]) * clamp((t - fills) / (1.0 - fills), 0.0, 1.0)
        return np.where(t < fills, grows, falls)

    own = wave(rashod_v, 0.5 * (with_.supply[:-1] + with_.supply[1:]))
    pryad_v = with_.strand[:-1]
    rashod_p = np.stack([rashod_v[:, pryad_v == q].mean(axis=1) if (pryad_v == q).any() else np.zeros(N) for q in range(with_.ns)], axis=1)
    common = wave(rashod_p, np.ones(with_.ns))[:, pryad_v]
    return _GROOVE_STRAND * common + (1.0 - _GROOVE_STRAND) * own


def _skip(with_, rashod_v, ds, jerky, fine, rng, on_ridge):
    """Проскок волоска (N, nv): 1 — волосок в воздухе, борозды под ним нет; и капля (N, nv), которую он оставляет.
    Цепляется волосок тем чаще, чем гуще краска и легче рука (прижатый волосок идёт ровнее); жёсткий — чаще мягкого.
    На гребне лежащей краски (`на_гребне`, N×nv, 0..1) волосок взлетает всегда.
    Каждый проскок свой (4б): волосок отходит от холста не разом — борозда мелеет и сужается на 0,6–2,2 px и так же
    возвращается, поэтому у срыва нет стенки поперёк хода (под косым светом стенки соседних борозд складывались
    в штриховку в одну сторону). Капля — то перед срывом (краска, что волосок нагнал, зацепившись), то за ним
    (сошла с волоска, когда он сел), то её нет; величина у каждой своя. `мелк` — мелкость зерна: у тонкой краски
    срыв короче и капля меньше."""
    N, nv = rashod_v.shape
    frequency = np.maximum(_GROOVE_SKIP[0] / 100.0 * jerky ** _GROOVE_SKIP[1], 1e-6)                     # (N,) раз на px
    q = np.cumsum(frequency[:, None] * (rashod_v > 0.05) * clamp(with_.presses, 0.6, 1.6)[None, :], axis=0) * ds
    K = int(q.max() * 2.5) + 4
    lengths = np.exp(clamp(0.7 * rng.standard_normal((K, nv)), -1.5, 1.5) - 0.245)
    lengths[0] *= rng.uniform(0.2, 1.0, nv)
    k, from_start = _segments(q, lengths)
    px = from_start / frequency[:, None]                                                 # px пути от начала отрезка
    columns = np.arange(nv)[None, :]

    def own_part(from2, until):
        return rng.uniform(from2, until, (K, nv))[k, columns]

    length = own_part(_GROOVE_SKIP[2], _GROOVE_SKIP[3]) * fine
    up = own_part(_GROOVE_LIFT[0], _GROOVE_LIFT[1]) * fine
    down = own_part(_GROOVE_LIFT[0], _GROOVE_LIFT[1]) * fine
    z = clamp(px / up, 0.0, 1.0) * clamp((length + down - px) / down, 0.0, 1.0)
    # волосок отходит от холста не всегда целиком: чаще борозда только мелеет
    v_vozduhe = (k > 0) * z * z * (3.0 - 2.0 * z) * own_part(_GROOVE_LIFT[5], 1.0)
    # капля: у каждого проскока своя — перед срывом, за ним или никакой
    lot = own_part(0.0, 1.0)
    size = own_part(0.0, 1.0) ** 1.5 * 2.5 * fine
    blot = own_part(_GROOVE_DROP[0], _GROOVE_DROP[1]) * fine                                 # длина капли, px
    slope = _GROOVE_DROP[2] * fine                               # пологие скаты: комок, а не ступенька с тенью
    before = clamp(px / slope, 0.0, 1.0) * clamp((blot - px) / slope, 0.0, 1.0)
    behind = clamp((px - length - 0.5 * down) / slope, 0.0, 1.0) * clamp((length + 0.5 * down + blot - px) / slope, 0.0, 1.0)
    before, behind = before * before * (3.0 - 2.0 * before), behind * behind * (3.0 - 2.0 * behind)
    settled = (k > 0) * size * np.where(lot < _GROOVE_LIFT[2], before, np.where(lot < _GROOVE_LIFT[3], behind, 0.0))
    if on_ridge is not None:
        # гребень лежащей краски поднимает волосок; он тянется в воздухе ещё пару px за гребнем
        tail = max(int(round(_GROOVE_RIDGE[1] / ds)), 1)
        pulls = on_ridge.copy()
        for i in range(1, tail + 1):
            pulls[i:] = np.maximum(pulls[i:], on_ridge[:-i] * (1.0 - i / (tail + 1.0)))
        v_vozduhe = np.maximum(v_vozduhe, pulls)
    return v_vozduhe, settled * _GROOVE_SKIP[4]


def _sticking(with_, k_, jerky, N, ds, W, rng):
    """Слипание соседних волосков (N, nr): 1 — два волоска по бокам гребня слиплись, гребень между ними просел.
    Слипаются волоски одной пряди, в густой краске при лёгкой руке; прижатая щетина расходится. Крайние гребни
    не трогаются."""
    threshold = _GROOVE_STICK[0] + _GROOVE_STICK[1] * (1.0 - jerky) + 0.6 * (1.0 - min(k_.clumps / 0.6, 1.0))
    stuck = clamp((_noise(rng, N, with_.nr, _GROOVE_STICK[2] * W / ds) - threshold[:, None]) / 0.3, 0.0, 1.0)
    inside = np.zeros(with_.nr)
    inside[1:-1] = (with_.strand[1:-1] == with_.strand[:-2]) & (with_.strand[1:-1] == with_.strand[2:])
    stuck = stuck * inside[None, :]
    stuck[:, 1:] *= 1.0 - (stuck[:, :-1] > stuck[:, 1:])          # два соседних гребня разом не проседают
    return stuck * stuck * (3.0 - 2.0 * stuck)


def grooves(with_, k_, path, p, touch_map, thick, rng, X, Y, tone_drop):
    """Жизнь борозд одного мазка. кас — касание гребней (N, nr); X, Y — места выборок профиля в прямоугольнике
    мазка (N, nm); перепад — рельеф лежащей краски в толщинах плёнки (или None).
    Ответ: None (у кисти борозд нет) или (глубже, шире, капля, слип): первые три — (N, nv) по ведущим волоскам,
    слип — (N, nr) по гребням."""
    if with_.led is None or with_.nr < 3:
        return None
    ds, N = path['ds'], len(p)
    kas_v = np.minimum(touch_map[:, :-1], touch_map[:, 1:])                # волосок стоит между двумя гребнями
    rashod_v = np.sqrt(clamp(p, 0.0, None) / 0.8)[:, None] * kas_v
    # живость: тонкая краска под прижатой кистью даёт ровную борозду с плавной переменой глубины;
    # густая под лёгкой рукой — рваную: комки, проскоки, слипшиеся волоски
    hard = clamp((p - 0.3) / 0.55, 0.0, 1.0)
    jerky = (_GROOVE_LIVE[0] + (1.0 - _GROOVE_LIVE[0]) * thick) * (1.0 - _GROOVE_LIVE[1] * hard * (1.0 - _GROOVE_LIVE[2] * thick))
    weight = rashod_v.sum(axis=1)
    jerky_avg = float((jerky * weight).sum() / max(weight.sum(), 1e-9))
    # мелкость зерна (4б): тонкая краска живёт так же, как густая, но мельче — на кончике её меньше, запас кончается
    # раньше, срыв короче, капля меньше
    fine = _GROOVE_FINE + (1.0 - _GROOVE_FINE) * thick
    fullness = _supply_tip(with_, rashod_v, ds, jerky, jerky_avg, fine, rng)
    on_ridge = None
    if tone_drop is not None:
        nv = with_.nr - 1
        m = np.array([int(np.argmin(np.where(with_.led == v, with_.d_led, np.inf))) for v in range(nv)])   # выборка у волоска
        ix, iy = np.floor(X[:, m]).astype(np.intp), np.floor(Y[:, m]).astype(np.intp)
        good = (ix >= 0) & (ix < tone_drop.shape[1]) & (iy >= 0) & (iy < tone_drop.shape[0])
        above = np.where(good, tone_drop[np.where(good, iy, 0), np.where(good, ix, 0)], 0.0)
        on_ridge = clamp((above - _GROOVE_RIDGE[0]) / _GROOVE_RIDGE[0], 0.0, 1.0) * jerky[:, None] ** 0.5
    v_vozduhe, drop = _skip(with_, rashod_v, ds, jerky, fine, rng, on_ridge)
    stuck = _sticking(with_, k_, jerky, N, ds, with_.W, rng)
    # глубина: под полным кончиком мелко, под пустым глубоко; жёсткий волосок пустым скребёт сильнее мягкого
    empty = 1.0 - fullness
    small = (_GROOVE_DEEP[0] + (_GROOVE_DEEP[1] - _GROOVE_DEEP[0]) * jerky)[:, None]
    deep = (_GROOVE_DEEP[2] + (_GROOVE_DEEP[3] - _GROOVE_DEEP[2]) * jerky)[:, None] * clamp(with_.presses, 0.75, 1.25)[None, :]
    deeper = small + (deep - small) * empty
    wider = _GROOVE_WIDER[0] + ((_GROOVE_WIDER[1] + (_GROOVE_WIDER[2] - _GROOVE_WIDER[1]) * jerky)[:, None] - _GROOVE_WIDER[0]) * empty
    deeper = deeper * (1.0 - v_vozduhe)
    wider = wider * (1.0 - _GROOVE_LIFT[4] * v_vozduhe)            # отходя от холста, волосок касается его всё уже
    # крайние волоски живут по-старому: кромку следа ведут бок и край (`пряди.py`, `_край`), а не борозда
    for v in (0, -1):
        deeper[:, v], wider[:, v], drop[:, v] = 1.0, 1.0, 0.0
    return deeper, wider, drop, stuck


def profile_grooves(with_, bor, finely):
    """Поперечный профиль плёнки на каждом шаге пути (N, nm): 1 — гребень, меньше — борозда.
    мелко (N, 1) — лёгкая кисть борозду до дна не продавливает. Без `бор` — прежний ровный профиль."""
    if bor is None:
        return 1.0 - (1.0 - with_.profile[None, :]) * finely
    deeper, wider, drop, stuck = bor
    j = with_.led
    t = clamp(with_.d_led[None, :] / (with_.halfb[None, :] * wider)[:, j], 0.0, 1.0)
    wall = 1.0 - t * t * (3.0 - 2.0 * t)                     # 1 — под кончиком волоска, 0 — на гребне
    depth = clamp((1.0 - with_.dno_v)[None, :] * deeper, 0.0, 1.0 - _GROOVE_DEEP[4])[:, j]
    base = 1.0 - depth * wall
    # слипшиеся волоски: гребень между ними проседает к дну их борозд
    sagged = stuck[:, with_.ridge_center] * _GROOVE_STICK[3]
    base = base * (1.0 - sagged) + np.minimum(base, 1.0 - depth) * sagged
    profile = 1.0 - (1.0 - base * with_.edge_prof[None, :]) * finely
    # капля шире борозды: комок ложится и на бока соседних гребней — точка, а не чёрточка в борозде
    t = clamp(with_.d_led[None, :] / (with_.halfb[None, :] * _GROOVE_LIFT[6])[:, j], 0.0, 1.0)
    return profile + (drop[:, j] * (1.0 - t * t * (3.0 - 2.0 * t))) * with_.edge_prof[None, :]


def groove_tone(with_, bor, profile, mass, visible, undermix, ds):
    """Борозда цветом (версия 3, пункты 5 и 5в): тон идёт за живой глубиной борозды (N, nm, 3), множитель к цвету
    гребня. Краска на кисти недомешана (`недомес` — `разброс_тона` кисти): плотная светлая её часть сходит с полного
    кончика, жидкая тёмная остаётся там, где волосок скребёт пустым. Тёмное — двух родов: место в два-три волоска,
    где кончики пусты (пятно длиной в запас кончика, а не лента во весь ход), и дно глубокой борозды (тонкая линия,
    что рвётся там, где кончик наполнился). `бор` — жизнь борозд (`борозды`), `профиль` (N, nm) — их поперечный
    профиль; `масса` и `видно` (N, nm) — что мазок кладёт и его покрытие: средний цвет каждого сечения мазка
    на глаз не меняется (тон не темнит тонкий конец мазка и тонкие плёнки целиком)."""
    if with_.led is None or bor is None or undermix <= 0.0:
        return None
    scrapes = bor[0]
    for _ in range(_GROOVE_TONE_WEIGHT[0]):
        q = cover(scrapes, ((0, 0), (1, 1)), edge=True)
        scrapes = 0.25 * q[:, :-2] + 0.5 * q[:, 1:-1] + 0.25 * q[:, 2:]
    # пятно не длиннее запаса кончика: медленная часть (волосок пустеет на всём ходу, период запаса) вычтена —
    # иначе под светом вдоль длинного мазка встаёт период (`test_нет_периода_вдоль_мазка`)
    L = int(_GROOVE_TONE_WEIGHT[2] / ds) | 1
    q = np.cumsum(cover(scrapes, ((L // 2 + 1, L // 2), (0, 0)), edge=True), axis=0)
    scrapes = scrapes - (q[L:] - q[:-L]) / L
    dark = _GROOVE_TONE[0] * scrapes[:, with_.led] + _GROOVE_TONE[1] * clamp(1.0 - profile - _GROOVE_TONE[2], 0.0, 1.0)
    weight = mass ** _GROOVE_TONE_WEIGHT[1] * visible ** (1.0 - _GROOVE_TONE_WEIGHT[1])
    mean = (dark * weight).sum(axis=1, keepdims=True) / np.maximum(weight.sum(axis=1, keepdims=True), 1e-9)
    shift = -undermix * clamp(dark - mean, -_GROOVE_TONE[3], _GROOVE_TONE[3])
    return np.exp(shift[:, :, None] * np.array(_GROOVE_TONE[4])[None, None, :])
