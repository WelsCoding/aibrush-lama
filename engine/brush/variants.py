"""2г, К-2: варианты куска — несколько попыток одного места разом, в нескольких процессах; выбранная ложится в холст
и в журнал своими мазками, как если бы кусок писался прямо в холст.

`х.варианты(кусок, n, область)`: функция `кусок(участок, i)` кладёт мазки на копии участка `область` (`Холст.участок`);
n копий считаются в процессах-ветвях (fork; не больше ядер холста и 16), каждая — со своим номером i, на холсте, каким
он был при вызове. Ответ — n `Вариант`: `картинка` (линейная, как `Холст.картинка`, — участок `область`) и `ответ` (что
вернула `кусок`). `х.взять(вариант)` кладёт выбранный: поля слоёв области (`вписать`), строки журнала, которые кусок
написал бы (те же байты), что стало с кистями (подобранное, набранное — и в журнале кисть помнит то же), счётчик и
сиды. Прочие варианты забыты. Повтор журнала после `взять` — тот же `.npz`, что у холста.

Почему это то же, что писать прямо: мазок читает и пишет холст только в своей рамке (`ядра.py`); рамка каждого мазка
куска сверяется с областью (вышла — ошибка `варианты` с подсказкой), а участок несёт ответ «есть ли сырое в слое вне
участка» (мягкая кисть, `Холст.участок`). Ветвь начинает с того, что было у родителя при вызове: кисти, журнал (копией
в памяти), сиды; что кусок изменил в кистях, ветвь узнаёт, сравнив все кисти процесса до и после куска.

Между `варианты` и `взять` холст не трогать: правка холста (мазок, сушка, откат, `вписать`…) делает варианты негодными
— `взять` скажет. Кисти между ними тоже не трогать (набрать, вытереть): `взять` вернёт им то, что было после куска.

М-8: `х.варианты(…, в_папку='варианты/фигура')` — каждый вариант ещё и на диск, в `<папка>/<i>/`: `вариант.pkl` (поля
слоёв области, строки журнала, счётчик и сиды, ответ, слова), `картинка.png` (sRGB 8 бит области — для глаз),
`журнал.jsonl` (строки куска, как лягут в журнал), `вариант.json` (что читать человеку и модели); в `<папка>/` —
`рядом.png` (холст сейчас и все варианты одним листом) и `варианты.json` (отпечаток холста). Выбор — в другом
процессе: `х = Холст.загрузить(<тот же .npz>, журнал=<тот же журнал>)`, `х.взять('<папка>/<i>')` — то же, что дал бы
кусок(х, i) прямо в этот холст: пиксели, строки журнала, `.npz` байт в байт. Холст не тот (отпечаток: размер, грунт,
зерно, сид, счётчик, этап и объект, повторы, поля слоёв в области и сырое вне её) или журнал не на том месте — ValueError словами, что не так.
Кисти другого процесса вариант не трогает: кусок для диска заводит или набирает свои кисти сам (грязь и краска,
что были на кистях до куска, в другой процесс не едут; в журнале варианта они — своими строками, повтор верен).
Журнал варианта на диске пишет кисти заново (строки `def`), как после `загрузить`: так байты те же, что у куска прямо
в загруженном холсте; `взять(вв[i])` в том же процессе кладёт те же строки.

С-1: `вариант.pkl` с диска читает `распаковка.прочесть` — код из файла не выполняется, папку можно брать и чужую; в
файле не данные движка — ValueError, что за имя. `взять(путь, своя=True)` — обычный pickle, для своей папки со своим
классом в ответе куска. Новое поле варианта своего класса движка — вписать класс в `распаковка._таблицы`.
"""
import copy
import gc
import hashlib
import io
import json
import os
import pickle
import shutil
import zlib
import warnings
from multiprocessing import get_context
from multiprocessing.connection import wait

import numpy as np

from . import unpacking
from .tool import Brush
from .tiles import Tiles

CEILING = 16
_OWN = '\0own_part'           # в строке кисти журнала — то самое поле кисти, что у неё сейчас (тот же объект)
_NE_PERENOSIT = ('_waits_cores',)


class Variant:
    """Один вариант куска: `номер` (i в `кусок(участок, i)`), `картинка` — линейная float32 (В, Ш, 3) области,
    `ответ` — что вернула `кусок`, `область`, `слова` — предупреждения, что звучали в куске (повторятся при `взять`),
    `однообразие` — К-12, зеркало однообразия мазков куска (`кисть.однообразие.Однообразие`: оценка, слова, сводка,
    регулярность; номера — строки куска с 1); считается всегда, и у холста без журнала."""
    __slots__ = ('number', 'picture', 'response', 'region', 'words', 'sameness', 'folder', '_data', '_group', '_disk')

    def __repr__(self):
        return f'Variant({self.number}, область {self.region}' + (f', {self.folder}' if self.folder else '') + ')'


class _Group:
    __slots__ = ('canvas', 'fixes', 'brushes', 'called', '__weakref__')


def _outward(a):
    if isinstance(a, Tiles):
        resp_, oy, ox = a.base()
        return (resp_, oy, ox, a.shape)
    return a


def _inwards(z_):
    if isinstance(z_, tuple):
        resp_, oy, ox, shape = z_
        return resp_.window(slice(oy, oy + shape[0]), slice(ox, ox + shape[1]))
    return z_


def _brushes_process():
    return [o for o in gc.get_objects() if isinstance(o, Brush)]


def _cast(k_):
    """Поля кисти и их байты. Метка мазка очереди (`ядра._Мазок`: мазок кисти, что ещё считается или посчитан на ядрах
    какого-то холста) не пиклится — она тянет за собой очередь и её холст, у чужого холста с недосчитанными мазками
    это ошибка в ветви (`test_ядра` перед `test_варианты_2г` одним процессом); кусок её не правит, а заменяет —
    сравнивается по `is`."""
    from .cores import _Stroke
    d_ = dict(k_.__dict__)
    return d_, {p_: None if isinstance(v, _Stroke) else pickle.dumps(v, 5) for p_, v in d_.items() if p_ not in _NE_PERENOSIT}


def _changed(v, v0, b0):
    return v is not v0 or (b0 is not None and pickle.dumps(v, 5) != b0)


def _branch(h_, piece, i, region, on_disk=False):
    """В процессе-ветви: кусок на участке, ответ — pickle всего, что нужно `взять`. на_диск (М-8) — реестр кистей
    журнала ветви пуст, как после `загрузить`: кисти куска названы заново своими строками."""
    from .canvas import Layer
    at_ = h_.section(region)
    at_.__dict__.pop('_fixes', None)
    zh_ = getattr(h_, 'journal', None)
    mirror = None
    if zh_ is None:                            # К-12: холст без журнала — ветвь пишет строки в память только для зеркала
        from .journal import Journal
        mirror = Journal.__new__(Journal)
        mirror.path, mirror.pause, mirror.brushes, mirror.number, mirror.line_count = None, 0, {}, 0, 0
        mirror.stage, mirror.subject = h_.__dict__.get('_stage'), h_.__dict__.get('_subject')
        mirror._f_ = io.BytesIO()
        at_.journal = mirror
    if zh_ is not None:                        # журнал ветви — копия журнала холста в памяти: строки идут родителю
        zh2 = copy.copy(zh_)
        zh2._f_ = io.BytesIO()
        zh2.brushes = {} if on_disk else {k: list(z_) for k, z_ in zh_.brushes.items()}
        at_.journal = zh2
        registry_to = {k: tuple(z_) for k, z_ in zh2.brushes.items()}
    at_._outside_journal = False
    at_._only_in = tuple(region)
    at_.empties = dict(getattr(h_, 'empties', {}))
    until = {id(k_): (k_, *_cast(k_)) for k_ in _brushes_process()}
    with warnings.catch_warnings(record=True) as words:
        warnings.simplefilter('always')
        response = piece(at_, i)
        at_.compute()
    if mirror is not None:
        at_.journal = None
    resp_ = _sameness(at_.journal if mirror is None else mirror)
    brushes = []
    for oid, (k_, d0, b0) in until.items():
        d1 = k_.__dict__
        meas = {p_: v for p_, v in d1.items() if p_ not in _NE_PERENOSIT
               and (p_ not in d0 or _changed(v, d0[p_], b0[p_]))}
        removed = [p_ for p_ in d0 if p_ not in d1]
        if meas or removed:
            brushes.append((oid, meas, removed, None))
    journal_rows = None
    if zh_ is not None:
        zh2 = at_.journal
        journal_rows = {'bytes_': zh2._f_.getvalue(), 'number': zh2.number, 'stage': zh2.stage, 'subject': zh2.subject, 'brushes': []}
        for k, z_ in zh2.brushes.items():
            if k in registry_to and all(a is b for a, b in zip(z_, registry_to[k])):
                continue
            k_ = z_[0]
            if k not in until:                  # кисть заведена в куске: едет целиком
                brushes.append((k, {}, [], k_))
            d_ = k_.__dict__
            journal_rows['brushes'].append((k, z_[1], z_[2], _OWN if z_[3] is d_.get('_left·') else z_[3],
                                    _OWN if z_[4] is d_.get('_paint') else z_[4], z_[5] if len(z_) > 5 else None))
    layers = {name: {p_: _outward(getattr(with_, p_)) for p_ in Layer._ALL} for name, with_ in at_._layers.items()}
    data = {'layers': layers, 'counter': at_._counter, 'replays': at_._replays, 'stage': at_._stage, 'subject': at_._subject,
              'empty_strokes': dict(getattr(at_, 'empties', {})), 'brushes': brushes, 'journal': journal_rows}
    try:
        otvet_b = pickle.dumps(response, 5)
    except Exception as e:                   # noqa: BLE001
        raise TypeError(f'варианты: то, что вернула кусок ({type(response).__name__}), не уходит из процесса (pickle): {e}; '
                        'возвращать числа, строки, массивы, словари') from None
    return pickle.dumps((at_.picture(), otvet_b, [(type(w.message).__name__, str(w.message)) for w in words],
                         pickle.dumps(data, 5), resp_), 5)


def _sameness(zh_):
    """К-12: отчёт зеркала по строкам, что кусок написал в журнал ветви; кисти, заведённые до куска, — из реестра."""
    import json
    from dataclasses import asdict
    from .journal import to_json
    from . import sameness as O_
    brushes = {}
    for z_ in zh_.brushes.values():
        fields = z_[2] if z_[2] is not None else asdict(z_[0])
        fields = to_json(fields)
        brushes[z_[1]] = (json.dumps({k_: v for k_, v in fields.items() if k_ not in O_._WITHOUT}, sort_keys=True), fields.get('width'))
    return O_.report(O_.strokes_journal(zh_._f_.getvalue(), brushes), 'piece')


# У-2: разведка — мазок, чей ход с запасом (ширин кисти и полей _ПОЛЕ_Р px) весь в области, рамкой в неё же ложится:
# на всех пресетах, ширинах 4–160 px, нажимах 0,1–1 рамка шире хода не больше 1,2 ширины и 10 px + 0,15 ширины, с
# наклоном 70° — 2,4 ширины; прочие — рамкой счётом мазка до места, где он берёт холст (как `прямоугольник_мазка`).
# Ошибётся запас — мазок шире области всё равно остановит вариант при счёте (`холст._ВОбласти`)
_SUPPLY, _SUPPLY_TILT = 1.6, 3.0
_POLE_R = 12.0


def _stroke_scouting(at_, z_, brush):
    from .canvas import _Frame, _Inregionuntilframe
    x0, y0, x1, y1 = at_._only_in
    t_ = np.asarray(z_['points'], np.float64)
    W = float(brush.v_pikselyah(at_.px_on_mm).width)
    tilt_val = t_.shape[1] >= 5 and bool(np.any(t_[:, 4] != 0.0))
    z0 = _POLE_R + ((_SUPPLY_TILT if tilt_val else _SUPPLY) + 0.15) * W
    if t_.size and x0 <= t_[:, 0].min() - z0 and y0 <= t_[:, 1].min() - z0 and t_[:, 0].max() + z0 <= x1 and t_[:, 1].max() + z0 <= y1:
        return None
    at_.__dict__['_stroke_count_by_box'] = at_.__dict__.get('_stroke_count_by_box', 0) + 1
    try:
        at_._put(z_, brush, _Inregionuntilframe(at_._only_in, at_.full_width, at_.full_height))
    except _Frame:
        pass
    return None


def _scout(h_, piece, n, region):
    """У-2, в процессе-ветви: все n кусков на участке без счёта — каждый мазок только рамкой против области. Ответ:
    None — все рамки в области (или кусок без мазков счёта не пройти: тогда скажут варианты); текст ошибки — первый
    мазок шире области."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for i in range(n):
            at_ = h_.section(region)           # каждый вариант — с холста, каким он был при вызове: свои счёт сидов, пометка
            at_.__dict__.pop('_fixes', None)
            at_.journal = None
            at_._outside_journal = False
            at_._only_in = tuple(region)
            at_._scouting = _stroke_scouting
            at_._quietly = 1
            try:
                piece(at_, i)
            except ValueError as e:
                if 'шире области' in str(e) or str(e).startswith('variants:'):
                    return i, str(e)
                return None
            except Exception:                # noqa: BLE001 — кусок, читающий холст, без счёта может пойти не так: скажут варианты
                return None
    return None


def _scout_child(h_, piece, n, region, pipe):
    try:
        pipe.send_bytes(pickle.dumps(_scout(h_, piece, n, region), 5))
    except BaseException:                    # noqa: BLE001
        pass
    finally:
        pipe.close()


def _worker(h_, piece, i, region, pipe, on_disk=False):
    try:
        pipe.send_bytes(b'+' + _branch(h_, piece, i, region, on_disk))
    except BaseException as e:               # noqa: BLE001 — родителю: что упало и где
        import traceback
        try:
            pipe.send_bytes(b'-' + pickle.dumps((type(e).__name__, str(e), traceback.format_exc()), 5))
        except Exception:                    # noqa: BLE001
            pass
    finally:
        pipe.close()


def variants(h_, piece, n, region, cores=None, to_folder=None):
    from . import cores as Ya
    n = int(n)
    if n < 1:
        raise ValueError('варианты: n — от 1')
    if not callable(piece):
        raise TypeError('варианты: кусок — функция кусок(участок, i)')
    x0, y0, x1, y1 = (int(round(v)) for v in region)
    x0, y0 = max(x0, h_.x0), max(y0, h_.y0)
    x1, y1 = min(x1, h_.x0 + h_.width), min(y1, h_.y0 + h_.height)
    if x1 - x0 < 1 or y1 - y0 < 1:
        raise ValueError(f'варианты: область {tuple(region)} вне холста')
    region = (x0, y0, x1, y1)
    if not Ya.can():
        raise RuntimeError('варианты: этот процесс — сам процесс счёта (демон), ветвей ему не завести')
    h_.compute()
    if cores is None:
        cores = h_.__dict__.get('_core_count')
        cores = Ya.number_cores(None) if cores is None else cores
    k = max(1, min(int(cores), CEILING, n))
    g_ = _Group()
    g_.canvas, g_.fixes, g_.called = h_, h_.__dict__.get('_fixes', 0), False
    g_.brushes = {id(k_): k_ for k_ in _brushes_process()}     # держим: id кисти в ветви — тот же объект здесь
    medium = get_context('fork')
    scouting, its = medium.Pipe(duplex=False)  # У-2: рамки всех мазков куска — разведкой рядом со счётом: шире области — стоп сразу
    scout = medium.Process(target=_scout_child, args=(h_, piece, n, region, its), daemon=True)
    scout.start()
    its.close()
    wait, go, ready, error = list(range(n)), {}, {}, None
    while (wait and error is None) or go:
        while wait and len(go) < k - (scouting is not None and k >= CEILING) and error is None:   # с разведкой — не больше 16 процессов
            i = wait.pop(0)
            our, its = medium.Pipe(duplex=False)
            p_ = medium.Process(target=_worker, args=(h_, piece, i, region, its, to_folder is not None), daemon=True)
            p_.start()
            its.close()
            go[our] = (i, p_, [])
        for pipe in wait(list(go) + ([scouting] if scouting is not None else [])):
            if pipe is scouting:
                try:
                    result = pickle.loads(scouting.recv_bytes())
                except EOFError:
                    result = None
                scouting.close()
                scout.join()
                scouting = None
                if result is not None:
                    error = (result[0], ('ValueError', result[1] + ' (рамки мазков сверены до счёта вариантов)', ''))
                    break
                continue
            i, p_, pieces = go[pipe]
            try:
                pieces.append(pipe.recv_bytes())
            except EOFError:
                pass
            else:
                continue
            pipe.close()
            p_.join()
            del go[pipe]
            if not pieces:
                error = error or (i, ('RuntimeError', f'процесс варианта упал (код {p_.exitcode})', ''))
            elif pieces[0][:1] == b'-':
                error = error or (i, pickle.loads(pieces[0][1:]))
            else:
                ready[i] = pieces[0][1:]
            if error is not None:
                break
        if error is not None:               # У-2: прочие варианты не досчитывать — ошибка сразу
            for t_, (_, p2, _) in list(go.items()):
                p2.terminate()
                p2.join()
                t_.close()
            go.clear()
    if scouting is not None:
        scout.terminate()
        scout.join()
        scouting.close()
    if error is not None:
        i, (name, text, trace) = error
        type_ = {'ValueError': ValueError, 'TypeError': TypeError, 'KeyError': KeyError}.get(name, RuntimeError)
        raise type_(f'варианты: вариант {i}: {name}: {text}' + (f'\n--- в процессе варианта:\n{trace}' if trace else ''))
    response = []
    for i in range(n):
        picture, otvet_b, words, data, resp_ = pickle.loads(ready.pop(i))
        in_ = Variant()
        in_.number, in_.picture, in_.response, in_.region, in_.words = i, picture, pickle.loads(otvet_b), region, words
        in_.sameness, in_.folder, in_._disk = resp_, None, None
        in_._data, in_._group = data, g_
        response.append(in_)
    identical = {}
    for in_ in response:
        identical.setdefault(in_.picture.tobytes(), []).append(in_.number)
    if n > 1 and len(identical) < n:
        pairs = [v for v in identical.values() if len(v) > 1]
        warnings.warn(f'варианты: одинаковые картинки у вариантов {pairs} — кусок не различает i (сиды мазков — из '
                      'сида листа, этапа, объекта пометки и точек: разные i — разные точки, цвета или объект пометки)', stacklevel=3)
    if to_folder is not None:
        _on_disk(h_, response, to_folder)
    return response


# ------------------------------------------------------------------ М-8: варианты на диске
FORMAT = 2                  # вариант.pkl — pickle словаря, сжатый zlib; 2 (М-8-2) — отпечаток по области


def _hash(a):
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(f'{a.dtype.str}{a.shape}'.encode() + a.tobytes()).hexdigest()[:20]


def _json(v):
    return json.loads(json.dumps(v, ensure_ascii=False, default=str))


def imprint(h_, region=None):
    """М-8: отпечаток холста — то, от чего зависят мазки куска и что `сохранить` кладёт в `.npz`: размер, грунт,
    масштаб, зерно, сид, счётчик мазков, этап и объект пометки, повторы сидов, слои по порядку и хеш каждого их поля.
    М-8-2: с `область` (x0, y0, x1, y1) поля слоёв хешируются только в ней — кусок вне области не читает и не пишет
    (рамки сверены до счёта), `взять` кладёт только её; вне области от слоя берётся одно — есть ли там сырое (ответ
    участка мягкой кисти, `Холст.участок`). Без `область` — поля целиком. Тот же холст после `сохранить` и
    `загрузить` — тот же отпечаток. Словарь (JSON)."""
    from .canvas import Layer
    h_.compute()
    replays = sorted((h_._replays or {}).items())
    if region is None:
        layers = [[name, {p_: (None if getattr(with_, p_) is None else _hash(getattr(with_, p_))) for p_ in Layer._ALL}]
                for name, with_ in h_.layers.items()]
    else:
        at_ = h_.section(region)          # срезы плиток той же сетки — память и время только области
        layers = [[name, dict({p_: (None if getattr(with_, p_) is None else _hash(getattr(with_, p_))) for p_ in Layer._ALL},
                           wet_outside=bool(getattr(with_, '_wet', False)))]
                for name, with_ in at_.layers.items()]
    return _json({'size': [h_.full_width, h_.full_height], 'ground': list(h_.ground_srgb), 'px_on_mm': h_.px_on_mm,
                  'grain': None if h_.grain is None else list(h_.grain), 'seed': h_.seed, 'counter': h_._counter,
                  'stage': h_._stage, 'subject': h_._subject,
                  'replays': _hash(np.array(replays, np.uint64).reshape(-1, 2)), 'region': region and list(region),
                  'layers': layers})


_WORDS = {'size': 'размер холста', 'ground': 'ground', 'px_on_mm': 'px_on_mm', 'grain': 'grain', 'seed': 'сид листа',
          'counter': 'счётчик мазков', 'stage': 'этап пометки', 'subject': 'объект пометки', 'replays': 'повторы сидов'}


def _difference(was, exists):
    """Что не так словами: у вариантов … — у холста …"""
    r_ = []
    for k_, word in _WORDS.items():
        if was.get(k_) != exists.get(k_):
            r_.append(f'{word}: у вариантов {was.get(k_)!r}, у холста {exists.get(k_)!r}' if k_ != 'replays' else word + ' иные')
    sb, se = dict((and_, p_) for and_, p_ in was['layers']), dict((and_, p_) for and_, p_ in exists['layers'])
    if list(sb) != list(se):
        r_.append(f'слои: у вариантов {list(sb)}, у холста {list(se)}')
    for name in sb:
        if name in se and sb[name] != se[name]:
            r_.append(f'слой «{name}»: иные поля ' + ', '.join('сырое вне области' if p_ == 'wet_outside' else p_
                                                           for p_ in sb[name] if sb[name][p_] != se[name].get(p_)))
    return r_


def _write_atomically(path, bytes_):
    with open(path + '.part', 'wb') as f:
        f.write(bytes_)
    os.replace(path + '.part', path)


def _png(path, a8):
    from PIL import Image
    Image.fromarray(a8).save(path + '.part.png')
    os.replace(path + '.part.png', path)


def _briefly(v, n=40):
    t_ = repr(v)
    return t_ if len(t_) <= n else t_[:n - 1] + '…'


def _on_disk(h_, vv, to_folder):
    """М-8: варианты — в `<папка>/<i>/`, лист `рядом.png` и `варианты.json` — в папку."""
    from .eye import _to_8, _sheet, view
    from .paint import from_linear
    folder = os.path.abspath(os.path.expanduser(os.fspath(to_folder)))
    os.makedirs(folder, exist_ok=True)
    for name in os.listdir(folder):           # прежние варианты этой папки с номером ≥ n — убрать: лист и номера — одного вызова
        if name.isdigit() and int(name) >= len(vv) and os.path.isfile(os.path.join(folder, name, 'variant.pkl')):
            shutil.rmtree(os.path.join(folder, name))
    rep = imprint(h_, vv[0].region)
    zh_ = getattr(h_, 'journal', None)
    journal_to = None if zh_ is None else _json({'brushes': zh_.number, 'stage': zh_.stage, 'subject': zh_.subject})
    empty_before = dict(getattr(h_, 'empties', {}))
    panels, signatures = [view(h_, vv[0].region)], ['холст сейчас']
    for in_ in vv:
        dest = os.path.join(folder, str(in_.number))
        os.makedirs(dest, exist_ok=True)
        journal_rows = pickle.loads(in_._data)['journal']
        _write_atomically(os.path.join(dest, 'variant.pkl'), zlib.compress(pickle.dumps(
            {'format': FORMAT, 'number': in_.number, 'region': in_.region, 'picture': in_.picture,
             'response': pickle.dumps(in_.response, 5), 'words': in_.words, 'sameness': in_.sameness, 'data': in_._data,
             'imprint': rep, 'journal_to': journal_to, 'empty_before': empty_before}, 5), 3))
        a8 = _to_8(np.clip(from_linear(in_.picture) * 255.0, 0.0, 255.0))
        _png(os.path.join(dest, 'picture.png'), a8)
        zh_fail = os.path.join(dest, 'journal.jsonl')
        if journal_rows is not None:
            _write_atomically(zh_fail, journal_rows['bytes_'])
        elif os.path.exists(zh_fail):
            os.remove(zh_fail)
        resp_ = in_.sameness
        _write_atomically(os.path.join(dest, 'variant.json'), json.dumps(_json(
            {'number': in_.number, 'region': list(in_.region), 'response': in_.response, 'words': [t_ for _, t_ in in_.words],
             'sameness': None if resp_ is None else round(float(resp_.score), 3),
             'line_count_journal': None if journal_rows is None else journal_rows['bytes_'].count(b'\n'),
             'take': f"х = Холст.загрузить(<тот же .npz>, журнал=<тот же журнал>); х.взять({dest!r})"}),
            ensure_ascii=False, indent=1).encode('utf-8'))
        in_.folder = dest
        panels.append(a8)
        signatures.append(f'{in_.number}' + ('' if in_.response is None else ': ' + _briefly(in_.response)))
    _sheet(panels, signatures, os.path.join(folder, 'nearby.png'))
    _write_atomically(os.path.join(folder, 'variants.json'), json.dumps(_json(
        {'n': len(vv), 'region': list(vv[0].region), 'nearby': 'nearby.png', 'journal_to': journal_to, 'imprint': rep}),
        ensure_ascii=False, indent=1).encode('utf-8'))


def _from_disk(bytes_, what, file_name, own_paint):
    """С-1: pickle из файла варианта. Чужая папка (своя=False) — чтецом `распаковка`: только то, что движок сам пишет
    в вариант; иное имя или вызов в файле — ValueError до того, как оно выполнено. своя=True — обычный pickle (он
    выполняет то, что названо в файле): только для папки, что считал сам."""
    if own_paint:
        return pickle.loads(bytes_)
    try:
        return unpacking.read(bytes_)
    except unpacking.Foreign as e:
        raise ValueError(
            f'взять: {file_name} — {what}: {e}; такого движок в вариант не пишет, файл не прочитан: обычное чтение pickle '
            'выполнило бы код из файла. Папку считал сам (кусок вернул объект своего класса или положил его в кисть) — '
            'х.взять(путь, своя=True); папка чужая (прислана, скачана, из архива) — не брать, посчитать варианты у себя'
        ) from None


def read(path, own_paint=False):
    """М-8: вариант с диска (`<папка>/<i>` от `варианты(…, в_папку=)`) — `Вариант` с картинкой, ответом, словами и
    однообразием, как в том процессе; положить — `х.взять(путь)` или `х.взять(прочесть(путь))`.
    С-1: файл читается без выполнения кода из него — папку можно брать и чужую; в файле что-то кроме данных движка
    (числа, строки, массивы, словари, кисти, краски, ответы мазков) — ValueError, какое имя. своя=True — читать обычным
    pickle: для своей папки, где кусок вернул объект своего класса; чужой папке так не верить."""
    dest = os.path.abspath(os.path.expanduser(os.fspath(path)))
    file_name = os.path.join(dest, 'variant.pkl') if os.path.isdir(dest) else dest
    if not os.path.isfile(file_name):
        raise FileNotFoundError(f'взять: варианта нет — {file_name} не найден (папка — `<в_папку>/<номер>`, как у '
                                'варианты(…, в_папку=))')
    with open(file_name, 'rb') as f:
        try:
            z_ = _from_disk(zlib.decompress(f.read()), 'в файле', file_name, own_paint)
        except (zlib.error, pickle.UnpicklingError, EOFError):
            z_ = None
    if not isinstance(z_, dict) or z_.get('format') != FORMAT:
        raise ValueError(f'взять: {file_name} — не вариант этого движка (формат {z_.get("format") if isinstance(z_, dict) else "?"}, '
                         f'нужен {FORMAT}); посчитать варианты заново')
    in_ = Variant()
    try:
        in_.number, in_.region, in_.picture, in_.words = z_['number'], tuple(z_['region']), z_['picture'], z_['words']
        in_.response, in_.sameness, in_.folder = _from_disk(z_['response'], 'в ответе куска', file_name, own_paint), z_['sameness'], os.path.dirname(file_name)
        in_._data, in_._group = z_['data'], None
        in_._disk = {'imprint': z_['imprint'], 'journal_to': z_['journal_to'], 'empty_before': z_['empty_before'],
                   'own_paint': bool(own_paint), 'file_name': file_name}
        if not isinstance(in_._data, bytes):
            raise TypeError('data')
    except (KeyError, TypeError, pickle.UnpicklingError, EOFError) as e:
        raise ValueError(f'взять: {file_name} — файл варианта не цел ({type(e).__name__}: {e}); посчитать варианты заново') from None
    return in_


def _v_holst(h_, in_, d_):
    """Поля слоёв области и счётчик сидов варианта — в холст (`вписать`)."""
    from .canvas import Canvas, Layer
    at_ = Canvas.__new__(Canvas)
    x0, y0, x1, y1 = in_.region
    at_.x0, at_.y0, at_.width, at_.height = x0, y0, x1 - x0, y1 - y0
    at_._layers = {}
    for name, fields in d_['layers'].items():
        with_ = Layer.__new__(Layer)
        for p_, z_ in fields.items():
            if z_ is not None or p_ in Layer._FIELDS:
                setattr(with_, p_, _inwards(z_))
        at_._layers[name] = with_
    at_._counter, at_._replays, at_._stage, at_._subject = d_['counter'], d_['replays'], d_['stage'], d_['subject']
    at_._outside_journal = False
    h_.fit(at_)


def _say(in_):
    from .canvas import Emptystroke
    for kind, text in in_.words:
        warnings.warn(Emptystroke(text) if kind == 'Emptystroke' else UserWarning(text), stacklevel=4)


def _take_from_disk(h_, in_):
    z_ = in_._disk
    various = _difference(z_['imprint'], imprint(h_, in_.region))
    if various:
        raise ValueError(f'взять: вариант {in_.folder} считан с другого холста — ' + '; '.join(various) + '. Варианты на диск '
                         'считать с сохранённого холста (`сохранить`, затем `варианты(…, в_папку=)`) и брать в холст, '
                         '`загрузить`-нутый из того же .npz, до новых мазков; иначе — посчитать варианты заново')
    try:
        d_ = _from_disk(in_._data, 'в данных варианта (слои, кисти куска)', z_['file_name'], z_['own_paint'])
    except (pickle.UnpicklingError, EOFError) as e:
        raise ValueError(f'взять: {z_["file_name"]} — файл варианта не цел ({e}); посчитать варианты заново') from None
    zh_ = getattr(h_, 'journal', None)
    journal_rows, until = d_['journal'], z_['journal_to']
    if zh_ is not None:
        if journal_rows is None:
            raise ValueError('взять: варианты считаны с холста без журнала, а этот холст пишет журнал — мазков варианта '
                             'в нём не будет и повтор разойдётся; посчитать варианты с холстом, что пишет журнал')
        exists = _json({'brushes': zh_.number, 'stage': zh_.stage, 'subject': zh_.subject})
        if exists != until:
            raise ValueError(f'взять: журнал холста не на том месте, где был при варианты (кистей названо, этап, объект: '
                             f'у вариантов {until}, у журнала {exists}) — `загрузить` с тем журналом, что писал холст, и '
                             'брать до новых мазков и пометок')
    elif journal_rows is not None:
        warnings.warn('взять: холст не пишет журнал (загружен без журнал=) — строк варианта в журнале не будет; писать '
                      'журнал дальше — Холст.загрузить(…, журнал=)', UserWarning, stacklevel=3)
    _v_holst(h_, in_, d_)
    p_ = dict(getattr(h_, 'empties', {}))     # мазки без следа, что дал кусок, — к счёту этого холста
    for kind, k in d_['empty_strokes'].items():
        p_[kind] = p_.get(kind, 0) + k - z_['empty_before'].get(kind, 0)
    h_.empties = {kind: k for kind, k in p_.items() if k}
    if zh_ is not None:
        zh_._f_.write(journal_rows['bytes_'])
        zh_._f_.flush()
        zh_.line_count += journal_rows['bytes_'].count(b'\n')      # К-3: номер строки журнала; рамок мазков варианта холст не знает
        zh_.number, zh_.stage, zh_.subject = journal_rows['number'], journal_rows['stage'], journal_rows['subject']
    _say(in_)
    return None


def take(h_, in_, own_paint=False):
    if isinstance(in_, (str, os.PathLike)):
        in_ = read(in_, own_paint)
    if not isinstance(in_, Variant):
        raise TypeError('взять: нужен вариант из х.варианты(…) или папка варианта на диске (`<в_папку>/<i>`)')
    if in_._group is None:
        return _take_from_disk(h_, in_)
    g_ = in_._group
    if g_.canvas is not h_:
        if in_.folder is not None:
            raise ValueError(f'взять: вариант не этого холста — с диска его берут путём: х.взять({in_.folder!r})')
        raise ValueError('взять: вариант не этого холста')
    if g_.called:
        raise ValueError('взять: из этих вариантов уже взят один — прочие забыты; новые — х.варианты(…) заново')
    if h_.__dict__.get('_fixes', 0) != g_.fixes:
        raise ValueError('взять: холст менялся после варианты (мазок, сушка, откат, вписать…) — варианты считаны с '
                         'прежнего холста; посчитать их заново')
    d_ = pickle.loads(in_._data)
    g_.called = True
    _v_holst(h_, in_, d_)
    h_.empties = d_['empty_strokes']
    brushes = {}
    for oid, meas, removed, new_drop in d_['brushes']:
        k_ = new_drop if new_drop is not None else g_.brushes[oid]
        for p_ in removed:
            k_.__dict__.pop(p_, None)
        k_.__dict__.update(meas)
        brushes[oid] = k_
    zh_ = getattr(h_, 'journal', None)
    if zh_ is not None and d_['journal'] is not None:
        with_ = d_['journal']
        zh_._f_.write(with_['bytes_'])
        zh_._f_.flush()
        zh_.number, zh_.stage, zh_.subject = with_['number'], with_['stage'], with_['subject']
        for oid, name, fields, ost, paint, *wipes in with_['brushes']:      # хвост Нт-3: шестое — вытираний на прошлом ходе (у прежних вариантов нет)
            k_ = brushes.get(oid) or g_.brushes[oid]
            zh_.brushes.pop(oid, None)
            zh_.brushes[id(k_)] = [k_, name, fields, k_.__dict__.get('_left·') if isinstance(ost, str) and ost == _OWN else ost,
                             k_.__dict__.get('_paint') if isinstance(paint, str) and paint == _OWN else paint,
                             wipes[0] if wipes else None]
    g_.brushes = {}
    _say(in_)
    return None
