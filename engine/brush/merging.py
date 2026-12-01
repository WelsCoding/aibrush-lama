"""Срастание соседних мазков (версия 3, пункт 6а): просвет между прядями открывается и закрывается (затеканием щели,
пряди и борозды на месте); сырая краска,
что не поместилась на кончиках, уходит валом за кромку следа. Протяжка сырой полосы по ходу — `Ноша`: подобранное лежит
на кончике снаружи и сходит первым (`_СРАСТ_ТЯНЕТ`)."""
import numpy as np

from .fast import clamp, cover, along_counts, along_ridge, between_steps, along_hairs

from .paint import from_ks, to_ks, BANDS
from . import numbers as CH_
from .numbers import _TAPE_STEP
from .strands import _noise


def _bridges(rng, N, m, ds, slit, bridge):
    """(N, m), 0–1: вдоль хода щель живёт `щель` px (от и до), потом её на `мост` px затягивает краска — и снова.
    У каждого столбца свой счёт; края перемычки плавные (пара px)."""
    r = np.zeros((N, m))
    s = np.arange(N) * ds
    for j in range(m):
        x = -rng.uniform(0.0, slit[1])
        while x < s[-1]:
            x += rng.uniform(*slit)
            d_ = rng.uniform(*bridge)
            r[:, j] = np.maximum(r[:, j], clamp(np.minimum(s - x, x + d_ - s) / 2.0 + 0.5, 0.0, 1.0))
            x += d_
    return r


class Gap:
    """Просвет между прядями открывается и закрывается — краской, а не местом пряди: пряди и борозды стоят где стояли.
    Тонкая сырая краска двух соседних прядей то смыкается через щель плёнкой (щель затекла: краска взята у крайних
    гребней этих прядей, цвет — их же), то стянута каждая к своей пряди, и края у щели кладут тоньше (щель открыта) —
    щель живёт от половины до полутора ширин кисти, потом её затягивает перемычка. То же у бока кисти: отошедшую внутрь крайнюю прядь краска возвращает на линию кисти,
    не дальше. Густая краска держит пряди обоймой: у неё этого нет."""

    both_edges = False   # К8б: плёнка щели — не толще, чем кладёт беднейшая из двух прядей (у кисти, которую раскрывает рука)

    def __init__(self, rng, with_, sticky, leaving, thick, N, ds, W):
        slit, bridge, opening, threshold, self.share, self.overlap = CH_._MERGE_GAP
        self.exists = with_.ns >= 2 and thick < 1.0 and (self.share > 0.0 or opening > 0.0)
        if not self.exists:
            return
        ns = with_.ns
        self.lev = np.array([(with_.center - with_.halfwidth)[with_.strand == j].min() for j in range(ns)])
        self.is_right = np.array([(with_.center + with_.halfwidth)[with_.strand == j].max() for j in range(ns)])
        self.kr_l = np.array([np.nonzero(with_.strand == j)[0].min() for j in range(ns)])      # крайние гребни пряди
        self.kr_p = np.array([np.nonzero(with_.strand == j)[0].max() for j in range(ns)])
        axis = with_.axis_strands
        # на сколько бок кисти отошёл внутрь от её линии, px (слева, справа)
        self.moved_away = np.stack([clamp((axis[0] + (self.lev[0] - axis[0]) * sticky[:, 0] + leaving[:, 0]) - self.lev[0], 0.0, None),
                                clamp(self.is_right[-1] - (axis[-1] + (self.is_right[-1] - axis[-1]) * sticky[:, -1] + leaving[:, -1]), 0.0, None)], axis=1)
        # ширина плёнки, px: щель между прядями (как они встали) и нахлёст на оба края; у бока — от края до линии кисти
        gap = clamp((axis[None, 1:] + (self.lev[1:] - axis[1:])[None, :] * sticky[:, 1:] + leaving[:, 1:])
                        - (axis[None, :-1] + (self.is_right[:-1] - axis[:-1])[None, :] * sticky[:, :-1] + leaving[:, :-1]), 0.0, None)
        self.width = np.concatenate([gap + 2.0 * self.overlap, self.moved_away + self.overlap], axis=1)
        thin_factor = 1.0 - thick
        # ns − 1 щелей и два бока кисти. Затягивает ту щель, что есть: сомкнутым прядям и вставшему на линию боку нечего
        is_slit = np.concatenate([clamp(gap / 0.4, 0.0, 1.0), clamp(self.moved_away / 0.3, 0.0, 1.0)], axis=1)
        self.numb = _bridges(rng, N, ns + 1, ds, (slit[0] * W, slit[1] * W), (max(bridge[0] * W, 3.0), max(bridge[1] * W, 5.0))) * is_slit * thin_factor
        # между перемычками края прядей то и дело стянуты каждый к своей пряди — щель шире
        self.seam_open = clamp((-_noise(rng, N, ns + 1, max(0.4 * W, 6.0) / ds) - threshold) / 0.6, 0.0, 1.0) * (1.0 - self.numb) * thin_factor
        opening = max(opening, 1e-6)
        # края у открытой щели кладут тоньше: на `раскрытие` px от границы пряди
        pr_m = with_.strand[with_.ridge_center]
        u_p = clamp(1.0 - (self.is_right[pr_m] - with_.u) / opening, 0.0, 1.0)
        u_l = clamp(1.0 - (with_.u - self.lev[pr_m]) / opening, 0.0, 1.0)
        shch_p = np.where(pr_m < ns - 1, pr_m, ns)                    # номер щели справа от отсчёта (у последней пряди — правый бок)
        shch_l = np.where(pr_m > 0, pr_m - 1, ns - 1)                 # слева (у первой — левый бок)
        self.thinner = clamp(1.0 - self.seam_open[:, shch_p] * u_p[None, :] - self.seam_open[:, shch_l] * u_l[None, :], 0.0, 1.0)

    def open_seam(self, D, with_, wid, tau_ds, touched_flag=None):
        """Отсчёты следа D (N, nm): у открытой щели тоньше; у затёкшей крайние гребни отдают краску плёнке.
        К6, "ridges": задет (N, nm) — насколько выборку профиля задел верх лежащего гребня (`зерно.Рвёт.заполнен`). Верх
        снимает краску с ворса куском, а кусок шире щели между прядями: где верх задели края обеих соседних прядей, щель
        под ним закрыта краской этих краёв, той же толщины — кусок на гребне щелью кисти поперёк не разрезан."""
        if not self.exists:
            return D
        piece = None
        if touched_flag is not None:
            left_side, right_side = np.searchsorted(with_.ridge_center, self.kr_p[:-1], side='right') - 1, np.searchsorted(with_.ridge_center, self.kr_l[1:])
            piece = np.concatenate([np.minimum(touched_flag[:, left_side], touched_flag[:, right_side]), np.zeros((len(touched_flag), 2))], axis=1)
            self.numb = np.maximum(self.numb, piece)
        D = D * self.thinner
        g_ = with_.ridge_center
        n = np.maximum(np.bincount(g_, minlength=with_.nr), 1)
        total = (np.add.reduceat(D, np.searchsorted(g_, np.arange(with_.nr)), axis=1) if np.all(np.diff(g_) >= 0) and len(np.unique(g_)) == with_.nr
                 else np.stack([D[:, g_ == q].sum(axis=1) for q in range(with_.nr)], axis=1))   # (N, nr)
        a = np.concatenate([self.kr_p[:-1], [self.kr_l[0], self.kr_p[-1]]])               # гребни по сторонам щели; у бока — один
        b = np.concatenate([self.kr_l[1:], [self.kr_l[0], self.kr_p[-1]]])
        # плёнка на px ширины щели: тонкая, едва кроет (`доля` толщин полного укрытия) — и не толще, чем кладут соседи
        # (на отсчёт — среднее двух крайних гребней): сухие пряди щель не затянут, борозда на дне щели остаётся
        neighbours = np.minimum(total[:, a] / n[a], total[:, b] / n[b]) if self.both_edges else 0.5 * (total[:, a] / n[a] + total[:, b] / n[b])
        # (К8б, `оба`: щель затягивают края обеих прядей; прядь, которую нажим ещё не донёс до холста, края не даёт, и
        # плёнка от соседки к ней не идёт — иначе у недожатого края вставала бледная плашка)
        self.on_px = self.numb * np.minimum(self.share * tau_ds, neighbours / wid)
        if piece is not None:
            self.on_px = np.maximum(self.on_px, piece * 0.5 * (total[:, a] / n[a] + total[:, b] / n[b]) / wid)
        self.a, self.b = a, b
        # что ушло плёнкой, крайние гребни не доложили (поровну с двух сторон щели; у бока — один гребень)
        taken_count = 0.5 * self.on_px * self.width
        share = np.zeros_like(total)
        np.add.at(share, (slice(None), a), taken_count / np.maximum(total[:, a], 1e-12))
        np.add.at(share, (slice(None), b), taken_count / np.maximum(total[:, b], 1e-12))
        return D * (1.0 - clamp(share, 0.0, 0.6))[:, g_]

    def v_rastr(self, xs, ys, weights, with_, D, on_canvas, lag, fin, cveta, i0, ax, ay, width_share, bx0, by0, width_share0=None, along=None, askew=None):
        """Дописать отсчёты плёнки в затёкших щелях; сколько легло плёнкой, столько крайние гребни не доложили.
        Щель — между следами двух прядей, поперёк их хода. Кончики прядей отстают от кисти каждый на своё (`вдоль(отст,
        конч)`, px вдоль ворса), и у кисти, чья ось не поперёк ворса (повёрнута рукой, К1; дуга), разница отставаний ложится
        на ось кисти долей `вкось` (N,) — косинус угла между осью и ворсом. Это не ширина щели: плёнка шла бы по оси
        кисти на всю разницу отставаний — ровной плашкой поперёк прядей в хвосте схода, где пряди отстают врозь. Из
        расстояния по оси она вычитается; плёнка идёт от края пряди по оси кисти до следа соседней."""
        if not self.exists:
            return xs, ys, weights
        ns = with_.ns
        # границы прядей на холсте: правый край пряди j и левый край пряди j+1; у боков — край кисти
        u = np.concatenate([self.is_right[:-1], self.lev[1:], [self.lev[0], self.is_right[-1]]])
        pr = np.concatenate([np.arange(ns - 1), np.arange(1, ns), [0, ns - 1]])
        gr = np.concatenate([self.kr_p[:-1], self.kr_l[1:], [self.kr_l[0], self.kr_p[-1]]])
        X, Y = on_canvas(u, pr, lag[gr], fin[gr])
        m = ns - 1
        apart = None if along is None or m < 1 else (lambda vd: (vd[:, m:2 * m] - vd[:, :m]) * askew[:, None])(along(lag[gr], fin[gr]))   # (N, m): доля разницы отставаний краёв щели на оси кисти
        Xa, Ya, Xb, Yb = X[:, :m], Y[:, :m], X[:, m:2 * m], Y[:, m:2 * m]
        # п. 18в: число отсчётов плёнки в щели считается по ходу, каким он был бы без хвоста плашмя (`расп0`): иначе хвост
        # менял бы его для всего хода, и плёнка перемычек в теле ложилась бы на 1e-4 иначе
        X0, Y0 = (X, Y) if width_share0 is None else on_canvas(u, pr, lag[gr], fin[gr], was=True)
        step = 0.5
        add = ([], [], [], [])
        for q in range(ns + 1):
            if q < m:
                x0, y0 = Xa[:, q], Ya[:, q]
                gap = clamp((Xb[:, q] - x0) * ax + (Yb[:, q] - y0) * ay - (0.0 if apart is None else apart[:, q]), 0.0, None)
                from2, until = -self.overlap * np.ones(len(gap)), gap + self.overlap
            else:
                # бок кисти: от отошедшего края до линии кисти, внутрь — на тот же нахлёст
                sign = -1.0 if q == m else 1.0
                x0, y0 = X[:, 2 * m + (q - m)], Y[:, 2 * m + (q - m)]
                outside = self.moved_away[:, q - m] * width_share
                from2, until = (-outside, self.overlap * np.ones(len(outside))) if sign < 0 else (-self.overlap * np.ones(len(outside)), outside)
            ii = np.nonzero(self.on_px[:, q] > 0.0)[0]
            if len(ii) == 0:
                continue
            wider = (until - from2) if width_share0 is None else ((clamp((X0[:, m + q] - X0[:, q]) * ax + (Y0[:, m + q] - Y0[:, q]) * ay - (0.0 if apart is None else apart[:, q]), 0.0, None) + 2.0 * self.overlap) if q < m else self.moved_away[:, q - m] * width_share0 + self.overlap)
            k = int(np.ceil(float(wider[ii].max()) / step)) + 1
            t = (np.arange(k) + 0.5) / k
            pos = from2[ii, None] + (until - from2)[ii, None] * t[None, :]                            # px поперёк от края пряди
            d = np.broadcast_to((self.on_px[ii, q] * (until - from2)[ii] / k)[:, None], pos.shape)
            c_ = 0.5 * (cveta[i0[ii], self.a[q]] + cveta[i0[ii], self.b[q]])
            add[0].append((x0[ii, None] + pos * ax[ii, None] - bx0).ravel())
            add[1].append((y0[ii, None] + pos * ay[ii, None] - by0).ravel())
            add[2].append(d.ravel())
            add[3].append(np.repeat(c_, k, axis=0))
        if not add[0]:
            return xs, ys, weights
        d, c_ = np.concatenate(add[2]), np.concatenate(add[3])
        owns = [d, d * c_[:, 0], d * c_[:, 1], d * c_[:, 2]]
        weights = [np.concatenate([w, owns[i] if i < 4 else np.zeros(len(d))]) for i, w in enumerate(weights)]
        return np.concatenate([xs, np.concatenate(add[0])]), np.concatenate([ys, np.concatenate(add[1])]), weights


class Jets:
    """Струи лежащей краски в теле мазка по сырому (6а-1). Гребень кладёт свою краску; волосок, что идёт кончиком
    в лежащей сырой краске, своей под собой не оставляет: в его борозде остаётся цвет лежащей — струёй вдоль ворса.
    Какой волосок идёт в лежащей, а какой по подушке своей краски — от его жёсткости (на весь мазок) и медленно гуляет
    вдоль хода; в воздухе (проскок) волосок ничего не скребёт. Подобранное кончиком (`Ноша`) сходит в ту же струю,
    а не красит гребень. Только у тонкой краски: пастозная кроет телом."""

    def __init__(self, rng, with_, bor, N, ds, W, thick):
        threshold, transition, hard, slow, length, wider = CH_._MERGE_JET[:6]
        self.exists = with_.led is not None and bor is not None and thick < 1.0 and with_.nr >= 3
        if not self.exists:
            return
        nv = with_.nr - 1
        z = (clamp(with_.presses, 0.75, 1.25) - 1.0) / 0.25
        force = clamp((hard * z[None, :] + slow * _noise(rng, N, nv, length * W / ds) - threshold) / transition + 0.5, 0.0, 1.0)
        force = force * force * (3.0 - 2.0 * force) * clamp(bor[0] / 0.3, 0.0, 1.0)      # в воздухе глубина борозды 0
        force[:, 0] = force[:, -1] = 0.0                            # кромку следа ведут бок и край, не струя
        t = clamp(with_.d_led[None, :] / (with_.halfb[None, :] * bor[1] * wider)[:, with_.led], 0.0, 1.0)
        self.L = force[:, with_.led] * (1.0 - t * t * (3.0 - 2.0 * t)) * (1.0 - thick)        # (N, nm): 1 — струя, 0 — гребень
        n = np.maximum(np.bincount(with_.ridge_center, minlength=with_.nr), 1)
        self.share = np.stack([np.bincount(with_.ridge_center, weights=r, minlength=with_.nr) for r in self.L]) / n[None, :]   # (N, nr)
        self.equal = max(thick, CH_._MERGE_JET[8])                                        # такая доля прежнего закона (ноша красит гребень) остаётся

    @staticmethod
    def rim(thick):
        """Во сколько раз мельче «кромка на сырой краске»: у тонкой краски она шла во всю кисть, и гребни своей не давали."""
        return thick + (1.0 - thick) * CH_._MERGE_JET[6] if CH_._MERGE_JET_ON else 1.0

    @staticmethod
    def for_(rng, with_, bor, N, ds, W, thick, ridge, ic):
        """Струи мазка или None: выключено, по сухому, мастихин, пастозная краска."""
        if not CH_._MERGE_JET_ON or ridge is None or ridge.burden is None:
            return None
        jets = Jets(np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0]), with_, bor, N, ds, W, thick)
        if not jets.exists:
            return None
        jets.steps(ic, with_.nr)
        return jets

    def holds(self, c, takes, burden, lays):
        """Сколько лежащей краски гребень снимает с холста за шаг. В струе лежащая остаётся на месте, меж струй кончик
        снимает её, как снимал: сколько берёт, решает место на кончике (`Вал.перелив`), а не струи. Струи решают, куда
        снятое идёт: ношей — не больше, чем сойдёт в струи гребня за срок ноши (`кладёт` — что гребень кладёт за шаг;
        `self.место`), остальное мешается в каплю (грязная кисть), на холсте не остаётся и за кромку не идёт."""
        self.spot = np.maximum(burden.step_count * self.dolya_k[c] * lays - burden.volume, 0.0)
        return takes * (1.0 - self.dolya_k[c])

    def v_plenku(self, d, c_, i0, i1, f0, f1, g_, ii, jj, edge):
        """Отсчёты плёнки: в струе под волоском своей краски нет — там лежащая (на месте) или подобранная (ношей)."""
        no_own, burden_fn = self.on_path(i0, i1, f0, f1, g_)
        d_n = d * along_counts(burden_fn, ii, jj)
        self.exchange = d_n                                          # сколько ноши легло в струю, столько лежащей волосок там снял
        d = d * (1.0 - along_counts(no_own, ii, jj))
        # цвет ноши между двумя шагами переноса — с весом того, сколько её на каждом шаге сошло: у шага без ноши цвета нет
        # (её К-С — нули, а это белое), и без веса он подмешивал белое в начало и конец каждой струи ноши (Дв103, Д1)
        c_n, v0, v1 = from_ks(self.ks), along_hairs(self.burden_fn[i0] * f0, g_, ii, jj)[:, None], along_hairs(self.burden_fn[i1] * f1, g_, ii, jj)[:, None]
        c_n = (along_ridge(c_n, i0, g_, ii, jj) * v0 + along_ridge(c_n, i1, g_, ii, jj) * v1) / np.maximum(v0 + v1, 1e-300)
        d = d if edge is None else d * edge.lays(i0, i1, f0, f1, g_, ii, jj)
        krai_v = [] if edge is None else [d * edge.share(i0, i1, f0, f1, g_, ii, jj)]
        return d + d_n, (c_ * d[:, None] + c_n * d_n[:, None]) / np.maximum(d + d_n, 1e-12)[:, None], edge, krai_v

    def removed(self, removed, i0, i1, f0, f1, g_, ii, jj, edge):
        """Съём по отсчётам: в струе лежащая не снята, меж струй — снята та же всего; у бока — по ноше волоска
        (`Край.с_тела`); в струе ноша ложится взамен лежащей (`обмен`)."""
        removed = removed / np.maximum(1.0 - between_steps(self.dolya_k, i0, i1, f0, f1, g_, ii, jj), 0.05) * (1.0 - along_counts(self.L, ii, jj))
        return (removed if edge is None else edge.s_tela(removed, ii, jj)) + self.exchange

    @staticmethod
    def level(h, touches, blur):
        """Лежащая сырая краска под кистью после съёма: волосок в струе идёт в ней и её разглаживает — струя остаётся
        цветом, а не гребнем толщины (кисть сняла меж струй, в струе не сняла). Объём тот же."""
        return h + (blur(h, 2) - h) * touches

    @staticmethod
    def under_brush(touches):
        """Щель между прядями уже 2 px лежит под кистью: волоски идут по обе её стороны и сырую краску в ней двигают
        так же, как под собой. Без этого по сырому в щели стояла нетронутая стенка лежащей краски в 1 px (по бокам
        снято на четверть плёнки) и под углом к растру дробилась в пунктир вдоль гребня (6а-2, Движок 24).
        Наружу, за кромку следа, не идёт: сначала наибольшее по 3×3, потом наименьшее."""
        def window(a, f, edge):
            p = cover(a, 1, edge)
            r = p[1:-1, 1:-1]
            for dy in range(3):
                for dx in range(3):
                    r = f(r, p[dy:dy + a.shape[0], dx:dx + a.shape[1]])
            return r
        return np.maximum(touches, window(window(touches, np.maximum, 0.0), np.minimum, 0.0))

    def steps(self, ic, nr):
        self.dolya_k = self.share[ic]
        self.v_syrom = np.zeros((len(ic), nr))                    # струя открыта: волосок в лежащей сырой краске или несёт её
        self.burden_fn = np.zeros((len(ic), nr))                      # такая доля струи заполнена подобранной краской
        self.ks = np.zeros((len(ic), nr, 2 * BANDS))

    def on_path(self, i0, i1, f0, f1, g_):
        """(N, nm): доля своей краски, что волосок не оставил; доля плёнки, что легла в струю подобранной."""
        a = (self.v_syrom[i0] * f0 + self.v_syrom[i1] * f1)[:, g_]
        g = (self.burden_fn[i0] * f0 + self.burden_fn[i1] * f1)[:, g_]
        return self.L * a, self.L * g


class Edge:
    """Края мазка по сырому (6а-2): вход, бок и отрыв без дощечки. Кончик, севший в сырую краску, первые доли ширины
    кисти несёт её на себе: что он кладёт, меняется местами с лежащей (плёнка на этом месте — лежащая краска, своя
    осталась на кончике), свой тон набирается по ходу — у каждого гребня на своей длине. Крайние волоски несут мало
    краски и прижаты слабее: они идут в лежащей краске и двигают её, а своей поверх не кладут. Гребень, который рука
    поднимает, идёт в лежащей с того нажима, что у него остался сверх порога касания, — у каждого гребня со своего.
    Объём слоя тот же: сколько плёнки заменено лежащей, столько лежащей с этого места снято (`укладка.py`, «края по
    сырому»). Только со струями; по грунту и по сухому края прежние; пастозная на отрыве и у бока кроет телом."""

    def __init__(self, rng, with_, N, Nc, ds, W, thick, step_k, kas_k, wet_films, share_pressure, reserve, ic):
        """`кас_к` (Nc, nr) — касание гребней по шагам переноса (шаг `шаг_к` px); `сыр_плёнок` — лежащая сырая краска
        под гребнем в толщинах плёнки мазка; `доля_нажима` (N,) и `запас_г` (N, nr) — нажим руки и запас нажима гребня
        сверх порога касания по шагам пути; `ic` — шаги пути, на которых считается перенос."""
        entry, flank, kon, stroke_t = CH_._MERGE_EDGE[:4]
        along_canvas = step_k * np.cumsum(kas_k, axis=0)             # сколько гребень прошёл, касаясь холста, px
        wet_amount = clamp(wet_films / 0.06, 0.0, 1.0)              # 1 — под гребнем сырая краска
        # запас нажима гребня на последнем подъёме руки против того, что был в теле: 1 — до подъёма, 0 — гребень отошёл
        lift = np.arange(N) > N - 1 - int(np.argmax((share_pressure >= 0.97)[::-1]))
        supply = np.where(lift[:, None], reserve / np.maximum(reserve.max(axis=0), 1e-6), 1.0)[ic]
        nr = with_.nr
        thin_factor = 1.0 - thick
        # вход: гребень набирает свой тон за 0,35–0,85 ширины кисти от своего первого касания; короткий удар —
        # не дольше трети своего хода по холсту: иначе он весь остаётся в лежащей и своего тона не доносит
        L = np.minimum(W * rng.uniform(*entry, nr), stroke_t * along_canvas[-1])
        g = clamp(1.0 - along_canvas / np.maximum(L, 1e-6)[None, :], 0.0, 1.0)
        # отрыв: руку поднимают, нажим гребня падает к порогу касания — кончик уже не давит свою краску в холст,
        # а идёт в лежащей; с какой доли своего запаса нажима (`запас`: 1 — до подъёма, 0 — гребень отошёл) —
        # у каждого гребня своё: концы вразнобой, а не чертой
        g2 = clamp(1.0 - supply / rng.uniform(*kon, nr)[None, :], 0.0, 1.0)
        g2 = g2 * g2 * (3.0 - 2.0 * g2) * (along_canvas > 0.0) * float(clamp(2.0 * thin_factor, 0.0, 1.0))
        self.ridge_center = 1.0 - (1.0 - g * thin_factor) * (1.0 - g2)                              # (Nc, nr); сырость — в `доля`
        # отрыв, рельеф (Движок 24): в теле гребень продавливает подушку своей краски, снимает лежащую и кладёт свою;
        # на подъёме руки он продавливать перестаёт (`втир` падает) — и кладёт своей настолько же меньше: слабо прижатый
        # кончик на сырой краске своей не оставляет. Без этого последние 10 px гребень лежащую уже не снимал, а свою
        # клал полной плёнкой поверх: наплыв +0,4 плёнки с обрывом после канавки тела — крючок и тёмное пятно света.
        # Гребень, что и в теле лежал сверху (втирания не было), кладёт как клал
        self.lift = (supply < 1.0) * float(clamp(2.0 * thin_factor, 0.0, 1.0))
        # вход, рельеф (Движок 24): кончик, севший в сырую краску, уже несёт её на себе и больше не берёт — снимать
        # лежащую он начинает по мере того, как набирает свой тон (та же длина у гребня). Без этого канавка тела
        # начиналась уступом на линии первого касания: тёмная черта света поперёк входа
        self.takes = 1.0 - g * thin_factor * wet_amount
        # бок: крайние волоски несут до пятой части краски (тот же закон, что у капли: `укладка.py`, «полная») и
        # кладут свою, только пока прижаты; порог ноши, ниже которого волосок идёт в лежащей, гуляет вдоль хода
        m_ = float(clamp(W / 40.0, 0.6, 1.0))
        self.threshold = 0.2 + m_ * (flank[0] - 0.2 + (flank[1] - flank[0]) * clamp(0.5 + 0.6 * _noise(rng, N, 2, max(0.5 * W, 8.0) / ds), 0.0, 1.0))   # (N, 2)
        # п. 13 (хвост 11ж): у кисти уже 16 px бок мельче вместе с шириной (как кромка по сырому, `укладка._узко`): иначе кисть
        # 6 px — вся «бок», в три гребня клала нить в 2 px, а в два гребня (без струй и краёв) — брусок, по сиду
        self.carries = CH_.carry_at_edge((with_.half_width - np.abs(with_.u)) / min(W / CH_._SHARP[0], 1.0))    # (nm,)
        self.st = (with_.u > 0).astype(np.intp)
        self.wet_amount = wet_amount
        self.thin_factor = thin_factor

    @staticmethod
    def for_(is_paint, rng, *but_):
        """Края мазка или None: по голому грунту (без струй и по сухому сюда не доходит)."""
        if not is_paint:
            return None
        return Edge(np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0]), *but_)

    @staticmethod
    def on_spot(ask, V, h, loosely, c_nov, C):
        """По пикселям: столько своей плёнки заменено лежащей краской этого места (не больше, чем её там сырой);
        столько же лежащей снято — объём слоя тот же. Ответ — цвет плёнки и толщина лежащего."""
        changes = np.minimum(np.minimum(ask, V), np.maximum(h, 0.0) * loosely * 0.9)
        m = changes > 1e-7
        if m.any():
            g = (changes[m] / np.maximum(V[m], 1e-9))[:, None]
            c_nov[m] = from_ks(to_ks(c_nov[m]) * (1.0 - g) + to_ks(C[m]) * g)
            h = h - changes
        return c_nov, h

    def s_tela(self, removed, ii, jj):
        """Бок, рельеф (Движок 25). Съём лежащей краски по отсчётам: крайний волосок несёт до пятой части ноши и прижат
        слабо — лежащую он не скребёт, а снимает её столько, сколько несёт (тот же закон `ноша_у_края`); что кисть
        подняла, она подняла телом: съём каждого шага пути тот же, поперёк кисти он делится по ноше волосков.
        Было: крайние 3 px клали 0,3–0,5 плёнки своей, а снимали 2–2,8 лежащей, как полные, — ров под кромкой глубже
        тела, и вал, что из него же вышел, стоял за кромкой стенкой в 1 px."""
        w = self.carries[jj] ** self.thin_factor
        n = int(ii.max()) + 1
        return removed * w * (np.bincount(ii, weights=removed, minlength=n) / np.maximum(np.bincount(ii, weights=removed * w, minlength=n), 1e-12))[ii]

    def k_plenke(self, touch, rub, sharp=1.0):
        """После переноса краски: касание по отсчётам; `втир` (Nc, nr) — как гребень продавливал подушку своей краски;
        `острая` — доля острого кончика у кисти (п. 12: 1 — ворс собран в остриё, подушки под ним нет, бок идёт в лежащей всегда)."""
        half = CH_._MERGE_EDGE[6]
        self.touch, self.reaches = touch, sharp + (1.0 - sharp) * (half + (1.0 - half) * clamp(rub / CH_._MERGE_EDGE[5], 0.0, 1.0))
        c0 = np.maximum(np.argmax(self.lift > 0.0, axis=0) - 1, 0)
        self.melts = clamp(rub[c0, np.arange(rub.shape[1])][None, :] - rub, 0.0, 1.0) * self.lift
        return self

    def lays(self, i0, i1, f0, f1, g_, ii, jj):
        """По отсчётам: какую долю своей плёнки гребень на подъёме руки по сырому ещё кладёт."""
        return 1.0 - along_hairs((self.melts[i0] * f0 + self.melts[i1] * f1) * (self.wet_amount[i0] * f0 + self.wet_amount[i1] * f1), g_, ii, jj)

    def share(self, i0, i1, f0, f1, g_, ii, jj):
        """По отсчётам: какая доля своей плёнки заменена лежащей краской на месте."""
        gr = between_steps(self.ridge_center, i0, i1, f0, f1, g_, ii, jj)
        wet_amount = between_steps(self.wet_amount, i0, i1, f0, f1, g_, ii, jj)
        flank = clamp((self.threshold[ii, self.st[jj]] - self.carries[jj] * self.touch) / CH_._MERGE_EDGE[4] + 0.5, 0.0, 1.0) * self.thin_factor
        flank = flank * between_steps(self.reaches, i0, i1, f0, f1, g_, ii, jj)   # п. 12: у щетины плашмя крайний волосок идёт в лежащей, насколько кисть до неё достаёт; лежит на подушке своей краски — бок ложится сверху своим цветом (подрезка)
        return (1.0 - (1.0 - gr) * (1.0 - flank)) * wet_amount


class Burden:
    """Протяжка: подобранная сырая краска ложится на кончик снаружи и сходит первой — раньше своей, что под ней.
    Ход стирает ношу с кончика за `Ч._СРАСТ_ТЯНЕТ[2]` ширин кисти (сколько бы её ни было: толстую полосу след несёт
    гуще, а не дальше), и гребень кладёт её вместо своей краски — не больше доли `[3]` того, что кладёт: тонкое место следа одной ношей
    не красится; кончилась — идёт своя. Так мазок тянет сырую полосу
    на ширину-полторы кисти, а не красит ею весь остаток хода."""

    def __init__(self, nr, step_count):
        self.volume = np.zeros(nr)
        self.ks = np.zeros((nr, 2 * BANDS))
        self.behind_step = np.zeros(nr)
        self.step_count = step_count                                       # шагов переноса, за которые ноша сходит
        self.up = np.zeros(nr)                                # 6а-1: подобранное, ушедшее вверх по ворсу, в запас кисти
        self.up_ks = np.zeros((nr, 2 * BANDS))

    def take(self, foreign_side, ks_canvas, spot=None, into_drop=1.0):
        """Подобранное за шаг: доля `Ч._СРАСТ_ТЯНЕТ[0]` — в ношу; ответ — что уходит в каплю, как раньше.
        6а-1 (струи): ношей — не больше `место` (что сойдёт в струи). Не вместившееся у тощей кисти мешается в каплю
        (доля `в_каплю`: на кончике место есть), у полной — уходит вверх по ворсу и мешается с запасом (`из_запаса`)."""
        v_noshu = CH_._MERGE_PULLS[0] * foreign_side if spot is None else np.minimum(CH_._MERGE_PULLS[0] * foreign_side, spot)
        novyi = self.volume + v_noshu
        self.ks = (self.ks * self.volume[:, None] + ks_canvas * v_noshu[:, None]) / np.maximum(novyi, 1e-12)[:, None]
        self.volume = novyi
        self.behind_step = np.where(v_noshu > 0.0, novyi / self.step_count, self.behind_step)
        if spot is None:
            return foreign_side - v_noshu
        up = (1.0 - into_drop) * (CH_._MERGE_PULLS[0] * foreign_side - v_noshu)
        novyi = self.up + up
        self.up_ks = (self.up_ks * self.up[:, None] + ks_canvas * up[:, None]) / np.maximum(novyi, 1e-12)[:, None]
        self.up = novyi
        return foreign_side - v_noshu - up

    def from_supply(self, own_paint, ks_own, supply):
        """6а-1: своя краска идёт из запаса кисти вместе с тем, что ушло в него с холста (в их доле). Ответ — её цвет."""
        g = self.up / np.maximum(self.up + supply, 1e-12)
        self.up = self.up - np.minimum(g * own_paint, self.up)
        return ks_own * (1.0 - g[:, None]) + self.up_ks * g[:, None]

    def v_strui(self, c, leaves, jets, wet_amount):
        """6а-1, тонкая краска: подобранное сходит в струи под волосками (сколько их у гребня), свою краску гребень
        в струе не оставляет. `сыро` — волосок идёт в лежащей сырой краске (0–1). Ответ — что гребень кладёт своей."""
        spot = jets.dolya_k[c] * leaves
        from_burdens = np.minimum(np.minimum(self.volume, self.behind_step), spot)
        self.volume = self.volume - from_burdens
        g = from_burdens / np.maximum(spot, 1e-12)
        jets.burden_fn[c] = g
        jets.v_syrom[c] = np.maximum(wet_amount, g)
        jets.ks[c] = self.ks
        # что не сошло в струи за свой срок (струя закрылась, гребень кладёт мало), остаётся на кончике под своей
        # краской: мешается в каплю (`в_каплю`), за кромку не уходит
        self.erased = np.minimum(self.volume, np.maximum(self.behind_step - from_burdens, 0.0))
        self.volume = self.volume - self.erased
        return leaves * (1.0 - jets.dolya_k[c] * jets.v_syrom[c])

    def into_drop(self, drop, coef_drop):
        """6а-1: несошедшая ноша вмешана в каплю кончика (объём и цвет те же). Ответ — капля и её краска."""
        new_drop = drop + self.erased
        ks = (coef_drop * drop[:, None] + self.ks * self.erased[:, None]) / np.maximum(new_drop, 1e-12)[:, None]
        self.erased = np.zeros_like(self.erased)
        return new_drop, np.where((self.volume + new_drop > 1e-9)[:, None] & (new_drop > 1e-9)[:, None], ks, coef_drop)

    def step_off(self, leaves, coef_drop, share=1.0):
        """Гребень кладёт `уходит`: сколько может — ношей. Ответ: цвет того, что легло, и сколько из него взято у капли."""
        from_burdens = np.minimum(np.minimum(self.volume, self.behind_step), CH_._MERGE_PULLS[3] * share * leaves)
        self.volume = self.volume - from_burdens
        g = (from_burdens / np.maximum(leaves, 1e-12))[:, None]
        return coef_drop * (1.0 - g) + self.ks * g, leaves - from_burdens


class Ridge:
    """Сырая краска, которую кисть подняла и не унесла: кончик держит каплю не больше `Ч._СРАСТ_ВАЛ[0]` полной, лишнее
    обтекает кисть и ложится валом сразу за кромкой следа — с той стороны, к которой гребень ближе. Объём — тот,
    что снят с холста; цвет — лежавшей краски."""

    def __init__(self, Nc, with_, lean, steps_on_width):
        self.burden = Burden(with_.nr, CH_._MERGE_PULLS[2] * steps_on_width) if CH_._MERGE_PULLS[0] > 0 else None
        self.retains = CH_._MERGE_RIDGE[0] * max(1.0, lean)         # тощая кисть (своей краски мало) чужой держит больше: место есть
        self.into_drop = float(clamp(lean - 1.0, 0.0, 1.0))    # 6а-1: у тощей кисти не вместившееся в струи — в каплю
        self.is_left = with_.center < 0
        self.width = 2.0 * with_.halfwidth
        self.volume = np.zeros((Nc, 2))
        self.ks = np.zeros((Nc, 2, 2 * BANDS))

    def flow(self, c, new_drop, full_brush, foreign_side, ks_canvas, spot=None):
        """Шаг переноса c: подобранное, что не поместилось на кончике, записано в вал. Ответ — капля и подобранное без него.
        `место` (6а-1, струи) — сколько подобранного кончик несёт ношей; остальное — в каплю."""
        carries = 0.0 if self.burden is None else self.burden.volume + self.burden.up   # ноша (и ушедшее вверх по ворсу) — на той же кисти: место занимает
        excess = clamp(new_drop + carries - self.retains * full_brush, 0.0, foreign_side)
        new_drop, foreign_side = new_drop - excess, foreign_side - excess
        if self.burden is not None:
            into_drop = self.burden.take(foreign_side, ks_canvas, spot, self.into_drop)
            new_drop, foreign_side = new_drop - foreign_side + into_drop, into_drop
        if excess.any():
            v = excess * self.width
            for st, m in ((0, self.is_left), (1, ~self.is_left)):
                self.volume[c, st] = v[m].sum()
                self.ks[c, st] = (ks_canvas[m] * v[m, None]).sum(axis=0) / max(self.volume[c, st], 1e-12)
        return new_drop, foreign_side

    def step_off(self, c, leaves, coef_drop, jets, wet_amount):
        """Гребень кладёт `уходит`: ноша сходит первой — на гребень (как было) или, у тонкой краски по сырому, в струи."""
        if jets is None:
            return self.burden.step_off(leaves, coef_drop)
        own_side = self.burden.v_strui(c, leaves, jets, wet_amount)
        return self.burden.step_off(own_side, coef_drop, jets.equal)

    def v_rastr(self, xs, ys, weights, with_, W, on_canvas, lag, i0, bx0, by0):
        """Дописать отсчёты вала к отсчётам мазка: места, объём и цвет; касания и съёма у вала нет."""
        if not self.volume.any():
            return xs, ys, weights
        width = CH_._MERGE_RIDGE[1] + CH_._MERGE_RIDGE[2] * W
        # вал лежит откосом на обе стороны от кромки (Движок 25): наружу сходит на нет на своей ширине, внутрь — на
        # тех 7 px, где волоски несут меньше полной ноши и прижаты слабо (`ноша_у_края`): они его не сминают.
        # Было: вал начинался полной высотой сразу за кромкой — стенка в 1 px, тёмная черта света вдоль бока
        inwards = min(7.0, 0.5 * with_.half_width)
        n = max(int(np.ceil((width + inwards) / 0.5)), 2)
        behind = -inwards + (np.arange(n) + 0.5) * ((width + inwards) / n)   # px за краем кисти (минус — под краем)
        weight = np.where(behind > 0.0, 1.0 - behind / width, 1.0 + behind / inwards)   # вал выше у кромки и сходит на нет
        weight = weight / weight.sum()
        rim = with_.half_width - CH_._CORE                         # кромка следа: самый край кисти краски не кладёт
        u = np.concatenate([-rim - behind, rim + behind])
        st = np.repeat([0, 1], n)
        edge = np.where(st == 0, 0, with_.nr - 1)
        X, Y = on_canvas(u, with_.strand[edge], lag[edge], np.zeros(2 * n))
        d = self.volume[i0][:, st] * (np.tile(weight, 2) / _TAPE_STEP)[None, :]     # объём шага переноса — на его шаги пути поровну
        ii, jj = np.nonzero(d > 0.0)
        d = along_counts(d, ii, jj)
        c_ = from_ks(self.ks)[i0[ii], st[jj]]
        owns = [d, d * c_[:, 0], d * c_[:, 1], d * c_[:, 2]]
        weights = [np.concatenate([w, owns[q] if q < 4 else np.zeros(len(d))]) for q, w in enumerate(weights)]
        return np.concatenate([xs, along_counts(X, ii, jj) - bx0]), np.concatenate([ys, along_counts(Y, ii, jj) - by0]), weights
