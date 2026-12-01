"""Рука с живым состоянием (Den 26.11 23:18 +04: «в + зависимость от еще чего-то … второе, с возможностью приказать,
но не до 100% … яблоко.. 5 раз подряд»). Блок 10 «Рука-модуль», Рм-1: модуль отдельный, движок его не зовёт.

Сида мазка нет. Есть человек (постоянное) и состояние, которое идёт от мазка к мазку и от картины к картине:

  время     — разогрев (первые мазки скованы), усталость (копится с путём и нажимом, отходит на паузе),
              внимание (медленно гуляет само, как у человека);
  холст     — что легло на самом деле: промах мимо цели, сухой рваный след, кончившаяся краска;
  задача    — допуск цели и длина хода (точное место — медленно), роль мазка, знаком ли жест (повтор смелее);
  удача     — уверенность растёт от попаданий и падает от промахов; после промаха рука осторожнее;
  краска    — сытая кисть идёт смелее и тяжелее, голодная прижимается; когда идти к палитре, решает рука;
  поза      — далеко от удобного места рука менее точна.

Темп рука выбирает сама; приказ («быстрее», «медленнее») исполняет частью — насколько, зависит от состояния."""
import copy
import math

import numpy as np

from .motion import Hand, to_points  # noqa: F401


class State:
    def __init__(self, human, grain):
        self.r = np.random.default_rng([human.seed, grain, 259])
        self.warmup = 0.15
        self.fatigue = 0.0
        self.attention = 0.0            # −1…1, гуляет само — сумма трёх волн: в десяток, сотню и тысячу мазков
        self.waves = [0.0, 0.0, 0.0]
        self.boredom = 0.0               # растёт на одинаковых мазках подряд, сбивается сменой жеста и промахом
        self.courage = 0.0               # растёт на серии удач: рука рискует, пока не промахнётся
        self.day = 0.0                # настроение сеанса: своё у каждого присеста
        self.session = 1
        self.s_nachala_seansa = 0
        self.confidence = 0.55
        self.acquaintance = 0                # сколько раз подряд тот же жест
        self.previous = None
        self.slope = 0.0               # медленный увод привычек руки
        self.span = 0.0
        self.after_miss = 0.0
        self.after_refill = 0.0
        self.stroke_count = 0

    def step_time(self, path_mm, pressure):
        r = self.r
        self.warmup += (1 - self.warmup) * 0.05
        self.fatigue = min(1.0, self.fatigue + path_mm * (0.4 + pressure) * 0.00004)
        for i, (retains, push) in enumerate([(0.88, 0.22), (0.988, 0.085), (0.9988, 0.030)]):
            self.waves[i] = retains * self.waves[i] + push * r.standard_normal()
        self.attention = float(np.clip(sum(self.waves) + self.day - self.boredom, -1.5, 1.5))
        self.s_nachala_seansa += 1
        self.slope = 0.96 * self.slope + math.radians(0.8) * r.standard_normal()
        self.span = 0.96 * self.span + 0.012 * r.standard_normal()
        self.after_miss *= 0.6
        self.after_refill *= 0.4
        self.stroke_count += 1

    def pause(self, force=1.0):
        """Отошёл от холста: усталость отходит, разогрев частью теряется, внимание встряхивается."""
        self.fatigue *= 1 - 0.55 * force
        self.warmup *= 1 - 0.35 * force
        self.waves[0] = 0.6 * self.r.standard_normal()
        self.boredom *= 1 - 0.8 * force
        self.acquaintance = 0

    def novyi_seans(self):
        """Рука отошла надолго и вернулась: свежая, остывшая, с другим настроением."""
        self.fatigue *= 0.1
        self.warmup = 0.2
        self.day = 0.22 * float(self.r.standard_normal())
        self.waves[0] = self.waves[1] = 0.0
        self.boredom = self.courage = 0.0
        self.acquaintance = 0
        self.session += 1
        self.s_nachala_seansa = 0

    def snapshot(self):
        return dict(warmup=self.warmup, fatigue=self.fatigue, attention=self.attention,
                    confidence=self.confidence, boredom=self.boredom, courage=self.courage, session=self.session)


class Drift:
    """Память глаза о том, куда на холсте уже ушли ходы (Рм-2). Человек кладёт мазок не по линейке холста, а к тому,
    что уже лежит: если прежние ходы этого места легли на полмиллиметра левее задуманного, следующий целится туда же.
    Поэтому общий снос хода (среднее его увода) берётся частью `доля` из сноса ходов, уже лежащих под ним, и только
    остальное — своё; форма хода (дуга, срез угла, недолёт) остаётся своей. Без этого соседние ходы уходят врозь, и
    в щели между ними проступает нижний слой. Сетка — ячейки `ячейка` мм; первый ход места задаёт его снос сам."""

    def __init__(self, cell=5.0, share=0.7, memory=0.3):
        self.cell, self.share, self.memory, self.field = float(cell), float(share), float(memory), {}

    def __call__(self, points, own):
        """точки — путь хода, мм (n, 2); свой — средний увод хода, мм (dx, dy). Ответ — средний увод с поправкой глаза."""
        boxes = set(map(tuple, np.floor(np.asarray(points, float)[:, :2] / self.cell).astype(int).tolist()))
        were = [self.field[ya] for ya in boxes if ya in self.field]
        own = np.asarray(own, float)
        if were:
            own = self.share * np.mean(were, axis=0) + (1 - self.share) * own
        for ya in boxes:
            was = self.field.get(ya)
            self.field[ya] = own if was is None else (1 - self.memory) * was + self.memory * own
        return own


class Livehand:
    def __init__(self, human, grain=0, force=1.0):
        self.ch0 = human
        self.force = float(force)      # насколько рука видна: 0 — путь почти как задуман, 1 — в полную силу
        self.with_ = State(human, grain)
        self.hand = Hand(human, human.tempo, seed=grain)
        self.hand.r = self.with_.r                       # один поток случая на всю жизнь руки: сид не возвращается
        self.journal = []
        self.drag = Drift()                           # куда на холсте уже ушли ходы — глаз целит к лежащему

    # ------------------------------------------------------------------ выбор темпа
    def tempo(self, stroke_t, paint, order=None):
        with_, ch_ = self.with_, self.ch0
        P = np.asarray(stroke_t['points'], float)
        D = float(np.sum(np.hypot(*np.diff(P, axis=0).T))) if len(P) > 1 else 1.0
        tolerance = float(stroke_t.get('tolerance', 3.0))
        difficulty = math.log2(D / tolerance + 1.0)                    # чем длиннее ход и уже цель, тем медленнее
        gesture = stroke_t.get('role')                                      # тот же предмет той же кистью — тот же жест
        with_.acquaintance = with_.acquaintance + 1 if gesture == with_.previous else 0
        if gesture == with_.previous:
            with_.boredom = min(1.0, with_.boredom + 0.006)                    # одно и то же подряд — рука идёт на автомате
        else:
            with_.boredom *= 0.55
        with_.previous = gesture
        interest = float(stroke_t.get('interest', 0.5))                   # важное место — рука собрана, фон — свободна
        b = (ch_.tempo + 0.22 * (with_.warmup - 0.6) + 0.35 * (with_.confidence - 0.6) - 0.25 * with_.fatigue
             + 0.10 * with_.attention - 0.13 * (difficulty - 2.3) + 0.035 * min(with_.acquaintance, 6)
             - 0.30 * with_.after_miss + 0.10 * with_.after_refill
             + 0.12 * with_.boredom + 0.15 * with_.courage - 0.22 * (interest - 0.5))
        if paint is not None and paint < 0.25:
            b -= 0.10                                              # голодной кистью не размахнёшься
        own = float(np.clip(b, 0.03, 0.97))
        if order is None:
            return own, own, None
        listens = float(np.clip(0.72 - 0.25 * with_.fatigue + 0.08 * with_.attention + 0.10 * (with_.confidence - 0.6), 0.35, 0.88))
        return float(np.clip(own + listens * (order - own), 0.03, 0.97)), own, listens

    # ------------------------------------------------------------------ один ход
    def stroke_t(self, stroke_t, paint=None, order=None, brake=0.0, exacter=1.0, easier=1.0):
        """Ответ: куски касания (мм) и запись о ходе. `краска` — сколько осталось на кисти (0–1) или None."""
        with_, ch0 = self.with_, self.ch0
        b, own, listens = self.tempo(stroke_t, paint, order)
        b = float(np.clip(b - brake, 0.03, 0.97))
        ch_ = copy.copy(ch0)
        pose = 0.0
        if self.hand.home is not None:
            pose = float(np.clip(np.hypot(*(np.asarray(stroke_t['points'][0], float) - self.hand.home)) / max(self.hand.R, 1.0), 0, 1.5))
        interest = float(stroke_t.get('interest', 0.5))
        noise = ((1.35 - 0.5 * with_.warmup) * (1 + 0.8 * with_.fatigue) * (1 - 0.15 * with_.attention) * (1 + 0.35 * pose)
               * (1 + 0.6 * with_.boredom) * (1 + 0.5 * with_.courage) * (1.3 - 0.6 * interest))
        k = self.force
        ch_.kD, ch_.kθ = ch0.kD * noise * exacter * k, ch0.kθ * noise * exacter * k
        ch_.slope = (ch0.slope + with_.slope) * k
        ch_.span = 1.0 + (ch0.span + with_.span - 1.0) * k
        ch_.body = ch0.body * k
        ch_.heaviness, ch_.lightness = ch0.heaviness * (0.4 + 0.6 * k), ch0.lightness * (0.4 + 0.6 * k)
        ch_.grip = ch0.grip * k
        ch_.watches = 1.0 - (1.0 - ch0.watches) * k
        heavy = 1 + 0.12 * with_.fatigue + 0.10 * with_.after_refill
        if paint is not None:
            heavy *= 1 + 0.18 * max(0.0, 0.35 - paint) / 0.35       # голодную кисть прижимают
        ch_.pressure = min(0.97, ch0.pressure * heavy * easier * float(stroke_t.get('pressure', 1.0)))
        self.hand.ch_, self.hand.b = ch_, b
        self.hand.kind = math.sqrt(max(k, 0.0))                     # на малой силе темп почти не меняет форму хода
        pieces, path = self.hand.gesture([stroke_t])
        target = np.asarray(stroke_t['points'][-1], float)
        if pieces:
            end = pieces[-1][-1, :2]
            start_val = pieces[0][0, :2]
            L = float(sum(np.sum(np.hypot(*np.diff(k_[:, :2], axis=0).T)) for k_ in pieces))
            p = float(np.mean(np.concatenate([k_[:, 2] for k_ in pieces])))
        else:
            end = start_val = target
            L, p = 0.0, 0.0
        miss = self.hand.miss                                   # мимо цели пришла сама рука (подъём на ходу — не промах)
        with_.fatigue = min(1.0, with_.fatigue + 0.00012 * interest)        # собранность утомляет и без пути
        rec = dict(b=b, own=own, listens=listens, miss=miss, tolerance=float(stroke_t.get('tolerance', 3.0)), interest=interest,
                   role=stroke_t.get('role'), path=L, pressure=p, **with_.snapshot())
        self.journal.append(rec)
        with_.step_time(L, p)
        return pieces, rec

    def estimate(self, stroke_t, paint=None):
        """Свой темп на этот ход, не начиная его (рука решает, сливать ли ходы или дробить)."""
        zn, pr = self.with_.acquaintance, self.with_.previous
        own = self.tempo(stroke_t, paint)[1]
        self.with_.acquaintance, self.with_.previous = zn, pr
        return own

    def phrase(self):
        """Сколько мазков подряд до взгляда на целое: увлечённая и уверенная рука тянет дольше."""
        return int(np.clip(round(4.5 + 1.5 * (self.with_.confidence - 0.6) * 4 - 1.0 * self.with_.attention + self.with_.r.standard_normal()), 3, 7))

    def moved_away(self):
        """Взгляд на целое между фразами: короткая передышка, внимание собирается."""
        self.with_.fatigue *= 0.97
        self.with_.attention = 0.7 * self.with_.attention + 0.25
        self.with_.acquaintance = max(0, self.with_.acquaintance - 2)

    # ------------------------------------------------------------------ что рука узнала с холста
    def saw(self, rec, closed=None, remaining=None, picked_up=False):
        """После хода глаз видит след: попал ли, легла ли краска. От этого — уверенность и следующий ход."""
        with_ = self.with_
        # удача — против своего обычного: рука судит ход по тому, как у неё выходит сейчас, а не по линейке
        ob = getattr(with_, 'usual_miss', None)
        ob = rec['miss'] if ob is None else ob
        bad = rec['miss'] > max(2.0 * ob, 0.05) or rec['miss'] > rec['tolerance']
        luck = 1.0 - min(rec['miss'] / max(2.5 * ob, 0.05), 1.0)
        with_.usual_miss = 0.97 * ob + 0.03 * rec['miss']
        if closed is not None and closed < 0.45:
            luck *= 0.6                                           # след вышел рваным
        with_.confidence += 0.22 * (luck - with_.confidence)
        rec['bad'] = bad
        if bad:
            with_.after_miss = 1.0
            with_.courage = 0.0                                          # промах отрезвляет и будит
            with_.boredom *= 0.3
        elif with_.confidence > 0.55:
            with_.courage = min(1.0, with_.courage + 0.008)
        if picked_up:
            with_.after_refill = 1.0
        rec.update(luck=luck, closed=closed, remaining=remaining, picked_up=picked_up)

    def time_step_away(self):
        """Рука сама решает кончить сеанс: устала (порог свой у дня) и поработала хотя бы сотню мазков."""
        with_ = self.with_
        return with_.s_nachala_seansa > 300 and with_.fatigue > 0.5 + 0.5 * with_.day + 0.1 * with_.attention

    def threshold_refill(self):
        """Когда идти к палитре — своё у руки и по состоянию: внимательная добирает раньше, увлечённая тянет досуха."""
        return float(np.clip(0.26 + 0.10 * self.with_.attention - 0.10 * self.with_.acquaintance / 6 + 0.08 * self.with_.fatigue, 0.08, 0.5))
