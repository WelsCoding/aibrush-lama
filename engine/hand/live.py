"""The hand live (Rm-3): the hand leads the passes while the model writes — by the same course of a row as the patch
(`patch.run_line`).

The engine calls it by a hook (`brush/canvas.py`): a pass, a removal and a cut by the knife collect their row of the
journal as always; with the hand on the row goes to the hand, and the canvas lays the pass by its ready points ("core"),
and its row goes into the journal — with the original intention in "arm_from" (a touch the hand made second — a row with
"arm_part"). A replay lays such a journal itself and does not count the hand: it does not need the module. The hand leads
a pass only at a canvas with a journal.

The model turns it on (`canvas.hand(force=0.15, who='model')`, by a word of the human — `who='order'`;
`canvas.hand(False)` — turn it off) or the human with the handle — the file `hand.json` (the folder of the launch, then the
folder `engine/`):

    {"position": "discretion", "force": 0.15, "ceiling": null, "human": null, "grain": null,
     "finishing": true, "wet_rows": true, "tape_band": false}

A field whose name starts with '//' — an explanation for the human, the handle skips it (a sample with the explanations —
`engine/hand.example.json`: under that name it is not read, renamed to `hand.json` — it works).

position — 'disabled' (the model cannot turn it on), 'discretion' (the default and when there is no file), 'enabled' (the
hand leads from the first pass, the model cannot turn it off); at 'enabled'/'disabled' an attempt of the model to switch —
a refusal by the line of the answer, not an exception. force — with what force the hand is turned on (0.15 if not
written); the model changes the force freely, `ceiling` — a hard limit, only if the human wrote it. human, grain — the
numbers of the hand; not written — random, once per canvas. finishing — the eye of the hand finishes the islands of
ground inside what it has closed with its own passes (Rm-4, `eye_hand.py`); with the hand on — on, `false` — off (the
model: `canvas.hand(finishing=False)`). wet_rows — whether to lead the passes with ready points; the band of tape — live
the band is not led by the hand (only by the patch, `--tape_band`).

In the journal: at the row of the canvas — "arm" (the human, the grain, the force, the position of the handle, whether it
is on, who), when `hand.json` is there; every turning on and off along the way — by the row {"note": "hand", "arm": {…}}
("who" — who switched; "fill": false — the finishing is off). A pass of the finishing — a row of a pass with
"arm_fill": 1 (the stage and the object — of the pass that has the island). A patch over such a journal first takes the
hand off (`remove_hand`: the passes of the finishing go) and leads it anew."""
import bisect
import json
import math
import os
import secrets
import sys

import numpy as np

from .motion import Human
from .alive import Livehand
from .eye_hand import CIRCLES, KRUPNYI_MM2, Eyehand, path_intentions
from .patch import HEADER, PATCHED, FORCE, DRIFT_MM, Interest, run_line, _count

NAME_JSON = 'hand.json'
OFF, DISCRETION, ON = 'disabled', 'discretion', 'enabled'
POSITIONS = (OFF, DISCRETION, ON)
EXPLANATION = '//'                                   # a field whose name starts with '//' — an explanation: the handle does not read it
FIELDS = ('position', 'force', 'ceiling', 'human', 'grain', 'finishing', 'wet_rows', 'tape_band')
WHO = ('model', 'order')
# `canvas.sweep` without a region: the frame of a pass by the hand is wider than the frame of the intention by the drift
# and by this many widths of the brush — the strands of a pass are sensitive to a small difference of the points (the trial
# 272, 4320 passes, the forces 0.001–1, the brushes 8–60 px: at the force 0.001 the frame goes out by up to 0.42 of the
# width; the worst pass — a half of that supply)
SUPPLY_WIDTHS = 0.6
_SUPPLY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # engine/


def find_handle(folder=None):
    """The path of `hand.json`: in the folder of the launch (or `folder`), then in the folder `engine/`; None — there is
    no file."""
    for where in (os.getcwd() if folder is None else folder, _SUPPLY):
        path = os.path.join(where, NAME_JSON)
        if os.path.isfile(path):
            return path
    return None


def _number(name, v, path, int_=False):
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 or (int_ and v != int(v)):
        raise ValueError(f'{path}: "{name}" — {"an integer " if int_ else ""}number from 0 or null, and not {v!r}')
    return int(v) if int_ else float(v)


def read_handle(path):
    """`hand.json` -> a dict of the fields `FIELDS` (the missing ones — by default). A bad file — a ValueError with the path
    and the field."""
    try:
        with open(path, encoding='utf-8') as f:
            d_ = json.load(f)
    except (OSError, ValueError) as e:
        raise ValueError(f'{path}: it is not read as JSON ({e})') from None
    if not isinstance(d_, dict):
        raise ValueError(f'{path}: an object {{"position": …}} is needed')
    d_ = {k_: in_ for k_, in_ in d_.items() if not k_.startswith(EXPLANATION)}   # '// …' — an explanation for the human (`hand.example.json`)
    excess = [k_ for k_ in d_ if k_ not in FIELDS]
    if excess:
        raise ValueError(f'{path}: unknown fields ' + ', '.join(map(repr, excess)) + ' — there are: ' + ', '.join(FIELDS)
                         + '; an explanation — a field with a name starting with "//"')
    p_ = d_.get('position', DISCRETION)
    if p_ not in POSITIONS:
        raise ValueError(f'{path}: "position" — one of ' + ', '.join(f'"{x}"' for x in POSITIONS) + f', and not {p_!r}')
    for k_ in ('finishing', 'wet_rows', 'tape_band'):
        if k_ in d_ and not isinstance(d_[k_], bool):
            raise ValueError(f'{path}: "{k_}" — true or false, and not {d_[k_]!r}')
    return dict(position=p_, force=_number('force', d_.get('force'), path), ceiling=_number('ceiling', d_.get('ceiling'), path),
                human=_number('human', d_.get('human'), path, True), grain=_number('grain', d_.get('grain'), path, True),
                finishing=d_.get('finishing', True), wet_rows=d_.get('wet_rows', True), tape_band=d_.get('tape_band', False))


def _ch_(v):
    return f'{v:g}'.replace('.', ',')


class Liveinterest(Interest):
    """`Interest` over what is already written: the brushes, the objects and the stages accumulate pass after pass (at the
    patch — the whole journal at once)."""

    def __init__(self):
        super().__init__()
        self.stages, self.subjects, self.marks = {}, {}, 1

    def account(self, d, txt):
        n = len(self.Ws)
        super().account(d, txt)
        if len(self.Ws) > n:
            bisect.insort(self.Ws, self.Ws.pop())
        stages = list(self._stages)
        if all(isinstance(eh, (int, float)) for eh in stages):
            stages.sort()
        self.stages = {str(eh): i / max(len(stages) - 1, 1) for i, eh in enumerate(stages)}
        resp_ = d.get('object', txt['object'])
        if resp_ is not None and str(resp_) in self._along:
            self.subjects[str(resp_)] = self._spot(float(np.median(self._along[str(resp_)])))

    def __call__(self, d, txt, mark):
        if not self.Ws:
            self.Ws = [16.0]
        return super().__call__(d, txt, mark)


class Canvashand:
    """The hand of one canvas: the handle of the human, whether it is on, the force, who turned it on; the hand itself
    (`Livehand`) — from the first turning on, the human and the grain — once per canvas."""

    def __init__(self, handle=None, path=None, journal=None):
        self.path = path
        self.handle = handle or dict(position=DISCRETION, force=None, ceiling=None, human=None, grain=None,
                                   finishing=True, wet_rows=True, tape_band=False)
        self.position = self.handle['position']
        self.ceiling = self.handle['ceiling']
        self.force = self._v_potolok(FORCE if self.handle['force'] is None else self.handle['force'])
        self.human, self.grain = self.handle['human'], self.handle['grain']
        if journal is not None:                             # the canvas continues a journal: the same human and grain as in it
            self.human, self.grain = _from_journal(journal, self.human, self.grain)
        self.on = self.position == ON
        self.who = 'json' if self.on else None
        self.hand = None
        self.interest = Liveinterest()
        self.txt_marks = 0
        self.shapes = {}
        self.count = _count(self.force, {})
        self.lead_away = []
        self.finishing = bool(self.handle['finishing'])        # Rm-4
        self.eye = None                                      # the eye of the hand (`eye_hand.Eyehand`) — from the first pass by the hand
        self.my_key = None                                       # the id of the canvas the eye sees (pieces and copies — skipped)
        self.v_hode = 0                                       # `Canvas.stroke` is going on: the finishing — before a pass or after, not in the middle
        self._is = self._finish = False
        self._pid = os.getpid()
        if self.on:
            self._start()

    @classmethod
    def s_ruchki(cls, journal=None):
        """The hand of a canvas by `hand.json`; None — there is no file (the hand is off, the header of the journal does not
        change)."""
        path = find_handle()
        if path is None:
            return None
        return cls(read_handle(path), path, journal)

    def _v_potolok(self, force):
        return force if self.ceiling is None else min(force, self.ceiling)

    def _start(self):
        if self.human is None:
            self.human = secrets.randbelow(1_000_000)
        if self.grain is None:
            self.grain = secrets.randbelow(1_000_000)
        if self.hand is None:
            self.hand = Livehand(Human(self.human), grain=self.grain, force=self.force)

    def header(self):
        """The field "arm" of the row of the canvas (or of the note at a switch)."""
        if self.on:
            self._start()
        z_ = {}
        if self.human is not None:
            z_.update(person=self.human, seed=self.grain)
        z_.update(strength=self.force, on=self.on, knob=self.position)
        if self.who:
            z_['who'] = self.who
        if self.ceiling is not None:
            z_['cap'] = self.ceiling
        if not self.handle['wet_rows']:
            z_['raw'] = False
        if not self.finishing:
            z_['fill'] = False
        return z_

    def _where(self, canvas=None):
        if canvas is not None and getattr(canvas, 'journal', None) is None and self.path is None:
            # at a canvas without a journal the handle is not read (`Canvas.__init__`): 'there is no handle' would lie when the file lies there
            path = find_handle()
            return 'the handle is not read: the canvas has no journal' + (f' ({path} lies there but does not act)' if path else '')
        return (f'the handle — {self.path}, "{self.position}"' if self.path
                else f'there is no handle ({NAME_JSON} not found): "{DISCRETION}"')

    def response(self):
        if not self.on:
            return f'the hand is off; {self._where()}'
        dor = ('the finishing is off' if not self.finishing else ('the finishing is on' + (
            f' (passes finished: {self.eye.finished})' if self.eye is not None and self.eye.finished else '')))
        return (f'the hand is on: the force {_ch_(self.force)}, who — {self.who}; the human {self.human}, the grain '
                f'{self.grain}; {dor}; {self._where()}')

    def enable(self, canvas, on=True, force=None, who='model', finishing=None):
        """`Canvas.hand`: the answer as a line; a refusal — also as a line (and into stderr), the canvas and the hand as they
        were."""
        def refusal(why):
            t_ = f'the hand: {why}; {self._where(canvas)}'
            print(t_, file=sys.stderr, flush=True)
            return t_
        if who not in WHO:
            return refusal(f'who — "model" or "order" (by a word of the human), and not {who!r}; nothing is changed')
        if force is not None:
            if isinstance(force, bool) or not isinstance(force, (int, float)) or not math.isfinite(force) or force < 0:
                return refusal(f'the force — a number from 0 (0.15 — the default, towards 0.3 the pass is wholly the '
                               f'hand\'s), and not {force!r}; nothing is changed')
        if finishing is not None and not isinstance(finishing, bool):
            return refusal(f'finishing — True or False, and not {finishing!r}; nothing is changed')
        on = bool(on)
        if on and self.position == OFF:
            return refusal('it is not turned on — the human turned the hand off with the handle, only he can switch it')
        if not on and self.position == ON:
            return refusal('it is not turned off — the human turned the hand on with the handle, only he can switch it')
        zh_ = canvas._writes()
        if zh_ is None:
            return refusal('not ' + ('enabled' if on else 'disabled') + ' — a pass of the hand is written into the '
                         'journal, and the canvas has none: Canvas(…, journal=…)')
        word = ''
        if force is not None:
            fresh = self._v_potolok(float(force))
            if fresh < float(force):
                word = (f'; the force {_ch_(float(force))} is above the ceiling {_ch_(self.ceiling)} of the handle — '
                        f'{_ch_(fresh)} is taken')
            self.force = fresh
        if self.on and (not on or finishing is False):
            self.examine(canvas)                                 # Rm-4: the hand finishes what it began while it is on
        self.on = on
        if finishing is not None:
            self.finishing = finishing
        self.who = who if self.position != ON else 'json'    # who switched: turned it off — he too
        zh_.line({'note': 'hand', HEADER: self.header()})
        return self.response() + word

    def supply(self, canvas, brush):
        """`canvas.sweep` without its own region: by how many px wider than the frame of the intention
        (`stroke_rectangle`) the pass of this brush will lie by the hand — the drift `DRIFT_MM`·the force and
        `SUPPLY_WIDTHS` of the width of the brush; 0 — the hand does not lead."""
        if not self.on or brush is None:
            return 0
        px = float(canvas.px_on_mm or 8.0)
        W = float(brush.v_pikselyah(canvas.px_on_mm).width if (canvas.px_on_mm and brush.width_mm is not None) else brush.width)
        return int(math.ceil(DRIFT_MM * self.force * px + SUPPLY_WIDTHS * W))

    def state(self):
        """`Canvas.snapshot`: what the journal says about the hand — whether it is on, the force, who, the finishing."""
        return dict(on=self.on, force=self.force, who=self.who, finishing=self.finishing)

    def restore(self, was):
        """`Canvas.rollback`: the hand — as it was at the snapshot (`was` — `state()`; None — there was no hand at the
        snapshot: off, the force from the handle or 0.15). The rollback cut the journal down to the snapshot — its last
        row about the hand is true again. The stream of chance, the human, the grain, the interest — as they have become:
        the same piece the hand leads differently the second time."""
        if was is None:
            was = dict(on=self.position == ON, force=self._v_potolok(FORCE if self.handle['force'] is None else self.handle['force']),
                        who='json' if self.position == ON else None, finishing=bool(self.handle['finishing']))
        self.on, self.force, self.who, self.finishing = was['on'], was['force'], was['who'], was['finishing']
        if self.on:
            self._start()

    # ------------------------------------------------------------------ the eye and the finishing (Rm-4)
    @property
    def waits(self):
        """Whether there is something to finish before the canvas is read (`Canvas.layers`, `Canvas._border`); in the middle
        of a pass — no."""
        return self._is and not self.v_hode and not self._finish and self._pid == os.getpid()

    def before(self, canvas):
        """`Canvas.stroke`, before the pass: the finishing of the phrases that may be looked at already (except the last
        one)."""
        if self.waits and self.eye.when:
            self._finish(canvas, False)
        self.v_hode += 1

    def after(self, canvas):
        self.v_hode -= 1

    def examine(self, canvas):
        """Before the canvas is read by the model and before a correction past the brush: the phrase is over, everything
        that waits for a look is finished."""
        if self.waits:
            self._finish(canvas, True)
        elif self.eye is not None and not self.v_hode and not self._finish:
            self.eye.forget()

    def _finish(self, canvas, all_items):
        g_ = self.eye
        if g_ is None or id(canvas) != self.my_key or canvas._writes() is None:
            return
        self._finish = True
        try:
            can = self.on and self.finishing
            if not all_items:                                        # along the writing: the big ones — at once, the place stays in the queue
                for z_ in list(g_.views(False)):
                    z_[1] = 1
                    for h in (g_.islands(canvas, z_[0], KRUPNYI_MM2) if can else ()):
                        self._stroke_t_finishing(canvas, h)
                return
            g_.end_phrases(self.hand)
            circle = 0
            while g_.queue:                                   # the model looks at the canvas: everything that waited, and the small ones
                again = []
                for frame, _ in g_.views(True):
                    strokes = g_.islands(canvas, frame) if can else ()
                    for h in strokes:
                        self._stroke_t_finishing(canvas, h)
                    if strokes and circle + 1 < CIRCLES:
                        again.append([frame, 1, g_.stroke_count])
                g_.queue, circle = again, circle + 1
        finally:
            self._finish = False
            if all_items:
                g_.forget()                                     # the canvas is counted: the memory of the eye — anew from it
            self._is = bool(g_.queue or g_.goes)

    def _stroke_t_finishing(self, canvas, h):
        """One pass over an island of ground: through `Canvas.stroke` — the same hand leads it, into the journal it goes with
        "arm_fill"."""
        from brush import gesture
        brush = h['brush']
        sq, pressure = {}, 0.7
        if brush.shape != 'flat':                            # the round one: the width of the track — by the pressure, over the island
            pressure = float(np.clip(1.3 * h['share'], 0.45, 0.8))
        seed = int(self.hand.with_.r.integers(1, 2 ** 31 - 1))
        d_ = canvas.__dict__
        d_['_quiet'] = d_.get('_quiet', 0) + 1                   # the hints of the model do not count the passes of the hand
        try:
            canvas.stroke(gesture(np.array([h['a'], h['b']], float), float(h['width']), 'lift_off', seed=seed, pressure=pressure), h['paint'],
                    brush, layer=h['layer'], seed=seed, load=h['load'], stage=h['stage'], subject=h['subject'], **sq)
        finally:
            d_['_quiet'] -= 1
        self.eye.finished += 1

    def mark(self):
        """`Canvas.mark`: a new stage or object — a pause of the hand, as at the patch."""
        self.txt_marks += 1
        self.interest.marks = max(1, self.txt_marks)
        if self.hand is not None and self.on:
            self.hand.with_.pause(0.5)
            self.hand.hand.where = None

    def stroke(self, canvas, line, brush):
        """A row of a pass, of a removal or of a cut by the knife (a dict as it goes into the journal) -> the rows of the
        hand (dicts: the first — this pass, the rest — the touches "arm_part") or None — the pass as it is (the hand is
        off, a jab, a set of lines …)."""
        txt = {'stage': canvas._stage, 'object': canvas._subject}
        if brush is not None and isinstance(line.get('brush'), str):
            px = canvas.px_on_mm
            self.shapes[line['brush']] = brush.shape
            self.interest.widths[line['brush']] = float(brush.v_pikselyah(px).width if (px and brush.width_mm is not None)
                                                          else brush.width)
        self.interest.account(line, txt)
        if not self.on:
            return None
        self._start()
        seed = int(line.get('seed', 0))
        # Rm-4: the eye — at a pass of a brush on the canvas the model writes (not a piece, not a copy, not a child process)
        path = corrections = None
        if brush is not None and 'tool' not in line and self._pid == os.getpid() and (
                canvas.x0, canvas.y0, canvas.width, canvas.height) == (0, 0, canvas.full_width, canvas.full_height):
            if self.eye is None:
                self.eye, self.my_key = Eyehand(canvas), id(canvas)
            if id(canvas) == self.my_key:
                path = path_intentions(line, seed)
        if path is not None and not self._finish:
            stroka_g = {**{'stage': txt['stage'], 'object': txt['object']}, **line,
                        'size': self.interest.widths.get(line.get('brush'), line.get('size', 16.0))}
            corrections = self.eye.before_stroke(canvas, stroka_g, path, self.hand)
        fresh, why = run_line(line, seed, self.hand, txt, self.interest, self.txt_marks,
                                      self.shapes, float(canvas.px_on_mm or 8.0), self.force, {}, self.handle['wet_rows'],
                                      self.count, self.lead_away, corrections)
        if fresh is None:
            self.count['as_is'] += 1
            self.count['why'][why] = self.count['why'].get(why, 0) + 1
        if self._finish:                                  # a pass of the finishing: a mark into the journal, it does not go into the intended
            for n_ in fresh or (line,):
                n_[PATCHED] = 1
        elif path is not None:
            self.eye.posle_hoda(stroka_g, path, brush, self.hand)
            self._is = True
        return fresh


def _from_journal(path, human, grain):
    """The human and the grain of the last row with "arm" of the journal (the canvas is continued) — if the handle did not
    write them."""
    try:
        with open(path, encoding='utf-8') as f:
            for l in f:
                if '"arm"' not in l:
                    continue
                but_ = json.loads(l).get(HEADER) or {}
                if 'person' in but_:
                    human = but_['person'] if human is None else human
                    grain = but_.get('seed') if grain is None else grain
    except (OSError, ValueError):
        pass
    return human, grain
