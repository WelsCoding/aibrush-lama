"""The journal writes itself (A-1): `Canvas(…, journal='sheet.jsonl')` — every call of the canvas and of the brush that
the pixels depend on goes as a row of JSONL in the very shape in which `brush.replay` reads it. The model needs no code of
its own to write it.

The rows the canvas writes:
    {"canvas": [w, h], "ground": [r, g, b], "px_per_mm": …, "grain": [the step in mm, the depth, the seed], "physics": PHYSICS}
    {"brush": "k1", "def": {every field of Brush}}        — the brush as it is (without preset files); again — if the fields changed
    {"brush": "k1", "wipe": true}                          — the brush was wiped (`brush.wipe()`)
    {"brush": "k1", "dirt": [[…], […]]}                    — what is on the tips, if the brush was dirtied outside this canvas
    {"brush": "k1", "pick": [r, g, b], "layout": "bands"} — `brush.pick(…)` ("pick": null — nothing is picked)
    {"palette": "ochre", "color": [r, g, b], "paint": …}   — `c.palette`: a mix was made or corrected (M-1); a pass and a
                                                             picking with a mix — with the field "swatch" (a name or a list of names)
    {"brush": "k1", "layer": …, "color": …, "core": [[x, y, the pressure, dt, …], …], "seed": …, …}   — `stroke`: the points of the core as they are
                                                             (the points of `gesture`, `path_with_pressure`, `jab` and `pressure_along` over them —
                                                             as their supports: "ctrl", "size", … "pressure_along"; `path.Stroke_t`)
    {"tool": "rag", "size": …, "core": …, "seed": …}    — `remove` ("rag", "scraper", "stylus")
    {"dry": 0.5, "layer": …, "area": […]} · {"set": 0.5, …} · {"wet": 1.0, …} — `dry`, `grab`, `soften`
    {"tool": "knife", "size": …, "core": …, "depth": …}   — `press` (a cut of what dried by a pass of the knife)
    {"mark": "text", "stage": …, "object": …, "intent": …} — `mark`: a stage or an object; replay does not execute it
    {"note": …}                                            — `note`: anything JSON (what was rejected, measurements); replay skips it
    {"saved": "stage4.npz", "counter": …, "brushes": …}    — `save`: from here `Canvas.load(…, journal=)` writes on
The state of the brush is written before the pass that sees it: as many rows wipe, dirt, pick as replay needs; wipe — also
at a brush that was wiped after a pass that left nothing on it (a palette knife): so the journal is one at any number of
cores. Every row takes "stage" and "object" from the mark (until the next mark changes them), a pass — also "intent".

A rollback (`Canvas.rollback`) cuts the file down to the place of the snapshot (A-5): a trial with a rollback does not
change the journal. `Canvas.load(…, journal=)` cuts the journal down to the row "saved" and writes on; the cut-off tail
(M-12) — into `<journal>.until_rollback` (`.2`, … — the old one is not overwritten) and a line into stderr."""
import json
import os
import sys
from dataclasses import asdict

import numpy as np

from .tool import wet_field, Loaded

PHYSICS = 'Дл-2d_'   # the version of the physics of a pass: an edit of the physics that changes the pixels of accepted journals changes it too (I-4)
# I-4: the versions of the physics in order and what each changed in the pixels; a new version — as a line at the end.
# Until F-3 the version was not raised: the journals of all the edits from `3dc98a6` to `b46970c` carry `3dc98a6` in the
# header (the names are their commits). The labels are kept in the spelling of the release that wrote them into journals:
# they are data of the files on disk, not names of the code.
HISTORY_PHYSICS = (
    ('3dc98a6', 'the first version in the header of the journal'),
    ('a96081b', 'U-1: a wiped brush (the load 0) over wet paint stumps it without the colour of the picking'),
    ('0c942e4', 'G-3: a wiped soft brush levels the wet towards the grooves of its own hair'),
    ('f733f9a', 'G-2: the light of the picture — whites under the light do not grey'),
    ('781bc69', 'the touch: a jab — the print of a tuft, a pass shorter than the width of the brush — into the whole width'),
    ('1902811', 'touch-2: a jab of a narrow brush with a sharp tip — as a spot'),
    ('bca5b96', 'D-1-2: a picked brush (`pick`) — a full brush of one volume, it goes empty otherwise'),
    ('6cf60bc', 'R-1: the supply of the hair of a picked brush in mm — on a canvas that is not 8 px/mm the brush goes empty on another path'),
    ('b46970c', 'F-2: a flowing pass (`even`, a thinner) over dry paint runs into its hollows'),
    ('F-3', 'F-3: a pass does not level the dry paint of its own layer under itself (the relief of the dry stands); a crust and a half-dry — weaker'),
    ('knife-1', 'the palette knife: the knife counts by its own core (a smooth plane, a bank along the pass, rollers at its sides, a clod at the lift-off, over the dry — only the new paint); wet paint driven by a brush onto a neighbouring place carries the wetness of the place it came from'),
    ('jab-2', 'N-2: a jab of a round brush — the circle of the tuft with a fringe of tips (not a stack of strands); a short pass up to 1.5 of the width — the brush stands into the whole width even under a `stop`, without a thin place by the stroke and without the strands leaving at the first touch'),
    ('Z-1', 'Z-1: a wiped soft brush (the load 0) at the edge of the paint of its own layer and beyond it — past the edge it lays nothing (there was a film without colour over the whole track — grey over a light lower layer); coming into the paint out of an empty place it carries no grey into it (the drop took the colour of the first pixel of the edge); the paint it drives onto an almost empty place carries its own colour. In a wet layer under the whole track — as it was'),
    ('D-7', 'D-7: the tuft of a flat has a thickness (the brush field `tuft_mm`; without the field — 0.225 of the width, 0.5–3 mm): on its edge (`touch` < 1) the brush is turned edge-on to the pass — the track is a solid band of the thickness of the tuft, it widens with the pressure and the tilt, the hair along the pass (there were threads with a gap and up to the whole width by the pressure 0.85: a wedge edge-on by the pressure); the same — `"rotation_along"` 90° (there was a line of 2 px); a jab of the flat does not depend on `touch`. Flat, and on arcs, — as it was, bit for bit; the former edge — `tuft_mm` 0'),
    ('K_-14but_', 'K-14a: a new tool of removal — the stylus (`"tool": "stylus"`): a hard round end pushes the wet aside into rollers, the volume on the canvas is the same. The pixels of former journals are the same bit for bit: the former engine does not know rows with a stylus'),
    ('K_-14b_', 'K-14b: a brush of tufts — the brush fields `tufts`, `in_tuft`, `fan` (the presets `fan`, `ragged`): the hair stands in tufts with gaps, a pass lays the lines of the tufts, a jab — their dashes; a row of a pass with such a brush carries the lines in the field "lines". The pixels of former journals are the same bit for bit: without these fields the brush is as it was; the former engine does not know the fields'),
    ('K_-14b_-2', 'K-14b-2: a jab with a brush of tufts that have a thickness (`ragged`) — spots of clumps: a tuft lies with its whole thickness, as a flat of the same width, and with the spend of its tips beyond it (there were specks of 2–8 px: the thickness of the tuft did not go into the length of the print). The passes with such a brush, the `fan` one (`tuft_mm` 0) and brushes without `tufts` — as they were, bit for bit'),
    ('Долг-f_', 'Debt-f: live paint (a pass without colour after `pick`) spreads in the hair over the neighbouring ridges, as at a sparely picked one (`supply`), and the tip is fed from the hair to the measure of the remainder — the brush empties as a whole and not in its middle (there were \'rails\': two threads at the edges and an empty middle), the outcome — as of a dry brush over the whole width; a jab of the round one — without the supply of a ridge along the pass (a poor ridge laid a gap through the point: a narrow round of 5–6 px — as a ring or as a \'letter\' with a hole); an almost empty soft brush with paint at the edge of the paint of the layer — the colour of the empty place of the layer and of the film in the thousandths of the pass does not go into the drop (as at a wiped one, Z-1; there were grey specks). The passes with colour of the flat, the round and the bristle, the jabs of other brushes — as they were'),
    ('Nt-1', 'Nt-1: the grab of the film does not leave 0–1 (it went up to 2.3, where the film under the pass became thinner): over what has grabbed, a pass adds paint instead of taking it off, the thickness does not grow without a limit. The pixels change only on sheets where the grab was above 1; a saved sheet with such a grab is read with 1'),
    ('Dl-2', 'Dl-2: the scraper takes off by the coverage of a pixel by the pass (how much of the area of the pixel the edge went over in a step) and not by the product of the shares of the steps: a pass not on a whole px and a slanting one take off down to the ground (there was a film over the whole length: the start at 0.25 px — 0.058 h, a tilt of 1° — 0.017). The roller past the ends of the edge and the clod at the lift — the same. The journals of former versions (with "physics" in the header before Dl-2) replay counts with the former scraper bit for bit, a header without "physics" — with the current one; the rag, the stylus, the knife and the passes — as they were. Dl-2b (the same version, before the release): the band of a step is between the middle lines of the edge of neighbouring steps at the place of the pixel and not a band of one step of the path at the middle of the edge: along an arc and at the vertices of a polyline the outer half of the edge takes off down to the ground (there was a comb of teeth and a haze towards the outer edge: R 170, +9 px — 0.035 h); a straight one — as it was. Dl-2c (the same version): half of the band of a step takes off a pixel only within a half-width of the edge from the path of its middle at that half of the step: on a sharp turn (150°–179°) and on a pass back and forth the edge does not take off ahead of the vertex where it was not (there was a wedge of the ground up to ~29 px); an arc, a corner and a straight one — as in Dl-2b'),
    ('Дл-2g_', 'Dl-2d: the scraper back and forth exactly 180°: at the step at the vertex of an exact turnaround there was no direction of the pass (the mean difference of neighbouring points — zero) — the whole window of the step was taken off, with a frame up to ~29 px around the track, where there was no edge, and what was taken off vanished (a turnaround of 180° — −251 out of 50 018 h·px²). Now the direction there is across the pass that came in, as at a turn of 180.01°: the track ends at the vertex with a rounding of half the width of the edge, as at 179°, the paint on the canvas. The journals of the physics of Dl-2 replay counts with the former turnaround bit for bit; passes without an exact turnaround — as they were'),
    ('Дл-2d_', 'Dl-2e: the stylus back and forth exactly 180°: at the step at the vertex of an exact turnaround the direction of the pass (the mean over the window of the diameter of the end) was zero — the end pushed apart the whole window of the step, with a frame up to ~28 px around the furrow, where there was no end, and the paint vanished (a turnaround of 180° at 12 px — −56 h·px²). Now the direction there, before the smoothing, is across the pass that came in (`removal._turnaround`, as at the scraper since Dl-2d): the track ends at the vertex, as at 179.99° and 180.01°, the paint on the canvas. The journals of former versions replay counts with the former stylus bit for bit; passes without an exact turnaround, the scraper, the rag and the knife — as they were'),
)


def previous_scraper(version):
    """Dl-2: a journal of the physics `version` counts the scraper by the former count (before Dl-2) — a version of the
    history earlier than Dl-2. A header without "physics" (a journal written by hand) and an unknown version (another
    engine, a newer one) — by the current one, as the rest of the physics."""
    names = [in_ for in_, _ in HISTORY_PHYSICS]
    return version in names[:names.index('Dl-2')]


def previous_turnaround(version):
    """Dl-2d: a journal of the physics `version` counts the step of an exact turnaround of the scraper by the former count
    (without a direction) — a version of the history earlier than Dl-2d. A header without "physics" and an unknown
    version — by the current one."""
    names = [in_ for in_, _ in HISTORY_PHYSICS]
    return version in names[:names.index('Дл-2g_')]


def previous_stylus(version):
    """Dl-2e: a journal of the physics `version` counts the step of an exact turnaround of the stylus by the former count
    (without a direction) — a version of the history earlier than Dl-2e. A header without "physics" and an unknown
    version — by the current one."""
    names = [in_ for in_, _ in HISTORY_PHYSICS]
    return version in names[:names.index('Дл-2d_')]


def difference_physics(version):
    """What to say when a journal was written by the physics `version` and the engine has `PHYSICS`: what has changed
    since then."""
    names = [in_ for in_, _ in HISTORY_PHYSICS]
    if version not in names:
        return (f'the journal was written by the physics {version}, the engine has {PHYSICS}: the engine does not know this '
                'version (a journal of another engine or a newer one) — the pixels may part from the sheet')
    after = HISTORY_PHYSICS[names.index(version) + 1:]
    return (f'the journal was written by the physics {version}, the engine has {PHYSICS}: the pixels will part from the '
            'sheet; since then — ' + '; '.join(f'{in_}: {what}' for in_, what in after))


def to_json(v):
    """numpy numbers and tuples -> what json writes exactly (a float — as repr, back the same bit)."""
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (list, tuple)):
        return [to_json(x) for x in v]
    if isinstance(v, dict):
        return {str(k_): to_json(x) for k_, x in v.items()}
    return v


def _kind(rgb):
    kind = getattr(rgb, 'kind', None)
    return None if kind is None else to_json(kind)


def color_lines(color):
    """The colour of a call (`stroke`, `pick`) -> the fields of a row of the journal: "color" or "colors" and "paint" (the
    look of the paint as one or as a list — per paint of the picking). None — "color": null (a pass of picked paint)."""
    if color is None:
        return {'color': None}
    from .palette import color_names
    names = color_names(color)         # M-1: a pass with a mix of the palette — the name next to the colour ("swatch")
    d_ = _color_lines(color)
    if names is not None:
        d_['swatch'] = names
    return d_


def _color_lines(color):
    c_ = list(color)
    from .tool import _number
    if c_ and _number(c_[0]):
        d_ = {'color': [to_json(v) for v in c_]}
        kind = _kind(color)
        if kind is not None and kind != 'opaque':
            d_['paint'] = kind
        return d_
    paints, views = [], []
    for src in c_:
        eh = list(src)
        if len(eh) == 2 and not _number(eh[0]):
            rgb, share = eh
        elif len(eh) == 4:
            rgb, share = eh[:3], eh[3]
        else:
            rgb, share = src, 1.0          # debt Nt-5: the look of a paint without a share — into "paint" (`kind` of the paint itself)
        paints.append([to_json(v) for v in list(rgb)[:3]] + [to_json(share)])
        views.append(_kind(rgb) or 'opaque')
    d_ = {'colors': paints}
    if any(in_ != 'opaque' for in_ in views):
        d_['paint'] = views[0] if all(in_ == views[0] for in_ in views) else views
    return d_


def _mark_medium(paints):
    """Debt 3 of Nt-5: the mark of the medium of the picking (`tool.parse_color`) — the field "pick_medium" of the row
    "pick_linear": true — one paint, and it is the medium (`paint.medium`, F-2: there is no bad-mixing of strands); a list
    per paint of the picking (`paint.without_pigment`, Nt-5: a medium at 'mixed_in' dilutes and does not whiten). No mark
    — no field (the row as before)."""
    if getattr(paints, 'medium', False):
        return {'pick_medium': True}
    without = getattr(paints, 'without_pigment', None)
    return {} if without is None else {'pick_medium': [bool(m_) for m_ in without]}


def s_metkoi_mediuma(paints, label):
    """Debt 3 of Nt-5: the paints of a picking (a list of pairs), read out of "pick_linear" or the state of a replay — with
    the mark of the medium `label` ("pick_medium": true, a list per paint or None — no mark, the paints as they are)."""
    if label is None:
        return paints
    from .tool import _Paints
    if not isinstance(paints, _Paints):
        paints = _Paints(paints)
    if label is True:
        paints.medium = True
    else:
        if len(label) != len(paints):
            raise ValueError(f'"pick_medium" as a list — one mark per paint of "pick_linear" ({len(paints)})')
        paints.without_pigment = tuple(bool(m_) for m_ in label)
    return paints


class Journal:
    """The journal file of one canvas. It writes rows, remembers the brushes (the name, the fields, what is on the tips by
    the journal), and the place for a rollback."""

    def __init__(self, path, canvas, continue_=None):
        self.path = os.fspath(path)
        self.pause = 0
        self.brushes = {}          # id(brush) -> [the brush, the name, the fields, the remainder by the journal, the paint by the journal, the wipes of the brush at the last pass (None — after a row about a wipe)]
        self.number = 0           # the last brush name given out, 'k_N'
        self.line_count = 0           # K-3: the rows in the file — the number of the last one (a pass remembers its frame by it, `Canvas.edit`)
        self.stage = self.subject = None
        if continue_ is None:
            self._f_ = open(self.path, 'wb')
            header = {'canvas': [canvas.full_width, canvas.full_height], 'ground': list(canvas.ground_srgb)}
            if canvas.px_on_mm is not None:
                header['px_per_mm'] = canvas.px_on_mm
            if canvas.grain is not None:
                header['grain'] = list(canvas.grain)
            header['physics'] = PHYSICS
            if canvas.seed:
                header['seed'] = canvas.seed
            header['seeds'] = 'tree'      # A-9: a row without a "seed" takes the seed out of the sheet, the stage, the object and its own points
            if getattr(canvas, '_hand', None) is not None:
                header['arm'] = canvas._hand.header()    # Rm-3: the handle of the hand (`hand.json`); replay does not read the field
            self.line(header)
        else:
            self._continue(*continue_)

    def _continue(self, npz, counter):
        """The journal of a canvas taken out of an `npz`: cut it after the row {"saved": the file name, "counter": the
        counter} (the last such one) and write on."""
        if not os.path.exists(self.path):
            raise ValueError(f'journal {self.path}: there is no file — there is nothing to continue')
        name = os.path.basename(os.fspath(npz))
        spot, first = None, None
        with open(self.path, 'rb') as f:
            byte = line_count = 0
            for wet in f:
                byte += len(wet)
                line_count += 1
                if first is None:
                    first = json.loads(wet)
                if b'"saved"' in wet:
                    z_ = json.loads(wet)
                    if z_.get('saved') == name and z_.get('counter') == counter:
                        spot = (byte, z_, line_count)
        if (first or {}).get('physics') != PHYSICS:
            raise ValueError(f'journal {self.path}: the physics {(first or {}).get("physics")}, the engine has {PHYSICS} — '
                             'this sheet cannot be continued by this engine')
        if spot is None:
            raise ValueError(f'journal {self.path}: there is no row {{"saved": "{name}"}} with the counter {counter} — '
                             'the canvas was not saved with this journal or the journal was cut earlier')
        byte, z_, self.line_count = spot
        self._save_tail(byte, name)
        self._f_ = open(self.path, 'r+b')
        self._f_.truncate(byte)
        self._f_.seek(byte)
        self.number = int(z_.get('brushes', 0))
        self.stage, self.subject = z_.get('stage'), z_.get('object')

    def _save_tail(self, byte, name):
        """M-12: the rows of the journal after the point of saving `name` (from the byte `byte`) — before the cut into
        `<journal>.until_rollback` (there is — `.until_rollback.2`, `.3`, …: the former copy is not overwritten) byte for
        byte and a line into stderr. No tail — nothing."""
        if os.path.getsize(self.path) <= byte:
            return None
        with open(self.path, 'rb') as f:
            f.seek(byte)
            tail = f.read()
        copy, k = self.path + '.until_rollback', 2
        while os.path.exists(copy):
            copy, k = f'{self.path}.until_rollback.{k}', k + 1
        with open(copy, 'xb') as f:
            f.write(tail)
            f.flush()
            os.fsync(f.fileno())
        line_count = sum(1 for s in tail.splitlines() if s.strip())
        sl = 'line' if line_count % 10 == 1 and line_count % 100 != 11 else 'lines'
        print(f'the journal is cut down to {name}: {line_count} {sl} after it — into {copy}', file=sys.stderr, flush=True)
        return copy

    # ------------------------------------------------------------------ writing
    def line(self, d_):
        self._f_.write(json.dumps(d_, ensure_ascii=False, separators=(', ', ': ')).encode('utf-8') + b'\n')
        self._f_.flush()
        self.line_count += 1

    def _intention(self, d_, stage=None, subject=None, intention=None):
        eh = self.stage if stage is None else stage
        resp_ = self.subject if subject is None else subject
        if eh is not None:
            d_['stage'] = to_json(eh)
        if resp_ is not None:
            d_['object'] = to_json(resp_)
        if intention is not None:
            d_['intent'] = to_json(intention)
        return d_

    def brush(self, k_):
        """The name of the brush in the journal; before a pass — the rows without which replay will not come to the same
        brush: the definition (the first time and after an edit of the fields), a wipe, dirt from another canvas, the
        picked paint."""
        z_ = self.brushes.get(id(k_))
        fields = asdict(k_)
        if z_ is None:
            self.number += 1
            z_ = [k_, f'k_{self.number}', None, None, None, None]
            self.brushes[id(k_)] = z_
        if z_[2] != fields:
            self.line({'brush': z_[1], 'def': to_json(fields)})
            z_[2] = fields
        kr = k_._paint
        if kr is not z_[4] and (isinstance(kr, Loaded) or isinstance(z_[4], Loaded)):      # D-1: live paint — by its own rows
            if kr is None and wet_field(k_, '_left') is None:      # Nt-2: rinsed — do not wait for the cores (the recount of the wet does not change None)
                self.line({'rinse': z_[1]})
                z_[3] = z_[4] = z_[5] = None
            elif isinstance(kr, Loaded):
                pick = getattr(k_, '_pick', None)
                s_nabora = bool(kr.deeds) and kr.deeds[0][0] in ('load', 'rinse') and pick is not None and pick[2] is kr   # the deeds began with a picking (or a rinse before it): they do not depend on the former thing on the brush
                if s_nabora or (kr.deeds and kr.from2 is z_[4]):
                    for case in kr.deeds:
                        if case[0] == 'load':
                            polya_cveta = color_lines(pick[0])
                            d_ = {'load_brush': z_[1]}
                            d_.update(polya_cveta)
                            d_.update(amount=to_json(case[1]), layout=pick[1])
                            self.line(d_)
                        else:
                            self.line({case[0]: z_[1]})
                            if wet_field(k_, '_left') is None:
                                z_[3] = z_[5] = None
                else:                             # the load came not by deeds after a pass of this journal (a pass on another canvas, a rollback of somebody's snapshot): as it is
                    paints, layout = kr
                    self.line({'brush': z_[1], 'pick_linear': [[to_json(c), float(d_)] for c, d_ in paints],
                                 'pick_cover': getattr(paints, 'turbidity', None), **_mark_medium(paints),
                                 'layout': layout, 'left': [to_json(kr.supply), to_json(kr.drop)]})
            if isinstance(kr, Loaded):
                z_[4] = kr
        wet_data = wet_field(k_, '_left')
        wiped = wet_data is None and z_[5] is not None and z_[5] != k_.__dict__.get('_wipes', 0)
        if wet_data is not z_[3] or wiped:                 # 2b: a pass of this canvas that is still counted on the cores — the same object as the label
            ost = None if wet_data is None else k_._left  # (a pass of another canvas — being recounted); Nt-2: a wiped one — do not wait for the cores:
                                                         # a recounted pass writes the remainder of the brush only if its label is in it.
                                                         # The tail of Nt-3: it was wiped after a pass — a row wipe even then, when the pass
                                                         # left nothing on the brush (a palette knife): on the cores its remainder is not yet there,
                                                         # and the journal at any number of cores is one
            if ost is None:
                self.line({'brush': z_[1], 'wipe': True})
            else:
                self.line({'brush': z_[1], 'dirt': [to_json(np.asarray(a, np.float64)) for a in ost]})
            z_[3], z_[5] = ost, None
        if k_._paint is not z_[4]:
            pick = getattr(k_, '_pick', None)
            if k_._paint is None:
                self.line({'brush': z_[1], 'pick': None})
            elif pick is not None and pick[2] is k_._paint:
                polya_cveta = color_lines(pick[0])
                peak = {'brush': z_[1], 'pick': polya_cveta.pop('color', None) if 'color' in polya_cveta else polya_cveta.pop('colors')}
                peak.update(polya_cveta)
                peak['layout'] = pick[1]
                self.line(peak)
            else:                                 # the paint on the brush came not through `pick` (a rollback of somebody's snapshot): as it is
                paints, layout = k_._paint
                self.line({'brush': z_[1], 'pick_linear': [[to_json(c), float(d_)] for c, d_ in paints],
                             'pick_cover': getattr(paints, 'turbidity', None), **_mark_medium(paints), 'layout': layout})
            z_[4] = k_._paint
        return z_[1]

    def after_stroke(self, k_):
        z_ = self.brushes[id(k_)]
        z_[3], z_[4] = wet_field(k_, '_left'), k_._paint
        z_[5] = k_.__dict__.get('_wipes', 0)          # there was a pass: a wipe after it — by the row wipe (the tail of Nt-3)

    def computed(self, k_, label, left):
        """2b: a pass of the brush is recounted on the cores — instead of its label the journal remembers what is left on the
        brush."""
        z_ = self.brushes.get(id(k_))
        if z_ is not None and z_[3] is label:
            z_[3] = left

    # ------------------------------------------------------------------ rollback
    def spot(self):
        """Where the journal is now: for a snapshot of the canvas."""
        return (self._f_.tell(), self.number, self.stage, self.subject,
                {k_: list(z_) for k_, z_ in self.brushes.items()}, self.line_count)

    def rollback(self, spot):
        byte, self.number, self.stage, self.subject, brushes, self.line_count = spot
        self._f_.truncate(byte)
        self._f_.seek(byte)
        self._f_.flush()
        self.brushes = {k_: list(z_) for k_, z_ in brushes.items()}

    def saved(self, path, counter):
        """The row {"saved": the file name, "counter": the count of passes, "brushes": how many brushes were named}: from it
        `Canvas.load(…, journal=)` will continue the journal. Replay skips it."""
        self.line(self._intention({'saved': os.path.basename(os.fspath(path)), 'counter': int(counter), 'brushes': self.number}))

    def close(self):
        f_ = getattr(self, '_f_', None)
        if f_ is not None and not f_.closed:
            f_.close()

    __del__ = close
