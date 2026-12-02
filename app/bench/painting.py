"""The bridge: one painting session on top of the engine.

`Painting` owns the engine canvas, the brushes, the reference image and the journal. Everything
the model can do to the painting goes through here, and every call answers a small JSON-able
dict, because that answer is what the model reads back.

Two rules live in this file:

* the reference image is only ever *measured* (`reference_report`, `sample_region`), never
  sampled pixel by pixel into paint — there is no API here that can do that;
* a session is saved as a *project* (canvas + journal + project.json) so another model, or the
  same one after a restart, can continue exactly where the painting stopped.
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import config

config.engine_on_path()

from brush import Brush, Canvas, gesture, jab                                        # noqa: E402
from brush.paint import from_linear                                                # noqa: E402
from PIL import Image                                                              # noqa: E402

MAX_PIXELS = 1600          # the long side of the canvas, px — big enough for a study, quick enough for a chat


# ----------------------------------------------------------------------------------------- layers, brushes

BRUSHES = {
    # name: (preset, default width px, what a model should reach for it for)
    'flat': ('flat', 60, 'broad mass, a plane of one tone, blocking in'),
    'flat_narrow': ('flat_narrow', 18, 'a line that follows the hand, a contour'),
    'round': ('round', 22, 'general work, soft masses, a rounded end'),
    'soft': ('soft', 48, 'a veil, a graded transition, atmosphere'),
    'dry': ('dry', 40, 'a broken trace, scraped paint, the ground showing through'),
    'liner': ('liner', 4, 'a thin long line, a hair, a rigging, a signature'),
    'fan': ('fan', 30, 'grass, fur, a bunch of parallel lines in one pass'),
    'ragged': ('ragged', 40, 'a worn brush, clumps, a stony or leafy texture'),
    'palette_knife': ('palette_knife', 50, 'a flat plane, a cut edge, scraping wet paint'),
}

LOADS = ('wipe', 'dry', 'normal', 'impasto')
LOAD_VALUES = {'wipe': 0.0, 'dry': 'dry', 'normal': 0.30, 'impasto': 0.90}


@dataclass
class StrokeRecord:
    """One laid stroke, as the app remembers it (the journal has the whole truth)."""
    index: int
    layer: str
    brush: str
    width: float
    color: list
    load: Any
    points: list
    seed: int
    words: str
    at: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        return {'index': self.index, 'layer': self.layer, 'brush': self.brush, 'width': self.width,
                'color': self.color, 'load': self.load, 'points': self.points, 'seed': self.seed,
                'words': self.words, 'at': self.at}


class Painting:
    """A canvas, its brushes, its reference and its journal — one painting session."""

    def __init__(self, width: int = 900, height: int = 640, ground=(150, 141, 126), px_on_mm: float = 8.0,
                 journal: str | None = None, project_dir: str | None = None):
        self.width, self.height = int(width), int(height)
        self.px_on_mm = float(px_on_mm)
        self.project_dir = Path(project_dir) if project_dir else None
        if self.project_dir:
            self.project_dir.mkdir(parents=True, exist_ok=True)
        self.journal = journal or (str(self.project_dir / 'journal.jsonl') if self.project_dir else None)
        self.reference_path: str | None = None
        self.reference_note: str = ''
        self._ref: np.ndarray | None = None
        self.strokes: list[StrokeRecord] = []
        self.plan: str = ''
        self.critiques: list[str] = []
        self._undo: list = []                      # snapshots of the canvas, one per stroke
        self._canvas = Canvas(self.width, self.height, ground=tuple(ground), px_on_mm=self.px_on_mm,
                             journal=self.journal, cores=1)
        self._brushes: dict[str, Brush] = {}
        self.revision = 0                          # bumped by every change; the window redraws on it
        # The window draws this painting on the GUI thread while the model may be mid-stroke in
        # another: a render reading the canvas while a stroke writes it is a race on a numpy buffer,
        # and a race on a numpy buffer is a segfault that looks like Qt's fault. Every entry point
        # takes this lock; it is an RLock because `look()` reads through `picture()`.
        self.lock = threading.RLock()
        self.started = time.time()

    def _touch(self) -> None:
        """Record that the sheet changed, so the window knows to redraw."""
        self.revision += 1

    # ------------------------------------------------------------------ canvas

    @property
    def canvas(self) -> Canvas:
        return self._canvas

    def brush(self, name: str, width: float | None = None) -> Brush:
        """A fresh brush. Brushes are cached per (name, width) and wiped — a model gets a clean brush."""
        if name not in BRUSHES:
            raise ValueError(f'no brush {name!r}; the brushes are: {", ".join(BRUSHES)}')
        preset, default_width, _ = BRUSHES[name]
        w = float(width if width is not None else default_width)
        key = f'{preset}:{w:g}'
        b = self._brushes.get(key)
        if b is None:
            b = Brush.from_file(config.preset(preset), width=w)
            self._brushes[key] = b
        else:
            b.wipe()
        return b

    def picture(self, light: bool = True) -> np.ndarray:
        """The sheet as sRGB uint8 (H, W, 3) — what the viewer shows and the model is allowed to look at."""
        with self.lock:
            lin = self._canvas.picture(light=light)
            return (np.clip(from_linear(lin), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    def picture_png(self, path: str, light: bool = True) -> str:
        Image.fromarray(self.picture(light)).save(path)
        return path

    # ------------------------------------------------------------------ strokes

    def lay(self, points, color_value=None, brush: str = 'flat', width: float | None = None,
            layer: str = 'base', load: str | float = 'normal', end: str = 'stop', seed: int | None = None,
            pressure: float = 0.7, opacity: float = 1.0, thinner: float | None = None,
            dry_after: bool = False) -> dict:
        """Lay one stroke. `points` — control points [[x, y], …]; a single point is a jab."""
        with self.lock:
            return self._lay(points, color_value, brush, width, layer, load, end, seed, pressure,
                             opacity, thinner, dry_after)

    def _lay(self, points, color_value, brush, width, layer, load, end, seed, pressure,
             opacity, thinner, dry_after) -> dict:
        b = self.brush(brush, width)
        load_value = LOAD_VALUES.get(load, load) if isinstance(load, str) else load
        seed = int(seed if seed is not None else (len(self.strokes) + 1) * 7919 % 100000)
        pts = [list(map(float, p)) for p in points]
        if len(pts) == 1:
            path = jab(pts[0][0], pts[0][1], pressure, None)
        else:
            path = gesture(pts, b.width, end, seed=seed, pressure=pressure)
        how = {'brush': b, 'layer': layer, 'load': load_value, 'seed': seed, 'opacity': opacity}
        if thinner is not None:
            how['thinner'] = float(thinner)
        self._push_undo()                          # the undo point: before this stroke
        r = self._canvas.stroke(path, color_value, **how)
        self._touch()
        if r is None:
            return {'ok': False, 'why': 'no trace: the stroke laid nothing (a wiped brush? a stroke off the canvas?)'}
        info = {'ok': True, 'words': str(r), 'rectangle': list(map(int, r)), 'closed': round(float(r.closed), 4),
                'width_px': round(float(r.width or 0.0), 1), 'left_on_brush': r.remaining}
        self.strokes.append(StrokeRecord(len(self.strokes), layer, brush, float(b.width),
                                        list(color_value) if isinstance(color_value, (list, tuple)) else color_value,
                                        load_value, pts, seed, info['words']))
        if dry_after:
            self._canvas.dry(1.0, layer=layer)
        return info

    def dry(self, layer: str | None = None, share: float = 1.0) -> dict:
        with self.lock:
            self._canvas.dry(float(share), layer=layer)
            self._touch()
        return {'ok': True, 'dry': layer or 'all layers'}

    MAX_UNDO = 24

    def _push_undo(self) -> None:
        """Remember the canvas before a change. Cheap: the engine copies a pixel only when it is written."""
        self._undo.append(self._canvas.snapshot())
        while len(self._undo) > self.MAX_UNDO + 1:
            self._undo.pop(0)

    def undo(self, count: int = 1) -> dict:
        """Step back `count` strokes. A rollback also puts out the snapshots taken after it, so the
        canvas and this list stay in step."""
        with self.lock:
            return self._step_back(count)

    def _step_back(self, count: int = 1) -> dict:
        n = max(1, int(count))
        if not self.strokes or not self._undo:
            return {'ok': False, 'why': 'nothing to undo'}
        n = min(n, len(self._undo), len(self.strokes))
        target = self._undo[-n]
        self._canvas.rollback(target)
        del self._undo[len(self._undo) - n:]       # the snapshots after the target are gone in the canvas too
        del self.strokes[-n:]
        self._touch()
        return {'ok': True, 'undone': n, 'strokes': len(self.strokes),
                'layers': list(self._canvas.layers)}

    def wipe_layer(self, layer: str) -> dict:
        """Remove a whole layer (the journal keeps the removal — it is an edit, not a delete of history)."""
        if layer not in self._canvas.layers:
            return {'ok': False, 'why': f'there is no layer {layer!r}; layers: {list(self._canvas.layers)}'}
        self._canvas.remove_layer(layer)
        return {'ok': True, 'layers': list(self._canvas.layers)}

    # ------------------------------------------------------------------ looking

    def look(self, region=None, scale: float = 1.0, light: bool = True, path: str | None = None) -> np.ndarray:
        """A crop of the sheet for the model to look at (sRGB uint8). Region is (x0, y0, x1, y1) in px."""
        if region is None:
            pic = self.picture(light)
        else:
            x0, y0, x1, y1 = [int(round(v)) for v in region]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(self.width, x1), min(self.height, y1)
            pic = self.picture(light)[y0:y1, x0:x1]
        if scale != 1.0 and pic.size:
            h, w = pic.shape[:2]
            pic = np.asarray(Image.fromarray(pic).resize((max(1, int(w * scale)), max(1, int(h * scale))),
                                                        Image.LANCZOS))
        if path:
            Image.fromarray(pic).save(path)
        return pic

    def measure(self, region=None) -> dict:
        m = self._canvas.mean(region, light=False)
        return {'L': round(float(m['L']), 1), 'C': round(float(m['C']), 4), 'h': round(float(m['h']), 1),
                'hex': m['hex'], 'region': list(region) if region else [0, 0, self.width, self.height]}

    # ------------------------------------------------------------------ the reference

    def set_reference(self, path: str, note: str = '') -> dict:
        """Attach a reference image. It is read for *measurements* only (below) — never for paint."""
        img = Image.open(path).convert('RGB')
        img.thumbnail((MAX_PIXELS, MAX_PIXELS), Image.LANCZOS)
        self.reference_path = str(path)
        self.reference_note = note
        self._ref = np.asarray(img)
        return {'ok': True, 'size': list(img.size), 'note': note}

    @property
    def reference(self) -> np.ndarray | None:
        return self._ref

    def reference_report(self) -> dict:
        """What the model may know about the reference: composition, tones, directions — not pixels.

        This is the deliberate bottleneck of the whole app: a weak local model is given words and
        numbers about the reference, so it has to rebuild the picture from its own knowledge
        instead of tracing it. It may still look at the reference and its own canvas as pictures.
        """
        ref = self.reference
        if ref is None:
            return {'ok': False, 'why': 'no reference image is attached'}
        h, w = ref.shape[:2]
        grey = ref.astype(np.float32).mean(axis=2) / 255.0
        # coarse tone grid: 4 x 4 cells, as L 0–100
        gy, gx = 4, 4
        grid = []
        for j in range(gy):
            row = []
            for i in range(gx):
                cell = grey[j * h // gy:(j + 1) * h // gy, i * w // gx:(i + 1) * w // gx]
                row.append(round(float(cell.mean()) * 100.0, 0))
            grid.append(row)
        # dominant hue directions from a small palette of quantised colours
        small = np.asarray(Image.fromarray(ref).resize((24, 24), Image.LANCZOS)).reshape(-1, 3)
        quant = (small // 32) * 32
        uniq, counts = np.unique(quant, axis=0, return_counts=True)
        order = np.argsort(-counts)[:6]
        palette = [{'rgb': [int(v) for v in uniq[k]], 'share': round(float(counts[k] / counts.sum()), 3)}
                   for k in order]
        return {'ok': True, 'size': [w, h], 'aspect': round(w / h, 3), 'tone_grid_L': grid,
                'palette': palette, 'note': self.reference_note,
                'how_to_use': 'This is a description, not the picture. Paint from it and from your own '
                              'knowledge of the subject; you may look at the reference as a picture, but never '
                              'copy it pixel by pixel.'}

    def sample_region(self, region) -> dict:
        """Words about one region of the reference: mean tone, spread, direction of the texture, edges."""
        ref = self.reference
        if ref is None:
            return {'ok': False, 'why': 'no reference image is attached'}
        h, w = ref.shape[:2]
        x0, y0, x1, y1 = [int(round(v)) for v in region]
        x0, y0 = max(0, min(w - 1, x0)), max(0, min(h - 1, y0))
        x1, y1 = max(x0 + 1, min(w, x1)), max(y0 + 1, min(h, y1))
        crop = ref[y0:y1, x0:x1].astype(np.float32) / 255.0
        grey = crop.mean(axis=2)
        gy, gx = np.gradient(grey) if min(grey.shape) > 2 else (np.zeros_like(grey), np.zeros_like(grey))
        ang = (np.degrees(np.arctan2(gy.mean(), gx.mean())) + 90.0) % 180.0
        strength = float(np.hypot(gy.mean(), gx.mean()))
        return {'ok': True, 'region': [x0, y0, x1, y1], 'tone_L': round(float(grey.mean()) * 100, 1),
                'spread_L': round(float(grey.std()) * 100, 1), 'warmth': round(float((crop[..., 0] - crop[..., 2]).mean()) * 100, 1),
                'direction_of_change_deg': round(float(ang), 0) if strength > 1e-4 else None,
                'sharpness': round(strength, 4),
                'word': _edge_word(strength, float(grey.std()))}

    # ------------------------------------------------------------------ project

    def summary(self) -> dict:
        return {'size': [self.width, self.height], 'px_on_mm': self.px_on_mm,
                'layers': list(self._canvas.layers), 'strokes': len(self.strokes),
                'journal': self.journal, 'reference': self.reference_path,
                'mean': self.measure(), 'project_dir': str(self.project_dir) if self.project_dir else None}

    def save_project(self, folder: str | None = None) -> str:
        """Canvas .npz + journal + project.json — everything needed to continue."""
        folder = Path(folder or self.project_dir or (config.PROJECTS_DIR / f'session-{int(self.started)}'))
        folder.mkdir(parents=True, exist_ok=True)
        self._canvas.save(str(folder / 'canvas.npz'))
        if self.journal and os.path.exists(self.journal) and Path(self.journal).resolve().parent != folder.resolve():
            shutil.copy2(self.journal, folder / 'journal.jsonl')
        if self.reference_path and os.path.exists(self.reference_path):
            try:
                shutil.copy2(self.reference_path, folder / Path(self.reference_path).name)
            except OSError:
                pass
        meta = {'version': 1, 'created': self.started, 'summary': self.summary(),
                'reference': Path(self.reference_path).name if self.reference_path else None,
                'reference_note': self.reference_note,
                'strokes': [s.as_dict() for s in self.strokes]}
        (folder / 'project.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
        (folder / 'canvas.png').write_bytes(b'')
        self.picture_png(str(folder / 'canvas.png'))
        self.project_dir = folder
        self.journal = str((folder / 'journal.jsonl').resolve())
        return str(folder)

    @classmethod
    def open_project(cls, folder: str) -> 'Painting':
        folder = Path(folder)
        meta = json.loads((folder / 'project.json').read_text(encoding='utf-8'))
        canvas_path = folder / 'canvas.npz'
        journal = folder / 'journal.jsonl'
        h_ = Canvas.load(str(canvas_path), journal=str(journal) if journal.exists() else None, cores=1)
        p = cls.__new__(cls)
        p.width, p.height = h_.width, h_.height
        p.px_on_mm = float(getattr(h_, 'px_on_mm', 8.0) or 8.0)
        p.project_dir = folder
        p.journal = str(journal) if journal.exists() else None
        p._canvas = h_
        p._brushes = {}
        p.strokes = [StrokeRecord(**s) for s in meta.get('strokes', [])]
        p.started = meta.get('created', time.time())
        p.reference_note = meta.get('reference_note', '')
        p.reference_path = None
        if meta.get('reference'):
            ref = folder / meta['reference']
            if ref.exists():
                p.set_reference(str(ref), p.reference_note)
        return p


def _edge_word(strength: float, spread: float) -> str:
    if strength > 0.02:
        return 'a hard edge runs through this place'
    if strength > 0.006:
        return 'a soft transition'
    if spread > 0.12:
        return 'a mottled place without a clear edge'
    return 'a flat place'


def paint_kind(name: str) -> str:
    """Coerce a paint kind the model may want ('opaque', 'semi', 'glaze') to an engine kind."""
    table = {'opaque': 'opaque', 'covering': 'opaque', 'semi': 'semi_opaque', 'semi_opaque': 'semi_opaque',
             'transparent': 'transparent', 'glaze': 'glazing', 'glazing': 'glazing', 'medium': 'medium'}
    return table.get(str(name).lower(), 'opaque')
