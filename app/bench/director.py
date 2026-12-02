"""A scripted painter — for demos without a GGUF, for tests, and as a reference of the tool language.

`Director` reads the prompt and produces an ordered plan of tool calls. It is deterministic: the same
prompt on the same canvas gives the same sheet, which is what makes it usable as a test fixture and
as the "mock" backend of the app (Settings → backend: mock).
"""
from __future__ import annotations

import json
import re


class Director:
    """A rule-based painter. Not a model: it is the fallback and the fixture."""

    def __init__(self, width: int = 900, height: int = 640):
        self.width, self.height = width, height
        self.i = 0
        self.palette = {'sky': (126, 160, 196), 'cloud': (232, 228, 218), 'hill': (96, 106, 74),
                        'field': (150, 146, 84), 'tree': (54, 62, 44), 'path': (196, 176, 128)}

    def script(self, prompt: str) -> list[tuple[str, dict]]:
        """The whole painting as tool calls. A prompt word can steer the palette."""
        w, h, p = self.width, self.height, dict(self.palette)
        low = (prompt or '').lower()
        if 'sunset' in low or 'evening' in low or 'dusk' in low:
            p.update(sky=(196, 132, 96), cloud=(236, 196, 150), field=(120, 96, 62))
        if 'night' in low or 'moon' in low:
            p.update(sky=(42, 52, 84), cloud=(120, 130, 150), field=(40, 46, 52), hill=(30, 34, 40))
        if 'winter' in low or 'snow' in low:
            p.update(field=(226, 230, 236), hill=(200, 206, 214), cloud=(240, 242, 246))
        steps: list[tuple[str, dict]] = [
            ('plan', {'text': 'Sky at the top third, a hill line, a field, a path, one tree as the accent. '
                              'Wide and loose first, the tree last with a small brush.'}),
            ('stroke', {'points': [[0, 20], [w, 40]], 'color': list(p['sky']), 'brush': 'flat',
                        'width': max(24, w // 6), 'load': 'normal', 'layer': 'sky'}),
            ('stroke', {'points': [[0, int(h * 0.18)], [w, int(h * 0.15)]], 'color': list(p['sky']),
                        'brush': 'flat', 'width': max(16, w // 8), 'load': 'normal', 'layer': 'sky'}),
            ('stroke', {'points': [[int(w * 0.1), int(h * 0.26)], [int(w * 0.5), int(h * 0.22)],
                                   [int(w * 0.85), int(h * 0.27)]], 'color': list(p['cloud']),
                        'brush': 'soft', 'width': max(12, w // 10), 'load': 'normal', 'layer': 'sky'}),
            ('dry', {'layer': 'sky'}),
            ('stroke', {'points': [[0, int(h * 0.52)], [int(w * 0.4), int(h * 0.45)], [w, int(h * 0.5)]],
                        'color': list(p['hill']), 'brush': 'flat', 'width': max(20, w // 5), 'load': 'normal',
                        'layer': 'land'}),
            ('stroke', {'points': [[0, int(h * 0.58)], [w, int(h * 0.62)]], 'color': list(p['field']),
                        'brush': 'flat', 'width': max(24, w // 4), 'load': 'impasto', 'layer': 'land'}),
            ('dry', {'layer': 'land'}),
            ('look', {}),
            ('stroke', {'points': [[int(w * 0.42), h], [int(w * 0.5), int(h * 0.7)],
                                   [int(w * 0.62), int(h * 0.55)]], 'color': list(p['path']),
                        'brush': 'round', 'width': max(10, w // 14), 'load': 'normal', 'layer': 'path'}),
            ('stroke', {'points': [[int(w * 0.72), int(h * 0.62)], [int(w * 0.73), int(h * 0.42)]],
                        'color': [60, 50, 40], 'brush': 'liner', 'width': 6, 'load': 'normal', 'layer': 'tree'}),
            ('stroke', {'points': [[int(w * 0.68), int(h * 0.42)], [int(w * 0.78), int(h * 0.44)]],
                        'color': list(p['tree']), 'brush': 'ragged', 'width': max(12, w // 12),
                        'load': 'impasto', 'layer': 'tree'}),
            ('look', {'region': [int(w * 0.5), int(h * 0.3), w, int(h * 0.8)]}),
            ('critique', {'text': 'Weak: the horizon is a straight line, the cloud is one blob, the path '
                                  'ends nowhere. Fix: a second cloud, a tuft at the horizon, a narrower far end.'}),
            ('stroke', {'points': [[int(w * 0.25), int(h * 0.18)], [int(w * 0.45), int(h * 0.17)]],
                        'color': [246, 244, 238], 'brush': 'soft', 'width': max(10, w // 16),
                        'load': 'impasto', 'layer': 'sky'}),
            ('stroke', {'points': [[int(w * 0.8), int(h * 0.47)], [int(w * 0.9), int(h * 0.49)]],
                        'color': [70, 76, 58], 'brush': 'dry', 'width': max(10, w // 20), 'load': 'dry',
                        'layer': 'land'}),
            ('save_project', {}),
        ]
        return steps
