"""The tool layer: what a model can do, and — just as important — what it cannot."""
import os
import tempfile
import unittest

import numpy as np
from PIL import Image

from bench.painting import Painting
from bench.tools import vocabulary as V


def a_painting(**kw):
    tmp = tempfile.mkdtemp()
    return Painting(320, 240, journal=os.path.join(tmp, 'j.jsonl'), **kw)


class TestTools(unittest.TestCase):

    def test_every_tool_has_a_spec(self):
        for name, tool in V.ALL.items():
            spec = tool.spec()
            self.assertEqual(spec['function']['name'], name)
            self.assertIn('parameters', spec['function'])
            self.assertTrue(tool.summary, name)

    def test_stroke_lays_paint_and_answers(self):
        p = a_painting()
        got = V.call(p, 'stroke', {'points': [[20, 30], [300, 40]], 'color': [120, 140, 170]})
        self.assertTrue(got['ok'], got)
        self.assertEqual(len(p.strokes), 1)
        self.assertIn('closed', got)

    def test_colour_forms(self):
        p = a_painting()
        for c in ([10, 20, 30], '#0a141e', 'ochre'):
            self.assertTrue(V.call(p, 'stroke', {'points': [[10, 10], [100, 10]], 'color': c})['ok'], c)
        bad = V.call(p, 'stroke', {'points': [[10, 10], [100, 10]], 'color': 'not a colour'})
        self.assertFalse(bad['ok'])

    def test_bad_arguments_are_answered_not_raised(self):
        p = a_painting()
        for name, args in (('stroke', {'points': 'nonsense', 'color': [1, 2, 3]}),
                           ('stroke', {'points': [[1, 2], [3, 4]], 'color': [1, 2, 3], 'brush': 'hammer'}),
                           ('nope', {}), ('stroke', 'not json')):
            got = V.call(p, name, args)
            self.assertFalse(got['ok'], (name, args))
            self.assertIn('why', got)

    def test_wash_fills_a_region(self):
        p = a_painting()
        got = V.call(p, 'wash', {'region': [10, 10, 300, 200], 'color': [90, 110, 130],
                                 'angle': 90, 'spacing': 20, 'layer': 'sky'})
        self.assertTrue(got['ok'])
        self.assertGreater(got['strokes'], 3)
        self.assertIn('sky', p.canvas.layers)

    def test_undo_steps_back(self):
        p = a_painting()
        for i in range(3):
            V.call(p, 'stroke', {'points': [[10, 20 + 20 * i], [300, 25 + 20 * i]], 'color': [200, 120, 60]})
        before = p.measure()['L']
        got = V.call(p, 'undo', {'count': 2})
        self.assertTrue(got['ok'])
        self.assertEqual(len(p.strokes), 1)
        self.assertNotEqual(p.measure()['L'], before)

    def test_palette_names_a_mix(self):
        p = a_painting()
        got = V.call(p, 'palette', {'name': 'sea', 'color': [40, 70, 110]})
        self.assertTrue(got['ok'])
        self.assertTrue(V.call(p, 'stroke', {'points': [[10, 10], [200, 200]], 'color': 'sea'})['ok'])


class TestNoCopying(unittest.TestCase):
    """The brief's hard rule: the reference may be looked at, never copied into paint."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.ref = os.path.join(self.dir, 'ref.png')
        rng = np.random.default_rng(1)
        Image.fromarray((rng.random((120, 160, 3)) * 255).astype('uint8')).save(self.ref)
        self.p = a_painting()
        self.p.set_reference(self.ref)

    def test_reference_tools_return_no_pixels(self):
        for name, args in (('describe_reference', {}), ('sample_reference', {'region': [0, 0, 40, 40]})):
            got = V.call(self.p, name, args)
            self.assertTrue(got['ok'], got)
            self.assertNotIn('picture', got)
            self.assertNotIn('pixels', got)
            for v in got.values():
                self.assertNotIsInstance(v, np.ndarray, f'{name} leaked an array')

    def test_look_reference_shows_a_picture_only(self):
        got = V.call(self.p, 'look_reference', {})
        self.assertIsInstance(got['picture'], np.ndarray)
        # …and the picture is not a thing the painter can lay: no tool takes an image as paint
        for name, tool in V.ALL.items():
            props = (tool.schema or {}).get('properties', {})
            self.assertNotIn('image', props, name)

    def test_describe_reference_says_what_it_is(self):
        got = V.call(self.p, 'describe_reference', {})
        self.assertIn('how_to_use', got)
        self.assertIn('never', got['how_to_use'].lower())
        self.assertEqual(len(got['tone_grid_L']), 4)


if __name__ == '__main__':
    unittest.main()
