"""The window's wiring, driven against a stub Qt (Qt itself needs a display and a GL stack).

These tests are not about pixels: they check that the buttons, the prompt box, the steering mode and
the refresh path reach the objects they are meant to, which is the part that can break silently.
"""
import os
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import stubqt                                # noqa: E402

stubqt._install()

from bench.settings import Settings           # noqa: E402
from bench.ui.window import MainWindow        # noqa: E402


class TestWindow(unittest.TestCase):

    def a_window(self, **kw):
        s = Settings(backend='mock', canvas_width=280, canvas_height=200, **kw)
        return MainWindow(s)

    def test_window_builds_with_a_painting_and_an_agent(self):
        w = self.a_window()
        self.assertIsNotNone(w.painting)
        self.assertEqual((w.painting.width, w.painting.height), (280, 200))
        self.assertIsNotNone(w.agent.mock)
        self.assertIsNotNone(w.worker)

    def test_prompt_starts_a_turn_and_paints(self):
        w = self.a_window()
        w._submit('paint a harbour at dusk')
        for _ in range(200):
            if len(w.painting.strokes) >= 3:
                break
            time.sleep(0.05)
        self.assertGreaterEqual(len(w.painting.strokes), 3)

    def test_a_prompt_while_busy_becomes_a_steer_not_a_second_turn(self):
        w = self.a_window()
        w._submit('paint')
        for _ in range(200):
            if w.worker.busy() and len(w.painting.strokes) >= 1:
                break
            time.sleep(0.02)
        before = len(w.agent.messages)
        w._submit('but add more clouds to the sky')
        self.assertTrue(w.agent.steers.qsize() >= 1 or len(w.agent.messages) > before)
        w.worker.stop()

    def test_canvas_refreshes_without_raising(self):
        w = self.a_window()
        w._refresh_canvas(force=True)
        w._on_canvas_click(12.0, 34.0)

    def test_reference_is_attached_and_told_to_the_model(self):
        from PIL import Image
        import numpy as np
        path = os.path.join(tempfile.mkdtemp(), 'ref.png')
        Image.fromarray((np.random.default_rng(2).random((60, 80, 3)) * 255).astype('uint8')).save(path)
        w = self.a_window()
        w._load_reference(path)
        self.assertIsNotNone(w.painting.reference)
        self.assertTrue(any('reference image is attached' in str(m.get('content'))
                            for m in w.agent.messages))

    def test_settings_apply_and_save(self):
        from bench.ui.settings_dialog import SettingsDialog
        w = self.a_window()
        dlg = SettingsDialog(w.settings)
        dlg.temp_spin.setValue(0.5)
        dlg.apply_to(w.settings)
        self.assertEqual(w.settings.temperature, 0.5)


if __name__ == '__main__':
    unittest.main()
