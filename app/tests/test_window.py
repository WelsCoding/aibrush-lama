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

from bench import tools as toolbox            # noqa: E402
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



class TestTheWindowStaysResponsive(unittest.TestCase):
    """The failures a user actually hits: a frozen canvas, a dialog that blocks, a crash on close.

    None of these can be seen from "the window builds"; they need the timer path exercised and the
    dialog poked the way a person pokes it before pressing OK.
    """

    def a_window(self, **kw):
        return MainWindow(Settings(backend='mock', canvas_width=280, canvas_height=200, **kw))

    def test_the_canvas_is_redrawn_only_when_the_sheet_changed(self):
        """A 400 ms timer that re-renders an untouched 900×640 sheet is what reads as a freeze."""
        w = self.a_window()
        w._refresh_canvas(force=True)
        calls = []
        w.canvas_view.set_picture = lambda array: calls.append(array.shape)
        w._refresh_canvas()                       # nothing painted since: no render at all
        self.assertEqual(calls, [])
        w.painting.lay([[10.0, 10.0], [120.0, 90.0]], [200, 40, 40], brush='round', width=12.0)
        w._refresh_canvas()                       # one stroke: exactly one render
        self.assertEqual(len(calls), 1)
        self.assertEqual(w.painting.revision, 1)

    def test_the_view_is_handed_the_sheet_at_its_own_size(self):
        w = self.a_window()
        drawn = []
        w.canvas_view.set_picture = lambda array: drawn.append(array.shape)
        w._refresh_canvas(force=True)
        self.assertEqual(drawn, [(200, 280, 3)])

    def test_saving_writes_the_sheet_at_its_real_size(self):
        import numpy as np
        from PIL import Image
        w = self.a_window()
        w.painting.lay([[10.0, 10.0], [200.0, 150.0]], [10, 60, 160], brush='round', width=14.0)
        out = os.path.join(tempfile.mkdtemp(), 'sheet')
        path = w._save_canvas_png(out)            # no suffix: it adds .png
        self.assertTrue(path.endswith('.png'))
        saved = np.asarray(Image.open(path))
        self.assertEqual(saved.shape[:2], (200, 280))
        self.assertGreater(int(saved[..., 2].astype(int).max()), 40)   # the blue stroke is in the file

    def test_the_settings_dialog_can_be_poked_before_it_is_applied(self):
        """Typing a model path used to run `read_gguf` on every keystroke; the buttons below do the same
        work, and each must leave the dialog usable."""
        from bench.ui.settings_dialog import SettingsDialog
        dlg = SettingsDialog(self.a_window().settings)
        dlg.model_edit.setText('/nonexistent/model.gguf')
        dlg.dir_edit.setText('/nonexistent/build/bin')
        self.assertEqual(dlg.model_facts.text(), 'no model chosen')
        for _ in range(3):
            dlg._describe_model()                 # the debounced slot, fired by hand
            dlg._preview_command()
        self.assertIn('choose a model first', dlg.preview.toPlainText())
        self.assertEqual(dlg._facts_timer.interval(), 400)

    def test_the_gguf_is_read_once_however_often_the_label_is_refreshed(self):
        """`read_gguf` costs a pass over the header blocks — it must not run per keystroke, per redraw."""
        import struct
        from bench.llm import gguf as gguf_mod
        from bench.ui.settings_dialog import SettingsDialog

        path = os.path.join(tempfile.mkdtemp(), 'tiny.gguf')
        with open(path, 'wb') as f:
            f.write(b'GGUF')
            f.write(struct.pack('<I', 3))
            f.write(struct.pack('<Q', 0))                     # no tensors
            f.write(struct.pack('<Q', 2))                     # two metadata pairs
            def kv_str(k, v):
                f.write(struct.pack('<Q', len(k))); f.write(k.encode()); f.write(struct.pack('<I', 8))
                f.write(struct.pack('<Q', len(v))); f.write(v.encode())
            def kv_u32(k, v):
                f.write(struct.pack('<Q', len(k))); f.write(k.encode()); f.write(struct.pack('<I', 4))
                f.write(struct.pack('<I', v))
            kv_str('general.architecture', 'llama')
            kv_u32('llama.block_count', 32)

        reads, real = [], gguf_mod.read_gguf
        gguf_mod.read_gguf = lambda p: (reads.append(p), real(p))[1]
        try:
            dlg = SettingsDialog(self.a_window().settings)
            dlg.model_edit.setText(path)
            for _ in range(4):
                dlg._describe_model()
        finally:
            gguf_mod.read_gguf = real
        self.assertEqual(reads, [path])
        self.assertIn('32 layers', dlg.model_facts.text())

    def test_settings_are_written_before_the_backend_is_restarted(self):
        from bench.ui import settings_dialog
        path = os.path.join(tempfile.mkdtemp(), 'paintbench.json')
        w = MainWindow(Settings(backend='mock'))
        order = []
        w.settings.save = lambda *a, **kw: order.append('save')

        class FakeDialog:
            def __init__(self, settings, parent=None):
                self.settings = settings

            def exec(self):
                self.settings.temperature = 0.33
                return 1

            def apply_to(self, settings):
                order.append('apply')

            def deleteLater(self):
                order.append('delete')

        real = settings_dialog.SettingsDialog
        settings_dialog.SettingsDialog = FakeDialog
        w._restart_backend = lambda: order.append('restart')
        try:
            w._open_settings()
        finally:
            settings_dialog.SettingsDialog = real
        self.assertEqual(order, ['apply', 'delete', 'save', 'restart'])
        self.assertEqual(w.settings.temperature, 0.33)

    def test_settings_are_refused_while_the_painter_works(self):
        w = self.a_window()
        w._submit('paint')
        for _ in range(200):
            if w.worker.busy():
                break
            time.sleep(0.02)
        opened = []
        from bench.ui import settings_dialog
        real = settings_dialog.SettingsDialog
        settings_dialog.SettingsDialog = lambda *a, **kw: opened.append(1)
        try:
            w._open_settings()
        finally:
            settings_dialog.SettingsDialog = real
            w.worker.stop()
        self.assertEqual(opened, [])

    def test_closing_during_a_turn_does_not_leave_the_thread_running(self):
        w = self.a_window()
        w._submit('paint a field')
        for _ in range(200):
            if w.worker.busy():
                break
            time.sleep(0.02)
        w.closeEvent(_AnythingEvent())
        thread = w.worker._thread
        self.assertFalse(thread.is_alive())


class TestTheLogPane(unittest.TestCase):

    def test_streamed_text_appears_once_and_nest_between_messages(self):
        from bench.ui.widgets import LogPane
        log = LogPane()
        log.add('system', 'a new sheet')
        for bit in ['I will ', 'block in ', 'the sky.']:
            log.stream(bit)
        log.end_stream('I will block in the sky.')       # the finished answer is not added twice
        text = log.toPlainText()
        self.assertIn('I will block in the sky.', text)
        self.assertEqual(text.count('I will block in the sky.'), 1)
        log.add('tool', 'wash → ok')
        self.assertIn('tool: wash', log.toPlainText())

    def test_a_turn_that_painted_nothing_says_why_in_the_log(self):
        w = MainWindow(Settings(backend='mock', canvas_width=240, canvas_height=180))
        w.log.clear()
        w._on_event('nudge', {'text': 'no tool call in that answer (1) — asking it to paint'})
        w._on_event('error', {'text': 'nothing was painted: 6 answers in a row without a tool call'})
        w._on_event('turn_end', {'steps': 6, 'seconds': 3.2, 'strokes': 0, 'reason': 'no tools'})
        text = w.log.toPlainText()
        self.assertIn('no tool call in that answer', text)
        self.assertIn('nothing was painted', text)
        self.assertIn('kept answering without calling a tool', text)

    def test_an_error_from_the_loop_reaches_the_log(self):
        """The loop's own diagnosis used to be dropped here: the turn ended with no explanation."""
        w = MainWindow(Settings(backend='mock', canvas_width=240, canvas_height=180))
        w.log.clear()
        w._on_event('error', {'text': "the conversation no longer fits the model's context"})
        self.assertIn('fits the model', w.log.toPlainText())

    def test_a_turn_stopped_mid_painting_says_the_sheet_is_not_lost(self):
        """171 strokes on the canvas and 'nothing was painted' in the log is the report's confusion."""
        w = MainWindow(Settings(backend='mock', canvas_width=240, canvas_height=180))
        w.log.clear()
        w._on_event('turn_end', {'steps': 13, 'seconds': 775.1, 'strokes': 171, 'reason': 'no tools'})
        text = w.log.toPlainText()
        self.assertIn('171 strokes', text)
        self.assertIn('press Continue', text)
        self.assertNotIn('nothing was painted', text)
        self.assertNotIn('never called a tool', text)          # that note is for an empty sheet only

    def test_a_paused_turn_says_press_continue(self):
        w = MainWindow(Settings(backend='mock', canvas_width=240, canvas_height=180))
        w.log.clear()
        w._on_event('turn_end', {'steps': 9, 'seconds': 60.0, 'strokes': 40, 'reason': 'paused'})
        self.assertIn('press Continue', w.log.toPlainText())

    def test_a_turn_with_no_room_says_how_to_get_it(self):
        w = MainWindow(Settings(backend='mock', canvas_width=240, canvas_height=180))
        w.log.clear()
        w._on_event('turn_end', {'steps': 4, 'seconds': 12.0, 'strokes': 30, 'reason': 'no room'})
        text = w.log.toPlainText()
        self.assertIn('context', text)
        self.assertIn('16384', text)


class _AnythingEvent:
    def accept(self):
        pass

    def ignore(self):
        pass


if __name__ == '__main__':
    unittest.main()


class TestTheServerLogSurface(unittest.TestCase):
    """`exiting due to HTTP server error` is the only clue a llama.cpp problem gives the user."""

    def test_the_http_server_error_is_explained_once(self):
        w = MainWindow(Settings(backend='mock', canvas_width=240, canvas_height=180))
        w.log.clear()
        for _ in range(3):
            w._on_server_log('0.00.052.152 E srv  server_run_i: exiting due to HTTP server error')
        text = w.log.toPlainText()
        self.assertEqual(text.count('could not start its HTTP server'), 1)   # explained once
        self.assertIn('already taken by another process', text)               # and correctly
        self.assertIn('not from this app', text)

    def test_template_warnings_from_the_server_are_mirrored(self):
        w = MainWindow(Settings(backend='mock', canvas_width=240, canvas_height=180))
        w.log.clear()
        w._on_server_log('chat template does not support tools — tools disabled')
        self.assertIn('does not support tools', w.log.toPlainText())


class TestAnAnswerThatIsOnlyACall(unittest.TestCase):

    def test_a_json_call_is_not_echoed_as_prose(self):
        w = MainWindow(Settings(backend='mock', canvas_width=240, canvas_height=180))
        w.log.clear()
        call_text = '{"name": "wash", "arguments": {"region": [0, 0, 240, 120], "color": [120, 150, 190]}}'
        w._on_event('delta', {'text': call_text[:20]})
        w._on_event('delta', {'text': call_text[20:]})
        w._on_event('text', {'text': call_text})
        w._on_event('tool', {'name': 'wash', 'answer': {'ok': True}})
        text = w.log.toPlainText()
        self.assertNotIn('painter: {"name"', text)     # the call is not the painter's words
        self.assertIn('tool: wash', text)              # but the result is there

    def test_real_prose_is_kept(self):
        w = MainWindow(Settings(backend='mock', canvas_width=240, canvas_height=180))
        w.log.clear()
        w._on_event('delta', {'text': 'A low sun, long shadows.'})
        w._on_event('text', {'text': 'A low sun, long shadows.'})
        self.assertIn('A low sun, long shadows.', w.log.toPlainText())


class TestNoPaintingAgainstAStranger(unittest.TestCase):
    """When our llama-server did not start, whatever answers on that port is not ours."""

    def a_window(self):
        return MainWindow(Settings(backend='server', canvas_width=240, canvas_height=180))

    def test_a_failed_backend_disables_sending_and_says_why(self):
        w = self.a_window()
        w.server.started.emit({'ok': False, 'why': 'port 8912 is already in use (a llama-server is '
                                                   "running there: 'someone-elses-model')",
                               'free_port': 8913, 'busy_port': True})
        self.assertEqual(w.model_status.text(), 'backend: not running')
        self.assertFalse(w.send.isEnabled())
        self.assertIn('already in use', w.log.toPlainText())

    def test_starting_a_turn_without_our_backend_is_refused_not_sent(self):
        w = self.a_window()
        w.server.started.emit({'ok': False, 'why': 'the llama-server started from /x exited immediately'})
        before = len(w.agent.messages)
        w._submit('Paint the sheet.')
        self.assertEqual(len(w.agent.messages), before)          # nothing was sent to the stranger
        self.assertTrue(any('no llama-server of our own' in line for line in w.log.toPlainText().splitlines()))

    def test_a_good_backend_reenables_sending(self):
        w = self.a_window()
        w.server.started.emit({'ok': False, 'why': 'nope'})
        w.server.started.emit({'ok': True, 'alias': 'qwen3.8', 'seconds': 12.5,
                               'plan': {'notes': ['-ngl all']}})
        self.assertTrue(w.send.isEnabled())
        self.assertIn('qwen3.8', w.model_status.text())


class TestTheAppDoesNotEmptyItsOwnLogIntoAFailure(unittest.TestCase):
    """The regression from the report: every start announced a port conflict that did not exist.

    The launch notes are written into the same pane as llama.cpp's output, and one of them *mentioned*
    "exiting due to HTTP server error" — so the watcher matched its own note on whatever port the user
    had chosen, while `start.sh --doctor` quite correctly called that port free.
    """

    def a_window(self):
        return MainWindow(Settings(backend='mock', canvas_width=240, canvas_height=180))

    def notes(self, w):
        return ['qwen3vl · 36 layers · Q8_0 · 8.1 GB', 'context 16384 (trained 262144)',
                'KV cache ≈ 2.25 GB', 'all layers on the GPU',
                '"exiting due to HTTP server error" in the server log means its HTTP server could '
                'not start: the port is taken or the model did not load']

    def test_a_launch_note_is_never_read_as_the_server_failing(self):
        w = self.a_window()
        w.log.clear()
        w._on_server_log('$ llama-server -m model.gguf --port 8913')
        for note in self.notes(w):
            w._on_server_log('  · ' + note)
        text = w.log.toPlainText()
        self.assertNotIn('could not start its HTTP server', text)
        self.assertNotIn('already', text)

    def test_the_plan_no_longer_carries_that_phrase_at_all(self):
        from bench.llm import gguf
        from tests.fixture_gguf import write_tiny_gguf
        path = write_tiny_gguf(os.path.join(tempfile.mkdtemp(), 'm.gguf'))
        plan = gguf.plan_launch(gguf.read_gguf(path), '/tmp/bin', host='127.0.0.1', port=8913)
        self.assertFalse([n for n in plan['notes'] if 'exiting due to' in n.lower()])

    def test_a_real_llama_cpp_line_is_still_explained(self):
        w = self.a_window()
        w.log.clear()
        w._on_server_log('0.00.052.152 E srv  server_run_i: exiting due to HTTP server error')
        self.assertIn('could not start its HTTP server', w.log.toPlainText())

    def test_each_start_earns_its_own_diagnosis(self):
        w = self.a_window()
        w.log.clear()
        w._start_backend = lambda: None          # do not spawn anything
        w._on_server_log('0.00.052.152 E srv  server_run_i: exiting due to HTTP server error')
        w._http_error_explained = False          # what the next `_start_backend` does
        w._on_server_log('0.00.052.152 E srv  server_run_i: exiting due to HTTP server error')
        self.assertEqual(w.log.toPlainText().count('could not start its HTTP server'), 2)


class TestTheLogShowsTheAnswerAsItIsWritten(unittest.TestCase):
    """The report's screenshot: the same finished paragraph, printed a hundred times.

    `stream()` appended the *whole* answer on every token, so a turn ended with a wall of near-copies
    of itself — and the model's reasoning was dropped on the floor.
    """

    def test_a_long_streamed_answer_is_one_block_not_one_per_token(self):
        from bench.ui.widgets import LogPane
        log = LogPane()
        appends = []
        log.append = lambda html='': appends.append(html)
        for word in 'I will block in the sky then the land then the tree'.split():
            log.stream(word + ' ')
        log.end_stream('I will block in the sky then the land then the tree')
        # one block for the streaming answer, at most one more for the finished line — never a
        # block per token
        self.assertLessEqual(len(appends), 2)
        self.assertLess(len(appends), 5)
        self.assertEqual(log.toPlainText().count('I will block in the sky'), 1)

    def test_reasoning_is_visible_and_kept_once(self):
        from bench.ui.widgets import LogPane
        log = LogPane()
        for bit in ['First the sky. ', 'Then the water.']:
            log.stream(bit, kind='reasoning')
        log.end_stream(reasoning='First the sky. Then the water.')
        text = log.toPlainText()
        self.assertIn('thinking: First the sky. Then the water.', text)
        self.assertEqual(text.count('Then the water.'), 1)

    def test_the_window_shows_thinking_while_it_arrives(self):
        w = MainWindow(Settings(backend='mock', canvas_width=240, canvas_height=180))
        w.log.clear()
        w._on_event('delta_reasoning', {'text': 'The horizon sits a third down. '})
        w._on_event('reasoning', {'text': 'The horizon sits a third down.'})
        self.assertIn('thinking: The horizon sits a third down.', w.log.toPlainText())

    def test_a_new_session_clears_the_transcript_too(self):
        w = MainWindow(Settings(backend='mock', canvas_width=240, canvas_height=180))
        w._on_event('note', {'text': 'something from the last session'}) if False else None
        w.log.add('note', 'something from the last session')
        w._new_session()
        self.assertNotIn('something from the last session', w.log.toPlainText())


class CountingManager:
    """A ServerManager that answers at once and remembers what it was asked to do."""

    def __init__(self):
        self.calls = []
        self.on_log = lambda line: None
        self.running = False
        self.epoch = 0

    def start(self, settings):
        self.calls.append(settings)
        self.running = True
        return {'ok': True, 'alias': 'counting-model', 'seconds': 0.1, 'plan': {'notes': []}}

    def stop(self, timeout=8.0, epoch=None):
        self.running = False

    def cancel(self):
        pass

    def client(self, settings):
        class C:
            def model_alias(self):
                return 'counting-model'
        return C()


class TestTheModelIsLoadedWhenTheUserAsks(unittest.TestCase):
    """Opening the window is not a request for a minute of GPU memory."""

    def a_window(self):
        w = MainWindow(Settings(backend='server', canvas_width=240, canvas_height=180))
        manager = CountingManager()
        w.server.manager = manager
        w.server.manager.on_log = w.server.log.emit
        return w, manager

    def test_opening_the_window_loads_nothing(self):
        w, manager = self.a_window()
        time.sleep(0.2)
        self.assertEqual(manager.calls, [])
        self.assertIn('not loaded', w.model_status.text())

    def test_the_first_send_starts_the_model_and_then_the_turn(self):
        w, manager = self.a_window()
        w._submit('paint a harbour')
        for _ in range(200):
            if manager.calls and w.worker.busy():
                break
            time.sleep(0.02)
        self.assertEqual(len(manager.calls), 1)
        for _ in range(200):                              # the turn that asked for the model runs
            if '→ paint a harbour' in w.log.toPlainText():
                break
            time.sleep(0.02)
        self.assertIn('→ paint a harbour', w.log.toPlainText())
        self.assertIn('counting-model', w.model_status.text())
        w.worker.stop()


class TestOneAnswerIsWrittenOnce(unittest.TestCase):
    """The answer arrives in two halves — its thinking and its words — and each must be written once."""

    def test_thinking_and_the_sentence_do_not_flush_each_other(self):
        w = MainWindow(Settings(backend='mock', canvas_width=240, canvas_height=180))
        w.log.clear()
        for bit in ['the sky is ', 'a pale ochre']:
            w._on_event('delta_reasoning', {'text': bit})
        for bit in ['I will ', 'block in the sky.']:
            w._on_event('delta', {'text': bit})
        w._on_event('reasoning', {'text': 'the sky is a pale ochre'})   # the finished halves
        w._on_event('text', {'text': 'I will block in the sky.'})
        text = w.log.toPlainText()
        self.assertEqual(text.count('I will block in the sky.'), 1)
        self.assertEqual(text.count('the sky is a pale ochre'), 1)


class TestTheCanvasSettingActuallyMakesTheCanvas(unittest.TestCase):
    """The report: the canvas was set to 768×768 and the painting stayed 900×640.

    The dialog wrote the setting, the backend was restarted, and the sheet on screen — built when the
    window opened — was never rebuilt. A size, a ground and a px/mm are what a sheet is *made* of, so
    the only honest answer is a new sheet, and whether that is safe depends on what is on it.
    """

    def a_window(self, **kw):
        return MainWindow(Settings(backend='mock', canvas_width=280, canvas_height=200, **kw))

    def a_painted_window(self):
        w = self.a_window()
        toolbox.call(w.painting, 'wash', '{"region": [0, 0, 280, 120], "color": [120, 150, 190]}')
        self.assertGreater(len(w.painting.strokes), 0)
        return w

    def test_a_blank_sheet_is_replaced_at_once(self):
        w = self.a_window()
        before = w._sheet_spec()
        w.settings.canvas_width, w.settings.canvas_height = 320, 320
        w._resheet(before)
        self.assertEqual((w.painting.width, w.painting.height), (320, 320))
        self.assertIn('320×320', w.log.toPlainText())
        self.assertIn('new sheet', w.log.toPlainText())

    def test_the_agent_paints_on_the_new_sheet_not_the_old_one(self):
        w = self.a_window()
        before = w._sheet_spec()
        w.settings.canvas_width, w.settings.canvas_height = 300, 240
        w._resheet(before)
        self.assertIs(w.agent.painting, w.painting)
        self.assertEqual((w.agent.painting.width, w.agent.painting.height), (300, 240))

    def test_a_new_ground_is_a_new_sheet_too(self):
        w = self.a_window()
        before = w._sheet_spec()
        w.settings.ground = [20, 30, 40]
        w._resheet(before)
        self.assertEqual(tuple(int(v) for v in w.painting.canvas.ground_srgb), (20, 30, 40))

    def test_a_painting_with_strokes_is_not_thrown_away_by_a_setting(self):
        """Nothing is clicked (the stub box closes): the painting stays, and the log says when."""
        w = self.a_painted_window()
        strokes = len(w.painting.strokes)
        before = w._sheet_spec()
        w.settings.canvas_width, w.settings.canvas_height = 640, 480
        w._resheet(before)
        self.assertEqual((w.painting.width, w.painting.height), (280, 200))
        self.assertEqual(len(w.painting.strokes), strokes)
        text = w.log.toPlainText()
        self.assertIn('640×480', text)
        self.assertIn('next new sheet', text)

    def test_and_the_box_says_what_will_happen(self):
        w = self.a_painted_window()
        stubqt.QMessageBox.shown = []
        before = w._sheet_spec()
        w.settings.canvas_width, w.settings.canvas_height = 640, 480
        w._resheet(before)
        box = stubqt.QMessageBox.shown[-1]
        self.assertIn('640×480', box['text'])
        self.assertIn('Save project', box['text'])
        self.assertEqual(box['buttons'], ['Start a new sheet', 'Keep this painting'])

    def test_saying_yes_does_start_the_new_sheet(self):
        w = self.a_painted_window()
        stubqt.QMessageBox.answer = 'Start a new sheet'
        try:
            before = w._sheet_spec()
            w.settings.canvas_width, w.settings.canvas_height = 640, 480
            w._resheet(before)
        finally:
            stubqt.QMessageBox.answer = None
        self.assertEqual((w.painting.width, w.painting.height), (640, 480))
        self.assertEqual(len(w.painting.strokes), 0)
        self.assertIn('new sheet for the new canvas setting', w.log.toPlainText())

    def test_the_settings_dialog_path_actually_reaches_the_new_sheet(self):
        """The report, end to end: change the canvas in Settings → the canvas changes."""
        from bench.ui import settings_dialog
        w = self.a_window()
        w.settings.save = lambda *a, **kw: ''
        w._restart_backend = lambda *a, **kw: None

        class FakeDialog:
            def __init__(self, settings, parent=None):
                self.settings = settings

            def exec(self):
                return 1

            def apply_to(self, settings):
                settings.canvas_width = settings.canvas_height = 512

            def deleteLater(self):
                pass

        real = settings_dialog.SettingsDialog
        settings_dialog.SettingsDialog = FakeDialog
        try:
            w._open_settings()
        finally:
            settings_dialog.SettingsDialog = real
        self.assertEqual((w.painting.width, w.painting.height), (512, 512))
        self.assertIn('512×512', w.log.toPlainText())


class TestTheContextFieldBelievesTheModel(unittest.TestCase):
    """The report: a context larger than 9999 could not be entered, though an 8B Qwen3 takes 256k.

    The field has to hold any number a model was trained on, and -1 has to mean "the model's own
    maximum" — read from the GGUF, or 50 000 when the file does not say.
    """

    def a_dialog(self, ctx=0):
        from bench.ui.settings_dialog import SettingsDialog
        return SettingsDialog(Settings(backend='mock', ctx=ctx))

    def test_a_256k_context_can_be_typed_and_applied(self):
        from bench.llm.gguf import MAX_CONTEXT
        dlg = self.a_dialog()
        self.assertGreaterEqual(dlg.ctx_spin.maximum(), MAX_CONTEXT)
        self.assertGreater(dlg.ctx_spin.maximum(), 9999)        # the number that was refused
        self.assertLessEqual(dlg.ctx_spin.minimum(), 262144)    # the field really accepts it
        dlg.ctx_spin.setValue(262144)
        self.assertEqual(dlg.ctx_spin.value(), 262144)
        s = Settings(backend='mock')
        dlg.apply_to(s)
        self.assertEqual(s.ctx, 262144)

    def test_minus_one_is_the_models_maximum(self):
        dlg = self.a_dialog()
        self.assertEqual(dlg.ctx_spin.minimum(), -1)
        dlg.ctx_spin.setValue(-1)
        s = Settings(backend='mock')
        dlg.apply_to(s)
        self.assertEqual(s.ctx, -1)
