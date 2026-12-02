"""The backend must never be started, or stopped, on the GUI thread.

A llama.cpp model load is a minute of a blocked event loop: no repaint, no click, and on some
desktops a "not responding" kill. These tests drive a fake `ServerManager` whose `start` sleeps, and
check that the window returns at once, that the answer arrives as a signal, and that a second start
supersedes the first instead of leaving two servers on one port.
"""
import os
import sys
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import stubqt                                  # noqa: E402

stubqt._install()

from bench.settings import Settings            # noqa: E402
from bench.ui.backend import BackendService    # noqa: E402
from bench.ui.window import MainWindow         # noqa: E402


class FakeManager:
    """A `ServerManager` whose start blocks for `delay` seconds, like a cold model load."""

    def __init__(self, delay=0.6, ok=True, why=''):
        self.delay, self.ok, self.why = delay, ok, why
        self.on_log = lambda line: None
        self.start_calls = []
        self.stop_calls = 0
        self.cancelled = False
        self.running = False

    def start(self, settings):
        self.cancelled = False          # the real manager clears the flag on every start
        self.start_calls.append(settings.port)
        for _ in range(int(self.delay / 0.05)):
            if self.cancelled:
                return {'ok': False, 'why': 'cancelled'}
            time.sleep(0.05)
        self.running = self.ok
        return {'ok': self.ok, 'why': self.why, 'plan': {'notes': ['-ngl all']}}

    def stop(self, timeout=8.0):
        self.stop_calls += 1
        self.running = False

    def cancel(self):
        self.cancelled = True

    def client(self, settings):
        class C:
            def model_alias(self):
                return 'test-model'
        return C()


class TestBackendService(unittest.TestCase):

    def a_service(self, manager):
        return BackendService(manager)

    def test_start_returns_at_once_and_reports_through_a_signal(self):
        mgr = FakeManager(delay=0.6)
        svc = self.a_service(mgr)
        seen = []
        svc.started.connect(seen.append)
        t0 = time.time()
        svc.start(Settings(backend='server'))
        self.assertLess(time.time() - t0, 0.2)          # did not wait for the load
        self.assertTrue(svc.busy())
        self.assertEqual(seen, [])                      # nothing to report yet
        for _ in range(100):
            if seen:
                break
            time.sleep(0.05)
        self.assertTrue(seen[0]['ok'])
        self.assertEqual(seen[0]['alias'], 'test-model')
        self.assertGreaterEqual(seen[0]['seconds'], 0.5)

    def test_a_failed_start_is_reported_not_raised(self):
        mgr = FakeManager(delay=0.05, ok=False, why='no model chosen')
        svc = self.a_service(mgr)
        seen = []
        svc.started.connect(seen.append)
        svc.start(Settings(backend='server'))
        for _ in range(60):
            if seen:
                break
            time.sleep(0.02)
        self.assertFalse(seen[0]['ok'])
        self.assertIn('no model', seen[0]['why'])

    def test_a_second_start_supersedes_the_first(self):
        mgr = FakeManager(delay=0.5)
        svc = self.a_service(mgr)
        seen = []
        svc.started.connect(seen.append)
        svc.start(Settings(backend='server', port=8912))
        time.sleep(0.05)
        svc.start(Settings(backend='server', port=8913))
        for _ in range(100):
            if seen:
                break
            time.sleep(0.05)
        time.sleep(0.2)
        self.assertEqual(len(seen), 1)                  # only the newest start speaks
        self.assertEqual(mgr.start_calls, [8912, 8913])

    def test_cancel_drops_out_of_a_long_wait(self):
        mgr = FakeManager(delay=5.0)
        svc = self.a_service(mgr)
        svc.start(Settings(backend='server'))
        time.sleep(0.1)
        t0 = time.time()
        svc.cancel()
        for _ in range(60):
            if not svc.busy():
                break
            time.sleep(0.05)
        self.assertFalse(svc.busy())
        self.assertLess(time.time() - t0, 1.0)

    def test_shutdown_stops_the_process_and_joins(self):
        mgr = FakeManager(delay=0.05)
        svc = self.a_service(mgr)
        svc.start(Settings(backend='server'))
        svc.shutdown()
        self.assertGreaterEqual(mgr.stop_calls, 1)
        self.assertFalse(svc.busy())


class TestTheWindowWithASlowBackend(unittest.TestCase):
    """The window's own paths: it must be usable before, during and after a load."""

    def a_window(self):
        w = MainWindow(Settings(backend='server'))
        w.server.manager = FakeManager(delay=1.5)       # replace the real manager with a slow fake
        w.server.manager.on_log = w.server.log.emit
        return w

    def test_the_window_keeps_running_while_the_model_loads(self):
        w = self.a_window()
        t0 = time.time()
        w._restart_backend(start=True)                  # what Settings→ Restart the backend does
        self.assertLess(time.time() - t0, 0.3)
        w._refresh_canvas(force=True)                   # the timer keeps firing; nothing blocks
        self.assertIn('starting', w.model_status.text())
        for _ in range(100):
            if 'llama-server at' in w.model_status.text():
                break
            time.sleep(0.05)
        self.assertIn('test-model', w.model_status.text())

    def test_the_message_after_a_failure_names_the_reason(self):
        w = self.a_window()
        w.server.manager = FakeManager(delay=0.05, ok=False, why='llama-server exited while loading: '
                                                                 'error loading model: bad magic')
        w.server.manager.on_log = w.server.log.emit
        w._restart_backend(start=True)
        for _ in range(80):
            if 'not running' in w.model_status.text():
                break
            time.sleep(0.05)
        self.assertIn('not running', w.model_status.text())
        self.assertIn('bad magic', stubqt.QMessageBox.shown[-1]['text'])


if __name__ == '__main__':
    unittest.main()
