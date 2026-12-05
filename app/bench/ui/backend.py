"""Start and stop llama-server off the GUI thread.

`ServerManager.start()` waits for `/health`, and a 7 GB model takes a minute to load: run on the GUI
thread that is a window which does not repaint, does not answer clicks and gets killed by the desktop
after a few seconds of it. So the start happens in a thread and reports back through a signal, which
Qt queues to the GUI thread where it is safe to touch widgets.

One thread at a time, and a generation counter: a second Settings change while the first is still
loading must not leave two servers fighting for one port.
"""
from __future__ import annotations

import threading
import time

from PySide6.QtCore import QObject, Signal


class BackendService(QObject):
    """Owns the `ServerManager`; every call the window makes returns immediately."""

    started = Signal(dict)          # {'ok': bool, 'why': str, 'alias': str, 'seconds': float}
    stopped = Signal()
    log = Signal(str)

    def __init__(self, manager, parent=None):
        super().__init__(parent)
        self.manager = manager
        self.manager.on_log = self.log.emit        # the manager's pump thread emits; Qt queues it
        self._thread: threading.Thread | None = None
        self._generation = 0

    # ------------------------------------------------------------------ state

    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def running(self) -> bool:
        return self.manager.running

    # ------------------------------------------------------------------ start / stop

    def start(self, settings) -> None:
        """(Re)start the server for these settings. Returns at once; `started` says how it went.

        A start already in flight is told to give up (`cancel`); the new `manager.start()` clears that
        flag again and, for a server left from an earlier session, stops it inside the worker thread.
        """
        self._generation += 1
        generation = self._generation
        self.manager.cancel()

        def run():
            t0 = time.time()
            try:
                report = self.manager.start(settings)
            except Exception as e:                     # a bad GGUF, a permission error, no binary
                report = {'ok': False, 'why': f'{type(e).__name__}: {e}'}
            if generation != self._generation:         # superseded by newer settings: say nothing
                return
            alias = ''
            if report.get('ok'):
                try:
                    alias = self.manager.client(settings).model_alias()
                except Exception:
                    alias = ''
            report['alias'] = alias
            report['seconds'] = round(time.time() - t0, 1)
            self.started.emit(report)

        self._thread = threading.Thread(target=run, name='llama-start', daemon=True)
        self._thread.start()

    def cancel(self) -> None:
        """Give up on a start that is still waiting for /health (closing the window, new settings)."""
        self._generation += 1
        self.manager.cancel()

    def stop(self, on_thread: bool = True) -> None:
        """Stop the process. From the window this runs on a thread too — SIGTERM plus a wait is seconds.

        The manager's epoch is read *here*, before the thread starts: a restart fires `stop()` and
        `start()` back to back, and the late stop must not kill the server the restart brought up.
        """
        self._generation += 1                 # whatever was loading is no longer wanted
        self.manager.cancel()                 # …and drop out of the /health wait
        epoch = getattr(self.manager, 'epoch', None)

        def kill():
            if epoch is None:                 # a manager that does not keep epochs (a fake, a test)
                self.manager.stop()
            else:
                self.manager.stop(epoch=epoch)
            self.stopped.emit()

        if not on_thread:
            kill()
            return
        self._thread = threading.Thread(target=kill, name='llama-stop', daemon=True)
        self._thread.start()

    def shutdown(self, timeout: float = 8.0) -> None:
        """Last call on window close: do not leave an orphan holding the port."""
        self._generation += 1
        self.manager.cancel()
        self.manager.stop()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        # a start that was still inside `Popen` when we asked it to stop has spawned a child after
        # that stop returned: `ServerManager` takes it down itself, and this is the second look
        self.manager.stop()
