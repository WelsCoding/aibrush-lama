"""The painting runs in a worker thread; the window only receives events.

Qt widgets may only be touched from the GUI thread, so everything here talks to the window through
one signal carrying `(kind, payload)` dicts. The same signal shape is used by `bench.headless`, which
is why the pipeline can be tested without a display.
"""
from __future__ import annotations

import threading
from typing import Any

from PySide6.QtCore import QObject, Signal


class PaintWorker(QObject):
    """Runs one Agent turn. One instance per session; reuse it across turns."""

    event = Signal(str, dict)        # (kind, payload)
    finished = Signal(dict)          # the StepReport as a dict
    failed = Signal(str)

    def __init__(self, agent, parent=None):
        super().__init__(parent)
        self._agent = agent
        self._thread: threading.Thread | None = None
        agent.on_event = self._emit

    def _emit(self, kind: str, data: dict) -> None:
        self.event.emit(kind, data)

    @property
    def agent(self):
        return self._agent

    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start_turn(self, prompt: str = '', images: list[bytes] | None = None) -> None:
        if self.busy():
            self.steer(prompt, 'queue')
            return

        def run():
            try:
                report = self._agent.run(prompt, images or [])
                self.finished.emit({'steps': report.steps, 'seconds': report.seconds,
                                    'tools': report.tool_calls, 'text': report.text,
                                    'stopped': report.stopped})
            except Exception as e:                      # a broken model must not take the window down
                self.failed.emit(f'{type(e).__name__}: {e}')

        self._thread = threading.Thread(target=run, name='painter', daemon=True)
        self._thread.start()

    def steer(self, text: str, mode: str = 'queue') -> None:
        if text:
            self._agent.steer(text, mode)

    def stop(self) -> None:
        self._agent.stop()
