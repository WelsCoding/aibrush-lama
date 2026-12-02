"""The main window: reference on the left, canvas on the right, the painter's words beside it,
and a prompt box at the bottom that can steer a working model.

Layout follows the sketch in `GUI.png`: a menu bar (File / Edit / Settings), three panes, and a
full-width prompt box. The canvas refreshes while the model paints — the sheet is small enough
(< 1600 px) that a frame costs ~70 ms, so the window is honest about progress rather than showing a
spinner.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QFileDialog, QFrame, QHBoxLayout, QLabel,
                               QLineEdit, QMainWindow, QMessageBox, QPushButton, QScrollArea, QSizePolicy,
                               QSplitter, QStatusBar, QVBoxLayout, QWidget)

from .. import config
from ..agent import Agent
from ..llm.mock import MockModel
from ..llm.server_manager import ServerManager
from ..painting import Painting
from ..settings import Settings
from .backend import BackendService
from .widgets import CanvasView, LogPane, Placeholder
from .worker import PaintWorker

STYLE = """
QMainWindow, QWidget { background:#111214; color:#d6d8dc; }
QLabel#head { color:#9aa0a8; font-size:10pt; letter-spacing:1px; padding:2px 0; }
QPushButton { background:#24262b; border:1px solid #3a3d42; padding:6px 10px; border-radius:3px; }
QPushButton:hover { background:#2d3036; }
QPushButton:disabled { color:#5d6167; }
QPushButton#go { background:#3c5a7d; border-color:#4f7aa8; font-weight:bold; }
QPushButton#go:hover { background:#466a94; }
QLineEdit { background:#1b1c1f; border:1px solid #3a3d42; padding:7px; border-radius:3px; }
QComboBox { background:#24262b; border:1px solid #3a3d42; padding:4px 8px; border-radius:3px; }
QTextBrowser { border:1px solid #3a3d42; }
QMenuBar { background:#17181b; }
QMenuBar::item:selected { background:#2d3036; }
QStatusBar { background:#17181b; color:#8a8d93; }
QSplitter::handle { background:#2a2c31; }
"""


class MainWindow(QMainWindow):
    """File / Edit / Settings + reference | canvas | words + prompt box."""

    def __init__(self, settings: Settings | None = None):
        super().__init__()
        self.settings = settings or Settings.load()
        self.painting: Painting | None = None
        self.agent: Agent | None = None
        self.worker: PaintWorker | None = None
        self.server = BackendService(ServerManager())
        self.server.log.connect(self._on_server_log)
        self.server.started.connect(self._on_backend_started)
        self._log_lines: list[str] = []
        self._drawn_revision = -1          # the sheet revision last handed to the view
        self._backend_ok = None            # False once a start failed: do not paint against a stranger
        self._backend_state = 'idle'       # idle | starting | up | failed
        self._pending_turn = ''            # a turn waiting for the model to finish loading

        self.setWindowTitle('PaintBench — aibrush')
        self.resize(1600, 1000)
        self.setStyleSheet(STYLE)
        self._build_menus()
        self._build_ui()
        self.setStatusBar(QStatusBar())
        self._new_session()

        # File → Quit, the window manager and a SIGTERM all end the app: whichever way it goes, the
        # server we started goes with it
        app = getattr(QApplication, 'instance', lambda: None)()
        if app is not None and hasattr(app, 'aboutToQuit'):
            app.aboutToQuit.connect(self.server.shutdown)

        self._tick = QTimer(self)
        self._tick.timeout.connect(self._refresh_canvas)
        self._tick.start(400)
        # The model is *not* loaded here. A 70 GB GGUF is a minute of GPU memory and a fan at full
        # speed, and opening the window to look at a painting is not a request for that: llama-server
        # starts on the first Send (Settings → Restart the backend starts it by hand).
        if self.settings.backend == 'mock':
            self.model_status.setText('backend: mock (scripted painter — no llama.cpp)')
        else:
            self.model_status.setText('backend: not loaded — Send starts llama-server')

    # ------------------------------------------------------------------ ui

    def _build_menus(self) -> None:
        m = self.menuBar()
        file_menu = m.addMenu('&File')
        for text, slot, key in (('New session', self._new_session, QKeySequence.New),
                                ('Open project…', self._open_project, QKeySequence.Open),
                                ('Save project…', self._save_project, QKeySequence.Save),
                                ('Save canvas PNG…', self._save_png, 'Ctrl+Shift+S')):
            a = QAction(text, self)
            a.triggered.connect(slot)
            if key:
                a.setShortcut(key)
            file_menu.addAction(a)
        file_menu.addSeparator()
        quit_ = QAction('Quit', self)
        quit_.setShortcut(QKeySequence.Quit)
        quit_.triggered.connect(self.close)
        file_menu.addAction(quit_)

        edit_menu = m.addMenu('&Edit')
        for text, slot, key in (('Undo last stroke', self._undo, QKeySequence.Undo),
                                ('Dry all layers', self._dry, 'Ctrl+D'),
                                ('Clear the log', lambda: self.log.clear(), '')):
            a = QAction(text, self)
            a.triggered.connect(slot)
            if key:
                a.setShortcut(key)
            edit_menu.addAction(a)

        set_menu = m.addMenu('&Settings')
        a = QAction('Model & llama.cpp…', self)
        a.triggered.connect(self._open_settings)
        set_menu.addAction(a)
        a = QAction('Restart the backend', self)
        # `triggered` hands us a `checked` bool: bind it explicitly or the menu click reads as "do not
        # start", which is the one thing this action must do
        a.triggered.connect(lambda: self._restart_backend(start=True))
        set_menu.addAction(a)
        set_menu.addSeparator()
        a = QAction('Show the server log', self)
        a.triggered.connect(self._show_server_log)
        set_menu.addAction(a)

        run_menu = m.addMenu('&Run')
        a = QAction('Start painting', self)
        a.setShortcut('Ctrl+Return')
        a.triggered.connect(lambda: self._submit(self.prompt.text()))
        run_menu.addAction(a)
        a = QAction('Stop', self)
        a.setShortcut('Ctrl+.')
        a.triggered.connect(self._stop)
        run_menu.addAction(a)

    def _build_ui(self) -> None:
        central = QWidget(self)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 6, 10, 10)
        root.setSpacing(8)

        split = QSplitter(Qt.Horizontal, central)
        # --- left: reference
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(_head('REFERENCE IMAGE'))
        self.reference_view = Placeholder('Drop a reference image here\n(or File… / the button below)', True)
        self.reference_view.dropped.connect(self._load_reference)
        lv.addWidget(self.reference_view, 1)
        row = QHBoxLayout()
        b = QPushButton('Import reference')
        b.clicked.connect(self._pick_reference)
        row.addWidget(b)
        self.ref_status = QLabel('no reference')
        self.ref_status.setStyleSheet('color:#7e848d;')
        row.addWidget(self.ref_status, 1)
        lv.addLayout(row)

        # --- middle: canvas
        mid = QWidget()
        mv = QVBoxLayout(mid)
        mv.setContentsMargins(0, 0, 0, 0)
        mv.addWidget(_head('CANVAS'))
        self.canvas_view = CanvasView()
        self.canvas_view.clicked.connect(self._on_canvas_click)
        mv.addWidget(self.canvas_view, 1)
        row2 = QHBoxLayout()
        b = QPushButton('Save canvas image')
        b.clicked.connect(self._save_png)
        row2.addWidget(b)
        for text, slot in (('Fit', lambda: self.canvas_view.fit()), ('−', lambda: self.canvas_view.zoom(1 / 1.3)),
                           ('+', lambda: self.canvas_view.zoom(1.3))):
            bb = QPushButton(text)
            bb.setFixedWidth(46)
            bb.clicked.connect(slot)
            row2.addWidget(bb)
        self.canvas_status = QLabel('')
        self.canvas_status.setStyleSheet('color:#7e848d;')
        row2.addWidget(self.canvas_status, 1)
        mv.addLayout(row2)

        # --- right: words
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(_head('THE PAINTER'))
        self.log = LogPane()
        rv.addWidget(self.log, 1)
        self.model_status = QLabel('backend: —')
        self.model_status.setStyleSheet('color:#7e848d;')
        rv.addWidget(self.model_status)

        for w_, stretch in ((left, 4), (mid, 7), (right, 3)):
            split.addWidget(w_)
        split.setSizes([380, 760, 340])
        root.addWidget(split, 1)

        # --- bottom: the prompt
        bar = QFrame()
        bar.setStyleSheet('QFrame { background:#17181b; border:1px solid #3a3d42; border-radius:4px; }')
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(10, 8, 10, 8)
        self.prompt = QLineEdit()
        self.prompt.setPlaceholderText('Send prompt — while the model paints this steers it, '
                                       'e.g. "but add more clouds to the sky"   (Enter sends)')
        self.prompt.returnPressed.connect(lambda: self._submit(self.prompt.text()))
        bl.addWidget(self.prompt, 1)
        self.mode = QComboBox()
        self.mode.addItems(['queue for the next step', 'cut in now'])
        self.mode.setToolTip('queue: the model reads it at its next step. cut in: generation is '
                             'stopped and the instruction is the last thing the model sees.')
        self.mode.setCurrentIndex(0 if self.settings.steer_mode == 'queue' else 1)
        bl.addWidget(self.mode)
        self.send = QPushButton('Send')
        self.send.setObjectName('go')
        self.send.clicked.connect(lambda: self._submit(self.prompt.text()))
        bl.addWidget(self.send)
        self.stop_btn = QPushButton('Stop')
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop)
        bl.addWidget(self.stop_btn)
        root.addWidget(bar)
        self.setCentralWidget(central)

    # ------------------------------------------------------------------ session

    def _sheet_spec(self) -> tuple:
        """What the sheet is made of — size, ground, px/mm.

        A canvas is not a property of a painting that can be changed under it: these three decide the
        buffer, its priming and the physical width of a brush. Changing them means a *new* sheet.
        """
        s = self.settings
        return (int(s.canvas_width), int(s.canvas_height), tuple(int(v) for v in s.ground),
                float(s.px_on_mm))

    def _new_session(self) -> None:
        s = self.settings
        self.painting = Painting(s.canvas_width, s.canvas_height, ground=tuple(s.ground),
                                 px_on_mm=s.px_on_mm, project_dir=s.project_dir or None)
        self._wire_agent()
        self.log.clear()
        self.log.add('system', f'a new sheet, {self.painting.width}×{self.painting.height} px, '
                               f'ground {tuple(s.ground)}')
        self._refresh_canvas(force=True)
        if s.reference and os.path.exists(s.reference):
            self._load_reference(s.reference)

    def _wire_agent(self) -> None:
        mock = MockModel(self.painting.width, self.painting.height) if self.settings.backend == 'mock' else None
        self.agent = Agent(self.painting, self.server.manager.client(self.settings) if mock is None else None,
                           max_steps=self.settings.max_steps, temperature=self.settings.temperature,
                           max_tokens=self.settings.max_tokens, thinking=self.settings.thinking,
                           tool_mode=getattr(self.settings, 'tool_mode', 'auto'), mock=mock)
        self.worker = PaintWorker(self.agent, self)
        self.worker.event.connect(self._on_event)
        self.worker.finished.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)

    # ------------------------------------------------------------------ backend

    def _start_backend(self) -> None:
        """Never blocks: the load happens on a thread and reports back through `started`."""
        if self.settings.backend == 'mock':
            self._backend_state = 'up'
            self.model_status.setText('backend: mock (scripted painter — no llama.cpp)')
            return
        self._backend_state = 'starting'
        self._http_error_explained = False          # each start earns its own diagnosis
        self.model_status.setText('backend: starting llama-server… (loading the model takes a while)')
        self.log.add('system', 'starting llama-server — the model load is the slow part; the window stays usable')
        self.server.start(self.settings)

    def _on_backend_started(self, report: dict) -> None:
        self._backend_ok = bool(report.get('ok'))
        self._backend_state = 'up' if report.get('ok') else 'failed'
        self.send.setEnabled(self._backend_ok)
        if report.get('ok'):
            alias = report.get('alias') or 'model'
            self.model_status.setText(f'backend: llama-server at {self.settings.base_url} · {alias} · '
                                      f'{report.get("seconds", 0)} s')
            self.log.add('system', f'llama.cpp is up in {report.get("seconds", 0)} s — the painter may start')
            for note in (report.get('plan') or {}).get('notes', []):
                self.log.add('note', '  · ' + note)
            if self._pending_turn:
                text, self._pending_turn = self._pending_turn, ''
                self._submit(text)             # the turn that asked for the model
            return
        self.model_status.setText('backend: not running')
        why = report.get('why') or 'the backend did not start'
        self.log.add('error', why)
        for line in (report.get('log') or [])[-8:]:
            self.log.add('note', '  llama-server: ' + line[:300])
        free = report.get('free_port')
        hint = f'\n\nSettings → Model & llama.cpp…\n(Server log: Settings → Show the server log)'
        box = QMessageBox(self)
        box.setWindowTitle('llama.cpp')
        box.setText(why + hint)
        use_free = False
        if free:
            b = box.addButton(f'Use port {free}', QMessageBox.AcceptRole)
            box.addButton('Close', QMessageBox.RejectRole)
            box.exec()
            use_free = box.clickedButton() is b
            box.deleteLater()
        else:
            QMessageBox.warning(self, 'llama.cpp', why + hint)
        if use_free and free:
            self.settings.port = int(free)
            try:
                self.settings.save()
            except OSError:
                pass
            self.log.add('system', f'port changed to {free}')
            self._restart_backend(start=True)

    def _restart_backend(self, start: bool | None = None) -> None:
        """After Settings: point the painter at a new backend, then (re)start it — off the GUI thread.

        `start=None` keeps the lazy rule — a backend that was never loaded stays unloaded until the
        next Send; Settings → Restart the backend asks for it explicitly.
        """
        was_up = self._backend_state in ('up', 'starting')
        self.server.stop()
        self._backend_state = 'idle'
        self._wire_agent()                    # a new backend means a new client — and a new server URL
        if start is None:
            start = was_up
        if start:
            self._start_backend()
        elif self.settings.backend != 'mock':
            self.model_status.setText('backend: not loaded — Send starts llama-server')

    SERVER_KEYWORDS = ('error', 'failed', 'cannot', 'loading model', 'listening', 'model loaded',
                       'server is listening', 'exiting', 'tool', 'jinja', 'template', 'slot')

    def _on_server_log(self, line: str) -> None:
        self._log_lines.append(line)
        if len(self._log_lines) > 4000:
            del self._log_lines[:1000]
        # the load is the only progress there is; mirror the interesting lines into the painter pane
        low = line.lower()
        noisy = 'exiting due to http server error' in low      # explained once, below
        if not noisy and any(k in low for k in self.SERVER_KEYWORDS):
            self.log.add('note', line[:400])
        if not noisy or not _from_llama(line):
            return
        # `exiting due to HTTP server error` only means a failed bind/model load when *llama.cpp*
        # prints it. This pane is also fed the app's own lines — the launch notes, the argv — and one
        # of those notes used to mention this very phrase, so every single start announced a port
        # conflict that did not exist, on whatever port the user had chosen. Only the server's own
        # output (its `0.00.052.152 E srv …` shape) may raise it.
        if not getattr(self, '_http_error_explained', False):
            self._http_error_explained = True
            self.log.add('error', 'llama-server could not start its HTTP server: the port is '
                                  'already taken by another process, or the model did not load. '
                                  'If the answers still arrive, they are coming from whatever '
                                  'else is listening on that port — not from this app\'s server. '
                                  'Settings → Restart the backend shows the port it uses; '
                                  '`./start.sh --doctor` names the process holding it.')

    def _show_server_log(self) -> None:
        """The last 200 lines of llama-server, selectable and copyable."""
        from PySide6.QtWidgets import QPlainTextEdit
        dlg = QDialog(self)
        dlg.setWindowTitle('llama-server — the log')
        dlg.resize(900, 600)
        box = QPlainTextEdit(dlg)
        box.setReadOnly(True)
        box.setPlainText('\n'.join(self._log_lines[-200:]) or 'nothing yet — the backend has not been started')
        box.setStyleSheet('font-family:monospace; font-size:9pt;')
        copy = QPushButton('Copy all', dlg)
        copy.clicked.connect(lambda: QApplication.clipboard().setText(box.toPlainText()))
        lay = QVBoxLayout(dlg)
        lay.addWidget(box, 1)
        lay.addWidget(copy)
        dlg.exec()
        dlg.deleteLater()

    # ------------------------------------------------------------------ events from the worker

    def _on_event(self, kind: str, data: dict) -> None:
        if kind == 'delta':
            self.log.stream(data.get('text', ''))                  # token by token, in place
            return
        if kind == 'delta_reasoning':
            # a thinking model narrates its way to the answer; watching that is the difference
            # between "it is working" and "it is stuck"
            self.log.stream(data.get('text', ''), kind='reasoning')
            return
        if kind in ('text', 'reasoning', 'steer', 'system'):
            if kind == 'text':
                self.log.end_stream(data.get('text', ''),
                                    speak=not _is_a_bare_call(data.get('text', '')))
            elif kind == 'reasoning':
                self.log.end_stream(reasoning=data.get('text', ''))
            else:
                self.log.add(kind, data.get('text', ''))
        elif kind in ('nudge', 'error'):
            # `nudge` is the app telling the model off, `error` is the app telling *you* something —
            # and it used to be dropped on the floor here, which is how a turn could end with no
            # word about why (no room in the context, calls cut off, nothing painted).
            self.log.add('note' if kind == 'nudge' else 'error', data.get('text', ''))
        elif kind == 'tool':
            name, answer = data.get('name', ''), data.get('answer', {})
            self.log.add('tool', f'{name} → {json.dumps(answer, ensure_ascii=False)[:300]}')
        elif kind == 'paint':
            self._refresh_canvas(force=True)
        elif kind == 'image':
            pass
        elif kind == 'turn_end':
            reason = data.get('reason') or ''
            self.log.add('note', f'turn ended: {data.get("steps")} steps, {data.get("seconds")} s, '
                                 f'{data.get("strokes")} strokes'
                                 + (f' — {_WHY.get(reason, reason)}' if reason else ''))
            self._turn_finished(data)

    def _turn_finished(self, data: dict) -> None:
        """After a turn: enable the box again, and never leave a silent `0 strokes` in the log."""
        self.send.setEnabled(True)
        self.stop_btn.setEnabled(False)
        if (data.get('reason') == 'stopped') and data.get('strokes') == 0:
            self.log.add('note', 'stopped before anything was painted')
        if data.get('reason') == 'finished' and not data.get('strokes'):
            # the model called tools and signed off, but the sheet is as blank as it started: every
            # call it made came back with `ok: false`, and the answers above say why
            self.log.add('note', 'the turn ended with nothing on the canvas — the tool calls it made '
                                 'were refused; the lines above say why')
        if data.get('reason') == 'no tools' and not data.get('strokes'):
            self.log.add('note', 'that is not a problem with this painting: the model never called a '
                                 'tool. Settings → The painter → "Tools are offered as: written '
                                 'catalogue" asks for one JSON call per answer in the prompt, which '
                                 'works with templates that do not emit calls at all.')
        if data.get('reason') == 'no tools' and data.get('strokes'):
            # it was painting and then stopped calling tools — the sheet is not finished, and the
            # turn is not lost: the conversation is kept, so a "continue" picks it up where it was
            self.log.add('note', f'the model stopped calling tools with {data.get("strokes")} strokes '
                                 f'on the canvas — it is not finished, nothing is lost: press '
                                 f'Continue (or send a prompt) and it goes on from here.')

    def _on_finished(self, report: dict) -> None:
        self.send.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self._refresh_canvas(force=True)

    def _on_failed(self, text: str) -> None:
        self.log.add('error', text)
        self.send.setEnabled(True)
        self.stop_btn.setEnabled(False)

    # ------------------------------------------------------------------ canvas

    def _refresh_canvas(self, force: bool = False) -> None:
        """Redraw the sheet if it changed since the last draw.

        This runs on a timer while the model paints, so it is on the GUI thread doing real work: a
        900×640 render is ~70 ms, and redrawing it four times a second for a canvas nobody touched
        is how the window gets called `frozen`. Every change to a `Painting` bumps its revision.
        """
        if self.painting is None:
            return
        if not force and self.painting.revision == self._drawn_revision:
            return
        try:
            self.canvas_view.set_picture(self.painting.picture())
        except Exception as e:                     # never let a redraw kill the window
            self.canvas_status.setText(f'render: {e}')
            return
        self._drawn_revision = self.painting.revision
        n = len(self.painting.strokes)
        layers = ', '.join(self.painting.canvas.layers) or '—'
        self.canvas_status.setText(f'{self.painting.width}×{self.painting.height} px · {n} strokes · '
                                   f'layers: {layers}')
        self.statusBar().showMessage(f'{n} strokes · layers: {layers}')

    def _on_canvas_click(self, x: float, y: float) -> None:
        self.canvas_status.setText(f'({x:.0f}, {y:.0f}) px')

    # ------------------------------------------------------------------ prompt / steering

    def _submit(self, text: str) -> None:
        text = (text or '').strip()
        if self.worker is None:
            return
        if self.settings.backend != 'mock' and self._backend_state in ('idle', 'starting'):
            # lazy start: the first Send is the request to load the model, and the turn waits for it
            if self._backend_state == 'idle':
                self._pending_turn = text or 'Paint the sheet.'
                self.log.add('system', 'loading the model now — the turn starts as soon as llama.cpp is up')
                self._start_backend()
            else:
                self.log.add('note', 'the model is still loading — this prompt starts the turn when it is up')
                self._pending_turn = text or self._pending_turn or 'Paint the sheet.'
            self.prompt.clear()
            return
        if (self.settings.backend != 'mock' and not getattr(self, '_backend_ok', False)
                and not self.worker.busy()):
            self.log.add('error', 'there is no llama-server of our own to paint with — see the error above. '
                                  'Starting now would answer from whatever else is on that port.')
            return
        if self.worker.busy():
            mode = 'cut' if self.mode.currentIndex() == 1 else 'queue'
            if not text:
                return
            self.worker.steer(text, mode)
            self.log.add('steer', text + (f'   [{mode}]' if mode == 'cut' else ''))
            self.prompt.clear()
            return
        if not text:
            text = 'Paint the sheet.'
        self.log.add('system', '→ ' + text)
        self.prompt.clear()
        self.send.setEnabled(False)
        self.stop_btn.setEnabled(True)
        images = []
        self.worker.start_turn(text, images)

    def _stop(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.log.add('system', 'stopping…')

    # ------------------------------------------------------------------ actions

    def _undo(self) -> None:
        got = self.painting.undo(1)
        self.log.add('note', f'undo: {got}')
        self._refresh_canvas(force=True)

    def _dry(self) -> None:
        self.painting.dry()
        self.log.add('note', 'dried everything')

    def _pick_reference(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, 'Reference image', str(Path.home()),
                                              'Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)')
        if path:
            self._load_reference(path)

    def _load_reference(self, path: str) -> None:
        try:
            info = self.painting.set_reference(path, self.painting.reference_note)
        except Exception as e:
            self.log.add('error', f'reference: {e}')
            return
        self.reference_view.set_picture(self.painting.reference)
        self.ref_status.setText(f'{Path(path).name} · {info["size"][0]}×{info["size"][1]}')
        self.settings.reference = path
        self.log.add('system', 'the reference is attached. The painter may look at it; it may not trace it.')
        if self.agent is not None:
            self.agent.new_reference()      # the picture itself goes with the next turn, not only a note
            self.agent.system_note('A reference image is attached now: its picture comes with the next '
                                   'message, and you may `look_reference` / `describe_reference` / '
                                   '`sample_reference` at any time. Do not copy it — paint what it shows.')

    def _save_png(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, 'Save the canvas', str(Path.home() / 'canvas.png'),
                                              'PNG (*.png)')
        if path:
            self._save_canvas_png(path)

    def _save_canvas_png(self, path: str) -> str | None:
        """Write the sheet itself — at its real size and full quality, not the zoomed pixmap on screen."""
        if not path.lower().endswith('.png'):
            path += '.png'
        try:
            self.painting.picture_png(path)
        except Exception as e:
            QMessageBox.warning(self, 'Save canvas', f'cannot write {path}:\n{e}')
            return None
        self.log.add('note', f'saved {path}')
        return path

    def _save_project(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, 'Save the project into…', str(Path.home()))
        if folder:
            path = self.painting.save_project(os.path.join(folder, f'painting-{int(time.time())}'))
            self.settings.project_dir = path
            self.settings.save()
            self.log.add('note', f'project saved: {path}')

    def _open_project(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, 'Open a project…', str(Path.home()))
        if not folder:
            return
        try:
            self.painting = Painting.open_project(folder)
        except Exception as e:
            QMessageBox.warning(self, 'Open project', f'cannot open {folder}:\n{e}')
            return
        self._wire_agent()
        self._refresh_canvas(force=True)
        if self.painting.reference is not None:
            self.reference_view.set_picture(self.painting.reference)
        self.log.add('system', f'opened {folder}: {len(self.painting.strokes)} strokes, '
                               f'layers {", ".join(self.painting.canvas.layers)}')

    def _open_settings(self) -> None:
        """Apply, write to disk, then restart the backend — in that order, and never while a turn runs.

        The dialog is discarded with `deleteLater`: it is a C++ object parented to the window, and
        letting it die inside the slot that its own `accept()` is running has crashed Qt before.
        """
        from .settings_dialog import SettingsDialog
        if self.worker is not None and self.worker.busy():
            QMessageBox.information(self, 'Settings', 'the painter is working — stop it (Ctrl+.) or wait '
                                                     'for the turn to end, then change the settings')
            return
        before = self._sheet_spec()          # size, ground and px/mm are fixed when a sheet is made
        dlg = SettingsDialog(self.settings, self)
        try:
            if not dlg.exec():
                return
            dlg.apply_to(self.settings)
        finally:
            dlg.deleteLater()
        try:
            self.settings.save()
        except Exception as e:               # a read-only repo must not cost the user the session
            self.log.add('error', f'cannot write {config.CONFIG_PATH}: {e}')
        else:
            self.log.add('system', f'settings saved to {config.CONFIG_PATH}')
        if self._sheet_spec() != before:
            self._resheet(before)
        self._restart_backend()

    def _resheet(self, before: tuple) -> None:
        """The canvas settings changed: this painting is already made, so a new sheet is the only way.

        The report: the canvas was set to 768×768 and the painting stayed 900×640. The dialog wrote
        the setting, the backend was restarted, and the sheet on screen — built when the window
        opened — was never rebuilt, so nothing appeared to happen. A blank sheet is simply replaced.
        One with paint on it asks first: a painting is not thrown away on a settings change, and if it
        is kept, the log says when the new size will apply.
        """
        w, h, ground, _px = self._sheet_spec()
        was = f'{before[0]}×{before[1]}, ground {before[2]}'
        now = f'{w}×{h}, ground {ground}'
        strokes = len(self.painting.strokes)
        if not strokes:                      # nothing to lose: a blank sheet is simply replaced
            self._new_session()
            self.log.add('note', f'the canvas setting changed ({was} → {now}) — a new sheet, because '
                                 f'the size and the ground of a sheet cannot be changed under it')
            return
        plural = 's' if strokes != 1 else ''
        box = QMessageBox(self)
        box.setWindowTitle('A different sheet')
        box.setText(f'The canvas setting changed ({was} → {now}), but this sheet already has '
                    f'{strokes} stroke{plural} on it.\n\n'
                    f'The size and ground of a sheet are fixed when it is made, so the new setting '
                    f'needs a new sheet. The painting on screen is not kept unless you save it first '
                    f'(File → Save project).')
        make = box.addButton('Start a new sheet', QMessageBox.AcceptRole)
        box.addButton('Keep this painting', QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() == make:      # the same button object in Qt; the label in a stub
            self._new_session()
            self.log.add('system', f'a new sheet for the new canvas setting: {now}')
        else:
            self.log.add('note', f'the new canvas setting ({now}) applies to the next new sheet '
                                 f'(Ctrl+N) — this painting stays {was}')

    # ------------------------------------------------------------------ close

    def closeEvent(self, ev):
        """Stop the painter politely and take down llama-server; never leave an orphan on the port."""
        self._tick.stop()
        if self.worker is not None:
            self.worker.stop()
            thread = getattr(self.worker, '_thread', None)
            if thread is not None:
                thread.join(timeout=5.0)       # the engine is not thread-safe: let the stroke finish
        ev.accept()                            # a child `llama-server` must not be able to veto this
        self.server.shutdown()
        super().closeEvent(ev)


# llama.cpp logs `0.00.052.152 E srv   server_run_i: …` — a timestamp, a level letter, a module.
# Everything else in that pane is the app talking about itself.
_LLAMA_LINE = re.compile(r'^\s*\d+(?:\.\d+){3}\s+[IWED]\s')


def _from_llama(line: str) -> bool:
    """Did llama-server print this line, or is it the app's own note about the launch?"""
    return bool(_LLAMA_LINE.match(line or ''))


def _is_a_bare_call(text: str) -> bool:
    """An answer that is only a tool call, written as JSON — no prose to show."""
    t = (text or '').strip()
    return t.startswith('{') and '"name"' in t and len(t) < 1200


_WHY = {'finished': 'the painting is saved and signed off',
        'no tools': 'the model kept answering without calling a tool',
        'budget': 'the step budget ran out (Settings → Max steps a turn)',
        'stopped': 'stopped by you',
        'paused': 'the model kept saying what it would paint and then not calling the tool — '
                  'press Continue to go on from here',
        'no room': 'the conversation outgrew the model\'s context — raise it in Settings '
                   '(llama.cpp -c, e.g. 16384) or start a new session; the canvas is kept'}


def _head(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName('head')
    return lab
