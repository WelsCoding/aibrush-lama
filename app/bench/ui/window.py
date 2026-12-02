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
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
                               QMessageBox, QPushButton, QScrollArea, QSizePolicy, QSplitter, QStatusBar,
                               QVBoxLayout, QWidget)

from .. import config
from ..agent import Agent
from ..llm.mock import MockModel
from ..llm.server_manager import ServerManager
from ..painting import Painting
from ..settings import Settings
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
        self.server = ServerManager(on_log=self._on_server_log)
        self._log_lines: list[str] = []
        self._log_text: list[str] = []

        self.setWindowTitle('PaintBench — aibrush')
        self.resize(1600, 1000)
        self.setStyleSheet(STYLE)
        self._build_menus()
        self._build_ui()
        self.setStatusBar(QStatusBar())
        self._new_session()

        self._tick = QTimer(self)
        self._tick.timeout.connect(self._refresh_canvas)
        self._tick.start(400)
        self._start_backend()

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
        a.triggered.connect(self._restart_backend)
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
        self.agent = Agent(self.painting, self.server.client(self.settings) if mock is None else None,
                           max_steps=self.settings.max_steps, temperature=self.settings.temperature,
                           max_tokens=self.settings.max_tokens, thinking=self.settings.thinking,
                           mock=mock)
        self.worker = PaintWorker(self.agent, self)
        self.worker.event.connect(self._on_event)
        self.worker.finished.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)

    # ------------------------------------------------------------------ backend

    def _start_backend(self) -> None:
        if self.settings.backend == 'mock':
            self.model_status.setText('backend: mock (scripted painter — no llama.cpp)')
            return
        self.model_status.setText('backend: starting llama-server…')
        report = self.server.start(self.settings)
        if report.get('ok'):
            alias = self.server.client(self.settings).model_alias()
            self.model_status.setText(f'backend: llama-server at {self.settings.base_url} · {alias or "model"}')
            self.log.add('system', 'llama.cpp is up — the painter may start')
        else:
            self.model_status.setText('backend: not running')
            self.log.add('error', report.get('why', 'the backend did not start'))
            QMessageBox.warning(self, 'llama.cpp', (report.get('why') or 'the backend did not start') +
                                '\n\nSettings → Model & llama.cpp…')

    def _restart_backend(self) -> None:
        self.server.stop()
        self._start_backend()

    def _on_server_log(self, line: str) -> None:
        self._log_lines.append(line)
        if any(k in line.lower() for k in ('error', 'failed', 'cannot')):
            self.log.add('note', line[:400])

    def _show_server_log(self) -> None:
        QMessageBox.information(self, 'llama-server', '\n'.join(self._log_lines[-80:]) or 'nothing yet')

    # ------------------------------------------------------------------ events from the worker

    def _on_event(self, kind: str, data: dict) -> None:
        if kind in ('text', 'reasoning', 'steer', 'system'):
            self.log.add(kind, data.get('text', ''))
        elif kind == 'delta':
            pass                      # streamed live into the log by `_on_stream` below
        elif kind == 'tool':
            name, answer = data.get('name', ''), data.get('answer', {})
            self.log.add('tool', f'{name} → {json.dumps(answer, ensure_ascii=False)[:300]}')
        elif kind == 'paint':
            self._refresh_canvas(force=True)
        elif kind == 'image':
            pass
        elif kind == 'turn_end':
            self.log.add('note', f'turn ended: {data.get("steps")} steps, {data.get("seconds")} s, '
                                 f'{data.get("strokes")} strokes')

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
        if self.painting is None:
            return
        try:
            self.canvas_view.set_picture(self.painting.picture())
        except Exception as e:                     # never let a redraw kill the window
            self.canvas_status.setText(f'render: {e}')
            return
        n = len(self.painting.strokes)
        self.canvas_status.setText(f'{self.painting.width}×{self.painting.height} px · {n} strokes · '
                                   f'layers: {", ".join(self.painting.canvas.layers) or "—"}')
        if not self.canvas_status.text():
            self.statusBar().showMessage(f'{n} strokes · {", ".join(self.painting.canvas.layers) or "—"}')

    def _on_canvas_click(self, x: float, y: float) -> None:
        self.canvas_status.setText(f'({x:.0f}, {y:.0f}) px')

    # ------------------------------------------------------------------ prompt / steering

    def _submit(self, text: str) -> None:
        text = (text or '').strip()
        if self.worker is None:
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
            self.agent.system_note('A reference image is attached now: you may `look_reference` and ask '
                                   '`describe_reference` / `sample_reference`. Do not copy it — paint what it shows.')

    def _save_png(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, 'Save the canvas', str(Path.home() / 'canvas.png'),
                                              'PNG (*.png)')
        if path:
            self.painting.picture_png(path)
            self.log.add('note', f'saved {path}')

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
        from .settings_dialog import SettingsDialog
        dlg = SettingsDialog(self.settings, self)
        if dlg.exec():
            dlg.apply_to(self.settings)
            self.settings.save()
            self.log.add('system', 'settings saved')
            self._restart_backend()

    # ------------------------------------------------------------------ close

    def closeEvent(self, ev):
        if self.worker is not None:
            self.worker.stop()
        self.server.stop()
        super().closeEvent(ev)


def _head(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName('head')
    return lab
