"""Settings dialog: llama.cpp, the model, the painter, the session."""
from __future__ import annotations

import os

from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit,
                               QPushButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget)

from ..llm import gguf as gguf_mod
from ..settings import Settings


class SettingsDialog(QDialog):
    """Tabs: llama.cpp · the painter · the session. Nothing is applied until OK."""

    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle('Settings')
        self.resize(720, 520)
        tabs = QTabWidget(self)
        tabs.addTab(self._llama_tab(), 'llama.cpp')
        tabs.addTab(self._painter_tab(), 'The painter')
        tabs.addTab(self._session_tab(), 'The session')
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(tabs)
        lay.addWidget(buttons)

    # ------------------------------------------------------------------ tabs

    def _llama_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        row = QHBoxLayout()
        self.dir_edit = QLineEdit(self.settings.llama_dir)
        row.addWidget(self.dir_edit, 1)
        b = QPushButton('Browse…')
        b.clicked.connect(self._pick_dir)
        row.addWidget(b)
        form.addRow('llama.cpp build/bin:', _wrap(row))

        row = QHBoxLayout()
        self.model_edit = QLineEdit(self.settings.model)
        row.addWidget(self.model_edit, 1)
        b = QPushButton('Browse…')
        b.clicked.connect(lambda: self._pick_file(self.model_edit, 'GGUF (*.gguf)'))
        row.addWidget(b)
        form.addRow('Model (.gguf):', _wrap(row))

        row = QHBoxLayout()
        self.mmproj_edit = QLineEdit(self.settings.mmproj)
        row.addWidget(self.mmproj_edit, 1)
        b = QPushButton('Browse…')
        b.clicked.connect(lambda: self._pick_file(self.mmproj_edit, 'GGUF (*.gguf)'))
        row.addWidget(b)
        form.addRow('Vision projector (mmproj):', _wrap(row))

        self.model_facts = QLabel('—')
        self.model_facts.setWordWrap(True)
        self.model_facts.setStyleSheet('color:#8a8d93;')
        form.addRow('What the file says:', self.model_facts)
        # reading a GGUF costs a full read of its header blocks (hundreds of MB for a big model),
        # and `textChanged` fires on every keystroke: debounce, and keep the cache warm in between.
        self._facts_timer = QTimer(self)
        self._facts_timer.setSingleShot(True)
        self._facts_timer.setInterval(400)
        self._facts_timer.timeout.connect(self._describe_model)
        self.model_edit.textChanged.connect(lambda *_: self._facts_timer.start())
        self.dir_edit.textChanged.connect(lambda *_: self._facts_timer.start())

        row = QHBoxLayout()
        self.draft_edit = QLineEdit(self.settings.draft_model)
        row.addWidget(self.draft_edit, 1)
        b = QPushButton('Browse…')
        b.clicked.connect(lambda: self._pick_file(self.draft_edit, 'GGUF (*.gguf)'))
        row.addWidget(b)
        form.addRow('Draft model (speculative):', _wrap(row))

        self.backend = QComboBox()
        self.backend.addItems(['server', 'mock'])
        self.backend.setCurrentText(self.settings.backend)
        form.addRow('Backend:', self.backend)

        row = QHBoxLayout()
        self.host_edit = QLineEdit(self.settings.host)
        self.port_spin = QSpinBox()
        self.port_spin.setRange(1024, 65535)
        self.port_spin.setValue(self.settings.port)
        row.addWidget(self.host_edit, 2)
        row.addWidget(self.port_spin, 1)
        form.addRow('Host : port:', _wrap(row))

        self.api_edit = QLineEdit(self.settings.api_key)
        self.api_edit.setEchoMode(QLineEdit.Password)
        form.addRow('API key (optional):', self.api_edit)

        row = QHBoxLayout()
        self.ctx_spin = QSpinBox()
        # The context is not a small number: an 8B Qwen3 was trained on 256k, and this field is the
        # last place that should refuse to believe it. (`setRange(0, 1 << 20)` was the old shape of
        # this line; the ceiling now comes from `gguf.MAX_CONTEXT` so it lives in one place.)
        self.ctx_spin.setRange(-1, gguf_mod.MAX_CONTEXT)
        self.ctx_spin.setSingleStep(1024)              # the arrows are for thousands, not ones
        self.ctx_spin.setSpecialValueText("the model's maximum")   # shown at -1
        self.ctx_spin.setMinimumWidth(160)             # seven digits have to be legible
        self.ctx_spin.setToolTip("0 — let llama.cpp fit the context to the GPU (the default); "
                                "−1 — as much as the model was trained for (from the GGUF, or 50 000 "
                                "if the file does not say); a number — pin that many tokens.")
        self.ctx_spin.setValue(self.settings.ctx)
        row.addWidget(self.ctx_spin, 1)
        self.vram_spin = QDoubleSpinBox()
        self.vram_spin.setRange(0, 512)
        self.vram_spin.setSuffix(' GB VRAM')
        self.vram_spin.setSpecialValueText('no limit')
        self.vram_spin.setValue(self.settings.vram_gb)
        row.addWidget(self.vram_spin, 1)
        self.ram_spin = QDoubleSpinBox()
        self.ram_spin.setRange(0, 1024)
        self.ram_spin.setSuffix(' GB RAM')
        self.ram_spin.setSpecialValueText('no budget')
        self.ram_spin.setValue(self.settings.ram_gb)
        row.addWidget(self.ram_spin, 1)
        form.addRow('Context / budgets:', _wrap(row))
        hint = QLabel("Context: 0 — llama.cpp fits it to the GPU; −1 — the model's own maximum (from "
                      "the GGUF; 50 000 if it does not say); a number — pin it (256 000 for a 256k "
                      "model). More context costs KV-cache memory, and the estimate is in the command "
                      "preview below.")
        hint.setWordWrap(True)
        hint.setStyleSheet('color:#8a8d93;')
        form.addRow('', hint)

        self.parallel_spin = QSpinBox()
        self.parallel_spin.setRange(1, 16)
        self.parallel_spin.setValue(self.settings.parallel)
        form.addRow('Parallel slots:', self.parallel_spin)

        self.extra_edit = QLineEdit(' '.join(self.settings.extra_args))
        form.addRow('Extra llama-server flags:', self.extra_edit)
        self.preview = QPlainTextEdit('')
        self.preview.setReadOnly(True)
        self.preview.setMinimumHeight(90)
        self.preview.setStyleSheet('color:#7fa8d4; font-family:monospace; font-size:8pt;')
        form.addRow('The command it will run:', self.preview)
        b = QPushButton('Show the command')
        b.clicked.connect(self._preview_command)
        form.addRow('', b)
        self._describe_model()
        return w

    def _painter_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        self.temp_spin = QDoubleSpinBox()
        self.temp_spin.setRange(0.0, 2.0)
        self.temp_spin.setSingleStep(0.05)
        self.temp_spin.setValue(self.settings.temperature)
        form.addRow('Temperature:', self.temp_spin)
        self.topk_spin = QSpinBox()
        self.topk_spin.setRange(0, 200)
        self.topk_spin.setValue(self.settings.top_k)
        form.addRow('Top-k:', self.topk_spin)
        self.topp_spin = QDoubleSpinBox()
        self.topp_spin.setRange(0.0, 1.0)
        self.topp_spin.setSingleStep(0.01)
        self.topp_spin.setValue(self.settings.top_p)
        form.addRow('Top-p:', self.topp_spin)
        self.tokens_spin = QSpinBox()
        self.tokens_spin.setRange(64, 8192)
        self.tokens_spin.setValue(self.settings.max_tokens)
        form.addRow('Max tokens a step:', self.tokens_spin)
        self.steps_spin = QSpinBox()
        self.steps_spin.setRange(1, 5000)
        self.steps_spin.setValue(self.settings.max_steps)
        form.addRow('Max steps a turn:', self.steps_spin)
        self.think_check = QCheckBox('let the model think (reasoning, if the template has it)')
        self.think_check.setChecked(self.settings.thinking)
        form.addRow('', self.think_check)
        self.steer_combo = QComboBox()
        self.steer_combo.addItems(['queue the message', 'cut in immediately'])
        self.steer_combo.setCurrentIndex(0 if self.settings.steer_mode == 'queue' else 1)
        form.addRow('A prompt while painting:', self.steer_combo)

        self.tool_combo = QComboBox()
        self.tool_combo.addItems(['auto (native calls, then a written catalogue)',
                                  'native tool calls only', 'written catalogue only'])
        self.tool_combo.setCurrentIndex({'auto': 0, 'native': 1, 'prompt': 2}.get(
            getattr(self.settings, 'tool_mode', 'auto'), 0))
        self.tool_combo.setToolTip('How the model is told about the tools. If it talks instead of '
                                   'painting, "written catalogue" asks it for one JSON call per answer '
                                   'in the prompt itself — works with templates that never emit calls.')
        form.addRow('Tools are offered as:', self.tool_combo)

        self.cache_check = QCheckBox('reuse the prompt cache between steps (llama.cpp cache_prompt)')
        self.cache_check.setChecked(getattr(self.settings, 'cache_prompt', True))
        self.cache_check.setToolTip('Cheap and worth it — but with an external --spec-draft-model some '
                                    'builds stall after a few tokens. Turn it off to test that.')
        form.addRow('', self.cache_check)
        note = QLabel('The steer box at the bottom can interrupt a running generation: the model is '
                      'stopped and your sentence becomes the last thing it reads.')
        note.setWordWrap(True)
        note.setStyleSheet('color:#8a8d93;')
        form.addRow('', note)
        return w

    def _session_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        row = QHBoxLayout()
        self.w_spin = QSpinBox(); self.w_spin.setRange(200, 4000); self.w_spin.setValue(self.settings.canvas_width)
        self.h_spin = QSpinBox(); self.h_spin.setRange(200, 4000); self.h_spin.setValue(self.settings.canvas_height)
        row.addWidget(self.w_spin); row.addWidget(QLabel('×')); row.addWidget(self.h_spin)
        form.addRow('Canvas, px:', _wrap(row))
        self.px_spin = QDoubleSpinBox()
        self.px_spin.setRange(2.0, 24.0)
        self.px_spin.setValue(self.settings.px_on_mm)
        self.px_spin.setToolTip('How many pixels are one millimetre of the sheet: the scale a brush '
                                'width is measured against. Bigger canvas or fewer px/mm means a '
                                'brush covers a larger part of the picture.')
        form.addRow('px per mm:', self.px_spin)
        self.ground_edit = QLineEdit(', '.join(str(v) for v in self.settings.ground))
        self.ground_edit.setToolTip('The colour of the bare sheet, as r, g, b (0–255). Everything '
                                    'that has not been painted yet is this colour — the priming a '
                                    'painter would tone a canvas with before starting.')
        form.addRow('Ground (r, g, b):', self.ground_edit)
        hint = QLabel('The sheet is made when a session starts, so its size, its ground and px/mm '
                      'cannot be changed under a painting: changing them here offers you a new sheet '
                      '(a blank one is replaced at once, one with paint on it asks first). The ground '
                      'is the priming colour of the bare sheet — the tone that shows through a dry '
                      'brush, and what the model sees as "unpainted".')
        hint.setWordWrap(True)
        hint.setStyleSheet('color:#8a8d93;')
        form.addRow('', hint)
        row = QHBoxLayout()
        self.project_edit = QLineEdit(self.settings.project_dir)
        row.addWidget(self.project_edit, 1)
        b = QPushButton('Browse…')
        b.clicked.connect(self._pick_dir_project)
        row.addWidget(b)
        form.addRow('Project folder:', _wrap(row))
        row = QHBoxLayout()
        self.ref_edit = QLineEdit(self.settings.reference)
        row.addWidget(self.ref_edit, 1)
        b = QPushButton('Browse…')
        b.clicked.connect(lambda: self._pick_file(self.ref_edit, 'Images (*.png *.jpg *.jpeg *.webp *.bmp)'))
        row.addWidget(b)
        form.addRow('Reference image:', _wrap(row))
        self.note_edit = QLineEdit(self.settings.reference_note)
        form.addRow('Note about the reference:', self.note_edit)
        return w

    # ------------------------------------------------------------------ helpers

    def _pick_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, 'The llama.cpp build/bin directory', self.dir_edit.text())
        if path:
            self.dir_edit.setText(path)

    def _pick_dir_project(self) -> None:
        path = QFileDialog.getExistingDirectory(self, 'Project folder', self.project_edit.text())
        if path:
            self.project_edit.setText(path)

    def _pick_file(self, edit: QLineEdit, pattern: str) -> None:
        path, _ = QFileDialog.getOpenFileName(self, 'Choose a file', os.path.dirname(edit.text() or ''), pattern)
        if path:
            edit.setText(path)

    def _facts(self, path: str):
        """The GGUF's facts, read once per file. `read_gguf` re-reads the whole metadata block; doing
        that in a `textChanged` slot is what made the dialog feel dead while a path was pasted in."""
        if not hasattr(self, '_facts_cache'):
            self._facts_cache: dict[str, object] = {}
        if path not in self._facts_cache:
            self._facts_cache[path] = gguf_mod.read_gguf(path)
        return self._facts_cache[path]

    def _describe_model(self) -> None:
        path = self.model_edit.text().strip()
        if not path or not os.path.exists(path):
            self.model_facts.setText('no model chosen')
            return
        try:
            facts = self._facts(path)
        except Exception as e:
            self.model_facts.setText(f'cannot read {os.path.basename(path)}: {e}')
            return
        d = facts.as_dict()
        bins = gguf_mod.find_binaries(self.dir_edit.text().strip())
        self.model_facts.setText(
            f'{d["arch"] or "?"} · {d["name"] or "?"} · {d["layers"]} layers · {d["file_type"]} · '
            f'{d["size_gb"]} GB · ctx {d["ctx_train"] or "?"} · '
            f'experts {d["experts"] or "none"} · vision {"yes" if d["vision"] else "mmproj needed"} · '
            f'binaries: {", ".join(k for k, v in bins.items() if v) or "none found"}')

    def _preview_command(self) -> None:
        path = self.model_edit.text().strip()
        if not path or not os.path.exists(path):
            self.preview.setPlainText('choose a model first')
            return
        QApplication.setOverrideCursor(QCursor(Qt.WaitCursor))
        try:
            facts = self._facts(path)
            plan = gguf_mod.plan_launch(facts, self.dir_edit.text().strip(),
                                        self.mmproj_edit.text().strip() or None,
                                        budget_vram_gb=self.vram_spin.value(),
                                        budget_ram_gb=self.ram_spin.value(),
                                        host=self.host_edit.text(), port=self.port_spin.value(),
                                        parallel=self.parallel_spin.value(), api_key=self.api_edit.text(),
                                        draft_model=self.draft_edit.text().strip() or None,
                                        ctx=self.ctx_spin.value() or None,
                                        extra=self.extra_edit.text().split())
        except Exception as e:
            self.preview.setPlainText(f'cannot plan the command: {e}')
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.preview.setPlainText(' '.join(plan['argv']) + '\n\n· ' + '\n· '.join(plan['notes']))

    def apply_to(self, settings: Settings) -> None:
        settings.llama_dir = self.dir_edit.text().strip()
        settings.model = self.model_edit.text().strip()
        settings.mmproj = self.mmproj_edit.text().strip()
        settings.draft_model = self.draft_edit.text().strip()
        settings.backend = self.backend.currentText()
        settings.host = self.host_edit.text().strip() or '127.0.0.1'
        settings.port = self.port_spin.value()
        settings.api_key = self.api_edit.text()
        settings.ctx = self.ctx_spin.value()
        settings.vram_gb = self.vram_spin.value()
        settings.ram_gb = self.ram_spin.value()
        settings.parallel = self.parallel_spin.value()
        settings.extra_args = self.extra_edit.text().split()
        settings.temperature = self.temp_spin.value()
        settings.top_k = self.topk_spin.value()
        settings.top_p = self.topp_spin.value()
        settings.max_tokens = self.tokens_spin.value()
        settings.max_steps = self.steps_spin.value()
        settings.thinking = self.think_check.isChecked()
        settings.steer_mode = 'queue' if self.steer_combo.currentIndex() == 0 else 'cut'
        settings.tool_mode = ('auto', 'native', 'prompt')[self.tool_combo.currentIndex()]
        settings.cache_prompt = self.cache_check.isChecked()
        settings.canvas_width = self.w_spin.value()
        settings.canvas_height = self.h_spin.value()
        settings.px_on_mm = self.px_spin.value()
        try:
            settings.ground = [int(v) for v in self.ground_edit.text().replace(';', ',').split(',')][:3]
        except ValueError:
            pass
        settings.project_dir = self.project_edit.text().strip()
        settings.reference = self.ref_edit.text().strip()
        settings.reference_note = self.note_edit.text()


def _wrap(layout) -> QWidget:
    w = QWidget()
    layout.setContentsMargins(0, 0, 0, 0)
    w.setLayout(layout)
    return w
