"""Modern Qt6 GUI for aibrush-lama."""

import json
import os
from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction, QDragEnterEvent, QDropEvent, QImage, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .agent_worker import PaintingAgentWorker, pil_to_qimage
from .gguf_inspector import inspect_gguf
from .llama_backend import LlamaConfig, LlamaServerManager
from .painting_tools import PaintingStudio


class ReferenceDropLabel(QLabel):
    """QLabel supporting drag & drop for reference images."""

    def __init__(self, on_file_dropped, parent=None):
        super().__init__(parent)
        self.on_file_dropped = on_file_dropped
        self.setAcceptDrops(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setText("Reference image\n(drag & drop here)")
        self.setStyleSheet(
            "border: 2px dashed #666; border-radius: 6px; background: #1e1e1e; color: #aaa;"
        )
        self.setMinimumSize(260, 300)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if path and os.path.isfile(path):
                self.on_file_dropped(path)


class SettingsDialog(QDialog):
    """Settings dialog for llama.cpp path, GGUF, mmproj, and draft model."""

    def __init__(self, config: LlamaConfig, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings — llama.cpp & Model")
        self.resize(620, 400)
        self.config = config

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.bin_edit = QLineEdit(config.llama_bin_dir)
        bin_btn = QPushButton("Browse...")
        bin_btn.clicked.connect(self._browse_bin)
        form.addRow("llama.cpp bin/ dir:", self._row(self.bin_edit, bin_btn))

        self.model_edit = QLineEdit(config.model_path)
        model_btn = QPushButton("Browse...")
        model_btn.clicked.connect(lambda: self._browse_file(self.model_edit, "GGUF (*.gguf)"))
        form.addRow("Model (.gguf):", self._row(self.model_edit, model_btn))

        self.mmproj_edit = QLineEdit(config.mmproj_path)
        mmproj_btn = QPushButton("Browse...")
        mmproj_btn.clicked.connect(lambda: self._browse_file(self.mmproj_edit, "GGUF (*.gguf)"))
        form.addRow("mmproj (.gguf):", self._row(self.mmproj_edit, mmproj_btn))

        self.draft_edit = QLineEdit(config.draft_model_path)
        draft_btn = QPushButton("Browse...")
        draft_btn.clicked.connect(lambda: self._browse_file(self.draft_edit, "GGUF (*.gguf)"))
        form.addRow("Draft model (optional):", self._row(self.draft_edit, draft_btn))

        self.ctx_spin = QSpinBox()
        self.ctx_spin.setRange(1024, 131072)
        self.ctx_spin.setValue(config.ctx_size)
        form.addRow("Context size:", self.ctx_spin)

        self.auto_tune_chk = QCheckBox("Auto-tune from GGUF metadata (MoE, offloading)")
        self.auto_tune_chk.setChecked(config.auto_tune_gguf)
        form.addRow("", self.auto_tune_chk)

        self.extra_edit = QLineEdit(config.extra_args)
        form.addRow("Extra llama-server args:", self.extra_edit)

        layout.addLayout(form)

        inspect_btn = QPushButton("Inspect GGUF Metadata")
        inspect_btn.clicked.connect(self._inspect_gguf)
        layout.addWidget(inspect_btn)

        self.info_box = QTextEdit()
        self.info_box.setReadOnly(True)
        self.info_box.setMaximumHeight(110)
        layout.addWidget(self.info_box)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _row(self, edit: QLineEdit, btn: QPushButton) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(edit)
        h.addWidget(btn)
        return w

    def _browse_bin(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select llama.cpp bin/ directory")
        if d:
            self.bin_edit.setText(d)

    def _browse_file(self, target: QLineEdit, filt: str) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Select File", "", filt)
        if f:
            target.setText(f)

    def _inspect_gguf(self) -> None:
        path = self.model_edit.text().strip()
        if not path:
            self.info_box.setPlainText("Please select a model .gguf file first.")
            return
        try:
            info = inspect_gguf(path)
            flags = info.recommend_llama_flags(
                has_draft_model=bool(self.draft_edit.text().strip()),
                requested_ctx=self.ctx_spin.value(),
            )
            self.info_box.setPlainText(
                info.summary() + "\nRecommended flags: " + " ".join(flags)
            )
        except Exception as exc:
            self.info_box.setPlainText(f"Error inspecting GGUF: {exc}")

    def apply_to_config(self) -> LlamaConfig:
        self.config.llama_bin_dir = self.bin_edit.text().strip()
        self.config.model_path = self.model_edit.text().strip()
        self.config.mmproj_path = self.mmproj_edit.text().strip()
        self.config.draft_model_path = self.draft_edit.text().strip()
        self.config.ctx_size = self.ctx_spin.value()
        self.config.auto_tune_gguf = self.auto_tune_chk.isChecked()
        self.config.extra_args = self.extra_edit.text().strip()
        return self.config


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("aibrush-lama — Local LLM Oil Painting Studio")
        self.resize(1360, 820)

        self.config = LlamaConfig()
        self.server = LlamaServerManager(self.config)
        self.studio = PaintingStudio(800, 600)
        self.worker: Optional[PaintingAgentWorker] = None

        self._build_menu()
        self._build_ui()
        self._refresh_canvas_preview()

    def _build_menu(self) -> None:
        menubar = self.menuBar()

        file_menu = menubar.addMenu("File")
        new_act = QAction("New Project", self)
        new_act.triggered.connect(self._new_project)
        file_menu.addAction(new_act)

        open_act = QAction("Open Project...", self)
        open_act.triggered.connect(self._open_project)
        file_menu.addAction(open_act)

        save_proj_act = QAction("Save Project...", self)
        save_proj_act.triggered.connect(self._save_project)
        file_menu.addAction(save_proj_act)

        save_png_act = QAction("Save Canvas as PNG...", self)
        save_png_act.triggered.connect(self._save_canvas_png)
        file_menu.addAction(save_png_act)

        file_menu.addSeparator()
        exit_act = QAction("Exit", self)
        exit_act.triggered.connect(self.close)
        file_menu.addAction(exit_act)

        edit_menu = menubar.addMenu("Edit")
        clear_canvas_act = QAction("Clear Canvas", self)
        clear_canvas_act.triggered.connect(self._clear_canvas)
        edit_menu.addAction(clear_canvas_act)

        clear_log_act = QAction("Clear Verbal Log", self)
        clear_log_act.triggered.connect(lambda: self.log_view.clear())
        edit_menu.addAction(clear_log_act)

        settings_act = QAction("Settings", self)
        settings_act.triggered.connect(self._open_settings)
        menubar.addAction(settings_act)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: Reference image + Import button
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        self.ref_label = ReferenceDropLabel(self._load_reference_image)
        left_layout.addWidget(self.ref_label, stretch=1)
        import_btn = QPushButton("Import reference")
        import_btn.clicked.connect(self._import_reference_dialog)
        left_layout.addWidget(import_btn)
        splitter.addWidget(left_panel)

        # Center: LLM painting canvas + Save canvas button
        center_panel = QWidget()
        center_layout = QVBoxLayout(center_panel)
        self.canvas_label = QLabel("LLM painting canvas")
        self.canvas_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.canvas_label.setStyleSheet(
            "border: 1px solid #444; background: #141414;"
        )
        self.canvas_label.setMinimumSize(400, 300)
        center_layout.addWidget(self.canvas_label, stretch=1)
        save_canvas_btn = QPushButton("Save canvas image")
        save_canvas_btn.clicked.connect(self._save_canvas_png)
        center_layout.addWidget(save_canvas_btn)
        splitter.addWidget(center_panel)

        # Right: Verbal outputs from the LLM
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.addWidget(QLabel("Verbal outputs from the LLM"))
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMinimumWidth(280)
        right_layout.addWidget(self.log_view, stretch=1)
        splitter.addWidget(right_panel)

        splitter.setSizes([340, 620, 380])
        root.addWidget(splitter, stretch=1)

        # Bottom: Send prompt + controls
        bottom = QHBoxLayout()
        self.prompt_input = QLineEdit()
        self.prompt_input.setPlaceholderText(
            "Send prompt to the LLM (e.g. 'Paint a misty mountain sunrise' or 'add more clouds to the sky')..."
        )
        self.prompt_input.returnPressed.connect(self._send_prompt)
        bottom.addWidget(self.prompt_input, stretch=1)

        send_btn = QPushButton("Send prompt")
        send_btn.clicked.connect(self._send_prompt)
        bottom.addWidget(send_btn)

        self.pause_btn = QPushButton("Pause")
        self.pause_btn.setCheckable(True)
        self.pause_btn.toggled.connect(self._toggle_pause)
        bottom.addWidget(self.pause_btn)

        stop_btn = QPushButton("Stop")
        stop_btn.clicked.connect(self._stop_agent)
        bottom.addWidget(stop_btn)

        self.status_label = QLabel("Idle")
        bottom.addWidget(self.status_label)

        root.addLayout(bottom)

    def _import_reference_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Reference Image", "", "Images (*.png *.jpg *.jpeg *.webp *.bmp)"
        )
        if path:
            self._load_reference_image(path)

    def _load_reference_image(self, path: str) -> None:
        self.studio.set_reference_image(path)
        pix = QPixmap(path)
        if not pix.isNull():
            scaled = pix.scaled(
                self.ref_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.ref_label.setPixmap(scaled)
        self._append_log(f"[Reference loaded]: {path}")

    def _refresh_canvas_preview(self) -> None:
        qimg = pil_to_qimage(self.studio.get_canvas_pil())
        self._on_canvas_updated(qimg)

    def _on_canvas_updated(self, qimg: QImage) -> None:
        pix = QPixmap.fromImage(qimg)
        scaled = pix.scaled(
            self.canvas_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.canvas_label.setPixmap(scaled)

    def _append_log(self, text: str) -> None:
        self.log_view.append(text)

    def _open_settings(self) -> None:
        dlg = SettingsDialog(self.config, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.config = dlg.apply_to_config()
            self.server.config = self.config
            self._append_log("[Settings updated]")

    def _ensure_agent_running(self) -> bool:
        if not self.server.is_running():
            if not self.config.llama_bin_dir or not self.config.model_path:
                QMessageBox.warning(
                    self,
                    "Settings Required",
                    "Please configure llama.cpp bin/ directory and Model .gguf in Settings first.",
                )
                return False
            try:
                self._append_log("[Starting llama-server...]")
                self.server.start(log_callback=self._append_log)
            except Exception as exc:
                QMessageBox.critical(self, "llama-server Error", str(exc))
                return False

        if self.worker is None or not self.worker.isRunning():
            self.worker = PaintingAgentWorker(self.server, self.studio)
            self.worker.verbal_output.connect(self._append_log)
            self.worker.canvas_updated.connect(self._on_canvas_updated)
            self.worker.status_changed.connect(self.status_label.setText)
            self.worker.error_occurred.connect(
                lambda e: QMessageBox.critical(self, "Agent Error", e)
            )
            self.worker.start()
        return True

    def _send_prompt(self) -> None:
        text = self.prompt_input.text().strip()
        if not text:
            return
        self.prompt_input.clear()
        if self._ensure_agent_running() and self.worker is not None:
            self.worker.enqueue_prompt(text)

    def _toggle_pause(self, checked: bool) -> None:
        if self.worker is not None:
            self.worker.set_paused(checked)
        self.pause_btn.setText("Resume" if checked else "Pause")

    def _stop_agent(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.request_stop()
            self.worker.wait(3000)

    def _clear_canvas(self) -> None:
        self.studio.reset()
        self._refresh_canvas_preview()
        self._append_log("[Canvas cleared]")

    def _new_project(self) -> None:
        self._stop_agent()
        self.studio.reset()
        self.studio.set_reference_image(None)
        self.ref_label.setPixmap(QPixmap())
        self.ref_label.setText("Reference image\n(drag & drop here)")
        self.log_view.clear()
        self._refresh_canvas_preview()

    def _save_canvas_png(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Canvas as PNG", "painting.png", "PNG (*.png)"
        )
        if path:
            self.studio.save_canvas_png(path)
            self._append_log(f"[Saved PNG]: {path}")

    def _save_project(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Project", "project.aibrush.json", "aibrush Project (*.aibrush.json *.json)"
        )
        if not path:
            return
        data = {
            "width": self.studio.width,
            "height": self.studio.height,
            "background": self.studio.background,
            "reference_image_path": self.studio.reference_image_path,
            "action_history": self.studio.action_history,
            "messages": self.worker.messages if self.worker else [],
            "config": {
                "llama_bin_dir": self.config.llama_bin_dir,
                "model_path": self.config.model_path,
                "mmproj_path": self.config.mmproj_path,
                "draft_model_path": self.config.draft_model_path,
                "ctx_size": self.config.ctx_size,
            },
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        self._append_log(f"[Project saved]: {path}")

    def _open_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Project", "", "aibrush Project (*.aibrush.json *.json)"
        )
        if not path:
            return
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self._stop_agent()
        self.studio.reset(data.get("width", 800), data.get("height", 600))
        ref = data.get("reference_image_path")
        if ref and os.path.isfile(ref):
            self._load_reference_image(ref)

        for act in data.get("action_history", []):
            self.studio.execute_tool(act["tool"], act["args"])

        self._refresh_canvas_preview()
        self._append_log(f"[Project loaded]: {path} ({len(self.studio.action_history)} actions replayed)")

    def closeEvent(self, event) -> None:
        self._stop_agent()
        self.server.stop()
        super().closeEvent(event)
