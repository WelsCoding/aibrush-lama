"""Widgets the window is built from: the canvas view, the reference view, the log pane."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QPoint, Signal
from PySide6.QtGui import QImage, QPainter, QPixmap, QColor, QFont
from PySide6.QtWidgets import (QFrame, QGraphicsScene, QGraphicsView, QLabel, QSizePolicy, QTextBrowser,
                               QVBoxLayout, QWidget)

IMAGE_SUFFIXES = ('.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff')


def qimage(array: np.ndarray) -> QImage:
    """numpy sRGB uint8 (H, W, 3) → QImage that owns its bytes."""
    a = np.ascontiguousarray(array)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    h, w, _ = a.shape
    return QImage(a.data, w, h, 3 * w, QImage.Format_RGB888).copy()


def qpixmap(array: np.ndarray) -> QPixmap:
    return QPixmap.fromImage(qimage(array))


class Placeholder(QWidget):
    """A framed drop target that shows a picture, scaled to fit, with an honest label when empty."""

    dropped = Signal(str)

    def __init__(self, caption: str, accept_drops: bool = False, parent=None):
        super().__init__(parent)
        self.caption = caption
        self.accept_drops = accept_drops
        self.setAcceptDrops(accept_drops)
        self._pix: QPixmap | None = None
        self.setMinimumSize(240, 180)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setObjectName('place')

    # ------------------------------------------------------------------ pictures

    def set_picture(self, array_or_path) -> None:
        if isinstance(array_or_path, np.ndarray):
            self._pix = qpixmap(array_or_path)
        else:
            self._pix = QPixmap(str(array_or_path))
        self.update()

    def clear_picture(self) -> None:
        self._pix = None
        self.update()

    # ------------------------------------------------------------------ paint

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = self.rect().adjusted(1, 1, -1, -1)
        p.fillRect(r, QColor('#1b1c1f'))
        if self._pix is not None and not self._pix.isNull():
            scaled = self._pix.scaled(r.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            x = r.x() + (r.width() - scaled.width()) // 2
            y = r.y() + (r.height() - scaled.height()) // 2
            p.drawPixmap(x, y, scaled)
        else:
            p.setPen(QColor('#8a8d93'))
            f = QFont(self.font())
            f.setPointSize(12)
            p.setFont(f)
            p.drawText(r, Qt.AlignCenter, self.caption)
        p.setPen(QColor('#3a3d42'))
        p.drawRect(r)

    # ------------------------------------------------------------------ drops

    def dragEnterEvent(self, ev):
        if self.accept_drops and ev.mimeData().hasUrls():
            for u in ev.mimeData().urls():
                if u.toLocalFile().lower().endswith(IMAGE_SUFFIXES):
                    ev.acceptProposedAction()
                    return
        ev.ignore()

    def dropEvent(self, ev):
        for u in ev.mimeData().urls():
            path = u.toLocalFile()
            if path.lower().endswith(IMAGE_SUFFIXES):
                self.dropped.emit(path)
                ev.acceptProposedAction()
                return
        ev.ignore()


class CanvasView(QGraphicsView):
    """The painting, zoomable: wheel zooms, drag pans, `fit` puts the whole sheet in the view."""

    clicked = Signal(float, float)      # px of the canvas, for the cursor readout

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._item = None
        self._pix: QPixmap | None = None
        self._fit = True
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setRenderHint(QPainter.SmoothPixmapTransform, True)
        self.setBackgroundBrush(QColor('#141517'))
        self.setFrameShape(QFrame.NoFrame)

    def set_picture(self, array: np.ndarray) -> None:
        """Show this picture. The pixmap is swapped into the existing item — never re-added — because
        a refresh runs while the model paints: a redraw must not fight the user's pan and zoom."""
        self._pix = qpixmap(array)
        if self._item is None:
            self._item = self._scene.addPixmap(self._pix)
            self._scene.setSceneRect(self._item.boundingRect())
        else:
            self._item.setPixmap(self._pix)
        if self._fit:
            self.fit()

    @property
    def picture(self):
        """The pixmap being shown, for the window to hand off to a save dialog."""
        return self._pix

    def fit(self) -> None:
        self._fit = True
        if self._item is not None:
            self.fitInView(self._item, Qt.KeepAspectRatio)

    def showEvent(self, ev):
        # a view that has never been laid out reports a 0×0 viewport; fitting then leaves the sheet
        # at whatever scale `fitInView` clamps to. Fit again the first time the view has a size.
        super().showEvent(ev)
        if self._fit:
            self.fit()

    def zoom(self, factor: float) -> None:
        self._fit = False
        self.scale(factor, factor)

    def wheelEvent(self, ev):
        self.zoom(1.15 if ev.angleDelta().y() > 0 else 1 / 1.15)

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton and self._item is not None:
            sp = self.mapToScene(ev.position().toPoint())
            self.clicked.emit(sp.x(), sp.y())
        super().mousePressEvent(ev)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if self._fit:
            self.fit()


class LogPane(QTextBrowser):
    """The model's words: its plan, its reasoning, what it says between strokes, and tool traffic."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setOpenExternalLinks(False)
        self.setFont(QFont('monospace', 9))
        self.setStyleSheet('QTextBrowser { background:#17181b; color:#d6d8dc; border:1px solid #3a3d42; }')
        self._reasoning_open = False

    def toPlainText(self) -> str:
        """Everything said so far, as text — for logs, reports and tests."""
        return '\n'.join(getattr(self, '_plain', []))

    def stream(self, text: str) -> None:
        """Accumulate one streamed answer; show it as it arrives, one block per answer.

        A local model starts answering within a second and keeps going: showing that as it comes is
        the difference between a window that is working and one that looks hung for half a minute.
        The block replaces itself on every token instead of being appended to, so the log does not
        grow a line per token.
        """
        clean = (text or '').replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        if not getattr(self, '_streaming', False):
            self.append('')
            self._streaming = True
            self._stream_text = ''
            self._stream_mark = len(self._plain)
        self._stream_text = getattr(self, '_stream_text', '') + clean
        self.append(f'<span style="color:#e8eaee"><b>painter</b> · {self._stream_text}</span>')
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())

    def end_stream(self, text: str = '', speak: bool = True) -> None:
        """Close the streamed answer and keep it as one plain line in the log.

        `speak=False` for an answer that was nothing but a tool call written as JSON: the call itself
        is already shown by its result, and echoing it in the painter's pane buries what it said.
        """
        streamed = getattr(self, '_stream_text', '')
        self._streaming = False
        self._stream_text = ''
        if streamed.strip() and speak:
            self._plain.append('painter: ' + streamed)
            if len(self._plain) > 4000:
                del self._plain[:1000]
        if (text or '').strip() and (text or '').strip() != streamed.strip():
            self.add('text', text)

    def add(self, kind: str, text: str) -> None:
        text = (text or '').rstrip()
        if not text:
            return
        plain = getattr(self, '_plain', None)
        if plain is None:
            plain = self._plain = []
        head0 = {'reasoning': 'thinking', 'tool': 'tool', 'error': 'error', 'note': 'note',
                 'steer': 'you', 'system': 'system'}.get(kind, 'painter')
        plain.append(f'{head0}: {text}')
        if len(plain) > 4000:
            del plain[:1000]
        colours = {'text': '#e8eaee', 'reasoning': '#8f95a3', 'tool': '#7fa8d4', 'error': '#e08585',
                   'note': '#9c9f6a', 'steer': '#c9a1e0', 'system': '#7f8a7f'}
        head = {'reasoning': 'thinking', 'tool': 'tool', 'error': 'error', 'note': 'note',
                'steer': 'you', 'system': 'system', 'text': 'painter'}.get(kind, kind)
        body = text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('\n', '<br>')
        if kind == 'reasoning':
            self.append(f'<span style="color:{colours[kind]}"><i>{body}</i></span>')
        else:
            self.append(f'<span style="color:{colours.get(kind, "#d6d8dc")}"><b>{head}</b> · {body}</span>')
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())
