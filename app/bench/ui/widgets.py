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
    """The model's words: what it is thinking as it thinks it, what it says, tool traffic."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setOpenExternalLinks(False)
        self.setFont(QFont('monospace', 9))
        self.setStyleSheet('QTextBrowser { background:#17181b; color:#d6d8dc; border:1px solid #3a3d42; }')
        self._plain: list[str] = []
        self._reset_live()
        # what was already written to the transcript, so the two halves of one answer (its thinking
        # and its words) cannot each flush the other
        self._flushed_text = ''
        self._flushed_reasoning = ''

    # ------------------------------------------------------------------ the transcript

    def toPlainText(self) -> str:
        """Everything said so far, as text — for logs, reports and tests."""
        return '\n'.join(self._plain)

    def clear(self) -> None:
        """A new session: forget the transcript too, not only the document."""
        self._plain = []
        self._reset_live()
        self._flushed_text = self._flushed_reasoning = ''
        super().clear()

    def add(self, kind: str, text: str) -> None:
        text = (text or '').rstrip()
        if not text:
            return
        head = {'reasoning': 'thinking', 'tool': 'tool', 'error': 'error', 'note': 'note',
                'steer': 'you', 'system': 'system', 'text': 'painter'}.get(kind, kind)
        self._plain.append(f'{head}: {text}')
        if len(self._plain) > 4000:
            del self._plain[:1000]
        colours = {'text': '#e8eaee', 'reasoning': '#8f95a3', 'tool': '#7fa8d4', 'error': '#e08585',
                   'note': '#9c9f6a', 'steer': '#c9a1e0', 'system': '#7f8a7f'}
        body = _html(text)
        if kind == 'reasoning':
            self.append(f'<span style="color:{colours[kind]}"><i>{body}</i></span>')
        else:
            self.append(f'<span style="color:{colours.get(kind, "#d6d8dc")}"><b>{head}</b> · {body}</span>')
        self._to_bottom()

    # ------------------------------------------------------------------ the answer as it arrives

    def _reset_live(self) -> None:
        self._live_open = False
        self._live_cursor = None
        self._live_text = ''
        self._live_reasoning = ''
        self._live_rendered = False

    def stream(self, text: str, kind: str = 'text') -> None:
        """Grow the block that is being written, instead of appending the answer again and again.

        A local model answers over half a minute. Showing it as it comes is the difference between a
        window that works and one that looks hung — but appending the *whole* answer on every token
        (which is what this used to do) ends a turn with the same paragraph printed a hundred times.
        One block is created per answer and rewritten in place.
        """
        if not (text or ''):
            return
        if not self._live_open:
            self._live_open = True
            self.append('')
            self._live_cursor = self._cursor_at_end()
        if kind == 'reasoning':
            self._live_reasoning += text
        else:
            self._live_text += text
        self._render_live()

    def _cursor_at_end(self):
        try:
            from PySide6.QtGui import QTextCursor
            cursor = self.textCursor()
            cursor.movePosition(QTextCursor.End)
            return cursor
        except Exception:                 # the stub Qt used by the tests has no text cursor
            return None

    def _render_live(self) -> None:
        """Rewrite the streaming block: reasoning in grey italics, the answer below it."""
        parts = []
        if self._live_reasoning.strip():
            parts.append(f'<span style="color:#8f95a3"><i>thinking · {_html(self._live_reasoning)}</i></span>')
        if self._live_text.strip():
            parts.append(f'<span style="color:#e8eaee"><b>painter</b> · {_html(self._live_text)}</span>')
        html = '<br>'.join(parts)
        cursor = self._live_cursor
        try:
            from PySide6.QtGui import QTextCursor
            if cursor is None:
                raise RuntimeError('no cursor')
            cursor.movePosition(QTextCursor.StartOfBlock)
            cursor.movePosition(QTextCursor.EndOfBlock, QTextCursor.KeepAnchor)
            cursor.insertHtml(html)
            self._live_cursor = cursor
            self._live_rendered = True
        except Exception:
            self._live_rendered = False  # the answer is still kept whole below, in `end_stream`
        self._to_bottom()

    def end_stream(self, text: str = '', speak: bool = True, reasoning: str = '') -> None:
        """Close the answer: one line for the thinking, one for the words — never a wall of repeats."""
        # the streamed tokens usually add up to exactly the finished answer — do not write it twice
        if reasoning and reasoning.strip() not in self._live_reasoning:
            self._live_reasoning += reasoning
        if text and text.strip() not in self._live_text:
            self._live_text += text
        streamed_text = self._live_text.strip()
        streamed_reasoning = self._live_reasoning.strip()
        rendered = self._live_rendered
        self._reset_live()
        if streamed_reasoning and streamed_reasoning != self._flushed_reasoning:
            self._flushed_reasoning = streamed_reasoning
            self.add('reasoning', streamed_reasoning)
        if streamed_text and speak and streamed_text != self._flushed_text:
            self._flushed_text = streamed_text
            if not rendered:              # no live block (a stub, an old Qt): show it now
                self.add('text', streamed_text)
            else:
                self._plain.append('painter: ' + streamed_text)
                if len(self._plain) > 4000:
                    del self._plain[:1000]
        self._to_bottom()

    def has_live_answer(self) -> bool:
        """Is an answer being streamed right now?"""
        return bool(self._live_text.strip() or self._live_reasoning.strip())

    def _to_bottom(self) -> None:
        try:
            bar = self.verticalScrollBar()
            bar.setValue(bar.maximum())
        except Exception:
            pass


def _html(text: str) -> str:
    return (text or '').replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('\n', '<br>')

