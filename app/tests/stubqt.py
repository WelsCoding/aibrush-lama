"""A tiny stand-in for PySide6, enough to construct the window and drive its handlers.

Qt cannot run in a headless container without the GL/X stack, but the *wiring* of the window — which
signal goes where, what happens when a prompt is submitted, how the canvas is refreshed — is plain
Python and worth testing. This stub records calls instead of drawing.
"""
from __future__ import annotations

import sys
import types


class _Signal:
    def __init__(self, *types_):
        self._slots = []

    def connect(self, fn):
        self._slots.append(fn)

    def emit(self, *a):
        for fn in list(self._slots):
            fn(*a)


class _Anything:
    """Base that accepts any constructor arguments and any attribute access."""

    def __init__(self, *a, **kw):
        self._a, self._kw = a, kw

    def __getattr__(self, name):
        # names with a leading underscore are the app's own state, never a Qt method
        if name.startswith('_'):
            raise AttributeError(name)
        value = _Recorder(name)
        object.__setattr__(self, name, value)
        return object.__getattribute__(self, name)


class _Recorder:
    """Records calls; also behaves like a signal (connect/emit) and like any nested object."""

    def __init__(self, name):
        self.name, self.calls = name, []
        self._sig = _Signal()
        self.connect, self.emit = self._sig.connect, self._sig.emit
        self.triggered, self.clicked = _Signal(), _Signal()
        self.textChanged, self.returnPressed = _Signal(), _Signal()
        self.timeout = _Signal()
        self.accepted, self.rejected = _Signal(), _Signal()
        self.currentTextChanged = _Signal()

    def __call__(self, *a, **kw):
        self.calls.append((a, kw))
        return _Recorder(self.name + '()')

    def __getattr__(self, name):
        if name.startswith('__') and name.endswith('__'):
            raise AttributeError(name)
        value = _Recorder(f'{self.name}.{name}')
        object.__setattr__(self, name, value)
        return value

    def __iter__(self):
        return iter(())

    def __bool__(self):
        return True


class Qt:
    Horizontal = Vertical = 1
    AlignCenter = AlignLeft = 0
    KeepAspectRatio = 1
    SmoothTransformation = 2
    SmoothPixmapTransform = 3
    AnchorUnderMouse = 4
    ScrollHandDrag = 5
    LeftButton = 1
    NoFrame = 0
    WaitCursor = 1


class QKeySequence:
    New = Open = Save = Undo = Quit = 'x'


class QWidget(_Anything):
    Expanding = Preferred = Minimum = 1
    Password = 1
    Format_RGB888 = 1
    Format_RGB16 = 2
    Ok = Cancel = 1
    ScrollHandDrag = 1
    AnchorUnderMouse = 1
    SmoothPixmapTransform = 1
    NoFrame = 0
    SmoothTransformation = 2
    KeepAspectRatio = 1
    Horizontal = 1

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._layout = None
        self._text = a[0] if a and isinstance(a[0], str) else ''

    def setLayout(self, l):
        self._layout = l

    def setWindowTitle(self, *a):
        pass

    def resize(self, *a):
        pass

    def setStyleSheet(self, *a):
        pass

    def setStyle(self, *a):
        pass

    def setMinimumSize(self, *a):
        pass

    def setSizePolicy(self, *a):
        pass

    def setObjectName(self, *a):
        pass

    def setFixedWidth(self, *a):
        pass

    def setContentsMargins(self, *a):
        pass

    def setSpacing(self, *a):
        pass

    def setCurrentIndex(self, *a):
        if a:
            self._index = int(a[0])          # real QComboBox remembers it; so must the stub

    def setCurrentText(self, *a):
        pass

    def setEnabled(self, on=True):
        self._enabled = bool(on)          # real Qt remembers this; a test must be able to see it

    def isEnabled(self):
        return getattr(self, '_enabled', True)

    def setToolTip(self, *a):
        pass

    def setPlaceholderText(self, *a):
        pass

    def setEchoMode(self, *a):
        pass

    def setRange(self, low, high):
        # a spin box clamps: keeping the range is what lets a test ask whether the dialog would even
        # accept the number it is supposed to accept
        self._min, self._max = low, high
        if hasattr(self, '_value') and isinstance(low, int) and isinstance(high, int):
            self._value = min(max(self._value, self._min), self._max)

    def minimum(self):
        return getattr(self, '_min', 0)

    def maximum(self):
        return getattr(self, '_max', 99)

    def setValue(self, value):
        v = value
        if isinstance(v, float):
            pass
        self._value = v

    def value(self):
        return getattr(self, '_value', 0)

    def setSuffix(self, *a):
        pass

    def setSpecialValueText(self, *a):
        pass

    def setSingleStep(self, *a):
        pass

    def setChecked(self, on=True):
        self._checked = bool(on)

    def isChecked(self):
        return getattr(self, '_checked', True)

    def setWordWrap(self, *a):
        pass

    def setFont(self, *a):
        pass

    def setOpenExternalLinks(self, *a):
        pass

    def setAcceptDrops(self, *a):
        pass

    def setScene(self, *a):
        pass

    def setDragMode(self, *a):
        pass

    def setTransformationAnchor(self, *a):
        pass

    def setRenderHint(self, *a):
        pass

    def setBackgroundBrush(self, *a):
        pass

    def setFrameShape(self, *a):
        pass

    def setText(self, *a):
        if a:
            if isinstance(self, QPlainTextEdit):
                self._plain_text = str(a[0])
            else:
                self._text = str(a[0])

    def text(self):
        return getattr(self, '_text', '')

    def setPlainText(self, *a):
        if a:
            self._plain_text = str(a[0])

    def toPlainText(self):
        return getattr(self, '_plain_text', '')

    def value(self):
        return getattr(self, '_value', 0.0)

    def setValue(self, v):
        self._value = v

    def setCurrentText(self, t):
        self._text = str(t)

    def currentText(self):
        return self._text

    def clear(self):
        pass

    def append(self, *a):
        pass

    def show(self):
        pass

    def update(self):
        pass

    @staticmethod
    def fromImage(img):
        return _Anything(img)

    def isNull(self):
        return False

    def scaled(self, *a, **kw):
        return _Anything()

    @staticmethod
    def fromarray(a=None, *args):
        return _Anything(a)

    def copy(self):
        return self

    def setShortcut(self, *a):
        pass

    def addWidget(self, *a, **kw):
        pass

    def addLayout(self, *a, **kw):
        pass

    def addAction(self, *a):
        pass

    def addMenu(self, *a):
        return _Anything()

    def addTab(self, *a):
        pass

    def addRow(self, *a):
        pass

    def addSeparator(self):
        pass

    def addItems(self, *a):
        pass

    def exec(self):
        return 0

    def exec_(self):
        return 0

    def close(self):
        pass

    def setCentralWidget(self, *a):
        pass

    def setStatusBar(self, *a):
        pass

    def statusBar(self):
        return _Anything()

    def setWindowTitle(self, *a):
        pass

    def currentIndex(self):
        return getattr(self, '_index', 0)

    def currentText(self):
        return ''

    def setSizes(self, *a):
        pass


class QTimer(_Anything):
    """Enough of a timer for the debounce: records its interval, fires on demand in tests."""

    def __init__(self, *a, **kw):
        _Anything.__init__(self, *a, **kw)
        self._interval = 0
        self._running = False
        self.timeout = _Signal()

    def setInterval(self, ms):
        self._interval = int(ms)

    def interval(self):
        return self._interval

    def setSingleShot(self, on):
        self._single = bool(on)

    def start(self, *a):
        self._running = True
        if a:
            self._interval = int(a[0])

    def stop(self):
        self._running = False

    def isActive(self):
        return self._running

    def fire(self):
        """Test hook: run what the timeout is connected to."""
        self._running = False
        list(self.timeout._slots)


class QPlainTextEdit(QWidget):
    pass


class QMessageBox(QWidget):
    """Records instead of showing: a test cannot dismiss a modal box.

    `shown` gets one entry per box; `answer` is the button label a test wants "clicked" (None — the
    dialog just closes and nothing is chosen, which is also the interesting case: a refusal).
    """

    shown: list = []
    answer: str | None = None

    AcceptRole = RejectRole = 0

    def __init__(self, *a, **kw):
        QWidget.__init__(self, *a, **kw)
        self._buttons = []
        self._clicked = None
        self._box_text = ''
        self._box_title = ''

    def setWindowTitle(self, *a):
        self._box_title = a[0] if a else ''

    def setText(self, *a):
        self._box_text = a[0] if a else ''

    def addButton(self, text, role=0):
        self._buttons.append(text)
        return text

    def exec(self):
        self._clicked = type(self).answer          # tests click nothing by default
        if self._box_text:
            type(self).shown.append({'kind': 'custom', 'title': self._box_title,
                                     'text': str(self._box_text), 'buttons': list(self._buttons)})
        return 0

    def clickedButton(self):
        return self._clicked

    @classmethod
    def _record(cls, kind, a):
        # the app calls these as (parent, title, text)
        cls.shown.append({'kind': kind, 'title': a[1] if len(a) > 2 else '',
                          'text': str(a[-1]) if a else ''})

    @classmethod
    def information(cls, *a):
        cls._record('information', a)

    @classmethod
    def warning(cls, *a):
        cls._record('warning', a)

    @classmethod
    def critical(cls, *a):
        cls._record('critical', a)


class QMainWindow(QWidget):
    def menuBar(self):
        return _Anything()

    def closeEvent(self, ev):
        pass


def _install() -> None:
    """Put the stub in sys.modules under the PySide6 names the app imports."""
    core = types.ModuleType('PySide6.QtCore')
    core.Qt, core.Signal, core.QTimer, core.QObject, core.QPoint = Qt, _Signal, QTimer, QWidget, QWidget
    core.QSize = QWidget
    gui = types.ModuleType('PySide6.QtGui')
    for name in ('QImage', 'QPainter', 'QPixmap', 'QColor', 'QFont', 'QAction', 'QKeySequence'):
        setattr(gui, name, QWidget)
    gui.QKeySequence = QKeySequence
    gui.QCursor = QWidget
    widgets = types.ModuleType('PySide6.QtWidgets')
    for name in ('QApplication', 'QCheckBox', 'QComboBox', 'QDialog', 'QDialogButtonBox', 'QDoubleSpinBox',
                 'QFileDialog', 'QFormLayout', 'QFrame', 'QGraphicsScene', 'QGraphicsView', 'QGroupBox',
                 'QHBoxLayout', 'QLabel', 'QLineEdit', 'QMainWindow', 'QMessageBox', 'QPushButton',
                 'QScrollArea', 'QSizePolicy', 'QSplitter', 'QStatusBar', 'QTabWidget', 'QTextBrowser',
                 'QVBoxLayout', 'QWidget', 'QSpinBox', 'QTextEdit', 'QTabWidget', 'QLayout', 'QGridLayout',
                 'QProgressBar', 'QToolButton', 'QPlainTextEdit', 'QLCDNumber', 'QListWidget', 'QSlider'):
        if name == 'QMainWindow':
            setattr(widgets, name, QMainWindow)
        elif name == 'QMessageBox':
            setattr(widgets, name, QMessageBox)
        elif name == 'QPlainTextEdit':
            setattr(widgets, name, QPlainTextEdit)
        else:
            setattr(widgets, name, QWidget)
    widgets.QMainWindow = QMainWindow

    class QApplication(QWidget):
        @staticmethod
        def setOverrideCursor(*a):
            pass

        @staticmethod
        def restoreOverrideCursor(*a):
            pass

    widgets.QApplication = QApplication
    pyside = types.ModuleType('PySide6')
    pyside.QtCore, pyside.QtGui, pyside.QtWidgets = core, gui, widgets
    sys.modules.update({'PySide6': pyside, 'PySide6.QtCore': core, 'PySide6.QtGui': gui,
                        'PySide6.QtWidgets': widgets})
