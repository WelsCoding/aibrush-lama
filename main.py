"""Entry point for aibrush-lama Qt6 GUI."""

import sys
from PyQt6.QtWidgets import QApplication
from app.gui import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("aibrush-lama")
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
