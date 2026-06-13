from __future__ import annotations

import os
import sys


def _configure_cuda_visible_devices() -> None:
    override = os.environ.get("EAI_LEARNING_CUDA_VISIBLE_DEVICES")
    if override is not None:
        override = override.strip()
        if override:
            os.environ["CUDA_VISIBLE_DEVICES"] = override
        else:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"


_configure_cuda_visible_devices()

from PySide6.QtWidgets import QApplication

from eai_learning.main_window import MainWindow


def _stylesheet() -> str:
    return """
    QWidget {
        font-family: Ubuntu, Inter, Arial, sans-serif;
        font-size: 14px;
        color: #1f2933;
        background: #f6f8fb;
    }
    QMainWindow {
        background: #f6f8fb;
    }
    QPushButton {
        min-height: 34px;
        padding: 7px 14px;
        border: 1px solid #c9d3df;
        border-radius: 6px;
        background: #ffffff;
    }
    QPushButton:hover:enabled {
        border-color: #6d8bb3;
        background: #f1f6ff;
    }
    QPushButton:pressed:enabled {
        background: #e4eefc;
    }
    QPushButton:disabled {
        color: #8b98a8;
        background: #edf1f5;
    }
    QPushButton[primary="true"] {
        color: #ffffff;
        border-color: #2563eb;
        background: #2563eb;
    }
    QPushButton[primary="true"]:hover:enabled {
        background: #1d4ed8;
    }
    QComboBox, QLineEdit {
        min-height: 32px;
        padding: 4px 8px;
        border: 1px solid #c9d3df;
        border-radius: 6px;
        background: #ffffff;
    }
    QGroupBox {
        margin-top: 14px;
        border: 1px solid #d7e0ea;
        border-radius: 8px;
        background: #ffffff;
    }
    QGroupBox::title {
        subcontrol-origin: margin;
        left: 12px;
        padding: 0 4px;
    }
    QLabel[muted="true"] {
        color: #697789;
    }
    QLabel[sectionTitle="true"] {
        font-size: 20px;
        font-weight: 700;
    }
    QTextEdit {
        border: 1px solid #d7e0ea;
        border-radius: 8px;
        background: #111827;
        color: #d7e0ea;
        font-family: "Ubuntu Mono", "DejaVu Sans Mono", monospace;
        font-size: 12px;
    }
    """


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("EAI Learning")
    app.setStyleSheet(_stylesheet())

    window = MainWindow()
    window.resize(1280, 820)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
