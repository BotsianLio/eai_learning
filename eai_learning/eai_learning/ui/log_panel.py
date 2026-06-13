from __future__ import annotations

from PySide6.QtCore import QDateTime, Slot
from PySide6.QtWidgets import QPushButton, QTextEdit, QVBoxLayout, QWidget


class LogPanel(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.text = QTextEdit()
        self.text.setReadOnly(True)
        self.text.setMinimumHeight(180)

        self.clear_button = QPushButton("Clear")
        self.clear_button.clicked.connect(self.text.clear)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.text)
        layout.addWidget(self.clear_button, 0)

    @Slot(str)
    def info(self, message: str) -> None:
        self.append(message, "INFO")

    @Slot(str)
    def warning(self, message: str) -> None:
        self.append(message, "WARN")

    @Slot(str)
    def error(self, message: str) -> None:
        self.append(message, "ERROR")

    def append(self, message: str, level: str = "INFO") -> None:
        timestamp = QDateTime.currentDateTime().toString("HH:mm:ss")
        self.text.append(f"[{timestamp}] {level}: {message}")
