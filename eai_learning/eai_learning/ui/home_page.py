from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QGridLayout, QLabel, QPushButton, QVBoxLayout, QWidget


class HomePage(QWidget):
    dp_requested = Signal()
    dp3_requested = Signal()
    vla_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        title = QLabel("EAI Learning")
        title.setProperty("sectionTitle", True)
        subtitle = QLabel("Launch Pad")
        subtitle.setProperty("muted", True)

        grid = QGridLayout()
        grid.setSpacing(18)

        self.dp_button = self._option_button("DP", enabled=True)
        self.dp3_button = self._option_button("DP3", enabled=True)
        self.vla_button = self._option_button("VLA", enabled=True)
        self.dp_button.clicked.connect(self.dp_requested)
        self.dp3_button.clicked.connect(self.dp3_requested)
        self.vla_button.clicked.connect(self.vla_requested)

        grid.addWidget(self.dp_button, 0, 0)
        grid.addWidget(self.dp3_button, 0, 1)
        grid.addWidget(self.vla_button, 0, 2)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(40, 40, 40, 40)
        layout.setSpacing(18)
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addStretch(1)
        layout.addLayout(grid, 2)
        layout.addStretch(2)

    @staticmethod
    def _option_button(text: str, enabled: bool) -> QPushButton:
        button = QPushButton(text)
        button.setEnabled(enabled)
        button.setMinimumSize(260, 150)
        button.setStyleSheet("font-size: 26px; font-weight: 700;")
        return button
