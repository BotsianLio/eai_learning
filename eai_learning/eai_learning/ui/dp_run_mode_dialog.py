from __future__ import annotations

from PySide6.QtWidgets import QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout


class DPRunModeDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("DP Run Policy")
        self.setMinimumWidth(520)

        self.mode = QComboBox()
        self.mode.addItem("Local checkpoint on this machine", "local")
        self.mode.addItem("Remote GPU server", "remote")

        form = QFormLayout()
        form.addRow("Run mode", self.mode)

        helper = QLabel(
            "Local loads a LeRobot DP checkpoint on this Ubuntu machine. "
            "Remote sends observations to a GPU server with the same /health and /predict API as VLA."
        )
        helper.setWordWrap(True)
        helper.setProperty("muted", True)

        self.ok_button = QPushButton("Continue")
        self.ok_button.setProperty("primary", True)
        self.cancel_button = QPushButton("Cancel")
        self.ok_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.ok_button)
        buttons.addWidget(self.cancel_button)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(helper)
        layout.addLayout(buttons)

    def selected_mode(self) -> str:
        return str(self.mode.currentData())
