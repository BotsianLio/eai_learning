from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import replace

from PySide6.QtWidgets import (
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from eai_learning.config import VLAConfig


class VLAServerDialog(QDialog):
    def __init__(self, config: VLAConfig, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("VLA Setup / Server")
        self.setMinimumWidth(820)
        self._config = config

        self.server_host = QLineEdit(config.server_host)
        self.server_host.setPlaceholderText("192.168.110.70")
        self.server_port = QLineEdit(str(config.server_port))
        self.server_port.setPlaceholderText("5556")
        self.timeout_s = QLineEdit(str(config.timeout_s))
        self.test_connection_button = QPushButton("Test Connection")
        self.test_connection_button.clicked.connect(self._test_connection)

        form = QFormLayout()
        form.addRow("Mac bridge host", self.server_host)
        form.addRow("Mac bridge port", self._line_with_button(self.server_port, self.test_connection_button))
        form.addRow("HTTP timeout seconds", self.timeout_s)

        helper = QLabel(
            "Use the Mac LAN IP and policy-server port exposed by the SSH tunnel. "
            "Choose pi0, pi0.5, XVLA, SmolVLA, or another VLA by changing the command on the GPU server. "
            "The robot computer sends the same request format and still clamps actions locally."
        )
        helper.setWordWrap(True)
        helper.setProperty("muted", True)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setProperty("muted", True)

        self.ok_button = QPushButton("OK")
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
        layout.addWidget(self.status)
        layout.addLayout(buttons)

        for edit in (self.server_host, self.server_port, self.timeout_s):
            edit.textChanged.connect(self._update_ok_enabled)
        self._update_ok_enabled()

    def selected_config(self) -> VLAConfig:
        return replace(
            self._config,
            server_host=self.server_host.text().strip(),
            server_port=int(self.server_port.text().strip()),
            timeout_s=float(self.timeout_s.text().strip()),
        )

    def accept(self) -> None:
        error = self._validation_error()
        if error:
            QMessageBox.warning(self, "VLA Setup / Server", error)
            return
        super().accept()

    @staticmethod
    def _line_with_button(line_edit: QLineEdit, button: QPushButton) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(line_edit, 1)
        row.addWidget(button)
        return row

    def _update_ok_enabled(self) -> None:
        error = self._validation_error()
        self.status.setText(error)
        self.ok_button.setEnabled(error == "")

    def _validation_error(self) -> str:
        if not self.server_host.text().strip():
            return "Server host is required."
        try:
            port = int(self.server_port.text().strip())
        except ValueError:
            return "Server port must be an integer."
        if port < 1 or port > 65535:
            return "Server port must be between 1 and 65535."
        try:
            timeout_s = float(self.timeout_s.text().strip())
        except ValueError:
            return "HTTP timeout seconds must be a number."
        if timeout_s <= 0:
            return "HTTP timeout seconds must be greater than 0."
        return ""

    def _test_connection(self) -> None:
        error = self._validation_error()
        if error:
            QMessageBox.warning(self, "VLA Server Test", error)
            return
        url = f"http://{self.server_host.text().strip()}:{int(self.server_port.text().strip())}/health"
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(url, timeout=float(self.timeout_s.text().strip())) as response:
                payload = json.loads(response.read().decode("utf-8"))
            QMessageBox.information(self, "VLA Server Test", f"Connected to {url}\n\n{payload}")
            server_model = str(payload.get("model_id", payload.get("model", ""))).strip()
            self.status.setText(
                f"Connected to VLA backend: {url}"
                + (f"    Server model: {server_model}" if server_model else "")
            )
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            QMessageBox.warning(
                self,
                "VLA Server Test",
                f"Could not connect to {url}.\n\n"
                "Make sure the Mac SSH tunnel is running and the GPU-side policy server is healthy.\n\n"
                f"Details: {exc}",
            )
