from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import replace

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from eai_learning.config import DEFAULT_FOLLOWER_ID, DPRemotePolicyConfig
from eai_learning.services.serial_port_service import SerialPortInfo, SerialPortService


class DPRemoteRunDialog(QDialog):
    def __init__(self, config: DPRemotePolicyConfig, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("DP Run Policy - Remote Server")
        self.setMinimumWidth(900)
        self._config = config
        self._ports = list(SerialPortService.scan_ports())

        self.summary = QLabel(
            f"Remote DP policy server\n"
            f"Camera: {config.front_camera_serial or '(not set)'} - "
            f"{config.front_width}x{config.front_height} @ {config.front_fps}fps"
        )
        self.summary.setWordWrap(True)
        self.summary.setProperty("muted", True)

        self.server_host = QLineEdit(config.server_host)
        self.server_host.setPlaceholderText("192.168.110.70")
        self.server_port = QLineEdit(str(config.server_port))
        self.server_port.setPlaceholderText("5556")
        self.timeout_s = QLineEdit(str(config.timeout_s))
        self.test_connection_button = QPushButton("Test Connection")
        self.test_connection_button.clicked.connect(self._test_connection)

        self.follower_port = self._port_combo()
        self._populate_ports(self.follower_port, self._ports, 0)
        self._select_port(self.follower_port, config.follower_port)
        self.follower_id = QLineEdit(config.follower_id or DEFAULT_FOLLOWER_ID)
        self.robot_calibrate = QCheckBox()
        self.robot_calibrate.setChecked(config.robot_calibrate)

        self.task = QLineEdit(config.task)
        self.control_fps = QLineEdit(str(config.control_fps))
        self.duration_s = QLineEdit(str(config.duration_s))
        self.num_episodes = QLineEdit(str(config.num_episodes))
        self.max_action_delta = QLineEdit(str(config.max_action_delta))
        self.dry_run = QCheckBox()
        self.dry_run.setChecked(config.dry_run)

        left_form = QFormLayout()
        left_form.addRow("Server host", self.server_host)
        left_form.addRow("Server port", self._line_with_button(self.server_port, self.test_connection_button))
        left_form.addRow("HTTP timeout seconds", self.timeout_s)
        left_form.addRow("Follower port", self.follower_port)
        left_form.addRow("Follower id", self.follower_id)
        left_form.addRow("Robot calibrate", self.robot_calibrate)

        right_form = QFormLayout()
        right_form.addRow("Task instruction", self.task)
        right_form.addRow("Control FPS", self.control_fps)
        right_form.addRow("Episode duration seconds", self.duration_s)
        right_form.addRow("Evaluation episodes", self.num_episodes)
        right_form.addRow("Max action delta", self.max_action_delta)
        right_form.addRow("Dry run", self.dry_run)

        forms = QHBoxLayout()
        forms.addLayout(left_form, 1)
        forms.addSpacing(18)
        forms.addLayout(right_form, 1)

        helper = QLabel(
            "The GPU server decides which DP checkpoint/model runs. "
            "The GUI sends front RGB, state, task, and reset to /predict."
        )
        helper.setWordWrap(True)
        helper.setProperty("muted", True)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setProperty("muted", True)

        self.start_button = QPushButton("Start")
        self.start_button.setProperty("primary", True)
        self.cancel_button = QPushButton("Cancel")
        self.start_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.cancel_button)

        layout = QVBoxLayout(self)
        layout.addWidget(self.summary)
        layout.addLayout(forms)
        layout.addWidget(helper)
        layout.addWidget(self.status)
        layout.addLayout(buttons)

        self.follower_port.currentIndexChanged.connect(self._update_start_enabled)
        if self.follower_port.lineEdit() is not None:
            self.follower_port.lineEdit().textChanged.connect(self._update_start_enabled)
        for edit in (
            self.server_host,
            self.server_port,
            self.timeout_s,
            self.follower_id,
            self.task,
            self.control_fps,
            self.duration_s,
            self.num_episodes,
            self.max_action_delta,
        ):
            edit.textChanged.connect(self._update_start_enabled)
        self._update_start_enabled()

    def selected_config(self) -> DPRemotePolicyConfig:
        return replace(
            self._config,
            server_host=self.server_host.text().strip(),
            server_port=int(self.server_port.text().strip()),
            timeout_s=float(self.timeout_s.text().strip()),
            follower_port=self._combo_text(self.follower_port),
            follower_id=self.follower_id.text().strip(),
            robot_calibrate=self.robot_calibrate.isChecked(),
            task=self.task.text().strip(),
            control_fps=float(self.control_fps.text().strip()),
            duration_s=float(self.duration_s.text().strip()),
            num_episodes=int(self.num_episodes.text().strip()),
            max_action_delta=float(self.max_action_delta.text().strip()),
            dry_run=self.dry_run.isChecked(),
        )

    def accept(self) -> None:
        error = self._validation_error()
        if error:
            QMessageBox.warning(self, "DP Run Policy - Remote Server", error)
            return
        if not self.dry_run.isChecked():
            message = QMessageBox(self)
            message.setIcon(QMessageBox.Icon.Warning)
            message.setWindowTitle("Run Real Remote DP Policy?")
            message.setText("This will send clamped actions to the robot. Keep emergency stop ready.")
            cancel_button = message.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
            start_button = message.addButton("Start Real Policy", QMessageBox.ButtonRole.DestructiveRole)
            message.setDefaultButton(cancel_button)
            message.exec()
            if message.clickedButton() is not start_button:
                return
        super().accept()

    @staticmethod
    def _port_combo() -> QComboBox:
        combo = QComboBox()
        combo.setEditable(True)
        combo.setInsertPolicy(QComboBox.NoInsert)
        return combo

    @staticmethod
    def _populate_ports(combo: QComboBox, ports: list[SerialPortInfo], preferred_index: int) -> None:
        for port in ports:
            combo.addItem(port.label, port.device)
        if ports:
            combo.setCurrentIndex(min(preferred_index, len(ports) - 1))

    @staticmethod
    def _select_port(combo: QComboBox, port: str) -> None:
        if not port:
            return
        for index in range(combo.count()):
            if combo.itemData(index) == port:
                combo.setCurrentIndex(index)
                return
        combo.setCurrentText(port)

    @staticmethod
    def _combo_text(combo: QComboBox) -> str:
        index = combo.currentIndex()
        if index >= 0 and combo.currentText() == combo.itemText(index):
            data = combo.currentData()
            if data:
                return str(data)
        return combo.currentText().split(" - ", 1)[0].strip()

    @staticmethod
    def _line_with_button(line_edit: QLineEdit, button: QPushButton) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(line_edit, 1)
        row.addWidget(button)
        return row

    def _update_start_enabled(self) -> None:
        error = self._validation_error()
        self.status.setText(error)
        self.start_button.setEnabled(error == "")

    def _validation_error(self) -> str:
        if not self._config.front_camera_serial:
            return "Set the front RealSense camera from Launch Pad before running policy."
        if not self.server_host.text().strip():
            return "Server host is required."
        try:
            port = int(self.server_port.text().strip())
            timeout_s = float(self.timeout_s.text().strip())
            control_fps = float(self.control_fps.text().strip())
            duration_s = float(self.duration_s.text().strip())
            num_episodes = int(self.num_episodes.text().strip())
            max_action_delta = float(self.max_action_delta.text().strip())
        except ValueError:
            return "Server, timeout, control, duration, episode, and safety fields must be valid numbers."
        if port < 1 or port > 65535:
            return "Server port must be between 1 and 65535."
        if timeout_s <= 0:
            return "HTTP timeout seconds must be greater than 0."
        if not self._combo_text(self.follower_port):
            return "Follower port is required."
        if not self.follower_id.text().strip():
            return "Follower id is required."
        if not self.task.text().strip():
            return "Task instruction is required."
        if control_fps <= 0:
            return "Control FPS must be greater than 0."
        if duration_s <= 0:
            return "Episode duration must be greater than 0."
        if num_episodes <= 0:
            return "Evaluation episodes must be greater than 0."
        if max_action_delta < 0:
            return "Max action delta must be 0 or greater."
        return ""

    def _test_connection(self) -> None:
        error = self._validation_error()
        if error:
            QMessageBox.warning(self, "DP Remote Server Test", error)
            return
        url = f"http://{self.server_host.text().strip()}:{int(self.server_port.text().strip())}/health"
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(url, timeout=float(self.timeout_s.text().strip())) as response:
                payload = json.loads(response.read().decode("utf-8"))
            QMessageBox.information(self, "DP Remote Server Test", f"Connected to {url}\n\n{payload}")
            server_model = str(payload.get("model_id", payload.get("model", ""))).strip()
            self.status.setText(
                f"Connected to remote DP backend: {url}"
                + (f"    Server model: {server_model}" if server_model else "")
            )
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            QMessageBox.warning(
                self,
                "DP Remote Server Test",
                f"Could not connect to {url}.\n\n"
                "Make sure the Mac SSH tunnel and GPU-side policy server are running.\n\n"
                f"Details: {exc}",
            )
