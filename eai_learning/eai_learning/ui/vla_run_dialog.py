from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from eai_learning.config import DEFAULT_FOLLOWER_ID, VLAConfig
from eai_learning.services.serial_port_service import SerialPortInfo, SerialPortService


class VLARunDialog(QDialog):
    def __init__(self, config: VLAConfig, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("VLA Run Policy")
        self.setMinimumWidth(840)
        self._config = config
        self._ports = list(SerialPortService.scan_ports())

        self.summary = QLabel(
            f"Remote policy server: http://{config.server_host}:{config.server_port}\n"
            f"Camera: {config.front_camera_serial or '(not set)'} - "
            f"{config.front_width}x{config.front_height} @ {config.front_fps}fps"
        )
        self.summary.setWordWrap(True)
        self.summary.setProperty("muted", True)

        self.follower_port = self._port_combo()
        self._populate_ports(self.follower_port, self._ports, 0)
        self._select_port(self.follower_port, config.follower_port)
        self.follower_id = QLineEdit(config.follower_id or DEFAULT_FOLLOWER_ID)
        self.robot_calibrate = QCheckBox()
        self.robot_calibrate.setChecked(config.robot_calibrate)
        self.task = QLineEdit(config.task)
        self.num_trials = QLineEdit(str(config.num_trials))
        self.duration_s = QLineEdit(str(config.duration_s))
        self.control_fps = QLineEdit(str(config.control_fps))
        self.max_action_delta = QLineEdit(str(config.max_action_delta))
        self.dry_run = QCheckBox()
        self.dry_run.setChecked(config.dry_run)
        self.output_dir = QLineEdit(str(config.output_dir))
        self.output_browse = QPushButton("Browse")
        self.output_browse.clicked.connect(self._browse_output_dir)

        form = QFormLayout()
        form.addRow("Follower port", self.follower_port)
        form.addRow("Follower id", self.follower_id)
        form.addRow("Robot calibrate", self.robot_calibrate)
        form.addRow("Task instruction", self.task)
        form.addRow("Evaluation trials", self.num_trials)
        form.addRow("Episode duration seconds", self.duration_s)
        form.addRow("Control FPS", self.control_fps)
        form.addRow("Max action delta", self.max_action_delta)
        form.addRow("Dry run", self.dry_run)
        form.addRow("Evaluation log directory", self._line_with_button(self.output_dir, self.output_browse))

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
        layout.addWidget(self.summary)
        layout.addLayout(form)
        layout.addWidget(self.status)
        layout.addLayout(buttons)

        self.follower_port.currentIndexChanged.connect(self._update_ok_enabled)
        if self.follower_port.lineEdit() is not None:
            self.follower_port.lineEdit().textChanged.connect(self._update_ok_enabled)
        for edit in (
            self.follower_id,
            self.task,
            self.num_trials,
            self.duration_s,
            self.control_fps,
            self.max_action_delta,
            self.output_dir,
        ):
            edit.textChanged.connect(self._update_ok_enabled)
        self._update_ok_enabled()

    def selected_config(self) -> VLAConfig:
        return replace(
            self._config,
            follower_port=self._combo_text(self.follower_port),
            follower_id=self.follower_id.text().strip(),
            robot_calibrate=self.robot_calibrate.isChecked(),
            task=self.task.text().strip(),
            num_trials=int(self.num_trials.text().strip()),
            duration_s=float(self.duration_s.text().strip()),
            control_fps=float(self.control_fps.text().strip()),
            max_action_delta=float(self.max_action_delta.text().strip()),
            dry_run=self.dry_run.isChecked(),
            output_dir=Path(self.output_dir.text().strip()).expanduser(),
        )

    def accept(self) -> None:
        error = self._validation_error(check_paths=True)
        if error:
            QMessageBox.warning(self, "VLA Run Policy", error)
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

    def _browse_output_dir(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "VLA Evaluation Log Directory", self.output_dir.text())
        if selected:
            self.output_dir.setText(selected)

    def _update_ok_enabled(self) -> None:
        error = self._validation_error(check_paths=False)
        self.status.setText(error)
        self.ok_button.setEnabled(error == "")

    def _validation_error(self, *, check_paths: bool) -> str:
        if not self._config.server_host:
            return "Set the VLA server host in Setup / Server first."
        if self._config.server_port < 1 or self._config.server_port > 65535:
            return "Set a valid VLA server port in Setup / Server first."
        if self._config.timeout_s <= 0:
            return "Set a valid HTTP timeout in Setup / Server first."
        if not self._config.front_camera_serial:
            return "Set the front RealSense camera from Launch Pad before running policy."
        if not self._combo_text(self.follower_port):
            return "Follower port is required."
        if not self.follower_id.text().strip():
            return "Follower id is required."
        if not self.task.text().strip():
            return "Task instruction is required."
        try:
            num_trials = int(self.num_trials.text().strip())
            duration_s = float(self.duration_s.text().strip())
            control_fps = float(self.control_fps.text().strip())
            max_action_delta = float(self.max_action_delta.text().strip())
        except ValueError:
            return "Trial, duration, control, and safety fields must be valid numbers."
        if num_trials <= 0:
            return "Evaluation trials must be greater than 0."
        if duration_s <= 0:
            return "Episode duration must be greater than 0."
        if control_fps <= 0:
            return "Control FPS must be greater than 0."
        if max_action_delta < 0:
            return "Max action delta must be 0 or greater."
        if not self.output_dir.text().strip():
            return "Evaluation log directory is required."
        if check_paths:
            try:
                Path(self.output_dir.text().strip()).expanduser().mkdir(parents=True, exist_ok=True)
            except Exception as exc:
                return f"Evaluation log directory is not creatable: {exc}"
        return ""
