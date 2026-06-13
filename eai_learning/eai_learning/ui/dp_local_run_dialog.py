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

from eai_learning.config import DEFAULT_FOLLOWER_ID, DPRunPolicyConfig
from eai_learning.services.serial_port_service import SerialPortInfo, SerialPortService


class DPLocalRunDialog(QDialog):
    def __init__(self, config: DPRunPolicyConfig, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("DP Run Policy - Local")
        self.setMinimumWidth(900)
        self._config = config
        self._ports = list(SerialPortService.scan_ports())

        self.summary = QLabel(
            f"Local checkpoint on this machine\n"
            f"Camera: {config.front_camera_serial or '(not set)'} - "
            f"{config.front_width}x{config.front_height} @ {config.front_fps}fps"
        )
        self.summary.setWordWrap(True)
        self.summary.setProperty("muted", True)

        self.checkpoint_path = QLineEdit(str(config.checkpoint_path))
        self.checkpoint_browse = QPushButton("Browse")
        self.checkpoint_browse.clicked.connect(self._browse_checkpoint)
        self.lerobot_source = QLineEdit(str(config.lerobot_source))
        self.lerobot_source_browse = QPushButton("Browse")
        self.lerobot_source_browse.clicked.connect(self._browse_lerobot_source)

        self.follower_port = self._port_combo()
        self._populate_ports(self.follower_port, self._ports, 0)
        self._select_port(self.follower_port, config.follower_port)
        self.follower_id = QLineEdit(config.follower_id or DEFAULT_FOLLOWER_ID)
        self.robot_calibrate = QCheckBox()
        self.robot_calibrate.setChecked(config.robot_calibrate)

        self.front_camera_key = QLineEdit(config.front_camera_key)
        self.use_gripper_camera = QCheckBox()
        self.use_gripper_camera.setChecked(config.use_gripper_camera)
        self.gripper_camera_source = QLineEdit(config.gripper_camera_source)
        self.gripper_camera_key = QLineEdit(config.gripper_camera_key)
        self.task = QLineEdit(config.task)
        self.device = QComboBox()
        self.device.setEditable(True)
        self.device.addItems(["cuda:0", "cuda", "cuda:1", "cpu"])
        self.device.setCurrentText(_preferred_device_text(config.device))
        self.use_amp = QCheckBox()
        self.use_amp.setChecked(config.use_amp)
        self.control_fps = QLineEdit(str(config.control_fps))
        self.duration_s = QLineEdit(str(config.duration_s))
        self.num_episodes = QLineEdit(str(config.num_episodes))
        self.max_action_delta = QLineEdit(str(config.max_action_delta))
        self.dry_run = QCheckBox()
        self.dry_run.setChecked(config.dry_run)

        left_form = QFormLayout()
        left_form.addRow("Policy checkpoint path", self._line_with_button(self.checkpoint_path, self.checkpoint_browse))
        left_form.addRow("LeRobot source/path", self._line_with_button(self.lerobot_source, self.lerobot_source_browse))
        left_form.addRow("Follower port", self.follower_port)
        left_form.addRow("Follower id", self.follower_id)
        left_form.addRow("Robot calibrate", self.robot_calibrate)
        left_form.addRow("Front image key", self.front_camera_key)
        left_form.addRow("Use gripper camera", self.use_gripper_camera)
        left_form.addRow("Gripper source", self.gripper_camera_source)
        left_form.addRow("Gripper image key", self.gripper_camera_key)

        right_form = QFormLayout()
        right_form.addRow("Task instruction", self.task)
        right_form.addRow("Device", self.device)
        right_form.addRow("Use AMP", self.use_amp)
        right_form.addRow("Control FPS", self.control_fps)
        right_form.addRow("Episode duration seconds", self.duration_s)
        right_form.addRow("Evaluation episodes", self.num_episodes)
        right_form.addRow("Max action delta", self.max_action_delta)
        right_form.addRow("Dry run", self.dry_run)

        forms = QHBoxLayout()
        forms.addLayout(left_form, 1)
        forms.addSpacing(18)
        forms.addLayout(right_form, 1)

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
        layout.addWidget(self.status)
        layout.addLayout(buttons)

        self.use_gripper_camera.toggled.connect(self._update_gripper_enabled)
        self.follower_port.currentIndexChanged.connect(self._update_start_enabled)
        if self.follower_port.lineEdit() is not None:
            self.follower_port.lineEdit().textChanged.connect(self._update_start_enabled)
        for edit in (
            self.checkpoint_path,
            self.lerobot_source,
            self.follower_id,
            self.front_camera_key,
            self.gripper_camera_source,
            self.gripper_camera_key,
            self.task,
            self.control_fps,
            self.duration_s,
            self.num_episodes,
            self.max_action_delta,
        ):
            edit.textChanged.connect(self._update_start_enabled)
        self.device.currentTextChanged.connect(self._update_start_enabled)
        self._update_gripper_enabled()

    def selected_config(self) -> DPRunPolicyConfig:
        source_text = self.lerobot_source.text().strip()
        return replace(
            self._config,
            checkpoint_path=Path(self.checkpoint_path.text().strip()).expanduser(),
            lerobot_source=Path(source_text).expanduser() if source_text != "installed" else "installed",
            follower_port=self._combo_text(self.follower_port),
            follower_id=self.follower_id.text().strip(),
            robot_calibrate=self.robot_calibrate.isChecked(),
            front_camera_key=self.front_camera_key.text().strip(),
            use_gripper_camera=self.use_gripper_camera.isChecked(),
            gripper_camera_source=self.gripper_camera_source.text().strip(),
            gripper_camera_key=self.gripper_camera_key.text().strip(),
            task=self.task.text().strip(),
            device=self.device.currentText().strip(),
            use_amp=self.use_amp.isChecked(),
            control_fps=float(self.control_fps.text().strip()),
            duration_s=float(self.duration_s.text().strip()),
            num_episodes=int(self.num_episodes.text().strip()),
            max_action_delta=float(self.max_action_delta.text().strip()),
            dry_run=self.dry_run.isChecked(),
        )

    def accept(self) -> None:
        error = self._validation_error(check_files=True)
        if error:
            QMessageBox.warning(self, "DP Run Policy - Local", error)
            return
        if not self.dry_run.isChecked():
            message = QMessageBox(self)
            message.setIcon(QMessageBox.Icon.Warning)
            message.setWindowTitle("Run Real Local DP Policy?")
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

    def _browse_checkpoint(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "Policy Checkpoint Folder", self.checkpoint_path.text())
        if selected:
            self.checkpoint_path.setText(selected)

    def _browse_lerobot_source(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "LeRobot Source Path", self.lerobot_source.text())
        if selected:
            self.lerobot_source.setText(selected)

    def _update_gripper_enabled(self) -> None:
        enabled = self.use_gripper_camera.isChecked()
        self.gripper_camera_source.setEnabled(enabled)
        self.gripper_camera_key.setEnabled(enabled)
        self._update_start_enabled()

    def _update_start_enabled(self) -> None:
        error = self._validation_error(check_files=False)
        self.status.setText(error)
        self.start_button.setEnabled(error == "")

    def _validation_error(self, *, check_files: bool) -> str:
        try:
            control_fps = float(self.control_fps.text().strip())
            duration_s = float(self.duration_s.text().strip())
            num_episodes = int(self.num_episodes.text().strip())
            max_action_delta = float(self.max_action_delta.text().strip())
        except ValueError:
            return "Control, duration, episode, and safety fields must be valid numbers."
        if not self._config.front_camera_serial:
            return "Set the front RealSense camera from Launch Pad before running policy."
        if not self.checkpoint_path.text().strip():
            return "Policy checkpoint path is required."
        if not self.lerobot_source.text().strip():
            return "LeRobot source/path is required. Use 'installed' to use the installed package."
        if not self._combo_text(self.follower_port):
            return "Follower port is required."
        if not self.follower_id.text().strip():
            return "Follower id is required."
        if not self.front_camera_key.text().strip():
            return "Front image key is required."
        if self.use_gripper_camera.isChecked() and not self.gripper_camera_source.text().strip():
            return "Gripper source is required when gripper camera is enabled."
        if self.use_gripper_camera.isChecked() and not self.gripper_camera_key.text().strip():
            return "Gripper image key is required when gripper camera is enabled."
        if not self.task.text().strip():
            return "Task instruction is required."
        if not self.device.currentText().strip():
            return "Device is required."
        if control_fps <= 0:
            return "Control FPS must be greater than 0."
        if duration_s <= 0:
            return "Episode duration must be greater than 0."
        if num_episodes <= 0:
            return "Evaluation episodes must be greater than 0."
        if max_action_delta < 0:
            return "Max action delta must be 0 or greater."
        if check_files:
            checkpoint = Path(self.checkpoint_path.text().strip()).expanduser()
            source = self.lerobot_source.text().strip()
            if not checkpoint.exists():
                return f"Policy checkpoint path does not exist: {checkpoint}"
            if not checkpoint.is_dir():
                return f"Policy checkpoint path should be a pretrained_model folder: {checkpoint}"
            if not (checkpoint / "config.json").exists():
                return f"Policy checkpoint folder is missing config.json: {checkpoint}"
            if source != "installed" and not Path(source).expanduser().exists():
                return f"LeRobot source path does not exist: {source}"
        return ""


def _preferred_device_text(saved_device: str) -> str:
    text = str(saved_device or "").strip()
    if text.lower() == "cpu":
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                return "cuda:0"
        except Exception:
            pass
    return text or "cuda:0"
