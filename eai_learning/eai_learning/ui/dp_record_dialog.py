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

from eai_learning.config import DEFAULT_FOLLOWER_ID, DEFAULT_LEADER_ID, DPConfig
from eai_learning.services.pi0_common import is_lerobot_v3_dataset_root
from eai_learning.services.serial_port_service import SerialPortInfo, SerialPortService


class DPRecordDialog(QDialog):
    def __init__(self, config: DPConfig, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("DP Record LeRobot Dataset")
        self.setMinimumWidth(900)
        self._config = config
        self._ports = list(SerialPortService.scan_ports())

        self.camera_summary = QLabel(
            f"Front RGB: {config.front_camera_serial or '(not set)'} - "
            f"{config.front_width}x{config.front_height} @ {config.front_fps}fps, {config.front_color_format}"
        )
        self.camera_summary.setWordWrap(True)
        self.camera_summary.setProperty("muted", True)

        self.lerobot_source = QLineEdit(str(config.lerobot_source))
        self.lerobot_source_browse = QPushButton("Browse")
        self.lerobot_source_browse.clicked.connect(self._browse_lerobot_source)
        self.follower_port = self._port_combo()
        self.leader_port = self._port_combo()
        self._populate_ports(self.follower_port, self._ports, 0)
        self._populate_ports(self.leader_port, self._ports, 1 if len(self._ports) > 1 else 0)
        self._select_port(self.follower_port, config.follower_port)
        self._select_port(self.leader_port, config.leader_port)
        self.follower_id = QLineEdit(config.follower_id or DEFAULT_FOLLOWER_ID)
        self.leader_id = QLineEdit(config.leader_id or DEFAULT_LEADER_ID)
        self.robot_calibrate = QCheckBox()
        self.robot_calibrate.setChecked(config.robot_calibrate)
        self.teleop_calibrate = QCheckBox()
        self.teleop_calibrate.setChecked(config.teleop_calibrate)

        self.task = QLineEdit(config.task)
        self.dataset_repo_id = QLineEdit(config.dataset_repo_id)
        self.dataset_root = QLineEdit(str(config.dataset_root))
        self.dataset_root_browse = QPushButton("Browse")
        self.dataset_root_browse.clicked.connect(self._browse_dataset_root)
        self.dataset_fps = QLineEdit(str(config.dataset_fps))
        self.num_episodes = QLineEdit(str(config.num_episodes))
        self.front_camera_key = QLineEdit(config.front_camera_key)
        self.use_gripper_camera = QCheckBox()
        self.use_gripper_camera.setChecked(config.use_gripper_camera)
        self.gripper_camera_source = QLineEdit(config.gripper_camera_source)
        self.gripper_camera_key = QLineEdit(config.gripper_camera_key)
        self.use_videos = QCheckBox()
        self.use_videos.setChecked(config.use_videos)

        left_form = QFormLayout()
        left_form.addRow("LeRobot source/path", self._line_with_button(self.lerobot_source, self.lerobot_source_browse))
        left_form.addRow("Follower port", self.follower_port)
        left_form.addRow("Follower id", self.follower_id)
        left_form.addRow("Leader port", self.leader_port)
        left_form.addRow("Leader id", self.leader_id)
        left_form.addRow("Robot calibrate", self.robot_calibrate)
        left_form.addRow("Teleop calibrate", self.teleop_calibrate)

        right_form = QFormLayout()
        right_form.addRow("Task instruction", self.task)
        right_form.addRow("Dataset repo id", self.dataset_repo_id)
        right_form.addRow("Dataset root", self._line_with_button(self.dataset_root, self.dataset_root_browse))
        right_form.addRow("Dataset FPS", self.dataset_fps)
        right_form.addRow("Record episodes", self.num_episodes)
        right_form.addRow("Front image key", self.front_camera_key)
        right_form.addRow("Use gripper camera", self.use_gripper_camera)
        right_form.addRow("Gripper source", self.gripper_camera_source)
        right_form.addRow("Gripper image key", self.gripper_camera_key)
        right_form.addRow("Use videos", self.use_videos)

        forms = QHBoxLayout()
        forms.addLayout(left_form, 1)
        forms.addSpacing(18)
        forms.addLayout(right_form, 1)

        helper = QLabel("Records a LeRobotDataset v3 with state, action, task, and RGB image observations.")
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
        layout.addWidget(self.camera_summary)
        layout.addLayout(forms)
        layout.addWidget(helper)
        layout.addWidget(self.status)
        layout.addLayout(buttons)

        self.use_gripper_camera.toggled.connect(self._update_gripper_enabled)
        for combo in (self.follower_port, self.leader_port):
            combo.currentIndexChanged.connect(self._update_ok_enabled)
            if combo.lineEdit() is not None:
                combo.lineEdit().textChanged.connect(self._update_ok_enabled)
        for edit in (
            self.lerobot_source,
            self.follower_id,
            self.leader_id,
            self.task,
            self.dataset_repo_id,
            self.dataset_root,
            self.dataset_fps,
            self.num_episodes,
            self.front_camera_key,
            self.gripper_camera_source,
            self.gripper_camera_key,
        ):
            edit.textChanged.connect(self._update_ok_enabled)
        self._update_gripper_enabled()

    def selected_config(self) -> DPConfig:
        source_text = self.lerobot_source.text().strip()
        return replace(
            self._config,
            lerobot_source=Path(source_text).expanduser() if source_text != "installed" else "installed",
            follower_port=self._combo_text(self.follower_port),
            follower_id=self.follower_id.text().strip(),
            leader_port=self._combo_text(self.leader_port),
            leader_id=self.leader_id.text().strip(),
            robot_calibrate=self.robot_calibrate.isChecked(),
            teleop_calibrate=self.teleop_calibrate.isChecked(),
            task=self.task.text().strip(),
            dataset_repo_id=self.dataset_repo_id.text().strip(),
            dataset_root=Path(self.dataset_root.text().strip()).expanduser(),
            dataset_fps=float(self.dataset_fps.text().strip()),
            num_episodes=int(self.num_episodes.text().strip()),
            front_camera_key=self.front_camera_key.text().strip(),
            use_gripper_camera=self.use_gripper_camera.isChecked(),
            gripper_camera_source=self.gripper_camera_source.text().strip(),
            gripper_camera_key=self.gripper_camera_key.text().strip(),
            use_videos=self.use_videos.isChecked(),
        )

    def accept(self) -> None:
        error = self._validation_error(check_paths=True)
        if error:
            QMessageBox.warning(self, "DP Record LeRobot Dataset", error)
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

    def _browse_lerobot_source(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "LeRobot Source Path", self.lerobot_source.text())
        if selected:
            self.lerobot_source.setText(selected)

    def _browse_dataset_root(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "DP LeRobot Dataset Root", self.dataset_root.text())
        if selected:
            self.dataset_root.setText(selected)

    def _update_gripper_enabled(self) -> None:
        enabled = self.use_gripper_camera.isChecked()
        self.gripper_camera_source.setEnabled(enabled)
        self.gripper_camera_key.setEnabled(enabled)
        self._update_ok_enabled()

    def _update_ok_enabled(self) -> None:
        error = self._validation_error(check_paths=False)
        self.status.setText(error)
        self.ok_button.setEnabled(error == "")

    def _validation_error(self, *, check_paths: bool) -> str:
        if not self._config.front_camera_serial:
            return "Set the front RealSense camera from Launch Pad before recording."
        if not self.lerobot_source.text().strip():
            return "LeRobot source/path is required. Use 'installed' to use the installed package."
        if not self._combo_text(self.follower_port):
            return "Follower port is required."
        if not self.follower_id.text().strip():
            return "Follower id is required."
        if not self._combo_text(self.leader_port):
            return "Leader port is required."
        if not self.leader_id.text().strip():
            return "Leader id is required."
        if not self.task.text().strip():
            return "Task instruction is required."
        if not self.dataset_repo_id.text().strip():
            return "Dataset repo id is required."
        if not self.dataset_root.text().strip():
            return "Dataset root is required."
        if not self.front_camera_key.text().strip():
            return "Front image key is required."
        if self.use_gripper_camera.isChecked() and not self.gripper_camera_source.text().strip():
            return "Gripper source is required when gripper camera is enabled."
        if self.use_gripper_camera.isChecked() and not self.gripper_camera_key.text().strip():
            return "Gripper image key is required when gripper camera is enabled."
        try:
            dataset_fps = float(self.dataset_fps.text().strip())
            num_episodes = int(self.num_episodes.text().strip())
        except ValueError:
            return "Dataset FPS and record episodes must be valid numbers."
        if dataset_fps <= 0:
            return "Dataset FPS must be greater than 0."
        if num_episodes <= 0:
            return "Record episodes must be greater than 0."
        if check_paths:
            root = Path(self.dataset_root.text().strip()).expanduser()
            try:
                root.parent.mkdir(parents=True, exist_ok=True)
            except Exception as exc:
                return f"Dataset root parent is not creatable: {exc}"
            if root.exists():
                if not root.is_dir():
                    return f"Dataset root exists but is not a directory: {root}"
                try:
                    has_files = any(root.iterdir())
                except Exception as exc:
                    return f"Dataset root cannot be inspected: {exc}"
                if has_files and not is_lerobot_v3_dataset_root(root):
                    return (
                        f"Dataset root already contains files: {root}. "
                        "Choose an empty folder or an existing LeRobot v3 dataset root."
                    )
        return ""
