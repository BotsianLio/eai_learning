from __future__ import annotations

from pathlib import Path
from typing import Any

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

from eai_learning.config import DEFAULT_CAMERA_FORMAT, DEFAULT_FOLLOWER_ID, DEFAULT_LEADER_ID
from eai_learning.services.realsense_service import RealSenseDeviceInfo, RealSenseScanResult, StreamProfile
from eai_learning.services.serial_port_service import SerialPortInfo, SerialPortService


class RGBSetupDialogBase(QDialog):
    def __init__(
        self,
        config: Any,
        scan_result: RealSenseScanResult,
        *,
        title: str,
        include_robot_type: bool,
        episodes_label: str,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(1080)
        self._title = title
        self._include_robot_type = include_robot_type
        self._devices = list(scan_result.devices)
        self._ports = list(SerialPortService.scan_ports())

        self.lerobot_source = QLineEdit(str(config.lerobot_source))
        self.lerobot_source_browse = QPushButton("Browse")
        self.lerobot_source_browse.clicked.connect(self._browse_lerobot_source)
        self.robot_type = QLineEdit(getattr(config, "robot_type", "so101_follower"))

        self.follower_port = self._port_combo()
        self.leader_port = self._port_combo()
        self._populate_ports(self.follower_port, self._ports, 0)
        self._populate_ports(self.leader_port, self._ports, 1 if len(self._ports) > 1 else 0)
        self._select_port(self.follower_port, config.follower_port)
        self._select_port(self.leader_port, config.leader_port)
        self.follower_id = QLineEdit(config.follower_id or DEFAULT_FOLLOWER_ID)
        self.leader_id = QLineEdit(config.leader_id or DEFAULT_LEADER_ID)

        self.front_device = QComboBox()
        self.front_device.setEditable(True)
        self.front_profile = QComboBox()
        self.front_color_format = QComboBox()
        self.front_color_format.addItems(["bgr8", "rgb8"])
        self.front_color_format.setCurrentText(config.front_color_format or DEFAULT_CAMERA_FORMAT)
        for device in self._devices:
            self.front_device.addItem(device.label, device)

        self.front_camera_key = QLineEdit(config.front_camera_key)
        self.use_gripper_camera = QCheckBox()
        self.use_gripper_camera.setChecked(config.use_gripper_camera)
        self.gripper_camera_source = QLineEdit(config.gripper_camera_source)
        self.gripper_camera_key = QLineEdit(config.gripper_camera_key)
        self.task = QLineEdit(config.task)
        self.dataset_repo_id = QLineEdit(config.dataset_repo_id)
        self.dataset_root = QLineEdit(str(config.dataset_root))
        self.dataset_root_browse = QPushButton("Browse")
        self.dataset_root_browse.clicked.connect(self._browse_dataset_root)
        self.dataset_fps = QLineEdit(str(config.dataset_fps))
        self.num_episodes = QLineEdit(str(config.num_episodes))
        self.use_videos = QCheckBox()
        self.use_videos.setChecked(config.use_videos)
        self.robot_calibrate = QCheckBox()
        self.robot_calibrate.setChecked(config.robot_calibrate)
        self.teleop_calibrate = QCheckBox()
        self.teleop_calibrate.setChecked(config.teleop_calibrate)

        left_form = QFormLayout()
        left_form.addRow("LeRobot source/path", self._line_with_button(self.lerobot_source, self.lerobot_source_browse))
        if include_robot_type:
            left_form.addRow("Robot type", self.robot_type)
        left_form.addRow("Follower port", self.follower_port)
        left_form.addRow("Follower id", self.follower_id)
        left_form.addRow("Leader port", self.leader_port)
        left_form.addRow("Leader id", self.leader_id)
        left_form.addRow("Front RealSense serial", self.front_device)
        left_form.addRow("Front camera profile", self.front_profile)
        left_form.addRow("Front color format", self.front_color_format)
        left_form.addRow("Front camera key", self.front_camera_key)
        left_form.addRow("Robot calibrate", self.robot_calibrate)
        left_form.addRow("Teleop calibrate", self.teleop_calibrate)

        right_form = QFormLayout()
        right_form.addRow("Use gripper camera", self.use_gripper_camera)
        right_form.addRow("Gripper camera source", self.gripper_camera_source)
        right_form.addRow("Gripper camera key", self.gripper_camera_key)
        right_form.addRow("Task instruction", self.task)
        right_form.addRow("Dataset repo id", self.dataset_repo_id)
        right_form.addRow("Dataset root", self._line_with_button(self.dataset_root, self.dataset_root_browse))
        right_form.addRow("Dataset FPS", self.dataset_fps)
        right_form.addRow(episodes_label, self.num_episodes)
        right_form.addRow("Use videos", self.use_videos)

        forms = QHBoxLayout()
        forms.addLayout(left_form, 1)
        forms.addSpacing(18)
        forms.addLayout(right_form, 1)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setProperty("muted", True)
        if scan_result.error:
            self.status.setText(scan_result.error)
        elif not self._devices:
            self.status.setText("No Intel RealSense devices detected. You can type a serial and use the default profile.")

        self.ok_button = QPushButton("OK")
        self.ok_button.setProperty("primary", True)
        self.cancel_button = QPushButton("Cancel")
        self.ok_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)
        button_row = QHBoxLayout()
        button_row.addStretch(1)
        button_row.addWidget(self.ok_button)
        button_row.addWidget(self.cancel_button)

        layout = QVBoxLayout(self)
        layout.addLayout(forms)
        layout.addWidget(self.status)
        layout.addLayout(button_row)

        self.front_device.currentIndexChanged.connect(self._refresh_profiles)
        self.front_profile.currentIndexChanged.connect(self._refresh_color_default)
        self.use_gripper_camera.toggled.connect(self._update_gripper_enabled)
        for combo in (self.follower_port, self.leader_port):
            combo.currentIndexChanged.connect(self._update_ok_enabled)
            if combo.lineEdit() is not None:
                combo.lineEdit().textChanged.connect(self._update_ok_enabled)
        edits = [
            self.lerobot_source,
            self.follower_id,
            self.leader_id,
            self.front_camera_key,
            self.gripper_camera_source,
            self.gripper_camera_key,
            self.task,
            self.dataset_repo_id,
            self.dataset_root,
            self.dataset_fps,
            self.num_episodes,
        ]
        if include_robot_type:
            edits.append(self.robot_type)
        for edit in edits:
            edit.textChanged.connect(self._update_ok_enabled)

        self._refresh_profiles()
        self._apply_recent_config(config)
        self._update_gripper_enabled()
        self._update_ok_enabled()

    def selected_values(self) -> dict[str, Any]:
        profile = self.current_profile()
        source_text = self.lerobot_source.text().strip()
        return {
            "lerobot_source": Path(source_text).expanduser() if source_text != "installed" else "installed",
            "robot_type": self.robot_type.text().strip() or "so101_follower",
            "follower_port": self._combo_text(self.follower_port),
            "follower_id": self.follower_id.text().strip(),
            "leader_port": self._combo_text(self.leader_port),
            "leader_id": self.leader_id.text().strip(),
            "front_camera_serial": self._front_serial_text(),
            "front_width": profile.width,
            "front_height": profile.height,
            "front_fps": profile.fps,
            "front_color_format": self.front_color_format.currentText(),
            "front_camera_key": self.front_camera_key.text().strip(),
            "use_gripper_camera": self.use_gripper_camera.isChecked(),
            "gripper_camera_source": self.gripper_camera_source.text().strip(),
            "gripper_camera_key": self.gripper_camera_key.text().strip(),
            "task": self.task.text().strip(),
            "dataset_repo_id": self.dataset_repo_id.text().strip(),
            "dataset_root": Path(self.dataset_root.text().strip()).expanduser(),
            "dataset_fps": float(self.dataset_fps.text().strip()),
            "num_episodes": int(self.num_episodes.text().strip()),
            "use_videos": self.use_videos.isChecked(),
            "robot_calibrate": self.robot_calibrate.isChecked(),
            "teleop_calibrate": self.teleop_calibrate.isChecked(),
        }

    def current_device(self) -> RealSenseDeviceInfo | None:
        data = self.front_device.currentData()
        return data if isinstance(data, RealSenseDeviceInfo) else None

    def current_profile(self) -> StreamProfile:
        data = self.front_profile.currentData()
        if isinstance(data, StreamProfile):
            return data
        return StreamProfile(640, 480, 30, ("bgr8", "rgb8"))

    def accept(self) -> None:
        error = self._validation_error(check_files=True)
        if error:
            QMessageBox.warning(self, self._title, error)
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
        data = combo.currentData()
        return str(data) if data else combo.currentText().split(" - ", 1)[0].strip()

    @staticmethod
    def _line_with_button(line_edit: QLineEdit, button: QPushButton) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(line_edit, 1)
        row.addWidget(button)
        return row

    def _front_serial_text(self) -> str:
        device = self.current_device()
        if device is not None:
            return device.serial
        return self.front_device.currentText().split(" - ", 1)[0].strip()

    def _refresh_profiles(self) -> None:
        self.front_profile.clear()
        device = self.current_device()
        profiles = list(device.profiles) if device is not None else []
        if not profiles:
            profiles = [StreamProfile(640, 480, 30, ("bgr8", "rgb8"))]
        for profile in profiles:
            self.front_profile.addItem(profile.label, profile)
        self._refresh_color_default()
        self._update_ok_enabled()

    def _refresh_color_default(self) -> None:
        profile = self.current_profile()
        if DEFAULT_CAMERA_FORMAT in profile.color_formats:
            self.front_color_format.setCurrentText(DEFAULT_CAMERA_FORMAT)
        elif profile.color_formats:
            self.front_color_format.setCurrentText(profile.color_formats[0])

    def _apply_recent_config(self, config) -> None:
        for index in range(self.front_device.count()):
            device = self.front_device.itemData(index)
            if isinstance(device, RealSenseDeviceInfo) and device.serial == config.front_camera_serial:
                self.front_device.setCurrentIndex(index)
                break
        else:
            if config.front_camera_serial:
                self.front_device.setCurrentText(config.front_camera_serial)
        for index in range(self.front_profile.count()):
            profile = self.front_profile.itemData(index)
            if (
                isinstance(profile, StreamProfile)
                and profile.width == config.front_width
                and profile.height == config.front_height
                and profile.fps == config.front_fps
            ):
                self.front_profile.setCurrentIndex(index)
                break
        if config.front_color_format in {"bgr8", "rgb8"}:
            self.front_color_format.setCurrentText(config.front_color_format)

    def _browse_lerobot_source(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "LeRobot Source Path", self.lerobot_source.text())
        if selected:
            self.lerobot_source.setText(selected)

    def _browse_dataset_root(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "Dataset Root", self.dataset_root.text())
        if selected:
            self.dataset_root.setText(selected)

    def _update_gripper_enabled(self) -> None:
        enabled = self.use_gripper_camera.isChecked()
        self.gripper_camera_source.setEnabled(enabled)
        self.gripper_camera_key.setEnabled(enabled)
        self._update_ok_enabled()

    def _update_ok_enabled(self) -> None:
        self.ok_button.setEnabled(self._validation_error(check_files=False) == "")

    def _validation_error(self, check_files: bool) -> str:
        try:
            dataset_fps = float(self.dataset_fps.text().strip())
            num_episodes = int(self.num_episodes.text().strip())
        except ValueError:
            return "Dataset FPS and number of episodes must be valid numbers."
        if not self.lerobot_source.text().strip():
            return "LeRobot source/path is required. Use 'installed' to use the installed package."
        if self._include_robot_type and not self.robot_type.text().strip():
            return "Robot type is required."
        if not self._combo_text(self.follower_port):
            return "Follower port is required."
        if not self.follower_id.text().strip():
            return "Follower id is required."
        if not self._combo_text(self.leader_port):
            return "Leader port is required."
        if not self.leader_id.text().strip():
            return "Leader id is required."
        if not self._front_serial_text():
            return "Front RealSense serial is required."
        if not self.front_camera_key.text().strip():
            return "Front camera key is required."
        if self.use_gripper_camera.isChecked() and not self.gripper_camera_source.text().strip():
            return "Gripper camera source is required when gripper camera is enabled."
        if self.use_gripper_camera.isChecked() and not self.gripper_camera_key.text().strip():
            return "Gripper camera key is required."
        if not self.task.text().strip():
            return "Task instruction is required."
        if not self.dataset_repo_id.text().strip():
            return "Dataset repo id is required."
        if not self.dataset_root.text().strip():
            return "Dataset root is required."
        if dataset_fps <= 0:
            return "Dataset FPS must be greater than 0."
        if num_episodes <= 0:
            return "Number of episodes must be greater than 0."
        if check_files:
            source = self.lerobot_source.text().strip()
            if source != "installed" and not Path(source).expanduser().exists():
                return f"LeRobot source path does not exist: {source}"
            dataset_root = Path(self.dataset_root.text().strip()).expanduser()
            try:
                dataset_root.parent.mkdir(parents=True, exist_ok=True)
            except Exception as exc:
                return f"Dataset root parent is not creatable: {dataset_root.parent}. Details: {exc}"
        return ""
