from __future__ import annotations

import json
import urllib.error
import urllib.request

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

from eai_learning.config import DEFAULT_CAMERA_FORMAT, DEFAULT_FOLLOWER_ID, Pi0RunPolicyConfig
from eai_learning.services.realsense_service import RealSenseDeviceInfo, RealSenseScanResult, StreamProfile
from eai_learning.services.serial_port_service import SerialPortInfo, SerialPortService


class Pi0RunPolicyDialog(QDialog):
    def __init__(self, config: Pi0RunPolicyConfig, scan_result: RealSenseScanResult, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Run pi0 Policy Setup")
        self.setMinimumWidth(1080)
        self._devices = list(scan_result.devices)
        self._ports = list(SerialPortService.scan_ports())

        self.server_host = QLineEdit(config.server_host)
        self.server_port = QLineEdit(str(config.server_port))
        self.test_connection_button = QPushButton("Test Connection")
        self.test_connection_button.clicked.connect(self._test_connection)

        self.follower_port = self._port_combo()
        self._populate_ports(self.follower_port, self._ports, 0)
        self._select_port(self.follower_port, config.follower_port)
        self.follower_id = QLineEdit(config.follower_id or DEFAULT_FOLLOWER_ID)
        self.robot_calibrate = QCheckBox()
        self.robot_calibrate.setChecked(config.robot_calibrate)

        self.front_device = QComboBox()
        self.front_device.setEditable(True)
        for device in self._devices:
            self.front_device.addItem(device.label, device)
        self.front_profile = QComboBox()
        self.front_color_format = QComboBox()
        self.front_color_format.addItems(["bgr8", "rgb8"])
        self.front_color_format.setCurrentText(config.front_color_format or DEFAULT_CAMERA_FORMAT)

        self.use_gripper_camera = QCheckBox()
        self.use_gripper_camera.setChecked(config.use_gripper_camera)
        self.gripper_camera_source = QLineEdit(config.gripper_camera_source)
        self.gripper_camera_key = QLineEdit(config.gripper_camera_key)
        self.front_camera_key = QLineEdit(config.front_camera_key)
        self.task = QLineEdit(config.task)
        self.control_fps = QLineEdit(str(config.control_fps))
        self.duration_s = QLineEdit(str(config.duration_s))
        self.num_episodes = QLineEdit(str(config.num_episodes))
        self.max_action_delta = QLineEdit(str(config.max_action_delta))
        self.timeout_s = QLineEdit(str(config.timeout_s))
        self.dry_run = QCheckBox()
        self.dry_run.setChecked(config.dry_run)

        left_form = QFormLayout()
        left_form.addRow("Server host", self.server_host)
        left_form.addRow("Server port", self._line_with_button(self.server_port, self.test_connection_button))
        left_form.addRow("Follower port", self.follower_port)
        left_form.addRow("Follower id", self.follower_id)
        left_form.addRow("Robot calibrate", self.robot_calibrate)
        left_form.addRow("Front RealSense serial", self.front_device)
        left_form.addRow("Front camera profile", self.front_profile)
        left_form.addRow("Front color format", self.front_color_format)

        right_form = QFormLayout()
        right_form.addRow("Use gripper camera", self.use_gripper_camera)
        right_form.addRow("Gripper camera source", self.gripper_camera_source)
        right_form.addRow("Front camera key", self.front_camera_key)
        right_form.addRow("Gripper camera key", self.gripper_camera_key)
        right_form.addRow("Task instruction", self.task)
        right_form.addRow("Control FPS", self.control_fps)
        right_form.addRow("Episode duration seconds", self.duration_s)
        right_form.addRow("Number of evaluation episodes", self.num_episodes)
        right_form.addRow("Max action delta", self.max_action_delta)
        right_form.addRow("Timeout seconds", self.timeout_s)
        right_form.addRow("Dry run", self.dry_run)

        forms = QHBoxLayout()
        forms.addLayout(left_form, 1)
        forms.addSpacing(18)
        forms.addLayout(right_form, 1)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setProperty("muted", True)
        if scan_result.error:
            self.status.setText(scan_result.error)

        helper_text = QLabel(
            "Run this on Mac before starting pi0 inference:\n"
            "caffeinate -dimsu ssh -i ~/.ssh/id_ed25519 -p 20016 -N -g "
            "-L 0.0.0.0:5555:127.0.0.1:5555 root@183.222.230.88"
        )
        helper_text.setWordWrap(True)
        helper_text.setProperty("muted", True)

        self.start_button = QPushButton("Start")
        self.start_button.setProperty("primary", True)
        self.cancel_button = QPushButton("Cancel")
        self.start_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)
        button_row = QHBoxLayout()
        button_row.addStretch(1)
        button_row.addWidget(self.start_button)
        button_row.addWidget(self.cancel_button)

        layout = QVBoxLayout(self)
        layout.addLayout(forms)
        layout.addWidget(helper_text)
        layout.addWidget(self.status)
        layout.addLayout(button_row)

        self.front_device.currentIndexChanged.connect(self._refresh_profiles)
        self.front_profile.currentIndexChanged.connect(self._refresh_color_default)
        self.use_gripper_camera.toggled.connect(self._update_gripper_enabled)
        self.follower_port.currentIndexChanged.connect(self._update_start_enabled)
        if self.follower_port.lineEdit() is not None:
            self.follower_port.lineEdit().textChanged.connect(self._update_start_enabled)
        for edit in (
            self.server_host,
            self.server_port,
            self.follower_id,
            self.gripper_camera_source,
            self.front_camera_key,
            self.gripper_camera_key,
            self.task,
            self.control_fps,
            self.duration_s,
            self.num_episodes,
            self.max_action_delta,
            self.timeout_s,
        ):
            edit.textChanged.connect(self._update_start_enabled)

        self._refresh_profiles()
        self._apply_recent_config(config)
        self._update_gripper_enabled()
        self._update_start_enabled()

    def selected_config(self) -> Pi0RunPolicyConfig:
        profile = self.current_profile()
        return Pi0RunPolicyConfig(
            server_host=self.server_host.text().strip(),
            server_port=int(self.server_port.text().strip()),
            timeout_s=float(self.timeout_s.text().strip()),
            follower_port=self._combo_text(self.follower_port),
            follower_id=self.follower_id.text().strip(),
            robot_type="so101_follower",
            front_camera_serial=self._front_serial_text(),
            front_width=profile.width,
            front_height=profile.height,
            front_fps=profile.fps,
            front_color_format=self.front_color_format.currentText(),
            use_gripper_camera=self.use_gripper_camera.isChecked(),
            gripper_camera_source=self.gripper_camera_source.text().strip(),
            gripper_camera_key=self.gripper_camera_key.text().strip(),
            front_camera_key=self.front_camera_key.text().strip(),
            task=self.task.text().strip(),
            control_fps=float(self.control_fps.text().strip()),
            duration_s=float(self.duration_s.text().strip()),
            num_episodes=int(self.num_episodes.text().strip()),
            max_action_delta=float(self.max_action_delta.text().strip()),
            dry_run=self.dry_run.isChecked(),
            robot_calibrate=self.robot_calibrate.isChecked(),
        )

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
            QMessageBox.warning(self, "Run pi0 Policy Setup", error)
            return
        if not self.dry_run.isChecked():
            message = QMessageBox(self)
            message.setIcon(QMessageBox.Icon.Warning)
            message.setWindowTitle("Run Real pi0 Policy?")
            message.setText("This will send actions to the robot. Keep emergency stop ready.")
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
        self._update_start_enabled()

    def _refresh_color_default(self) -> None:
        profile = self.current_profile()
        if DEFAULT_CAMERA_FORMAT in profile.color_formats:
            self.front_color_format.setCurrentText(DEFAULT_CAMERA_FORMAT)
        elif profile.color_formats:
            self.front_color_format.setCurrentText(profile.color_formats[0])

    def _apply_recent_config(self, config: Pi0RunPolicyConfig) -> None:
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

    def _update_gripper_enabled(self) -> None:
        enabled = self.use_gripper_camera.isChecked()
        self.gripper_camera_source.setEnabled(enabled)
        self.gripper_camera_key.setEnabled(enabled)
        self._update_start_enabled()

    def _update_start_enabled(self) -> None:
        self.start_button.setEnabled(self._validation_error(check_files=False) == "")

    def _validation_error(self, check_files: bool) -> str:
        try:
            server_port = int(self.server_port.text().strip())
            control_fps = float(self.control_fps.text().strip())
            duration_s = float(self.duration_s.text().strip())
            num_episodes = int(self.num_episodes.text().strip())
            max_action_delta = float(self.max_action_delta.text().strip())
            timeout_s = float(self.timeout_s.text().strip())
        except ValueError:
            return "Server, control, duration, episode, timeout, and safety fields must be valid numbers."
        if not self.server_host.text().strip():
            return "Server host is required."
        if server_port < 1 or server_port > 65535:
            return "Server port must be between 1 and 65535."
        if not self._combo_text(self.follower_port):
            return "Follower port is required."
        if not self.follower_id.text().strip():
            return "Follower id is required."
        if not self._front_serial_text():
            return "Front RealSense serial is required."
        if self.use_gripper_camera.isChecked() and not self.gripper_camera_source.text().strip():
            return "Gripper camera source is required when gripper camera is enabled."
        if not self.front_camera_key.text().strip():
            return "Front camera key is required."
        if self.use_gripper_camera.isChecked() and not self.gripper_camera_key.text().strip():
            return "Gripper camera key is required."
        if not self.task.text().strip():
            return "Task instruction is required."
        if control_fps <= 0:
            return "Control FPS must be greater than 0."
        if duration_s <= 0:
            return "Episode duration must be greater than 0."
        if num_episodes <= 0:
            return "Number of evaluation episodes must be greater than 0."
        if max_action_delta < 0:
            return "Max action delta must be 0 or greater."
        if timeout_s <= 0:
            return "Timeout seconds must be greater than 0."
        return ""

    def _test_connection(self) -> None:
        error = self._validation_error(check_files=False)
        if error:
            QMessageBox.warning(self, "pi0 Server Test", error)
            return
        url = f"http://{self.server_host.text().strip()}:{int(self.server_port.text().strip())}/health"
        try:
            with urllib.request.urlopen(url, timeout=float(self.timeout_s.text().strip())) as response:
                payload = json.loads(response.read().decode("utf-8"))
            QMessageBox.information(self, "pi0 Server Test", f"Connected to {url}\n\n{payload}")
            self.status.setText(f"Connected to pi0 server: {url}")
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            QMessageBox.warning(
                self,
                "pi0 Server Test",
                f"Could not connect to {url}.\n\n"
                "Make sure the Mac SSH tunnel is running and the GPU server pi0_policy_server.py is healthy.\n\n"
                f"Details: {exc}",
            )
