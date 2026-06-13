from __future__ import annotations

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

from eai_learning.config import DEFAULT_CAMERA_FORMAT, VLAConfig
from eai_learning.services.realsense_service import RealSenseDeviceInfo, RealSenseScanResult, StreamProfile


class VLACameraDialog(QDialog):
    def __init__(self, config: VLAConfig, scan_result: RealSenseScanResult, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("VLA Camera Setup")
        self.setMinimumWidth(720)
        self._config = config
        self._devices = list(scan_result.devices)

        self.front_device = QComboBox()
        self.front_device.setEditable(True)
        self.front_device.setInsertPolicy(QComboBox.NoInsert)
        for device in self._devices:
            self.front_device.addItem(device.label, device)

        self.front_profile = QComboBox()
        self.front_color_format = QComboBox()
        self.front_color_format.addItems(["bgr8", "rgb8"])
        self.front_color_format.setCurrentText(config.front_color_format or DEFAULT_CAMERA_FORMAT)

        self.use_gripper_camera = QCheckBox()
        self.use_gripper_camera.setChecked(config.use_gripper_camera)
        self.gripper_camera_source = QLineEdit(config.gripper_camera_source)

        form = QFormLayout()
        form.addRow("Front RealSense serial", self.front_device)
        form.addRow("Front camera profile", self.front_profile)
        form.addRow("Front color format", self.front_color_format)
        form.addRow("Use gripper preview camera", self.use_gripper_camera)
        form.addRow("Gripper preview source", self.gripper_camera_source)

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
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.ok_button)
        buttons.addWidget(self.cancel_button)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.status)
        layout.addLayout(buttons)

        self.front_device.currentIndexChanged.connect(self._refresh_profiles)
        self.front_profile.currentIndexChanged.connect(self._refresh_color_default)
        self.use_gripper_camera.toggled.connect(self._update_gripper_enabled)
        if self.front_device.lineEdit() is not None:
            self.front_device.lineEdit().textChanged.connect(self._refresh_profiles)
        self.gripper_camera_source.textChanged.connect(self._update_ok_enabled)

        self._refresh_profiles()
        self._apply_recent_config(config)
        self._update_gripper_enabled()
        self._update_ok_enabled()

    def selected_config(self) -> VLAConfig:
        profile = self.current_profile()
        return replace(
            self._config,
            front_camera_serial=self._front_serial_text(),
            front_width=profile.width,
            front_height=profile.height,
            front_fps=profile.fps,
            front_color_format=self.front_color_format.currentText(),
            use_gripper_camera=self.use_gripper_camera.isChecked(),
            gripper_camera_source=self.gripper_camera_source.text().strip(),
        )

    def current_device(self) -> RealSenseDeviceInfo | None:
        index = self.front_device.currentIndex()
        if index < 0 or self.front_device.currentText() != self.front_device.itemText(index):
            return None
        data = self.front_device.currentData()
        return data if isinstance(data, RealSenseDeviceInfo) else None

    def current_profile(self) -> StreamProfile:
        data = self.front_profile.currentData()
        if isinstance(data, StreamProfile):
            return data
        return StreamProfile(640, 480, 30, ("bgr8", "rgb8"))

    def accept(self) -> None:
        error = self._validation_error()
        if error:
            QMessageBox.warning(self, "VLA Camera Setup", error)
            return
        super().accept()

    def _front_serial_text(self) -> str:
        device = self.current_device()
        if device is not None:
            return device.serial
        return self.front_device.currentText().split(" - ", 1)[0].strip()

    def _refresh_profiles(self) -> None:
        self.front_profile.blockSignals(True)
        self.front_profile.clear()
        device = self.current_device()
        profiles = list(device.profiles) if device is not None else []
        if not profiles:
            profiles = [StreamProfile(640, 480, 30, ("bgr8", "rgb8"))]
        for profile in profiles:
            self.front_profile.addItem(profile.label, profile)
        self.front_profile.blockSignals(False)
        self._refresh_color_default()
        self._update_ok_enabled()

    def _refresh_color_default(self) -> None:
        profile = self.current_profile()
        current = self.front_color_format.currentText()
        if current in profile.color_formats:
            return
        if DEFAULT_CAMERA_FORMAT in profile.color_formats:
            self.front_color_format.setCurrentText(DEFAULT_CAMERA_FORMAT)
        elif profile.color_formats:
            self.front_color_format.setCurrentText(profile.color_formats[0])

    def _apply_recent_config(self, config: VLAConfig) -> None:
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

    def _update_gripper_enabled(self) -> None:
        self.gripper_camera_source.setEnabled(self.use_gripper_camera.isChecked())
        self._update_ok_enabled()

    def _update_ok_enabled(self) -> None:
        self.ok_button.setEnabled(self._validation_error() == "")

    def _validation_error(self) -> str:
        if not self._front_serial_text():
            return "Front RealSense serial is required."
        profile = self.current_profile()
        color_format = self.front_color_format.currentText()
        if color_format not in profile.color_formats:
            return f"{profile.label} does not advertise {color_format}. Choose one of: {', '.join(profile.color_formats)}."
        if self.use_gripper_camera.isChecked() and not self.gripper_camera_source.text().strip():
            return "Gripper preview source is required when gripper preview is enabled."
        return ""
