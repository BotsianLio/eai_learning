from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from eai_learning.config import CameraConfig, DEFAULT_CAMERA_FORMAT
from eai_learning.services.realsense_service import RealSenseDeviceInfo, RealSenseScanResult, StreamProfile


class DP3CameraDialog(QDialog):
    def __init__(self, scan_result: RealSenseScanResult, recent_config: CameraConfig | None = None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("DP3 Camera Setup")
        self.setMinimumWidth(720)
        self._devices = list(scan_result.devices)

        self.device_combo = QComboBox()
        self.device_combo.setEditable(True)
        self.device_combo.setInsertPolicy(QComboBox.NoInsert)
        self.profile_combo = QComboBox()
        self.color_combo = QComboBox()
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setProperty("muted", True)

        for device in self._devices:
            self.device_combo.addItem(device.label, device)

        self.color_combo.addItems(["bgr8", "rgb8"])
        self.color_combo.setCurrentText(DEFAULT_CAMERA_FORMAT)

        form = QFormLayout()
        form.addRow("RealSense device", self.device_combo)
        form.addRow("Stream profile", self.profile_combo)
        form.addRow("Color format", self.color_combo)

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

        self.device_combo.currentIndexChanged.connect(self._refresh_profiles)
        self.profile_combo.currentIndexChanged.connect(self._refresh_color_default)
        if self.device_combo.lineEdit() is not None:
            self.device_combo.lineEdit().textChanged.connect(self._refresh_profiles)

        if scan_result.error:
            self.status.setText(scan_result.error)
        elif not self._devices:
            self.status.setText("No Intel RealSense devices detected.")

        self._refresh_profiles()
        self._apply_recent_config(recent_config)
        self._update_ok_enabled()

    def selected_config(self) -> CameraConfig:
        device = self.current_device()
        profile = self.current_profile()
        if profile is None:
            raise RuntimeError("No camera profile selected")
        return CameraConfig(
            serial=device.serial if device is not None else self._serial_text(),
            width=profile.width,
            height=profile.height,
            fps=profile.fps,
            color_format=self.color_combo.currentText(),
        )

    def current_device(self) -> RealSenseDeviceInfo | None:
        index = self.device_combo.currentIndex()
        if index < 0 or self.device_combo.currentText() != self.device_combo.itemText(index):
            return None
        data = self.device_combo.currentData()
        return data if isinstance(data, RealSenseDeviceInfo) else None

    def current_profile(self) -> StreamProfile | None:
        return self.profile_combo.currentData()

    def accept(self) -> None:
        profile = self.current_profile()
        color_format = self.color_combo.currentText()
        if not self._serial_text():
            QMessageBox.warning(self, "Camera Setup", "Front RealSense serial is required.")
            return
        if profile is None:
            QMessageBox.warning(self, "Camera Setup", "Select a valid RealSense stream profile.")
            return
        if color_format not in profile.color_formats:
            QMessageBox.warning(
                self,
                "Camera Setup",
                f"{profile.label} does not advertise {color_format}. Choose one of: "
                f"{', '.join(profile.color_formats)}.",
            )
            return
        super().accept()

    def _refresh_profiles(self) -> None:
        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        device = self.current_device()
        if device is not None:
            for profile in device.profiles:
                self.profile_combo.addItem(profile.label, profile)
            if not device.profiles:
                self.status.setText(f"{device.label} has no matching RGB + depth profiles.")
        if self.profile_combo.count() == 0:
            profile = StreamProfile(640, 480, 30, ("bgr8", "rgb8"))
            self.profile_combo.addItem(profile.label, profile)
        self.profile_combo.blockSignals(False)
        self._refresh_color_default()
        self._update_ok_enabled()

    def _refresh_color_default(self) -> None:
        profile = self.current_profile()
        if profile is None:
            return
        if DEFAULT_CAMERA_FORMAT in profile.color_formats:
            self.color_combo.setCurrentText(DEFAULT_CAMERA_FORMAT)
        elif profile.color_formats:
            self.color_combo.setCurrentText(profile.color_formats[0])

    def _update_ok_enabled(self) -> None:
        self.ok_button.setEnabled(bool(self._serial_text()) and self.current_profile() is not None)

    def _serial_text(self) -> str:
        device = self.current_device()
        if device is not None:
            return device.serial
        return self.device_combo.currentText().split(" - ", 1)[0].strip()

    def _apply_recent_config(self, config: CameraConfig | None) -> None:
        if config is None:
            return
        for index in range(self.device_combo.count()):
            device = self.device_combo.itemData(index)
            if device is not None and device.serial == config.serial:
                self.device_combo.setCurrentIndex(index)
                break
        for index in range(self.profile_combo.count()):
            profile = self.profile_combo.itemData(index)
            if (
                profile is not None
                and profile.width == config.width
                and profile.height == config.height
                and profile.fps == config.fps
            ):
                self.profile_combo.setCurrentIndex(index)
                break
        if config.color_format in {"bgr8", "rgb8"}:
            self.color_combo.setCurrentText(config.color_format)
