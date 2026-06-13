from __future__ import annotations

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

from eai_learning.config import (
    CalibrationConfig,
    DEFAULT_CALIBRATION_OUTPUT_DIR,
    DEFAULT_EE_FRAME,
    DEFAULT_FOLLOWER_ID,
    DEFAULT_LEADER_ID,
    DEFAULT_MARKER_DICTIONARY,
    DEFAULT_MARKER_SIZE_M,
    DEFAULT_URDF_PATH,
)
from eai_learning.services.serial_port_service import SerialPortInfo, SerialPortService


DICTIONARY_CHOICES = [
    "auto",
    "DICT_4X4_50",
    "DICT_4X4_100",
    "DICT_5X5_50",
    "DICT_5X5_100",
    "DICT_6X6_50",
    "DICT_6X6_100",
    "DICT_APRILTAG_16h5",
    "DICT_APRILTAG_25h9",
    "DICT_APRILTAG_36h10",
    "DICT_APRILTAG_36h11",
]


class CalibrationDialog(QDialog):
    def __init__(self, recent_config: CalibrationConfig | None = None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Calibration Setup")
        recent_config = recent_config or CalibrationConfig()
        self._ports = list(SerialPortService.scan_ports())

        self.output_dir = QLineEdit(str(recent_config.output_dir or DEFAULT_CALIBRATION_OUTPUT_DIR))
        self.output_browse = QPushButton("Browse")
        self.output_browse.clicked.connect(self._browse_output_dir)

        self.follower_port = self._port_combo()
        self.leader_port = self._port_combo()
        self.follower_id = QLineEdit(recent_config.follower_id or DEFAULT_FOLLOWER_ID)
        self.leader_id = QLineEdit(recent_config.leader_id or DEFAULT_LEADER_ID)

        self.urdf_path = QLineEdit(str(recent_config.urdf_path or DEFAULT_URDF_PATH))
        self.urdf_browse = QPushButton("Browse")
        self.urdf_browse.clicked.connect(self._browse_urdf_path)
        self.ee_frame = QLineEdit(recent_config.ee_frame or DEFAULT_EE_FRAME)

        self.marker_type = QComboBox()
        self.marker_type.addItem("AprilTag/ArUco")
        self.dictionary = QComboBox()
        self.dictionary.addItems(DICTIONARY_CHOICES)
        self.dictionary.setCurrentText(recent_config.dictionary or DEFAULT_MARKER_DICTIONARY)
        self.marker_size = QLineEdit(str(recent_config.marker_size_m or DEFAULT_MARKER_SIZE_M))

        self.save_depth = QCheckBox()
        self.save_depth.setChecked(bool(recent_config.save_depth))
        self.robot_calibrate = QCheckBox()
        self.robot_calibrate.setChecked(bool(recent_config.robot_calibrate))

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setProperty("muted", True)

        self._populate_ports(self.follower_port, self._ports, preferred_index=0)
        self._populate_ports(self.leader_port, self._ports, preferred_index=1 if len(self._ports) > 1 else 0)
        self._select_port(self.follower_port, recent_config.follower_port)
        self._select_port(self.leader_port, recent_config.leader_port)
        if not self._ports:
            self.status.setText("No /dev/ttyACM* or /dev/ttyUSB* ports detected. Type a port path manually.")

        form = QFormLayout()
        form.addRow("Output/save directory", self._line_with_button(self.output_dir, self.output_browse))
        form.addRow("Follower port", self.follower_port)
        form.addRow("Follower id", self.follower_id)
        form.addRow("Leader port", self.leader_port)
        form.addRow("Leader id", self.leader_id)
        form.addRow("URDF path", self._line_with_button(self.urdf_path, self.urdf_browse))
        form.addRow("End-effector frame", self.ee_frame)
        form.addRow("Marker type", self.marker_type)
        form.addRow("Dictionary", self.dictionary)
        form.addRow("Marker size in meters", self.marker_size)
        form.addRow("Save depth", self.save_depth)
        form.addRow("Robot calibrate", self.robot_calibrate)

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
        layout.addLayout(form)
        layout.addWidget(self.status)
        layout.addLayout(button_row)

        for combo in (self.follower_port, self.leader_port):
            combo.currentIndexChanged.connect(self._update_start_enabled)
            if combo.lineEdit() is not None:
                combo.lineEdit().textChanged.connect(self._update_start_enabled)
        for line_edit in (
            self.output_dir,
            self.follower_id,
            self.leader_id,
            self.urdf_path,
            self.ee_frame,
            self.marker_size,
        ):
            line_edit.textChanged.connect(self._update_start_enabled)
        self._update_start_enabled()

    def selected_config(self) -> CalibrationConfig:
        return CalibrationConfig(
            output_dir=Path(self.output_dir.text().strip() or DEFAULT_CALIBRATION_OUTPUT_DIR),
            follower_port=self._combo_port_text(self.follower_port),
            follower_id=self.follower_id.text().strip() or DEFAULT_FOLLOWER_ID,
            leader_port=self._combo_port_text(self.leader_port),
            leader_id=self.leader_id.text().strip() or DEFAULT_LEADER_ID,
            urdf_path=Path(self.urdf_path.text().strip() or DEFAULT_URDF_PATH),
            ee_frame=self.ee_frame.text().strip() or DEFAULT_EE_FRAME,
            marker_type=self.marker_type.currentText(),
            dictionary=self.dictionary.currentText() or DEFAULT_MARKER_DICTIONARY,
            marker_size_m=float(self.marker_size.text().strip() or DEFAULT_MARKER_SIZE_M),
            save_depth=self.save_depth.isChecked(),
            robot_calibrate=self.robot_calibrate.isChecked(),
        )

    def accept(self) -> None:
        try:
            marker_size = float(self.marker_size.text().strip())
        except ValueError:
            QMessageBox.warning(self, "Calibration Setup", "Marker size must be a number in meters.")
            return
        if marker_size <= 0:
            QMessageBox.warning(self, "Calibration Setup", "Marker size must be greater than zero.")
            return
        if not self._combo_port_text(self.follower_port) or not self._combo_port_text(self.leader_port):
            QMessageBox.warning(self, "Calibration Setup", "Follower and leader ports are required.")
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
    def _combo_port_text(combo: QComboBox) -> str:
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
        selected = QFileDialog.getExistingDirectory(self, "Output Directory", self.output_dir.text())
        if selected:
            self.output_dir.setText(selected)

    def _browse_urdf_path(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(self, "URDF Path", self.urdf_path.text(), "URDF (*.urdf);;All Files (*)")
        if selected:
            self.urdf_path.setText(selected)

    def _update_start_enabled(self) -> None:
        ok = bool(
            self.output_dir.text().strip()
            and self._combo_port_text(self.follower_port)
            and self._combo_port_text(self.leader_port)
            and self.follower_id.text().strip()
            and self.leader_id.text().strip()
            and self.urdf_path.text().strip()
            and self.ee_frame.text().strip()
        )
        try:
            ok = ok and float(self.marker_size.text().strip()) > 0
        except ValueError:
            ok = False
        self.start_button.setEnabled(ok)
