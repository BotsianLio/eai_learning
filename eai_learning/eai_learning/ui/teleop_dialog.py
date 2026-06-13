from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from eai_learning.config import DEFAULT_FOLLOWER_ID, DEFAULT_LEADER_ID, TeleopConfig
from eai_learning.services.serial_port_service import SerialPortInfo, SerialPortService


class TeleopDialog(QDialog):
    def __init__(self, recent_config: TeleopConfig | None = None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Teleoperate Setup")
        recent_config = recent_config or TeleopConfig(follower_port="", leader_port="")
        self._ports = list(SerialPortService.scan_ports())

        self.follower_port = self._port_combo()
        self.leader_port = self._port_combo()
        self.follower_id = QLineEdit(recent_config.follower_id or DEFAULT_FOLLOWER_ID)
        self.leader_id = QLineEdit(recent_config.leader_id or DEFAULT_LEADER_ID)
        self.calibrate_follower = QCheckBox()
        self.calibrate_leader = QCheckBox()
        self.calibrate_follower.setChecked(recent_config.calibrate_follower)
        self.calibrate_leader.setChecked(recent_config.calibrate_leader)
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
        form.addRow("Follower port", self.follower_port)
        form.addRow("Follower id", self.follower_id)
        form.addRow("Leader port", self.leader_port)
        form.addRow("Leader id", self.leader_id)
        form.addRow("Calibrate follower", self.calibrate_follower)
        form.addRow("Calibrate leader", self.calibrate_leader)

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
        for line_edit in (self.follower_id, self.leader_id):
            line_edit.textChanged.connect(self._update_start_enabled)
        self._update_start_enabled()

    def selected_config(self) -> TeleopConfig:
        return TeleopConfig(
            follower_port=self._combo_port_text(self.follower_port),
            follower_id=self.follower_id.text().strip() or DEFAULT_FOLLOWER_ID,
            leader_port=self._combo_port_text(self.leader_port),
            leader_id=self.leader_id.text().strip() or DEFAULT_LEADER_ID,
            calibrate_follower=self.calibrate_follower.isChecked(),
            calibrate_leader=self.calibrate_leader.isChecked(),
        )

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

    def _update_start_enabled(self) -> None:
        ok = bool(
            self._combo_port_text(self.follower_port)
            and self._combo_port_text(self.leader_port)
            and self.follower_id.text().strip()
            and self.leader_id.text().strip()
        )
        self.start_button.setEnabled(ok)
