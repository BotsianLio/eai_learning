from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from eai_learning.config import DEFAULT_FOLLOWER_ID, RunPolicyConfig, WORKSPACE_ROOT
from eai_learning.services.serial_port_service import SerialPortInfo, SerialPortService


SAMPLE_METHODS = ["random", "voxel-average"]


class RunPolicyDialog(QDialog):
    def __init__(self, config: RunPolicyConfig, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Run Policy Setup")
        self.setMinimumWidth(1080)
        self._ports = list(SerialPortService.scan_ports())

        self.checkpoint_path = QLineEdit(str(config.checkpoint_path))
        self.checkpoint_browse = QPushButton("Browse")
        self.checkpoint_browse.clicked.connect(self._browse_checkpoint)
        self.dp3_root = QLineEdit(str(config.dp3_root))
        self.dp3_root_browse = QPushButton("Browse")
        self.dp3_root_browse.clicked.connect(self._browse_dp3_root)

        self.follower_port = self._port_combo()
        self._populate_ports(self.follower_port, self._ports, preferred_index=0)
        self._select_port(self.follower_port, config.follower_port)
        self.follower_id = QLineEdit(config.follower_id or DEFAULT_FOLLOWER_ID)
        self.robot_calibrate = QCheckBox()
        self.robot_calibrate.setChecked(config.robot_calibrate)

        self.camera_serial = QLineEdit(config.camera_serial)
        self.width = QLineEdit(str(config.width))
        self.height = QLineEdit(str(config.height))
        self.camera_fps = QLineEdit(str(config.camera_fps))
        self.color_format = QComboBox()
        self.color_format.addItems(["bgr8", "rgb8"])
        self.color_format.setCurrentText(config.color_format)

        self.extrinsics_path = QLineEdit(str(config.extrinsics_path))
        self.extrinsics_browse = QPushButton("Browse")
        self.extrinsics_browse.clicked.connect(self._browse_extrinsics)
        self.num_points = QLineEdit(str(config.num_points))
        self.min_depth = QLineEdit(str(config.min_depth))
        self.max_depth = QLineEdit(str(config.max_depth))
        self.stride = QLineEdit(str(config.stride))

        self.workspace_enabled = QCheckBox()
        self.workspace_enabled.setChecked(config.workspace_enabled)
        self.workspace_edits = [QLineEdit(str(value)) for value in config.workspace]

        self.sample_method = QComboBox()
        self.sample_method.addItems(SAMPLE_METHODS)
        self.sample_method.setCurrentText(config.sample_method if config.sample_method in SAMPLE_METHODS else "voxel-average")
        self.voxel_size = QLineEdit(str(config.voxel_size))
        self.control_fps = QLineEdit(str(config.control_fps))
        self.duration_s = QLineEdit(str(config.duration_s))
        self.num_policy_episodes = QLineEdit(str(config.num_policy_episodes))
        self.device = QLineEdit(config.device)
        self.num_inference_steps = QLineEdit(str(config.num_inference_steps))
        self.max_action_delta = QLineEdit(str(config.max_action_delta))
        self.dry_run = QCheckBox()
        self.dry_run.setChecked(config.dry_run)

        left_form = QFormLayout()
        left_form.addRow("Checkpoint path", self._line_with_button(self.checkpoint_path, self.checkpoint_browse))
        left_form.addRow("DP3 root", self._line_with_button(self.dp3_root, self.dp3_root_browse))
        left_form.addRow("Follower port", self.follower_port)
        left_form.addRow("Follower id", self.follower_id)
        left_form.addRow("Robot calibrate", self.robot_calibrate)
        left_form.addRow("Camera serial", self.camera_serial)
        left_form.addRow("Camera width", self.width)
        left_form.addRow("Camera height", self.height)
        left_form.addRow("Camera fps", self.camera_fps)
        left_form.addRow("Color format", self.color_format)
        left_form.addRow("Extrinsics path", self._line_with_button(self.extrinsics_path, self.extrinsics_browse))

        right_form = QFormLayout()
        right_form.addRow("Num points", self.num_points)
        right_form.addRow("Min depth", self.min_depth)
        right_form.addRow("Max depth", self.max_depth)
        right_form.addRow("Stride", self.stride)
        right_form.addRow("Enable workspace crop", self.workspace_enabled)
        right_form.addRow("Workspace crop", self._workspace_grid())
        right_form.addRow("Sample method", self.sample_method)
        right_form.addRow("Voxel size", self.voxel_size)
        right_form.addRow("Control FPS", self.control_fps)
        right_form.addRow("Duration seconds", self.duration_s)
        right_form.addRow("Number of policy episodes", self.num_policy_episodes)
        right_form.addRow("Device", self.device)
        right_form.addRow("Num inference steps", self.num_inference_steps)
        right_form.addRow("Max action delta", self.max_action_delta)
        right_form.addRow("Dry run", self.dry_run)

        forms = QHBoxLayout()
        forms.addLayout(left_form, 1)
        forms.addSpacing(18)
        forms.addLayout(right_form, 1)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setProperty("muted", True)
        if not self._ports:
            self.status.setText("No /dev/ttyACM* or /dev/ttyUSB* ports detected. Type a port path manually.")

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
        layout.addWidget(self.status)
        layout.addLayout(button_row)

        self.workspace_enabled.toggled.connect(self._update_workspace_enabled)
        self.sample_method.currentTextChanged.connect(self._update_sample_method)
        self.dry_run.toggled.connect(self._update_start_enabled)
        self.follower_port.currentIndexChanged.connect(self._update_start_enabled)
        if self.follower_port.lineEdit() is not None:
            self.follower_port.lineEdit().textChanged.connect(self._update_start_enabled)
        for edit in (
            self.checkpoint_path,
            self.dp3_root,
            self.follower_id,
            self.camera_serial,
            self.width,
            self.height,
            self.camera_fps,
            self.extrinsics_path,
            self.num_points,
            self.min_depth,
            self.max_depth,
            self.stride,
            self.voxel_size,
            self.control_fps,
            self.duration_s,
            self.num_policy_episodes,
            self.device,
            self.num_inference_steps,
            self.max_action_delta,
            *self.workspace_edits,
        ):
            edit.textChanged.connect(self._update_start_enabled)
        self._update_workspace_enabled()
        self._update_sample_method()
        self._update_start_enabled()

    def selected_config(self) -> RunPolicyConfig:
        workspace = tuple(float(edit.text().strip()) for edit in self.workspace_edits)
        return RunPolicyConfig(
            checkpoint_path=Path(self.checkpoint_path.text().strip()).expanduser(),
            dp3_root=Path(self.dp3_root.text().strip()).expanduser(),
            follower_port=self._combo_port_text(self.follower_port),
            follower_id=self.follower_id.text().strip(),
            robot_calibrate=self.robot_calibrate.isChecked(),
            camera_serial=self.camera_serial.text().strip(),
            width=int(self.width.text().strip()),
            height=int(self.height.text().strip()),
            camera_fps=int(self.camera_fps.text().strip()),
            color_format=self.color_format.currentText(),
            extrinsics_path=Path(self.extrinsics_path.text().strip()).expanduser(),
            num_points=int(self.num_points.text().strip()),
            min_depth=float(self.min_depth.text().strip()),
            max_depth=float(self.max_depth.text().strip()),
            stride=int(self.stride.text().strip()),
            workspace_enabled=self.workspace_enabled.isChecked(),
            workspace=workspace,  # type: ignore[arg-type]
            sample_method=self.sample_method.currentText(),
            voxel_size=float(self.voxel_size.text().strip()),
            control_fps=float(self.control_fps.text().strip()),
            duration_s=float(self.duration_s.text().strip()),
            num_policy_episodes=int(self.num_policy_episodes.text().strip()),
            device=self.device.text().strip(),
            num_inference_steps=int(self.num_inference_steps.text().strip()),
            max_action_delta=float(self.max_action_delta.text().strip()),
            dry_run=self.dry_run.isChecked(),
        )

    def accept(self) -> None:
        error = self._validation_error(check_files=True)
        if error:
            QMessageBox.warning(self, "Run Policy Setup", error)
            return
        if not self.dry_run.isChecked():
            message = QMessageBox(self)
            message.setIcon(QMessageBox.Warning)
            message.setWindowTitle("Run Real Robot Policy?")
            message.setText("This will send actions to the robot. Keep emergency stop ready.")
            cancel_button = message.addButton("Cancel", QMessageBox.RejectRole)
            start_button = message.addButton("Start Real Policy", QMessageBox.DestructiveRole)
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

    def _workspace_grid(self) -> QGridLayout:
        labels = ["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"]
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        for index, label in enumerate(labels):
            grid.addWidget(QLabel(label), 0, index)
            grid.addWidget(self.workspace_edits[index], 1, index)
        return grid

    def _browse_checkpoint(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Checkpoint Path",
            self.checkpoint_path.text(),
            "Checkpoint files (*.ckpt *.pt *.pth);;All Files (*)",
        )
        if selected:
            self.checkpoint_path.setText(selected)

    def _browse_dp3_root(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "DP3 Root", self.dp3_root.text())
        if selected:
            self.dp3_root.setText(selected)

    def _browse_extrinsics(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Extrinsics Path",
            self.extrinsics_path.text(),
            "NumPy files (*.npy);;JSON files (*.json);;All Files (*)",
        )
        if selected:
            self.extrinsics_path.setText(selected)

    def _update_workspace_enabled(self, *_args) -> None:
        enabled = self.workspace_enabled.isChecked()
        for edit in self.workspace_edits:
            edit.setEnabled(enabled)
        self._update_start_enabled()

    def _update_sample_method(self, *_args) -> None:
        self.voxel_size.setEnabled(self.sample_method.currentText() == "voxel-average")
        self._update_start_enabled()

    def _update_start_enabled(self, *_args) -> None:
        error = self._validation_error(check_files=False)
        self.status.setText(error)
        self.start_button.setEnabled(error == "")

    def _validation_error(self, check_files: bool) -> str:
        if not self.checkpoint_path.text().strip():
            return "Checkpoint path is required."
        if not self.dp3_root.text().strip():
            return "DP3 root is required."
        if not self._combo_port_text(self.follower_port):
            return "Follower port is required."
        if not self.follower_id.text().strip():
            return "Follower id is required."
        if not self.camera_serial.text().strip():
            return "Camera serial is required."
        if not self.extrinsics_path.text().strip():
            return "Extrinsics path is required."
        if not self.device.text().strip():
            return "Device is required."

        try:
            width = int(self.width.text().strip())
            height = int(self.height.text().strip())
            camera_fps = int(self.camera_fps.text().strip())
            num_points = int(self.num_points.text().strip())
            min_depth = float(self.min_depth.text().strip())
            max_depth = float(self.max_depth.text().strip())
            stride = int(self.stride.text().strip())
            voxel_size = float(self.voxel_size.text().strip())
            control_fps = float(self.control_fps.text().strip())
            duration_s = float(self.duration_s.text().strip())
            num_policy_episodes = int(self.num_policy_episodes.text().strip())
            num_inference_steps = int(self.num_inference_steps.text().strip())
            max_action_delta = float(self.max_action_delta.text().strip())
        except ValueError:
            return "Numeric policy fields must be valid numbers."

        if width <= 0 or height <= 0 or camera_fps <= 0:
            return "Camera width, height, and FPS must be positive."
        if num_points <= 0:
            return "Num points must be greater than 0."
        if min_depth <= 0:
            return "Min depth must be greater than 0."
        if max_depth <= min_depth:
            return "Max depth must be greater than min depth."
        if stride < 1:
            return "Stride must be at least 1."
        if self.sample_method.currentText() not in SAMPLE_METHODS:
            return "Sample method must be random or voxel-average."
        if voxel_size <= 0:
            return "Voxel size must be greater than 0."
        if control_fps <= 0:
            return "Control FPS must be greater than 0."
        if duration_s <= 0:
            return "Duration seconds must be greater than 0."
        if num_policy_episodes <= 0:
            return "Number of policy episodes must be greater than 0."
        if num_inference_steps <= 0:
            return "Num inference steps must be greater than 0."
        if max_action_delta <= 0:
            return "Max action delta must be greater than 0."

        if self.workspace_enabled.isChecked():
            try:
                xmin, xmax, ymin, ymax, zmin, zmax = [float(edit.text().strip()) for edit in self.workspace_edits]
            except ValueError:
                return "Workspace crop values must be valid floats."
            if xmin >= xmax:
                return "Workspace xmin must be less than xmax."
            if ymin >= ymax:
                return "Workspace ymin must be less than ymax."
            if zmin >= zmax:
                return "Workspace zmin must be less than zmax."

        if check_files:
            checkpoint = _resolve_workspace_path(Path(self.checkpoint_path.text().strip()).expanduser())
            dp3_root = _resolve_workspace_path(Path(self.dp3_root.text().strip()).expanduser())
            extrinsics = _resolve_workspace_path(Path(self.extrinsics_path.text().strip()).expanduser())
            if not checkpoint.exists():
                return f"Checkpoint path does not exist: {checkpoint}"
            if not dp3_root.exists():
                return f"DP3 root does not exist: {dp3_root}"
            if not ((dp3_root / "diffusion_policy_3d").exists() or (dp3_root / "3D-Diffusion-Policy" / "diffusion_policy_3d").exists()):
                return f"DP3 root must contain diffusion_policy_3d package: {dp3_root}"
            if not extrinsics.exists():
                return f"Extrinsics path does not exist: {extrinsics}"
        return ""


def _resolve_workspace_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return WORKSPACE_ROOT / path
