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
    DEFAULT_FOLLOWER_ID,
    DEFAULT_LEADER_ID,
    RecordConfig,
    WORKSPACE_ROOT,
)
from eai_learning.services.serial_port_service import SerialPortInfo, SerialPortService


class RecordDialog(QDialog):
    def __init__(self, config: RecordConfig, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Record Setup")
        self.setMinimumWidth(980)
        self._config = config
        self._ports = list(SerialPortService.scan_ports())
        self._last_dataset_root_text = str(config.dataset_root)
        self._overwrite_dataset = False

        self.follower_port = self._port_combo()
        self.leader_port = self._port_combo()
        self.follower_id = QLineEdit(config.follower_id or DEFAULT_FOLLOWER_ID)
        self.leader_id = QLineEdit(config.leader_id or DEFAULT_LEADER_ID)
        self._populate_ports(self.follower_port, self._ports, preferred_index=0)
        self._populate_ports(self.leader_port, self._ports, preferred_index=1 if len(self._ports) > 1 else 0)
        self._select_port(self.follower_port, config.follower_port)
        self._select_port(self.leader_port, config.leader_port)

        self.camera_serial = QLineEdit(config.camera_serial)
        self.width = QLineEdit(str(config.width))
        self.height = QLineEdit(str(config.height))
        self.camera_fps = QLineEdit(str(config.camera_fps))
        self.color_format = QComboBox()
        self.color_format.addItems(["bgr8", "rgb8"])
        self.color_format.setCurrentText(config.color_format)

        self.dataset_root = QLineEdit(str(config.dataset_root))
        self.dataset_root_browse = QPushButton("Browse")
        self.dataset_root_browse.clicked.connect(self._browse_dataset_root)
        self.num_episodes = QLineEdit(str(config.num_episodes))
        self.episode_time_s = QLineEdit(str(config.episode_time_s))
        self.reset_time_s = QLineEdit(str(config.reset_time_s))
        self.dataset_fps = QLineEdit(str(config.dataset_fps))
        self.task = QLineEdit(config.task)

        self.urdf_path = QLineEdit(str(config.urdf_path))
        self.urdf_browse = QPushButton("Browse")
        self.urdf_browse.clicked.connect(self._browse_urdf)
        self.ee_frame = QLineEdit(config.ee_frame)
        self.robot_calibrate = QCheckBox()
        self.teleop_calibrate = QCheckBox()
        self.robot_calibrate.setChecked(config.robot_calibrate)
        self.teleop_calibrate.setChecked(config.teleop_calibrate)

        self.lerobot_enabled = QCheckBox()
        self.lerobot_enabled.setChecked(config.lerobot_enabled)
        self.lerobot_root = QLineEdit(str(config.lerobot_root))
        self.lerobot_root_browse = QPushButton("Browse")
        self.lerobot_root_browse.clicked.connect(self._browse_lerobot_root)
        self.use_videos = QCheckBox()
        self.use_videos.setChecked(config.use_videos)

        left_form = QFormLayout()
        left_form.addRow("Follower port", self.follower_port)
        left_form.addRow("Follower id", self.follower_id)
        left_form.addRow("Leader port", self.leader_port)
        left_form.addRow("Leader id", self.leader_id)
        left_form.addRow("Camera serial", self.camera_serial)
        left_form.addRow("Camera width", self.width)
        left_form.addRow("Camera height", self.height)
        left_form.addRow("Camera fps", self.camera_fps)
        left_form.addRow("Color format", self.color_format)
        left_form.addRow("URDF path", self._line_with_button(self.urdf_path, self.urdf_browse))
        left_form.addRow("End-effector frame", self.ee_frame)
        left_form.addRow("Robot calibrate", self.robot_calibrate)
        left_form.addRow("Teleop calibrate", self.teleop_calibrate)

        right_form = QFormLayout()
        right_form.addRow("Dataset root", self._line_with_button(self.dataset_root, self.dataset_root_browse))
        right_form.addRow("Number of episodes", self.num_episodes)
        right_form.addRow("Episode time seconds", self.episode_time_s)
        right_form.addRow("Reset time seconds", self.reset_time_s)
        right_form.addRow("Dataset fps", self.dataset_fps)
        right_form.addRow("Task text", self.task)
        right_form.addRow("Also write LeRobot/DP RGB dataset", self.lerobot_enabled)
        right_form.addRow("LeRobot root", self._line_with_button(self.lerobot_root, self.lerobot_root_browse))
        right_form.addRow("Use videos", self.use_videos)

        forms = QHBoxLayout()
        forms.addLayout(left_form, 1)
        forms.addSpacing(18)
        forms.addLayout(right_form, 1)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setProperty("muted", True)
        if not self._ports:
            self.status.setText("No /dev/ttyACM* or /dev/ttyUSB* ports detected. Type port paths manually.")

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

        for combo in (self.follower_port, self.leader_port):
            combo.currentIndexChanged.connect(self._update_start_enabled)
            if combo.lineEdit() is not None:
                combo.lineEdit().textChanged.connect(self._update_start_enabled)
        for edit in (
            self.follower_id,
            self.leader_id,
            self.camera_serial,
            self.width,
            self.height,
            self.camera_fps,
            self.dataset_root,
            self.num_episodes,
            self.episode_time_s,
            self.reset_time_s,
            self.dataset_fps,
            self.task,
            self.urdf_path,
            self.ee_frame,
            self.lerobot_root,
        ):
            edit.textChanged.connect(self._update_start_enabled)
        self.dataset_root.textChanged.connect(self._dataset_root_changed)
        self.lerobot_enabled.toggled.connect(self._update_lerobot_enabled)
        self._update_lerobot_enabled()
        self._update_start_enabled()

    def selected_config(self) -> RecordConfig:
        return RecordConfig(
            follower_port=self._combo_port_text(self.follower_port),
            follower_id=self.follower_id.text().strip(),
            leader_port=self._combo_port_text(self.leader_port),
            leader_id=self.leader_id.text().strip(),
            camera_serial=self.camera_serial.text().strip(),
            width=int(self.width.text().strip()),
            height=int(self.height.text().strip()),
            camera_fps=int(self.camera_fps.text().strip()),
            color_format=self.color_format.currentText(),
            dataset_root=Path(self.dataset_root.text().strip()).expanduser(),
            num_episodes=int(self.num_episodes.text().strip()),
            episode_time_s=float(self.episode_time_s.text().strip()),
            reset_time_s=float(self.reset_time_s.text().strip()),
            dataset_fps=float(self.dataset_fps.text().strip()),
            task=self.task.text().strip(),
            urdf_path=Path(self.urdf_path.text().strip()).expanduser(),
            ee_frame=self.ee_frame.text().strip(),
            robot_calibrate=self.robot_calibrate.isChecked(),
            teleop_calibrate=self.teleop_calibrate.isChecked(),
            lerobot_enabled=self.lerobot_enabled.isChecked(),
            lerobot_root=Path(self.lerobot_root.text().strip()).expanduser(),
            use_videos=self.use_videos.isChecked(),
            overwrite_dataset=self._overwrite_dataset,
        )

    def accept(self) -> None:
        self._overwrite_dataset = False
        error = self._validation_error(check_files=True)
        if error:
            QMessageBox.warning(self, "Record Setup", error)
            return
        dataset_root = Path(self.dataset_root.text().strip()).expanduser()
        if dataset_root.exists():
            overwrite = self._confirm_dataset_overwrite(dataset_root)
            if not overwrite:
                return
            self._overwrite_dataset = True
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

    def _browse_dataset_root(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "Dataset Root", self.dataset_root.text())
        if selected:
            self.dataset_root.setText(selected)

    def _browse_lerobot_root(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "LeRobot Root", self.lerobot_root.text())
        if selected:
            self.lerobot_root.setText(selected)

    def _browse_urdf(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "URDF Path",
            self.urdf_path.text(),
            "URDF files (*.urdf);;All Files (*)",
        )
        if selected:
            self.urdf_path.setText(selected)

    def _dataset_root_changed(self, text: str) -> None:
        old_default = Path(self._last_dataset_root_text).expanduser() / "lerobot_v3"
        current_lerobot = Path(self.lerobot_root.text().strip()).expanduser()
        if current_lerobot == old_default:
            self.lerobot_root.setText(str(Path(text).expanduser() / "lerobot_v3"))
        self._last_dataset_root_text = text
        self._update_start_enabled()

    def _update_lerobot_enabled(self, *_args) -> None:
        enabled = self.lerobot_enabled.isChecked()
        self.lerobot_root.setEnabled(enabled)
        self.lerobot_root_browse.setEnabled(enabled)
        self.use_videos.setEnabled(enabled)
        self._update_start_enabled()

    def _update_start_enabled(self, *_args) -> None:
        self.start_button.setEnabled(self._validation_error(check_files=False) == "")

    def _validation_error(self, check_files: bool) -> str:
        try:
            width = int(self.width.text().strip())
            height = int(self.height.text().strip())
            camera_fps = int(self.camera_fps.text().strip())
            num_episodes = int(self.num_episodes.text().strip())
            episode_time_s = float(self.episode_time_s.text().strip())
            reset_time_s = float(self.reset_time_s.text().strip())
            dataset_fps = float(self.dataset_fps.text().strip())
        except ValueError:
            return "Camera, episode, reset, and FPS fields must be valid numbers."

        if not self._combo_port_text(self.follower_port):
            return "Follower port is required."
        if not self.follower_id.text().strip():
            return "Follower id is required."
        if not self._combo_port_text(self.leader_port):
            return "Leader port is required."
        if not self.leader_id.text().strip():
            return "Leader id is required."
        if not self.camera_serial.text().strip():
            return "Camera serial is required."
        if width <= 0 or height <= 0 or camera_fps <= 0:
            return "Camera width, height, and FPS must be positive."
        if not self.dataset_root.text().strip():
            return "Dataset root is required."
        if num_episodes <= 0:
            return "Number of episodes must be greater than 0."
        if episode_time_s <= 0:
            return "Episode time must be greater than 0."
        if reset_time_s < 0:
            return "Reset time must be 0 or greater."
        if dataset_fps <= 0:
            return "Dataset FPS must be greater than 0."
        if not self.task.text().strip():
            return "Task text is required."
        if not self.urdf_path.text().strip():
            return "URDF path is required."
        if not self.ee_frame.text().strip():
            return "End-effector frame is required."
        if self.lerobot_enabled.isChecked() and not self.lerobot_root.text().strip():
            return "LeRobot root is required when LeRobot/DP RGB output is enabled."

        if check_files:
            dataset_root = Path(self.dataset_root.text().strip()).expanduser()
            if dataset_root.exists() and not dataset_root.is_dir():
                return f"Dataset root is not a directory: {dataset_root}"
            if not dataset_root.exists():
                try:
                    dataset_root.parent.mkdir(parents=True, exist_ok=True)
                except Exception as exc:
                    return f"Dataset root parent is not creatable: {dataset_root.parent}. Details: {exc}"

            urdf_path = _resolve_workspace_path(Path(self.urdf_path.text().strip()).expanduser())
            if not urdf_path.exists():
                return f"URDF path does not exist: {urdf_path}"

            if self.lerobot_enabled.isChecked():
                lerobot_root = Path(self.lerobot_root.text().strip()).expanduser()
                if lerobot_root.exists():
                    if not lerobot_root.is_dir():
                        return f"LeRobot root exists but is not a directory: {lerobot_root}"
                    if any(lerobot_root.iterdir()) and not _path_is_relative_to(lerobot_root, dataset_root):
                        return (
                            f"LeRobot root already contains files: {lerobot_root}. "
                            "Choose a new local folder or disable LeRobot/DP RGB output."
                        )
                else:
                    try:
                        lerobot_root.parent.mkdir(parents=True, exist_ok=True)
                    except Exception as exc:
                        return f"LeRobot root parent is not creatable: {lerobot_root.parent}. Details: {exc}"
        return ""

    def _confirm_dataset_overwrite(self, dataset_root: Path) -> bool:
        message = QMessageBox(self)
        message.setIcon(QMessageBox.Warning)
        message.setWindowTitle("Overwrite Dataset?")
        message.setText(f"Dataset root already exists:\n{dataset_root}")
        message.setInformativeText(
            "Cancel keeps the existing dataset unchanged. "
            "Overwrite deletes this dataset folder before recording starts."
        )
        cancel_button = message.addButton("Cancel", QMessageBox.RejectRole)
        overwrite_button = message.addButton("Overwrite", QMessageBox.DestructiveRole)
        message.setDefaultButton(cancel_button)
        message.exec()
        return message.clickedButton() is overwrite_button


def _resolve_workspace_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return WORKSPACE_ROOT / path


def _path_is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except Exception:
        return False
