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

from eai_learning.config import PointCloudConfig


SOLVE_METHODS = ["park", "tsai", "horaud", "andreff", "daniilidis"]


class PointCloudDialog(QDialog):
    def __init__(self, config: PointCloudConfig, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Point Cloud Setup")
        self._config = config

        self.camera_serial = QLineEdit(config.camera_serial)
        self.width = QLineEdit(str(config.width))
        self.height = QLineEdit(str(config.height))
        self.fps = QLineEdit(str(config.fps))
        self.color_format = QComboBox()
        self.color_format.addItems(["bgr8", "rgb8"])
        self.color_format.setCurrentText(config.color_format)

        self.data_dir = QLineEdit(str(config.data_dir))
        self._last_data_dir_text = str(config.data_dir)
        self.data_dir_browse = QPushButton("Browse")
        self.data_dir_browse.clicked.connect(self._browse_data_dir)

        self.run_solve_first = QCheckBox()
        self.run_solve_first.setChecked(config.run_solve_first)
        self.solve_method = QComboBox()
        self.solve_method.addItems(SOLVE_METHODS)
        self.solve_method.setCurrentText(config.solve_method if config.solve_method in SOLVE_METHODS else "park")

        self.extrinsics_path = QLineEdit(str(config.extrinsics_path))
        self.extrinsics_browse = QPushButton("Browse")
        self.extrinsics_browse.clicked.connect(self._browse_extrinsics)

        self.out_dir = QLineEdit(str(config.out_dir))
        self.out_dir_browse = QPushButton("Browse")
        self.out_dir_browse.clicked.connect(self._browse_out_dir)

        self.min_depth = QLineEdit(str(config.min_depth))
        self.max_depth = QLineEdit(str(config.max_depth))
        self.stride = QLineEdit(str(config.stride))
        self.num_points = QLineEdit(str(config.num_points))

        self.workspace_enabled = QCheckBox()
        self.workspace_enabled.setChecked(config.workspace_enabled)
        self.workspace_edits = [QLineEdit(str(value)) for value in config.workspace]

        self.viewer_port = QLineEdit(str(config.viewer_port))
        self.open_browser = QCheckBox()
        self.open_browser.setChecked(config.open_browser)

        form = QFormLayout()
        form.addRow("Camera serial", self.camera_serial)
        form.addRow("Width", self.width)
        form.addRow("Height", self.height)
        form.addRow("FPS", self.fps)
        form.addRow("Color format", self.color_format)
        form.addRow("Calibration data dir", self._line_with_button(self.data_dir, self.data_dir_browse))
        form.addRow("Run solve first", self.run_solve_first)
        form.addRow("Solve method", self.solve_method)
        form.addRow("Extrinsics path", self._line_with_button(self.extrinsics_path, self.extrinsics_browse))
        form.addRow("Output dir", self._line_with_button(self.out_dir, self.out_dir_browse))
        form.addRow("Min depth", self.min_depth)
        form.addRow("Max depth", self.max_depth)
        form.addRow("Stride", self.stride)
        form.addRow("Num points", self.num_points)
        form.addRow("Enable workspace crop", self.workspace_enabled)
        form.addRow("Workspace crop", self._workspace_grid())
        form.addRow("Viewer port", self.viewer_port)
        form.addRow("Open browser", self.open_browser)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setProperty("muted", True)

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

        self.run_solve_first.toggled.connect(self._update_start_enabled)
        self.workspace_enabled.toggled.connect(self._update_workspace_enabled)
        self.data_dir.textChanged.connect(self._data_dir_changed)
        for edit in [
            self.camera_serial,
            self.width,
            self.height,
            self.fps,
            self.extrinsics_path,
            self.out_dir,
            self.min_depth,
            self.max_depth,
            self.stride,
            self.num_points,
            self.viewer_port,
            *self.workspace_edits,
        ]:
            edit.textChanged.connect(self._update_start_enabled)
        self._update_workspace_enabled()
        self._update_start_enabled()

    def selected_config(self) -> PointCloudConfig:
        workspace = tuple(float(edit.text().strip()) for edit in self.workspace_edits)
        return PointCloudConfig(
            camera_serial=self.camera_serial.text().strip(),
            width=int(self.width.text().strip()),
            height=int(self.height.text().strip()),
            fps=int(self.fps.text().strip()),
            color_format=self.color_format.currentText(),
            data_dir=Path(self.data_dir.text().strip()).expanduser(),
            run_solve_first=self.run_solve_first.isChecked(),
            solve_method=self.solve_method.currentText(),
            extrinsics_path=Path(self.extrinsics_path.text().strip()).expanduser(),
            out_dir=Path(self.out_dir.text().strip()).expanduser(),
            min_depth=float(self.min_depth.text().strip()),
            max_depth=float(self.max_depth.text().strip()),
            stride=int(self.stride.text().strip()),
            num_points=int(self.num_points.text().strip()),
            workspace=workspace,  # type: ignore[arg-type]
            workspace_enabled=self.workspace_enabled.isChecked(),
            viewer_port=int(self.viewer_port.text().strip()),
            viewer_title=self._config.viewer_title,
            open_browser=self.open_browser.isChecked(),
        )

    def accept(self) -> None:
        error = self._validation_error()
        if error:
            QMessageBox.warning(self, "Point Cloud Setup", error)
            return
        super().accept()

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

    def _browse_data_dir(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "Calibration Data Directory", self.data_dir.text())
        if selected:
            self.data_dir.setText(selected)
            self.extrinsics_path.setText(str(Path(selected) / "eye_to_hand_extrinsics.base_T_camera.npy"))
            self._last_data_dir_text = selected

    def _browse_extrinsics(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Extrinsics Path",
            self.extrinsics_path.text(),
            "NumPy files (*.npy);;All Files (*)",
        )
        if selected:
            self.extrinsics_path.setText(selected)

    def _browse_out_dir(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "Output Directory", self.out_dir.text())
        if selected:
            self.out_dir.setText(selected)

    def _update_workspace_enabled(self, *_args) -> None:
        enabled = self.workspace_enabled.isChecked()
        for edit in self.workspace_edits:
            edit.setEnabled(enabled)
        self._update_start_enabled()

    def _data_dir_changed(self, text: str) -> None:
        old_default = Path(self._last_data_dir_text).expanduser() / "eye_to_hand_extrinsics.base_T_camera.npy"
        current_ext = Path(self.extrinsics_path.text().strip()).expanduser()
        if current_ext == old_default:
            self.extrinsics_path.setText(str(Path(text).expanduser() / "eye_to_hand_extrinsics.base_T_camera.npy"))
        self._last_data_dir_text = text
        self._update_start_enabled()

    def _update_start_enabled(self, *_args) -> None:
        self.start_button.setEnabled(self._validation_error(check_files=False) == "")

    def _validation_error(self, check_files: bool = True) -> str:
        try:
            width = int(self.width.text().strip())
            height = int(self.height.text().strip())
            fps = int(self.fps.text().strip())
            min_depth = float(self.min_depth.text().strip())
            max_depth = float(self.max_depth.text().strip())
            stride = int(self.stride.text().strip())
            num_points = int(self.num_points.text().strip())
            viewer_port = int(self.viewer_port.text().strip())
        except ValueError:
            return "Camera and point-cloud numeric fields must be valid numbers."

        if not self.camera_serial.text().strip():
            return "Camera serial is required."
        if width <= 0 or height <= 0 or fps <= 0:
            return "Width, height, and FPS must be positive."
        if min_depth <= 0:
            return "Min depth must be greater than 0."
        if max_depth <= min_depth:
            return "Max depth must be greater than min depth."
        if stride < 1:
            return "Stride must be at least 1."
        if num_points <= 0:
            return "Num points must be greater than 0."
        if not 1024 <= viewer_port <= 65535:
            return "Viewer port must be between 1024 and 65535."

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
            data_dir = Path(self.data_dir.text().strip()).expanduser()
            extrinsics_path = Path(self.extrinsics_path.text().strip()).expanduser()
            if self.run_solve_first.isChecked():
                if not data_dir.exists():
                    return f"Calibration data dir does not exist: {data_dir}"
                if not (data_dir / "captures.json").exists():
                    return f"captures.json missing: {data_dir / 'captures.json'}"
                if not (data_dir / "target2cam_result.json").exists():
                    return f"target2cam_result.json missing: {data_dir / 'target2cam_result.json'}"
            elif not extrinsics_path.exists():
                return f"Extrinsics path does not exist: {extrinsics_path}"

        if not self.data_dir.text().strip():
            return "Calibration data dir is required."
        if not self.extrinsics_path.text().strip():
            return "Extrinsics path is required."
        if not self.out_dir.text().strip():
            return "Output dir is required."
        return ""
