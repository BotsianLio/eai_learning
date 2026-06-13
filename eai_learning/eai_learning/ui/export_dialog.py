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

from eai_learning.config import ExportConfig, WORKSPACE_ROOT


SAMPLE_METHODS = ["random", "voxel-average"]


class ExportDialog(QDialog):
    def __init__(self, config: ExportConfig, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export Setup")
        self.setMinimumWidth(860)
        self._last_raw_dir_text = str(config.raw_dir)

        self.raw_dir = QLineEdit(str(config.raw_dir))
        self.raw_dir_browse = QPushButton("Browse")
        self.raw_dir_browse.clicked.connect(self._browse_raw_dir)

        self.output_zarr_path = QLineEdit(str(config.output_zarr_path))
        self.output_browse = QPushButton("Browse")
        self.output_browse.clicked.connect(self._browse_output)

        self.extrinsics_path = QLineEdit(str(config.extrinsics_path))
        self.extrinsics_browse = QPushButton("Browse")
        self.extrinsics_browse.clicked.connect(self._browse_extrinsics)

        self.num_points = QLineEdit(str(config.num_points))
        self.stride = QLineEdit(str(config.stride))
        self.min_depth = QLineEdit(str(config.min_depth))
        self.max_depth = QLineEdit(str(config.max_depth))
        self.sample_method = QComboBox()
        self.sample_method.addItems(SAMPLE_METHODS)
        self.sample_method.setCurrentText(config.sample_method if config.sample_method in SAMPLE_METHODS else "random")
        self.voxel_size = QLineEdit(str(config.voxel_size))
        self.overwrite = QCheckBox()
        self.overwrite.setChecked(config.overwrite)

        self.workspace_enabled = QCheckBox()
        self.workspace_enabled.setChecked(config.workspace_enabled)
        self.workspace_edits = [QLineEdit(str(value)) for value in config.workspace]

        left_form = QFormLayout()
        left_form.addRow("Raw RGBD dir", self._line_with_button(self.raw_dir, self.raw_dir_browse))
        left_form.addRow("Output zarr path", self._line_with_button(self.output_zarr_path, self.output_browse))
        left_form.addRow("Extrinsics path", self._line_with_button(self.extrinsics_path, self.extrinsics_browse))
        left_form.addRow("Overwrite", self.overwrite)
        left_form.addRow("Num points", self.num_points)
        left_form.addRow("Stride", self.stride)

        right_form = QFormLayout()
        right_form.addRow("Min depth", self.min_depth)
        right_form.addRow("Max depth", self.max_depth)
        right_form.addRow("Sample method", self.sample_method)
        right_form.addRow("Voxel size", self.voxel_size)
        right_form.addRow("Enable workspace crop", self.workspace_enabled)
        right_form.addRow("Workspace crop", self._workspace_grid())

        forms = QHBoxLayout()
        forms.addLayout(left_form, 1)
        forms.addSpacing(18)
        forms.addLayout(right_form, 1)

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
        layout.addLayout(forms)
        layout.addWidget(self.status)
        layout.addLayout(button_row)

        self.workspace_enabled.toggled.connect(self._update_workspace_enabled)
        self.sample_method.currentTextChanged.connect(self._update_sample_method)
        self.raw_dir.textChanged.connect(self._raw_dir_changed)
        self.overwrite.toggled.connect(self._update_start_enabled)
        for edit in (
            self.raw_dir,
            self.output_zarr_path,
            self.extrinsics_path,
            self.num_points,
            self.stride,
            self.min_depth,
            self.max_depth,
            self.voxel_size,
            *self.workspace_edits,
        ):
            edit.textChanged.connect(self._update_start_enabled)
        self._update_workspace_enabled()
        self._update_sample_method()
        self._update_start_enabled()

    def selected_config(self) -> ExportConfig:
        workspace = tuple(float(edit.text().strip()) for edit in self.workspace_edits)
        return ExportConfig(
            raw_dir=Path(self.raw_dir.text().strip()).expanduser(),
            output_zarr_path=Path(self.output_zarr_path.text().strip()).expanduser(),
            extrinsics_path=Path(self.extrinsics_path.text().strip()).expanduser(),
            num_points=int(self.num_points.text().strip()),
            stride=int(self.stride.text().strip()),
            workspace_enabled=self.workspace_enabled.isChecked(),
            workspace=workspace,  # type: ignore[arg-type]
            overwrite=self.overwrite.isChecked(),
            min_depth=float(self.min_depth.text().strip()),
            max_depth=float(self.max_depth.text().strip()),
            sample_method=self.sample_method.currentText(),
            voxel_size=float(self.voxel_size.text().strip()),
        )

    def accept(self) -> None:
        error = self._validation_error(check_files=True)
        if error:
            QMessageBox.warning(self, "Export Setup", error)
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

    def _browse_raw_dir(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "Raw RGBD Directory", self.raw_dir.text())
        if selected:
            self.raw_dir.setText(selected)

    def _browse_output(self) -> None:
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "Output Zarr Path",
            self.output_zarr_path.text(),
            "Zarr directories (*.zarr);;All Files (*)",
        )
        if selected:
            self.output_zarr_path.setText(selected)

    def _browse_extrinsics(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Extrinsics Path",
            self.extrinsics_path.text(),
            "NumPy files (*.npy);;JSON files (*.json);;All Files (*)",
        )
        if selected:
            self.extrinsics_path.setText(selected)

    def _raw_dir_changed(self, text: str) -> None:
        old_default = Path(self._last_raw_dir_text).expanduser().parent / "dp3_pointcloud.zarr"
        current_output = Path(self.output_zarr_path.text().strip()).expanduser()
        if current_output == old_default:
            self.output_zarr_path.setText(str(Path(text).expanduser().parent / "dp3_pointcloud.zarr"))
        self._last_raw_dir_text = text
        self._update_start_enabled()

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
        if not self.raw_dir.text().strip():
            return "Raw RGBD dir is required."
        if not self.output_zarr_path.text().strip():
            return "Output zarr path is required."
        if not self.extrinsics_path.text().strip():
            return "Extrinsics path is required."

        try:
            num_points = int(self.num_points.text().strip())
            stride = int(self.stride.text().strip())
            min_depth = float(self.min_depth.text().strip())
            max_depth = float(self.max_depth.text().strip())
            voxel_size = float(self.voxel_size.text().strip())
        except ValueError:
            return "Numeric export fields must be valid numbers."

        if num_points <= 0:
            return "Num points must be greater than 0."
        if stride < 1:
            return "Stride must be at least 1."
        if min_depth <= 0:
            return "Min depth must be greater than 0."
        if max_depth <= min_depth:
            return "Max depth must be greater than min depth."
        if self.sample_method.currentText() not in SAMPLE_METHODS:
            return "Sample method must be random or voxel-average."
        if voxel_size <= 0:
            return "Voxel size must be greater than 0."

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
            raw_dir = _resolve_workspace_path(Path(self.raw_dir.text().strip()).expanduser())
            output = _resolve_workspace_path(Path(self.output_zarr_path.text().strip()).expanduser())
            extrinsics = _resolve_workspace_path(Path(self.extrinsics_path.text().strip()).expanduser())
            if not raw_dir.exists():
                return f"Raw RGBD dir does not exist: {raw_dir}"
            if not raw_dir.is_dir():
                return f"Raw RGBD path is not a directory: {raw_dir}"
            if not list(raw_dir.glob("episode_*.hdf5")):
                return f"No episode_*.hdf5 files found in Raw RGBD dir: {raw_dir}"
            if not extrinsics.exists():
                return f"Extrinsics path does not exist: {extrinsics}"
            if output.exists() and not self.overwrite.isChecked():
                return f"Output zarr path already exists and Overwrite is off: {output}"
            try:
                output.parent.mkdir(parents=True, exist_ok=True)
            except Exception as exc:
                return f"Output zarr parent is not creatable: {output.parent}. Details: {exc}"
        return ""


def _resolve_workspace_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return WORKSPACE_ROOT / path
