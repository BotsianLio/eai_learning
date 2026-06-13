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

from eai_learning.config import DP3OpenLoopConfig


class DP3OpenLoopDialog(QDialog):
    def __init__(self, config: DP3OpenLoopConfig, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("DP3 Open-Loop Test Setup")
        self.setMinimumWidth(980)

        self.checkpoint_path = QLineEdit(str(config.checkpoint_path))
        self.checkpoint_browse = QPushButton("Browse")
        self.checkpoint_browse.clicked.connect(self._browse_checkpoint)
        self.dp3_root = QLineEdit(str(config.dp3_root))
        self.dp3_root_browse = QPushButton("Browse")
        self.dp3_root_browse.clicked.connect(self._browse_dp3_root)
        self.zarr_path = QLineEdit(str(config.zarr_path))
        self.zarr_browse = QPushButton("Browse")
        self.zarr_browse.clicked.connect(self._browse_zarr)
        self.output_dir = QLineEdit(str(config.output_dir))
        self.output_browse = QPushButton("Browse")
        self.output_browse.clicked.connect(self._browse_output_dir)
        self.device = QLineEdit(config.device)
        self.num_inference_steps = QLineEdit(str(config.num_inference_steps))

        self.episode_selection = QComboBox()
        self.episode_selection.addItem("All episodes", "all")
        self.episode_selection.addItem("First N episodes", "first_n")
        self.episode_selection.addItem("Explicit episode ids", "explicit")
        self._select_combo_data(self.episode_selection, config.episode_selection)
        self.first_n_episodes = QLineEdit(str(config.first_n_episodes))
        self.explicit_episode_ids = QLineEdit(config.explicit_episode_ids)
        self.max_frames_per_episode = QLineEdit(str(config.max_frames_per_episode))
        self.frame_stride = QLineEdit(str(config.frame_stride))
        self.save_plots = QCheckBox()
        self.save_plots.setChecked(config.save_plots)

        left_form = QFormLayout()
        left_form.addRow("DP3 checkpoint .ckpt", self._line_with_button(self.checkpoint_path, self.checkpoint_browse))
        left_form.addRow("DP3 root", self._line_with_button(self.dp3_root, self.dp3_root_browse))
        left_form.addRow("Exported zarr path", self._line_with_button(self.zarr_path, self.zarr_browse))
        left_form.addRow("Output directory", self._line_with_button(self.output_dir, self.output_browse))
        left_form.addRow("Device", self.device)
        left_form.addRow("Num inference steps", self.num_inference_steps)

        right_form = QFormLayout()
        right_form.addRow("Episode selection", self.episode_selection)
        right_form.addRow("First N episodes", self.first_n_episodes)
        right_form.addRow("Explicit episode ids", self.explicit_episode_ids)
        right_form.addRow("Max frames per episode", self.max_frames_per_episode)
        right_form.addRow("Frame stride", self.frame_stride)
        right_form.addRow("Save plots", self.save_plots)

        forms = QHBoxLayout()
        forms.addLayout(left_form, 1)
        forms.addSpacing(18)
        forms.addLayout(right_form, 1)

        helper = QLabel(
            "DP3 open-loop reads an exported DP3 zarr dataset and compares checkpoint predictions "
            "against recorded zarr actions. It never connects to robot motors."
        )
        helper.setWordWrap(True)
        helper.setProperty("muted", True)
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
        layout.addWidget(helper)
        layout.addWidget(self.status)
        layout.addLayout(button_row)

        self.episode_selection.currentIndexChanged.connect(self._update_enabled)
        for edit in (
            self.checkpoint_path,
            self.dp3_root,
            self.zarr_path,
            self.output_dir,
            self.device,
            self.num_inference_steps,
            self.first_n_episodes,
            self.explicit_episode_ids,
            self.max_frames_per_episode,
            self.frame_stride,
        ):
            edit.textChanged.connect(self._update_enabled)
        self._update_enabled()

    def selected_config(self) -> DP3OpenLoopConfig:
        return DP3OpenLoopConfig(
            checkpoint_path=Path(self.checkpoint_path.text().strip()).expanduser(),
            dp3_root=Path(self.dp3_root.text().strip()).expanduser(),
            zarr_path=Path(self.zarr_path.text().strip()).expanduser(),
            output_dir=Path(self.output_dir.text().strip()).expanduser(),
            device=self.device.text().strip(),
            num_inference_steps=int(self.num_inference_steps.text().strip()),
            episode_selection=str(self.episode_selection.currentData()),
            first_n_episodes=int(self.first_n_episodes.text().strip()),
            explicit_episode_ids=self.explicit_episode_ids.text().strip(),
            max_frames_per_episode=int(self.max_frames_per_episode.text().strip()),
            frame_stride=int(self.frame_stride.text().strip()),
            save_plots=self.save_plots.isChecked(),
        )

    def accept(self) -> None:
        error = self._validation_error(check_files=True)
        if error:
            QMessageBox.warning(self, "DP3 Open-Loop Test", error)
            return
        super().accept()

    def _validation_error(self, check_files: bool) -> str:
        checkpoint = Path(self.checkpoint_path.text().strip()).expanduser()
        dp3_root = Path(self.dp3_root.text().strip()).expanduser()
        zarr_path = Path(self.zarr_path.text().strip()).expanduser()
        if not self.checkpoint_path.text().strip():
            return "DP3 checkpoint path is required."
        if check_files and not checkpoint.exists():
            return f"DP3 checkpoint path does not exist: {checkpoint}"
        if not self.dp3_root.text().strip():
            return "DP3 root is required."
        if check_files and not dp3_root.exists():
            return f"DP3 root does not exist: {dp3_root}"
        if not self.zarr_path.text().strip():
            return "Exported zarr path is required."
        if check_files and not zarr_path.exists():
            return f"Exported zarr path does not exist: {zarr_path}"
        if not self.output_dir.text().strip():
            return "Output directory is required."
        try:
            inference_steps = int(self.num_inference_steps.text().strip())
            first_n = int(self.first_n_episodes.text().strip())
            max_frames = int(self.max_frames_per_episode.text().strip())
            stride = int(self.frame_stride.text().strip())
        except ValueError:
            return "Num inference steps, First N, max frames, and frame stride must be integers."
        if inference_steps <= 0:
            return "Num inference steps must be greater than 0."
        if str(self.episode_selection.currentData()) == "first_n" and first_n <= 0:
            return "First N episodes must be greater than 0."
        if max_frames < 0:
            return "Max frames per episode must be 0 or greater."
        if stride < 1:
            return "Frame stride must be at least 1."
        if not self.device.text().strip():
            return "Device is required."
        return ""

    def _update_enabled(self) -> None:
        self.first_n_episodes.setEnabled(str(self.episode_selection.currentData()) == "first_n")
        self.explicit_episode_ids.setEnabled(str(self.episode_selection.currentData()) == "explicit")
        error = self._validation_error(check_files=False)
        self.status.setText(error)
        self.start_button.setEnabled(not error)

    def _browse_checkpoint(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select DP3 Checkpoint", self.checkpoint_path.text(), "Checkpoint (*.ckpt *.pt *.pth);;All Files (*)")
        if path:
            self.checkpoint_path.setText(path)

    def _browse_dp3_root(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select DP3 Root", self.dp3_root.text())
        if path:
            self.dp3_root.setText(path)

    def _browse_zarr(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select Exported DP3 Zarr", self.zarr_path.text())
        if path:
            self.zarr_path.setText(path)

    def _browse_output_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select Open-Loop Output Directory", self.output_dir.text())
        if path:
            self.output_dir.setText(path)

    @staticmethod
    def _line_with_button(line: QLineEdit, button: QPushButton):
        row = QHBoxLayout()
        row.addWidget(line, 1)
        row.addWidget(button)
        return row

    @staticmethod
    def _select_combo_data(combo: QComboBox, value: str) -> None:
        for index in range(combo.count()):
            if combo.itemData(index) == value:
                combo.setCurrentIndex(index)
                return
