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

from eai_learning.config import DPOpenLoopConfig


class DPOpenLoopDialog(QDialog):
    def __init__(self, config: DPOpenLoopConfig, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("DP Open-Loop Test Setup")
        self.setMinimumWidth(980)

        self.checkpoint_path = QLineEdit(str(config.checkpoint_path))
        self.checkpoint_browse = QPushButton("Browse")
        self.checkpoint_browse.clicked.connect(self._browse_checkpoint)
        self.lerobot_source = QLineEdit(str(config.lerobot_source))
        self.lerobot_source_browse = QPushButton("Browse")
        self.lerobot_source_browse.clicked.connect(self._browse_lerobot_source)
        self.dataset_root = QLineEdit(str(config.dataset_root))
        self.dataset_browse = QPushButton("Browse")
        self.dataset_browse.clicked.connect(self._browse_dataset_root)
        self.output_dir = QLineEdit(str(config.output_dir))
        self.output_browse = QPushButton("Browse")
        self.output_browse.clicked.connect(self._browse_output_dir)

        self.front_camera_key = QLineEdit(config.front_camera_key)
        self.use_gripper_camera = QCheckBox()
        self.use_gripper_camera.setChecked(config.use_gripper_camera)
        self.gripper_camera_key = QLineEdit(config.gripper_camera_key)
        self.task_source = QComboBox()
        self.task_source.addItem("Use dataset task text", "dataset")
        self.task_source.addItem("Override task text", "override")
        self._select_combo_data(self.task_source, config.task_source)
        self.override_task = QLineEdit(config.override_task)
        self.episode_selection = QComboBox()
        self.episode_selection.addItem("All episodes", "all")
        self.episode_selection.addItem("First N episodes", "first_n")
        self.episode_selection.addItem("Explicit episode ids", "explicit")
        self._select_combo_data(self.episode_selection, config.episode_selection)
        self.first_n_episodes = QLineEdit(str(config.first_n_episodes))
        self.explicit_episode_ids = QLineEdit(config.explicit_episode_ids)
        self.max_frames_per_episode = QLineEdit(str(config.max_frames_per_episode))
        self.frame_stride = QLineEdit(str(config.frame_stride))
        self.device = QComboBox()
        self.device.setEditable(True)
        self.device.addItems(["cuda:0", "cuda", "cuda:1", "cpu"])
        self.device.setCurrentText(config.device)
        self.use_amp = QCheckBox()
        self.use_amp.setChecked(config.use_amp)
        self.save_plots = QCheckBox()
        self.save_plots.setChecked(config.save_plots)
        self.save_sample_images = QCheckBox()
        self.save_sample_images.setChecked(config.save_sample_images)

        left_form = QFormLayout()
        left_form.addRow("Policy checkpoint path", self._line_with_button(self.checkpoint_path, self.checkpoint_browse))
        left_form.addRow("LeRobot source/path", self._line_with_button(self.lerobot_source, self.lerobot_source_browse))
        left_form.addRow("LeRobot dataset root", self._line_with_button(self.dataset_root, self.dataset_browse))
        left_form.addRow("Output directory", self._line_with_button(self.output_dir, self.output_browse))
        left_form.addRow("Front camera key", self.front_camera_key)
        left_form.addRow("Use gripper camera", self.use_gripper_camera)
        left_form.addRow("Gripper camera key", self.gripper_camera_key)
        left_form.addRow("Task source", self.task_source)
        left_form.addRow("Override task text", self.override_task)

        right_form = QFormLayout()
        right_form.addRow("Episode selection", self.episode_selection)
        right_form.addRow("First N episodes", self.first_n_episodes)
        right_form.addRow("Explicit episode ids", self.explicit_episode_ids)
        right_form.addRow("Max frames per episode", self.max_frames_per_episode)
        right_form.addRow("Frame stride", self.frame_stride)
        right_form.addRow("Device", self.device)
        right_form.addRow("Use AMP", self.use_amp)
        right_form.addRow("Save plots", self.save_plots)
        right_form.addRow("Save sample images", self.save_sample_images)

        forms = QHBoxLayout()
        forms.addLayout(left_form, 1)
        forms.addSpacing(18)
        forms.addLayout(right_form, 1)

        helper = QLabel(
            "DP open-loop reads a local LeRobot v3 RGB dataset and compares local DP policy predictions "
            "against recorded dataset actions. It never connects to robot motors."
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

        self.use_gripper_camera.toggled.connect(self._update_enabled)
        self.episode_selection.currentIndexChanged.connect(self._update_enabled)
        self.task_source.currentIndexChanged.connect(self._update_enabled)
        for edit in (
            self.checkpoint_path,
            self.lerobot_source,
            self.dataset_root,
            self.output_dir,
            self.front_camera_key,
            self.gripper_camera_key,
            self.override_task,
            self.first_n_episodes,
            self.explicit_episode_ids,
            self.max_frames_per_episode,
            self.frame_stride,
        ):
            edit.textChanged.connect(self._update_enabled)
        self.device.currentTextChanged.connect(self._update_enabled)
        self._update_enabled()

    def selected_config(self) -> DPOpenLoopConfig:
        return DPOpenLoopConfig(
            checkpoint_path=Path(self.checkpoint_path.text().strip()).expanduser(),
            lerobot_source=Path(self.lerobot_source.text().strip()).expanduser()
            if self.lerobot_source.text().strip() != "installed"
            else "installed",
            dataset_root=Path(self.dataset_root.text().strip()).expanduser(),
            output_dir=Path(self.output_dir.text().strip()).expanduser(),
            front_camera_key=self.front_camera_key.text().strip(),
            use_gripper_camera=self.use_gripper_camera.isChecked(),
            gripper_camera_key=self.gripper_camera_key.text().strip(),
            task_source=str(self.task_source.currentData()),
            override_task=self.override_task.text().strip(),
            episode_selection=str(self.episode_selection.currentData()),
            first_n_episodes=int(self.first_n_episodes.text().strip()),
            explicit_episode_ids=self.explicit_episode_ids.text().strip(),
            max_frames_per_episode=int(self.max_frames_per_episode.text().strip()),
            frame_stride=int(self.frame_stride.text().strip()),
            device=self.device.currentText().strip(),
            use_amp=self.use_amp.isChecked(),
            save_plots=self.save_plots.isChecked(),
            save_sample_images=self.save_sample_images.isChecked(),
        )

    def accept(self) -> None:
        error = self._validation_error(check_files=True)
        if error:
            QMessageBox.warning(self, "DP Open-Loop Test", error)
            return
        super().accept()

    def _validation_error(self, check_files: bool) -> str:
        checkpoint = Path(self.checkpoint_path.text().strip()).expanduser()
        dataset_root = Path(self.dataset_root.text().strip()).expanduser()
        if not self.checkpoint_path.text().strip():
            return "Policy checkpoint path is required."
        if check_files and not (checkpoint / "config.json").exists():
            return f"Policy checkpoint folder must contain config.json: {checkpoint}"
        if self.lerobot_source.text().strip() and self.lerobot_source.text().strip() != "installed":
            source = Path(self.lerobot_source.text().strip()).expanduser()
            if check_files and not source.exists():
                return f"LeRobot source path does not exist: {source}"
        if not self.dataset_root.text().strip():
            return "Dataset root is required."
        if check_files and not (dataset_root / "meta" / "info.json").exists():
            return f"LeRobot dataset metadata missing: {dataset_root / 'meta' / 'info.json'}"
        if not self.output_dir.text().strip():
            return "Output directory is required."
        if not self.front_camera_key.text().strip():
            return "Front camera key is required."
        if self.use_gripper_camera.isChecked() and not self.gripper_camera_key.text().strip():
            return "Gripper camera key is required when gripper camera is enabled."
        if str(self.task_source.currentData()) == "override" and not self.override_task.text().strip():
            return "Override task text is required when task override is selected."
        try:
            first_n = int(self.first_n_episodes.text().strip())
            max_frames = int(self.max_frames_per_episode.text().strip())
            stride = int(self.frame_stride.text().strip())
        except ValueError:
            return "First N, max frames, and frame stride must be integers."
        if str(self.episode_selection.currentData()) == "first_n" and first_n <= 0:
            return "First N episodes must be greater than 0."
        if max_frames < 0:
            return "Max frames per episode must be 0 or greater."
        if stride < 1:
            return "Frame stride must be at least 1."
        if not self.device.currentText().strip():
            return "Device is required."
        return ""

    def _update_enabled(self) -> None:
        self.gripper_camera_key.setEnabled(self.use_gripper_camera.isChecked())
        self.first_n_episodes.setEnabled(str(self.episode_selection.currentData()) == "first_n")
        self.explicit_episode_ids.setEnabled(str(self.episode_selection.currentData()) == "explicit")
        self.override_task.setEnabled(str(self.task_source.currentData()) == "override")
        error = self._validation_error(check_files=False)
        self.status.setText(error)
        self.start_button.setEnabled(not error)

    def _browse_checkpoint(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select DP pretrained_model Folder", self.checkpoint_path.text())
        if path:
            self.checkpoint_path.setText(path)

    def _browse_lerobot_source(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select LeRobot Source", self.lerobot_source.text())
        if path:
            self.lerobot_source.setText(path)

    def _browse_dataset_root(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select LeRobot Dataset Root", self.dataset_root.text())
        if path:
            self.dataset_root.setText(path)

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
