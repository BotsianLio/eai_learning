from __future__ import annotations

import json
import urllib.error
import urllib.request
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

from eai_learning.config import VLAOpenLoopConfig


class VLAOpenLoopDialog(QDialog):
    def __init__(self, config: VLAOpenLoopConfig, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("VLA Open-Loop Test Setup")
        self.setMinimumWidth(980)

        self.server_host = QLineEdit(config.server_host)
        self.server_host.setPlaceholderText("192.168.110.70")
        self.server_port = QLineEdit(str(config.server_port))
        self.server_port.setPlaceholderText("5556")
        self.test_connection_button = QPushButton("Test Connection")
        self.test_connection_button.clicked.connect(self._test_connection)

        self.dataset_root = QLineEdit(str(config.dataset_root))
        self.dataset_browse = QPushButton("Browse")
        self.dataset_browse.clicked.connect(self._browse_dataset_root)
        self.output_dir = QLineEdit(str(config.output_dir))
        self.output_browse = QPushButton("Browse")
        self.output_browse.clicked.connect(self._browse_output_dir)

        self.episode_selection = QComboBox()
        self.episode_selection.addItem("All episodes", "all")
        self.episode_selection.addItem("First N episodes", "first_n")
        self.episode_selection.addItem("Explicit episode ids", "explicit")
        self._select_combo_data(self.episode_selection, config.episode_selection)
        self.first_n_episodes = QLineEdit(str(config.first_n_episodes))
        self.explicit_episode_ids = QLineEdit(config.explicit_episode_ids)
        self.max_frames_per_episode = QLineEdit(str(config.max_frames_per_episode))
        self.frame_stride = QLineEdit(str(config.frame_stride))

        self.task_source = QComboBox()
        self.task_source.addItem("Use dataset task text", "dataset")
        self.task_source.addItem("Override task text", "override")
        self._select_combo_data(self.task_source, config.task_source)
        self.override_task = QLineEdit(config.override_task)
        self.timeout_s = QLineEdit(str(config.timeout_s))
        self.save_plots = QCheckBox()
        self.save_plots.setChecked(config.save_plots)
        self.save_sample_images = QCheckBox()
        self.save_sample_images.setChecked(config.save_sample_images)

        left_form = QFormLayout()
        left_form.addRow("Mac bridge host", self.server_host)
        left_form.addRow("Mac bridge port", self._line_with_button(self.server_port, self.test_connection_button))
        left_form.addRow("Dataset root", self._line_with_button(self.dataset_root, self.dataset_browse))
        left_form.addRow("Output directory", self._line_with_button(self.output_dir, self.output_browse))
        left_form.addRow("Episode selection", self.episode_selection)
        left_form.addRow("First N episodes", self.first_n_episodes)
        left_form.addRow("Explicit episode ids", self.explicit_episode_ids)

        right_form = QFormLayout()
        right_form.addRow("Max frames per episode", self.max_frames_per_episode)
        right_form.addRow("Frame stride", self.frame_stride)
        right_form.addRow("Task source", self.task_source)
        right_form.addRow("Override task text", self.override_task)
        right_form.addRow("HTTP timeout seconds", self.timeout_s)
        right_form.addRow("Save plots", self.save_plots)
        right_form.addRow("Save sample images", self.save_sample_images)

        forms = QHBoxLayout()
        forms.addLayout(left_form, 1)
        forms.addSpacing(18)
        forms.addLayout(right_form, 1)

        helper = QLabel(
            "Open-loop test reads a local LeRobot v3 dataset and calls the remote VLA server. "
            "It never connects to SO101 motors or sends robot commands."
        )
        helper.setWordWrap(True)
        helper.setProperty("muted", True)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setProperty("muted", True)

        self.ok_button = QPushButton("OK")
        self.ok_button.setProperty("primary", True)
        self.cancel_button = QPushButton("Cancel")
        self.ok_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)
        button_row = QHBoxLayout()
        button_row.addStretch(1)
        button_row.addWidget(self.ok_button)
        button_row.addWidget(self.cancel_button)

        layout = QVBoxLayout(self)
        layout.addLayout(forms)
        layout.addWidget(helper)
        layout.addWidget(self.status)
        layout.addLayout(button_row)

        self.episode_selection.currentIndexChanged.connect(self._update_field_enabled)
        self.task_source.currentIndexChanged.connect(self._update_field_enabled)
        for edit in (
            self.server_host,
            self.server_port,
            self.dataset_root,
            self.output_dir,
            self.first_n_episodes,
            self.explicit_episode_ids,
            self.max_frames_per_episode,
            self.frame_stride,
            self.override_task,
            self.timeout_s,
        ):
            edit.textChanged.connect(self._update_ok_enabled)
        self._update_field_enabled()
        self._update_ok_enabled()

    def selected_config(self) -> VLAOpenLoopConfig:
        return VLAOpenLoopConfig(
            server_host=self.server_host.text().strip(),
            server_port=int(self.server_port.text().strip()),
            timeout_s=float(self.timeout_s.text().strip()),
            dataset_root=Path(self.dataset_root.text().strip()).expanduser(),
            output_dir=Path(self.output_dir.text().strip()).expanduser(),
            episode_selection=str(self.episode_selection.currentData()),
            first_n_episodes=self._int_or_default(self.first_n_episodes.text(), 10),
            explicit_episode_ids=self.explicit_episode_ids.text().strip(),
            max_frames_per_episode=int(self.max_frames_per_episode.text().strip()),
            frame_stride=int(self.frame_stride.text().strip()),
            task_source=str(self.task_source.currentData()),
            override_task=self.override_task.text().strip(),
            save_plots=self.save_plots.isChecked(),
            save_sample_images=self.save_sample_images.isChecked(),
        )

    def accept(self) -> None:
        error = self._validation_error()
        if error:
            QMessageBox.warning(self, "VLA Open-Loop Test Setup", error)
            return
        super().accept()

    @staticmethod
    def _line_with_button(line_edit: QLineEdit, button: QPushButton) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(line_edit, 1)
        row.addWidget(button)
        return row

    @staticmethod
    def _select_combo_data(combo: QComboBox, value: str) -> None:
        for index in range(combo.count()):
            if combo.itemData(index) == value:
                combo.setCurrentIndex(index)
                return

    @staticmethod
    def _int_or_default(text: str, default: int) -> int:
        try:
            return int(text.strip())
        except ValueError:
            return default

    def _browse_dataset_root(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select LeRobot Dataset Root", self.dataset_root.text())
        if path:
            self.dataset_root.setText(path)

    def _browse_output_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select Open-Loop Output Directory", self.output_dir.text())
        if path:
            self.output_dir.setText(path)

    def _update_field_enabled(self) -> None:
        mode = str(self.episode_selection.currentData())
        self.first_n_episodes.setEnabled(mode == "first_n")
        self.explicit_episode_ids.setEnabled(mode == "explicit")
        self.override_task.setEnabled(str(self.task_source.currentData()) == "override")
        self._update_ok_enabled()

    def _update_ok_enabled(self) -> None:
        self.ok_button.setEnabled(not bool(self._validation_error(check_files=False)))

    def _validation_error(self, *, check_files: bool = True) -> str:
        if not self.server_host.text().strip():
            return "Server host is required."
        try:
            port = int(self.server_port.text().strip())
        except ValueError:
            return "Server port must be an integer."
        if port < 1 or port > 65535:
            return "Server port must be between 1 and 65535."
        dataset_root = Path(self.dataset_root.text().strip()).expanduser()
        if check_files:
            if not dataset_root.exists():
                return "Dataset root does not exist."
            if not (dataset_root / "meta" / "info.json").exists():
                return "Dataset root must contain meta/info.json from a LeRobot v3 dataset."
        if not self.output_dir.text().strip():
            return "Output directory is required."
        selection = str(self.episode_selection.currentData())
        if selection == "first_n":
            try:
                first_n = int(self.first_n_episodes.text().strip())
            except ValueError:
                return "First N episodes must be an integer."
            if first_n <= 0:
                return "First N episodes must be greater than 0."
        if selection == "explicit":
            try:
                ids = [
                    int(part.strip())
                    for part in self.explicit_episode_ids.text().split(",")
                    if part.strip()
                ]
            except ValueError:
                return "Explicit episode ids must be comma-separated integers."
            if not ids:
                return "Enter at least one explicit episode id."
        try:
            max_frames = int(self.max_frames_per_episode.text().strip())
        except ValueError:
            return "Max frames per episode must be an integer."
        if max_frames < 0:
            return "Max frames per episode must be 0 or greater."
        try:
            stride = int(self.frame_stride.text().strip())
        except ValueError:
            return "Frame stride must be an integer."
        if stride < 1:
            return "Frame stride must be at least 1."
        if str(self.task_source.currentData()) == "override" and not self.override_task.text().strip():
            return "Override task text is required when task override is selected."
        try:
            timeout_s = float(self.timeout_s.text().strip())
        except ValueError:
            return "HTTP timeout seconds must be a number."
        if timeout_s <= 0:
            return "HTTP timeout seconds must be greater than 0."
        return ""

    def _test_connection(self) -> None:
        error = self._validation_error(check_files=False)
        if error:
            QMessageBox.warning(self, "VLA Server Test", error)
            return
        url = f"http://{self.server_host.text().strip()}:{int(self.server_port.text().strip())}/health"
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(url, timeout=float(self.timeout_s.text().strip())) as response:
                payload = json.loads(response.read().decode("utf-8"))
            message = f"Connected: {payload}"
            self.status.setText(message)
            QMessageBox.information(self, "VLA Server Test", message)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            message = f"HTTP {exc.code}: {body}"
            self.status.setText(message)
            QMessageBox.warning(self, "VLA Server Test", message)
        except Exception as exc:
            message = f"Connection failed for {url}: {exc}"
            self.status.setText(message)
            QMessageBox.warning(self, "VLA Server Test", message)
