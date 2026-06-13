from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from eai_learning.services.pi0_camera_service import OpenCVCameraThread
from eai_learning.services.realsense_service import RealSenseCameraThread, RealSenseService
from eai_learning.services.settings_service import SettingsStore
from eai_learning.services.teleop_service import TeleopThread
from eai_learning.ui.log_panel import LogPanel
from eai_learning.ui.teleop_dialog import TeleopDialog
from eai_learning.ui.video_panel import VideoPanel


class RGBPolicyWorkspaceBase(QWidget):
    leave_requested = Signal()

    def __init__(
        self,
        config: Any,
        settings: SettingsStore | None,
        *,
        workflow_label: str,
        record_thread_cls,
        policy_thread_cls,
        policy_dialog_cls,
        policy_config_getter: Callable[[SettingsStore, Any], Any],
        policy_config_saver: Callable[[SettingsStore, Any], None],
        open_loop_thread_cls=None,
        open_loop_dialog_cls=None,
        open_loop_config_getter: Callable[[SettingsStore, Any], Any] | None = None,
        open_loop_config_saver: Callable[[SettingsStore, Any], None] | None = None,
        initial_policy_total: int = 10,
        policy_episode_label: str | None = None,
        policy_status_extra: str = "step",
        policy_show_dry_run: bool = True,
        teleop_enabled: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.settings = settings or SettingsStore()
        self.workflow_label = workflow_label
        self.record_thread_cls = record_thread_cls
        self.policy_thread_cls = policy_thread_cls
        self.policy_dialog_cls = policy_dialog_cls
        self.policy_config_getter = policy_config_getter
        self.policy_config_saver = policy_config_saver
        self.open_loop_thread_cls = open_loop_thread_cls
        self.open_loop_dialog_cls = open_loop_dialog_cls
        self.open_loop_config_getter = open_loop_config_getter
        self.open_loop_config_saver = open_loop_config_saver
        self.policy_episode_label = policy_episode_label or f"{workflow_label} Episode"
        self.policy_status_extra = policy_status_extra
        self.policy_show_dry_run = policy_show_dry_run
        self.teleop_enabled = teleop_enabled
        self.front_camera_thread: RealSenseCameraThread | None = None
        self.gripper_camera_thread: OpenCVCameraThread | None = None
        self.teleop_thread: TeleopThread | None = None
        self.record_thread = None
        self.policy_thread = None
        self.open_loop_thread = None
        self._restart_preview_after_record = False
        self._restart_preview_after_policy = False
        self._shutting_down = False

        self.back_button = QPushButton("Home")
        self.back_button.clicked.connect(self.leave_requested)
        self.title = QLabel(
            f"{workflow_label} Workspace - {config.front_camera_serial} - "
            f"{config.front_width}x{config.front_height} @ {config.front_fps}fps"
        )
        self.title.setProperty("sectionTitle", True)
        self.camera_state = QLabel("Preview starting")
        self.camera_state.setProperty("muted", True)
        self.camera_button = QPushButton("Stop Preview")
        self.camera_button.clicked.connect(self.toggle_preview)

        header = QHBoxLayout()
        header.addWidget(self.back_button)
        header.addWidget(self.title, 1)
        header.addWidget(self.camera_state)
        header.addWidget(self.camera_button)

        self.front_panel = VideoPanel("Front RGB")
        self.gripper_panel = VideoPanel("Gripper RGB")
        views = QSplitter()
        views.addWidget(self.front_panel)
        views.addWidget(self.gripper_panel)
        views.setSizes([640, 640])
        views.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.teleoperate_button = QPushButton("Teleoperate")
        self.teleoperate_button.clicked.connect(self.open_teleop_dialog)
        self.teleoperate_button.setVisible(teleop_enabled)
        self.record_button = QPushButton("Record")
        self.record_button.setProperty("primary", True)
        self.record_button.clicked.connect(self.start_record)
        self.run_policy_button = QPushButton("Run Policy")
        self.run_policy_button.clicked.connect(self.open_run_policy_dialog)
        self.open_loop_button = QPushButton("Open-Loop Test")
        self.open_loop_button.clicked.connect(self.open_open_loop_dialog)
        self.open_loop_button.setVisible(self.open_loop_thread_cls is not None)
        actions = QHBoxLayout()
        actions.addWidget(self.teleoperate_button)
        actions.addWidget(self.record_button)
        actions.addWidget(self.run_policy_button)
        actions.addWidget(self.open_loop_button)
        actions.addStretch(1)

        self.stop_teleop_button = QPushButton("Stop Teleop")
        self.stop_teleop_button.clicked.connect(self.stop_teleop)
        self.teleop_state = QLabel("Teleop idle")
        self.teleop_state.setProperty("muted", True)
        self.teleop_controls = QWidget()
        teleop_layout = QHBoxLayout(self.teleop_controls)
        teleop_layout.setContentsMargins(0, 0, 0, 0)
        teleop_layout.addWidget(self.stop_teleop_button)
        teleop_layout.addWidget(self.teleop_state)
        teleop_layout.addStretch(1)
        self.teleop_controls.setVisible(False)

        self.record_state = QLabel(f"{workflow_label} record idle")
        self.record_state.setProperty("muted", True)
        self.record_status = QLabel(f"Episode: 1/{config.num_episodes}    Mode: Ready    Frames: 0    Task: {config.task}")
        self.record_status.setMinimumHeight(42)
        self.record_status.setStyleSheet(
            "font-size: 22px; font-weight: 700; color: #0f172a; "
            "background: #ecfdf5; border: 1px solid #86efac; "
            "border-radius: 6px; padding: 8px 12px;"
        )
        self.record_control_button = QPushButton("Record")
        self.record_next_button = QPushButton("Next")
        self.record_rerecord_button = QPushButton("Re-record")
        self.record_pause_button = QPushButton("Pause")
        self.record_finish_button = QPushButton("Finish")
        self.record_control_button.clicked.connect(self.record_current_episode)
        self.record_next_button.clicked.connect(self.next_recording_episode)
        self.record_rerecord_button.clicked.connect(self.rerecord_episode)
        self.record_pause_button.clicked.connect(self.pause_recording)
        self.record_finish_button.clicked.connect(self.finish_recording)
        self.record_buttons = [
            self.record_control_button,
            self.record_next_button,
            self.record_rerecord_button,
            self.record_pause_button,
            self.record_finish_button,
        ]
        self.record_controls = QWidget()
        record_layout = QVBoxLayout(self.record_controls)
        record_layout.setContentsMargins(0, 0, 0, 0)
        record_layout.setSpacing(8)
        record_actions = QHBoxLayout()
        for button in self.record_buttons:
            record_actions.addWidget(button)
        record_actions.addStretch(1)
        record_layout.addWidget(self.record_state)
        record_layout.addWidget(self.record_status)
        record_layout.addLayout(record_actions)
        self.record_controls.setVisible(False)
        self._set_record_controls_enabled(False)

        self.policy_state = QLabel(f"{workflow_label} policy idle")
        self.policy_state.setProperty("muted", True)
        self.policy_status = QLabel(self._policy_status_text(initial_policy_total, "Idle", True, config.task))
        self.policy_status.setMinimumHeight(42)
        self.policy_status.setStyleSheet(
            "font-size: 22px; font-weight: 700; color: #0f172a; "
            "background: #eff6ff; border: 1px solid #93c5fd; "
            "border-radius: 6px; padding: 8px 12px;"
        )
        self.policy_run_button = QPushButton("Run")
        self.policy_next_button = QPushButton("Next")
        self.policy_pause_button = QPushButton("Pause")
        self.policy_finish_button = QPushButton("Finish")
        self.policy_run_button.clicked.connect(self.run_policy_episode)
        self.policy_next_button.clicked.connect(self.next_policy_episode)
        self.policy_pause_button.clicked.connect(self.pause_policy)
        self.policy_finish_button.clicked.connect(self.finish_policy)
        self.policy_buttons = [
            self.policy_run_button,
            self.policy_next_button,
            self.policy_pause_button,
            self.policy_finish_button,
        ]
        self.policy_controls = QWidget()
        policy_layout = QVBoxLayout(self.policy_controls)
        policy_layout.setContentsMargins(0, 0, 0, 0)
        policy_layout.setSpacing(8)
        policy_actions = QHBoxLayout()
        for button in self.policy_buttons:
            policy_actions.addWidget(button)
        policy_actions.addStretch(1)
        policy_layout.addWidget(self.policy_state)
        policy_layout.addWidget(self.policy_status)
        policy_layout.addLayout(policy_actions)
        self.policy_controls.setVisible(False)
        self._set_policy_controls_enabled(False)

        self.open_loop_status = QLabel(
            f"{workflow_label} Open-Loop Test    Episode: 0/0    Frame: 0/0    "
            "Mean L1: 0.0000    Mean latency: 0 ms    Mode: Idle"
        )
        self.open_loop_status.setMinimumHeight(42)
        self.open_loop_status.setStyleSheet(
            "font-size: 22px; font-weight: 700; color: #0f172a; "
            "background: #f5f3ff; border: 1px solid #c4b5fd; "
            "border-radius: 6px; padding: 8px 12px;"
        )
        self.open_loop_stop_button = QPushButton("Stop")
        self.open_loop_close_button = QPushButton("Close")
        self.open_loop_stop_button.clicked.connect(self.stop_open_loop)
        self.open_loop_close_button.clicked.connect(self.close_open_loop)
        self.open_loop_controls = QWidget()
        open_loop_layout = QVBoxLayout(self.open_loop_controls)
        open_loop_layout.setContentsMargins(0, 0, 0, 0)
        open_loop_layout.setSpacing(8)
        open_loop_actions = QHBoxLayout()
        open_loop_actions.addWidget(self.open_loop_stop_button)
        open_loop_actions.addWidget(self.open_loop_close_button)
        open_loop_actions.addStretch(1)
        open_loop_layout.addWidget(self.open_loop_status)
        open_loop_layout.addLayout(open_loop_actions)
        self.open_loop_controls.setVisible(False)

        self.log_panel = LogPanel()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(14)
        layout.addLayout(header)
        layout.addWidget(views, 1)
        layout.addLayout(actions)
        layout.addWidget(self.teleop_controls)
        layout.addWidget(self.record_controls)
        layout.addWidget(self.policy_controls)
        layout.addWidget(self.open_loop_controls)
        layout.addWidget(self.log_panel)

        QTimer.singleShot(0, self.start_preview)

    @Slot()
    def start_preview(self) -> None:
        self.start_front_preview()
        self.start_gripper_preview()

    def start_front_preview(self) -> None:
        if self.front_camera_thread is not None and self.front_camera_thread.isRunning():
            return
        self.camera_state.setText("Preview starting")
        self.camera_button.setEnabled(False)
        self.front_panel.clear_frame("Starting")
        thread = RealSenseCameraThread(self.config.camera_config)
        thread.frame_ready.connect(self._front_realsense_frame_ready)
        thread.log.connect(self.log_panel.info)
        thread.error.connect(self.log_panel.error)
        thread.started_capture.connect(self._front_preview_started)
        thread.stopped_capture.connect(self._front_preview_stopped)
        thread.finished.connect(self._front_preview_finished)
        self.front_camera_thread = thread
        thread.start()

    def start_gripper_preview(self) -> None:
        if not self.config.use_gripper_camera:
            self.gripper_panel.clear_frame("Gripper camera disabled")
            return
        if self.gripper_camera_thread is not None and self.gripper_camera_thread.isRunning():
            return
        self.gripper_panel.clear_frame("Starting")
        thread = OpenCVCameraThread(
            self.config.gripper_camera_source,
            self.config.front_width,
            self.config.front_height,
            self.config.front_fps,
        )
        thread.frame_ready.connect(self.gripper_panel.set_frame)
        thread.log.connect(self.log_panel.info)
        thread.error.connect(self.log_panel.error)
        thread.stopped_capture.connect(self._gripper_preview_stopped)
        thread.finished.connect(self._gripper_preview_finished)
        self.gripper_camera_thread = thread
        thread.start()

    @Slot()
    def toggle_preview(self) -> None:
        front_running = self.front_camera_thread is not None and self.front_camera_thread.isRunning()
        gripper_running = self.gripper_camera_thread is not None and self.gripper_camera_thread.isRunning()
        if front_running or gripper_running:
            self.stop_preview(wait=False)
        else:
            self.start_preview()

    def stop_preview(self, wait: bool) -> bool:
        ok = True
        self.camera_state.setText("Preview stopping")
        self.camera_button.setEnabled(False)
        front_thread = self.front_camera_thread
        gripper_thread = self.gripper_camera_thread
        if front_thread is not None:
            front_thread.stop()
            if wait:
                stopped = (not front_thread.isRunning()) or front_thread.wait(5000)
                ok = stopped and ok
                if stopped and self.front_camera_thread is front_thread:
                    self.front_camera_thread = None
        if gripper_thread is not None:
            gripper_thread.stop()
            if wait:
                stopped = (not gripper_thread.isRunning()) or gripper_thread.wait(3000)
                ok = stopped and ok
                if stopped and self.gripper_camera_thread is gripper_thread:
                    self.gripper_camera_thread = None
        return ok

    @Slot(object, object)
    def _front_realsense_frame_ready(self, rgb, _depth) -> None:
        self.front_panel.set_frame(rgb)

    @Slot()
    def _front_preview_started(self) -> None:
        self.camera_state.setText("Preview running")
        self.camera_button.setText("Stop Preview")
        self.camera_button.setEnabled(True)

    @Slot()
    def _front_preview_stopped(self) -> None:
        sender = self.sender()
        if sender is not None and sender is not self.front_camera_thread:
            return
        self.camera_state.setText("Preview stopped")
        self.camera_button.setText("Restart Preview")
        self.camera_button.setEnabled(True)
        self.front_panel.clear_frame("Stopped")

    @Slot()
    def _front_preview_finished(self) -> None:
        sender = self.sender()
        if sender is not None and sender is self.front_camera_thread:
            self.front_camera_thread = None

    @Slot()
    def _gripper_preview_stopped(self) -> None:
        sender = self.sender()
        if sender is not None and sender is not self.gripper_camera_thread:
            return
        if self.config.use_gripper_camera:
            self.gripper_panel.clear_frame("Stopped")

    @Slot()
    def _gripper_preview_finished(self) -> None:
        sender = self.sender()
        if sender is not None and sender is self.gripper_camera_thread:
            self.gripper_camera_thread = None

    @Slot()
    def open_teleop_dialog(self) -> None:
        if not self.teleop_enabled:
            return
        if self.teleop_thread is not None and self.teleop_thread.isRunning():
            return
        if self.record_thread is not None and self.record_thread.isRunning():
            self.log_panel.warning(f"Finish {self.workflow_label} Record mode before starting Teleop.")
            return
        if self.policy_thread is not None and self.policy_thread.isRunning():
            self.log_panel.warning(f"Stop {self.workflow_label} Run Policy before starting Teleop.")
            return
        if self.open_loop_thread is not None and self.open_loop_thread.isRunning():
            self.log_panel.warning(f"Finish {self.workflow_label} Open-Loop Test before starting Teleop.")
            return
        dialog = TeleopDialog(self.settings.teleop_config(), self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        config = dialog.selected_config()
        self.settings.save_teleop_config(config)
        thread = TeleopThread(config)
        thread.log.connect(self.log_panel.info)
        thread.error.connect(self.log_panel.error)
        thread.state_changed.connect(self._teleop_state_changed)
        thread.stopped.connect(self._teleop_stopped)
        thread.finished.connect(thread.deleteLater)
        self.teleop_thread = thread
        self.teleop_controls.setVisible(True)
        self.stop_teleop_button.setEnabled(True)
        self.teleop_state.setText("Teleop starting")
        self._update_main_buttons()
        thread.start()

    @Slot()
    def stop_teleop(self, wait: bool = False) -> None:
        if self.teleop_thread is None:
            return
        self.stop_teleop_button.setEnabled(False)
        self.teleop_state.setText("Teleop stopping")
        self.teleop_thread.stop()
        if wait:
            self.teleop_thread.wait(5000)

    @Slot(str)
    def _teleop_state_changed(self, state: str) -> None:
        self.teleop_state.setText(f"Teleop {state}")

    @Slot()
    def _teleop_stopped(self) -> None:
        self.teleop_controls.setVisible(False)
        self.stop_teleop_button.setEnabled(False)
        self.teleop_state.setText("Teleop idle")
        self.teleop_thread = None
        self._update_main_buttons()

    @Slot()
    def start_record(self) -> None:
        if self.record_thread is not None and self.record_thread.isRunning():
            self.log_panel.warning(f"{self.workflow_label} Record mode is already running.")
            return
        if self.teleop_thread is not None and self.teleop_thread.isRunning():
            self.log_panel.warning(f"Stop Teleop before starting {self.workflow_label} Record mode.")
            return
        if self.policy_thread is not None and self.policy_thread.isRunning():
            self.log_panel.warning(f"Finish {self.workflow_label} Run Policy before recording.")
            return
        if self.open_loop_thread is not None and self.open_loop_thread.isRunning():
            self.log_panel.warning(f"Finish {self.workflow_label} Open-Loop Test before recording.")
            return
        self._restart_preview_after_record = bool(
            self.front_camera_thread is not None and self.front_camera_thread.isRunning()
        )
        if self._restart_preview_after_record:
            self.log_panel.info(f"Stopping {self.workflow_label} preview before Record mode takes camera ownership.")
            if not self.stop_preview(wait=True):
                self.log_panel.error(f"{self.workflow_label} preview did not stop; Record mode was not started.")
                self._restart_preview_after_record = False
                return
            self.log_panel.info(f"{self.workflow_label} preview stopped for Record mode.")
        thread = self.record_thread_cls(self.config)
        thread.log.connect(self.log_panel.info)
        thread.error.connect(self.log_panel.error)
        thread.state_changed.connect(self._record_state_changed)
        thread.stats_changed.connect(self._record_stats_changed)
        thread.front_frame_ready.connect(self.front_panel.set_frame)
        thread.gripper_frame_ready.connect(self.gripper_panel.set_frame)
        thread.stopped.connect(self._record_stopped)
        thread.finished.connect(self._record_finished)
        self.record_thread = thread
        self.record_controls.setVisible(True)
        self._set_record_controls_enabled(True)
        self.record_next_button.setEnabled(False)
        self.record_state.setText(f"{self.workflow_label} record starting")
        self.log_panel.info(f"{self.workflow_label} Record mode started.")
        self._update_main_buttons()
        thread.start()

    @Slot()
    def record_current_episode(self) -> None:
        if self.record_thread is not None:
            self.record_thread.request_record()

    @Slot()
    def next_recording_episode(self) -> None:
        if self.record_thread is not None:
            self.record_thread.request_next()

    @Slot()
    def rerecord_episode(self) -> None:
        if self.record_thread is not None:
            self.record_thread.request_rerecord()

    @Slot()
    def pause_recording(self) -> None:
        if self.record_thread is not None:
            self.record_thread.request_pause()

    @Slot()
    def finish_recording(self, wait: bool = False) -> None:
        if self.record_thread is None:
            return
        self._set_record_controls_enabled(False)
        self.record_state.setText(f"{self.workflow_label} record stopping")
        thread = self.record_thread
        thread.stop()
        if wait:
            stopped = (not thread.isRunning()) or thread.wait(8000)
            if stopped and self.record_thread is thread:
                self.record_thread = None

    @Slot(str)
    def _record_state_changed(self, state: str) -> None:
        self.record_state.setText(f"{self.workflow_label} record {state}")
        self.record_pause_button.setText("Resume" if state == "paused" else "Pause")
        inactive = {"starting", "stopped", "error"}
        self.record_control_button.setEnabled(state not in {"recording", *inactive})
        self.record_next_button.setEnabled(state == "recording")
        self.record_rerecord_button.setEnabled(state not in inactive)
        self.record_pause_button.setEnabled(state not in inactive)
        self.record_finish_button.setEnabled(state != "stopped")

    @Slot(object)
    def _record_stats_changed(self, stats) -> None:
        if hasattr(stats, "status_text"):
            self.record_status.setText(stats.status_text)

    @Slot()
    def _record_stopped(self) -> None:
        sender = self.sender()
        if sender is not None and self.record_thread is not None and sender is not self.record_thread:
            return
        self.record_controls.setVisible(False)
        self._set_record_controls_enabled(False)
        self.record_state.setText(f"{self.workflow_label} record idle")
        self.record_pause_button.setText("Pause")
        if self._restart_preview_after_record and not self._shutting_down:
            self.log_panel.info(f"Restarting {self.workflow_label} preview after Record mode.")
            QTimer.singleShot(0, self.start_preview)
        self._restart_preview_after_record = False
        self._update_main_buttons()

    @Slot()
    def _record_finished(self) -> None:
        sender = self.sender()
        if sender is not None and sender is self.record_thread:
            self.record_thread = None
            if self.record_controls.isVisible():
                self._record_stopped()

    @Slot()
    def open_run_policy_dialog(self) -> None:
        if self.record_thread is not None and self.record_thread.isRunning():
            self.log_panel.warning(f"Finish {self.workflow_label} Record mode before running policy.")
            return
        if self.teleop_thread is not None and self.teleop_thread.isRunning():
            self.log_panel.warning(f"Stop Teleop before running {self.workflow_label} policy.")
            return
        if self.policy_thread is not None and self.policy_thread.isRunning():
            self.log_panel.warning(f"{self.workflow_label} Run Policy is already running.")
            return
        if self.open_loop_thread is not None and self.open_loop_thread.isRunning():
            self.log_panel.warning(f"Finish {self.workflow_label} Open-Loop Test before running policy.")
            return
        scan_result = RealSenseService.scan_devices()
        dialog = self.policy_dialog_cls(self.policy_config_getter(self.settings, self.config), scan_result, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        policy_config = dialog.selected_config()
        self.policy_config_saver(self.settings, policy_config)
        self._restart_preview_after_policy = bool(
            self.front_camera_thread is not None and self.front_camera_thread.isRunning()
        )
        if self._restart_preview_after_policy:
            self.log_panel.info(f"Stopping {self.workflow_label} preview so policy can access RealSense.")
            if not self.stop_preview(wait=True):
                self.log_panel.error(f"{self.workflow_label} preview did not stop; policy was not started.")
                self._restart_preview_after_policy = False
                return
            self.log_panel.info(f"{self.workflow_label} preview stopped for policy run.")
        thread = self.policy_thread_cls(policy_config)
        thread.log.connect(self.log_panel.info)
        thread.error.connect(self.log_panel.error)
        thread.status_changed.connect(self._policy_status_changed)
        thread.front_frame_ready.connect(self.front_panel.set_frame)
        thread.gripper_frame_ready.connect(self.gripper_panel.set_frame)
        thread.review_requested.connect(self._policy_review_requested)
        thread.policy_finished.connect(self._policy_finished)
        thread.finished.connect(self._policy_thread_finished)
        self.policy_thread = thread
        self.policy_controls.setVisible(True)
        self._set_policy_controls_enabled(True)
        self.policy_next_button.setEnabled(False)
        self.policy_pause_button.setEnabled(False)
        self.policy_status.setText(
            self._policy_status_text(
                policy_config.num_episodes,
                "Starting",
                policy_config.dry_run,
                policy_config.task,
            )
        )
        self.log_panel.info(f"{self.workflow_label} Run Policy setup accepted.")
        self._update_main_buttons()
        thread.start()

    @Slot()
    def run_policy_episode(self) -> None:
        if self.policy_thread is not None:
            self.policy_thread.request_run()

    @Slot()
    def next_policy_episode(self) -> None:
        if self.policy_thread is not None:
            self.policy_thread.request_next()

    @Slot()
    def pause_policy(self) -> None:
        if self.policy_thread is not None:
            self.policy_thread.request_pause()

    @Slot()
    def finish_policy(self, wait: bool = False) -> None:
        if self.policy_thread is None:
            return
        self._set_policy_controls_enabled(False)
        self.policy_state.setText(f"{self.workflow_label} policy stopping")
        thread = self.policy_thread
        thread.stop()
        if wait:
            stopped = (not thread.isRunning()) or thread.wait(8000)
            if stopped and self.policy_thread is thread:
                self.policy_thread = None

    @Slot(object)
    def _policy_status_changed(self, stats) -> None:
        if hasattr(stats, "status_text"):
            self.policy_status.setText(stats.status_text)
            mode = stats.mode.lower()
            self.policy_state.setText(f"{self.workflow_label} policy {mode}")
            running = mode == "running"
            paused = mode == "paused"
            idle = mode == "idle"
            finished = mode in {"finished", "error"}
            self.policy_run_button.setEnabled(idle or paused)
            self.policy_next_button.setEnabled(running or paused)
            self.policy_pause_button.setEnabled(running or paused)
            self.policy_pause_button.setText("Resume" if paused else "Pause")
            self.policy_finish_button.setEnabled(not finished)

    @Slot(int)
    def _policy_review_requested(self, episode_number: int) -> None:
        if self.policy_thread is None:
            return
        message = QMessageBox(self)
        message.setIcon(QMessageBox.Icon.Question)
        message.setWindowTitle(f"Review {self.workflow_label} Policy Episode")
        message.setText(f"Did {self.workflow_label} policy episode {episode_number} run successfully?")
        success_button = message.addButton("Success", QMessageBox.ButtonRole.AcceptRole)
        fail_button = message.addButton("Fail", QMessageBox.ButtonRole.DestructiveRole)
        skip_button = message.addButton("Skip", QMessageBox.ButtonRole.RejectRole)
        message.setDefaultButton(success_button)
        message.exec()
        if self.policy_thread is None:
            return
        clicked = message.clickedButton()
        if clicked is success_button:
            self.policy_thread.record_episode_result("success")
        elif clicked is fail_button:
            self.policy_thread.record_episode_result("fail")
        elif clicked is skip_button:
            self.policy_thread.record_episode_result("skip")
        else:
            self.policy_thread.record_episode_result("skip")

    @Slot(bool, str)
    def _policy_finished(self, success: bool, message: str) -> None:
        sender = self.sender()
        if sender is not None and self.policy_thread is not None and sender is not self.policy_thread:
            return
        self.policy_controls.setVisible(False)
        self._set_policy_controls_enabled(False)
        self.policy_state.setText(f"{self.workflow_label} policy idle")
        self.policy_pause_button.setText("Pause")
        if message and not self._shutting_down:
            if success:
                QMessageBox.information(self, f"{self.workflow_label} Policy Finished", message)
            else:
                QMessageBox.warning(self, f"{self.workflow_label} Policy Stopped", message)
        if self._restart_preview_after_policy and not self._shutting_down:
            self.log_panel.info(f"Restarting {self.workflow_label} preview after policy run.")
            QTimer.singleShot(0, self.start_preview)
        self._restart_preview_after_policy = False
        self._update_main_buttons()

    @Slot()
    def _policy_thread_finished(self) -> None:
        sender = self.sender()
        if sender is not None and sender is self.policy_thread:
            self.policy_thread = None
            if self.policy_controls.isVisible():
                self._policy_finished(False, "")

    @Slot()
    def open_open_loop_dialog(self) -> None:
        if self.open_loop_thread_cls is None or self.open_loop_dialog_cls is None:
            return
        if self.record_thread is not None and self.record_thread.isRunning():
            self.log_panel.warning(f"Finish {self.workflow_label} Record mode before open-loop test.")
            return
        if self.teleop_thread is not None and self.teleop_thread.isRunning():
            self.log_panel.warning(f"Stop Teleop before starting {self.workflow_label} Open-Loop Test.")
            return
        if self.policy_thread is not None and self.policy_thread.isRunning():
            self.log_panel.warning(f"Finish {self.workflow_label} Run Policy before open-loop test.")
            return
        if self.open_loop_thread is not None and self.open_loop_thread.isRunning():
            self.log_panel.warning(f"{self.workflow_label} Open-Loop Test is already running.")
            return
        if self.open_loop_config_getter is None or self.open_loop_config_saver is None:
            return
        dialog = self.open_loop_dialog_cls(self.open_loop_config_getter(self.settings, self.config), self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        config = dialog.selected_config()
        self.open_loop_config_saver(self.settings, config)
        thread = self.open_loop_thread_cls(config)
        thread.log.connect(self.log_panel.info)
        thread.error.connect(self.log_panel.error)
        thread.status_changed.connect(self._open_loop_status_changed)
        thread.finished_test.connect(self._open_loop_finished)
        thread.finished.connect(thread.deleteLater)
        self.open_loop_thread = thread
        self.open_loop_status.setText(
            f"{self.workflow_label} Open-Loop Test    Episode: 0/0    Frame: 0/0    "
            "Mean L1: 0.0000    Mean latency: 0 ms    Mode: Starting"
        )
        self.open_loop_controls.setVisible(True)
        self.open_loop_stop_button.setEnabled(True)
        self.open_loop_close_button.setEnabled(False)
        self.log_panel.info(f"{self.workflow_label} open-loop setup accepted.")
        self.log_panel.info(f"{self.workflow_label} open-loop test started. No robot motors will be connected.")
        self._update_main_buttons()
        thread.start()

    @Slot()
    def stop_open_loop(self) -> None:
        if self.open_loop_thread is None:
            return
        self.open_loop_stop_button.setEnabled(False)
        self.open_loop_thread.stop()

    @Slot()
    def close_open_loop(self, wait: bool = False) -> None:
        if self.open_loop_thread is not None and self.open_loop_thread.isRunning():
            self.stop_open_loop()
            if wait:
                self.open_loop_thread.wait(8000)
            return
        self.open_loop_controls.setVisible(False)

    @Slot(object)
    def _open_loop_status_changed(self, stats) -> None:
        if hasattr(stats, "status_text"):
            self.open_loop_status.setText(stats.status_text)

    @Slot(bool, str)
    def _open_loop_finished(self, success: bool, message: str) -> None:
        self.open_loop_thread = None
        self.open_loop_stop_button.setEnabled(False)
        self.open_loop_close_button.setEnabled(True)
        self._update_main_buttons()
        if message and not self._shutting_down:
            if success:
                QMessageBox.information(self, f"{self.workflow_label} Open-Loop Test Finished", message)
            else:
                QMessageBox.warning(self, f"{self.workflow_label} Open-Loop Test Stopped", message)

    def _set_record_controls_enabled(self, enabled: bool) -> None:
        for button in self.record_buttons:
            button.setEnabled(enabled)

    def _set_policy_controls_enabled(self, enabled: bool) -> None:
        for button in self.policy_buttons:
            button.setEnabled(enabled)

    def _update_main_buttons(self) -> None:
        teleop_running = self.teleop_thread is not None and self.teleop_thread.isRunning()
        record_running = self.record_thread is not None and self.record_thread.isRunning()
        policy_running = self.policy_thread is not None and self.policy_thread.isRunning()
        open_loop_running = self.open_loop_thread is not None and self.open_loop_thread.isRunning()
        idle = not teleop_running and not record_running and not policy_running and not open_loop_running
        self.teleoperate_button.setEnabled(idle)
        self.record_button.setEnabled(idle)
        self.run_policy_button.setEnabled(idle)
        self.open_loop_button.setEnabled(idle)

    def _policy_status_text(self, total: int, mode: str, dry_run: bool, task: str) -> str:
        extra = "Server latency: 0 ms" if self.policy_status_extra == "latency" else "Step: 0"
        dry_run_text = f"    Dry run: {dry_run}" if self.policy_show_dry_run else ""
        return (
            f"{self.policy_episode_label}: 1/{total}    Mode: {mode}    {extra}    "
            f"Successful Runs: 0/{total}    Failed: 0    Skipped: 0    "
            f"{dry_run_text}    Task: {task}"
        )

    def _refresh_workspace_labels(self) -> None:
        self.title.setText(
            f"{self.workflow_label} Workspace - {self.config.front_camera_serial} - "
            f"{self.config.front_width}x{self.config.front_height} @ {self.config.front_fps}fps"
        )
        self.record_status.setText(
            f"Episode: 1/{self.config.num_episodes}    Mode: Ready    Frames: 0    Task: {self.config.task}"
        )
        self.policy_status.setText(
            self._policy_status_text(
                getattr(self.config, "num_episodes", 1),
                "Idle",
                True,
                getattr(self.config, "task", ""),
            )
        )

    def shutdown(self) -> None:
        self._shutting_down = True
        self.close_open_loop(wait=True)
        self.finish_policy(wait=True)
        self.finish_recording(wait=True)
        self.stop_teleop(wait=True)
        self.stop_preview(wait=True)
