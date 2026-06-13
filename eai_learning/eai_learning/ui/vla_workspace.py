from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from eai_learning.config import VLAConfig
from eai_learning.services.pi0_camera_service import OpenCVCameraThread
from eai_learning.services.realsense_service import RealSenseCameraThread
from eai_learning.services.settings_service import SettingsStore
from eai_learning.services.vla_open_loop_service import VLAOpenLoopThread
from eai_learning.services.vla_record_service import VLARecordThread
from eai_learning.services.vla_run_service import VLARunThread
from eai_learning.ui.log_panel import LogPanel
from eai_learning.ui.vla_open_loop_dialog import VLAOpenLoopDialog
from eai_learning.ui.vla_record_dialog import VLARecordDialog
from eai_learning.ui.vla_run_dialog import VLARunDialog
from eai_learning.ui.vla_server_dialog import VLAServerDialog
from eai_learning.ui.video_panel import VideoPanel


class VLAWorkspace(QWidget):
    leave_requested = Signal()

    def __init__(self, config: VLAConfig, settings: SettingsStore | None = None, parent=None) -> None:
        super().__init__(parent)
        self.config = config
        self.settings = settings or SettingsStore()
        self.front_camera_thread: RealSenseCameraThread | None = None
        self.gripper_camera_thread: OpenCVCameraThread | None = None
        self.record_thread: VLARecordThread | None = None
        self.run_thread: VLARunThread | None = None
        self.open_loop_thread: VLAOpenLoopThread | None = None
        self._restart_preview_after_record = False
        self._restart_preview_after_run = False
        self._shutting_down = False
        self._last_report_path = ""

        self.back_button = QPushButton("Home")
        self.back_button.clicked.connect(self.leave_requested)
        self.title = QLabel(
            f"VLA Evaluation - {config.front_camera_serial} - "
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

        info_box = QGroupBox("Server")
        info_layout = QVBoxLayout(info_box)
        self.server_info = QLabel(
            f"Remote policy server: http://{config.server_host}:{config.server_port}\n"
            "Model is selected by the command running on the GPU server.\n"
            f"Task: {config.task}"
        )
        self.server_info.setWordWrap(True)
        info_layout.addWidget(self.server_info)
        self.server_line = QLabel(f"Mac bridge server: http://{config.server_host}:{config.server_port}")
        self.server_line.setStyleSheet("font-size: 18px; font-weight: 700; color: #0f172a;")
        self.server_line.setWordWrap(True)
        info_layout.addWidget(self.server_line)

        self.status = QLabel(
            f"Trial: 1/{config.num_trials}    Mode: Idle    Success: 0/{config.num_trials}    "
            f"Failed: 0    Skipped: 0    Last latency: 0 ms    Avg latency: 0 ms    "
            f"Dry run: {config.dry_run}    Task: {config.task}"
        )
        self.status.setMinimumHeight(52)
        self.status.setStyleSheet(
            "font-size: 22px; font-weight: 700; color: #0f172a; "
            "background: #fef9c3; border: 1px solid #fde047; "
            "border-radius: 6px; padding: 8px 12px;"
        )

        self.record_button = QPushButton("Record")
        self.record_button.setProperty("primary", True)
        self.setup_button = QPushButton("Setup / Server")
        self.run_policy_button = QPushButton("Run Policy")
        self.open_loop_button = QPushButton("Open-Loop Test")
        self.record_button.clicked.connect(self.start_record)
        self.setup_button.clicked.connect(self.open_setup_dialog)
        self.run_policy_button.clicked.connect(self.open_run_policy_dialog)
        self.open_loop_button.clicked.connect(self.open_open_loop_dialog)
        main_actions = QHBoxLayout()
        main_actions.addWidget(self.record_button)
        main_actions.addWidget(self.setup_button)
        main_actions.addWidget(self.run_policy_button)
        main_actions.addWidget(self.open_loop_button)
        main_actions.addStretch(1)

        self.record_state = QLabel("VLA record idle")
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

        self.policy_state = QLabel("VLA policy idle")
        self.policy_state.setProperty("muted", True)
        self.run_button = QPushButton("Run")
        self.run_button.setProperty("primary", True)
        self.next_button = QPushButton("Next")
        self.pause_button = QPushButton("Pause")
        self.finish_button = QPushButton("Finish")
        self.success_button = QPushButton("Mark Success")
        self.fail_button = QPushButton("Mark Fail")
        self.skip_button = QPushButton("Mark Skip")
        self.save_report_button = QPushButton("Save Report")
        self.run_button.clicked.connect(self.run_trial)
        self.next_button.clicked.connect(self.next_trial)
        self.pause_button.clicked.connect(self.pause_trial)
        self.finish_button.clicked.connect(self.finish_run)
        self.success_button.clicked.connect(lambda: self.mark_trial("success"))
        self.fail_button.clicked.connect(lambda: self.mark_trial("fail"))
        self.skip_button.clicked.connect(lambda: self.mark_trial("skip"))
        self.save_report_button.clicked.connect(self.save_report)
        controls = QHBoxLayout()
        for button in (
            self.run_button,
            self.next_button,
            self.pause_button,
            self.finish_button,
            self.success_button,
            self.fail_button,
            self.skip_button,
            self.save_report_button,
        ):
            controls.addWidget(button)
        controls.addStretch(1)
        self.policy_controls = QWidget()
        policy_layout = QVBoxLayout(self.policy_controls)
        policy_layout.setContentsMargins(0, 0, 0, 0)
        policy_layout.setSpacing(8)
        policy_layout.addWidget(self.policy_state)
        policy_layout.addWidget(self.status)
        policy_layout.addLayout(controls)
        self.policy_controls.setVisible(False)

        self.open_loop_status = QLabel(
            "Open-Loop Test    Episode: 0/0    Frame: 0/0    Mean L1: 0.0000    "
            "Mean latency: 0 ms    Mode: Idle"
        )
        self.open_loop_status.setMinimumHeight(42)
        self.open_loop_status.setStyleSheet(
            "font-size: 22px; font-weight: 700; color: #0f172a; "
            "background: #f5f3ff; border: 1px solid #c4b5fd; "
            "border-radius: 6px; padding: 8px 12px;"
        )
        self.open_loop_pause_button = QPushButton("Pause")
        self.open_loop_stop_button = QPushButton("Stop")
        self.open_loop_finish_button = QPushButton("Finish")
        self.open_loop_pause_button.clicked.connect(self.pause_open_loop)
        self.open_loop_stop_button.clicked.connect(self.stop_open_loop)
        self.open_loop_finish_button.clicked.connect(self.finish_open_loop)
        self.open_loop_controls = QWidget()
        open_loop_layout = QVBoxLayout(self.open_loop_controls)
        open_loop_layout.setContentsMargins(0, 0, 0, 0)
        open_loop_layout.setSpacing(8)
        open_loop_actions = QHBoxLayout()
        for button in (self.open_loop_pause_button, self.open_loop_stop_button, self.open_loop_finish_button):
            open_loop_actions.addWidget(button)
        open_loop_actions.addStretch(1)
        open_loop_layout.addWidget(self.open_loop_status)
        open_loop_layout.addLayout(open_loop_actions)
        self.open_loop_controls.setVisible(False)
        self._set_open_loop_controls_enabled(False)

        self.log_panel = LogPanel()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(14)
        layout.addLayout(header)
        layout.addWidget(views, 1)
        layout.addWidget(info_box)
        layout.addLayout(main_actions)
        layout.addWidget(self.record_controls)
        layout.addWidget(self.policy_controls)
        layout.addWidget(self.open_loop_controls)
        layout.addWidget(self.log_panel)

        self._set_mode_buttons("idle")
        self._update_main_buttons()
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
    def start_record(self) -> None:
        if self.record_thread is not None and self.record_thread.isRunning():
            self.log_panel.warning("VLA Record mode is already running.")
            return
        if self.run_thread is not None and self.run_thread.isRunning():
            self.log_panel.warning("Finish VLA Run Policy before recording.")
            return
        if self.open_loop_thread is not None and self.open_loop_thread.isRunning():
            self.log_panel.warning("Finish VLA Open-Loop Test before recording.")
            return

        dialog = VLARecordDialog(self.config, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self.config = dialog.selected_config()
        self.settings.save_vla_config(self.config)
        self._refresh_workspace_labels()

        self._restart_preview_after_record = bool(
            self.front_camera_thread is not None and self.front_camera_thread.isRunning()
        )
        if self._restart_preview_after_record:
            self.log_panel.info("Stopping VLA preview before Record mode takes camera ownership.")
            if not self.stop_preview(wait=True):
                self.log_panel.error("VLA preview did not stop; Record mode was not started.")
                self._restart_preview_after_record = False
                return
            self.log_panel.info("VLA preview stopped for Record mode.")
        thread = VLARecordThread(self.config)
        thread.log.connect(self.log_panel.info)
        thread.error.connect(self.log_panel.error)
        thread.state_changed.connect(self._record_state_changed)
        thread.stats_changed.connect(self._record_stats_changed)
        thread.front_frame_ready.connect(self.front_panel.set_frame)
        thread.stopped.connect(self._record_stopped)
        thread.finished.connect(self._record_finished)
        self.record_thread = thread
        self.record_controls.setVisible(True)
        self._set_record_controls_enabled(True)
        self.record_next_button.setEnabled(False)
        self.record_state.setText("VLA record starting")
        self.log_panel.info("VLA Record mode started.")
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
        self.record_state.setText("VLA record stopping")
        thread = self.record_thread
        thread.stop()
        if wait:
            stopped = (not thread.isRunning()) or thread.wait(8000)
            if stopped and self.record_thread is thread:
                self.record_thread = None

    @Slot(str)
    def _record_state_changed(self, state: str) -> None:
        self.record_state.setText(f"VLA record {state}")
        self.record_pause_button.setText("Resume" if state == "paused" else "Pause")
        inactive = {"starting", "stopped", "error", "finished"}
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
        self.record_state.setText("VLA record idle")
        self.record_pause_button.setText("Pause")
        if self._restart_preview_after_record and not self._shutting_down:
            self.log_panel.info("Restarting VLA preview after Record mode.")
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
    def open_setup_dialog(self) -> None:
        if self.record_thread is not None and self.record_thread.isRunning():
            QMessageBox.warning(self, "VLA Setup", "Finish VLA Record mode before changing setup.")
            return
        if self.run_thread is not None and self.run_thread.isRunning():
            QMessageBox.warning(self, "VLA Setup", "Finish VLA Run Policy before changing setup.")
            return
        if self.open_loop_thread is not None and self.open_loop_thread.isRunning():
            QMessageBox.warning(self, "VLA Setup", "Finish VLA Open-Loop Test before changing setup.")
            return
        dialog = VLAServerDialog(self.config, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self.config = dialog.selected_config()
        self.settings.save_vla_config(self.config)
        self._refresh_workspace_labels()
        self.log_panel.info(
            f"VLA setup updated. Mac bridge server: "
            f"http://{self.config.server_host}:{self.config.server_port}"
        )

    @Slot()
    def open_run_policy_dialog(self) -> None:
        if self.record_thread is not None and self.record_thread.isRunning():
            self.log_panel.warning("Finish VLA Record mode before running policy.")
            return
        if self.run_thread is not None and self.run_thread.isRunning():
            self.log_panel.warning("VLA Run Policy is already running.")
            return
        if self.open_loop_thread is not None and self.open_loop_thread.isRunning():
            self.log_panel.warning("Finish VLA Open-Loop Test before running policy.")
            return
        dialog = VLARunDialog(self.config, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        config = dialog.selected_config()
        if not config.dry_run:
            message = QMessageBox(self)
            message.setIcon(QMessageBox.Icon.Warning)
            message.setWindowTitle("Run Real VLA Policy?")
            message.setText("This will send clamped actions to the robot. Keep emergency stop ready.")
            cancel_button = message.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
            start_button = message.addButton("Start Real VLA", QMessageBox.ButtonRole.DestructiveRole)
            message.setDefaultButton(cancel_button)
            message.exec()
            if message.clickedButton() is not start_button:
                return
        self.config = config
        self.settings.save_vla_config(config)
        self._refresh_workspace_labels()
        self._start_run_thread()

    @Slot()
    def run_trial(self) -> None:
        if self.run_thread is not None:
            self.run_thread.request_run()

    @Slot()
    def next_trial(self) -> None:
        if self.run_thread is not None:
            self.run_thread.request_next()

    @Slot()
    def pause_trial(self) -> None:
        if self.run_thread is not None:
            self.run_thread.request_pause()

    @Slot()
    def finish_run(self, wait: bool = False) -> None:
        if self.run_thread is None:
            return
        self._set_mode_buttons("stopping")
        thread = self.run_thread
        thread.stop()
        if wait:
            stopped = (not thread.isRunning()) or thread.wait(8000)
            if stopped and self.run_thread is thread:
                self.run_thread = None

    def mark_trial(self, result: str) -> None:
        if self.run_thread is not None:
            self.run_thread.record_trial_result(result)

    @Slot()
    def save_report(self) -> None:
        if self.run_thread is not None and self.run_thread.isRunning():
            self.run_thread.request_save_report()
        elif self._last_report_path:
            self.log_panel.info(f"Latest VLA report: {self._last_report_path}")
        else:
            self.log_panel.warning("No VLA report is available yet. Run at least one trial first.")

    @Slot()
    def open_open_loop_dialog(self) -> None:
        if self.record_thread is not None and self.record_thread.isRunning():
            QMessageBox.warning(self, "VLA Open-Loop Test", "Finish VLA Record mode first.")
            return
        if self.run_thread is not None and self.run_thread.isRunning():
            QMessageBox.warning(self, "VLA Open-Loop Test", "Finish the closed-loop VLA run first.")
            return
        if self.open_loop_thread is not None and self.open_loop_thread.isRunning():
            QMessageBox.warning(self, "VLA Open-Loop Test", "An open-loop test is already running.")
            return
        open_loop_config = replace(
            self.settings.vla_open_loop_config(),
            server_host=self.config.server_host,
            server_port=self.config.server_port,
            override_task=self.config.task,
        )
        self.log_panel.info(
            f"Opening VLA Open-Loop Test with Mac bridge server: "
            f"http://{open_loop_config.server_host}:{open_loop_config.server_port}"
        )
        dialog = VLAOpenLoopDialog(open_loop_config, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        config = dialog.selected_config()
        self.settings.save_vla_open_loop_config(config)
        self._start_open_loop(config)

    def _start_open_loop(self, config) -> None:
        thread = VLAOpenLoopThread(config)
        thread.log.connect(self.log_panel.info)
        thread.error.connect(self.log_panel.error)
        thread.status_changed.connect(self._open_loop_status_changed)
        thread.finished_test.connect(self._open_loop_finished)
        thread.finished.connect(thread.deleteLater)
        self.open_loop_thread = thread
        self.log_panel.info("VLA open-loop setup accepted.")
        self.log_panel.info("VLA open-loop test started. No robot motors will be connected.")
        self.open_loop_controls.setVisible(True)
        self._set_open_loop_controls_enabled(True)
        self._set_closed_loop_buttons_enabled(False)
        self._update_main_buttons()
        thread.start()

    @Slot()
    def pause_open_loop(self) -> None:
        if self.open_loop_thread is not None:
            self.open_loop_thread.request_pause()

    @Slot()
    def stop_open_loop(self) -> None:
        if self.open_loop_thread is not None:
            self._set_open_loop_controls_enabled(False)
            self.open_loop_stop_button.setEnabled(False)
            self.open_loop_thread.stop()

    @Slot()
    def finish_open_loop(self, wait: bool = False) -> None:
        if self.open_loop_thread is not None and self.open_loop_thread.isRunning():
            self.stop_open_loop()
            if wait:
                self.open_loop_thread.wait(8000)
            return
        self.open_loop_controls.setVisible(False)
        self._set_open_loop_controls_enabled(False)
        self._set_mode_buttons("idle")
        self._update_main_buttons()

    @Slot(object)
    def _open_loop_status_changed(self, stats) -> None:
        if hasattr(stats, "status_text"):
            self.open_loop_status.setText(stats.status_text)
            mode = str(stats.mode).lower()
            self.open_loop_pause_button.setText("Resume" if mode == "paused" else "Pause")

    @Slot(bool, str)
    def _open_loop_finished(self, success: bool, message: str) -> None:
        self.open_loop_thread = None
        self._set_open_loop_controls_enabled(False)
        self.open_loop_finish_button.setEnabled(True)
        self.open_loop_finish_button.setText("Close")
        self._set_mode_buttons("idle")
        self._update_main_buttons()
        if not self._shutting_down:
            if success:
                QMessageBox.information(self, "VLA Open-Loop Test Finished", message)
            else:
                QMessageBox.warning(self, "VLA Open-Loop Test Stopped", message)

    def _start_run_thread(self) -> bool:
        self._restart_preview_after_run = bool(
            self.front_camera_thread is not None and self.front_camera_thread.isRunning()
        )
        if self._restart_preview_after_run:
            self.log_panel.info("Stopping VLA preview so evaluation can access RealSense.")
            if not self.stop_preview(wait=True):
                self.log_panel.error("VLA preview did not stop; evaluation was not started.")
                self._restart_preview_after_run = False
                return False
            self.log_panel.info("VLA preview stopped for evaluation.")
        thread = VLARunThread(self.config)
        thread.log.connect(self.log_panel.info)
        thread.error.connect(self.log_panel.error)
        thread.status_changed.connect(self._status_changed)
        thread.front_frame_ready.connect(self.front_panel.set_frame)
        thread.gripper_frame_ready.connect(self.gripper_panel.set_frame)
        thread.report_saved.connect(self._report_saved)
        thread.finished_run.connect(self._run_finished)
        thread.finished.connect(self._run_thread_finished)
        self.run_thread = thread
        self.log_panel.info("VLA evaluation started.")
        self.policy_controls.setVisible(True)
        self._set_mode_buttons("starting")
        self._update_main_buttons()
        thread.start()
        return True

    @Slot(object)
    def _status_changed(self, stats) -> None:
        if hasattr(stats, "status_text"):
            self.status.setText(stats.status_text)
            self.policy_state.setText(f"VLA policy {str(stats.mode).lower()}")
            self._set_mode_buttons(str(stats.mode).lower())

    @Slot(str)
    def _report_saved(self, path: str) -> None:
        self._last_report_path = path
        self.log_panel.info(f"VLA report saved: {path}")

    @Slot(bool, str)
    def _run_finished(self, success: bool, message: str) -> None:
        sender = self.sender()
        if sender is not None and self.run_thread is not None and sender is not self.run_thread:
            return
        self.policy_controls.setVisible(False)
        self.policy_state.setText("VLA policy idle")
        self._set_mode_buttons("idle")
        self._update_main_buttons()
        if message and not self._shutting_down:
            if success:
                QMessageBox.information(self, "VLA Evaluation Finished", message)
            else:
                QMessageBox.warning(self, "VLA Evaluation Stopped", message)
        if self._restart_preview_after_run and not self._shutting_down:
            self.log_panel.info("Restarting VLA preview after evaluation.")
            QTimer.singleShot(0, self.start_preview)
        self._restart_preview_after_run = False

    @Slot()
    def _run_thread_finished(self) -> None:
        sender = self.sender()
        if sender is not None and sender is self.run_thread:
            self.run_thread = None
            if self.policy_controls.isVisible():
                self._run_finished(False, "")

    def _set_mode_buttons(self, mode: str) -> None:
        open_loop_active = self.open_loop_thread is not None and self.open_loop_thread.isRunning()
        record_active = self.record_thread is not None and self.record_thread.isRunning()
        running = mode == "running"
        paused = mode == "paused"
        review = mode == "review"
        starting = mode in {"starting", "stopping"}
        idle = mode in {"idle", "finished", "error"}
        self.run_button.setEnabled((idle or paused) and not starting and not open_loop_active and not record_active)
        self.next_button.setEnabled((running or paused) and not starting and not open_loop_active and not record_active)
        self.pause_button.setEnabled((running or paused) and not starting and not open_loop_active and not record_active)
        self.pause_button.setText("Resume" if paused else "Pause")
        self.finish_button.setEnabled(self.run_thread is not None and not starting and not open_loop_active and not record_active)
        self.success_button.setEnabled(review and not open_loop_active and not record_active)
        self.fail_button.setEnabled(review and not open_loop_active and not record_active)
        self.skip_button.setEnabled(review and not open_loop_active and not record_active)
        self.save_report_button.setEnabled(not starting and not open_loop_active and not record_active)
        self._update_main_buttons()

    def _set_record_controls_enabled(self, enabled: bool) -> None:
        for button in self.record_buttons:
            button.setEnabled(enabled)

    def _set_open_loop_controls_enabled(self, enabled: bool) -> None:
        self.open_loop_pause_button.setEnabled(enabled)
        self.open_loop_stop_button.setEnabled(enabled)
        self.open_loop_finish_button.setEnabled(enabled)
        self.open_loop_finish_button.setText("Finish")

    def _set_closed_loop_buttons_enabled(self, enabled: bool) -> None:
        for button in (
            self.run_button,
            self.next_button,
            self.pause_button,
            self.finish_button,
            self.success_button,
            self.fail_button,
            self.skip_button,
            self.save_report_button,
            self.open_loop_button,
            self.setup_button,
        ):
            button.setEnabled(enabled)

    def _update_main_buttons(self) -> None:
        record_running = self.record_thread is not None and self.record_thread.isRunning()
        policy_running = self.run_thread is not None and self.run_thread.isRunning()
        open_loop_running = self.open_loop_thread is not None and self.open_loop_thread.isRunning()
        idle = not record_running and not policy_running and not open_loop_running
        self.record_button.setEnabled(idle)
        self.setup_button.setEnabled(idle)
        self.run_policy_button.setEnabled(idle)
        self.open_loop_button.setEnabled(idle)

    def _refresh_workspace_labels(self) -> None:
        self.title.setText(
            f"VLA Evaluation - {self.config.front_camera_serial} - "
            f"{self.config.front_width}x{self.config.front_height} @ {self.config.front_fps}fps"
        )
        self.server_info.setText(
            f"Remote policy server: http://{self.config.server_host}:{self.config.server_port}\n"
            "Model is selected by the command running on the GPU server.\n"
            f"Task: {self.config.task}"
        )
        self.server_line.setText(f"Mac bridge server: http://{self.config.server_host}:{self.config.server_port}")
        self.record_status.setText(
            f"Episode: 1/{self.config.num_episodes}    Mode: Ready    Frames: 0    Task: {self.config.task}"
        )
        self.status.setText(
            f"Trial: 1/{self.config.num_trials}    Mode: Idle    Success: 0/{self.config.num_trials}    "
            f"Failed: 0    Skipped: 0    Last latency: 0 ms    Avg latency: 0 ms    "
            f"Dry run: {self.config.dry_run}    Task: {self.config.task}"
        )

    def shutdown(self) -> None:
        self._shutting_down = True
        self.finish_open_loop(wait=True)
        self.finish_run(wait=True)
        self.finish_recording(wait=True)
        self.stop_preview(wait=True)
