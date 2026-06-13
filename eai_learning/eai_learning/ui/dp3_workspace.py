from __future__ import annotations

from PySide6.QtCore import QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QDialog,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from eai_learning.config import CameraConfig
from eai_learning.services.calibration_service import CalibrationStats, CalibrationThread
from eai_learning.services.dp3_open_loop_service import DP3OpenLoopStats, DP3OpenLoopThread
from eai_learning.services.export_service import ExportThread
from eai_learning.services.pointcloud_service import PointCloudThread
from eai_learning.services.record_service import RecordStats, RecordThread
from eai_learning.services.realsense_service import RealSenseCameraThread
from eai_learning.services.run_policy_service import RunPolicyStats, RunPolicyThread
from eai_learning.services.settings_service import SettingsStore
from eai_learning.services.teleop_service import TeleopThread
from eai_learning.ui.calibration_dialog import CalibrationDialog
from eai_learning.ui.dp3_open_loop_dialog import DP3OpenLoopDialog
from eai_learning.ui.export_dialog import ExportDialog
from eai_learning.ui.log_panel import LogPanel
from eai_learning.ui.pointcloud_dialog import PointCloudDialog
from eai_learning.ui.record_dialog import RecordDialog
from eai_learning.ui.run_policy_dialog import RunPolicyDialog
from eai_learning.ui.teleop_dialog import TeleopDialog
from eai_learning.ui.video_panel import VideoPanel


class DP3Workspace(QWidget):
    leave_requested = Signal()

    def __init__(self, camera_config: CameraConfig, settings: SettingsStore | None = None, parent=None) -> None:
        super().__init__(parent)
        self.camera_config = camera_config
        self.settings = settings or SettingsStore()
        self.camera_thread: RealSenseCameraThread | None = None
        self.teleop_thread: TeleopThread | None = None
        self.calibration_thread: CalibrationThread | None = None
        self.pointcloud_thread: PointCloudThread | None = None
        self.record_thread: RecordThread | None = None
        self.export_thread: ExportThread | None = None
        self.run_policy_thread: RunPolicyThread | None = None
        self.open_loop_thread: DP3OpenLoopThread | None = None
        self._latest_rgb = None
        self._latest_depth_raw = None
        self._latest_intrinsics = None
        self._restart_camera_after_pointcloud = False
        self._restart_camera_after_record = False
        self._restart_camera_after_policy = False
        self._shutting_down = False

        self.back_button = QPushButton("Home")
        self.back_button.clicked.connect(self.leave_requested)

        self.title = QLabel(f"DP3 Workspace - {camera_config.serial} - {camera_config.profile_label}")
        self.title.setProperty("sectionTitle", True)
        self.camera_state = QLabel("Camera starting")
        self.camera_state.setProperty("muted", True)
        self.camera_button = QPushButton("Stop Camera")
        self.camera_button.clicked.connect(self.toggle_camera)

        header = QHBoxLayout()
        header.addWidget(self.back_button)
        header.addWidget(self.title, 1)
        header.addWidget(self.camera_state)
        header.addWidget(self.camera_button)

        self.rgb_panel = VideoPanel("RGB")
        self.depth_panel = VideoPanel("Depth")
        views = QSplitter()
        views.addWidget(self.rgb_panel)
        views.addWidget(self.depth_panel)
        views.setSizes([640, 640])
        views.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.teleoperate_button = QPushButton("Teleoperate")
        self.teleoperate_button.setProperty("primary", True)
        self.teleoperate_button.clicked.connect(self.open_teleop_dialog)
        self.calibrate_button = QPushButton("Calibrate")
        self.calibrate_button.clicked.connect(self.open_calibration_dialog)
        self.pointcloud_button = QPushButton("Point Cloud")
        self.pointcloud_button.clicked.connect(self.start_pointcloud)
        self.record_button = QPushButton("Record")
        self.record_button.clicked.connect(self.open_record_dialog)
        self.export_button = QPushButton("Export")
        self.export_button.clicked.connect(self.open_export_dialog)
        self.run_policy_button = QPushButton("Run Policy")
        self.run_policy_button.clicked.connect(self.open_run_policy_dialog)
        self.open_loop_button = QPushButton("Open-Loop Test")
        self.open_loop_button.clicked.connect(self.open_open_loop_dialog)

        actions = QGridLayout()
        actions.setHorizontalSpacing(10)
        actions.setVerticalSpacing(10)
        for index, button in enumerate(
            [
                self.teleoperate_button,
                self.calibrate_button,
                self.pointcloud_button,
                self.record_button,
                self.export_button,
                self.run_policy_button,
                self.open_loop_button,
            ]
        ):
            actions.addWidget(button, 0, index)

        self.stop_teleop_button = QPushButton("Stop Teleop")
        self.stop_teleop_button.clicked.connect(self.stop_teleop)
        self.teleop_state = QLabel("Teleop running")
        self.teleop_state.setProperty("muted", True)
        self.teleop_controls = QWidget()
        teleop_controls_layout = QHBoxLayout(self.teleop_controls)
        teleop_controls_layout.setContentsMargins(0, 0, 0, 0)
        teleop_controls_layout.addWidget(self.stop_teleop_button)
        teleop_controls_layout.addWidget(self.teleop_state)
        teleop_controls_layout.addStretch(1)
        self.teleop_controls.setVisible(False)

        self.calibration_state = QLabel("Calibration idle")
        self.calibration_state.setProperty("muted", True)
        self.calibration_status = QLabel("Frames: 0    Last RMSE: -    Last image: -")
        self.calibration_status.setMinimumHeight(42)
        self.calibration_status.setStyleSheet(
            "font-size: 22px; font-weight: 700; color: #0f172a; "
            "background: #fff7ed; border: 1px solid #fdba74; "
            "border-radius: 6px; padding: 8px 12px;"
        )

        self.freeze_button = QPushButton("Freeze")
        self.release_button = QPushButton("Release")
        self.capture_button = QPushButton("Capture")
        self.delete_last_button = QPushButton("Delete Last")
        self.finish_button = QPushButton("Finish")
        self.freeze_button.clicked.connect(self.freeze_calibration)
        self.release_button.clicked.connect(self.release_calibration)
        self.capture_button.clicked.connect(self.capture_calibration)
        self.delete_last_button.clicked.connect(self.delete_last_calibration)
        self.finish_button.clicked.connect(self.finish_calibration)
        self.calibration_buttons = [
            self.freeze_button,
            self.release_button,
            self.capture_button,
            self.delete_last_button,
            self.finish_button,
        ]
        self.calibration_controls = QWidget()
        calibration_controls_layout = QVBoxLayout(self.calibration_controls)
        calibration_controls_layout.setContentsMargins(0, 0, 0, 0)
        calibration_controls_layout.setSpacing(8)
        calibration_actions = QHBoxLayout()
        for button in self.calibration_buttons:
            calibration_actions.addWidget(button)
        calibration_actions.addStretch(1)
        calibration_controls_layout.addWidget(self.calibration_state)
        calibration_controls_layout.addWidget(self.calibration_status)
        calibration_controls_layout.addLayout(calibration_actions)
        self.calibration_controls.setVisible(False)
        self._set_calibration_controls_enabled(False)

        self.record_state = QLabel("Record idle")
        self.record_state.setProperty("muted", True)
        self.record_status = QLabel("Episode: 1/90    Mode: Ready    Frames: 0")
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
        record_controls_layout = QVBoxLayout(self.record_controls)
        record_controls_layout.setContentsMargins(0, 0, 0, 0)
        record_controls_layout.setSpacing(8)
        record_actions = QHBoxLayout()
        for button in self.record_buttons:
            record_actions.addWidget(button)
        record_actions.addStretch(1)
        record_controls_layout.addWidget(self.record_state)
        record_controls_layout.addWidget(self.record_status)
        record_controls_layout.addLayout(record_actions)
        self.record_controls.setVisible(False)
        self._set_record_controls_enabled(False)

        self.policy_state = QLabel("Policy idle")
        self.policy_state.setProperty("muted", True)
        self.policy_status = QLabel(
            "Policy Episode: 1/1    Mode: Idle    Step: 0    "
            "Successful Runs: 0/1    Failed Runs: 0    Dry run: True"
        )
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
        policy_controls_layout = QVBoxLayout(self.policy_controls)
        policy_controls_layout.setContentsMargins(0, 0, 0, 0)
        policy_controls_layout.setSpacing(8)
        policy_actions = QHBoxLayout()
        for button in self.policy_buttons:
            policy_actions.addWidget(button)
        policy_actions.addStretch(1)
        policy_controls_layout.addWidget(self.policy_state)
        policy_controls_layout.addWidget(self.policy_status)
        policy_controls_layout.addLayout(policy_actions)
        self.policy_controls.setVisible(False)
        self._set_policy_controls_enabled(False)

        self.open_loop_status = QLabel(
            "DP3 Open-Loop Test    Episode: 0/0    Frame: 0/0    "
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
        open_loop_controls_layout = QVBoxLayout(self.open_loop_controls)
        open_loop_controls_layout.setContentsMargins(0, 0, 0, 0)
        open_loop_controls_layout.setSpacing(8)
        open_loop_actions = QHBoxLayout()
        open_loop_actions.addWidget(self.open_loop_stop_button)
        open_loop_actions.addWidget(self.open_loop_close_button)
        open_loop_actions.addStretch(1)
        open_loop_controls_layout.addWidget(self.open_loop_status)
        open_loop_controls_layout.addLayout(open_loop_actions)
        self.open_loop_controls.setVisible(False)
        self.open_loop_stop_button.setEnabled(False)
        self.open_loop_close_button.setEnabled(False)

        self.log_panel = LogPanel()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(14)
        layout.addLayout(header)
        layout.addWidget(views, 1)
        layout.addLayout(actions)
        layout.addWidget(self.teleop_controls)
        layout.addWidget(self.calibration_controls)
        layout.addWidget(self.record_controls)
        layout.addWidget(self.policy_controls)
        layout.addWidget(self.open_loop_controls)
        layout.addWidget(self.log_panel)

        QTimer.singleShot(0, self.start_camera)

    @Slot()
    def start_camera(self) -> None:
        if self.camera_thread is not None and self.camera_thread.isRunning():
            return
        self.camera_state.setText("Camera starting")
        self.camera_button.setEnabled(False)
        self.rgb_panel.clear_frame("Starting")
        self.depth_panel.clear_frame("Starting")

        thread = RealSenseCameraThread(self.camera_config)
        thread.frame_ready.connect(self._update_frames)
        thread.raw_frame_ready.connect(self._store_raw_frame)
        thread.intrinsics_ready.connect(self._store_intrinsics)
        thread.log.connect(self.log_panel.info)
        thread.error.connect(self.log_panel.error)
        thread.started_capture.connect(self._camera_started)
        thread.stopped_capture.connect(self._camera_stopped)
        thread.finished.connect(self._camera_finished)
        self.camera_thread = thread
        thread.start()

    @Slot()
    def toggle_camera(self) -> None:
        if self.camera_thread is not None and self.camera_thread.isRunning():
            self.stop_camera(wait=False)
        else:
            self.start_camera()

    def stop_camera(self, wait: bool) -> bool:
        if self.camera_thread is None:
            return True
        self.camera_state.setText("Camera stopping")
        self.camera_button.setEnabled(False)
        thread = self.camera_thread
        thread.stop()
        if wait:
            stopped = (not thread.isRunning()) or thread.wait(5000)
            if stopped and self.camera_thread is thread:
                self.camera_thread = None
            return stopped
        return True

    @Slot()
    def _camera_started(self) -> None:
        self.camera_state.setText("Camera running")
        self.camera_button.setText("Stop Camera")
        self.camera_button.setEnabled(True)

    @Slot()
    def _camera_stopped(self) -> None:
        sender = self.sender()
        if sender is not None and sender is not self.camera_thread:
            return
        self.camera_state.setText("Camera stopped")
        self.camera_button.setText("Restart Camera")
        self.camera_button.setEnabled(True)
        self.rgb_panel.clear_frame("Stopped")
        self.depth_panel.clear_frame("Stopped")

    @Slot()
    def _camera_finished(self) -> None:
        sender = self.sender()
        if sender is not None and sender is self.camera_thread:
            self.camera_thread = None

    @Slot(object, object)
    def _update_frames(self, rgb, depth) -> None:
        self.rgb_panel.set_frame(rgb)
        self.depth_panel.set_frame(depth)

    @Slot(object, object)
    def _store_raw_frame(self, rgb, depth) -> None:
        self._latest_rgb = rgb
        self._latest_depth_raw = depth

    @Slot(object)
    def _store_intrinsics(self, intrinsics) -> None:
        self._latest_intrinsics = intrinsics
        self.log_panel.info("RealSense intrinsics are ready for calibration captures.")

    @Slot()
    def open_teleop_dialog(self) -> None:
        if self.teleop_thread is not None and self.teleop_thread.isRunning():
            return
        if self.record_thread is not None and self.record_thread.isRunning():
            self.log_panel.warning("Finish Record mode before starting Teleop.")
            return
        if self.run_policy_thread is not None and self.run_policy_thread.isRunning():
            self.log_panel.warning("Stop Run Policy before starting Teleop.")
            return
        if self.open_loop_thread is not None and self.open_loop_thread.isRunning():
            self.log_panel.warning("Finish DP3 Open-Loop Test before starting Teleop.")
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
        self._update_main_workflow_buttons()
        self.teleop_controls.setVisible(True)
        self.stop_teleop_button.setEnabled(True)
        self.teleop_state.setText("Teleop starting")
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
        self._update_main_workflow_buttons()

    @Slot()
    def open_calibration_dialog(self) -> None:
        if self.calibration_thread is not None and self.calibration_thread.isRunning():
            return
        if self.teleop_thread is not None and self.teleop_thread.isRunning():
            self.log_panel.warning("Stop Teleop before starting calibration mode.")
            return
        if self.record_thread is not None and self.record_thread.isRunning():
            self.log_panel.warning("Finish Record mode before starting calibration mode.")
            return
        if self.run_policy_thread is not None and self.run_policy_thread.isRunning():
            self.log_panel.warning("Stop Run Policy before starting calibration mode.")
            return
        if self.open_loop_thread is not None and self.open_loop_thread.isRunning():
            self.log_panel.warning("Finish DP3 Open-Loop Test before starting calibration mode.")
            return
        dialog = CalibrationDialog(self.settings.calibration_config(), self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        config = dialog.selected_config()
        self.settings.save_calibration_config(config)

        thread = CalibrationThread(config, self.camera_config)
        thread.log.connect(self.log_panel.info)
        thread.error.connect(self.log_panel.error)
        thread.state_changed.connect(self._calibration_state_changed)
        thread.stats_changed.connect(self._calibration_stats_changed)
        thread.stopped.connect(self._calibration_stopped)
        thread.finished.connect(thread.deleteLater)
        self.calibration_thread = thread
        self._update_main_workflow_buttons()
        self.calibration_controls.setVisible(True)
        self._set_calibration_controls_enabled(True)
        self.delete_last_button.setEnabled(False)
        self.calibration_state.setText("Calibration starting")
        thread.start()

    @Slot()
    def freeze_calibration(self) -> None:
        if self.calibration_thread is not None:
            self.calibration_thread.request_freeze()

    @Slot()
    def release_calibration(self) -> None:
        if self.calibration_thread is not None:
            self.calibration_thread.request_release()

    @Slot()
    def capture_calibration(self) -> None:
        if self.calibration_thread is None:
            return
        if self._latest_rgb is None:
            self.log_panel.warning("No live RGB frame is available yet.")
            return
        rgb = self._latest_rgb.copy()
        depth = self._latest_depth_raw.copy() if self._latest_depth_raw is not None else None
        self.calibration_thread.request_capture(rgb, depth, self._latest_intrinsics)

    @Slot()
    def delete_last_calibration(self) -> None:
        if self.calibration_thread is not None:
            self.calibration_thread.request_delete_last()

    @Slot()
    def finish_calibration(self, wait: bool = False) -> None:
        if self.calibration_thread is None:
            return
        self._set_calibration_controls_enabled(False)
        self.calibration_state.setText("Calibration stopping")
        self.calibration_thread.stop()
        if wait:
            self.calibration_thread.wait(5000)

    @Slot(str)
    def _calibration_state_changed(self, state: str) -> None:
        self.calibration_state.setText(f"Calibration {state}")

    @Slot(object)
    def _calibration_stats_changed(self, stats) -> None:
        if isinstance(stats, CalibrationStats):
            self.calibration_status.setText(stats.status_text)
            self.delete_last_button.setEnabled(stats.frame_count > 0 and self.calibration_thread is not None)
        elif hasattr(stats, "status_text"):
            self.calibration_status.setText(stats.status_text)

    @Slot()
    def _calibration_stopped(self) -> None:
        self.calibration_thread = None
        self.calibration_controls.setVisible(False)
        self._set_calibration_controls_enabled(False)
        self.calibration_state.setText("Calibration idle")
        self._update_main_workflow_buttons()

    @Slot()
    def start_pointcloud(self) -> None:
        if self.calibration_thread is not None and self.calibration_thread.isRunning():
            self.log_panel.warning("Finish calibration before generating point cloud.")
            return
        if self.pointcloud_thread is not None and self.pointcloud_thread.isRunning():
            self.log_panel.warning("Point Cloud is already running.")
            return
        if self.record_thread is not None and self.record_thread.isRunning():
            self.log_panel.warning("Finish Record mode before generating point cloud.")
            return
        if self.export_thread is not None and self.export_thread.isRunning():
            self.log_panel.warning("Wait for Export to finish before generating point cloud.")
            return
        if self.run_policy_thread is not None and self.run_policy_thread.isRunning():
            self.log_panel.warning("Stop Run Policy before generating point cloud.")
            return
        if self.open_loop_thread is not None and self.open_loop_thread.isRunning():
            self.log_panel.warning("Finish DP3 Open-Loop Test before generating point cloud.")
            return
        dialog = PointCloudDialog(self.settings.pointcloud_config(self.camera_config), self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        config = dialog.selected_config()
        self.settings.save_pointcloud_config(config)
        if self.pointcloud_thread is not None and self.pointcloud_thread.is_viewer_running():
            self.log_panel.info("Stopping existing point cloud viewer before restarting.")
            self.pointcloud_thread.stop_viewer()

        thread = PointCloudThread(config, self.camera_config)
        thread.log.connect(self.log_panel.info)
        thread.error.connect(self.log_panel.error)
        thread.capture_starting.connect(self._pointcloud_capture_starting)
        thread.capture_finished.connect(self._pointcloud_capture_finished)
        thread.generation_finished.connect(self._pointcloud_generation_finished)
        self.pointcloud_thread = thread
        self.log_panel.info("Point cloud setup accepted.")
        self.log_panel.info("Point Cloud workflow started.")
        self._update_main_workflow_buttons()
        thread.start()

    @Slot(object)
    def _pointcloud_capture_starting(self, pause_request) -> None:
        self._restart_camera_after_pointcloud = bool(
            self.camera_thread is not None and self.camera_thread.isRunning()
        )
        try:
            if self._restart_camera_after_pointcloud:
                self.log_panel.info("Temporarily stopping RealSense preview for point-cloud capture.")
                if self.stop_camera(wait=True):
                    self.log_panel.info("RealSense preview stopped for point-cloud capture.")
                else:
                    pause_request.error = "RealSense preview did not stop before point-cloud capture."
            else:
                self.log_panel.info("RealSense preview is already stopped for point-cloud capture.")
        finally:
            pause_request.done.set()

    @Slot()
    def _pointcloud_capture_finished(self) -> None:
        if self._restart_camera_after_pointcloud:
            self.log_panel.info("Restarting RealSense preview after point-cloud capture.")
            QTimer.singleShot(0, self.start_camera)
        self._restart_camera_after_pointcloud = False

    @Slot(bool)
    def _pointcloud_generation_finished(self, success: bool) -> None:
        if success:
            self.log_panel.info("Point Cloud workflow finished; viewer remains managed by the app.")
        else:
            self.log_panel.warning("Point Cloud workflow stopped before completion.")
        self._update_main_workflow_buttons()

    @Slot()
    def open_record_dialog(self) -> None:
        if self.calibration_thread is not None and self.calibration_thread.isRunning():
            self.log_panel.warning("Finish calibration before starting Record mode.")
            return
        if self.pointcloud_thread is not None and self.pointcloud_thread.isRunning():
            self.log_panel.warning("Wait for Point Cloud to finish before starting Record mode.")
            return
        if self.export_thread is not None and self.export_thread.isRunning():
            self.log_panel.warning("Wait for Export to finish before starting Record mode.")
            return
        if self.run_policy_thread is not None and self.run_policy_thread.isRunning():
            self.log_panel.warning("Stop Run Policy before starting Record mode.")
            return
        if self.open_loop_thread is not None and self.open_loop_thread.isRunning():
            self.log_panel.warning("Finish DP3 Open-Loop Test before starting Record mode.")
            return
        if self.teleop_thread is not None and self.teleop_thread.isRunning():
            self.log_panel.warning("Stop Teleop before starting Record mode; recording includes teleoperation.")
            return
        if self.record_thread is not None and self.record_thread.isRunning():
            self.log_panel.warning("Record mode is already running.")
            return

        dialog = RecordDialog(self.settings.record_config(self.camera_config), self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        config = dialog.selected_config()
        self.settings.save_record_config(config)

        self._restart_camera_after_record = bool(self.camera_thread is not None and self.camera_thread.isRunning())
        if self._restart_camera_after_record:
            self.log_panel.info("Stopping RealSense preview before Record mode takes camera ownership.")
            if not self.stop_camera(wait=True):
                self.log_panel.error("RealSense preview did not stop; Record mode was not started.")
                self._restart_camera_after_record = False
                return
            self.log_panel.info("RealSense preview stopped for Record mode.")

        thread = RecordThread(config)
        thread.log.connect(self.log_panel.info)
        thread.error.connect(self.log_panel.error)
        thread.state_changed.connect(self._record_state_changed)
        thread.stats_changed.connect(self._record_stats_changed)
        thread.frame_ready.connect(self._update_frames)
        thread.stopped.connect(self._record_stopped)
        thread.finished.connect(self._record_finished)
        self.record_thread = thread
        self.record_controls.setVisible(True)
        self._set_record_controls_enabled(True)
        self.record_state.setText("Record starting")
        self.record_status.setText(f"Episode: 1/{config.num_episodes}    Mode: Starting    Frames: 0")
        self.log_panel.info("Record setup accepted.")
        self.log_panel.info("DP3 Record creates raw RGBD episodes for the point-cloud workflow; optional LeRobot RGB output is secondary.")
        self.log_panel.info("Record mode started.")
        self._update_main_workflow_buttons()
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
        self.record_state.setText("Record stopping")
        thread = self.record_thread
        thread.stop()
        if wait:
            stopped = (not thread.isRunning()) or thread.wait(8000)
            if stopped and self.record_thread is thread:
                self.record_thread = None

    @Slot(str)
    def _record_state_changed(self, state: str) -> None:
        self.record_state.setText(f"Record {state}")
        self.record_pause_button.setText("Resume" if state == "paused" else "Pause")
        inactive_states = {"starting", "finished", "stopped"}
        self.record_control_button.setEnabled(state not in {"recording", *inactive_states})
        self.record_next_button.setEnabled(state in {"recording", "reset"})
        self.record_rerecord_button.setEnabled(state not in inactive_states)
        self.record_pause_button.setEnabled(state not in inactive_states)
        self.record_finish_button.setEnabled(state != "stopped")

    @Slot(object)
    def _record_stats_changed(self, stats) -> None:
        if isinstance(stats, RecordStats):
            self.record_status.setText(stats.status_text)
        elif hasattr(stats, "status_text"):
            self.record_status.setText(stats.status_text)

    @Slot()
    def _record_stopped(self) -> None:
        sender = self.sender()
        if sender is not None and self.record_thread is not None and sender is not self.record_thread:
            return
        self.record_controls.setVisible(False)
        self._set_record_controls_enabled(False)
        self.record_state.setText("Record idle")
        self.record_pause_button.setText("Pause")
        if self._restart_camera_after_record and not self._shutting_down:
            self.log_panel.info("Restarting RealSense preview after Record mode.")
            QTimer.singleShot(0, self.start_camera)
        self._restart_camera_after_record = False
        self._update_main_workflow_buttons()

    @Slot()
    def _record_finished(self) -> None:
        sender = self.sender()
        if sender is not None and sender is self.record_thread:
            self.record_thread = None
            if self.record_controls.isVisible():
                self._record_stopped()

    @Slot()
    def open_export_dialog(self) -> None:
        if self.calibration_thread is not None and self.calibration_thread.isRunning():
            self.log_panel.warning("Finish calibration before exporting.")
            return
        if self.pointcloud_thread is not None and self.pointcloud_thread.isRunning():
            self.log_panel.warning("Wait for Point Cloud to finish before exporting.")
            return
        if self.record_thread is not None and self.record_thread.isRunning():
            self.log_panel.warning("Finish Record mode before exporting.")
            return
        if self.teleop_thread is not None and self.teleop_thread.isRunning():
            self.log_panel.warning("Stop Teleop before exporting.")
            return
        if self.export_thread is not None and self.export_thread.isRunning():
            self.log_panel.warning("Export is already running.")
            return
        if self.run_policy_thread is not None and self.run_policy_thread.isRunning():
            self.log_panel.warning("Stop Run Policy before exporting.")
            return
        if self.open_loop_thread is not None and self.open_loop_thread.isRunning():
            self.log_panel.warning("Finish DP3 Open-Loop Test before exporting.")
            return

        dialog = ExportDialog(self.settings.export_config(), self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        config = dialog.selected_config()
        self.settings.save_export_config(config)

        thread = ExportThread(config)
        thread.log.connect(self.log_panel.info)
        thread.error.connect(self.log_panel.error)
        thread.export_finished.connect(self._export_finished)
        thread.finished.connect(thread.deleteLater)
        self.export_thread = thread
        self.log_panel.info("Export setup accepted.")
        self._update_main_workflow_buttons()
        thread.start()

    @Slot(bool, str)
    def _export_finished(self, success: bool, output: str) -> None:
        if success:
            self.log_panel.info("Export finished successfully.")
            self.log_panel.info(f"Saved DP3 zarr dataset: {output}")
            if not self._shutting_down:
                QMessageBox.information(self, "Export Finished", f"Export finished. Zarr saved to:\n{output}")
        else:
            self.log_panel.warning("Export stopped before completion.")
        self.export_thread = None
        self._update_main_workflow_buttons()

    @Slot()
    def open_run_policy_dialog(self) -> None:
        if self.teleop_thread is not None and self.teleop_thread.isRunning():
            self.log_panel.warning("Stop Teleop before running policy.")
            return
        if self.calibration_thread is not None and self.calibration_thread.isRunning():
            self.log_panel.warning("Finish calibration before running policy.")
            return
        if self.pointcloud_thread is not None and self.pointcloud_thread.isRunning():
            self.log_panel.warning("Wait for Point Cloud to finish before running policy.")
            return
        if self.record_thread is not None and self.record_thread.isRunning():
            self.log_panel.warning("Finish Record mode before running policy.")
            return
        if self.export_thread is not None and self.export_thread.isRunning():
            self.log_panel.warning("Wait for Export to finish before running policy.")
            return
        if self.run_policy_thread is not None and self.run_policy_thread.isRunning():
            self.log_panel.warning("Run Policy is already running.")
            return
        if self.open_loop_thread is not None and self.open_loop_thread.isRunning():
            self.log_panel.warning("Finish DP3 Open-Loop Test before running policy.")
            return

        dialog = RunPolicyDialog(self.settings.run_policy_config(self.camera_config), self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        config = dialog.selected_config()
        self.settings.save_run_policy_config(config)

        self._restart_camera_after_policy = bool(self.camera_thread is not None and self.camera_thread.isRunning())
        if self._restart_camera_after_policy:
            self.log_panel.info("Stopping preview so policy can access RealSense.")
            if not self.stop_camera(wait=True):
                self.log_panel.error("RealSense preview did not stop; Run Policy was not started.")
                self._restart_camera_after_policy = False
                return
            self.log_panel.info("RealSense preview stopped for policy run.")

        thread = RunPolicyThread(config)
        thread.log.connect(self.log_panel.info)
        thread.error.connect(self.log_panel.error)
        thread.status_changed.connect(self._policy_status_changed)
        thread.frame_ready.connect(self._update_frames)
        thread.review_requested.connect(self._policy_review_requested)
        thread.policy_finished.connect(self._policy_finished)
        thread.finished.connect(self._policy_thread_finished)
        self.run_policy_thread = thread
        self.policy_controls.setVisible(True)
        self._set_policy_controls_enabled(True)
        self.policy_next_button.setEnabled(False)
        self.policy_pause_button.setEnabled(False)
        self.policy_state.setText("Policy starting")
        self.policy_status.setText(
            "Policy Episode: 1/{total}    Mode: Starting    Step: 0    "
            "Successful Runs: 0/{total}    Failed Runs: 0    Dry run: {dry_run}".format(
                total=config.num_policy_episodes,
                dry_run=config.dry_run,
            )
        )
        self.log_panel.info("Run Policy setup accepted.")
        self._update_main_workflow_buttons()
        thread.start()

    @Slot()
    def run_policy_episode(self) -> None:
        if self.run_policy_thread is not None:
            self.run_policy_thread.request_run()

    @Slot()
    def next_policy_episode(self) -> None:
        if self.run_policy_thread is not None:
            self.run_policy_thread.request_next()

    @Slot()
    def pause_policy(self) -> None:
        if self.run_policy_thread is not None:
            self.run_policy_thread.request_pause()

    @Slot()
    def finish_policy(self, wait: bool = False) -> None:
        if self.run_policy_thread is None:
            return
        self._set_policy_controls_enabled(False)
        self.policy_state.setText("Policy stopping")
        thread = self.run_policy_thread
        thread.stop()
        if wait:
            stopped = (not thread.isRunning()) or thread.wait(8000)
            if stopped and self.run_policy_thread is thread:
                self.run_policy_thread = None

    @Slot(object)
    def _policy_status_changed(self, stats) -> None:
        if isinstance(stats, RunPolicyStats):
            self.policy_status.setText(stats.status_text)
            mode = stats.mode.lower()
            self.policy_state.setText(f"Policy {mode}")
            running = mode == "running"
            paused = mode == "paused"
            idle = mode == "idle"
            starting = mode == "starting"
            review = mode == "review"
            finished = mode in {"finished", "error"}
            self.policy_run_button.setEnabled(idle or paused)
            self.policy_next_button.setEnabled(running or paused)
            self.policy_pause_button.setEnabled(running or paused)
            self.policy_pause_button.setText("Resume" if paused else "Pause")
            self.policy_finish_button.setEnabled(not finished)
            if starting or review:
                self.policy_next_button.setEnabled(False)
                self.policy_pause_button.setEnabled(False)
        elif hasattr(stats, "status_text"):
            self.policy_status.setText(stats.status_text)

    @Slot(int)
    def _policy_review_requested(self, episode_number: int) -> None:
        if self.run_policy_thread is None:
            return
        message = QMessageBox(self)
        message.setIcon(QMessageBox.Icon.Question)
        message.setWindowTitle("Review Policy Episode")
        message.setText(f"Did policy episode {episode_number} run well?")
        good_button = message.addButton("Yes / Good", QMessageBox.ButtonRole.AcceptRole)
        bad_button = message.addButton("No / Bad", QMessageBox.ButtonRole.DestructiveRole)
        message.addButton("Cancel / Not counted", QMessageBox.ButtonRole.RejectRole)
        message.setDefaultButton(good_button)
        message.exec()
        if self.run_policy_thread is None:
            return
        clicked = message.clickedButton()
        if clicked is good_button:
            self.run_policy_thread.record_episode_result("good")
        elif clicked is bad_button:
            self.run_policy_thread.record_episode_result("bad")
        else:
            self.run_policy_thread.record_episode_result("skip")

    @Slot(bool, str)
    def _policy_finished(self, success: bool, message: str) -> None:
        sender = self.sender()
        if sender is not None and self.run_policy_thread is not None and sender is not self.run_policy_thread:
            return
        if success:
            self.log_panel.info("Policy run finished.")
        else:
            self.log_panel.warning("Policy run stopped before normal completion.")
        self.policy_controls.setVisible(False)
        self._set_policy_controls_enabled(False)
        self.policy_state.setText("Policy idle")
        self.policy_pause_button.setText("Pause")
        if message and not self._shutting_down:
            if success:
                QMessageBox.information(self, "Policy Finished", message)
            else:
                QMessageBox.warning(self, "Policy Stopped", message)
        if self._restart_camera_after_policy and not self._shutting_down:
            self.log_panel.info("Restarting preview after policy run.")
            QTimer.singleShot(0, self.start_camera)
        self._restart_camera_after_policy = False
        self._update_main_workflow_buttons()

    @Slot()
    def _policy_thread_finished(self) -> None:
        sender = self.sender()
        if sender is not None and sender is self.run_policy_thread:
            self.run_policy_thread = None
            if self.policy_controls.isVisible():
                self._policy_finished(False, "")

    @Slot()
    def open_open_loop_dialog(self) -> None:
        if self.teleop_thread is not None and self.teleop_thread.isRunning():
            self.log_panel.warning("Stop Teleop before starting DP3 Open-Loop Test.")
            return
        if self.calibration_thread is not None and self.calibration_thread.isRunning():
            self.log_panel.warning("Finish calibration before starting DP3 Open-Loop Test.")
            return
        if self.pointcloud_thread is not None and self.pointcloud_thread.isRunning():
            self.log_panel.warning("Wait for Point Cloud to finish before starting DP3 Open-Loop Test.")
            return
        if self.record_thread is not None and self.record_thread.isRunning():
            self.log_panel.warning("Finish Record mode before starting DP3 Open-Loop Test.")
            return
        if self.export_thread is not None and self.export_thread.isRunning():
            self.log_panel.warning("Wait for Export to finish before starting DP3 Open-Loop Test.")
            return
        if self.run_policy_thread is not None and self.run_policy_thread.isRunning():
            self.log_panel.warning("Stop Run Policy before starting DP3 Open-Loop Test.")
            return
        if self.open_loop_thread is not None and self.open_loop_thread.isRunning():
            self.log_panel.warning("DP3 Open-Loop Test is already running.")
            return

        dialog = DP3OpenLoopDialog(self.settings.dp3_open_loop_config(), self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        config = dialog.selected_config()
        self.settings.save_dp3_open_loop_config(config)

        thread = DP3OpenLoopThread(config)
        thread.log.connect(self.log_panel.info)
        thread.error.connect(self.log_panel.error)
        thread.status_changed.connect(self._open_loop_status_changed)
        thread.finished_test.connect(self._open_loop_finished)
        thread.finished.connect(thread.deleteLater)
        self.open_loop_thread = thread
        self.open_loop_status.setText(
            "DP3 Open-Loop Test    Episode: 0/0    Frame: 0/0    "
            "Mean L1: 0.0000    Mean latency: 0 ms    Mode: Starting"
        )
        self.open_loop_controls.setVisible(True)
        self.open_loop_stop_button.setEnabled(True)
        self.open_loop_close_button.setEnabled(False)
        self.log_panel.info("DP3 open-loop setup accepted.")
        self.log_panel.info("DP3 open-loop test started. It reads exported zarr and never connects to robot motors.")
        self._update_main_workflow_buttons()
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
        if isinstance(stats, DP3OpenLoopStats):
            self.open_loop_status.setText(stats.status_text)
        elif hasattr(stats, "status_text"):
            self.open_loop_status.setText(stats.status_text)

    @Slot(bool, str)
    def _open_loop_finished(self, success: bool, message: str) -> None:
        self.open_loop_thread = None
        self.open_loop_stop_button.setEnabled(False)
        self.open_loop_close_button.setEnabled(True)
        self._update_main_workflow_buttons()
        if message and not self._shutting_down:
            if success:
                QMessageBox.information(self, "DP3 Open-Loop Test Finished", message)
            else:
                QMessageBox.warning(self, "DP3 Open-Loop Test Stopped", message)

    def _set_calibration_controls_enabled(self, enabled: bool) -> None:
        for button in self.calibration_buttons:
            button.setEnabled(enabled)

    def _set_record_controls_enabled(self, enabled: bool) -> None:
        for button in self.record_buttons:
            button.setEnabled(enabled)

    def _set_policy_controls_enabled(self, enabled: bool) -> None:
        for button in self.policy_buttons:
            button.setEnabled(enabled)

    def _update_main_workflow_buttons(self) -> None:
        pointcloud_running = self.pointcloud_thread is not None and self.pointcloud_thread.isRunning()
        calibration_running = self.calibration_thread is not None and self.calibration_thread.isRunning()
        teleop_running = self.teleop_thread is not None and self.teleop_thread.isRunning()
        record_running = self.record_thread is not None and self.record_thread.isRunning()
        export_running = self.export_thread is not None and self.export_thread.isRunning()
        policy_running = self.run_policy_thread is not None and self.run_policy_thread.isRunning()
        open_loop_running = self.open_loop_thread is not None and self.open_loop_thread.isRunning()
        workflow_idle = (
            not pointcloud_running
            and not calibration_running
            and not teleop_running
            and not record_running
            and not export_running
            and not policy_running
            and not open_loop_running
        )
        self.teleoperate_button.setEnabled(workflow_idle)
        self.calibrate_button.setEnabled(workflow_idle)
        self.pointcloud_button.setEnabled(
            not pointcloud_running
            and not calibration_running
            and not record_running
            and not export_running
            and not policy_running
            and not open_loop_running
        )
        self.record_button.setEnabled(workflow_idle)
        self.export_button.setEnabled(workflow_idle)
        self.run_policy_button.setEnabled(workflow_idle)
        self.open_loop_button.setEnabled(workflow_idle)

    def stop_pointcloud(self, wait: bool = False) -> None:
        if self.pointcloud_thread is None:
            return
        self.pointcloud_thread.stop()
        if wait and self.pointcloud_thread.isRunning():
            self.pointcloud_thread.wait(5000)

    def stop_export(self, wait: bool = False) -> None:
        if self.export_thread is None:
            return
        self.export_thread.stop()
        if wait and self.export_thread.isRunning():
            self.export_thread.wait(5000)

    def shutdown(self) -> None:
        self._shutting_down = True
        self.finish_policy(wait=True)
        self.finish_recording(wait=True)
        self.stop_export(wait=True)
        self.stop_pointcloud(wait=True)
        self.close_open_loop(wait=True)
        self.finish_calibration(wait=True)
        self.stop_teleop(wait=True)
        self.stop_camera(wait=True)
