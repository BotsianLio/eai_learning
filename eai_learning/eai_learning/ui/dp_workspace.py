from __future__ import annotations

from PySide6.QtCore import Slot
from PySide6.QtWidgets import QDialog

from eai_learning.config import DPConfig
from eai_learning.services.dp_open_loop_service import DPOpenLoopThread
from eai_learning.services.dp_remote_run_policy_service import DPRemoteRunPolicyThread
from eai_learning.services.dp_record_service import DPRecordThread
from eai_learning.services.dp_run_policy_service import DPRunPolicyThread
from eai_learning.services.settings_service import SettingsStore
from eai_learning.ui.dp_local_run_dialog import DPLocalRunDialog
from eai_learning.ui.dp_open_loop_dialog import DPOpenLoopDialog
from eai_learning.ui.dp_record_dialog import DPRecordDialog
from eai_learning.ui.dp_remote_run_dialog import DPRemoteRunDialog
from eai_learning.ui.dp_run_mode_dialog import DPRunModeDialog
from eai_learning.ui.rgb_policy_workspace import RGBPolicyWorkspaceBase


class DPWorkspace(RGBPolicyWorkspaceBase):
    def __init__(self, config: DPConfig, settings: SettingsStore | None = None, parent=None) -> None:
        super().__init__(
            config,
            settings,
            workflow_label="DP",
            record_thread_cls=DPRecordThread,
            policy_thread_cls=DPRunPolicyThread,
            policy_dialog_cls=DPLocalRunDialog,
            policy_config_getter=lambda store, setup: store.dp_run_policy_config(setup),
            policy_config_saver=lambda store, policy_config: store.save_dp_run_policy_config(policy_config),
            open_loop_thread_cls=DPOpenLoopThread,
            open_loop_dialog_cls=DPOpenLoopDialog,
            open_loop_config_getter=lambda store, setup: store.dp_open_loop_config(setup),
            open_loop_config_saver=lambda store, open_loop_config: store.save_dp_open_loop_config(open_loop_config),
            policy_episode_label="DP Episode",
            policy_status_extra="step",
            teleop_enabled=True,
            parent=parent,
        )

    @Slot()
    def start_record(self) -> None:
        if self.record_thread is not None and self.record_thread.isRunning():
            self.log_panel.warning("DP Record mode is already running.")
            return
        if self.teleop_thread is not None and self.teleop_thread.isRunning():
            self.log_panel.warning("Stop Teleop before starting DP Record mode.")
            return
        if self.policy_thread is not None and self.policy_thread.isRunning():
            self.log_panel.warning("Finish DP Run Policy before recording.")
            return
        if self.open_loop_thread is not None and self.open_loop_thread.isRunning():
            self.log_panel.warning("Finish DP Open-Loop Test before recording.")
            return

        dialog = DPRecordDialog(self.config, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self.config = dialog.selected_config()
        self.settings.save_dp_config(self.config)
        self._refresh_workspace_labels()

        self._restart_preview_after_record = bool(
            self.front_camera_thread is not None and self.front_camera_thread.isRunning()
        )
        if self._restart_preview_after_record:
            self.log_panel.info("Stopping DP preview before Record mode takes camera ownership.")
            if not self.stop_preview(wait=True):
                self.log_panel.error("DP preview did not stop; Record mode was not started.")
                self._restart_preview_after_record = False
                return
            self.log_panel.info("DP preview stopped for Record mode.")
        thread = DPRecordThread(self.config)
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
        self.record_state.setText("DP record starting")
        self.log_panel.info("DP Record mode started.")
        self._update_main_buttons()
        thread.start()

    @Slot()
    def open_run_policy_dialog(self) -> None:
        if self.record_thread is not None and self.record_thread.isRunning():
            self.log_panel.warning("Finish DP Record mode before running policy.")
            return
        if self.teleop_thread is not None and self.teleop_thread.isRunning():
            self.log_panel.warning("Stop Teleop before running DP policy.")
            return
        if self.policy_thread is not None and self.policy_thread.isRunning():
            self.log_panel.warning("DP Run Policy is already running.")
            return
        if self.open_loop_thread is not None and self.open_loop_thread.isRunning():
            self.log_panel.warning("Finish DP Open-Loop Test before running policy.")
            return

        mode_dialog = DPRunModeDialog(self)
        if mode_dialog.exec() != QDialog.DialogCode.Accepted:
            return
        if mode_dialog.selected_mode() == "remote":
            config = self.settings.dp_remote_policy_config(self.config)
            dialog = DPRemoteRunDialog(config, self)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            policy_config = dialog.selected_config()
            self.settings.save_dp_remote_policy_config(policy_config)
            self._start_policy_thread(policy_config, DPRemoteRunPolicyThread, "remote")
            return

        config = self.settings.dp_run_policy_config(self.config)
        dialog = DPLocalRunDialog(config, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        policy_config = dialog.selected_config()
        self.settings.save_dp_run_policy_config(policy_config)
        self._start_policy_thread(policy_config, DPRunPolicyThread, "local")

    def _start_policy_thread(self, policy_config, thread_cls, mode_label: str) -> None:
        self._restart_preview_after_policy = bool(
            self.front_camera_thread is not None and self.front_camera_thread.isRunning()
        )
        if self._restart_preview_after_policy:
            self.log_panel.info("Stopping DP preview so policy can access RealSense.")
            if not self.stop_preview(wait=True):
                self.log_panel.error("DP preview did not stop; policy was not started.")
                self._restart_preview_after_policy = False
                return
            self.log_panel.info("DP preview stopped for policy run.")
        thread = thread_cls(policy_config)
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
        self.log_panel.info(f"DP Run Policy setup accepted ({mode_label}).")
        self._update_main_buttons()
        thread.start()
