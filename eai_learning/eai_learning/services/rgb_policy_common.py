from __future__ import annotations

import importlib
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal

from eai_learning.services.pi0_common import (
    OpenCVCapture,
    Pi0LeRobotDatasetWriter,
    action_vector_from_dict,
    configure_lerobot_source,
    connect_so101_pair,
    is_lerobot_v3_dataset_root,
    load_record_module,
    resize_rgb,
    resolve_workspace_path,
)


class LeRobotRgbDatasetWriter(Pi0LeRobotDatasetWriter):
    """Generic LeRobot v3 RGB/state/action/task writer.

    The old pi0-named writer is kept as the base for compatibility; this name is
    the one DP/pi0 shared services should use going forward.
    """


@dataclass(frozen=True)
class RGBRecordStats:
    episode_index: int
    total_episodes: int
    mode: str
    frames: int
    task: str

    @property
    def status_text(self) -> str:
        return (
            f"Episode: {self.episode_index + 1}/{self.total_episodes}    "
            f"Mode: {self.mode.title()}    Frames: {self.frames}    Task: {self.task}"
        )


class RGBRecordThread(QThread):
    log = Signal(str)
    error = Signal(str)
    state_changed = Signal(str)
    stats_changed = Signal(object)
    front_frame_ready = Signal(object)
    gripper_frame_ready = Signal(object)
    stopped = Signal()

    def __init__(
        self,
        config: Any,
        *,
        workflow_label: str,
        summary_note: str,
        start_note: str = "",
        resume_existing_dataset: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.workflow_label = workflow_label
        self.summary_note = summary_note
        self.start_note = start_note
        self.resume_existing_dataset = resume_existing_dataset
        self._stop_event = threading.Event()
        self._commands: queue.Queue[str] = queue.Queue()

    def stop(self) -> None:
        self._stop_event.set()
        self._commands.put("finish")

    def request_record(self) -> None:
        self._commands.put("record")

    def request_next(self) -> None:
        self._commands.put("next")

    def request_rerecord(self) -> None:
        self._commands.put("rerecord")

    def request_pause(self) -> None:
        self._commands.put("pause")

    def run(self) -> None:
        follower = None
        leader = None
        front_camera = None
        gripper_camera = None
        front_started = False
        gripper_started = False
        self._mode = "starting"
        self._previous_mode = "ready"
        self._episode_index = 0
        self._starting_episode_index = 0
        self._target_episodes = self.config.num_episodes
        self._frames = 0
        self._last_action_dict = None
        self._last_stats = 0.0
        try:
            configure_lerobot_source(self.config.lerobot_source)
            self._record_module = load_record_module()
            self._np = importlib.import_module("numpy")
            dataset_root = resolve_workspace_path(self.config.dataset_root)
            self._validate_dataset_root(dataset_root)
            if self.start_note:
                self.log.emit(self.start_note)
            action = "Opening" if is_lerobot_v3_dataset_root(dataset_root) else "Creating"
            self.log.emit(f"{action} {self.workflow_label} LeRobotDataset v3 at {dataset_root}.")
            self._writer = LeRobotRgbDatasetWriter(
                repo_id=self.config.dataset_repo_id,
                root=dataset_root,
                robot_type=self.config.robot_type,
                fps=self.config.dataset_fps,
                front_key=self.config.front_camera_key,
                gripper_key=self.config.gripper_camera_key,
                use_gripper=self.config.use_gripper_camera,
                height=self.config.front_height,
                width=self.config.front_width,
                use_videos=self.config.use_videos,
                resume_existing=self.resume_existing_dataset,
            )
            self._episode_index = self._writer.num_episodes
            self._starting_episode_index = self._episode_index
            self._target_episodes = self.config.num_episodes
            if getattr(self._writer, "reset_existing", False):
                self.log.emit(
                    f"Removed incomplete zero-episode {self.workflow_label} LeRobot folder and recreated it locally."
                )
            if self._writer.resumed:
                self.log.emit(
                    f"Resumed {self.workflow_label} dataset with {self._episode_index} saved episode(s)."
                )
                if self._episode_index >= self._target_episodes:
                    self._target_episodes = self._episode_index + self.config.num_episodes
                    self.log.emit(
                        f"{self.workflow_label} will append {self.config.num_episodes} new episode(s), "
                        f"target total {self._target_episodes}."
                    )
            self.log.emit(f"Connecting follower {self.config.follower_id} on {self.config.follower_port}.")
            self.log.emit(f"Connecting leader {self.config.leader_id} on {self.config.leader_port}.")
            self._helpers, follower, leader = connect_so101_pair(self.config)
            self._follower = follower
            self._leader = leader

            front_camera = self._record_module.RealSenseCapture(
                serial=self.config.front_camera_serial,
                color_width=self.config.front_width,
                color_height=self.config.front_height,
                depth_width=self.config.front_width,
                depth_height=self.config.front_height,
                fps=self.config.front_fps,
                color_format=self.config.front_color_format,
                enable_depth=False,
                align_depth_to_color=False,
                auto_profile=False,
            )
            front_camera.__enter__()
            front_started = True
            if self.config.use_gripper_camera:
                gripper_camera = OpenCVCapture(
                    self.config.gripper_camera_source,
                    self.config.front_width,
                    self.config.front_height,
                    self.config.front_fps,
                )
                gripper_camera.__enter__()
                gripper_started = True
                self.log.emit(
                    f"{self.workflow_label} gripper camera enabled from source "
                    f"{self.config.gripper_camera_source}."
                )
            else:
                self.log.emit(f"Gripper camera disabled for this {self.workflow_label} recording.")

            self._mode = "ready"
            self.state_changed.emit("ready")
            self.log.emit(f"{self.workflow_label} Record mode ready. Press Record to start the current episode.")
            self._emit_stats(log_status=True)

            control_period = 1.0 / 50.0
            frame_period = 1.0 / max(float(self.config.dataset_fps), 1.0)
            next_control = time.monotonic()
            next_frame = time.monotonic()

            while not self._stop_event.is_set():
                self._process_commands()
                if self._stop_event.is_set():
                    break
                now = time.monotonic()
                if self._mode != "paused" and now >= next_control:
                    self._teleop_step()
                    next_control += control_period
                    if next_control < now - control_period:
                        next_control = now + control_period
                if now >= next_frame:
                    front_rgb, _ = front_camera.read_frame()
                    front_rgb = resize_rgb(front_rgb, self.config.front_width, self.config.front_height)
                    gripper_rgb = None
                    if gripper_camera is not None:
                        gripper_rgb = resize_rgb(
                            gripper_camera.read_frame(),
                            self.config.front_width,
                            self.config.front_height,
                        )
                        self.gripper_frame_ready.emit(gripper_rgb)
                    self.front_frame_ready.emit(front_rgb)
                    if self._mode == "recording":
                        self._capture_sample(front_rgb, gripper_rgb)
                    self._emit_stats()
                    next_frame += frame_period
                    if next_frame < now - frame_period:
                        next_frame = now + frame_period
                sleep_until = min(next_control, next_frame)
                time.sleep(max(0.001, min(0.01, sleep_until - time.monotonic())))
        except Exception as exc:
            self.error.emit(str(exc))
            self.state_changed.emit("error")
        finally:
            self._stop_event.set()
            if getattr(self, "_mode", "") == "recording" or self._frames:
                self.log.emit(f"Discarding incomplete in-progress {self.workflow_label} episode.")
                self._clear_episode()
            if front_started and front_camera is not None:
                try:
                    front_camera.__exit__(None, None, None)
                    self.log.emit(f"{self.workflow_label} front RealSense camera stopped.")
                except Exception as exc:
                    self.error.emit(f"Front camera stop warning: {exc}")
            if gripper_started and gripper_camera is not None:
                try:
                    gripper_camera.__exit__(None, None, None)
                    self.log.emit(f"{self.workflow_label} gripper camera stopped.")
                except Exception as exc:
                    self.error.emit(f"Gripper camera stop warning: {exc}")
            if hasattr(self, "_writer"):
                try:
                    self._writer.consolidate()
                except Exception as exc:
                    self.error.emit(f"{self.workflow_label} dataset finalize warning: {exc}")
                self._log_summary(resolve_workspace_path(self.config.dataset_root))
            if leader is not None:
                self._helpers.disconnect_device(leader)
                self.log.emit("Leader disconnected.")
            if follower is not None:
                self._helpers.disconnect_device(follower)
                self.log.emit("Follower disconnected.")
            self._mode = "stopped"
            self.state_changed.emit("stopped")
            self.stopped.emit()

    def _process_commands(self) -> None:
        while True:
            try:
                command = self._commands.get_nowait()
            except queue.Empty:
                return
            if command == "record":
                self._start_recording()
            elif command == "next":
                self._next()
            elif command == "rerecord":
                self._rerecord()
            elif command == "pause":
                self._toggle_pause()
            elif command == "finish":
                self._stop_event.set()
                return

    def _start_recording(self) -> None:
        if self._episode_index >= self._target_episodes:
            self.log.emit(f"All requested {self.workflow_label} episodes are already recorded.")
            self._stop_event.set()
            return
        if self._mode == "recording":
            self.log.emit(f"{self.workflow_label} recording is already active.")
            return
        self._frames = 0
        self._mode = "recording"
        self.state_changed.emit("recording")
        self.log.emit(f"Recording {self.workflow_label} episode {self._episode_index + 1}/{self._target_episodes}.")
        self._emit_stats(log_status=True)

    def _next(self) -> None:
        if self._mode == "recording":
            if self._frames < 2:
                self.log.emit(f"Episode has only {self._frames} frames; keep recording or use Re-record.")
                return
            self._writer.save_episode()
            self.log.emit(f"Saved {self.workflow_label} episode {self._episode_index + 1} with {self._frames} frames.")
            self._episode_index += 1
            self._clear_episode()
            if self._episode_index >= self._target_episodes:
                self.log.emit(f"Requested number of {self.workflow_label} episodes recorded; finishing.")
                self._stop_event.set()
            else:
                self._mode = "ready"
                self.state_changed.emit("ready")
                self._emit_stats(log_status=True)
            return
        self.log.emit("Next requested while not recording. Press Record to start an episode.")

    def _rerecord(self) -> None:
        self._clear_episode()
        self._mode = "ready"
        self.state_changed.emit("ready")
        self.log.emit(
            f"Cleared current {self.workflow_label} episode buffer. "
            f"Ready to re-record episode {self._episode_index + 1}."
        )
        self._emit_stats(log_status=True)

    def _toggle_pause(self) -> None:
        if self._mode == "paused":
            self._mode = self._previous_mode if self._previous_mode != "paused" else "ready"
            self.state_changed.emit(self._mode)
            self.log.emit(f"{self.workflow_label} recording resumed.")
        else:
            self._previous_mode = self._mode
            self._mode = "paused"
            self.state_changed.emit("paused")
            self.log.emit(f"{self.workflow_label} recording paused. Teleop command sending is paused.")
        self._emit_stats(log_status=True)

    def _teleop_step(self) -> None:
        action = self._helpers.get_leader_action(self._leader)
        self._helpers.send_follower_action(self._follower, action)
        self._last_action_dict = action

    def _capture_sample(self, front_rgb, gripper_rgb) -> None:
        obs = self._record_module.get_follower_observation(self._follower)
        state = self._record_module.joint_vector_from_dict(obs)
        action = action_vector_from_dict(self._last_action_dict or {}, state, self._record_module)
        self._writer.add_frame(
            front_rgb=front_rgb,
            gripper_rgb=gripper_rgb,
            state=state,
            action=action,
            task=self.config.task,
        )
        self._frames += 1

    def _clear_episode(self) -> None:
        self._frames = 0
        if hasattr(self, "_writer"):
            self._writer.clear_episode_buffer()

    def _emit_stats(self, log_status: bool = False) -> None:
        now = time.monotonic()
        stats = RGBRecordStats(
            episode_index=min(self._episode_index, max(self._target_episodes - 1, 0)),
            total_episodes=self._target_episodes,
            mode=self._mode,
            frames=self._frames,
            task=self.config.task,
        )
        if log_status or now - self._last_stats >= 0.25:
            self.stats_changed.emit(stats)
            self._last_stats = now
        if log_status:
            self.log.emit(stats.status_text)

    def _validate_dataset_root(self, root: Path) -> None:
        if root.exists() and not root.is_dir():
            raise RuntimeError(f"{self.workflow_label} dataset root exists but is not a directory: {root}")
        if root.exists() and any(root.iterdir()):
            if self.resume_existing_dataset and is_lerobot_v3_dataset_root(root):
                return
            raise RuntimeError(
                f"{self.workflow_label} dataset root already contains files: {root}. "
                f"Choose an empty folder or an existing LeRobot v3 dataset root."
            )
        root.parent.mkdir(parents=True, exist_ok=True)
        if root.exists():
            try:
                root.rmdir()
            except Exception as exc:
                raise RuntimeError(
                    f"Could not remove empty {self.workflow_label} dataset root before create: {root}"
                ) from exc

    def _log_summary(self, dataset_root: Path) -> None:
        camera_keys = [self.config.front_camera_key]
        if self.config.use_gripper_camera:
            camera_keys.append(self.config.gripper_camera_key)
        self.log.emit(f"{self.workflow_label} LeRobotDataset v3 path: {dataset_root}")
        self.log.emit(f"{self.workflow_label} dataset repo id: {self.config.dataset_repo_id}")
        self.log.emit(
            f"{self.workflow_label} recorded episodes this session: "
            f"{max(self._episode_index - self._starting_episode_index, 0)}"
        )
        self.log.emit(f"{self.workflow_label} total saved episodes: {self._episode_index}")
        self.log.emit(f"{self.workflow_label} task instruction: {self.config.task}")
        self.log.emit(f"{self.workflow_label} camera keys used: {', '.join(camera_keys)}")
        self.log.emit(self.summary_note)
