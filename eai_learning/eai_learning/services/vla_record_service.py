from __future__ import annotations

import importlib
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from PySide6.QtCore import QThread, Signal

from eai_learning.config import VLAConfig
from eai_learning.services.pi0_common import (
    action_vector_from_dict,
    configure_lerobot_source,
    connect_so101_pair,
    load_record_module,
    resize_rgb,
    resolve_workspace_path,
)


@dataclass(frozen=True)
class VLARecordStats:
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


class VLARecordThread(QThread):
    log = Signal(str)
    error = Signal(str)
    state_changed = Signal(str)
    stats_changed = Signal(object)
    front_frame_ready = Signal(object)
    stopped = Signal()

    def __init__(self, config: VLAConfig, parent=None) -> None:
        super().__init__(parent)
        self.config = config
        self._stop_event = threading.Event()
        self._commands: queue.Queue[str] = queue.Queue()
        self._mode = "starting"
        self._previous_mode = "ready"
        self._episode_index = 0
        self._frames = 0
        self._last_stats_emit = 0.0
        self._last_status_log = 0.0
        self._last_action_dict: dict[str, Any] | None = None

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
        front_started = False
        try:
            self.state_changed.emit("starting")
            self._validate()
            configure_lerobot_source(self.config.lerobot_source)
            self._record_module = load_record_module()
            self._np = importlib.import_module("numpy")

            dataset_root = resolve_workspace_path(self.config.dataset_root)
            self._validate_dataset_root(dataset_root)
            self.log.emit("VLA Record creates a LeRobotDataset v3 for VLA fine-tuning.")
            self.log.emit("Using DP3 OptionalLeRobotV3Writer from record_so101_rgbd_raw.py.")
            self.log.emit(f"Creating VLA LeRobotDataset v3 at {dataset_root}.")
            self._writer = self._build_lerobot_writer(dataset_root)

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
                self.log.emit(
                    "VLA Record uses the DP3 LeRobot v3 writer and records the front RGB stream only. "
                    "Gripper preview is skipped during recording."
                )

            self._mode = "ready"
            self.state_changed.emit("ready")
            self.log.emit("VLA Record mode ready. Press Record to start the current episode.")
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
                    self.front_frame_ready.emit(front_rgb)
                    if self._mode == "recording":
                        self._capture_sample(front_rgb)
                    self._emit_stats()
                    next_frame += frame_period
                    if next_frame < now - frame_period:
                        next_frame = now + frame_period
                sleep_until = min(next_control, next_frame)
                time.sleep(max(0.001, min(0.01, sleep_until - time.monotonic())))
        except Exception as exc:
            self.error.emit(str(exc))
            self._mode = "error"
            self.state_changed.emit("error")
        finally:
            self._stop_event.set()
            if self._frames:
                self.log.emit("Discarding incomplete in-progress VLA LeRobot episode.")
                self._clear_episode()
            if front_started and front_camera is not None:
                try:
                    front_camera.__exit__(None, None, None)
                    self.log.emit("VLA record front RealSense camera stopped.")
                except Exception as exc:
                    self.error.emit(f"Front camera stop warning: {exc}")
            if hasattr(self, "_writer"):
                try:
                    self._writer.consolidate()
                    self._log_summary(resolve_workspace_path(self.config.dataset_root))
                except Exception as exc:
                    self.error.emit(f"VLA LeRobot dataset finalize warning: {exc}")
            helpers = getattr(self, "_helpers", None)
            if helpers is not None and leader is not None:
                helpers.disconnect_device(leader)
                self.log.emit("Leader disconnected.")
            if helpers is not None and follower is not None:
                helpers.disconnect_device(follower)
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
            try:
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
            except Exception as exc:
                self.error.emit(f"{command} failed: {exc}")

    def _start_recording(self) -> None:
        if self._episode_index >= self.config.num_episodes:
            self.log.emit("All requested VLA record episodes are already complete.")
            self._stop_event.set()
            return
        if self._mode == "recording":
            self.log.emit("VLA recording is already active.")
            return
        if self._mode == "paused":
            self.log.emit("Resume before starting a new recording episode.")
            return
        self._clear_episode()
        self._mode = "recording"
        self.state_changed.emit("recording")
        self.log.emit(f"Recording VLA episode {self._episode_index + 1}/{self.config.num_episodes}.")
        self._emit_stats(log_status=True)

    def _next(self) -> None:
        if self._mode != "recording":
            self.log.emit("Next requested while not recording. Press Record to start an episode.")
            return
        if self._frames < 2:
            self.log.emit(f"Episode has only {self._frames} frames; keep recording or use Re-record.")
            return
        self._writer.save_episode()
        self.log.emit(f"Saved VLA LeRobot episode {self._episode_index + 1} with {self._frames} frames.")
        self._episode_index += 1
        self._clear_episode()
        if self._episode_index >= self.config.num_episodes:
            self.log.emit("Requested number of VLA LeRobot episodes recorded; finishing.")
            self._mode = "finished"
            self.state_changed.emit("finished")
            self._emit_stats(log_status=True)
            self._stop_event.set()
            return
        self._mode = "ready"
        self.state_changed.emit("ready")
        self._emit_stats(log_status=True)

    def _rerecord(self) -> None:
        self._clear_episode()
        self._mode = "ready"
        self.state_changed.emit("ready")
        self.log.emit(f"Cleared current VLA episode buffer. Ready to re-record episode {self._episode_index + 1}.")
        self._emit_stats(log_status=True)

    def _toggle_pause(self) -> None:
        if self._mode == "paused":
            self._mode = self._previous_mode if self._previous_mode != "paused" else "ready"
            self.state_changed.emit(self._mode)
            self.log.emit("VLA recording resumed.")
            self._emit_stats(log_status=True)
            return
        if self._mode in {"starting", "stopped", "error", "finished"}:
            self.log.emit("Pause requested while VLA Record is not active.")
            return
        self._previous_mode = self._mode
        self._mode = "paused"
        self.state_changed.emit("paused")
        self.log.emit("VLA recording paused. Teleop command sending is paused; cameras remain active.")
        self._emit_stats(log_status=True)

    def _teleop_step(self) -> None:
        action = self._helpers.get_leader_action(self._leader)
        self._helpers.send_follower_action(self._follower, action)
        self._last_action_dict = action

    def _capture_sample(self, front_rgb) -> None:
        obs = self._record_module.get_follower_observation(self._follower)
        state = self._record_module.joint_vector_from_dict(obs)
        action = action_vector_from_dict(self._last_action_dict or {}, state, self._record_module)
        self._writer.add_frame(rgb=front_rgb, state=state, action=action, task=self.config.task)
        self._frames += 1

    def _clear_episode(self) -> None:
        self._frames = 0
        if hasattr(self, "_writer"):
            self._writer.clear_episode_buffer()

    def _build_lerobot_writer(self, dataset_root: Path):
        args = SimpleNamespace(
            lerobot_enabled=True,
            lerobot_image_key=self.config.front_camera_key,
            lerobot_root=dataset_root,
            lerobot_repo_id=self.config.dataset_repo_id,
            repo_id=self.config.dataset_repo_id,
            dataset_root=dataset_root,
            dataset_fps=self.config.dataset_fps,
            robot_type=self.config.robot_type,
            height=self.config.front_height,
            width=self.config.front_width,
            lerobot_use_videos=self.config.use_videos,
            lerobot_overwrite=False,
            lerobot_image_writer_processes=None,
            lerobot_image_writer_threads=None,
            lerobot_video_backend=None,
        )
        return self._record_module.OptionalLeRobotV3Writer(args)

    def _validate_dataset_root(self, root: Path) -> None:
        if root.exists():
            if not root.is_dir():
                raise RuntimeError(f"VLA dataset root exists but is not a directory: {root}")
            if any(root.iterdir()):
                raise RuntimeError(
                    f"VLA dataset root already contains files: {root}. Choose a new or empty folder."
                )
            try:
                root.rmdir()
            except Exception as exc:
                raise RuntimeError(f"Could not remove empty VLA dataset root before dataset create: {root}") from exc
        root.parent.mkdir(parents=True, exist_ok=True)

    def _validate(self) -> None:
        if not self.config.lerobot_source:
            raise RuntimeError("LeRobot source/path is required. Use 'installed' to use the installed package.")
        if not self.config.follower_port:
            raise RuntimeError("Follower port is required.")
        if not self.config.follower_id:
            raise RuntimeError("Follower id is required.")
        if not self.config.leader_port:
            raise RuntimeError("Leader port is required.")
        if not self.config.leader_id:
            raise RuntimeError("Leader id is required.")
        if not self.config.front_camera_serial:
            raise RuntimeError("Front RealSense serial is required.")
        if not self.config.front_camera_key:
            raise RuntimeError("Front image key is required.")
        if not self.config.task:
            raise RuntimeError("Task instruction is required.")
        if not self.config.dataset_repo_id:
            raise RuntimeError("Dataset repo id is required.")
        if self.config.dataset_fps <= 0:
            raise RuntimeError("Dataset FPS must be greater than 0.")
        if self.config.num_episodes <= 0:
            raise RuntimeError("Record episodes must be greater than 0.")

    def _emit_stats(self, log_status: bool = False) -> None:
        now = time.monotonic()
        stats = VLARecordStats(
            episode_index=min(self._episode_index, max(self.config.num_episodes - 1, 0)),
            total_episodes=self.config.num_episodes,
            mode=self._mode,
            frames=self._frames,
            task=self.config.task,
        )
        if log_status or now - self._last_stats_emit >= 0.25:
            self.stats_changed.emit(stats)
            self._last_stats_emit = now
        if log_status or now - self._last_status_log >= 2.0:
            self.log.emit(stats.status_text)
            self._last_status_log = now

    def _log_summary(self, dataset_root: Path) -> None:
        self.log.emit(f"VLA LeRobotDataset v3 path: {dataset_root}")
        self.log.emit(f"VLA dataset repo id: {self.config.dataset_repo_id}")
        self.log.emit(f"VLA recorded episodes this session: {self._episode_index}")
        self.log.emit(f"VLA task instruction: {self.config.task}")
        self.log.emit(f"VLA camera key used: {self.config.front_camera_key}")
        self.log.emit("Upload/copy this local dataset folder to the GPU server for VLA fine-tuning.")
