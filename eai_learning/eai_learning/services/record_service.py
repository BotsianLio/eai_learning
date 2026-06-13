from __future__ import annotations

import importlib
import queue
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from PySide6.QtCore import QThread, Signal

from eai_learning.config import DEFAULT_RECORD_LOCAL_REPO_ID, RecordConfig, WORKSPACE_ROOT
from eai_learning.services.teleop_service import _load_record_helpers


@dataclass(frozen=True)
class RecordStats:
    episode_index: int
    total_episodes: int
    mode: str
    frames: int = 0
    fps: float = 0.0
    reset_left_s: float = 0.0

    @property
    def status_text(self) -> str:
        episode = f"{self.episode_index + 1}/{self.total_episodes}"
        mode = self.mode.title()
        if self.mode == "recording":
            return f"Episode: {episode}    Mode: {mode}    Frames: {self.frames}    FPS: {self.fps:.1f}"
        if self.mode == "reset":
            return f"Episode: {episode}    Mode: {mode}    Reset left: {self.reset_left_s:.1f}s"
        if self.mode == "paused":
            return f"Episode: {episode}    Mode: {mode}    Frames: {self.frames}"
        return f"Episode: {episode}    Mode: {mode}    Frames: {self.frames}"


class RecordThread(QThread):
    log = Signal(str)
    error = Signal(str)
    state_changed = Signal(str)
    stats_changed = Signal(object)
    frame_ready = Signal(object, object)
    stopped = Signal()

    def __init__(self, config: RecordConfig, parent=None) -> None:
        super().__init__(parent)
        self.config = config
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
        camera = None
        camera_started = False
        self._mode = "starting"
        self._previous_mode = "ready"
        self._reset_deadline = 0.0
        self._reset_left_when_paused = 0.0
        self._recording_started_at = 0.0
        self._recording_elapsed_before_pause = 0.0
        self._raw_note_logged = False
        self._last_action_dict: dict[str, Any] | None = None
        self._last_status_emit = 0.0
        self._last_status_log = 0.0
        self._latest_saved_path: Path | None = None
        self._latest_saved_file_index: int | None = None
        self._latest_saved_session_index: int | None = None

        try:
            self.state_changed.emit("starting")
            self._helpers = _load_record_helpers()
            self._record_module = _load_record_module()
            self._np = importlib.import_module("numpy")
            dataset_root = _resolve_workspace_path(self.config.dataset_root)
            if self.config.overwrite_dataset:
                _overwrite_dataset_root(dataset_root, self.log.emit)
            self._raw_dir = dataset_root / "raw_rgbd"
            self._raw_dir.mkdir(parents=True, exist_ok=True)
            self._episode_file_index = _next_episode_index(self._raw_dir)
            self._session_episode_index = 0
            self._clear_episode_buffers(clear_lerobot=False)

            self.log.emit(f"Record helper source: {self._helpers.source}")
            self.log.emit(f"Raw RGBD episodes will be written to {self._raw_dir}.")

            SO101Follower, SO101FollowerConfig = self._helpers.import_so101_follower()
            SO101Leader, SO101LeaderConfig = self._helpers.import_so101_leader()

            self.log.emit(f"Connecting follower {self.config.follower_id} on {self.config.follower_port}.")
            follower = self._helpers.connect_device(
                SO101Follower,
                SO101FollowerConfig(port=self.config.follower_port, id=self.config.follower_id),
                self.config.robot_calibrate,
            )
            self.log.emit(f"Connecting leader {self.config.leader_id} on {self.config.leader_port}.")
            leader = self._helpers.connect_device(
                SO101Leader,
                SO101LeaderConfig(port=self.config.leader_port, id=self.config.leader_id),
                self.config.teleop_calibrate,
            )
            self._follower = follower
            self._leader = leader
            self._fk_solver = self._build_fk_solver()
            self._lerobot_writer = self._build_lerobot_writer()

            RealSenseCapture = self._record_module.RealSenseCapture
            camera = RealSenseCapture(
                serial=self.config.camera_serial,
                color_width=self.config.width,
                color_height=self.config.height,
                depth_width=self.config.width,
                depth_height=self.config.height,
                fps=self.config.camera_fps,
                color_format=self.config.color_format,
                enable_depth=True,
                align_depth_to_color=True,
                auto_profile=False,
            )
            camera.__enter__()
            camera_started = True
            color_intr, depth_intr = camera.read_intrinsics()
            self._intrinsics = color_intr.to_json()
            if depth_intr is not None:
                self._intrinsics["depth_scale"] = depth_intr.depth_scale

            self._metadata = self._build_metadata()
            self._mode = "ready"
            self.state_changed.emit("ready")
            self.log.emit("Record mode ready. Press Record to start the current episode.")
            self._emit_stats(log_status=True)

            control_period = 1.0 / 50.0
            frame_period = 1.0 / max(float(self.config.dataset_fps), 1.0)
            next_control = time.monotonic()
            next_frame = time.monotonic()

            while not self._stop_event.is_set():
                self._process_pending_commands()
                if self._stop_event.is_set():
                    break
                now = time.monotonic()

                if self._mode == "reset" and self._reset_deadline > 0.0 and now >= self._reset_deadline:
                    self.log.emit("Reset complete; starting next recording.")
                    self._start_recording()

                if self._mode == "recording" and self._recording_elapsed(now) >= self.config.episode_time_s:
                    self.log.emit("Episode time reached; saving current episode.")
                    self._save_current_episode()

                if self._mode != "paused" and now >= next_control:
                    self._teleop_step()
                    next_control += control_period
                    if next_control < now - control_period:
                        next_control = now + control_period

                if now >= next_frame:
                    rgb, depth = camera.read_frame()
                    if depth is None:
                        raise RuntimeError("RealSense depth frame is missing during recording.")
                    self.frame_ready.emit(rgb, _colorize_depth(depth))
                    if self._mode == "recording":
                        self._capture_sample(rgb, depth)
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
            if self._mode == "recording" or self._episode_frames:
                self.log.emit("Discarding incomplete in-progress recording episode.")
                self._clear_episode_buffers(clear_lerobot=True)
            if camera_started and camera is not None:
                try:
                    camera.__exit__(None, None, None)
                    self.log.emit("Recording RealSense camera stopped.")
                except Exception as exc:
                    self.error.emit(f"Recording camera stop warning: {exc}")
            if hasattr(self, "_lerobot_writer"):
                try:
                    self._lerobot_writer.consolidate()
                    if self.config.lerobot_enabled:
                        self.log.emit(f"LeRobot/DP RGB dataset consolidated at {_resolve_workspace_path(self.config.lerobot_root)}.")
                except Exception as exc:
                    self.error.emit(f"LeRobot consolidate warning: {exc}")
            self.log.emit("Stopping Record mode and disconnecting devices.")
            helpers = self._helpers if hasattr(self, "_helpers") else _load_record_helpers()
            if leader is not None:
                helpers.disconnect_device(leader)
                self.log.emit("Leader disconnected.")
            if follower is not None:
                helpers.disconnect_device(follower)
                self.log.emit("Follower disconnected.")
            self._mode = "stopped"
            self.state_changed.emit("stopped")
            self.stopped.emit()

    def _process_pending_commands(self) -> None:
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
        if self._session_episode_index >= self.config.num_episodes:
            self.log.emit("All requested recording episodes are already complete.")
            self._mode = "finished"
            self.state_changed.emit("finished")
            self._emit_stats(log_status=True)
            self._stop_event.set()
            return
        if self._mode == "recording":
            self.log.emit("Recording is already active.")
            return
        if self._mode != "paused" and not self._episode_frames:
            self._recording_elapsed_before_pause = 0.0
        self._recording_started_at = time.monotonic()
        self._mode = "recording"
        self.state_changed.emit("recording")
        if not self._raw_note_logged:
            self.log.emit("Raw RGBD is being recorded. DP3 export can generate XYZRGB point clouds for color-aware tasks.")
            self._raw_note_logged = True
        self.log.emit(f"Recording episode {self._session_episode_index + 1}/{self.config.num_episodes}.")
        self._emit_stats(log_status=True)

    def _next(self) -> None:
        if self._mode == "recording":
            self._save_current_episode()
            return
        if self._mode == "reset":
            self.log.emit("Skipping reset; starting next recording.")
            self._start_recording()
            return
        if self._mode == "paused" and self._previous_mode == "recording":
            self.log.emit("Resume recording before pressing Next, so the partial episode can be saved intentionally.")
            return
        self.log.emit("Next requested while idle; press Record to start an episode.")

    def _rerecord(self) -> None:
        if self._episode_frames:
            self._clear_episode_buffers(clear_lerobot=True)
            self.log.emit(f"Discarded in-progress episode {self._session_episode_index + 1}; ready to re-record it.")
            self._enter_reset_or_ready()
            return
        if self._latest_saved_path is not None and self._latest_saved_path.exists():
            try:
                self._latest_saved_path.unlink()
                self.log.emit(f"Deleted latest raw episode: {self._latest_saved_path}.")
            except Exception as exc:
                self.error.emit(f"Could not delete latest raw episode: {exc}")
                return
            if self.config.lerobot_enabled:
                self.log.emit(
                    "Latest LeRobot episode may already be finalized; deleting finalized LeRobot episodes "
                    "is not supported in this GUI yet."
                )
            if self._latest_saved_file_index is not None:
                self._episode_file_index = self._latest_saved_file_index
            if self._latest_saved_session_index is not None:
                self._session_episode_index = self._latest_saved_session_index
            self._latest_saved_path = None
            self._latest_saved_file_index = None
            self._latest_saved_session_index = None
            self._enter_reset_or_ready()
            return
        self.log.emit("Re-record requested, but there is no in-progress or latest saved episode to delete.")

    def _toggle_pause(self) -> None:
        now = time.monotonic()
        if self._mode == "paused":
            if self._previous_mode == "recording":
                self._recording_started_at = now
                self._mode = "recording"
                self.log.emit("Recording resumed.")
            elif self._previous_mode == "reset":
                self._reset_deadline = now + self._reset_left_when_paused
                self._mode = "reset"
                self.log.emit("Reset resumed.")
            else:
                self._mode = "ready"
                self.log.emit("Record mode resumed.")
            self.state_changed.emit(self._mode)
            self._emit_stats(log_status=True)
            return

        self._previous_mode = self._mode
        if self._mode == "recording":
            self._recording_elapsed_before_pause = self._recording_elapsed(now)
        elif self._mode == "reset":
            self._reset_left_when_paused = max(0.0, self._reset_deadline - now)
        self._mode = "paused"
        self.state_changed.emit("paused")
        self.log.emit("Recording paused. Teleop command sending is paused; devices remain connected.")
        self._emit_stats(log_status=True)

    def _save_current_episode(self) -> None:
        if len(self._episode_rgbs) < 2:
            self.log.emit(f"Episode has only {len(self._episode_rgbs)} frames; not saving. Keep recording or use Re-record.")
            return
        path = self._raw_dir / f"episode_{self._episode_file_index:06d}.hdf5"
        if path.exists():
            self.log.emit(f"Overwriting existing episode file for re-record: {path}.")
            path.unlink()
        self._record_module.write_episode(
            path,
            self._episode_rgbs,
            self._episode_depths,
            self._episode_states,
            self._episode_actions,
            self._episode_poses,
            self._intrinsics,
            self._metadata,
        )
        self._lerobot_writer.save_episode()
        self._latest_saved_path = path
        self._latest_saved_file_index = self._episode_file_index
        self._latest_saved_session_index = self._session_episode_index
        self.log.emit(f"Saved {len(self._episode_rgbs)} frames -> {path}.")
        self._episode_file_index += 1
        self._session_episode_index += 1
        self._clear_episode_buffers(clear_lerobot=False)
        if self._session_episode_index >= self.config.num_episodes:
            self.log.emit("Requested number of episodes recorded; finishing Record mode.")
            self._mode = "finished"
            self.state_changed.emit("finished")
            self._emit_stats(log_status=True)
            self._stop_event.set()
            return
        self._enter_reset_or_ready()

    def _enter_reset_or_ready(self) -> None:
        self._recording_elapsed_before_pause = 0.0
        if self.config.reset_time_s > 0:
            self._mode = "reset"
            self._reset_deadline = time.monotonic() + self.config.reset_time_s
            self.state_changed.emit("reset")
            self.log.emit(f"Reset stage active for {self.config.reset_time_s:.1f}s. Leader teleop remains active.")
        else:
            self._mode = "ready"
            self._reset_deadline = 0.0
            self.state_changed.emit("ready")
            self.log.emit("Ready for the next episode.")
        self._emit_stats(log_status=True)

    def _teleop_step(self) -> None:
        action = self._helpers.get_leader_action(self._leader)
        self._helpers.send_follower_action(self._follower, action)
        self._last_action_dict = action

    def _capture_sample(self, rgb, depth) -> None:
        obs = self._record_module.get_follower_observation(self._follower)
        state = self._record_module.joint_vector_from_dict(obs)
        try:
            action = self._record_module.joint_vector_from_dict(self._last_action_dict or {})
        except Exception:
            action = state.copy()
        pose = self._fk_solver.compute(self._record_module.joints_from_dict(obs))

        self._episode_rgbs.append(rgb)
        self._episode_depths.append(depth)
        self._episode_states.append(state)
        self._episode_actions.append(action)
        self._episode_poses.append(pose.astype(self._np.float32))
        self._lerobot_writer.add_frame(rgb=rgb, state=state, action=action, task=self.config.task)

    def _clear_episode_buffers(self, clear_lerobot: bool) -> None:
        self._episode_rgbs = []
        self._episode_depths = []
        self._episode_states = []
        self._episode_actions = []
        self._episode_poses = []
        self._recording_elapsed_before_pause = 0.0
        self._recording_started_at = 0.0
        if clear_lerobot and hasattr(self, "_lerobot_writer"):
            try:
                self._lerobot_writer.clear_episode_buffer()
            except Exception as exc:
                self.error.emit(f"Could not clear LeRobot episode buffer: {exc}")

    @property
    def _episode_frames(self) -> int:
        return len(getattr(self, "_episode_rgbs", []))

    def _recording_elapsed(self, now: float | None = None) -> float:
        if self._mode != "recording" or self._recording_started_at <= 0:
            return self._recording_elapsed_before_pause
        now = now if now is not None else time.monotonic()
        return self._recording_elapsed_before_pause + max(0.0, now - self._recording_started_at)

    def _emit_stats(self, log_status: bool = False) -> None:
        now = time.monotonic()
        frames = self._episode_frames
        elapsed = max(self._recording_elapsed(now), 1e-6)
        fps = frames / elapsed if self._mode == "recording" and frames else 0.0
        reset_left = max(0.0, self._reset_deadline - now) if self._mode == "reset" else self._reset_left_when_paused
        stats = RecordStats(
            episode_index=min(self._session_episode_index, max(self.config.num_episodes - 1, 0)),
            total_episodes=self.config.num_episodes,
            mode=self._mode,
            frames=frames,
            fps=fps,
            reset_left_s=reset_left,
        )
        if log_status or now - self._last_status_emit >= 0.25:
            self.stats_changed.emit(stats)
            self._last_status_emit = now
        if log_status or now - self._last_status_log >= 2.0:
            self.log.emit(stats.status_text)
            self._last_status_log = now

    def _build_fk_solver(self):
        urdf_path = _resolve_workspace_path(self.config.urdf_path)
        self.log.emit("Using PinocchioFKSolver from record_so101_rgbd_raw.py / collect_eye_to_hand_data.py.")
        return self._record_module.PinocchioFKSolver(str(urdf_path), self.config.ee_frame)

    def _build_lerobot_writer(self):
        if not self.config.lerobot_enabled:
            return _NullLeRobotWriter()
        lerobot_root = _resolve_workspace_path(self.config.lerobot_root)
        if lerobot_root.exists():
            if not lerobot_root.is_dir():
                raise RuntimeError(f"LeRobot root exists but is not a directory: {lerobot_root}")
            if any(lerobot_root.iterdir()):
                raise RuntimeError(
                    f"LeRobot root already contains files: {lerobot_root}. "
                    "Choose a new local folder or disable LeRobot/DP RGB output."
                )
            try:
                lerobot_root.rmdir()
                self.log.emit(f"Removed empty LeRobot root left from validation: {lerobot_root}.")
            except Exception as exc:
                raise RuntimeError(f"Could not remove empty LeRobot root before dataset create: {lerobot_root}") from exc
        args = SimpleNamespace(
            lerobot_enabled=True,
            lerobot_image_key="observation.images.front",
            lerobot_root=lerobot_root,
            lerobot_repo_id=DEFAULT_RECORD_LOCAL_REPO_ID,
            repo_id=DEFAULT_RECORD_LOCAL_REPO_ID,
            dataset_root=_resolve_workspace_path(self.config.dataset_root),
            dataset_fps=self.config.dataset_fps,
            robot_type="so101_follower",
            height=self.config.height,
            width=self.config.width,
            lerobot_use_videos=self.config.use_videos,
            lerobot_overwrite=False,
            lerobot_image_writer_processes=None,
            lerobot_image_writer_threads=None,
            lerobot_video_backend=None,
        )
        return self._record_module.OptionalLeRobotV3Writer(args)

    def _build_metadata(self) -> dict[str, Any]:
        return {
            "repo_id": DEFAULT_RECORD_LOCAL_REPO_ID,
            "task": self.config.task,
            "robot_type": "so101_follower",
            "teleop_type": "so101_leader",
            "state": "SO101 follower joint positions, degrees",
            "action": "SO101 leader/follower commanded joint positions, degrees",
            "camera_serial": self.config.camera_serial,
            "width": self.config.width,
            "height": self.config.height,
            "camera_fps": self.config.camera_fps,
            "dataset_fps": self.config.dataset_fps,
            "color_format": self.config.color_format,
            "urdf_path": str(self.config.urdf_path),
            "ee_frame": self.config.ee_frame,
            "created_at": datetime.now().isoformat(),
            "raw_rgbd_note": "RGB and depth are preserved so DP3 export can produce XYZRGB point clouds.",
        }


class _NullLeRobotWriter:
    def add_frame(self, rgb, state, action, task: str) -> None:
        return

    def save_episode(self) -> None:
        return

    def clear_episode_buffer(self) -> None:
        return

    def consolidate(self) -> None:
        return


def _load_record_module():
    workspace_text = str(WORKSPACE_ROOT)
    if workspace_text not in sys.path:
        sys.path.insert(0, workspace_text)
    return importlib.import_module("record_so101_rgbd_raw")


def _resolve_workspace_path(path: Path) -> Path:
    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    return WORKSPACE_ROOT / path


def _next_episode_index(raw_dir: Path) -> int:
    nums = []
    for path in raw_dir.glob("episode_*.hdf5"):
        try:
            nums.append(int(path.stem.split("_")[-1]))
        except ValueError:
            continue
    return max(nums) + 1 if nums else 0


def _overwrite_dataset_root(dataset_root: Path, log) -> None:
    resolved = dataset_root.expanduser().resolve()
    unsafe_paths = {
        Path("/").resolve(),
        Path.home().resolve(),
        WORKSPACE_ROOT.resolve(),
        WORKSPACE_ROOT.parent.resolve(),
    }
    if resolved in unsafe_paths or len(resolved.parts) < 3:
        raise RuntimeError(f"Refusing to overwrite unsafe dataset root: {resolved}")
    if resolved.exists():
        if not resolved.is_dir():
            raise RuntimeError(f"Dataset root exists but is not a directory: {resolved}")
        log(f"Overwriting existing dataset root: {resolved}")
        shutil.rmtree(resolved)
    resolved.mkdir(parents=True, exist_ok=True)


def _colorize_depth(depth):
    np = importlib.import_module("numpy")
    depth_arr = np.asarray(depth, dtype=np.float32)
    valid = depth_arr[depth_arr > 0]
    if valid.size:
        high = float(np.percentile(valid, 95))
        scale = 255.0 / max(high, 1.0)
    else:
        scale = 1.0
    gray = np.clip(depth_arr * scale, 0, 255).astype(np.uint8)
    try:
        cv2 = importlib.import_module("cv2")
        return cv2.applyColorMap(gray, cv2.COLORMAP_JET)[..., ::-1].copy()
    except Exception:
        return np.stack([gray, np.flipud(gray), 255 - gray], axis=-1).astype(np.uint8)
