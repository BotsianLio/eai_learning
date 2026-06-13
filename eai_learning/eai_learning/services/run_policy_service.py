from __future__ import annotations

import importlib
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal

from eai_learning.config import RunPolicyConfig, WORKSPACE_ROOT
from eai_learning.services.robot_motor_service import enable_all_motors_for_policy, release_all_motors_for_reset


@dataclass(frozen=True)
class RunPolicyStats:
    episode_index: int
    total_episodes: int
    mode: str
    step: int
    successful_runs: int
    failed_runs: int
    dry_run: bool
    device: str

    @property
    def status_text(self) -> str:
        episode = f"{min(self.episode_index + 1, self.total_episodes)}/{self.total_episodes}"
        mode = self.mode.title()
        return (
            f"Policy Episode: {episode}    Mode: {mode}    Step: {self.step}    "
            f"Successful Runs: {self.successful_runs}/{self.total_episodes}    "
            f"Failed Runs: {self.failed_runs}    Dry run: {self.dry_run}"
        )


@dataclass(frozen=True)
class CheckpointInfo:
    expected_points: int | None = None
    expected_channels: int | None = None
    use_pc_color: bool | None = None
    warning: str = ""


class RunPolicyThread(QThread):
    log = Signal(str)
    error = Signal(str)
    status_changed = Signal(object)
    frame_ready = Signal(object, object)
    review_requested = Signal(int)
    policy_finished = Signal(bool, str)

    def __init__(self, config: RunPolicyConfig, parent=None) -> None:
        super().__init__(parent)
        self.config = config
        self._stop_event = threading.Event()
        self._commands: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._mode = "starting"
        self._step = 0
        self._episode_index = 0
        self._successful_runs = 0
        self._failed_runs = 0
        self._episode_started_at = 0.0
        self._episode_elapsed_before_pause = 0.0

    def stop(self) -> None:
        self._stop_event.set()
        self._commands.put(("finish", None))

    def request_run(self) -> None:
        self._commands.put(("run", None))

    def request_next(self) -> None:
        self._commands.put(("next", None))

    def request_pause(self) -> None:
        self._commands.put(("pause", None))

    def record_episode_result(self, result: str) -> None:
        self._commands.put(("review", result))

    def run(self) -> None:
        follower = None
        camera = None
        camera_started = False
        success = False
        message = ""
        try:
            paths = _RunPolicyPaths(self.config)
            self._validate_inputs(paths)
            self._emit_status()

            policy_module = _load_policy_module()
            np = policy_module.np
            torch = policy_module.torch

            self.log.emit(
                "For color-aware tasks, train/export with point_cloud shape [N, 6] and use_pc_color=true. "
                "If checkpoint expects [N, 3], RGB will not be used."
            )
            policy, self._n_obs_steps, _n_action_steps, expected_points, expected_channels, meta = policy_module.load_policy(
                paths.checkpoint_path,
                paths.dp3_root,
                self.config.device,
            )
            self._policy = policy
            self._expected_channels = int(expected_channels)
            self._np = np
            self._torch = torch
            self._policy_module = policy_module
            self._base_T_camera = policy_module.load_base_T_camera(paths.extrinsics_path)
            self._workspace = list(self.config.workspace) if self.config.workspace_enabled else None
            if self.config.num_inference_steps > 0:
                self._policy.num_inference_steps = int(self.config.num_inference_steps)

            info = inspect_checkpoint(paths.checkpoint_path)
            self._log_checkpoint_info(info, expected_points, expected_channels, meta)
            if int(expected_points) != self.config.num_points:
                raise RuntimeError(
                    f"Checkpoint expects {expected_points} points, but dialog Num points is "
                    f"{self.config.num_points}. Set Num points to {expected_points}."
                )

            SO101Follower, SO101FollowerConfig = policy_module.import_so101_follower()
            self.log.emit(f"Connecting follower {self.config.follower_id} on {self.config.follower_port}.")
            follower = policy_module.connect_device(
                SO101Follower,
                SO101FollowerConfig(port=self.config.follower_port, id=self.config.follower_id),
                self.config.robot_calibrate,
            )
            self._follower = follower

            RealSenseCapture = policy_module.RealSenseCapture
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
            self._intrinsics = policy_module.intrinsics_dict(color_intr, depth_intr)
            self._pc_hist = deque(maxlen=self._n_obs_steps)
            self._state_hist = deque(maxlen=self._n_obs_steps)
            self._mode = "idle"
            self.log.emit("Run Policy mode ready. Press Run to start episode 1.")
            self._emit_status()

            control_period = 1.0 / max(float(self.config.control_fps), 1e-6)
            preview_period = 1.0 / max(min(float(self.config.camera_fps), 15.0), 1.0)
            next_control = time.monotonic()
            next_preview = time.monotonic()

            while not self._stop_event.is_set():
                self._process_commands()
                if self._stop_event.is_set():
                    break

                now = time.monotonic()
                need_control = self._mode == "running" and now >= next_control
                need_preview = now >= next_preview or need_control
                if need_preview:
                    rgb, depth = camera.read_frame()
                    if depth is None:
                        raise RuntimeError("Depth frame is missing; D455 depth must be enabled.")
                    self.frame_ready.emit(rgb, _colorize_depth(depth))

                    if need_control:
                        self._policy_step(rgb, depth)
                        next_control += control_period
                        if next_control < now - control_period:
                            next_control = now + control_period

                    next_preview += preview_period
                    if next_preview < now - preview_period:
                        next_preview = now + preview_period

                if self._mode == "running" and self._episode_elapsed() >= self.config.duration_s:
                    self._enter_review("Episode duration reached.")

                sleep_until = min(next_control if self._mode == "running" else next_preview, next_preview)
                time.sleep(max(0.001, min(0.01, sleep_until - time.monotonic())))

            success = True
            message = self.summary_text
        except Exception as exc:
            message = str(exc)
            self.error.emit(message)
            self._mode = "error"
            self._emit_status()
        finally:
            self._stop_event.set()
            if camera_started and camera is not None:
                try:
                    camera.__exit__(None, None, None)
                    self.log.emit("Policy RealSense camera stopped.")
                except Exception as exc:
                    self.error.emit(f"Policy camera stop warning: {exc}")
            helpers = getattr(self, "_policy_module", None)
            if follower is not None and helpers is not None:
                try:
                    release_all_motors_for_reset(follower, "follower", self.log.emit)
                    helpers.disconnect_device(follower)
                    self.log.emit("Follower disconnected.")
                except Exception as exc:
                    self.error.emit(f"Follower disconnect warning: {exc}")
            if self._mode != "error":
                self._mode = "finished"
                self._emit_status()
            self.log.emit(self.summary_text)
            self.policy_finished.emit(success and self._mode != "error", message or self.summary_text)

    @property
    def summary_text(self) -> str:
        skipped = max(0, self.config.num_policy_episodes - self._successful_runs - self._failed_runs)
        return (
            "Policy run summary: "
            f"Total target episodes: {self.config.num_policy_episodes}; "
            f"Successful Runs: {self._successful_runs}; "
            f"Failed Runs: {self._failed_runs}; "
            f"Unfinished/Skipped: {skipped}."
        )

    def _process_commands(self) -> None:
        while True:
            try:
                command, payload = self._commands.get_nowait()
            except queue.Empty:
                return

            if command == "finish":
                self._stop_event.set()
                return
            if command == "run":
                self._handle_run()
            elif command == "next":
                self._handle_next()
            elif command == "pause":
                self._handle_pause()
            elif command == "review":
                self._handle_review(str(payload))

    def _handle_run(self) -> None:
        if self._mode == "paused":
            self._mode = "running"
            self._episode_started_at = time.monotonic()
            self.log.emit("Policy resumed.")
            self._emit_status()
            return
        if self._mode == "review":
            self.log.emit("Answer the episode review before starting the next episode.")
            return
        if self._mode == "running":
            self.log.emit("Policy episode is already running.")
            return
        if self._episode_index >= self.config.num_policy_episodes:
            self.log.emit("All requested policy episodes are complete.")
            self._stop_event.set()
            return

        self._step = 0
        self._pc_hist.clear()
        self._state_hist.clear()
        self._enable_follower_for_policy()
        self._episode_started_at = time.monotonic()
        self._episode_elapsed_before_pause = 0.0
        self._mode = "running"
        self.log.emit(f"Starting policy episode {self._episode_index + 1}/{self.config.num_policy_episodes}.")
        if self.config.dry_run:
            self.log.emit("Dry run is active; no robot actions will be sent.")
        else:
            self.log.emit("Dry run is OFF; policy actions will be sent to the robot.")
        self._emit_status()

    def _handle_next(self) -> None:
        if self._mode in {"running", "paused"}:
            self._enter_review("Policy episode ended early by Next.")
        elif self._mode == "review":
            self.log.emit("Episode is already waiting for review.")
        else:
            self.log.emit("Next requested, but no policy episode is running.")

    def _handle_pause(self) -> None:
        if self._mode == "running":
            self._episode_elapsed_before_pause += max(0.0, time.monotonic() - self._episode_started_at)
            self._mode = "paused"
            self.log.emit("Policy paused. No actions are being sent.")
            self._emit_status()
        elif self._mode == "paused":
            self._mode = "running"
            self._episode_started_at = time.monotonic()
            self.log.emit("Policy resumed.")
            self._emit_status()
        else:
            self.log.emit("Pause requested, but policy is not running.")

    def _handle_review(self, result: str) -> None:
        if self._mode != "review":
            self.log.emit("Received episode review while not in review state; ignoring.")
            return
        if result == "good":
            self._successful_runs += 1
            self.log.emit(f"Episode {self._episode_index + 1} marked good.")
        elif result == "bad":
            self._failed_runs += 1
            self.log.emit(f"Episode {self._episode_index + 1} marked bad.")
        else:
            self.log.emit(f"Episode {self._episode_index + 1} not counted.")
        self._episode_index += 1
        self._emit_status()
        if self._episode_index >= self.config.num_policy_episodes:
            self.log.emit("All requested policy episodes have been reviewed.")
            self._stop_event.set()
        else:
            self._mode = "idle"
            self.log.emit(f"Ready for policy episode {self._episode_index + 1}. Press Run to start.")
            self._emit_status()

    def _enter_review(self, reason: str) -> None:
        if self._mode == "review":
            return
        self._mode = "review"
        self._episode_elapsed_before_pause = 0.0
        self.log.emit(reason)
        self.log.emit("Policy episode waiting for review. No actions are being sent.")
        self._release_follower_for_reset()
        self._emit_status()
        self.review_requested.emit(self._episode_index + 1)

    def _release_follower_for_reset(self) -> None:
        follower = getattr(self, "_follower", None)
        if follower is None:
            return
        self.log.emit("Policy episode ended: releasing follower motors so you can reset the arm by hand.")
        release_all_motors_for_reset(follower, "follower", self.log.emit)

    def _enable_follower_for_policy(self) -> None:
        follower = getattr(self, "_follower", None)
        if follower is None:
            return
        self.log.emit("Preparing follower for policy control after manual reset.")
        enable_all_motors_for_policy(follower, "follower", self.log.emit)

    def _episode_elapsed(self) -> float:
        if self._mode == "running":
            return self._episode_elapsed_before_pause + max(0.0, time.monotonic() - self._episode_started_at)
        return self._episode_elapsed_before_pause

    def _policy_step(self, rgb, depth) -> None:
        obs = self._policy_module.get_follower_observation(self._follower)
        state = self._policy_module.joint_vector_from_dict(obs)
        pc = self._policy_module.build_point_cloud(
            rgb=rgb,
            depth=depth,
            intr=self._intrinsics,
            base_T_camera=self._base_T_camera,
            workspace=self._workspace,
            min_depth=self.config.min_depth,
            max_depth=self.config.max_depth,
            stride=self.config.stride,
            num_points=self.config.num_points,
            sample_method=self.config.sample_method,
            voxel_size=self.config.voxel_size,
        )
        pc = self._policy_module.adapt_point_cloud_shape(pc, self._expected_channels)

        self._pc_hist.append(pc)
        self._state_hist.append(state.astype(self._np.float32))
        if len(self._pc_hist) < self._n_obs_steps:
            self.log.emit(f"warming observation history {len(self._pc_hist)}/{self._n_obs_steps}")
            self._emit_status()
            return

        obs_batch = {
            "point_cloud": self._torch.from_numpy(self._np.stack(self._pc_hist)[None]).to(self.config.device),
            "agent_pos": self._torch.from_numpy(self._np.stack(self._state_hist)[None]).to(self.config.device),
        }
        with self._torch.no_grad():
            result = self._policy.predict_action(obs_batch)
        pred_seq = result["action"][0].detach().cpu().numpy().astype(self._np.float32)
        pred = self._policy_module.clamp_action(pred_seq[0], state.astype(self._np.float32), self.config.max_action_delta)
        action_dict = self._policy_module.make_action_dict(pred, obs)

        if not self.config.dry_run and self._mode == "running":
            self._policy_module.send_follower_action(self._follower, action_dict)

        if self._step % max(int(self.config.control_fps), 1) == 0:
            delta = pred - state
            self.log.emit(
                f"step {self._step:04d} "
                f"state={self._np.round(state, 2).tolist()} "
                f"cmd={self._np.round(pred, 2).tolist()} "
                f"delta={self._np.round(delta, 2).tolist()}"
            )
        self._step += 1
        self._emit_status()

    def _emit_status(self) -> None:
        self.status_changed.emit(
            RunPolicyStats(
                episode_index=min(self._episode_index, max(self.config.num_policy_episodes - 1, 0)),
                total_episodes=self.config.num_policy_episodes,
                mode=self._mode,
                step=self._step,
                successful_runs=self._successful_runs,
                failed_runs=self._failed_runs,
                dry_run=self.config.dry_run,
                device=self.config.device,
            )
        )

    def _validate_inputs(self, paths: "_RunPolicyPaths") -> None:
        if not (WORKSPACE_ROOT / "run_so101_dp3_policy.py").exists():
            raise RuntimeError("run_so101_dp3_policy.py missing from workspace root")
        if not paths.checkpoint_path.exists():
            raise RuntimeError(f"Checkpoint path does not exist: {paths.checkpoint_path}")
        if not paths.dp3_root.exists():
            raise RuntimeError(f"DP3 root does not exist: {paths.dp3_root}")
        if not ((paths.dp3_root / "diffusion_policy_3d").exists() or (paths.dp3_root / "3D-Diffusion-Policy" / "diffusion_policy_3d").exists()):
            raise RuntimeError(f"DP3 root must contain diffusion_policy_3d package: {paths.dp3_root}")
        if not self.config.follower_port:
            raise RuntimeError("Follower port is required.")
        if not self.config.follower_id:
            raise RuntimeError("Follower id is required.")
        if not paths.extrinsics_path.exists():
            raise RuntimeError(f"Extrinsics path does not exist: {paths.extrinsics_path}")
        if self.config.num_points <= 0:
            raise RuntimeError("Num points must be greater than 0.")
        if self.config.num_policy_episodes <= 0:
            raise RuntimeError("Number of policy episodes must be greater than 0.")
        if self.config.min_depth <= 0:
            raise RuntimeError("Min depth must be greater than 0.")
        if self.config.max_depth <= self.config.min_depth:
            raise RuntimeError("Max depth must be greater than min depth.")
        if self.config.stride < 1:
            raise RuntimeError("Stride must be at least 1.")
        if self.config.control_fps <= 0:
            raise RuntimeError("Control FPS must be greater than 0.")
        if self.config.duration_s <= 0:
            raise RuntimeError("Duration seconds must be greater than 0.")
        if self.config.num_inference_steps <= 0:
            raise RuntimeError("Num inference steps must be greater than 0.")
        if self.config.max_action_delta <= 0:
            raise RuntimeError("Max action delta must be greater than 0.")
        if self.config.voxel_size <= 0:
            raise RuntimeError("Voxel size must be greater than 0.")
        if self.config.sample_method not in {"random", "voxel-average"}:
            raise RuntimeError("Sample method must be random or voxel-average.")
        if self.config.workspace_enabled:
            xmin, xmax, ymin, ymax, zmin, zmax = self.config.workspace
            if xmin >= xmax or ymin >= ymax or zmin >= zmax:
                raise RuntimeError("Workspace crop bounds must satisfy xmin < xmax, ymin < ymax, and zmin < zmax.")

    def _log_checkpoint_info(self, info: CheckpointInfo, expected_points: int, expected_channels: int, meta: dict[str, Any]) -> None:
        self.log.emit(f"Loaded checkpoint metadata: source={meta.get('source')}, epoch={meta.get('epoch')}, global_step={meta.get('global_step')}")
        self.log.emit(f"Checkpoint point cloud shape: [{expected_points}, {expected_channels}]")
        self.log.emit("C=6 means XYZRGB/color is used; C=3 means XYZ only/color ignored.")
        if info.warning:
            self.log.emit(f"Checkpoint inspection warning: {info.warning}")
        elif info.use_pc_color is not None:
            self.log.emit(f"Checkpoint use_pc_color: {info.use_pc_color}")
        if int(expected_channels) == 3:
            self.log.emit("Checkpoint expects XYZ only. Color/RGB will be ignored.")
        elif int(expected_channels) == 6:
            self.log.emit("Checkpoint expects XYZRGB. Color will be used.")


def _load_policy_module():
    workspace_text = str(WORKSPACE_ROOT)
    if workspace_text not in sys.path:
        sys.path.insert(0, workspace_text)
    try:
        return importlib.import_module("run_so101_dp3_policy")
    except Exception as exc:
        raise RuntimeError(
            "Could not import run_so101_dp3_policy.py in the GUI environment. "
            f"A subprocess/server mode may be needed later. Details: {exc}"
        ) from exc


def inspect_checkpoint(checkpoint_path: Path) -> CheckpointInfo:
    try:
        import dill  # type: ignore
        import torch  # type: ignore
    except Exception as exc:
        return CheckpointInfo(warning=f"torch/dill unavailable for checkpoint shape inspection: {exc}")

    try:
        try:
            payload = torch.load(str(checkpoint_path), pickle_module=dill, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(str(checkpoint_path), pickle_module=dill, map_location="cpu")
        cfg = payload.get("cfg")
        shape = _select(cfg, "shape_meta.obs.point_cloud.shape")
        if shape is None:
            return CheckpointInfo(warning="checkpoint cfg.shape_meta.obs.point_cloud.shape was not found")
        shape_values = list(shape)
        expected_points = int(shape_values[0]) if len(shape_values) >= 1 else None
        expected_channels = int(shape_values[1]) if len(shape_values) >= 2 else None
        use_pc_color = _select(cfg, "policy.use_pc_color")
        if use_pc_color is None:
            use_pc_color = _select(cfg, "shape_meta.obs.point_cloud.use_pc_color")
        return CheckpointInfo(
            expected_points=expected_points,
            expected_channels=expected_channels,
            use_pc_color=bool(use_pc_color) if use_pc_color is not None else None,
        )
    except Exception as exc:
        return CheckpointInfo(warning=f"could not inspect checkpoint shape metadata: {exc}")


def _select(obj: Any, dotted_path: str) -> Any:
    try:
        from omegaconf import OmegaConf  # type: ignore

        value = OmegaConf.select(obj, dotted_path)
        if value is not None:
            return value
    except Exception:
        pass

    current = obj
    for part in dotted_path.split("."):
        if current is None:
            return None
        if isinstance(current, dict):
            current = current.get(part)
        else:
            current = getattr(current, part, None)
    return current


class _RunPolicyPaths:
    def __init__(self, config: RunPolicyConfig) -> None:
        self.checkpoint_path = _resolve_workspace_path(config.checkpoint_path)
        self.dp3_root = _resolve_workspace_path(config.dp3_root)
        self.extrinsics_path = _resolve_workspace_path(config.extrinsics_path)


def _resolve_workspace_path(path: Path) -> Path:
    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    return WORKSPACE_ROOT / path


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
