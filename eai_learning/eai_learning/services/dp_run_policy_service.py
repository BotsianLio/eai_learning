from __future__ import annotations

import importlib
import os
import queue
import sys
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal

from eai_learning.config import DPRunPolicyConfig, WORKSPACE_ROOT
from eai_learning.services.pi0_common import (
    OpenCVCapture,
    action_dict_from_vector,
    connect_so101_follower,
    load_record_module,
    resize_rgb,
)
from eai_learning.services.robot_motor_service import enable_all_motors_for_policy, release_all_motors_for_reset


@dataclass(frozen=True)
class DPPolicyStats:
    episode_index: int
    total_episodes: int
    mode: str
    step: int
    successful_runs: int
    failed_runs: int
    skipped_runs: int
    dry_run: bool
    task: str

    @property
    def status_text(self) -> str:
        return (
            f"DP Episode: {self.episode_index + 1}/{self.total_episodes}    "
            f"Mode: {self.mode.title()}    Step: {self.step}    "
            f"Successful Runs: {self.successful_runs}/{self.total_episodes}    "
            f"Failed: {self.failed_runs}    Skipped: {self.skipped_runs}    "
            f"Dry run: {self.dry_run}    Task: {self.task}"
        )


class DPRunPolicyThread(QThread):
    log = Signal(str)
    error = Signal(str)
    status_changed = Signal(object)
    front_frame_ready = Signal(object)
    gripper_frame_ready = Signal(object)
    review_requested = Signal(int)
    policy_finished = Signal(bool, str)

    def __init__(self, config: DPRunPolicyConfig, parent=None) -> None:
        super().__init__(parent)
        self.config = config
        self._stop_event = threading.Event()
        self._commands: queue.Queue[tuple[str, str | None]] = queue.Queue()
        self._mode = "starting"
        self._step = 0
        self._episode_index = 0
        self._successful_runs = 0
        self._failed_runs = 0
        self._skipped_runs = 0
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
        front_camera = None
        gripper_camera = None
        front_started = False
        gripper_started = False
        success = False
        message = ""
        try:
            self._record_module = load_record_module()
            self._np = importlib.import_module("numpy")
            self._validate()
            self._load_policy()

            self.log.emit(f"Connecting follower {self.config.follower_id} on {self.config.follower_port}.")
            self._helpers, follower = connect_so101_follower(self.config)
            self._follower = follower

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
                self.log.emit(f"DP policy gripper camera enabled from source {self.config.gripper_camera_source}.")
            elif len(self._expected_image_keys) > 1:
                raise RuntimeError(
                    "The checkpoint expects multiple image inputs "
                    f"{self._expected_image_keys}, but gripper camera is disabled."
                )

            self._mode = "idle"
            self.log.emit("DP policy mode ready. Press Run to start episode 1.")
            if self.config.dry_run:
                self.log.emit("Dry run is active; no robot actions will be sent.")
            else:
                self.log.emit("Dry run is OFF; actions will be safety-clamped before robot send.")
            self._emit_status()

            control_period = 1.0 / max(float(self.config.control_fps), 1.0)
            preview_period = 1.0 / max(min(float(self.config.front_fps), 15.0), 1.0)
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
                    if need_control:
                        self._policy_step(front_rgb, gripper_rgb)
                        next_control += control_period
                        if next_control < now - control_period:
                            next_control = now + control_period
                    next_preview += preview_period
                    if next_preview < now - preview_period:
                        next_preview = now + preview_period
                if self._mode == "running" and self._episode_elapsed() >= self.config.duration_s:
                    self._enter_review("DP policy episode duration reached.")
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
            if front_started and front_camera is not None:
                try:
                    front_camera.__exit__(None, None, None)
                    self.log.emit("DP policy front RealSense camera stopped.")
                except Exception as exc:
                    self.error.emit(f"Front camera stop warning: {exc}")
            if gripper_started and gripper_camera is not None:
                try:
                    gripper_camera.__exit__(None, None, None)
                    self.log.emit("DP policy gripper camera stopped.")
                except Exception as exc:
                    self.error.emit(f"Gripper camera stop warning: {exc}")
            if follower is not None:
                try:
                    release_all_motors_for_reset(follower, "follower", self.log.emit)
                    self._helpers.disconnect_device(follower)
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
        unfinished = max(
            0,
            self.config.num_episodes - self._successful_runs - self._failed_runs - self._skipped_runs,
        )
        return (
            "DP policy run summary: "
            f"Total target episodes: {self.config.num_episodes}; "
            f"Successful Runs: {self._successful_runs}; "
            f"Failed Runs: {self._failed_runs}; "
            f"Skipped Runs: {self._skipped_runs}; "
            f"Unfinished: {unfinished}."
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
                self._handle_review(payload or "skip")

    def _handle_run(self) -> None:
        if self._mode == "paused":
            self._mode = "running"
            self._episode_started_at = time.monotonic()
            self.log.emit("DP policy resumed.")
            self._emit_status()
            return
        if self._mode == "review":
            self.log.emit("Answer the DP episode review before starting the next episode.")
            return
        if self._mode == "running":
            self.log.emit("DP policy episode is already running.")
            return
        if self._episode_index >= self.config.num_episodes:
            self.log.emit("All requested DP policy episodes are complete.")
            self._stop_event.set()
            return
        self._step = 0
        if hasattr(self._policy, "reset"):
            self._policy.reset()
        self._enable_follower_for_policy()
        self._episode_started_at = time.monotonic()
        self._episode_elapsed_before_pause = 0.0
        self._mode = "running"
        self.log.emit(f"Starting DP policy episode {self._episode_index + 1}/{self.config.num_episodes}.")
        self._emit_status()

    def _handle_next(self) -> None:
        if self._mode in {"running", "paused"}:
            self._enter_review("DP policy episode ended early by Next.")
        elif self._mode == "review":
            self.log.emit("DP episode is already waiting for review.")
        else:
            self.log.emit("Next requested, but no DP policy episode is running.")

    def _handle_pause(self) -> None:
        if self._mode == "running":
            self._episode_elapsed_before_pause += max(0.0, time.monotonic() - self._episode_started_at)
            self._mode = "paused"
            self.log.emit("DP policy paused. No actions are being sent.")
            self._emit_status()
        elif self._mode == "paused":
            self._episode_started_at = time.monotonic()
            self._mode = "running"
            self.log.emit("DP policy resumed.")
            self._emit_status()
        else:
            self.log.emit("Pause requested, but DP policy is not running.")

    def _handle_review(self, result: str) -> None:
        if self._mode != "review":
            self.log.emit("Received DP episode review while not in review state; ignoring.")
            return
        if result == "success":
            self._successful_runs += 1
            self.log.emit(f"DP episode {self._episode_index + 1} marked successful.")
        elif result == "fail":
            self._failed_runs += 1
            self.log.emit(f"DP episode {self._episode_index + 1} marked failed.")
        else:
            self._skipped_runs += 1
            self.log.emit(f"DP episode {self._episode_index + 1} skipped.")
        self._episode_index += 1
        self._emit_status()
        if self._episode_index >= self.config.num_episodes:
            self.log.emit("All requested DP policy episodes have been reviewed.")
            self._stop_event.set()
        else:
            self._mode = "idle"
            self.log.emit(f"Ready for DP policy episode {self._episode_index + 1}. Press Run to start.")
            self._emit_status()

    def _enter_review(self, reason: str) -> None:
        if self._mode == "review":
            return
        self._mode = "review"
        self._episode_elapsed_before_pause = 0.0
        self.log.emit(reason)
        self.log.emit("DP policy episode waiting for review. No actions are being sent.")
        self._release_follower_for_reset()
        self._emit_status()
        self.review_requested.emit(self._episode_index + 1)

    def _release_follower_for_reset(self) -> None:
        follower = getattr(self, "_follower", None)
        if follower is None:
            return
        self.log.emit("DP policy episode ended: releasing follower motors so you can reset the arm by hand.")
        release_all_motors_for_reset(follower, "follower", self.log.emit)

    def _enable_follower_for_policy(self) -> None:
        follower = getattr(self, "_follower", None)
        if follower is None:
            return
        self.log.emit("Preparing follower for DP policy control after manual reset.")
        enable_all_motors_for_policy(follower, "follower", self.log.emit)

    def _episode_elapsed(self) -> float:
        if self._mode == "running":
            return self._episode_elapsed_before_pause + max(0.0, time.monotonic() - self._episode_started_at)
        return self._episode_elapsed_before_pause

    def _policy_step(self, front_rgb, gripper_rgb) -> None:
        obs_raw = self._record_module.get_follower_observation(self._follower)
        state = self._record_module.joint_vector_from_dict(obs_raw)
        observation: dict[str, Any] = {
            "observation.state": state.astype(self._np.float32),
            self.config.front_camera_key: front_rgb,
        }
        if self.config.use_gripper_camera and gripper_rgb is not None:
            observation[self.config.gripper_camera_key] = gripper_rgb
        try:
            action = self._predict_action(
                observation=observation,
                policy=self._policy,
                device=self._torch.device(self.config.device),
                preprocessor=self._preprocessor,
                postprocessor=self._postprocessor,
                use_amp=self.config.use_amp,
                task=self.config.task,
                robot_type=self.config.robot_type,
            )
            pred = self._action_to_vector(action, state)
        except Exception as exc:
            self._mode = "paused"
            self.error.emit(f"DP inference error; policy paused and no action was sent: {exc}")
            self._emit_status()
            return
        if self.config.max_action_delta > 0:
            pred = self._np.clip(
                pred,
                state.astype(self._np.float32) - float(self.config.max_action_delta),
                state.astype(self._np.float32) + float(self.config.max_action_delta),
            ).astype(self._np.float32)
        action_dict = action_dict_from_vector(pred, obs_raw, self._record_module)
        if self.config.dry_run:
            if self._step % max(int(self.config.control_fps), 1) == 0:
                self.log.emit(f"Dry run DP action: {self._np.round(pred, 2).tolist()}")
        elif self._mode == "running":
            self._helpers.send_follower_action(self._follower, action_dict)
        self._step += 1
        self._emit_status()

    def _action_to_vector(self, action, state):
        if isinstance(action, dict):
            return self._record_module.joint_vector_from_dict(action).astype(self._np.float32)
        if hasattr(action, "detach"):
            arr = action.detach().cpu().numpy()
        else:
            arr = self._np.asarray(action)
        arr = self._np.asarray(arr, dtype=self._np.float32).squeeze()
        if arr.ndim != 1:
            raise RuntimeError(f"DP policy action has shape {arr.shape}, expected a 1D joint vector.")
        if arr.shape[0] != state.shape[0]:
            raise RuntimeError(f"DP policy action has shape {arr.shape}, expected {state.shape}.")
        return arr

    def _load_policy(self) -> None:
        checkpoint_path = _resolve_path(self.config.checkpoint_path)
        import_path = _prepare_lerobot_import(self.config.lerobot_source)
        import_path_text = str(import_path) if import_path is not None else "installed package"
        import_path_status = str(import_path) in sys.path if import_path is not None else "using installed package"
        self.log.emit(f"Selected LeRobot source/path: {self.config.lerobot_source}")
        self.log.emit(f"Resolved LeRobot import path: {import_path_text}")
        self.log.emit(f"LeRobot import path on sys.path: {import_path_status}")
        self.log.emit(f"CUDA_VISIBLE_DEVICES for DP policy: {os.environ.get('CUDA_VISIBLE_DEVICES', '(unset)')}")
        self.log.emit(f"Loading local DP policy checkpoint: {checkpoint_path}")
        try:
            self._torch = importlib.import_module("torch")
            _validate_torch_device(self._torch, self.config.device)
            policies_cfg = importlib.import_module("lerobot.configs.policies")
            factory = importlib.import_module("lerobot.policies.factory")
        except Exception as exc:
            raise RuntimeError(f"Could not import LeRobot policy modules from selected source: {exc}") from exc
        control_utils = _import_control_utils(self.log.emit)
        if control_utils is not None:
            self._predict_action = control_utils.predict_action
        else:
            self._predict_action = _predict_action_compat
            self.log.emit("Using local DP predict_action compatibility wrapper.")
        if str(self.config.device).lower() == "cpu" and getattr(self._torch, "cuda", None) is not None:
            try:
                if self._torch.cuda.is_available():
                    self.log.emit("DP policy device is CPU. Change Device to cuda or cuda:0 in the dialog to use the GPU.")
            except Exception:
                pass

        cfg = policies_cfg.PreTrainedConfig.from_pretrained(checkpoint_path, local_files_only=True)
        cfg.device = self.config.device
        cfg.use_amp = bool(self.config.use_amp and str(self.config.device).startswith("cuda"))
        cfg.pretrained_path = checkpoint_path
        policy_cls = factory.get_policy_class(cfg.type)
        policy = policy_cls.from_pretrained(checkpoint_path, config=cfg, local_files_only=True)
        policy.to(cfg.device)
        policy.eval()
        if hasattr(policy, "reset"):
            policy.reset()
        try:
            preprocessor, postprocessor = factory.make_pre_post_processors(
                policy_cfg=cfg,
                pretrained_path=str(checkpoint_path),
                preprocessor_overrides={"device_processor": {"device": str(cfg.device)}},
            )
        except TypeError:
            preprocessor, postprocessor = factory.make_pre_post_processors(
                policy_cfg=cfg,
                pretrained_path=str(checkpoint_path),
            )
        self._policy = policy
        self._policy_cfg = cfg
        self._preprocessor = preprocessor
        self._postprocessor = postprocessor
        self._expected_image_keys = _image_keys_from_config(cfg)
        self._validate_policy_features(cfg)
        self.log.emit(f"Loaded LeRobot policy type: {cfg.type}")
        self.log.emit(f"Policy device: {cfg.device}; use_amp: {cfg.use_amp}")
        self.log.emit(f"Policy input features: {_feature_summary(getattr(cfg, 'input_features', {}) or {})}")
        self.log.emit(f"Policy expected image keys: {', '.join(self._expected_image_keys) or '(none)'}")

    def _validate_policy_features(self, cfg) -> None:
        image_keys = set(self._expected_image_keys)
        if self.config.front_camera_key not in image_keys:
            raise RuntimeError(
                f"Checkpoint expects image key(s) {sorted(image_keys)}, but front camera key is "
                f"'{self.config.front_camera_key}'. Select the expected key in the DP Run Policy dialog."
            )
        if self.config.use_gripper_camera and self.config.gripper_camera_key not in image_keys:
            raise RuntimeError(
                f"Checkpoint expects image key(s) {sorted(image_keys)}, but gripper camera key is "
                f"'{self.config.gripper_camera_key}'."
            )
        missing_keys = image_keys - {self.config.front_camera_key}
        if self.config.use_gripper_camera:
            missing_keys -= {self.config.gripper_camera_key}
        if missing_keys:
            raise RuntimeError(
                f"Checkpoint expects image key(s) {sorted(image_keys)}, but the dialog only provides "
                f"{self.config.front_camera_key}"
                + (f" and {self.config.gripper_camera_key}" if self.config.use_gripper_camera else "")
                + "."
            )
        if "observation.state" not in (getattr(cfg, "input_features", {}) or {}):
            raise RuntimeError("Checkpoint does not declare observation.state in input_features.")

    def _validate(self) -> None:
        checkpoint = _resolve_path(self.config.checkpoint_path)
        source = self.config.lerobot_source
        if not checkpoint.exists():
            raise RuntimeError(f"Policy checkpoint path does not exist: {checkpoint}")
        if not checkpoint.is_dir():
            raise RuntimeError(f"Policy checkpoint path should be a pretrained_model folder: {checkpoint}")
        if not (checkpoint / "config.json").exists():
            raise RuntimeError(f"Policy checkpoint folder is missing config.json: {checkpoint}")
        if str(source) != "installed" and not Path(str(source)).expanduser().exists():
            raise RuntimeError(f"LeRobot source path does not exist: {source}")
        if not self.config.follower_port:
            raise RuntimeError("Follower port is required.")
        if not self.config.follower_id:
            raise RuntimeError("Follower id is required.")
        if not self.config.front_camera_serial:
            raise RuntimeError("Front RealSense serial is required.")
        if not self.config.front_camera_key:
            raise RuntimeError("Front camera key is required.")
        if self.config.use_gripper_camera and not self.config.gripper_camera_source:
            raise RuntimeError("Gripper camera source is required when gripper camera is enabled.")
        if self.config.use_gripper_camera and not self.config.gripper_camera_key:
            raise RuntimeError("Gripper camera key is required when gripper camera is enabled.")
        if self.config.control_fps <= 0:
            raise RuntimeError("Control FPS must be greater than 0.")
        if self.config.duration_s <= 0:
            raise RuntimeError("Episode duration must be greater than 0.")
        if self.config.num_episodes <= 0:
            raise RuntimeError("Number of evaluation episodes must be greater than 0.")
        if self.config.max_action_delta < 0:
            raise RuntimeError("Max action delta must be 0 or greater.")

    def _emit_status(self) -> None:
        self.status_changed.emit(
            DPPolicyStats(
                episode_index=min(self._episode_index, max(self.config.num_episodes - 1, 0)),
                total_episodes=self.config.num_episodes,
                mode=self._mode,
                step=self._step,
                successful_runs=self._successful_runs,
                failed_runs=self._failed_runs,
                skipped_runs=self._skipped_runs,
                dry_run=self.config.dry_run,
                task=self.config.task,
            )
        )


def _resolve_path(path: Path | str) -> Path:
    resolved = Path(path).expanduser()
    if resolved.is_absolute():
        return resolved
    return WORKSPACE_ROOT / resolved


def _resolve_lerobot_import_path(source: Path | str) -> Path | None:
    text = str(source).strip()
    if not text or text == "installed":
        return None
    root = Path(text).expanduser()
    src = root / "src"
    return src if src.exists() else root


def _prepare_lerobot_import(source: Path | str) -> Path | None:
    import_path = _resolve_lerobot_import_path(source)
    if import_path is None:
        return None
    import_path_text = str(import_path)
    if import_path_text in sys.path:
        sys.path.remove(import_path_text)
    sys.path.insert(0, import_path_text)
    current = sys.modules.get("lerobot")
    current_file = getattr(current, "__file__", "") if current is not None else ""
    if current_file and not str(Path(current_file).resolve()).startswith(str(import_path.resolve())):
        for module_name in list(sys.modules):
            if module_name == "lerobot" or module_name.startswith("lerobot."):
                sys.modules.pop(module_name, None)
    return import_path


def _import_control_utils(log) -> Any | None:
    try:
        control_utils = importlib.import_module("lerobot.utils.control_utils")
        log(f"Imported lerobot.utils.control_utils from: {getattr(control_utils, '__file__', '(unknown)')}")
        return control_utils
    except ModuleNotFoundError as exc:
        if exc.name not in {"lerobot.utils.control_utils", "control_utils"}:
            raise
        log(
            "lerobot.utils.control_utils was not found in the imported LeRobot package; "
            "falling back to the GUI compatibility wrapper."
        )
        return None


def _validate_torch_device(torch, device: str) -> None:
    text = str(device).strip().lower()
    if text.startswith("cuda") and not torch.cuda.is_available():
        visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            visible_count = torch.cuda.device_count()
        except Exception:
            visible_count = None
        details = [
            f"torch version: {getattr(torch, '__version__', '(unknown)')}",
            f"torch file: {getattr(torch, '__file__', '(unknown)')}",
            f"torch.version.cuda: {getattr(getattr(torch, 'version', None), 'cuda', None)}",
            f"CUDA_VISIBLE_DEVICES: {visible_devices or '(unset)'}",
        ]
        if visible_count is None:
            try:
                details.append(f"torch.cuda.device_count(): {torch.cuda.device_count()}")
            except Exception as exc:
                details.append(f"torch.cuda.device_count() failed: {exc}")
        else:
            details.append(f"torch.cuda.device_count(): {visible_count}")
        if visible_devices and visible_count == 0:
            details.append(
                "CUDA_VISIBLE_DEVICES is set but PyTorch sees 0 GPUs. "
                "If this machine has GPUs 0 and 1, CUDA_VISIBLE_DEVICES=2 hides all GPUs; "
                "unset it or set it to 0/1 before launching the GUI."
            )
        raise RuntimeError(
            f"Device is set to '{device}', but PyTorch CUDA is not available in this Python environment. "
            "nvidia-smi can still show GPUs when this Python environment has a CPU-only or incompatible PyTorch build. "
            "Launch eai_learning from a CUDA-enabled LeRobot environment or choose cpu.\n"
            + "\n".join(details)
        )


def _predict_action_compat(
    observation: dict[str, Any],
    policy,
    device,
    preprocessor,
    postprocessor,
    use_amp: bool,
    task: str | None = None,
    robot_type: str | None = None,
):
    torch = importlib.import_module("torch")
    prepared = dict(observation)
    for name, value in list(prepared.items()):
        tensor = torch.from_numpy(value)
        if "image" in name:
            tensor = tensor.type(torch.float32) / 255
            tensor = tensor.permute(2, 0, 1).contiguous()
        prepared[name] = tensor.unsqueeze(0).to(device)
    prepared["task"] = task if task else ""
    prepared["robot_type"] = robot_type if robot_type else ""
    with (
        torch.inference_mode(),
        torch.autocast(device_type=device.type) if device.type == "cuda" and use_amp else nullcontext(),
    ):
        prepared = preprocessor(prepared)
        action = policy.select_action(prepared)
        return postprocessor(action)


def _image_keys_from_config(cfg) -> list[str]:
    try:
        image_features = getattr(cfg, "image_features")
        if isinstance(image_features, dict):
            return list(image_features.keys())
    except Exception:
        pass
    features = getattr(cfg, "input_features", {}) or {}
    return [
        key
        for key, value in features.items()
        if str(getattr(value, "type", "")).endswith("VISUAL") or str(getattr(value, "type", "")) == "FeatureType.VISUAL"
    ]


def _feature_summary(features: dict[str, Any]) -> str:
    parts = []
    for key, value in features.items():
        shape = getattr(value, "shape", None)
        feature_type = getattr(value, "type", None)
        parts.append(f"{key}: type={feature_type}, shape={shape}")
    return "; ".join(parts)
