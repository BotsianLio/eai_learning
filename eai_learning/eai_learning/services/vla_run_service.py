from __future__ import annotations

import base64
import importlib
import json
import queue
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal

from eai_learning.config import VLAConfig
from eai_learning.services.pi0_common import (
    OpenCVCapture,
    action_dict_from_vector,
    connect_so101_follower,
    load_record_module,
    resize_rgb,
)
from eai_learning.services.robot_motor_service import enable_all_motors_for_policy, release_all_motors_for_reset
from eai_learning.services.vla_report_service import write_vla_report


@dataclass(frozen=True)
class VLAStats:
    trial_index: int
    total_trials: int
    mode: str
    successful_runs: int
    failed_runs: int
    skipped_runs: int
    dry_run: bool
    task: str
    last_latency_ms: float = 0.0
    average_latency_ms: float = 0.0

    @property
    def status_text(self) -> str:
        return (
            f"Trial: {self.trial_index + 1}/{self.total_trials}    "
            f"Mode: {self.mode.title()}    Success: {self.successful_runs}/{self.total_trials}    "
            f"Failed: {self.failed_runs}    Skipped: {self.skipped_runs}    "
            f"Last latency: {self.last_latency_ms:.0f} ms    Avg latency: {self.average_latency_ms:.0f} ms    "
            f"Dry run: {self.dry_run}    Task: {self.task}"
        )


class VLARunThread(QThread):
    log = Signal(str)
    error = Signal(str)
    status_changed = Signal(object)
    front_frame_ready = Signal(object)
    gripper_frame_ready = Signal(object)
    report_saved = Signal(str)
    finished_run = Signal(bool, str)

    def __init__(self, config: VLAConfig, parent=None) -> None:
        super().__init__(parent)
        self.config = config
        self._stop_event = threading.Event()
        self._commands: queue.Queue[tuple[str, str | None]] = queue.Queue()
        self._mode = "starting"
        self._trial_index = 0
        self._successful_runs = 0
        self._failed_runs = 0
        self._skipped_runs = 0
        self._episode_started_at = 0.0
        self._episode_elapsed_before_pause = 0.0
        self._last_latency_ms = 0.0
        self._latencies_ms: list[float] = []
        self._action_deltas: list[float] = []
        self._max_action_delta_observed = 0.0
        self._clamp_count = 0
        self._trials: list[dict[str, Any]] = []
        self._current_trial: dict[str, Any] | None = None
        self._previous_action = None

    def stop(self) -> None:
        self._stop_event.set()
        self._commands.put(("finish", None))

    def request_run(self) -> None:
        self._commands.put(("run", None))

    def request_next(self) -> None:
        self._commands.put(("next", None))

    def request_pause(self) -> None:
        self._commands.put(("pause", None))

    def record_trial_result(self, result: str) -> None:
        self._commands.put(("result", result))

    def request_save_report(self) -> None:
        self._commands.put(("save_report", None))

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
            self._server_url = f"http://{self.config.server_host}:{self.config.server_port}"
            self.log.emit(f"VLA remote policy server: {self._server_url}.")
            self.log.emit("The GPU server command selects the VLA model; the GUI sends the normalized request.")
            self._check_server_health()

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
                self.log.emit(f"VLA gripper camera enabled from source {self.config.gripper_camera_source}.")

            Path(self.config.output_dir).expanduser().mkdir(parents=True, exist_ok=True)
            self._mode = "idle"
            self.log.emit("VLA evaluation ready. Press Run to start a trial.")
            if self.config.dry_run:
                self.log.emit("Dry run is active; no robot actions will be sent.")
            else:
                self.log.emit("Dry run is OFF; remote actions will be safety-clamped on Ubuntu before robot send.")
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
                    self._enter_review("VLA trial duration reached.")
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
                    self.log.emit("VLA front RealSense camera stopped.")
                except Exception as exc:
                    self.error.emit(f"Front camera stop warning: {exc}")
            if gripper_started and gripper_camera is not None:
                try:
                    gripper_camera.__exit__(None, None, None)
                    self.log.emit("VLA gripper camera stopped.")
                except Exception as exc:
                    self.error.emit(f"Gripper camera stop warning: {exc}")
            if follower is not None:
                try:
                    release_all_motors_for_reset(follower, "follower", self.log.emit)
                    self._helpers.disconnect_device(follower)
                    self.log.emit("Follower disconnected.")
                except Exception as exc:
                    self.error.emit(f"Follower disconnect warning: {exc}")
            try:
                report_path = self._write_report()
                self.report_saved.emit(str(report_path))
            except Exception as exc:
                self.error.emit(f"VLA report save warning: {exc}")
            if self._mode != "error":
                self._mode = "finished"
                self._emit_status()
            self.log.emit(self.summary_text)
            self.finished_run.emit(success and self._mode != "error", message or self.summary_text)

    @property
    def summary_text(self) -> str:
        unfinished = max(
            0,
            self.config.num_trials - self._successful_runs - self._failed_runs - self._skipped_runs,
        )
        return (
            "VLA evaluation summary: "
            f"Total trials: {self.config.num_trials}; "
            f"Successful Runs: {self._successful_runs}; "
            f"Failed Runs: {self._failed_runs}; "
            f"Skipped Runs: {self._skipped_runs}; "
            f"Unfinished: {unfinished}; "
            f"Average latency: {self._average_latency_ms():.1f} ms."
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
            elif command == "result":
                self._handle_result(payload or "skip")
            elif command == "save_report":
                report_path = self._write_report()
                self.log.emit(f"VLA report saved: {report_path}")
                self.report_saved.emit(str(report_path))

    def _handle_run(self) -> None:
        if self._mode == "paused":
            self._mode = "running"
            self._episode_started_at = time.monotonic()
            self.log.emit("VLA trial resumed.")
            self._emit_status()
            return
        if self._mode == "review":
            self.log.emit("Mark Success, Fail, or Skip before starting the next trial.")
            return
        if self._mode == "running":
            self.log.emit("VLA trial is already running.")
            return
        if self._trial_index >= self.config.num_trials:
            self.log.emit("All requested VLA trials are complete.")
            self._stop_event.set()
            return
        self._send_reset()
        self._enable_follower_for_policy()
        self._start_trial_record()
        self._episode_started_at = time.monotonic()
        self._episode_elapsed_before_pause = 0.0
        self._previous_action = None
        self._mode = "running"
        self.log.emit(f"Starting VLA trial {self._trial_index + 1}/{self.config.num_trials}.")
        self._emit_status()

    def _handle_next(self) -> None:
        if self._mode in {"running", "paused"}:
            self._enter_review("VLA trial ended by Next.")
        elif self._mode == "review":
            self.log.emit("VLA trial is already waiting for a result mark.")
        else:
            self.log.emit("Next requested, but no VLA trial is running.")

    def _handle_pause(self) -> None:
        if self._mode == "running":
            self._episode_elapsed_before_pause += max(0.0, time.monotonic() - self._episode_started_at)
            self._mode = "paused"
            self.log.emit("VLA policy paused. No actions are being sent.")
            self._emit_status()
        elif self._mode == "paused":
            self._episode_started_at = time.monotonic()
            self._mode = "running"
            self.log.emit("VLA policy resumed.")
            self._emit_status()
        else:
            self.log.emit("Pause requested, but VLA policy is not running.")

    def _handle_result(self, result: str) -> None:
        if self._mode != "review":
            self.log.emit("Trial result received while not in review state; ignoring.")
            return
        result = result if result in {"success", "fail", "skip"} else "skip"
        if result == "success":
            self._successful_runs += 1
            self.log.emit(f"VLA trial {self._trial_index + 1} marked successful.")
        elif result == "fail":
            self._failed_runs += 1
            self.log.emit(f"VLA trial {self._trial_index + 1} marked failed.")
        else:
            self._skipped_runs += 1
            self.log.emit(f"VLA trial {self._trial_index + 1} skipped.")
        if self._current_trial is not None:
            self._current_trial["result"] = result
            self._current_trial["ended_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self._trial_index += 1
        self._emit_status()
        self._write_report()
        if self._trial_index >= self.config.num_trials:
            self.log.emit("All requested VLA trials have been reviewed.")
            self._stop_event.set()
        else:
            self._mode = "idle"
            self.log.emit(f"Ready for VLA trial {self._trial_index + 1}. Reset the arm, then press Run.")
            self._emit_status()

    def _enter_review(self, reason: str) -> None:
        if self._mode == "review":
            return
        self._mode = "review"
        self._episode_elapsed_before_pause = 0.0
        self.log.emit(reason)
        self.log.emit("VLA trial waiting for result mark. Follower motors are released for manual reset.")
        self._finalize_current_trial()
        self._release_follower_for_reset()
        self._emit_status()

    def _episode_elapsed(self) -> float:
        if self._mode == "running":
            return self._episode_elapsed_before_pause + max(0.0, time.monotonic() - self._episode_started_at)
        return self._episode_elapsed_before_pause

    def _policy_step(self, front_rgb, gripper_rgb) -> None:
        obs = self._record_module.get_follower_observation(self._follower)
        state = self._record_module.joint_vector_from_dict(obs).astype(self._np.float32)
        if self._current_trial is not None and not self._current_trial.get("image_path"):
            self._current_trial["image_path"] = self._save_trial_image(front_rgb)
        try:
            raw_pred = self._request_remote_action(front_rgb, state, reset=False)
        except Exception as exc:
            self._mode = "paused"
            self.error.emit(f"Remote VLA server error; policy paused and no action was sent: {exc}")
            self._emit_status()
            return
        pred = raw_pred.astype(self._np.float32)
        if self.config.max_action_delta > 0:
            clipped = self._np.clip(
                pred,
                state - float(self.config.max_action_delta),
                state + float(self.config.max_action_delta),
            ).astype(self._np.float32)
            if not self._np.allclose(clipped, pred):
                self._clamp_count += 1
                if self._current_trial is not None:
                    self._current_trial["clamp_count"] = int(self._current_trial.get("clamp_count", 0)) + 1
            pred = clipped
        if self._previous_action is None:
            delta = self._np.abs(pred - state)
        else:
            delta = self._np.abs(pred - self._previous_action)
        mean_delta = float(delta.mean()) if delta.size else 0.0
        max_delta = float(delta.max()) if delta.size else 0.0
        self._action_deltas.append(mean_delta)
        self._max_action_delta_observed = max(self._max_action_delta_observed, max_delta)
        if self._current_trial is not None:
            self._current_trial.setdefault("action_deltas", []).append(mean_delta)
            self._current_trial["max_action_delta"] = max(float(self._current_trial.get("max_action_delta", 0.0)), max_delta)
            self._current_trial["frames"] = int(self._current_trial.get("frames", 0)) + 1
        action_dict = action_dict_from_vector(pred, obs, self._record_module)
        if self.config.dry_run:
            frame_count = int(self._current_trial.get("frames", 0)) if self._current_trial is not None else 0
            if frame_count % max(int(self.config.control_fps), 1) == 0:
                self.log.emit(f"Dry run VLA action: {self._np.round(pred, 2).tolist()}")
        elif self._mode == "running":
            self._helpers.send_follower_action(self._follower, action_dict)
        self._previous_action = pred.copy()
        self._emit_status()

    def _check_server_health(self) -> None:
        url = f"{self._server_url}/health"
        with urllib.request.urlopen(url, timeout=self.config.timeout_s) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if payload.get("ready", True) is False:
            raise RuntimeError(f"VLA backend is reachable but not ready: {payload}")
        self.log.emit(f"Connected to VLA backend: {url} ({payload})")

    def _send_reset(self) -> None:
        try:
            self._post_json(
                f"{self._server_url}/predict",
                {
                    "image_jpeg_base64": "",
                    "state": [0.0] * 6,
                    "task": self.config.task,
                    "reset": True,
                },
            )
        except Exception as exc:
            self.log.emit(f"Remote VLA reset warning: {exc}")

    def _request_remote_action(self, rgb, state, reset: bool):
        payload = {
            "image_jpeg_base64": _encode_jpeg_base64(rgb),
            "state": [float(value) for value in state.tolist()],
            "task": self.config.task,
            "reset": bool(reset),
        }
        started = time.monotonic()
        response = self._post_json(f"{self._server_url}/predict", payload)
        self._last_latency_ms = float(response.get("latency_ms", (time.monotonic() - started) * 1000.0))
        self._latencies_ms.append(self._last_latency_ms)
        if self._current_trial is not None:
            self._current_trial.setdefault("latencies_ms", []).append(self._last_latency_ms)
        if response.get("error"):
            raise RuntimeError(str(response["error"]))
        action = response.get("action")
        if action is None:
            actions = response.get("actions")
            if isinstance(actions, list) and actions:
                action = actions[0]
        if action is None:
            raise RuntimeError("Remote VLA response did not contain action/actions.")
        arr = self._np.asarray(action, dtype=self._np.float32)
        if arr.ndim == 2:
            arr = arr[0]
        if arr.shape[0] != state.shape[0]:
            raise RuntimeError(f"Remote action has shape {arr.shape}, expected {state.shape}.")
        return arr

    def _post_json(self, url: str, payload: dict) -> dict:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_s) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code}: {body}") from exc

    def _start_trial_record(self) -> None:
        trial = {
            "trial_index": self._trial_index,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "result": "pending",
            "frames": 0,
            "latencies_ms": [],
            "action_deltas": [],
            "max_action_delta": 0.0,
            "clamp_count": 0,
            "image_path": "",
        }
        self._trials.append(trial)
        self._current_trial = trial

    def _finalize_current_trial(self) -> None:
        trial = self._current_trial
        if trial is None:
            return
        latencies = [float(value) for value in trial.get("latencies_ms", [])]
        deltas = [float(value) for value in trial.get("action_deltas", [])]
        trial["average_latency_ms"] = sum(latencies) / len(latencies) if latencies else 0.0
        trial["mean_action_delta"] = sum(deltas) / len(deltas) if deltas else 0.0
        trial["ended_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

    def _save_trial_image(self, rgb) -> str:
        output_dir = Path(self.config.output_dir).expanduser() / "images"
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"trial_{self._trial_index + 1:04d}_start.png"
        try:
            cv2 = importlib.import_module("cv2")
            cv2.imwrite(str(path), rgb[..., ::-1])
        except Exception:
            try:
                from PIL import Image

                Image.fromarray(rgb).save(path)
            except Exception as exc:
                self.log.emit(f"VLA image evidence save warning: {exc}")
                return ""
        return str(path)

    def _release_follower_for_reset(self) -> None:
        follower = getattr(self, "_follower", None)
        if follower is None:
            return
        release_all_motors_for_reset(follower, "follower", self.log.emit)

    def _enable_follower_for_policy(self) -> None:
        follower = getattr(self, "_follower", None)
        if follower is None:
            return
        enable_all_motors_for_policy(follower, "follower", self.log.emit)

    def _write_report(self) -> Path:
        if self._current_trial is not None:
            self._finalize_current_trial()
        return write_vla_report(
            self.config,
            self._trials,
            average_latency_ms=self._average_latency_ms(),
            mean_action_delta=(sum(self._action_deltas) / len(self._action_deltas)) if self._action_deltas else 0.0,
            max_action_delta_observed=self._max_action_delta_observed,
            clamp_count=self._clamp_count,
        )

    def _average_latency_ms(self) -> float:
        return sum(self._latencies_ms) / len(self._latencies_ms) if self._latencies_ms else 0.0

    def _validate(self) -> None:
        if not self.config.server_host:
            raise RuntimeError("Server host is required.")
        if self.config.server_port < 1 or self.config.server_port > 65535:
            raise RuntimeError("Server port must be between 1 and 65535.")
        if self.config.timeout_s <= 0:
            raise RuntimeError("Timeout seconds must be greater than 0.")
        if not self.config.follower_port:
            raise RuntimeError("Follower port is required.")
        if not self.config.follower_id:
            raise RuntimeError("Follower id is required.")
        if not self.config.front_camera_serial:
            raise RuntimeError("Front RealSense serial is required.")
        if not self.config.task:
            raise RuntimeError("Task instruction is required.")
        if self.config.num_trials <= 0:
            raise RuntimeError("Evaluation trials must be greater than 0.")
        if self.config.duration_s <= 0:
            raise RuntimeError("Episode duration must be greater than 0.")
        if self.config.control_fps <= 0:
            raise RuntimeError("Control FPS must be greater than 0.")
        if self.config.max_action_delta < 0:
            raise RuntimeError("Max action delta must be 0 or greater.")

    def _emit_status(self) -> None:
        self.status_changed.emit(
            VLAStats(
                trial_index=min(self._trial_index, max(self.config.num_trials - 1, 0)),
                total_trials=self.config.num_trials,
                mode=self._mode,
                successful_runs=self._successful_runs,
                failed_runs=self._failed_runs,
                skipped_runs=self._skipped_runs,
                dry_run=self.config.dry_run,
                task=self.config.task,
                last_latency_ms=self._last_latency_ms,
                average_latency_ms=self._average_latency_ms(),
            )
        )


def _encode_jpeg_base64(rgb) -> str:
    try:
        cv2 = importlib.import_module("cv2")
        bgr = rgb[..., ::-1]
        ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            raise RuntimeError("cv2.imencode returned false")
        return base64.b64encode(encoded.tobytes()).decode("ascii")
    except Exception:
        from io import BytesIO

        from PIL import Image

        buffer = BytesIO()
        Image.fromarray(rgb).save(buffer, format="JPEG", quality=90)
        return base64.b64encode(buffer.getvalue()).decode("ascii")
