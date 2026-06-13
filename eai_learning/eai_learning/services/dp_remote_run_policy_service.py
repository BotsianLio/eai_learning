from __future__ import annotations

import base64
import importlib
import json
import queue
import threading
import time
import urllib.error
import urllib.request

from PySide6.QtCore import QThread, Signal

from eai_learning.config import DPRemotePolicyConfig
from eai_learning.services.dp_run_policy_service import DPPolicyStats
from eai_learning.services.pi0_common import (
    action_dict_from_vector,
    connect_so101_follower,
    load_record_module,
    resize_rgb,
)
from eai_learning.services.robot_motor_service import enable_all_motors_for_policy, release_all_motors_for_reset


class DPRemoteRunPolicyThread(QThread):
    log = Signal(str)
    error = Signal(str)
    status_changed = Signal(object)
    front_frame_ready = Signal(object)
    gripper_frame_ready = Signal(object)
    review_requested = Signal(int)
    policy_finished = Signal(bool, str)

    def __init__(self, config: DPRemotePolicyConfig, parent=None) -> None:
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
        front_started = False
        success = False
        message = ""
        try:
            self._record_module = load_record_module()
            self._np = importlib.import_module("numpy")
            self._validate()
            self._server_url = f"http://{self.config.server_host}:{self.config.server_port}"
            self.log.emit(f"Remote DP policy server: {self._server_url}.")
            self.log.emit("The GPU server command selects the DP checkpoint/model.")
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

            self._mode = "idle"
            self.log.emit("Remote DP policy mode ready. Press Run to start episode 1.")
            if self.config.dry_run:
                self.log.emit("Dry run is active; no robot actions will be sent.")
            else:
                self.log.emit("Dry run is OFF; remote actions will be safety-clamped before robot send.")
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
                    self.front_frame_ready.emit(front_rgb)
                    if need_control:
                        self._policy_step(front_rgb)
                        next_control += control_period
                        if next_control < now - control_period:
                            next_control = now + control_period
                    next_preview += preview_period
                    if next_preview < now - preview_period:
                        next_preview = now + preview_period
                if self._mode == "running" and self._episode_elapsed() >= self.config.duration_s:
                    self._enter_review("Remote DP policy episode duration reached.")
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
                    self.log.emit("Remote DP front RealSense camera stopped.")
                except Exception as exc:
                    self.error.emit(f"Front camera stop warning: {exc}")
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
            "Remote DP policy run summary: "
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
            self.log.emit("Remote DP policy resumed.")
            self._emit_status()
            return
        if self._mode == "review":
            self.log.emit("Answer the DP episode review before starting the next episode.")
            return
        if self._mode == "running":
            self.log.emit("Remote DP policy episode is already running.")
            return
        if self._episode_index >= self.config.num_episodes:
            self.log.emit("All requested remote DP policy episodes are complete.")
            self._stop_event.set()
            return
        self._send_reset()
        self._step = 0
        self._enable_follower_for_policy()
        self._episode_started_at = time.monotonic()
        self._episode_elapsed_before_pause = 0.0
        self._mode = "running"
        self.log.emit(f"Starting remote DP policy episode {self._episode_index + 1}/{self.config.num_episodes}.")
        self._emit_status()

    def _handle_next(self) -> None:
        if self._mode in {"running", "paused"}:
            self._enter_review("Remote DP policy episode ended early by Next.")
        elif self._mode == "review":
            self.log.emit("DP episode is already waiting for review.")
        else:
            self.log.emit("Next requested, but no DP policy episode is running.")

    def _handle_pause(self) -> None:
        if self._mode == "running":
            self._episode_elapsed_before_pause += max(0.0, time.monotonic() - self._episode_started_at)
            self._mode = "paused"
            self.log.emit("Remote DP policy paused. No actions are being sent.")
            self._emit_status()
        elif self._mode == "paused":
            self._episode_started_at = time.monotonic()
            self._mode = "running"
            self.log.emit("Remote DP policy resumed.")
            self._emit_status()
        else:
            self.log.emit("Pause requested, but remote DP policy is not running.")

    def _handle_review(self, result: str) -> None:
        if self._mode != "review":
            self.log.emit("Received DP episode review while not in review state; ignoring.")
            return
        if result == "success":
            self._successful_runs += 1
            self.log.emit(f"Remote DP episode {self._episode_index + 1} marked successful.")
        elif result == "fail":
            self._failed_runs += 1
            self.log.emit(f"Remote DP episode {self._episode_index + 1} marked failed.")
        else:
            self._skipped_runs += 1
            self.log.emit(f"Remote DP episode {self._episode_index + 1} skipped.")
        self._episode_index += 1
        self._emit_status()
        if self._episode_index >= self.config.num_episodes:
            self.log.emit("All requested remote DP policy episodes have been reviewed.")
            self._stop_event.set()
        else:
            self._mode = "idle"
            self.log.emit(f"Ready for remote DP policy episode {self._episode_index + 1}. Press Run to start.")
            self._emit_status()

    def _enter_review(self, reason: str) -> None:
        if self._mode == "review":
            return
        self._mode = "review"
        self._episode_elapsed_before_pause = 0.0
        self.log.emit(reason)
        self.log.emit("Remote DP policy episode waiting for review. No actions are being sent.")
        self._release_follower_for_reset()
        self._emit_status()
        self.review_requested.emit(self._episode_index + 1)

    def _episode_elapsed(self) -> float:
        if self._mode == "running":
            return self._episode_elapsed_before_pause + max(0.0, time.monotonic() - self._episode_started_at)
        return self._episode_elapsed_before_pause

    def _policy_step(self, front_rgb) -> None:
        obs = self._record_module.get_follower_observation(self._follower)
        state = self._record_module.joint_vector_from_dict(obs).astype(self._np.float32)
        try:
            pred = self._request_remote_action(front_rgb, state).astype(self._np.float32)
        except Exception as exc:
            self._mode = "paused"
            self.error.emit(f"Remote DP server error; policy paused and no action was sent: {exc}")
            self._emit_status()
            return
        if self.config.max_action_delta > 0:
            pred = self._np.clip(
                pred,
                state - float(self.config.max_action_delta),
                state + float(self.config.max_action_delta),
            ).astype(self._np.float32)
        action_dict = action_dict_from_vector(pred, obs, self._record_module)
        if self.config.dry_run:
            if self._step % max(int(self.config.control_fps), 1) == 0:
                self.log.emit(f"Dry run remote DP action: {self._np.round(pred, 2).tolist()}")
        elif self._mode == "running":
            self._helpers.send_follower_action(self._follower, action_dict)
        self._step += 1
        self._emit_status()

    def _check_server_health(self) -> None:
        url = f"{self._server_url}/health"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=self.config.timeout_s) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if payload.get("ready", True) is False:
            raise RuntimeError(f"Remote DP backend is reachable but not ready: {payload}")
        self.log.emit(f"Connected to remote DP backend: {url} ({payload})")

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
            self.log.emit(f"Remote DP reset warning: {exc}")

    def _request_remote_action(self, rgb, state):
        payload = {
            "image_jpeg_base64": _encode_jpeg_base64(rgb),
            "state": [float(value) for value in state.tolist()],
            "task": self.config.task,
            "reset": False,
        }
        response = self._post_json(f"{self._server_url}/predict", payload)
        if response.get("error"):
            raise RuntimeError(str(response["error"]))
        action = response.get("action")
        if action is None:
            actions = response.get("actions")
            if isinstance(actions, list) and actions:
                action = actions[0]
        if action is None:
            raise RuntimeError("Remote DP response did not contain action/actions.")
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
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(request, timeout=self.config.timeout_s) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code}: {body}") from exc

    def _release_follower_for_reset(self) -> None:
        follower = getattr(self, "_follower", None)
        if follower is None:
            return
        self.log.emit("Remote DP episode ended: releasing follower motors so you can reset the arm by hand.")
        release_all_motors_for_reset(follower, "follower", self.log.emit)

    def _enable_follower_for_policy(self) -> None:
        follower = getattr(self, "_follower", None)
        if follower is None:
            return
        self.log.emit("Preparing follower for remote DP policy control after manual reset.")
        enable_all_motors_for_policy(follower, "follower", self.log.emit)

    def _validate(self) -> None:
        if not self.config.server_host:
            raise RuntimeError("Server host is required.")
        if self.config.server_port < 1 or self.config.server_port > 65535:
            raise RuntimeError("Server port must be between 1 and 65535.")
        if self.config.timeout_s <= 0:
            raise RuntimeError("HTTP timeout seconds must be greater than 0.")
        if not self.config.follower_port:
            raise RuntimeError("Follower port is required.")
        if not self.config.follower_id:
            raise RuntimeError("Follower id is required.")
        if not self.config.front_camera_serial:
            raise RuntimeError("Front RealSense serial is required.")
        if not self.config.task:
            raise RuntimeError("Task instruction is required.")
        if self.config.control_fps <= 0:
            raise RuntimeError("Control FPS must be greater than 0.")
        if self.config.duration_s <= 0:
            raise RuntimeError("Episode duration must be greater than 0.")
        if self.config.num_episodes <= 0:
            raise RuntimeError("Evaluation episodes must be greater than 0.")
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
