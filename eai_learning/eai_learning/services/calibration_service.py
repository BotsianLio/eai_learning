from __future__ import annotations

import importlib
import json
import queue
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal

from eai_learning.config import CalibrationConfig, CameraConfig, WORKSPACE_ROOT
from eai_learning.services.teleop_service import _load_record_helpers


MOTOR_ORDER = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


@dataclass(frozen=True)
class CalibrationStats:
    frame_count: int
    last_image: str = "-"
    last_rmse_px: float | None = None
    detection_failed: bool = False

    @property
    def status_text(self) -> str:
        if self.detection_failed:
            rmse = "detection failed"
        elif self.last_rmse_px is None:
            rmse = "-"
        else:
            rmse = f"{self.last_rmse_px:.2f} px"
        return f"Frames: {self.frame_count}    Last RMSE: {rmse}    Last image: {self.last_image}"


class CalibrationThread(QThread):
    log = Signal(str)
    error = Signal(str)
    state_changed = Signal(str)
    stats_changed = Signal(object)
    stopped = Signal()

    def __init__(self, config: CalibrationConfig, camera_config: CameraConfig, parent=None) -> None:
        super().__init__(parent)
        self.config = config
        self.camera_config = camera_config
        self._stop_event = threading.Event()
        self._commands: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()

    def stop(self) -> None:
        self._stop_event.set()
        self._commands.put(("stop", {}))

    def request_freeze(self) -> None:
        self._commands.put(("freeze", {}))

    def request_release(self) -> None:
        self._commands.put(("release", {}))

    def request_capture(self, rgb, depth, intrinsics: dict | None) -> None:
        self._commands.put(("capture", {"rgb": rgb, "depth": depth, "intrinsics": intrinsics}))

    def request_delete_last(self) -> None:
        self._commands.put(("delete_last", {}))

    def run(self) -> None:
        follower = None
        leader = None
        self._gripper_hold_active = False
        self._last_gripper_hold = 0.0
        self._leader_gripper_hold_position = None
        self._follower_gripper_hold_position = None
        self._follower_gripper_action_key = "gripper"
        self._teleop_paused = False
        self._filter_log_emitted = False
        self._teleop_step_count = 0
        self._last_teleop_status = 0.0
        self._helpers = _load_record_helpers()
        self._fk_solver = None

        try:
            self.state_changed.emit("starting")
            cfg = self.config
            self._output_dir = _resolve_workspace_path(cfg.output_dir)
            self._output_dir.mkdir(parents=True, exist_ok=True)
            self._images_dir.mkdir(parents=True, exist_ok=True)
            if cfg.save_depth:
                self._depth_dir.mkdir(parents=True, exist_ok=True)
            self._intrinsics_dir.mkdir(parents=True, exist_ok=True)
            self._vis_dir.mkdir(parents=True, exist_ok=True)

            self.log.emit(f"Calibration helper source: {self._helpers.source}")
            self.log.emit(f"Writing calibration samples to {self._output_dir}.")

            SO101Follower, SO101FollowerConfig = self._helpers.import_so101_follower()
            SO101Leader, SO101LeaderConfig = self._helpers.import_so101_leader()

            self.log.emit(f"Connecting follower {cfg.follower_id} on {cfg.follower_port}.")
            follower = self._helpers.connect_device(
                SO101Follower,
                SO101FollowerConfig(port=cfg.follower_port, id=cfg.follower_id),
                cfg.robot_calibrate,
            )
            self.log.emit(f"Connecting leader {cfg.leader_id} on {cfg.leader_port}.")
            leader = self._helpers.connect_device(
                SO101Leader,
                SO101LeaderConfig(port=cfg.leader_port, id=cfg.leader_id),
                cfg.robot_calibrate,
            )

            self._follower = follower
            self._leader = leader
            self._fk_solver = _build_fk_solver(cfg, self.log.emit)

            leader_action = self._helpers.get_leader_action(leader)
            follower_obs = _get_device_observation(follower)
            self._leader_gripper_hold_position = _gripper_value(leader_action)
            self._follower_gripper_hold_position = _gripper_value(follower_obs)
            self._follower_gripper_action_key = _preferred_gripper_key(leader_action, follower_obs)
            if self._leader_gripper_hold_position is None or self._follower_gripper_hold_position is None:
                raise RuntimeError(
                    "Could not read both leader and follower gripper positions. "
                    "Calibration will not start without known gripper hold positions."
                )
            self.log.emit(
                "Stored gripper hold positions: "
                f"leader={self._leader_gripper_hold_position:.4f}, "
                f"follower={self._follower_gripper_hold_position:.4f}."
            )
            self._activate_gripper_hold()
            self._emit_stats()
            self.state_changed.emit("running")
            self.log.emit("Calibration released: arm teleop active, grippers held.")
            self.log.emit("Calibration mode is ready. Move the leader arm to teleoperate the follower; Capture saves a sample.")

            period = 1.0 / 50.0
            next_tick = time.monotonic()
            while not self._stop_event.is_set():
                should_stop = False
                while True:
                    try:
                        command, payload = self._commands.get_nowait()
                    except queue.Empty:
                        break
                    if command == "stop":
                        should_stop = True
                        break
                    self._process_command(command, payload)
                if should_stop:
                    break

                now = time.monotonic()
                if now >= next_tick:
                    if self._teleop_paused:
                        self._maintain_gripper_hold(force=True)
                    else:
                        self._calibration_teleop_step()
                    next_tick += period
                    if next_tick < now - period:
                        next_tick = now + period

                self._maintain_gripper_hold()
                sleep_s = max(0.001, min(0.01, next_tick - time.monotonic()))
                time.sleep(sleep_s)
        except Exception as exc:
            self.error.emit(str(exc))
            self.state_changed.emit("error")
        finally:
            self.log.emit("Stopping calibration mode and disconnecting devices.")
            if leader is not None:
                self._helpers.disconnect_device(leader)
                self.log.emit("Leader disconnected.")
            if follower is not None:
                self._helpers.disconnect_device(follower)
                self.log.emit("Follower disconnected.")
            self.state_changed.emit("stopped")
            self.stopped.emit()

    @property
    def _images_dir(self) -> Path:
        return self._output_dir / "images"

    @property
    def _depth_dir(self) -> Path:
        return self._output_dir / "depth"

    @property
    def _intrinsics_dir(self) -> Path:
        return self._output_dir / "intrinsics"

    @property
    def _captures_path(self) -> Path:
        return self._output_dir / "captures.json"

    @property
    def _metadata_path(self) -> Path:
        return self._output_dir / "metadata.json"

    @property
    def _target2cam_path(self) -> Path:
        return self._output_dir / "target2cam_result.json"

    @property
    def _vis_dir(self) -> Path:
        return self._output_dir / "vis"

    def _process_command(self, command: str, payload: dict[str, Any]) -> None:
        try:
            if command == "freeze":
                self._freeze_all()
            elif command == "release":
                self._release_arms_keep_grippers()
            elif command == "capture":
                self._capture(payload["rgb"], payload["depth"], payload.get("intrinsics"))
            elif command == "delete_last":
                self._delete_last()
        except Exception as exc:
            self.error.emit(f"{command} failed: {exc}")

    def _activate_gripper_hold(self) -> None:
        leader_ok = _enable_gripper_torque(self._leader, "leader", self.log.emit)
        follower_ok = _enable_gripper_torque(self._follower, "follower", self.log.emit)
        self._gripper_hold_active = True
        if leader_ok and follower_ok:
            self.log.emit("Gripper hold: per-motor gripper torque appears available; fallback hold loop remains as a safety net.")
        else:
            self.log.emit("Gripper hold: per-motor torque was not fully available; using fallback hold loop.")
        leader_cmd = True
        follower_cmd = True
        if self._leader_gripper_hold_position is not None:
            leader_cmd = _command_gripper_position(
                self._leader,
                self._leader_gripper_hold_position,
                "leader",
                self.log.emit,
                quiet=False,
            )
        if self._follower_gripper_hold_position is not None:
            follower_cmd = _command_gripper_position(
                self._follower,
                self._follower_gripper_hold_position,
                "follower",
                self.log.emit,
                quiet=False,
                send_follower_action=self._helpers.send_follower_action,
            )
        if leader_cmd and follower_cmd:
            self.log.emit("Gripper fallback hold command path is available.")
        self._last_gripper_hold = 0.0

    def _maintain_gripper_hold(self, force: bool = False) -> None:
        if not self._gripper_hold_active:
            return
        now = time.monotonic()
        if not force and now - self._last_gripper_hold < 0.05:
            return
        self._last_gripper_hold = now
        if self._leader_gripper_hold_position is not None:
            _command_gripper_position(self._leader, self._leader_gripper_hold_position, "leader", self.log.emit, quiet=True)
        if self._follower_gripper_hold_position is not None:
            _command_gripper_position(
                self._follower,
                self._follower_gripper_hold_position,
                "follower",
                self.log.emit,
                quiet=True,
                send_follower_action=self._helpers.send_follower_action,
            )

    def _freeze_all(self) -> None:
        self.log.emit("Freeze requested: enabling torque on available leader and follower motors.")
        self._teleop_paused = True
        for device, label in ((self._leader, "leader"), (self._follower, "follower")):
            motors = _available_motors(device)
            ok = _set_torque(device, True, label, motors, require_per_motor=False, log=self.log.emit)
            if ok:
                self.log.emit(f"{label}: freeze command accepted for available motors.")
            else:
                self.log.emit(f"{label}: torque freeze was not supported by detected bus APIs.")
        self._activate_gripper_hold()
        self.log.emit("Calibration freeze active: all available motors held.")

    def _release_arms_keep_grippers(self) -> None:
        self.log.emit("Release requested: releasing arm joints while keeping grippers held.")
        leader_motors = _available_motors(self._leader)
        leader_arm_motors = [name for name in leader_motors if "gripper" not in name.lower()]
        leader_gripper_motors = [name for name in leader_motors if "gripper" in name.lower()] or ["gripper"]
        released = _set_torque(self._leader, False, "leader", leader_arm_motors, require_per_motor=True, log=self.log.emit)
        held = _set_torque(self._leader, True, "leader", leader_gripper_motors, require_per_motor=True, log=self.log.emit)
        if released and held:
            self.log.emit("leader: arm torque disabled for repositioning and gripper torque kept enabled.")
        else:
            global_released = _set_torque(self._leader, False, "leader", [], require_per_motor=False, log=self.log.emit)
            self.log.emit(
                "leader: per-motor release is unavailable or partial; "
                f"global release attempted={global_released}. "
                "arm teleop will resume through the command loop and gripper fallback hold remains active."
            )

        follower_motors = _available_motors(self._follower)
        follower_gripper_motors = [name for name in follower_motors if "gripper" in name.lower()] or ["gripper"]
        follower_held = _set_torque(self._follower, True, "follower", follower_gripper_motors, require_per_motor=True, log=self.log.emit)
        if follower_held:
            self.log.emit("follower: gripper torque kept enabled; arm commands are resumed for teleop.")
        else:
            self.log.emit("follower: gripper per-motor torque unavailable; fallback hold loop remains active while arm teleop resumes.")
        self._gripper_hold_active = True
        self._maintain_gripper_hold(force=True)
        self._teleop_paused = False
        self.log.emit("Calibration released: arm teleop active, grippers held.")

    def _calibration_teleop_step(self) -> None:
        leader_action = self._helpers.get_leader_action(self._leader)
        action = _filter_calibration_action(
            leader_action,
            self._follower_gripper_hold_position,
            self._follower_gripper_action_key,
        )
        if not self._filter_log_emitted:
            self.log.emit(
                "Calibration teleop filtering active: leader arm commands are forwarded, "
                f"leader gripper commands are ignored, follower {self._follower_gripper_action_key} "
                "is held at the stored start position."
            )
            self._filter_log_emitted = True
        self._helpers.send_follower_action(self._follower, action)
        self._teleop_step_count += 1
        now = time.monotonic()
        if now - self._last_teleop_status >= 2.0:
            self.log.emit(f"Calibration arm teleop active: {self._teleop_step_count} control steps sent.")
            self._last_teleop_status = now

    def _capture(self, rgb, depth, intrinsics: dict | None) -> None:
        if rgb is None:
            raise RuntimeError("No live RGB frame is available yet.")
        if intrinsics is None or not intrinsics.get("color"):
            raise RuntimeError("No RealSense intrinsics are available yet.")

        self._write_static_files(intrinsics)
        obs = _get_device_observation(self._follower)
        joints = _joints_from_dict(obs)
        matrix = self._fk_solver.compute(joints)
        joint_state = [float(joints.get(name, 0.0)) for name in MOTOR_ORDER]

        stem = f"{_next_index(self._images_dir):04d}"
        image_rel = f"images/{stem}.png"
        image_path = self._output_dir / image_rel
        _save_rgb_png(image_path, rgb)

        row: dict[str, Any] = {
            "image": image_rel,
            "timestamp": datetime.now().isoformat(),
            "matrix4x4": matrix.tolist(),
            "joint_state": joint_state,
            "gripper_q": float(self._follower_gripper_hold_position),
            "pose_source": "lerobot_so101_gui",
            "robot_port": self.config.follower_port,
            "robot_id": self.config.follower_id,
            "joint_units": "degrees",
            "joint_names": MOTOR_ORDER,
        }
        if self.config.save_depth and depth is not None:
            depth_rel = f"depth/{stem}.png"
            _save_depth_png(self._output_dir / depth_rel, depth)
            row["depth"] = depth_rel
            row["depth_units"] = "uint16_raw_realsense_z16_aligned_to_color"

        _append_capture(self._captures_path, row)
        self.log.emit(f"Saved calibration sample {stem}: {image_rel}.")
        detection_summary = self._run_marker_detection(latest_image=f"{stem}.png")
        self._log_detection_summary(detection_summary, latest_image=f"{stem}.png")
        self._emit_stats(detection_summary, log_status=True)

    def _delete_last(self) -> None:
        rows = _read_captures(self._captures_path)
        if not rows:
            self.log.emit("Delete Last requested, but there are no captured samples yet.")
            self._emit_stats()
            return

        last = rows.pop()
        image_name = Path(last.get("image", "")).name
        for rel_key in ("image", "depth"):
            rel = last.get(rel_key)
            if rel:
                path = self._output_dir / rel
                try:
                    path.unlink()
                    self.log.emit(f"Deleted {path}.")
                except FileNotFoundError:
                    pass
        if image_name:
            try:
                (self._vis_dir / f"{Path(image_name).stem}_vis.png").unlink()
            except FileNotFoundError:
                pass

        _write_captures(self._captures_path, rows)
        if rows:
            detection_summary = self._run_marker_detection(latest_image=Path(rows[-1]["image"]).name)
            self._emit_stats(detection_summary, log_status=True)
        else:
            _write_empty_detection_payload(self._target2cam_path, self.config, self._images_dir)
            self._emit_stats(CalibrationStats(frame_count=0), log_status=True)
        self.log.emit(f"Deleted latest calibration sample. Capture count is now {len(rows)}.")

    def _write_static_files(self, intrinsics: dict) -> None:
        color_path = self._intrinsics_dir / "realsense_color.json"
        depth_path = self._intrinsics_dir / "realsense_depth.json"
        if not color_path.exists():
            _write_json(color_path, intrinsics["color"])
            self.log.emit(f"Saved color intrinsics to {color_path}.")
        if self.config.save_depth and intrinsics.get("depth") and not depth_path.exists():
            _write_json(depth_path, intrinsics["depth"])
        if not self._metadata_path.exists():
            _write_json(
                self._metadata_path,
                {
                    "camera": "Intel RealSense D455",
                    "serial": self.camera_config.serial,
                    "fps": self.camera_config.fps,
                    "width": self.camera_config.width,
                    "height": self.camera_config.height,
                    "color_format": self.camera_config.color_format,
                    "save_depth": bool(self.config.save_depth),
                    "align_depth_to_color": True,
                    "pose_source": "lerobot_so101_gui",
                    "fk_source": "urdf",
                    "urdf_path": str(self.config.urdf_path),
                    "ee_frame": self.config.ee_frame,
                    "marker_type": self.config.marker_type,
                    "dictionary": self.config.dictionary,
                    "marker_size_m": self.config.marker_size_m,
                    "created_at": datetime.now().isoformat(),
                    "captures_format": "jsonlines",
                    "matrix4x4_convention": "base_T_gripper, transforms gripper-frame points into robot-base frame",
                },
            )

    def _run_marker_detection(self, latest_image: str) -> CalibrationStats:
        image_paths = sorted(
            p for p in self._images_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        if not image_paths:
            _write_empty_detection_payload(self._target2cam_path, self.config, self._images_dir)
            return CalibrationStats(frame_count=0)

        marker = _load_world2cam_marker()
        camera_matrix, dist_coeffs = marker.load_intrinsics(
            self._intrinsics_dir / "realsense_color.json",
            "D455_640x480",
        )
        detections = []
        for path in image_paths:
            try:
                det, vis = marker.detect_pose(
                    path,
                    camera_matrix,
                    dist_coeffs,
                    self.config.marker_size_m,
                    self.config.dictionary,
                    annotate=True,
                )
            except Exception as exc:
                self.log.emit(f"[WARN] Marker detection failed for {path.name}: {exc}")
                continue
            detections.append(det)
            if vis is not None:
                _save_bgr_png(self._vis_dir / f"{path.stem}_vis.png", vis)

        if detections:
            marker.save_results(
                detections,
                self._target2cam_path,
                {
                    "image_dir": str(self._images_dir),
                    "marker_size_m": self.config.marker_size_m,
                    "dictionary_request": self.config.dictionary,
                    "dictionaries_detected": sorted(set(d.dictionary for d in detections)),
                    "camera_matrix": camera_matrix.tolist(),
                    "dist_coeffs": dist_coeffs.tolist(),
                },
            )
        else:
            _write_empty_detection_payload(self._target2cam_path, self.config, self._images_dir)

        return _stats_from_detection_file(
            self._target2cam_path,
            latest_image=latest_image,
            frame_count=len(_read_captures(self._captures_path)),
        )

    def _log_detection_summary(self, stats: CalibrationStats, latest_image: str) -> None:
        payload = _read_json(self._target2cam_path)
        detections = payload.get("detections", []) if isinstance(payload, dict) else []
        latest = next((item for item in detections if Path(str(item.get("image", ""))).name == latest_image), None)
        vis_path = self._vis_dir / f"{Path(latest_image).stem}_vis.png"
        if latest is None:
            self.log.emit(
                f"[WARN] Detection summary: frames={stats.frame_count}, latest={latest_image}, "
                "marker_id=None, reproj_rmse_px=None, tvec_m=None, "
                f"vis_saved={vis_path.exists()}. Keep the capture if useful, "
                "or use Delete Last and retake."
            )
            return
        self.log.emit(
            "Detection summary: "
            f"frames={stats.frame_count}, latest={latest_image}, "
            f"marker_id={latest.get('marker_id')}, "
            f"reproj_rmse_px={float(latest.get('reproj_rmse_px', 0.0)):.3f}, "
            f"tvec_m={latest.get('tvec_m')}, "
            f"vis_saved={vis_path.exists()}."
        )

    def _emit_stats(self, stats: CalibrationStats | None = None, log_status: bool = False) -> None:
        if stats is None:
            stats = _stats_from_detection_file(
                self._target2cam_path,
                latest_image="-",
                frame_count=len(_read_captures(self._captures_path)),
            )
        self.stats_changed.emit(stats)
        if log_status:
            self.log.emit(stats.status_text)


def _resolve_workspace_path(path: Path) -> Path:
    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    return WORKSPACE_ROOT / path


def _build_fk_solver(config: CalibrationConfig, log):
    workspace_text = str(WORKSPACE_ROOT)
    if workspace_text not in sys.path:
        sys.path.insert(0, workspace_text)
    urdf_path = _resolve_workspace_path(config.urdf_path)
    try:
        module = importlib.import_module("collect_eye_to_hand_data")
        log("Using PinocchioFKSolver from collect_eye_to_hand_data.py.")
        return module.PinocchioFKSolver(str(urdf_path), config.ee_frame)
    except Exception as exc:
        log(f"Could not import collect_eye_to_hand_data.PinocchioFKSolver; using local equivalent. Details: {exc}")
        return _LocalPinocchioFKSolver(str(urdf_path), config.ee_frame)


class _LocalPinocchioFKSolver:
    def __init__(self, urdf_path: str, ee_frame: str) -> None:
        try:
            import numpy as np  # type: ignore
            import pinocchio as pin  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "pinocchio is required for calibration FK. Install it in the same "
                "environment as LeRobot, or fix collect_eye_to_hand_data.py import."
            ) from exc

        self.np = np
        self.pin = pin
        self.model = pin.buildModelFromUrdf(str(urdf_path))
        self.data = self.model.createData()
        self.ee_frame = ee_frame
        self.ee_frame_id = self.model.getFrameId(ee_frame)
        if self.ee_frame_id >= len(self.model.frames):
            names = [f.name for f in self.model.frames]
            raise ValueError(f"End-effector frame '{ee_frame}' not found. Available frames: {names}")

    def compute(self, joints_deg: dict[str, float]):
        np = self.np
        pin = self.pin
        q = pin.neutral(self.model)
        for name, deg in joints_deg.items():
            if not self.model.existJointName(name):
                continue
            jid = self.model.getJointId(name)
            idx = self.model.idx_qs[jid]
            q[idx] = np.deg2rad(float(deg))
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        placement = self.data.oMf[self.ee_frame_id]
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.asarray(placement.rotation)
        T[:3, 3] = np.asarray(placement.translation).reshape(3)
        return T


def _load_world2cam_marker():
    workspace_text = str(WORKSPACE_ROOT)
    if workspace_text not in sys.path:
        sys.path.insert(0, workspace_text)
    return importlib.import_module("world2cam_marker")


def _get_device_observation(device) -> dict[str, Any]:
    for name in ("get_observation", "read"):
        if hasattr(device, name):
            obs = getattr(device, name)()
            if isinstance(obs, dict):
                return obs
            raise RuntimeError(f"Device {name} returned {type(obs)}, expected dict")
    raise RuntimeError("Could not find device observation method: tried get_observation/read")


def _joints_from_dict(data: dict[str, Any]) -> dict[str, float]:
    joints = {}
    for name in MOTOR_ORDER:
        key = f"{name}.pos"
        if key in data:
            joints[name] = float(data[key])
        elif name in data:
            joints[name] = float(data[name])
    missing = [name for name in MOTOR_ORDER if name not in joints]
    if missing:
        raise RuntimeError(f"Missing joints {missing}. Available keys: {list(data.keys())}")
    return joints


def _gripper_value(data: dict[str, Any]) -> float | None:
    for key in ("gripper.pos", "gripper"):
        if key in data:
            try:
                return float(data[key])
            except Exception:
                pass
    for key, value in data.items():
        if "gripper" in str(key).lower():
            try:
                return float(value)
            except Exception:
                continue
    return None


def _preferred_gripper_key(leader_action: dict[str, Any], follower_obs: dict[str, Any]) -> str:
    for data in (leader_action, follower_obs):
        if "gripper.pos" in data:
            return "gripper.pos"
        if "gripper" in data:
            return "gripper"
    for data in (leader_action, follower_obs):
        for key in data:
            text = str(key)
            if "gripper" in text.lower():
                return text
    return "gripper"


def _filter_calibration_action(
    leader_action: dict[str, Any],
    follower_gripper_hold_position: float | None,
    follower_gripper_key: str,
) -> dict[str, Any]:
    if follower_gripper_hold_position is None:
        raise RuntimeError("Follower gripper hold position is not available")

    action: dict[str, Any] = {}
    saw_gripper_key = False
    for key, value in leader_action.items():
        if "gripper" in str(key).lower():
            action[key] = follower_gripper_hold_position
            saw_gripper_key = True
        else:
            action[key] = value

    if not saw_gripper_key:
        action[follower_gripper_key] = follower_gripper_hold_position
    elif follower_gripper_key not in action:
        action[follower_gripper_key] = follower_gripper_hold_position
    return action


def _available_motors(device) -> list[str]:
    bus = getattr(device, "bus", None)
    values: list[str] = []
    for source in (bus, getattr(device, "config", None), device):
        for attr in ("motors", "motor_names", "joint_names"):
            obj = getattr(source, attr, None)
            if isinstance(obj, dict):
                values.extend(str(key) for key in obj.keys())
            elif isinstance(obj, (list, tuple)):
                values.extend(str(item) for item in obj)
    values.extend(MOTOR_ORDER)
    seen = set()
    out = []
    for value in values:
        if value and value not in seen:
            out.append(value)
            seen.add(value)
    return out


def _enable_gripper_torque(device, label: str, log) -> bool:
    return _set_torque(device, True, label, ["gripper"], require_per_motor=True, log=log)


def _set_torque(device, enable: bool, label: str, motors: list[str], require_per_motor: bool, log) -> bool:
    bus = getattr(device, "bus", None)
    if bus is None:
        log(f"{label}: no motor bus found for torque control.")
        return False

    action = "enable_torque" if enable else "disable_torque"
    value = 1 if enable else 0
    per_motor_success = False
    for motor in motors:
        if _try_torque_method(bus, action, motor) or _try_bus_write_torque(bus, value, motor):
            per_motor_success = True

    if per_motor_success:
        return True
    if require_per_motor:
        return False

    if _try_torque_method(bus, action, None) or _try_bus_write_torque(bus, value, None):
        return True
    return False


def _try_torque_method(bus, method_name: str, motor: str | None) -> bool:
    method = getattr(bus, method_name, None)
    if method is None:
        return False
    attempts = [()] if motor is None else [(motor,), ([motor],)]
    for args in attempts:
        try:
            method(*args)
            return True
        except TypeError:
            continue
        except Exception:
            continue
    return False


def _try_bus_write_torque(bus, value: int, motor: str | None) -> bool:
    write = getattr(bus, "write", None)
    if write is None:
        return False
    attempts = [("Torque_Enable", value)] if motor is None else [
        ("Torque_Enable", value, motor),
        ("Torque_Enable", {motor: value}),
        ("Torque_Enable", value, [motor]),
    ]
    for args in attempts:
        try:
            write(*args)
            return True
        except TypeError:
            continue
        except Exception:
            continue
    return False


def _command_gripper_position(
    device,
    position: float,
    label: str,
    log,
    quiet: bool,
    send_follower_action=None,
) -> bool:
    bus = getattr(device, "bus", None)
    if bus is not None and hasattr(bus, "write"):
        attempts = [
            ("Goal_Position", position, "gripper"),
            ("Goal_Position", {"gripper": position}),
            ("Goal_Position", {"gripper.pos": position}),
        ]
        for args in attempts:
            try:
                bus.write(*args)
                return True
            except TypeError:
                continue
            except Exception:
                continue
    if send_follower_action is not None:
        for action in ({"gripper.pos": position}, {"gripper": position}):
            try:
                send_follower_action(device, action)
                return True
            except Exception:
                continue
    if not quiet:
        log(f"{label}: could not command gripper hold position with available APIs.")
    return False


def _save_rgb_png(path: Path, rgb) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        module = importlib.import_module("collect_eye_to_hand_data")
        module.save_rgb_png(path, rgb)
        return
    except Exception:
        pass
    try:
        import cv2  # type: ignore

        cv2.imwrite(str(path), rgb[..., ::-1])
        return
    except Exception:
        pass
    from PIL import Image  # type: ignore

    Image.fromarray(rgb.astype("uint8"), mode="RGB").save(path)


def _save_depth_png(path: Path, depth) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        module = importlib.import_module("collect_eye_to_hand_data")
        module.save_depth_png(path, depth)
        return
    except Exception:
        pass
    try:
        import cv2  # type: ignore

        cv2.imwrite(str(path), depth.astype("uint16"))
        return
    except Exception:
        pass
    from PIL import Image  # type: ignore

    Image.fromarray(depth.astype("uint16"), mode="I;16").save(path)


def _save_bgr_png(path: Path, image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import cv2  # type: ignore

        cv2.imwrite(str(path), image)
        return
    except Exception:
        pass
    from PIL import Image  # type: ignore

    Image.fromarray(image[..., ::-1].astype("uint8"), mode="RGB").save(path)


def _next_index(images_dir: Path) -> int:
    existing = sorted(images_dir.glob("*.png"))
    nums = []
    for path in existing:
        try:
            nums.append(int(path.stem))
        except ValueError:
            continue
    return max(nums) + 1 if nums else 0


def _append_capture(captures_path: Path, row: dict[str, Any]) -> None:
    captures_path.parent.mkdir(parents=True, exist_ok=True)
    with captures_path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_captures(captures_path: Path) -> list[dict[str, Any]]:
    try:
        with captures_path.open("r", encoding="utf-8") as fp:
            return [json.loads(line) for line in fp if line.strip()]
    except FileNotFoundError:
        return []


def _write_captures(captures_path: Path, rows: list[dict[str, Any]]) -> None:
    captures_path.parent.mkdir(parents=True, exist_ok=True)
    with captures_path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=2)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as fp:
            data = json.load(fp)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_empty_detection_payload(output_path: Path, config: CalibrationConfig, image_dir: Path) -> None:
    _write_json(
        output_path,
        {
            "image_dir": str(image_dir),
            "marker_size_m": config.marker_size_m,
            "dictionary_request": config.dictionary,
            "dictionaries_detected": [],
            "detections": [],
            "aggregate": None,
        },
    )


def _stats_from_detection_file(output_path: Path, latest_image: str, frame_count: int) -> CalibrationStats:
    data = _read_json(output_path)
    detections = data.get("detections", []) if isinstance(data, dict) else []
    latest = None
    if latest_image != "-":
        latest = next((item for item in detections if Path(str(item.get("image", ""))).name == latest_image), None)
        if latest is None:
            return CalibrationStats(
                frame_count=frame_count,
                last_image=latest_image,
                last_rmse_px=None,
                detection_failed=frame_count > 0,
            )
    if latest is None and detections:
        latest = detections[-1]
    if latest is None:
        return CalibrationStats(frame_count=frame_count, last_image=latest_image if latest_image != "-" else "-", last_rmse_px=None)
    return CalibrationStats(
        frame_count=frame_count,
        last_image=Path(str(latest.get("image", latest_image))).name,
        last_rmse_px=float(latest.get("reproj_rmse_px", 0.0)),
    )
