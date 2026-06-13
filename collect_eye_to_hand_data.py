#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Collect eye-to-hand calibration samples for a fixed RealSense D455.

Each sample contains:
- one D455 color image for target/board pose detection;
- optional aligned depth image for later debugging/RGBD checks;
- one follower robot pose, expected as base_T_gripper;
- optional joint state.

The output intentionally matches the existing project layout:

    data_my_eye_to_hand/
      images/0000.png
      depth/0000.png                  # optional
      intrinsics/realsense_color.json
      intrinsics/realsense_depth.json # optional
      captures.json                   # JSON-lines, one sample per line

The script is camera-ready, but robot-pose acquisition is pluggable because
SO101 setups expose state differently depending on the LeRobot/teleop code.
For now you can use:

- --pose-source manual: paste a 4x4 base_T_gripper matrix per capture.
- --pose-source command: run a command that prints JSON with matrix4x4.
- --pose-source identity: camera-only smoke test; not valid for calibration.
"""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

try:
    import numpy as np
except Exception:  # Keep --help usable before the camera environment is active.
    np = None  # type: ignore


DEFAULT_SERIAL = "117222252444"


def _load_optional_cv2():
    try:
        import cv2  # type: ignore

        return cv2
    except Exception:
        return None


def cv2_gui_available(cv2) -> bool:
    try:
        probe = np.zeros((8, 8, 3), dtype=np.uint8)
        cv2.namedWindow("__codex_probe__", cv2.WINDOW_NORMAL)
        cv2.imshow("__codex_probe__", probe)
        cv2.waitKey(1)
        cv2.destroyWindow("__codex_probe__")
        return True
    except Exception:
        try:
            cv2.destroyWindow("__codex_probe__")
        except Exception:
            pass
        return False


def save_rgb_png(path: Path, rgb: np.ndarray) -> None:
    """Save an RGB uint8 image as PNG, preferring OpenCV when available."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2 = _load_optional_cv2()
    if cv2 is not None:
        cv2.imwrite(str(path), rgb[..., ::-1])
        return

    try:
        from PIL import Image  # type: ignore

        Image.fromarray(rgb.astype(np.uint8), mode="RGB").save(path)
    except Exception as exc:
        raise RuntimeError("Saving PNG requires either opencv-python or Pillow") from exc


def save_depth_png(path: Path, depth: np.ndarray) -> None:
    """Save RealSense Z16 depth as a 16-bit PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    depth_u16 = np.asarray(depth, dtype=np.uint16)
    cv2 = _load_optional_cv2()
    if cv2 is not None:
        cv2.imwrite(str(path), depth_u16)
        return

    try:
        from PIL import Image  # type: ignore

        Image.fromarray(depth_u16, mode="I;16").save(path)
    except Exception as exc:
        raise RuntimeError("Saving depth PNG requires either opencv-python or Pillow") from exc


def parse_matrix4x4(value: Any) -> np.ndarray:
    require_numpy()
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (4, 4):
        raise ValueError(f"matrix4x4 must have shape (4,4), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("matrix4x4 contains NaN or infinite values")
    return arr


def read_json_or_matrix_text(text: str) -> tuple[np.ndarray, Optional[list[float]]]:
    """Parse pose text from JSON or a plain 16-number matrix."""
    text = text.strip()
    if not text:
        raise ValueError("empty pose input")

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            matrix = parse_matrix4x4(obj.get("matrix4x4"))
            joint_state = obj.get("joint_state")
            if joint_state is not None:
                joint_state = [float(x) for x in joint_state]
            return matrix, joint_state
        return parse_matrix4x4(obj), None
    except json.JSONDecodeError:
        pass

    nums = [float(x) for x in text.replace(",", " ").split()]
    if len(nums) != 16:
        raise ValueError(
            "manual pose must be JSON or 16 numbers representing a row-major 4x4 matrix"
        )
    return np.array(nums, dtype=np.float64).reshape(4, 4), None


class PoseProvider:
    def close(self) -> None:
        pass

    def read(self) -> tuple[np.ndarray, Optional[list[float]], dict[str, Any]]:
        raise NotImplementedError


class IdentityPoseProvider(PoseProvider):
    def read(self) -> tuple[np.ndarray, Optional[list[float]], dict[str, Any]]:
        return np.eye(4, dtype=np.float64), None, {"pose_source": "identity"}


class ManualPoseProvider(PoseProvider):
    def read(self) -> tuple[np.ndarray, Optional[list[float]], dict[str, Any]]:
        print("\nPaste follower base_T_gripper as JSON or 16 row-major numbers.")
        print('Example: {"matrix4x4": [[1,0,0,0], ...], "joint_state": [..]}')
        text = input("pose> ")
        matrix, joint_state = read_json_or_matrix_text(text)
        return matrix, joint_state, {"pose_source": "manual"}


class CommandPoseProvider(PoseProvider):
    def __init__(self, command: str) -> None:
        self.command = command

    def read(self) -> tuple[np.ndarray, Optional[list[float]], dict[str, Any]]:
        proc = subprocess.run(
            self.command,
            shell=True,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        matrix, joint_state = read_json_or_matrix_text(proc.stdout)
        return matrix, joint_state, {"pose_source": "command", "pose_command": self.command}


class FKSolver:
    def compute(self, joints_deg: dict[str, float]) -> np.ndarray:
        raise NotImplementedError


class PinocchioFKSolver(FKSolver):
    """URDF forward kinematics using Pinocchio.

    The LeRobot SO101 observation reports calibrated motor positions in degrees
    by default. Pinocchio expects radians for revolute joints, so this solver
    converts degrees to radians before filling the URDF configuration vector.
    """

    def __init__(
        self,
        urdf_path: str,
        ee_frame: str,
        joint_map: Optional[dict[str, str]] = None,
    ) -> None:
        require_numpy()
        try:
            import pinocchio as pin  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "pinocchio is required for --fk-source urdf. Install it in the "
                "LeRobot environment, or use --fk-source dh with a DH JSON file."
            ) from exc

        self.pin = pin
        self.model = pin.buildModelFromUrdf(str(urdf_path))
        self.data = self.model.createData()
        self.ee_frame = ee_frame
        self.ee_frame_id = self.model.getFrameId(ee_frame)
        if self.ee_frame_id >= len(self.model.frames):
            names = [f.name for f in self.model.frames]
            raise ValueError(f"End-effector frame '{ee_frame}' not found. Available frames: {names}")
        self.joint_map = joint_map or {}

    def compute(self, joints_deg: dict[str, float]) -> np.ndarray:
        pin = self.pin
        q = pin.neutral(self.model)
        for lerobot_name, deg in joints_deg.items():
            urdf_joint_name = self.joint_map.get(lerobot_name, lerobot_name)
            if not self.model.existJointName(urdf_joint_name):
                continue
            jid = self.model.getJointId(urdf_joint_name)
            idx = self.model.idx_qs[jid]
            # Most SO101 joints are revolute. Continuous/revolute nq is 1 here.
            q[idx] = np.deg2rad(float(deg))
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        placement = self.data.oMf[self.ee_frame_id]
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.asarray(placement.rotation)
        T[:3, 3] = np.asarray(placement.translation).reshape(3)
        return T


class ModifiedDHFKSolver(FKSolver):
    """Forward kinematics from a JSON file of modified DH rows.

    JSON format:

    {
      "joint_units": "degrees",
      "rows": [
        {
          "joint": "shoulder_pan",
          "alpha_prev": 0.0,
          "a_prev": 0.0,
          "d": 0.0,
          "theta_offset": 0.0
        }
      ],
      "tool_T_ee": [[1,0,0,0], [0,1,0,0], [0,0,1,0], [0,0,0,1]]
    }

    Values are meters and degrees unless "angle_units": "radians".
    """

    def __init__(self, dh_json: str) -> None:
        require_numpy()
        with open(dh_json, "r", encoding="utf-8") as fp:
            cfg = json.load(fp)
        self.rows = cfg["rows"]
        self.angle_units = cfg.get("angle_units", cfg.get("joint_units", "degrees"))
        self.tool_T_ee = parse_matrix4x4(cfg.get("tool_T_ee", np.eye(4).tolist()))

    def _angle(self, value: float) -> float:
        value = float(value)
        if self.angle_units.lower().startswith("deg"):
            return float(np.deg2rad(value))
        return value

    def compute(self, joints_deg: dict[str, float]) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        for row in self.rows:
            joint = row["joint"]
            theta = float(joints_deg.get(joint, 0.0)) + float(row.get("theta_offset", 0.0))
            theta = self._angle(theta)
            alpha = self._angle(float(row.get("alpha_prev", 0.0)))
            a = float(row.get("a_prev", 0.0))
            d = float(row.get("d", row.get("d_offset", 0.0)))
            ct, st = np.cos(theta), np.sin(theta)
            ca, sa = np.cos(alpha), np.sin(alpha)
            A = np.array(
                [
                    [ct, -st, 0.0, a],
                    [st * ca, ct * ca, -sa, -d * sa],
                    [st * sa, ct * sa, ca, d * ca],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            T = T @ A
        return T @ self.tool_T_ee


class SO101LeRobotPoseProvider(PoseProvider):
    MOTOR_ORDER = [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    ]

    def __init__(
        self,
        robot_port: str,
        robot_id: str,
        fk_solver: FKSolver,
        connect_calibrate: bool,
        disable_torque: bool,
    ) -> None:
        require_numpy()
        SO101Follower, SO101FollowerConfig = self._import_so101()
        config = SO101FollowerConfig(port=robot_port, id=robot_id)
        self.robot = SO101Follower(config)
        self.robot.connect(calibrate=connect_calibrate)
        if disable_torque:
            self.disable_torque()
        self.fk_solver = fk_solver
        self.robot_port = robot_port
        self.robot_id = robot_id

    @staticmethod
    def _import_so101():
        candidates = [
            "lerobot.robots.so_follower",
            "lerobot.robots.so101_follower",
            "lerobot.robots.so_follower.so_follower",
        ]
        last_exc = None
        for module_name in candidates:
            try:
                module = importlib.import_module(module_name)
                return module.SO101Follower, module.SO101FollowerConfig
            except Exception as exc:
                last_exc = exc
        raise RuntimeError(
            "Could not import SO101Follower/SO101FollowerConfig from LeRobot. "
            "Please run inside the same environment where lerobot-teleoperate works."
        ) from last_exc

    def close(self) -> None:
        try:
            self.robot.disconnect()
        except Exception:
            pass

    def disable_torque(self) -> None:
        bus = getattr(self.robot, "bus", None)
        if bus is None:
            raise RuntimeError("LeRobot SO101 object does not expose a motor bus for torque control")
        if hasattr(bus, "disable_torque"):
            bus.disable_torque()
            return
        if hasattr(bus, "write"):
            bus.write("Torque_Enable", 0)
            return
        raise RuntimeError("Could not find a supported torque-disable method on the SO101 motor bus")

    def read(self) -> tuple[np.ndarray, Optional[list[float]], dict[str, Any]]:
        obs = self.robot.get_observation()
        joints = {}
        for name in self.MOTOR_ORDER:
            key = f"{name}.pos"
            if key in obs:
                joints[name] = float(obs[key])

        missing = [name for name in self.MOTOR_ORDER[:5] if name not in joints]
        if missing:
            raise RuntimeError(f"SO101 observation is missing joint positions: {missing}. Got keys: {list(obs)}")

        matrix = self.fk_solver.compute(joints)
        joint_state = [float(joints.get(name, 0.0)) for name in self.MOTOR_ORDER]
        return (
            matrix,
            joint_state,
            {
                "pose_source": "lerobot_so101",
                "robot_port": self.robot_port,
                "robot_id": self.robot_id,
                "joint_units": "degrees",
                "joint_names": self.MOTOR_ORDER,
            },
        )


@dataclass
class RealSenseIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    ppx: float
    ppy: float
    coeffs: list[float]
    model: str
    depth_scale: Optional[float] = None

    def to_json(self) -> dict[str, Any]:
        data = {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "ppx": self.ppx,
            "ppy": self.ppy,
            "coeffs": self.coeffs,
            "model": self.model,
        }
        if self.depth_scale is not None:
            data["depth_scale"] = self.depth_scale
        return data


class RealSenseCapture:
    def __init__(
        self,
        serial: str,
        color_width: int,
        color_height: int,
        depth_width: int,
        depth_height: int,
        fps: int,
        color_format: str,
        enable_depth: bool,
        align_depth_to_color: bool,
        auto_profile: bool,
    ) -> None:
        try:
            import pyrealsense2 as rs  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "pyrealsense2 is required for RealSense capture. "
                "Install/use the same environment where your D455 test command works."
            ) from exc

        self.rs = rs
        self.enable_depth = enable_depth
        self.color_format = color_format
        self.align = rs.align(rs.stream.color) if enable_depth and align_depth_to_color else None
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        if serial:
            self.config.enable_device(serial)
        if auto_profile:
            self.config.enable_stream(rs.stream.color)
            if enable_depth:
                self.config.enable_stream(rs.stream.depth)
        else:
            color_rs_format = getattr(rs.format, color_format)
            self.config.enable_stream(
                rs.stream.color, color_width, color_height, color_rs_format, fps
            )
            if enable_depth:
                self.config.enable_stream(
                    rs.stream.depth, depth_width, depth_height, rs.format.z16, fps
                )

    def __enter__(self) -> "RealSenseCapture":
        self.profile = self.pipeline.start(self.config)
        # Let auto-exposure settle a bit.
        for _ in range(20):
            self.pipeline.wait_for_frames()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.pipeline.stop()

    def read_intrinsics(self) -> tuple[RealSenseIntrinsics, Optional[RealSenseIntrinsics]]:
        rs = self.rs
        color_profile = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        color_i = color_profile.get_intrinsics()
        color_intr = RealSenseIntrinsics(
            width=color_i.width,
            height=color_i.height,
            fx=float(color_i.fx),
            fy=float(color_i.fy),
            ppx=float(color_i.ppx),
            ppy=float(color_i.ppy),
            coeffs=[float(x) for x in color_i.coeffs],
            model=str(color_i.model),
        )

        depth_intr = None
        if self.enable_depth:
            depth_profile = self.profile.get_stream(rs.stream.depth).as_video_stream_profile()
            depth_i = depth_profile.get_intrinsics()
            sensor = self.profile.get_device().first_depth_sensor()
            depth_intr = RealSenseIntrinsics(
                width=depth_i.width,
                height=depth_i.height,
                fx=float(depth_i.fx),
                fy=float(depth_i.fy),
                ppx=float(depth_i.ppx),
                ppy=float(depth_i.ppy),
                coeffs=[float(x) for x in depth_i.coeffs],
                model=str(depth_i.model),
                depth_scale=float(sensor.get_depth_scale()),
            )
        return color_intr, depth_intr

    def read_frame(self) -> tuple[np.ndarray, Optional[np.ndarray]]:
        frames = self.pipeline.wait_for_frames()
        if self.align is not None:
            frames = self.align.process(frames)

        color_frame = frames.get_color_frame()
        if not color_frame:
            raise RuntimeError("failed to read RealSense color frame")
        color = np.asanyarray(color_frame.get_data()).copy()
        if self.color_format == "bgr8":
            color = color[..., ::-1].copy()

        depth = None
        if self.enable_depth:
            depth_frame = frames.get_depth_frame()
            if not depth_frame:
                raise RuntimeError("failed to read RealSense depth frame")
            depth = np.asanyarray(depth_frame.get_data()).copy()
        return color, depth


def build_pose_provider(args: argparse.Namespace) -> PoseProvider:
    if args.pose_source == "identity":
        return IdentityPoseProvider()
    if args.pose_source == "manual":
        return ManualPoseProvider()
    if args.pose_source == "command":
        if not args.pose_command:
            raise ValueError("--pose-command is required when --pose-source command")
        return CommandPoseProvider(args.pose_command)
    if args.pose_source == "lerobot-so101":
        if not args.robot_port:
            raise ValueError("--robot-port is required when --pose-source lerobot-so101")
        if args.fk_source == "urdf":
            if not args.urdf_path or not args.ee_frame:
                raise ValueError("--urdf-path and --ee-frame are required for --fk-source urdf")
            joint_map = None
            if args.urdf_joint_map:
                with open(args.urdf_joint_map, "r", encoding="utf-8") as fp:
                    joint_map = json.load(fp)
            fk_solver = PinocchioFKSolver(args.urdf_path, args.ee_frame, joint_map)
        elif args.fk_source == "dh":
            if not args.dh_json:
                raise ValueError("--dh-json is required for --fk-source dh")
            fk_solver = ModifiedDHFKSolver(args.dh_json)
        else:
            raise ValueError("--pose-source lerobot-so101 requires --fk-source urdf or dh")
        return SO101LeRobotPoseProvider(
            robot_port=args.robot_port,
            robot_id=args.robot_id,
            fk_solver=fk_solver,
            connect_calibrate=args.robot_calibrate,
            disable_torque=args.disable_robot_torque,
        )
    raise ValueError(f"unknown pose source: {args.pose_source}")


def require_numpy() -> None:
    if np is None:
        raise RuntimeError(
            "numpy is required to collect calibration data. "
            "Activate the Python environment that has numpy/pyrealsense2 installed."
        )


def next_index(images_dir: Path) -> int:
    existing = sorted(images_dir.glob("*.png"))
    if not existing:
        return 0
    nums = []
    for path in existing:
        try:
            nums.append(int(path.stem))
        except ValueError:
            continue
    return max(nums) + 1 if nums else 0


def append_capture(captures_path: Path, row: dict[str, Any]) -> None:
    captures_path.parent.mkdir(parents=True, exist_ok=True)
    with captures_path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("data_so101_eye_to_hand"))
    parser.add_argument("--serial", default=DEFAULT_SERIAL, help="RealSense serial number")
    parser.add_argument("--color-width", type=int, default=1280)
    parser.add_argument("--color-height", type=int, default=720)
    parser.add_argument("--depth-width", type=int, default=640)
    parser.add_argument("--depth-height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--color-format",
        choices=["rgb8", "bgr8"],
        default="rgb8",
        help="RealSense color stream format. If stream resolution fails, try bgr8.",
    )
    parser.add_argument(
        "--auto-profile",
        action="store_true",
        help="Let librealsense choose camera stream profiles instead of requesting exact ones.",
    )
    parser.add_argument(
        "--list-profiles",
        action="store_true",
        help="Print RealSense stream profiles visible to pyrealsense2 and exit.",
    )
    parser.add_argument("--save-depth", action="store_true", help="Save aligned Z16 depth PNGs")
    parser.add_argument(
        "--no-align-depth",
        action="store_true",
        help="Do not align depth to the color frame before saving",
    )
    parser.add_argument(
        "--pose-source",
        choices=["manual", "command", "identity", "lerobot-so101"],
        default="manual",
        help="How to get follower base_T_gripper for each capture",
    )
    parser.add_argument(
        "--pose-command",
        default=None,
        help="Command that prints JSON containing matrix4x4 and optionally joint_state",
    )
    parser.add_argument("--robot-port", default=None, help="SO101 follower serial port, e.g. /dev/ttyACM0")
    parser.add_argument("--robot-id", default="so101_follower", help="LeRobot robot id")
    parser.add_argument(
        "--robot-calibrate",
        action="store_true",
        help="Ask LeRobot to run/load calibration when connecting the follower",
    )
    parser.add_argument(
        "--disable-robot-torque",
        action="store_true",
        help="Disable SO101 follower torque after connecting so the arm can be moved by hand.",
    )
    parser.add_argument(
        "--fk-source",
        choices=["none", "urdf", "dh"],
        default="none",
        help="How to compute base_T_gripper from SO101 joint positions",
    )
    parser.add_argument("--urdf-path", default=None, help="SO101 URDF path for --fk-source urdf")
    parser.add_argument("--ee-frame", default=None, help="URDF end-effector/gripper frame name")
    parser.add_argument(
        "--urdf-joint-map",
        default=None,
        help="Optional JSON mapping LeRobot joint names to URDF joint names",
    )
    parser.add_argument("--dh-json", default=None, help="Modified DH JSON path for --fk-source dh")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Stop after this many samples; 0 means interactive until q",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Show OpenCV preview and use c/q keys; otherwise press Enter in terminal",
    )
    return parser.parse_args()


def list_realsense_profiles(serial: str) -> None:
    try:
        import pyrealsense2 as rs  # type: ignore
    except Exception as exc:
        raise RuntimeError("pyrealsense2 is required to list RealSense profiles") from exc

    ctx = rs.context()
    devices = list(ctx.query_devices())
    if not devices:
        print("No RealSense devices found.")
        return

    for dev_index, dev in enumerate(devices):
        dev_serial = dev.get_info(rs.camera_info.serial_number)
        dev_name = dev.get_info(rs.camera_info.name)
        if serial and dev_serial != serial:
            continue
        print(f"Device #{dev_index}: {dev_name} serial={dev_serial}")
        for sensor in dev.query_sensors():
            print(f"  Sensor: {sensor.get_info(rs.camera_info.name)}")
            for profile in sensor.get_stream_profiles():
                if not profile.is_video_stream_profile():
                    continue
                vp = profile.as_video_stream_profile()
                intr = vp.get_intrinsics()
                stream = profile.stream_type()
                fmt = profile.format()
                fps = profile.fps()
                print(
                    f"    {stream} {fmt} {intr.width}x{intr.height} {fps}fps"
                )


def main() -> None:
    args = parse_args()
    if args.list_profiles:
        list_realsense_profiles(args.serial)
        return

    require_numpy()
    pose_provider = build_pose_provider(args)

    out_dir: Path = args.out_dir
    images_dir = out_dir / "images"
    depth_dir = out_dir / "depth"
    intr_dir = out_dir / "intrinsics"
    captures_path = out_dir / "captures.json"
    metadata_path = out_dir / "metadata.json"

    out_dir.mkdir(parents=True, exist_ok=True)
    idx = next_index(images_dir)

    try:
        with RealSenseCapture(
            serial=args.serial,
            color_width=args.color_width,
            color_height=args.color_height,
            depth_width=args.depth_width,
            depth_height=args.depth_height,
            fps=args.fps,
            color_format=args.color_format,
            enable_depth=args.save_depth,
            align_depth_to_color=not args.no_align_depth,
            auto_profile=args.auto_profile,
        ) as camera:
            color_intr, depth_intr = camera.read_intrinsics()
            write_json(intr_dir / "realsense_color.json", color_intr.to_json())
            if depth_intr is not None:
                write_json(intr_dir / "realsense_depth.json", depth_intr.to_json())
            write_json(
                metadata_path,
                {
                    "camera": "Intel RealSense D455",
                    "serial": args.serial,
                    "fps": args.fps,
                    "save_depth": bool(args.save_depth),
                    "align_depth_to_color": bool(args.save_depth and not args.no_align_depth),
                    "pose_source": args.pose_source,
                    "fk_source": args.fk_source,
                    "created_at": datetime.now().isoformat(),
                    "captures_format": "jsonlines",
                    "matrix4x4_convention": "base_T_gripper, transforms gripper-frame points into robot-base frame",
                },
            )

            cv2 = _load_optional_cv2()
            preview_enabled = bool(args.preview)
            if preview_enabled and (cv2 is None or not cv2_gui_available(cv2)):
                print("OpenCV GUI preview is unavailable in this environment; falling back to terminal capture.")
                preview_enabled = False
            saved = 0
            print(f"Writing calibration samples to {out_dir}")
            print(f"Starting at index {idx:04d}")
            print("Move robot to varied poses with the marker fully visible.")
            print("Use at least 15-25 captures with different gripper positions and rotations.")

            while True:
                do_capture = False
                if preview_enabled:
                    color, depth = camera.read_frame()
                    preview = color[..., ::-1]
                    cv2.imshow("D455 calibration capture - press c to capture, q to quit", preview)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key == ord("c"):
                        do_capture = True
                else:
                    response = input("\nPress Enter to capture, or q then Enter to quit: ").strip().lower()
                    if response in {"q", "quit", "exit"}:
                        break
                    do_capture = True

                if not do_capture:
                    continue

                if not preview_enabled:
                    # In terminal mode, read after the user's Enter key so the saved
                    # image matches the current robot pose, not a stale pre-prompt frame.
                    for _ in range(3):
                        color, depth = camera.read_frame()

                matrix, joint_state, pose_meta = pose_provider.read()
                timestamp = datetime.now().isoformat()
                stem = f"{idx:04d}"
                image_rel = f"images/{stem}.png"
                image_path = out_dir / image_rel
                save_rgb_png(image_path, color)

                row: dict[str, Any] = {
                    "image": image_rel,
                    "timestamp": timestamp,
                    "matrix4x4": matrix.tolist(),
                    "joint_state": joint_state if joint_state is not None else [],
                    "gripper_q": None,
                    **pose_meta,
                }

                if args.save_depth and depth is not None:
                    depth_rel = f"depth/{stem}.png"
                    save_depth_png(out_dir / depth_rel, depth)
                    row["depth"] = depth_rel
                    row["depth_units"] = "uint16_raw_realsense_z16"

                append_capture(captures_path, row)
                print(f"saved sample {stem}: {image_rel}")
                idx += 1
                saved += 1
                if args.max_samples and saved >= args.max_samples:
                    break

            if preview_enabled and cv2 is not None:
                cv2.destroyAllWindows()
    finally:
        pose_provider.close()

    print(f"Done. Saved {saved} new samples to {out_dir}")
    print(f"Next: run board/tag pose detection to create target2cam_result.json.")


if __name__ == "__main__":
    main()
