#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Record SO101 leader/follower demos with D455 RGBD for DP3 export.

This is a raw RGBD alternative to `lerobot-record`.

It mirrors your familiar command-line style:

    python3 record_so101_rgbd_raw.py \
      --robot.type=so101_follower \
      --robot.port=${FOLLOWER_PORT} \
      --robot.id=${FOLLOWER_ID} \
      --teleop.type=so101_leader \
      --teleop.port=${LEADER_PORT} \
      --teleop.id=${LEADER_ID} \
      --camera.serial=${FRONT_CAM} \
      --dataset.root=/path/to/dataset_dp3_raw \
      --dataset.num_episodes=25 \
      --dataset.episode_time_s=30 \
      --dataset.reset_time_s=30 \
      --dataset.fps=15

Output:

    dataset.root/
      raw_rgbd/
        episode_000000.hdf5
        episode_000001.hdf5
        ...

Each episode stores:
- camera/rgb
- camera/depth
- robot/state
- robot/action
- robot/base_T_gripper

Then use `export_dp3_from_raw_rgbd.py` to create the final point-cloud Zarr.

Optionally, pass `--lerobot.enabled` to also write a LeRobot v3 RGB dataset
from the same episodes. The LeRobot dataset uses the same D455 color frames
as `observation.images.front`, while the raw HDF5 keeps RGBD for DP3.
"""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import select
import sys
import termios
import time
import tty
from datetime import datetime
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from collect_eye_to_hand_data import PinocchioFKSolver, RealSenseCapture


MOTOR_ORDER = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


class KeyboardControls:
    """Non-blocking terminal controls for recording.

    Keys:
    - Right arrow: finish/save current episode and continue to next.
    - Left arrow: discard current episode and retry it.
    - Esc: exit recording. Current in-progress episode is discarded.
    """

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled and sys.stdin.isatty()
        self.old_settings = None

    def __enter__(self) -> "KeyboardControls":
        if self.enabled:
            self.old_settings = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.enabled and self.old_settings is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old_settings)

    def poll(self) -> str | None:
        if not self.enabled:
            return None
        dr, _, _ = select.select([sys.stdin], [], [], 0)
        if not dr:
            return None
        ch = sys.stdin.read(1)
        if ch == "\x1b":
            # Arrow keys arrive as ESC [ C/D. If ESC is alone, treat as exit.
            time.sleep(0.001)
            dr, _, _ = select.select([sys.stdin], [], [], 0)
            if not dr:
                return "esc"
            ch2 = sys.stdin.read(1)
            if ch2 != "[":
                return "esc"
            dr, _, _ = select.select([sys.stdin], [], [], 0)
            if not dr:
                return "esc"
            ch3 = sys.stdin.read(1)
            if ch3 == "C":
                return "next"
            if ch3 == "D":
                return "retry"
            return None
        if ch.lower() == "q":
            return "esc"
        if ch.lower() == "n":
            return "next"
        if ch.lower() == "r":
            return "retry"
        return None


def import_first(candidates: list[str], class_names: tuple[str, str]):
    last_exc = None
    for module_name in candidates:
        try:
            module = importlib.import_module(module_name)
            return getattr(module, class_names[0]), getattr(module, class_names[1])
        except Exception as exc:
            last_exc = exc
    raise RuntimeError(f"Could not import {class_names} from LeRobot") from last_exc


def import_so101_follower():
    return import_first(
        [
            "lerobot.robots.so_follower",
            "lerobot.robots.so101_follower",
            "lerobot.robots.so_follower.so_follower",
        ],
        ("SO101Follower", "SO101FollowerConfig"),
    )


def import_so101_leader():
    return import_first(
        [
            "lerobot.teleoperators.so_leader",
            "lerobot.teleoperators.so101_leader",
            "lerobot.teleoperators.so_leader.so_leader",
            "lerobot.teleoperators.so101_leader.so101_leader",
        ],
        ("SO101Leader", "SO101LeaderConfig"),
    )


def import_lerobot_dataset():
    return import_first(
        [
            "lerobot.datasets.lerobot_dataset",
            "lerobot.datasets",
        ],
        ("LeRobotDataset", "LeRobotDataset"),
    )[0]


def connect_device(cls, config, calibrate: bool):
    obj = cls(config)
    try:
        obj.connect(calibrate=calibrate)
    except TypeError:
        obj.connect()
    return obj


def disconnect_device(obj) -> None:
    try:
        obj.disconnect()
    except Exception:
        pass


def get_leader_action(leader) -> dict[str, Any]:
    for name in ("get_action", "read", "get_observation"):
        if hasattr(leader, name):
            action = getattr(leader, name)()
            if isinstance(action, dict):
                return action
            raise RuntimeError(f"Leader {name} returned {type(action)}, expected dict")
    raise RuntimeError("Could not find leader action method: tried get_action/read/get_observation")


def send_follower_action(follower, action: dict[str, Any]) -> None:
    for name in ("send_action", "teleop_step"):
        if hasattr(follower, name):
            getattr(follower, name)(action)
            return
    if hasattr(follower, "bus") and hasattr(follower.bus, "write"):
        # Fallback for LeRobot versions where action is a motor-goal dict.
        follower.bus.write("Goal_Position", action)
        return
    raise RuntimeError("Could not find follower action method: tried send_action/teleop_step/bus.write")


def get_follower_observation(follower) -> dict[str, Any]:
    if hasattr(follower, "get_observation"):
        obs = follower.get_observation()
    elif hasattr(follower, "read"):
        obs = follower.read()
    else:
        raise RuntimeError("Could not find follower observation method")
    if not isinstance(obs, dict):
        raise RuntimeError(f"Follower observation is {type(obs)}, expected dict")
    return obs


def joints_from_dict(data: dict[str, Any]) -> dict[str, float]:
    joints = {}
    for name in MOTOR_ORDER:
        key = f"{name}.pos"
        if key in data:
            joints[name] = float(data[key])
        elif name in data:
            joints[name] = float(data[name])
    return joints


def joint_vector_from_dict(data: dict[str, Any]) -> np.ndarray:
    joints = joints_from_dict(data)
    missing = [name for name in MOTOR_ORDER if name not in joints]
    if missing:
        raise RuntimeError(f"Missing joints {missing}. Available keys: {list(data.keys())}")
    return np.asarray([joints[name] for name in MOTOR_ORDER], dtype=np.float32)


class OptionalLeRobotV3Writer:
    """Small adapter around LeRobotDataset.create/add_frame/save_episode.

    This keeps LeRobot as an optional dependency. If `--lerobot.enabled` is not
    passed, the raw DP3 recorder has no extra imports or behavior.
    """

    def __init__(self, args: argparse.Namespace) -> None:
        self.enabled = bool(args.lerobot_enabled)
        self.dataset = None
        self.image_key = args.lerobot_image_key
        if not self.enabled:
            return

        LeRobotDataset = import_lerobot_dataset()
        root = args.lerobot_root or (args.dataset_root / "lerobot_v3")
        repo_id = args.lerobot_repo_id or args.repo_id or "local/so101_rgb_front"
        if root.exists() and args.lerobot_overwrite:
            shutil.rmtree(root)

        features = {
            "observation.state": {
                "dtype": "float32",
                "shape": (len(MOTOR_ORDER),),
                "names": [f"{name}.pos" for name in MOTOR_ORDER],
            },
            "action": {
                "dtype": "float32",
                "shape": (len(MOTOR_ORDER),),
                "names": [f"{name}.pos" for name in MOTOR_ORDER],
            },
            self.image_key: {
                "dtype": "image",
                "shape": (args.height, args.width, 3),
                "names": ["height", "width", "channels"],
            },
        }

        kwargs = {
            "repo_id": repo_id,
            "fps": int(args.dataset_fps),
            "root": root,
            "robot_type": args.robot_type,
            "features": features,
            "use_videos": args.lerobot_use_videos,
        }
        optional_kwargs = {
            "image_writer_processes": args.lerobot_image_writer_processes,
            "image_writer_threads": args.lerobot_image_writer_threads,
            "video_backend": args.lerobot_video_backend,
        }
        kwargs.update({k: v for k, v in optional_kwargs.items() if v is not None})

        try:
            self.dataset = LeRobotDataset.create(**kwargs)
        except TypeError:
            # Older LeRobot releases expose fewer create kwargs.
            for key in ("video_backend", "image_writer_threads", "image_writer_processes"):
                kwargs.pop(key, None)
            self.dataset = LeRobotDataset.create(**kwargs)
        print(f"Also writing LeRobot v3 RGB dataset to {root}")

    def add_frame(self, rgb: np.ndarray, state: np.ndarray, action: np.ndarray, task: str) -> None:
        if self.dataset is None:
            return
        frame = {
            "observation.state": state.astype(np.float32),
            "action": action.astype(np.float32),
            self.image_key: rgb.astype(np.uint8),
            "task": task or "SO101 demonstration",
        }
        self.dataset.add_frame(frame)

    def save_episode(self) -> None:
        if self.dataset is not None:
            self.dataset.save_episode()

    def clear_episode_buffer(self) -> None:
        if self.dataset is None:
            return
        if hasattr(self.dataset, "clear_episode_buffer"):
            self.dataset.clear_episode_buffer()
            return
        if hasattr(self.dataset, "episode_buffer"):
            self.dataset.episode_buffer = None

    def consolidate(self) -> None:
        if self.dataset is None:
            return
        if hasattr(self.dataset, "consolidate"):
            self.dataset.consolidate()
        elif hasattr(self.dataset, "finalize"):
            self.dataset.finalize()


def next_episode_path(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("episode_*.hdf5"))
    if not existing:
        return out_dir / "episode_000000.hdf5"
    nums = []
    for p in existing:
        try:
            nums.append(int(p.stem.split("_")[-1]))
        except ValueError:
            pass
    return out_dir / f"episode_{max(nums) + 1:06d}.hdf5"


def write_episode(
    path: Path,
    rgbs: list[np.ndarray],
    depths: list[np.ndarray],
    states: list[np.ndarray],
    actions: list[np.ndarray],
    poses: list[np.ndarray],
    intrinsics: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    if len(rgbs) < 2:
        raise ValueError("Need at least 2 frames in an episode")

    with h5py.File(path, "w") as f:
        f.create_dataset("camera/rgb", data=np.stack(rgbs), compression="gzip", compression_opts=4)
        f.create_dataset("camera/depth", data=np.stack(depths), compression="gzip", compression_opts=4)
        f.create_dataset("robot/state", data=np.stack(states).astype(np.float32))
        f.create_dataset("robot/action", data=np.stack(actions).astype(np.float32))
        f.create_dataset("robot/base_T_gripper", data=np.stack(poses).astype(np.float32))
        f.create_dataset("meta/episode_ends", data=np.array([len(rgbs)], dtype=np.int64))
        f.attrs["created_at"] = datetime.now().isoformat()
        f.attrs["intrinsics_json"] = json.dumps(intrinsics)
        f.attrs["metadata_json"] = json.dumps(metadata)


def countdown_reset(seconds: float, follower, leader) -> None:
    if seconds <= 0:
        return
    print(f"Reset for {seconds:.1f}s. You can move the robot with the leader during reset.")
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            action = get_leader_action(leader)
            send_follower_action(follower, action)
        except Exception:
            # Reset should not die because one control tick hiccuped.
            pass
        time.sleep(0.02)


def countdown_reset_with_controls(seconds: float, follower, leader, keyboard: KeyboardControls) -> str | None:
    if seconds <= 0:
        return None
    print(f"Reset for {seconds:.1f}s. Right arrow/n: skip reset. Esc/q: exit.")
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        cmd = keyboard.poll()
        if cmd in {"next", "esc"}:
            return cmd
        try:
            action = get_leader_action(leader)
            send_follower_action(follower, action)
        except Exception:
            pass
        time.sleep(0.02)
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)

    # LeRobot-style aliases.
    parser.add_argument("--robot.type", dest="robot_type", default="so101_follower")
    parser.add_argument("--robot.port", dest="robot_port", required=True)
    parser.add_argument("--robot.id", dest="robot_id", default="gbh_so101_follower")
    parser.add_argument("--teleop.type", dest="teleop_type", default="so101_leader")
    parser.add_argument("--teleop.port", dest="teleop_port", required=True)
    parser.add_argument("--teleop.id", dest="teleop_id", default="gbh_so101_leader")
    parser.add_argument("--dataset.root", dest="dataset_root", type=Path, required=True)
    parser.add_argument("--dataset.repo_id", dest="repo_id", default="")
    parser.add_argument("--dataset.num_episodes", dest="num_episodes", type=int, default=25)
    parser.add_argument("--dataset.episode_time_s", dest="episode_time_s", type=float, default=30.0)
    parser.add_argument("--dataset.reset_time_s", dest="reset_time_s", type=float, default=30.0)
    parser.add_argument("--dataset.fps", dest="dataset_fps", type=float, default=15.0)
    parser.add_argument("--dataset.single_task", dest="single_task", default="")

    # Optional simultaneous LeRobot v3 RGB dataset output.
    parser.add_argument("--lerobot.enabled", dest="lerobot_enabled", action="store_true")
    parser.add_argument("--lerobot.root", dest="lerobot_root", type=Path, default=None)
    parser.add_argument("--lerobot.repo_id", dest="lerobot_repo_id", default="")
    parser.add_argument("--lerobot.image_key", dest="lerobot_image_key", default="observation.images.front")
    parser.add_argument("--lerobot.overwrite", dest="lerobot_overwrite", action="store_true")
    parser.add_argument("--lerobot.no_videos", dest="lerobot_no_videos", action="store_true")
    parser.add_argument("--lerobot.image_writer_processes", dest="lerobot_image_writer_processes", type=int, default=None)
    parser.add_argument("--lerobot.image_writer_threads", dest="lerobot_image_writer_threads", type=int, default=None)
    parser.add_argument("--lerobot.video_backend", dest="lerobot_video_backend", default=None)

    # Camera and FK settings.
    parser.add_argument("--camera.serial", "--serial", dest="serial", default="135222250415")
    parser.add_argument("--camera.width", "--width", dest="width", type=int, default=640)
    parser.add_argument("--camera.height", "--height", dest="height", type=int, default=480)
    parser.add_argument("--camera.fps", "--fps", dest="camera_fps", type=int, default=30)
    parser.add_argument("--color-format", choices=["rgb8", "bgr8"], default="bgr8")
    parser.add_argument("--urdf-path", default="so101_new_calib.urdf")
    parser.add_argument("--ee-frame", default="gripper_frame_link")
    parser.add_argument("--robot-calibrate", action="store_true")
    parser.add_argument("--teleop-calibrate", action="store_true")
    parser.add_argument(
        "--no-keyboard-controls",
        action="store_true",
        help="Disable arrow-key recording controls.",
    )
    args = parser.parse_args()
    args.lerobot_use_videos = not args.lerobot_no_videos
    return args


def main() -> None:
    args = parse_args()
    if args.robot_type != "so101_follower":
        raise ValueError(f"Only so101_follower is supported, got {args.robot_type}")
    if args.teleop_type != "so101_leader":
        raise ValueError(f"Only so101_leader is supported, got {args.teleop_type}")

    raw_dir = args.dataset_root / "raw_rgbd"
    raw_dir.mkdir(parents=True, exist_ok=True)

    SO101Follower, SO101FollowerConfig = import_so101_follower()
    SO101Leader, SO101LeaderConfig = import_so101_leader()
    follower = connect_device(
        SO101Follower,
        SO101FollowerConfig(port=args.robot_port, id=args.robot_id),
        calibrate=args.robot_calibrate,
    )
    leader = connect_device(
        SO101Leader,
        SO101LeaderConfig(port=args.teleop_port, id=args.teleop_id),
        calibrate=args.teleop_calibrate,
    )
    fk_solver = PinocchioFKSolver(args.urdf_path, args.ee_frame)
    lerobot_writer = OptionalLeRobotV3Writer(args)

    period = 1.0 / float(args.dataset_fps)
    metadata = {
        "repo_id": args.repo_id,
        "task": args.single_task,
        "robot_type": args.robot_type,
        "teleop_type": args.teleop_type,
        "state": "SO101 follower joint positions, degrees",
        "action": "SO101 leader/follower commanded joint positions, degrees",
        "camera_serial": args.serial,
        "width": args.width,
        "height": args.height,
        "camera_fps": args.camera_fps,
        "dataset_fps": args.dataset_fps,
    }

    try:
        with RealSenseCapture(
            serial=args.serial,
            color_width=args.width,
            color_height=args.height,
            depth_width=args.width,
            depth_height=args.height,
            fps=args.camera_fps,
            color_format=args.color_format,
            enable_depth=True,
            align_depth_to_color=True,
            auto_profile=False,
        ) as camera:
            color_intr, depth_intr = camera.read_intrinsics()
            intrinsics = color_intr.to_json()
            if depth_intr is not None:
                intrinsics["depth_scale"] = depth_intr.depth_scale

            with KeyboardControls(enabled=not args.no_keyboard_controls) as keyboard:
                print("Keyboard controls: Right arrow/n = save and next episode; Left arrow/r = discard and retry; Esc/q = exit.")
                ep = 0
                should_exit = False
                while ep < args.num_episodes and not should_exit:
                    print(f"\nEpisode {ep + 1}/{args.num_episodes}")
                    print("Recording starts now.")
                    rgbs: list[np.ndarray] = []
                    depths: list[np.ndarray] = []
                    states: list[np.ndarray] = []
                    actions: list[np.ndarray] = []
                    poses: list[np.ndarray] = []

                    episode_command = "save"
                    start = time.monotonic()
                    next_tick = start
                    frame_idx = 0
                    while time.monotonic() - start < args.episode_time_s:
                        cmd = keyboard.poll()
                        if cmd == "next":
                            print("Right arrow/n pressed: finishing current episode early.")
                            episode_command = "save"
                            break
                        if cmd == "retry":
                            print("Left arrow/r pressed: discarding current episode and retrying.")
                            episode_command = "retry"
                            break
                        if cmd == "esc":
                            print("Esc/q pressed: exiting. Current in-progress episode will be discarded.")
                            episode_command = "exit"
                            break

                        now = time.monotonic()
                        if now < next_tick:
                            time.sleep(next_tick - now)
                        next_tick += period

                        action_dict = get_leader_action(leader)
                        send_follower_action(follower, action_dict)
                        obs = get_follower_observation(follower)
                        rgb, depth = camera.read_frame()

                        state = joint_vector_from_dict(obs)
                        # Prefer the actual command if it has all joints; otherwise use observed state.
                        try:
                            action = joint_vector_from_dict(action_dict)
                        except Exception:
                            action = state.copy()
                        pose = fk_solver.compute(joints_from_dict(obs))

                        rgbs.append(rgb)
                        depths.append(depth)
                        states.append(state)
                        actions.append(action)
                        poses.append(pose.astype(np.float32))
                        lerobot_writer.add_frame(rgb=rgb, state=state, action=action, task=args.single_task)
                        frame_idx += 1
                        if frame_idx % 15 == 0:
                            print(f"  frame {frame_idx}")

                    if episode_command == "exit":
                        lerobot_writer.clear_episode_buffer()
                        should_exit = True
                        break
                    if episode_command == "retry":
                        lerobot_writer.clear_episode_buffer()
                        print(f"Discarded episode {ep + 1}. Re-recording same episode index.")
                        continue

                    if len(rgbs) < 2:
                        lerobot_writer.clear_episode_buffer()
                        print(f"Episode {ep + 1} has only {len(rgbs)} frames; discarding and retrying.")
                        continue

                    episode_path = next_episode_path(raw_dir)
                    write_episode(episode_path, rgbs, depths, states, actions, poses, intrinsics, metadata)
                    lerobot_writer.save_episode()
                    print(f"Saved {len(rgbs)} frames -> {episode_path}")
                    ep += 1
                    if ep < args.num_episodes:
                        reset_cmd = countdown_reset_with_controls(args.reset_time_s, follower, leader, keyboard)
                        if reset_cmd == "esc":
                            should_exit = True
                        elif reset_cmd == "next":
                            print("Skipping remaining reset time.")
    finally:
        disconnect_device(leader)
        disconnect_device(follower)

    print(f"Done. Raw RGBD episodes saved in {raw_dir}")
    lerobot_writer.consolidate()
    if lerobot_writer.enabled:
        print("Done. LeRobot v3 RGB dataset saved too.")
    print("Next: run export_dp3_from_raw_rgbd.py to create the cropped point-cloud Zarr.")


if __name__ == "__main__":
    main()
