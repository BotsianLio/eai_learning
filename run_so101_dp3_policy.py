#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run a trained DP3 checkpoint on the SO101 follower with a fixed D455 camera.

This is the deployment counterpart to:

1. record_so101_rgbd_raw.py
2. export_dp3_from_raw_rgbd.py
3. 3D-Diffusion-Policy training

At each control tick it:
  - reads the D455 RGBD frame,
  - converts it to an XYZRGB point cloud in the SO101 base frame,
  - crops/samples it exactly like training,
  - reads the SO101 follower joint state,
  - runs DP3 policy inference,
  - sends the predicted absolute joint-position action to the follower.

Start with --dry-run first. Keep one hand near power/stop.
"""

from __future__ import annotations

import argparse
import select
import sys
import termios
import time
import tty
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from collect_eye_to_hand_data import RealSenseCapture
from dp3_checkpoint_loader import load_dp3_policy
from record_so101_rgbd_raw import (
    MOTOR_ORDER,
    connect_device,
    disconnect_device,
    get_follower_observation,
    import_so101_follower,
    joint_vector_from_dict,
    send_follower_action,
)
from test_d455_pointcloud_in_base import (
    crop_workspace,
    downsample_points,
    load_base_T_camera,
    rgbd_to_xyzrgb,
    transform_xyzrgb,
)


class KeyboardStop:
    def __init__(self) -> None:
        self.enabled = sys.stdin.isatty()
        self.old_settings = None

    def __enter__(self) -> "KeyboardStop":
        if self.enabled:
            self.old_settings = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.enabled and self.old_settings is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old_settings)

    def should_stop(self) -> bool:
        if not self.enabled:
            return False
        dr, _, _ = select.select([sys.stdin], [], [], 0)
        if not dr:
            return False
        ch = sys.stdin.read(1)
        return ch.lower() == "q" or ch == "\x1b"


def parse_workspace(values: list[float] | None) -> list[float] | None:
    if values is None:
        return None
    if len(values) != 6:
        raise ValueError("--workspace expects 6 values: xmin xmax ymin ymax zmin zmax")
    return [float(v) for v in values]


def intrinsics_dict(color_intr, depth_intr) -> dict[str, float]:
    data = color_intr.to_json()
    data["fx"] = float(data["fx"])
    data["fy"] = float(data["fy"])
    data["cx"] = float(data.get("cx", data.get("ppx")))
    data["cy"] = float(data.get("cy", data.get("ppy")))
    data["depth_scale"] = float(depth_intr.depth_scale if depth_intr is not None else 0.001)
    return data


def build_point_cloud(
    rgb: np.ndarray,
    depth: np.ndarray,
    intr: dict[str, float],
    base_T_camera: np.ndarray,
    workspace: list[float] | None,
    min_depth: float,
    max_depth: float,
    stride: int,
    num_points: int,
    sample_method: str,
    voxel_size: float,
) -> np.ndarray:
    camera_cloud = rgbd_to_xyzrgb(
        rgb=rgb,
        depth=depth,
        intr=intr,
        min_depth_m=min_depth,
        max_depth_m=max_depth,
        stride=max(stride, 1),
    )
    base_cloud = transform_xyzrgb(camera_cloud, base_T_camera)
    base_cloud = crop_workspace(base_cloud, workspace)
    return downsample_points(base_cloud, num_points, sample_method, voxel_size).astype(np.float32)


def load_policy(checkpoint: Path, dp3_root: Path, device: str):
    policy, cfg, meta = load_dp3_policy(checkpoint=checkpoint, dp3_root=dp3_root, device=device)
    n_obs_steps = int(cfg.n_obs_steps)
    n_action_steps = int(cfg.n_action_steps)
    pc_shape = list(cfg.shape_meta.obs.point_cloud.shape)
    expected_points = int(pc_shape[0])
    expected_channels = int(pc_shape[1])
    return policy, n_obs_steps, n_action_steps, expected_points, expected_channels, meta


def adapt_point_cloud_shape(pc: np.ndarray, expected_channels: int) -> np.ndarray:
    if pc.shape[1] == expected_channels:
        return pc.astype(np.float32)
    if pc.shape[1] > expected_channels:
        return pc[:, :expected_channels].astype(np.float32)
    raise ValueError(
        f"Live point cloud has {pc.shape[1]} channels, but checkpoint expects "
        f"{expected_channels}. Cannot synthesize missing channels."
    )


def make_action_dict(pred: np.ndarray, observation: dict[str, Any]) -> dict[str, float]:
    """Convert a 6D SO101 action vector to the key style used by this LeRobot install."""
    action: dict[str, float] = {}
    for name, value in zip(MOTOR_ORDER, pred.tolist()):
        dotted = f"{name}.pos"
        if dotted in observation:
            action[dotted] = float(value)
        else:
            action[name] = float(value)
    return action


def clamp_action(pred: np.ndarray, current: np.ndarray, max_delta: float | None) -> np.ndarray:
    if max_delta is None or max_delta <= 0:
        return pred.astype(np.float32)
    lo = current - float(max_delta)
    hi = current + float(max_delta)
    return np.clip(pred, lo, hi).astype(np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--dp3-root",
        type=Path,
        default=Path("3D-Diffusion-Policy-master"),
        help="Path to 3D-Diffusion-Policy-master or its inner 3D-Diffusion-Policy folder.",
    )
    parser.add_argument("--robot.type", dest="robot_type", default="so101_follower")
    parser.add_argument("--robot.port", dest="robot_port", required=True)
    parser.add_argument("--robot.id", dest="robot_id", default="gbh_so101_follower")
    parser.add_argument("--robot-calibrate", action="store_true")

    parser.add_argument("--camera.serial", "--serial", dest="serial", default="135222250415")
    parser.add_argument("--camera.width", "--width", dest="width", type=int, default=640)
    parser.add_argument("--camera.height", "--height", dest="height", type=int, default=480)
    parser.add_argument("--camera.fps", "--fps", dest="camera_fps", type=int, default=30)
    parser.add_argument("--color-format", choices=["rgb8", "bgr8"], default="bgr8")

    parser.add_argument("--extrinsics", type=Path, required=True)
    parser.add_argument("--num-points", type=int, default=8192)
    parser.add_argument("--min-depth", type=float, default=0.15)
    parser.add_argument("--max-depth", type=float, default=1.5)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument(
        "--sample-method",
        choices=["random", "voxel-average"],
        default="random",
        help="How to reduce cropped points to --num-points. Match training export.",
    )
    parser.add_argument(
        "--voxel-size",
        type=float,
        default=0.005,
        help="Voxel edge length in meters for --sample-method voxel-average",
    )
    parser.add_argument(
        "--workspace",
        type=float,
        nargs=6,
        default=None,
        metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
    )

    parser.add_argument("--control-fps", type=float, default=15.0)
    parser.add_argument("--duration-s", type=float, default=30.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--num-inference-steps",
        type=int,
        default=None,
        help="Override DP3 denoising steps at deployment. Lower is faster but may reduce action quality.",
    )
    parser.add_argument(
        "--max-action-delta",
        type=float,
        default=8.0,
        help="Max joint command change per control tick, in the same units as LeRobot state. Use <=0 to disable.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run inference but do not send actions to the robot.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.robot_type != "so101_follower":
        raise ValueError(f"Only so101_follower is supported, got {args.robot_type}")

    workspace = parse_workspace(args.workspace)
    base_T_camera = load_base_T_camera(args.extrinsics)
    policy, n_obs_steps, n_action_steps, expected_points, expected_channels, ckpt_meta = load_policy(
        args.checkpoint, args.dp3_root, args.device
    )
    print(f"Loaded checkpoint: {args.checkpoint}")
    print(f"Checkpoint source/epoch/global_step: {ckpt_meta['source']}/{ckpt_meta['epoch']}/{ckpt_meta['global_step']}")
    print(f"Policy obs/action steps: n_obs_steps={n_obs_steps}, n_action_steps={n_action_steps}")
    print(f"Policy point cloud shape: [{expected_points}, {expected_channels}]")
    if args.num_inference_steps is not None:
        if args.num_inference_steps <= 0:
            raise ValueError("--num-inference-steps must be > 0")
        policy.num_inference_steps = int(args.num_inference_steps)
    print(f"Policy inference steps: {policy.num_inference_steps}")
    print(f"Dry run: {args.dry_run}")
    if args.num_points != expected_points:
        raise ValueError(
            f"--num-points {args.num_points} does not match checkpoint point count "
            f"{expected_points}. Use --num-points {expected_points} for this checkpoint."
        )

    SO101Follower, SO101FollowerConfig = import_so101_follower()
    follower = connect_device(
        SO101Follower,
        SO101FollowerConfig(port=args.robot_port, id=args.robot_id),
        calibrate=args.robot_calibrate,
    )

    pc_hist: deque[np.ndarray] = deque(maxlen=n_obs_steps)
    state_hist: deque[np.ndarray] = deque(maxlen=n_obs_steps)
    period = 1.0 / float(args.control_fps)
    end_time = time.monotonic() + float(args.duration_s)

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
            intr = intrinsics_dict(color_intr, depth_intr)

            print("Running policy. Press q or Esc to stop.")
            with KeyboardStop() as keyboard:
                step = 0
                next_tick = time.monotonic()
                while time.monotonic() < end_time:
                    if keyboard.should_stop():
                        print("Stop key pressed.")
                        break

                    now = time.monotonic()
                    if now < next_tick:
                        time.sleep(next_tick - now)
                    next_tick += period

                    obs = get_follower_observation(follower)
                    state = joint_vector_from_dict(obs)
                    rgb, depth = camera.read_frame()
                    if depth is None:
                        raise RuntimeError("Depth frame is missing; D455 depth must be enabled.")

                    pc = build_point_cloud(
                        rgb=rgb,
                        depth=depth,
                        intr=intr,
                        base_T_camera=base_T_camera,
                        workspace=workspace,
                        min_depth=args.min_depth,
                        max_depth=args.max_depth,
                        stride=args.stride,
                        num_points=args.num_points,
                        sample_method=args.sample_method,
                        voxel_size=args.voxel_size,
                    )
                    pc = adapt_point_cloud_shape(pc, expected_channels)

                    pc_hist.append(pc)
                    state_hist.append(state.astype(np.float32))
                    if len(pc_hist) < n_obs_steps:
                        print(f"warming observation history {len(pc_hist)}/{n_obs_steps}")
                        continue

                    obs_batch = {
                        "point_cloud": torch.from_numpy(np.stack(pc_hist)[None]).to(args.device),
                        "agent_pos": torch.from_numpy(np.stack(state_hist)[None]).to(args.device),
                    }
                    with torch.no_grad():
                        result = policy.predict_action(obs_batch)
                    pred_seq = result["action"][0].detach().cpu().numpy().astype(np.float32)
                    pred = clamp_action(pred_seq[0], state.astype(np.float32), args.max_action_delta)
                    action_dict = make_action_dict(pred, obs)

                    if not args.dry_run:
                        send_follower_action(follower, action_dict)

                    if step % max(int(args.control_fps), 1) == 0:
                        delta = pred - state
                        print(
                            f"step {step:04d} "
                            f"state={np.round(state, 2).tolist()} "
                            f"cmd={np.round(pred, 2).tolist()} "
                            f"delta={np.round(delta, 2).tolist()}"
                        )
                    step += 1
    finally:
        disconnect_device(follower)


if __name__ == "__main__":
    main()
