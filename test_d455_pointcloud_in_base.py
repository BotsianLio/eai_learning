#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Capture a D455 RGBD frame and transform its point cloud into SO101 base frame.

This is the first sanity check after eye-to-hand calibration.

Output:
    out_dir/rgb.png
    out_dir/depth.png
    out_dir/pointcloud_camera.npy
    out_dir/pointcloud_base.npy
    out_dir/pointcloud_base.ply

The important transform is `base_T_camera`, from `solve_eye_to_hand.py`:

    p_base_h = base_T_camera @ p_camera_h
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np


def load_optional_cv2():
    try:
        import cv2  # type: ignore

        return cv2
    except Exception:
        return None


def load_base_T_camera(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        T = np.load(path)
    else:
        data = json.load(path.open("r", encoding="utf-8"))
        T = np.asarray(data["base_T_camera"], dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"base_T_camera must be 4x4, got {T.shape}")
    return T


def load_intrinsics(path: Path) -> dict:
    data = json.load(path.open("r", encoding="utf-8"))
    return {
        "width": int(data["width"]),
        "height": int(data["height"]),
        "fx": float(data["fx"]),
        "fy": float(data["fy"]),
        "cx": float(data.get("cx", data.get("ppx"))),
        "cy": float(data.get("cy", data.get("ppy"))),
        "depth_scale": float(data.get("depth_scale", 0.001)),
    }


def save_rgb_png(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2 = load_optional_cv2()
    if cv2 is not None:
        cv2.imwrite(str(path), rgb[..., ::-1])
        return
    from PIL import Image  # type: ignore

    Image.fromarray(rgb.astype(np.uint8), mode="RGB").save(path)


def save_depth_png(path: Path, depth: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2 = load_optional_cv2()
    depth = depth.astype(np.uint16)
    if cv2 is not None:
        cv2.imwrite(str(path), depth)
        return
    from PIL import Image  # type: ignore

    Image.fromarray(depth, mode="I;16").save(path)


def capture_realsense_rgbd(
    serial: str,
    width: int,
    height: int,
    fps: int,
    color_format: str,
    warmup: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    import pyrealsense2 as rs  # type: ignore

    pipeline = rs.pipeline()
    config = rs.config()
    if serial:
        config.enable_device(serial)
    config.enable_stream(rs.stream.color, width, height, getattr(rs.format, color_format), fps)
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    align = rs.align(rs.stream.color)

    profile = pipeline.start(config)
    try:
        for _ in range(max(warmup, 0)):
            pipeline.wait_for_frames()
        frames = pipeline.wait_for_frames()
        frames = align.process(frames)
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if not color_frame or not depth_frame:
            raise RuntimeError("Failed to capture both color and depth frames")

        rgb = np.asanyarray(color_frame.get_data()).copy()
        if color_format == "bgr8":
            rgb = rgb[..., ::-1].copy()
        depth = np.asanyarray(depth_frame.get_data()).copy()

        intr = color_frame.profile.as_video_stream_profile().get_intrinsics()
        depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        intrinsics = {
            "width": int(intr.width),
            "height": int(intr.height),
            "fx": float(intr.fx),
            "fy": float(intr.fy),
            "cx": float(intr.ppx),
            "cy": float(intr.ppy),
            "depth_scale": float(depth_scale),
        }
        return rgb, depth, intrinsics
    finally:
        pipeline.stop()


def load_rgb_depth_files(rgb_path: Path, depth_path: Path) -> tuple[np.ndarray, np.ndarray]:
    cv2 = load_optional_cv2()
    if cv2 is not None:
        bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to load RGB image: {rgb_path}")
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise FileNotFoundError(f"Failed to load depth image: {depth_path}")
        return bgr[..., ::-1].copy(), depth

    from PIL import Image  # type: ignore

    return np.asarray(Image.open(rgb_path).convert("RGB")), np.asarray(Image.open(depth_path))


def rgbd_to_xyzrgb(
    rgb: np.ndarray,
    depth: np.ndarray,
    intr: dict,
    min_depth_m: float,
    max_depth_m: float,
    stride: int,
) -> np.ndarray:
    if depth.ndim == 3:
        depth = depth[..., 0]
    h, w = depth.shape[:2]
    if rgb.shape[:2] != (h, w):
        raise ValueError(f"RGB shape {rgb.shape[:2]} and depth shape {(h, w)} do not match")

    ys, xs = np.mgrid[0:h:stride, 0:w:stride]
    z_raw = depth[ys, xs].astype(np.float32)
    z = z_raw * float(intr["depth_scale"])
    mask = np.isfinite(z) & (z > min_depth_m) & (z < max_depth_m)
    if not np.any(mask):
        return np.zeros((0, 6), dtype=np.float32)

    xs = xs[mask].astype(np.float32)
    ys = ys[mask].astype(np.float32)
    z = z[mask].astype(np.float32)
    x = (xs - float(intr["cx"])) * z / float(intr["fx"])
    y = (ys - float(intr["cy"])) * z / float(intr["fy"])
    colors = rgb[ys.astype(np.int32), xs.astype(np.int32), :3].astype(np.float32)
    return np.column_stack([x, y, z, colors]).astype(np.float32)


def transform_xyzrgb(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    if points.size == 0:
        return points.astype(np.float32)
    xyz = points[:, :3].astype(np.float64)
    xyz_h = np.column_stack([xyz, np.ones(len(xyz), dtype=np.float64)])
    out = points.astype(np.float32).copy()
    out[:, :3] = (T @ xyz_h.T).T[:, :3].astype(np.float32)
    return out


def crop_workspace(points: np.ndarray, workspace: Optional[list[float]]) -> np.ndarray:
    if points.size == 0 or workspace is None:
        return points
    xmin, xmax, ymin, ymax, zmin, zmax = workspace
    xyz = points[:, :3]
    mask = (
        (xyz[:, 0] >= xmin)
        & (xyz[:, 0] <= xmax)
        & (xyz[:, 1] >= ymin)
        & (xyz[:, 1] <= ymax)
        & (xyz[:, 2] >= zmin)
        & (xyz[:, 2] <= zmax)
    )
    return points[mask]


def sample_points(points: np.ndarray, num_points: int) -> np.ndarray:
    if num_points <= 0:
        return points.astype(np.float32)
    if points.shape[0] == 0:
        return np.zeros((num_points, 6), dtype=np.float32)
    if points.shape[0] >= num_points:
        idx = np.random.choice(points.shape[0], num_points, replace=False)
    else:
        idx = np.random.choice(points.shape[0], num_points, replace=True)
    return points[idx].astype(np.float32)


def voxel_average_points(points: np.ndarray, voxel_size: float) -> np.ndarray:
    if points.size == 0:
        return points.astype(np.float32)
    if voxel_size <= 0:
        raise ValueError("--voxel-size must be > 0 when using voxel-average sampling")

    xyz = points[:, :3].astype(np.float64)
    voxel_idx = np.floor(xyz / float(voxel_size)).astype(np.int64)
    _, inverse = np.unique(voxel_idx, axis=0, return_inverse=True)

    out = np.zeros((inverse.max() + 1, points.shape[1]), dtype=np.float64)
    np.add.at(out, inverse, points.astype(np.float64))
    counts = np.bincount(inverse).astype(np.float64).reshape(-1, 1)
    return (out / counts).astype(np.float32)


def downsample_points(
    points: np.ndarray,
    num_points: int,
    method: str = "random",
    voxel_size: float = 0.005,
) -> np.ndarray:
    if method == "random":
        return sample_points(points, num_points)
    if method == "voxel-average":
        averaged = voxel_average_points(points, voxel_size)
        return sample_points(averaged, num_points)
    raise ValueError(f"unknown point sampling method: {method}")


def write_ply(path: Path, points: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pts = points[:, :3]
    rgb = np.clip(points[:, 3:6], 0, 255).astype(np.uint8)
    with path.open("w", encoding="ascii") as fp:
        fp.write("ply\n")
        fp.write("format ascii 1.0\n")
        fp.write(f"element vertex {len(points)}\n")
        fp.write("property float x\nproperty float y\nproperty float z\n")
        fp.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        fp.write("end_header\n")
        for p, c in zip(pts, rgb):
            fp.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])}\n")


def parse_workspace(values: Optional[list[float]]) -> Optional[list[float]]:
    if values is None:
        return None
    if len(values) != 6:
        raise ValueError("--workspace expects 6 values: xmin xmax ymin ymax zmin zmax")
    return [float(v) for v in values]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", default="135222250415")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--color-format", choices=["rgb8", "bgr8"], default="bgr8")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rgb", type=Path, default=None, help="Optional RGB PNG instead of live capture")
    parser.add_argument("--depth", type=Path, default=None, help="Optional depth PNG instead of live capture")
    parser.add_argument(
        "--intrinsics",
        type=Path,
        default=Path("data_so101_eye_to_hand/intrinsics/realsense_color.json"),
    )
    parser.add_argument(
        "--extrinsics",
        type=Path,
        default=Path("data_so101_eye_to_hand/eye_to_hand_extrinsics.base_T_camera.npy"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("pointcloud_debug"))
    parser.add_argument("--min-depth", type=float, default=0.15)
    parser.add_argument("--max-depth", type=float, default=1.5)
    parser.add_argument("--stride", type=int, default=2, help="Pixel stride before point generation")
    parser.add_argument("--num-points", type=int, default=8192)
    parser.add_argument(
        "--sample-method",
        choices=["random", "voxel-average"],
        default="random",
        help="How to reduce cropped points to --num-points",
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
        help="Optional crop in SO101 base frame, meters",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    base_T_camera = load_base_T_camera(args.extrinsics)

    if args.rgb is not None or args.depth is not None:
        if args.rgb is None or args.depth is None:
            raise ValueError("--rgb and --depth must be provided together")
        rgb, depth = load_rgb_depth_files(args.rgb, args.depth)
        intr = load_intrinsics(args.intrinsics)
    else:
        rgb, depth, intr = capture_realsense_rgbd(
            serial=args.serial,
            width=args.width,
            height=args.height,
            fps=args.fps,
            color_format=args.color_format,
            warmup=args.warmup,
        )
        # Save live capture intrinsics with actual depth scale.
        with (args.out_dir / "live_intrinsics.json").open("w", encoding="utf-8") as fp:
            json.dump(intr, fp, indent=2)

    save_rgb_png(args.out_dir / "rgb.png", rgb)
    save_depth_png(args.out_dir / "depth.png", depth)

    camera_cloud = rgbd_to_xyzrgb(
        rgb=rgb,
        depth=depth,
        intr=intr,
        min_depth_m=args.min_depth,
        max_depth_m=args.max_depth,
        stride=max(args.stride, 1),
    )
    base_cloud = transform_xyzrgb(camera_cloud, base_T_camera)
    base_cloud = crop_workspace(base_cloud, parse_workspace(args.workspace))
    base_cloud = downsample_points(base_cloud, args.num_points, args.sample_method, args.voxel_size)

    np.save(args.out_dir / "pointcloud_camera.npy", camera_cloud.astype(np.float32))
    np.save(args.out_dir / "pointcloud_base.npy", base_cloud.astype(np.float32))
    write_ply(args.out_dir / "pointcloud_base.ply", base_cloud)

    print("camera cloud:", camera_cloud.shape)
    print("base cloud:", base_cloud.shape)
    if base_cloud.size:
        mins = base_cloud[:, :3].min(axis=0)
        maxs = base_cloud[:, :3].max(axis=0)
        print("base xyz min:", mins)
        print("base xyz max:", maxs)
    print("saved to:", args.out_dir)


if __name__ == "__main__":
    main()
