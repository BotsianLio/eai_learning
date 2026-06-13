#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export raw SO101 RGBD episodes to a DP3-style point-cloud Zarr dataset.

Output structure:
    dp3_dataset.zarr/
      data/point_cloud      (T, N, 6) float32, XYZRGB in SO101 base frame
      data/state            (T, D) float32
      data/action           (T, D) float32
      meta/episode_ends     (E,) int64

This is the common dataset shape used by many DP3 / 3D Diffusion Policy
training pipelines. If your local DP3 fork expects different key names, keep
this script as the conversion point.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import h5py
import numpy as np

from test_d455_pointcloud_in_base import (
    crop_workspace,
    downsample_points,
    rgbd_to_xyzrgb,
    transform_xyzrgb,
)


def load_base_T_camera(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path).astype(np.float64)
    data = json.load(path.open("r", encoding="utf-8"))
    return np.asarray(data["base_T_camera"], dtype=np.float64)


def parse_intrinsics(h5: h5py.File) -> dict:
    if "intrinsics_json" in h5.attrs:
        data = json.loads(h5.attrs["intrinsics_json"])
        return {
            "fx": float(data["fx"]),
            "fy": float(data["fy"]),
            "cx": float(data.get("cx", data.get("ppx"))),
            "cy": float(data.get("cy", data.get("ppy"))),
            "depth_scale": float(data["depth_scale"]),
        }
    raise KeyError("Raw HDF5 episode is missing intrinsics_json attrs")


def parse_workspace(values: list[float] | None) -> list[float] | None:
    if values is None:
        return None
    if len(values) != 6:
        raise ValueError("--workspace expects 6 values: xmin xmax ymin ymax zmin zmax")
    return [float(v) for v in values]


def episode_paths(raw_dir: Path) -> list[Path]:
    paths = sorted(raw_dir.glob("episode_*.hdf5"))
    if not paths:
        raise FileNotFoundError(f"No episode_*.hdf5 files found in {raw_dir}")
    return paths


def convert_episode(
    path: Path,
    base_T_camera: np.ndarray,
    workspace: list[float] | None,
    num_points: int,
    sample_method: str,
    voxel_size: float,
    min_depth: float,
    max_depth: float,
    stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as f:
        rgb = f["camera/rgb"][...]
        depth = f["camera/depth"][...]
        state = f["robot/state"][...].astype(np.float32)
        action = f["robot/action"][...].astype(np.float32)
        intr = parse_intrinsics(f)

    pcs = []
    for i in range(rgb.shape[0]):
        camera_cloud = rgbd_to_xyzrgb(
            rgb=rgb[i],
            depth=depth[i],
            intr=intr,
            min_depth_m=min_depth,
            max_depth_m=max_depth,
            stride=stride,
        )
        base_cloud = transform_xyzrgb(camera_cloud, base_T_camera)
        base_cloud = crop_workspace(base_cloud, workspace)
        base_cloud = downsample_points(base_cloud, num_points, sample_method, voxel_size)
        pcs.append(base_cloud.astype(np.float32))

    return np.stack(pcs).astype(np.float32), state, action


def write_zarr(
    output: Path,
    point_cloud: np.ndarray,
    state: np.ndarray,
    action: np.ndarray,
    episode_ends: np.ndarray,
    overwrite: bool,
) -> None:
    import zarr

    if output.exists():
        if not overwrite:
            raise FileExistsError(f"{output} exists; pass --overwrite to replace it")
        shutil.rmtree(output)

    # DP3's ReplayBuffer is written against zarr 2.x and expects .zgroup/.zarray
    # metadata. Newer zarr defaults to zarr v3 metadata (zarr.json), which zarr
    # 2.x cannot open, so force v2 when the installed zarr supports the option.
    try:
        root = zarr.open_group(str(output), mode="w", zarr_format=2)
    except TypeError:
        root = zarr.open_group(str(output), mode="w")
    data = root.create_group("data")
    meta = root.create_group("meta")

    def put(group, name, array, chunks, dtype):
        if hasattr(group, "create_dataset"):
            try:
                return group.create_dataset(name, data=array, chunks=chunks, dtype=dtype)
            except TypeError:
                return group.create_dataset(name, shape=array.shape, chunks=chunks, dtype=dtype, data=array)
        if hasattr(group, "create_array"):
            return group.create_array(name, data=array, chunks=chunks)
        raise AttributeError("Zarr group has neither create_dataset nor create_array")

    chunks_pc = (min(100, point_cloud.shape[0]), point_cloud.shape[1], point_cloud.shape[2])
    put(data, "point_cloud", point_cloud, chunks_pc, "float32")
    put(data, "state", state, (min(100, state.shape[0]), state.shape[1]), "float32")
    put(data, "action", action, (min(100, action.shape[0]), action.shape[1]), "float32")
    put(meta, "episode_ends", episode_ends.astype(np.int64), (episode_ends.shape[0],), "int64")

    # Some zarr versions omit empty .zattrs files. DP3 normally only needs
    # .zgroup/.zarray, but writing explicit empty attrs keeps the output closer
    # to classic zarr-v2 datasets and avoids brittle downstream file checks.
    for rel in (
        ".",
        "data",
        "meta",
        "data/point_cloud",
        "data/state",
        "data/action",
        "meta/episode_ends",
    ):
        attrs_path = output / rel / ".zattrs"
        if not attrs_path.exists():
            attrs_path.write_text("{}\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("raw_so101_rgbd_demos"))
    parser.add_argument("--output", type=Path, default=Path("dp3_so101_pointcloud.zarr"))
    parser.add_argument(
        "--extrinsics",
        type=Path,
        default=Path("data_so101_eye_to_hand/eye_to_hand_extrinsics.base_T_camera.npy"),
    )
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
    parser.add_argument("--min-depth", type=float, default=0.15)
    parser.add_argument("--max-depth", type=float, default=1.5)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument(
        "--workspace",
        type=float,
        nargs=6,
        default=None,
        metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
        help="Crop in SO101 base frame, meters. Use this to remove door/background clusters.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_T_camera = load_base_T_camera(args.extrinsics)
    workspace = parse_workspace(args.workspace)

    pcs_all = []
    states_all = []
    actions_all = []
    ends = []
    total = 0
    for path in episode_paths(args.raw_dir):
        pcs, state, action = convert_episode(
            path=path,
            base_T_camera=base_T_camera,
            workspace=workspace,
            num_points=args.num_points,
            sample_method=args.sample_method,
            voxel_size=args.voxel_size,
            min_depth=args.min_depth,
            max_depth=args.max_depth,
            stride=max(args.stride, 1),
        )
        pcs_all.append(pcs)
        states_all.append(state)
        actions_all.append(action)
        total += pcs.shape[0]
        ends.append(total)
        print(f"{path.name}: {pcs.shape[0]} frames")

    point_cloud = np.concatenate(pcs_all, axis=0).astype(np.float32)
    state = np.concatenate(states_all, axis=0).astype(np.float32)
    action = np.concatenate(actions_all, axis=0).astype(np.float32)
    episode_ends = np.asarray(ends, dtype=np.int64)

    write_zarr(args.output, point_cloud, state, action, episode_ends, args.overwrite)
    print("saved:", args.output)
    print("point_cloud:", point_cloud.shape)
    print("state:", state.shape)
    print("action:", action.shape)
    print("episode_ends:", episode_ends)


if __name__ == "__main__":
    main()
