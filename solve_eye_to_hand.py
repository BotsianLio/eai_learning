#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Solve fixed-camera eye-to-hand calibration.

Inputs:
- captures.json: JSON-lines with `matrix4x4 = base_T_gripper`
- target2cam_result.json: marker/chessboard detections with `transform_matrix = camera_T_target`

For your setup:
- D455 is fixed outside the robot.
- AprilTag marker is mounted on the SO101 follower gripper.

The solver estimates:
- base_T_camera: transform D455 camera-frame points into robot-base frame.

It uses OpenCV `calibrateHandEye` in eye-to-hand form by passing the inverse
robot poses (`gripper_T_base`) as the first input. In this role swap, OpenCV's
returned `cam2gripper` matrix is interpreted as `base_T_camera`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


METHODS = {
    "tsai": cv2.CALIB_HAND_EYE_TSAI,
    "park": cv2.CALIB_HAND_EYE_PARK,
    "horaud": cv2.CALIB_HAND_EYE_HORAUD,
    "andreff": cv2.CALIB_HAND_EYE_ANDREFF,
    "daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def load_captures(path: Path) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            if not line.strip():
                continue
            item = json.loads(line)
            name = Path(item["image"]).name
            T = np.asarray(item["matrix4x4"], dtype=np.float64)
            if T.shape != (4, 4):
                raise ValueError(f"{name}: matrix4x4 shape is {T.shape}, expected (4,4)")
            out[name] = T
    return out


def load_target2cam(path: Path, max_rmse: float | None) -> dict[str, np.ndarray]:
    data = json.load(path.open("r", encoding="utf-8"))
    out: dict[str, np.ndarray] = {}
    for det in data["detections"]:
        if max_rmse is not None and float(det["reproj_rmse_px"]) > max_rmse:
            continue
        name = Path(det["image"]).name
        T = np.asarray(det["transform_matrix"], dtype=np.float64)
        if T.shape != (4, 4):
            raise ValueError(f"{name}: transform_matrix shape is {T.shape}, expected (4,4)")
        out[name] = T
    return out


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def split_rt(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return T[:3, :3].copy(), T[:3, 3].reshape(3, 1).copy()


def rotation_angle(R: np.ndarray) -> float:
    trace = np.trace(R)
    value = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    return float(np.arccos(value))


def average_transform(transforms: Iterable[np.ndarray]) -> np.ndarray:
    transforms = list(transforms)
    if not transforms:
        raise ValueError("cannot average empty transform list")
    # Markley quaternion average for rotations.
    A = np.zeros((4, 4), dtype=np.float64)
    translations = []
    for T in transforms:
        R = T[:3, :3]
        q = rotation_matrix_to_quaternion(R)
        A += np.outer(q, q)
        translations.append(T[:3, 3])
    _, vecs = np.linalg.eigh(A)
    q_avg = vecs[:, -1]
    T_avg = np.eye(4, dtype=np.float64)
    T_avg[:3, :3] = quaternion_to_rotation_matrix(q_avg)
    T_avg[:3, 3] = np.mean(translations, axis=0)
    return T_avg


def rotation_matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    m = np.asarray(R, dtype=np.float64)
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2.0
        q = np.array([
            0.25 * s,
            (m[2, 1] - m[1, 2]) / s,
            (m[0, 2] - m[2, 0]) / s,
            (m[1, 0] - m[0, 1]) / s,
        ])
    else:
        i = int(np.argmax(np.diag(m)))
        if i == 0:
            s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
            q = np.array([
                (m[2, 1] - m[1, 2]) / s,
                0.25 * s,
                (m[0, 1] + m[1, 0]) / s,
                (m[0, 2] + m[2, 0]) / s,
            ])
        elif i == 1:
            s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
            q = np.array([
                (m[0, 2] - m[2, 0]) / s,
                (m[0, 1] + m[1, 0]) / s,
                0.25 * s,
                (m[1, 2] + m[2, 1]) / s,
            ])
        else:
            s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
            q = np.array([
                (m[1, 0] - m[0, 1]) / s,
                (m[0, 2] + m[2, 0]) / s,
                (m[1, 2] + m[2, 1]) / s,
                0.25 * s,
            ])
    return q / np.linalg.norm(q)


def quaternion_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def validate_solution(
    names: list[str],
    base_T_gripper: dict[str, np.ndarray],
    camera_T_target: dict[str, np.ndarray],
    base_T_camera: np.ndarray,
) -> dict:
    # Since the marker is fixed to the gripper:
    # gripper_T_target_i = inv(base_T_gripper_i) @ base_T_camera @ camera_T_target_i
    gripper_T_target = []
    for name in names:
        T = np.linalg.inv(base_T_gripper[name]) @ base_T_camera @ camera_T_target[name]
        gripper_T_target.append(T)

    avg = average_transform(gripper_T_target)
    trans_errors = []
    rot_errors_deg = []
    for T in gripper_T_target:
        delta = np.linalg.inv(avg) @ T
        trans_errors.append(float(np.linalg.norm(delta[:3, 3])))
        rot_errors_deg.append(float(np.degrees(rotation_angle(delta[:3, :3]))))

    return {
        "sample_count": len(names),
        "mean_marker_mount_T_gripper_target": avg.tolist(),
        "translation_error_m": {
            "mean": float(np.mean(trans_errors)),
            "max": float(np.max(trans_errors)),
            "std": float(np.std(trans_errors)),
        },
        "rotation_error_deg": {
            "mean": float(np.mean(rot_errors_deg)),
            "max": float(np.max(rot_errors_deg)),
            "std": float(np.std(rot_errors_deg)),
        },
        "per_sample": [
            {
                "image": name,
                "translation_error_m": trans_errors[i],
                "rotation_error_deg": rot_errors_deg[i],
            }
            for i, name in enumerate(names)
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data_so101_eye_to_hand"))
    parser.add_argument("--captures", type=Path, default=None)
    parser.add_argument("--target2cam", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--method", choices=sorted(METHODS), default="tsai")
    parser.add_argument(
        "--max-rmse",
        type=float,
        default=None,
        help="Ignore marker detections above this reprojection RMSE in pixels.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    captures_path = args.captures or args.data_dir / "captures.json"
    target_path = args.target2cam or args.data_dir / "target2cam_result.json"
    output_path = args.output or args.data_dir / "eye_to_hand_extrinsics.json"

    base_T_gripper = load_captures(captures_path)
    camera_T_target = load_target2cam(target_path, args.max_rmse)
    names = sorted(set(base_T_gripper) & set(camera_T_target))
    if len(names) < 3:
        raise RuntimeError(f"Need at least 3 matched samples, got {len(names)}")

    # Eye-to-hand adaptation for OpenCV calibrateHandEye:
    # use gripper_T_base as first input; returned cam2gripper becomes base_T_camera.
    R_base2gripper = []
    t_base2gripper = []
    R_target2cam = []
    t_target2cam = []
    for name in names:
        gripper_T_base = np.linalg.inv(base_T_gripper[name])
        Rg, tg = split_rt(gripper_T_base)
        Rt, tt = split_rt(camera_T_target[name])
        R_base2gripper.append(Rg)
        t_base2gripper.append(tg)
        R_target2cam.append(Rt)
        t_target2cam.append(tt)

    R_cam2base, t_cam2base = cv2.calibrateHandEye(
        R_base2gripper,
        t_base2gripper,
        R_target2cam,
        t_target2cam,
        method=METHODS[args.method],
    )
    base_T_camera = make_T(R_cam2base, t_cam2base)
    camera_T_base = np.linalg.inv(base_T_camera)

    validation = validate_solution(names, base_T_gripper, camera_T_target, base_T_camera)

    payload = {
        "method": args.method,
        "captures": str(captures_path),
        "target2cam": str(target_path),
        "matched_images": names,
        "base_T_camera": base_T_camera.tolist(),
        "camera_T_base": camera_T_base.tolist(),
        "validation": validation,
        "notes": {
            "base_T_camera": "Use this to transform D455 point cloud XYZ from camera frame into SO101 base frame.",
            "point_transform": "p_base_h = base_T_camera @ p_camera_h",
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)

    np.save(output_path.with_suffix(".base_T_camera.npy"), base_T_camera)
    np.save(output_path.with_suffix(".camera_T_base.npy"), camera_T_base)

    print(f"matched samples: {len(names)}")
    print("base_T_camera:")
    np.set_printoptions(precision=6, suppress=True)
    print(base_T_camera)
    print("validation translation error m:", validation["translation_error_m"])
    print("validation rotation error deg:", validation["rotation_error_deg"])
    print("saved:", output_path)


if __name__ == "__main__":
    main()
