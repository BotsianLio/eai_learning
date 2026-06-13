#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Estimate marker-to-camera transforms from ArUco/AprilTag-style markers.

This is the marker equivalent of `world2cam_chess.py`. It reads images,
detects one square fiducial marker, estimates `target -> camera`, and writes
`target2cam_result.json` in the same shape used by the hand-eye scripts.

Use `--dictionary auto` first if you do not know the marker family.
You must provide the real marker side length in meters. Measure the printed
black marker square, not the white paper/cardboard around it.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

import cv2
import cv2.aruco as aruco
import numpy as np


AUTO_DICTIONARIES = [
    "DICT_4X4_50",
    "DICT_4X4_100",
    "DICT_4X4_250",
    "DICT_4X4_1000",
    "DICT_5X5_50",
    "DICT_5X5_100",
    "DICT_5X5_250",
    "DICT_5X5_1000",
    "DICT_6X6_50",
    "DICT_6X6_100",
    "DICT_6X6_250",
    "DICT_6X6_1000",
    "DICT_7X7_50",
    "DICT_7X7_100",
    "DICT_7X7_250",
    "DICT_7X7_1000",
    "DICT_ARUCO_ORIGINAL",
    "DICT_APRILTAG_16h5",
    "DICT_APRILTAG_25h9",
    "DICT_APRILTAG_36h10",
    "DICT_APRILTAG_36h11",
]


CAMERA_MODELS = {
    "D455_640x480": {
        "camera_matrix": np.array(
            [[386.3628, 0.0, 322.0486], [0.0, 385.7769, 244.3092], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        ),
        "dist_coeffs": np.array([-0.0546432, 0.0645082, -0.000162791, 0.000968451, -0.0208914]),
    },
}


@dataclass
class Detection:
    image_name: str
    marker_id: int
    dictionary: str
    rvec: np.ndarray
    tvec: np.ndarray
    rotation: np.ndarray
    reproj_rmse_px: float
    per_corner_errors_px: np.ndarray

    @property
    def transform(self) -> np.ndarray:
        T = np.eye(4, dtype=float)
        T[:3, :3] = self.rotation
        T[:3, 3] = self.tvec.reshape(3)
        return T


def rotation_matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    m = np.asarray(R, dtype=float)
    trace = np.trace(m)
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    else:
        idx = np.argmax(np.diag(m))
        if idx == 0:
            s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
            w = (m[2, 1] - m[1, 2]) / s
            x = 0.25 * s
            y = (m[0, 1] + m[1, 0]) / s
            z = (m[0, 2] + m[2, 0]) / s
        elif idx == 1:
            s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
            w = (m[0, 2] - m[2, 0]) / s
            x = (m[0, 1] + m[1, 0]) / s
            y = 0.25 * s
            z = (m[1, 2] + m[2, 1]) / s
        else:
            s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
            w = (m[1, 0] - m[0, 1]) / s
            x = (m[0, 2] + m[2, 0]) / s
            y = (m[1, 2] + m[2, 1]) / s
            z = 0.25 * s
    quat = np.array([w, x, y, z], dtype=float)
    quat /= np.linalg.norm(quat)
    return quat


def quaternion_to_rotation_matrix(quat: Sequence[float]) -> np.ndarray:
    q = np.asarray(quat, dtype=float)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y**2 + z**2), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x**2 + z**2), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x**2 + y**2)],
        ]
    )


def average_rotations(rotations: Iterable[np.ndarray]) -> np.ndarray:
    quats = np.array([rotation_matrix_to_quaternion(R) for R in rotations])
    accumulator = np.zeros((4, 4), dtype=float)
    for q in quats:
        accumulator += np.outer(q, q)
    _, eigenvectors = np.linalg.eigh(accumulator)
    return quaternion_to_rotation_matrix(eigenvectors[:, -1])


def load_intrinsics(path: Optional[Path], camera_model: str) -> tuple[np.ndarray, np.ndarray]:
    if path is None:
        preset = CAMERA_MODELS[camera_model]
        return preset["camera_matrix"].copy(), preset["dist_coeffs"].copy()

    with path.open("r", encoding="utf-8") as fp:
        data = json.load(fp)

    if isinstance(data, list):
        arr = np.asarray(data, dtype=float)
        if arr.shape != (3, 3):
            raise ValueError(f"Intrinsic matrix JSON must be 3x3, got {arr.shape}")
        return arr, np.zeros(5, dtype=float)

    if "camera_matrix" in data:
        K = np.asarray(data["camera_matrix"], dtype=float).reshape(3, 3)
    elif {"fx", "fy"}.issubset(data):
        cx = data.get("cx", data.get("ppx"))
        cy = data.get("cy", data.get("ppy"))
        K = np.array([[data["fx"], 0.0, cx], [0.0, data["fy"], cy], [0.0, 0.0, 1.0]], dtype=float)
    else:
        raise ValueError(f"Cannot parse intrinsics from {path}")

    dist = data.get("dist_coeffs", data.get("coeffs", [0, 0, 0, 0, 0]))
    dist = np.asarray(dist, dtype=float).reshape(-1)
    if dist.size < 5:
        dist = np.pad(dist, (0, 5 - dist.size))
    return K, dist


def marker_object_points(marker_size_m: float) -> np.ndarray:
    s = marker_size_m / 2.0
    # ArUco corner order: top-left, top-right, bottom-right, bottom-left.
    return np.array(
        [
            [-s, s, 0.0],
            [s, s, 0.0],
            [s, -s, 0.0],
            [-s, -s, 0.0],
        ],
        dtype=np.float32,
    )


def project_points(
    obj_points: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> np.ndarray:
    projected, _ = cv2.projectPoints(obj_points, rvec, tvec, camera_matrix, dist_coeffs)
    return projected.reshape(-1, 2)


def compute_reprojection_error(
    obj_points: np.ndarray,
    image_corners: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    projected = project_points(obj_points, rvec, tvec, camera_matrix, dist_coeffs)
    detected = image_corners.reshape(-1, 2)
    per_corner = np.linalg.norm(projected - detected, axis=1)
    rmse = float(np.sqrt(np.mean(per_corner**2)))
    return rmse, per_corner, projected


def get_dictionary(name: str):
    if not name.startswith("DICT_"):
        name = f"DICT_{name}"
    if not hasattr(aruco, name):
        raise ValueError(f"Unknown ArUco dictionary: {name}")
    return name, aruco.getPredefinedDictionary(getattr(aruco, name))


def detect_with_dictionary(gray: np.ndarray, dictionary_name: str):
    resolved_name, dictionary = get_dictionary(dictionary_name)
    params = aruco.DetectorParameters()
    if hasattr(aruco, "ArucoDetector"):
        detector = aruco.ArucoDetector(dictionary, params)
        corners, ids, rejected = detector.detectMarkers(gray)
    else:
        corners, ids, rejected = aruco.detectMarkers(gray, dictionary, parameters=params)
    return resolved_name, corners, ids, rejected


def detect_marker(
    image: np.ndarray,
    dictionary_name: str,
) -> tuple[str, np.ndarray, int]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    names = AUTO_DICTIONARIES if dictionary_name == "auto" else [dictionary_name]
    best = None
    for name in names:
        if not hasattr(aruco, name if name.startswith("DICT_") else f"DICT_{name}"):
            continue
        resolved, corners, ids, _ = detect_with_dictionary(gray, name)
        if ids is None or len(ids) == 0:
            continue
        # Prefer largest marker in the image.
        areas = [cv2.contourArea(c.reshape(-1, 2).astype(np.float32)) for c in corners]
        idx = int(np.argmax(areas))
        candidate = (areas[idx], resolved, corners[idx].reshape(4, 2), int(ids[idx][0]))
        if best is None or candidate[0] > best[0]:
            best = candidate

    if best is None:
        raise RuntimeError("No marker detected")
    _, resolved, corner, marker_id = best
    return resolved, corner.astype(np.float32), marker_id


def detect_pose(
    image_path: Path,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    marker_size_m: float,
    dictionary_name: str,
    annotate: bool,
) -> tuple[Detection, Optional[np.ndarray]]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Failed to load image: {image_path}")

    dictionary, corners, marker_id = detect_marker(image, dictionary_name)
    obj = marker_object_points(marker_size_m)
    image_pts = corners.reshape(-1, 1, 2)

    flags = cv2.SOLVEPNP_IPPE_SQUARE if hasattr(cv2, "SOLVEPNP_IPPE_SQUARE") else cv2.SOLVEPNP_ITERATIVE
    success, rvec, tvec = cv2.solvePnP(obj, image_pts, camera_matrix, dist_coeffs, flags=flags)
    if not success:
        raise RuntimeError(f"solvePnP failed for {image_path.name}")
    rotation, _ = cv2.Rodrigues(rvec)
    rmse, per_corner, projected = compute_reprojection_error(
        obj, corners, rvec, tvec, camera_matrix, dist_coeffs
    )

    vis = None
    if annotate:
        vis = image.copy()
        aruco.drawDetectedMarkers(vis, [corners.reshape(1, 4, 2)], np.array([[marker_id]], dtype=np.int32))
        cv2.drawFrameAxes(vis, camera_matrix, dist_coeffs, rvec, tvec, marker_size_m * 0.5)
        for detected, reproj in zip(corners.reshape(-1, 2), projected):
            d = tuple(np.round(detected).astype(int))
            p = tuple(np.round(reproj).astype(int))
            cv2.circle(vis, d, 4, (0, 255, 0), -1)
            cv2.circle(vis, p, 4, (255, 0, 0), 1)
            cv2.line(vis, d, p, (128, 128, 128), 1)
        text = f"{dictionary} id={marker_id} t={tvec.reshape(3)} RMSE={rmse:.3f}px"
        cv2.putText(vis, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 2)

    return (
        Detection(
            image_name=image_path.name,
            marker_id=marker_id,
            dictionary=dictionary,
            rvec=rvec.reshape(3),
            tvec=tvec.reshape(3),
            rotation=rotation,
            reproj_rmse_px=rmse,
            per_corner_errors_px=per_corner,
        ),
        vis,
    )


def save_results(detections: list[Detection], output_path: Path, meta: dict) -> None:
    aggregate_rotation = average_rotations([d.rotation for d in detections])
    aggregate_translation = np.mean([d.tvec for d in detections], axis=0)

    aggregate_transform = np.eye(4, dtype=float)
    aggregate_transform[:3, :3] = aggregate_rotation
    aggregate_transform[:3, 3] = aggregate_translation

    payload = {
        **meta,
        "detections": [
            {
                "image": d.image_name,
                "marker_id": d.marker_id,
                "dictionary": d.dictionary,
                "rvec": d.rvec.tolist(),
                "tvec_m": d.tvec.tolist(),
                "rotation_matrix": d.rotation.tolist(),
                "reproj_rmse_px": d.reproj_rmse_px,
                "per_corner_errors_px": d.per_corner_errors_px.tolist(),
                "transform_matrix": d.transform.tolist(),
            }
            for d in detections
        ],
        "aggregate": {
            "rotation_matrix": aggregate_rotation.tolist(),
            "translation_m": aggregate_translation.tolist(),
            "transform_matrix": aggregate_transform.tolist(),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)

    print("Saved results to", output_path)
    print("Aggregate target->cam transform:")
    np.set_printoptions(precision=6, suppress=True)
    print(aggregate_transform)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--marker-size", type=float, required=True, help="Marker side length in meters")
    parser.add_argument(
        "--dictionary",
        default="auto",
        help="ArUco/AprilTag dictionary, e.g. DICT_4X4_50, DICT_APRILTAG_36h11, or auto",
    )
    parser.add_argument("--intrinsic", type=Path, default=None)
    parser.add_argument("--camera-model", choices=sorted(CAMERA_MODELS.keys()), default="D455_640x480")
    parser.add_argument("--save-vis-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {args.image_dir}")
    image_paths = sorted(
        p for p in args.image_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found in {args.image_dir}")

    camera_matrix, dist_coeffs = load_intrinsics(args.intrinsic, args.camera_model)
    if args.save_vis_dir:
        args.save_vis_dir.mkdir(parents=True, exist_ok=True)

    detections: list[Detection] = []
    need_vis = args.save_vis_dir is not None
    for path in image_paths:
        try:
            det, vis = detect_pose(
                path,
                camera_matrix,
                dist_coeffs,
                args.marker_size,
                args.dictionary,
                annotate=need_vis,
            )
        except Exception as exc:
            print(f"[WARN] Failed on {path.name}: {exc}")
            continue
        detections.append(det)
        print(
            f"{path.name} -> {det.dictionary} id={det.marker_id}, "
            f"t={det.tvec}, RMSE={det.reproj_rmse_px:.3f}px"
        )
        if vis is not None and args.save_vis_dir:
            vis_path = args.save_vis_dir / f"{path.stem}_vis.png"
            cv2.imwrite(str(vis_path), vis)

    if not detections:
        raise RuntimeError("No valid marker detections were produced.")

    dictionaries = sorted(set(d.dictionary for d in detections))
    meta = {
        "image_dir": str(args.image_dir),
        "marker_size_m": args.marker_size,
        "dictionary_request": args.dictionary,
        "dictionaries_detected": dictionaries,
        "camera_matrix": camera_matrix.tolist(),
        "dist_coeffs": dist_coeffs.tolist(),
    }
    save_results(detections, args.output, meta)


if __name__ == "__main__":
    main()
