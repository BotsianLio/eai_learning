from __future__ import annotations

import threading
from dataclasses import dataclass

from PySide6.QtCore import QThread, Signal

from eai_learning.config import CameraConfig


@dataclass(frozen=True)
class StreamProfile:
    width: int
    height: int
    fps: int
    color_formats: tuple[str, ...]

    @property
    def label(self) -> str:
        return f"{self.width}x{self.height} @ {self.fps}fps"


@dataclass(frozen=True)
class RealSenseDeviceInfo:
    serial: str
    name: str
    product_line: str
    profiles: tuple[StreamProfile, ...]

    @property
    def label(self) -> str:
        name = self.name or "Intel RealSense"
        return f"{self.serial} - {name}" if self.serial else name


@dataclass(frozen=True)
class RealSenseScanResult:
    devices: tuple[RealSenseDeviceInfo, ...]
    error: str = ""


class RealSenseService:
    @staticmethod
    def scan_devices() -> RealSenseScanResult:
        try:
            import pyrealsense2 as rs  # type: ignore
        except Exception as exc:
            return RealSenseScanResult(
                devices=(),
                error=(
                    "pyrealsense2 is not available. Install librealsense and "
                    "pyrealsense2 in the Python environment used to launch this GUI."
                )
                + f" Details: {exc}",
            )

        try:
            context = rs.context()
            devices = []
            for device in context.query_devices():
                serial = _device_info(rs, device, rs.camera_info.serial_number)
                name = _device_info(rs, device, rs.camera_info.name)
                product_line = _device_info(rs, device, rs.camera_info.product_line)
                profiles = _scan_stream_profiles(rs, device)
                devices.append(
                    RealSenseDeviceInfo(
                        serial=serial,
                        name=name,
                        product_line=product_line,
                        profiles=profiles,
                    )
                )
            return RealSenseScanResult(devices=tuple(devices))
        except Exception as exc:
            return RealSenseScanResult(devices=(), error=f"RealSense scan failed: {exc}")


class RealSenseCameraThread(QThread):
    frame_ready = Signal(object, object)
    raw_frame_ready = Signal(object, object)
    intrinsics_ready = Signal(object)
    log = Signal(str)
    error = Signal(str)
    started_capture = Signal()
    stopped_capture = Signal()

    def __init__(self, camera_config: CameraConfig, parent=None) -> None:
        super().__init__(parent)
        self.camera_config = camera_config
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        pipeline = None
        started = False
        try:
            import numpy as np  # type: ignore
            import pyrealsense2 as rs  # type: ignore
        except Exception as exc:
            self.error.emit(f"Cannot start RealSense capture: {exc}")
            self.stopped_capture.emit()
            return

        cfg = self.camera_config
        try:
            self.log.emit(f"Starting RealSense {cfg.serial} at {cfg.profile_label}, {cfg.color_format}.")
            pipeline = rs.pipeline()
            config = rs.config()
            if cfg.serial:
                config.enable_device(cfg.serial)
            config.enable_stream(
                rs.stream.color,
                int(cfg.width),
                int(cfg.height),
                getattr(rs.format, cfg.color_format),
                int(cfg.fps),
            )
            config.enable_stream(
                rs.stream.depth,
                int(cfg.width),
                int(cfg.height),
                rs.format.z16,
                int(cfg.fps),
            )
            align = rs.align(rs.stream.color)
            profile = pipeline.start(config)
            started = True
            self.intrinsics_ready.emit(_read_intrinsics(rs, profile))
            self.started_capture.emit()

            for _ in range(10):
                if self._stop_event.is_set():
                    break
                _wait_for_frames(pipeline)

            self.log.emit("RealSense capture is running.")
            while not self._stop_event.is_set():
                try:
                    frames = _wait_for_frames(pipeline)
                    frames = align.process(frames)
                    color_frame = frames.get_color_frame()
                    depth_frame = frames.get_depth_frame()
                    if not color_frame or not depth_frame:
                        self.error.emit("Skipped RealSense frame: missing color or depth data.")
                        continue

                    color = np.asanyarray(color_frame.get_data()).copy()
                    if cfg.color_format == "bgr8":
                        color = color[..., ::-1].copy()
                    depth = np.asanyarray(depth_frame.get_data()).copy()
                    depth_rgb = _colorize_depth(depth, np)
                    self.frame_ready.emit(color, depth_rgb)
                    self.raw_frame_ready.emit(color, depth)
                except Exception as exc:
                    if not self._stop_event.is_set():
                        self.error.emit(f"RealSense frame error: {exc}")
        except Exception as exc:
            self.error.emit(f"RealSense camera failed: {exc}")
        finally:
            if started and pipeline is not None:
                try:
                    pipeline.stop()
                except Exception as exc:
                    self.error.emit(f"RealSense stop warning: {exc}")
            self.log.emit("RealSense capture stopped.")
            self.stopped_capture.emit()


def _device_info(rs, device, info_key) -> str:
    try:
        if device.supports(info_key):
            return str(device.get_info(info_key))
    except Exception:
        pass
    return ""


def _scan_stream_profiles(rs, device) -> tuple[StreamProfile, ...]:
    color_profiles: dict[tuple[int, int, int], set[str]] = {}
    depth_profiles: set[tuple[int, int, int]] = set()

    for sensor in device.query_sensors():
        for profile in sensor.get_stream_profiles():
            try:
                video_profile = profile.as_video_stream_profile()
                stream_type = video_profile.stream_type()
                width = int(video_profile.width())
                height = int(video_profile.height())
                fps = int(video_profile.fps())
                fmt = _format_name(video_profile.format())
            except Exception:
                continue

            key = (width, height, fps)
            if stream_type == rs.stream.color and fmt in {"bgr8", "rgb8"}:
                color_profiles.setdefault(key, set()).add(fmt)
            elif stream_type == rs.stream.depth and fmt == "z16":
                depth_profiles.add(key)

    valid = []
    for key, formats in color_profiles.items():
        if key not in depth_profiles:
            continue
        width, height, fps = key
        valid.append(
            StreamProfile(
                width=width,
                height=height,
                fps=fps,
                color_formats=tuple(sorted(formats)),
            )
        )
    return tuple(sorted(valid, key=_profile_sort_key))


def _profile_sort_key(profile: StreamProfile) -> tuple[int, int, int, int]:
    preferred = 0 if (profile.width, profile.height, profile.fps) == (640, 480, 30) else 1
    pixels = profile.width * profile.height
    return preferred, pixels, profile.fps, profile.width


def _format_name(fmt) -> str:
    text = str(fmt).lower()
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    return text


def _wait_for_frames(pipeline):
    try:
        return pipeline.wait_for_frames(10000)
    except TypeError:
        return pipeline.wait_for_frames()


def _read_intrinsics(rs, profile) -> dict:
    color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
    color_i = color_profile.get_intrinsics()
    color = {
        "width": int(color_i.width),
        "height": int(color_i.height),
        "fx": float(color_i.fx),
        "fy": float(color_i.fy),
        "ppx": float(color_i.ppx),
        "ppy": float(color_i.ppy),
        "coeffs": [float(x) for x in color_i.coeffs],
        "model": str(color_i.model),
    }

    depth = None
    try:
        depth_profile = profile.get_stream(rs.stream.depth).as_video_stream_profile()
        depth_i = depth_profile.get_intrinsics()
        sensor = profile.get_device().first_depth_sensor()
        depth = {
            "width": int(depth_i.width),
            "height": int(depth_i.height),
            "fx": float(depth_i.fx),
            "fy": float(depth_i.fy),
            "ppx": float(depth_i.ppx),
            "ppy": float(depth_i.ppy),
            "coeffs": [float(x) for x in depth_i.coeffs],
            "model": str(depth_i.model),
            "depth_scale": float(sensor.get_depth_scale()),
        }
    except Exception:
        pass

    return {"color": color, "depth": depth}


def _colorize_depth(depth, np):
    depth_f = depth.astype(np.float32)
    valid = depth_f > 0
    if not np.any(valid):
        return np.zeros((*depth.shape[:2], 3), dtype=np.uint8)

    low = float(np.percentile(depth_f[valid], 2))
    high = float(np.percentile(depth_f[valid], 98))
    if high <= low:
        high = low + 1.0

    norm = np.clip((depth_f - low) / (high - low), 0.0, 1.0)
    red = np.clip(1.5 - np.abs(4.0 * norm - 3.0), 0.0, 1.0)
    green = np.clip(1.5 - np.abs(4.0 * norm - 2.0), 0.0, 1.0)
    blue = np.clip(1.5 - np.abs(4.0 * norm - 1.0), 0.0, 1.0)
    rgb = np.stack([red, green, blue], axis=-1)
    rgb[~valid] = 0.0
    return (rgb * 255.0).astype(np.uint8)
