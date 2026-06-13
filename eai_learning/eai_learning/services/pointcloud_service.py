from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Iterable

from PySide6.QtCore import QThread, Signal

from eai_learning.config import CameraConfig, PointCloudConfig, WORKSPACE_ROOT


class PreviewPauseRequest:
    def __init__(self) -> None:
        self.done = threading.Event()
        self.error = ""


class PointCloudThread(QThread):
    log = Signal(str)
    error = Signal(str)
    capture_starting = Signal(object)
    capture_finished = Signal()
    generation_finished = Signal(bool)

    def __init__(self, config: PointCloudConfig, camera_config: CameraConfig, parent=None) -> None:
        super().__init__(parent)
        self.config = config
        self.camera_config = camera_config
        self._stop_event = threading.Event()
        self._current_process: subprocess.Popen[str] | None = None
        self._viewer_process: subprocess.Popen[str] | None = None
        self._viewer_reader_threads: list[threading.Thread] = []

    def stop(self) -> None:
        self._stop_event.set()
        self._terminate_process(self._current_process, "active point-cloud subprocess")
        self.stop_viewer()

    def stop_viewer(self) -> None:
        self._terminate_process(self._viewer_process, "point cloud viewer")
        self._viewer_process = None

    def is_viewer_running(self) -> bool:
        return self._viewer_process is not None and self._viewer_process.poll() is None

    def run(self) -> None:
        success = False
        try:
            paths = _PointCloudPaths(self.config)
            self._validate_inputs(paths)

            if self.config.run_solve_first:
                self.log.emit("Solving eye-to-hand...")
                solve_cmd = [
                    sys.executable,
                    "-u",
                    str(WORKSPACE_ROOT / "solve_eye_to_hand.py"),
                    "--data-dir",
                    str(paths.data_dir),
                    "--method",
                    self.config.solve_method,
                ]
                self._run_blocking(solve_cmd, "eye-to-hand solve")
                if not paths.extrinsics_npy.exists():
                    raise RuntimeError(f"extrinsics file missing after solve: {paths.extrinsics_npy}")
                self.log.emit(f"Saved extrinsics: {_display_path(paths.extrinsics_npy)}")
            else:
                self.log.emit(f"Skipping solve; using extrinsics: {_display_path(paths.extrinsics_npy)}")

            if self._stop_event.is_set():
                return

            self.log.emit("Running point-cloud capture...")
            pause_request = PreviewPauseRequest()
            self.capture_starting.emit(pause_request)
            if not pause_request.done.wait(timeout=10.0):
                raise RuntimeError("timed out waiting for RealSense preview to stop before point-cloud capture")
            if pause_request.error:
                raise RuntimeError(pause_request.error)
            time.sleep(0.5)
            try:
                capture_cmd = [
                    sys.executable,
                    "-u",
                    str(WORKSPACE_ROOT / "test_d455_pointcloud_in_base.py"),
                    "--serial",
                    self.config.camera_serial,
                    "--width",
                    str(self.config.width),
                    "--height",
                    str(self.config.height),
                    "--fps",
                    str(self.config.fps),
                    "--color-format",
                    self.config.color_format,
                    "--extrinsics",
                    str(paths.extrinsics_npy),
                    "--out-dir",
                    str(paths.out_dir),
                    "--min-depth",
                    str(self.config.min_depth),
                    "--max-depth",
                    str(self.config.max_depth),
                    "--stride",
                    str(self.config.stride),
                    "--num-points",
                    str(self.config.num_points),
                ]
                if self.config.workspace_enabled:
                    capture_cmd.extend(["--workspace", *[str(value) for value in self.config.workspace]])
                self._run_blocking(capture_cmd, "point-cloud capture")
            finally:
                self.capture_finished.emit()

            if not paths.pointcloud_npy.exists():
                raise RuntimeError(f"pointcloud_base.npy missing after capture: {paths.pointcloud_npy}")
            self.log.emit(f"Saved {_display_path(paths.pointcloud_npy)}")

            if self._stop_event.is_set():
                return

            self._start_viewer(paths.pointcloud_npy)
            success = True
        except Exception as exc:
            self.error.emit(str(exc))
        finally:
            self._current_process = None
            self.generation_finished.emit(success)

    def _validate_inputs(self, paths: "_PointCloudPaths") -> None:
        if self.config.run_solve_first:
            if not paths.captures_json.exists():
                raise RuntimeError(f"captures.json missing: {paths.captures_json}")
            if not paths.target2cam_json.exists():
                raise RuntimeError(f"target2cam_result.json missing: {paths.target2cam_json}")

            capture_names = _capture_image_names(paths.captures_json)
            if len(capture_names) < 3:
                raise RuntimeError(f"not enough calibration samples: need at least 3 captures, got {len(capture_names)}")

            detection_names = _detection_image_names(paths.target2cam_json)
            matched = sorted(set(capture_names) & set(detection_names))
            if len(matched) < 3:
                raise RuntimeError(
                    "not enough calibration samples with marker detections: "
                    f"need at least 3 matched samples, got {len(matched)}"
                )
        elif not paths.extrinsics_npy.exists():
            raise RuntimeError(f"extrinsics path missing: {paths.extrinsics_npy}")

        if self.config.run_solve_first and not (WORKSPACE_ROOT / "solve_eye_to_hand.py").exists():
            raise RuntimeError("solve_eye_to_hand.py missing from workspace root")
        if not (WORKSPACE_ROOT / "test_d455_pointcloud_in_base.py").exists():
            raise RuntimeError("test_d455_pointcloud_in_base.py missing from workspace root")
        if not (WORKSPACE_ROOT / "visualize_pointcloud_plotly_file.py").exists():
            raise RuntimeError("visualize_pointcloud_plotly_file.py missing from workspace root")

    def _run_blocking(self, cmd: list[str], label: str) -> None:
        if self._stop_event.is_set():
            raise RuntimeError(f"{label} cancelled")
        self.log.emit(f"Running: {_command_for_log(cmd)}")
        proc = subprocess.Popen(
            cmd,
            cwd=str(WORKSPACE_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self._current_process = proc
        assert proc.stdout is not None
        for line in proc.stdout:
            text = line.rstrip()
            if text:
                self.log.emit(text)
            if self._stop_event.is_set():
                self._terminate_process(proc, label)
                raise RuntimeError(f"{label} cancelled")
        code = proc.wait()
        self._current_process = None
        if code != 0:
            raise RuntimeError(f"{label} failed with exit code {code}")

    def _start_viewer(self, pointcloud_path: Path) -> None:
        self.stop_viewer()
        url = f"http://127.0.0.1:{self.config.viewer_port}"
        ready = threading.Event()
        cmd = [
            sys.executable,
            "-u",
            str(WORKSPACE_ROOT / "visualize_pointcloud_plotly_file.py"),
            "--pointcloud",
            str(pointcloud_path),
            "--title",
            self.config.viewer_title,
            "--port",
            str(self.config.viewer_port),
        ]
        self.log.emit("Starting viewer...")
        self.log.emit(f"Running: {_command_for_log(cmd)}")
        self._viewer_process = subprocess.Popen(
            cmd,
            cwd=str(WORKSPACE_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._viewer_reader_threads = [
            self._start_reader(self._viewer_process.stdout, "viewer", ready),
            self._start_reader(self._viewer_process.stderr, "viewer error", ready),
        ]
        if not ready.wait(timeout=3.0):
            self.log.emit("Viewer did not print readiness yet; opening the expected URL anyway.")
        if self._viewer_process.poll() is not None:
            raise RuntimeError(f"point cloud viewer exited early with code {self._viewer_process.returncode}")
        self.log.emit(f"Viewer running at {url}")
        self.log.emit(
            "Point cloud viewer is running. Closing the browser tab does not stop the viewer; "
            "it will be stopped by the app when restarted or closed."
        )
        if not self.config.open_browser:
            self.log.emit(f"Open browser disabled. Open manually: {url}")
            return
        try:
            opened = webbrowser.open(url)
            if opened:
                self.log.emit("Browser opened.")
            else:
                self.log.emit(f"Browser open returned false. Open manually: {url}")
        except Exception as exc:
            self.log.emit(f"Browser open failed: {exc}. Open manually: {url}")

    def _start_reader(self, stream, label: str, ready: threading.Event) -> threading.Thread:
        def read_loop() -> None:
            if stream is None:
                return
            try:
                for line in stream:
                    text = line.rstrip()
                    if not text:
                        continue
                    if "Open this URL" in text or "Running on" in text:
                        ready.set()
                    self.log.emit(f"{label}: {text}")
            except Exception as exc:
                self.log.emit(f"{label} stream ended: {exc}")

        thread = threading.Thread(target=read_loop, daemon=True)
        thread.start()
        return thread

    def _terminate_process(self, proc: subprocess.Popen[str] | None, label: str) -> None:
        if proc is None or proc.poll() is not None:
            return
        self.log.emit(f"Stopping {label}.")
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            self.log.emit(f"{label} did not exit after terminate; killing it.")
            proc.kill()
            proc.wait(timeout=3.0)


class _PointCloudPaths:
    def __init__(self, config: PointCloudConfig) -> None:
        self.data_dir = _resolve_workspace_path(config.data_dir)
        self.out_dir = _resolve_workspace_path(config.out_dir)
        self.captures_json = self.data_dir / "captures.json"
        self.target2cam_json = self.data_dir / "target2cam_result.json"
        self.extrinsics_npy = _resolve_workspace_path(config.extrinsics_path)
        self.pointcloud_npy = self.out_dir / "pointcloud_base.npy"


def _resolve_workspace_path(path: Path) -> Path:
    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    return WORKSPACE_ROOT / path


def _capture_image_names(path: Path) -> list[str]:
    names: list[str] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            if not line.strip():
                continue
            item = json.loads(line)
            if "image" in item:
                names.append(Path(str(item["image"])).name)
    return names


def _detection_image_names(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as fp:
        data = json.load(fp)
    detections = data.get("detections", [])
    if not isinstance(detections, list):
        return []
    return [Path(str(item.get("image", ""))).name for item in detections if item.get("image")]


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(WORKSPACE_ROOT))
    except ValueError:
        return str(path)


def _command_for_log(cmd: Iterable[str]) -> str:
    return " ".join(_quote_arg(part) for part in cmd)


def _quote_arg(value: str) -> str:
    if not value:
        return "''"
    if any(ch.isspace() for ch in value):
        return repr(value)
    return value
