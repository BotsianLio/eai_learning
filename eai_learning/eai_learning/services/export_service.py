from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path
from typing import Iterable

from PySide6.QtCore import QThread, Signal

from eai_learning.config import ExportConfig, WORKSPACE_ROOT


class ExportThread(QThread):
    log = Signal(str)
    error = Signal(str)
    export_finished = Signal(bool, str)

    def __init__(self, config: ExportConfig, parent=None) -> None:
        super().__init__(parent)
        self.config = config
        self._stop_event = threading.Event()
        self._current_process: subprocess.Popen[str] | None = None

    def stop(self) -> None:
        self._stop_event.set()
        self._terminate_process(self._current_process, "export subprocess")

    def run(self) -> None:
        success = False
        output_text = ""
        try:
            paths = _ExportPaths(self.config)
            self._validate_inputs(paths)

            self.log.emit(f"Raw RGBD dir: {paths.raw_dir}")
            self.log.emit(f"Output zarr: {paths.output_zarr_path}")
            self.log.emit(f"Extrinsics: {paths.extrinsics_path}")
            self.log.emit(f"Num points: {self.config.num_points}")
            self.log.emit(f"Stride: {self.config.stride}")
            self.log.emit(f"Sample method: {self.config.sample_method}")
            self.log.emit("Running export...")

            cmd = build_export_command(self.config)
            self._run_blocking(cmd, "export")
            if not paths.output_zarr_path.exists():
                raise RuntimeError(f"export completed but output zarr path is missing: {paths.output_zarr_path}")
            self.log.emit("Export finished successfully.")
            self.log.emit(f"Saved DP3 zarr dataset: {paths.output_zarr_path}")
            success = True
            output_text = str(paths.output_zarr_path)
        except Exception as exc:
            output_text = str(exc)
            self.error.emit(output_text)
        finally:
            self._current_process = None
            self.export_finished.emit(success, output_text)

    def _validate_inputs(self, paths: "_ExportPaths") -> None:
        if not (WORKSPACE_ROOT / "export_dp3_from_raw_rgbd.py").exists():
            raise RuntimeError("export_dp3_from_raw_rgbd.py missing from workspace root")
        if not paths.raw_dir.exists():
            raise RuntimeError(f"Raw RGBD dir does not exist: {paths.raw_dir}")
        if not paths.raw_dir.is_dir():
            raise RuntimeError(f"Raw RGBD path is not a directory: {paths.raw_dir}")
        if not list(paths.raw_dir.glob("episode_*.hdf5")):
            raise RuntimeError(f"No episode_*.hdf5 files found in Raw RGBD dir: {paths.raw_dir}")
        if not paths.extrinsics_path.exists():
            raise RuntimeError(f"Extrinsics path does not exist: {paths.extrinsics_path}")
        if paths.output_zarr_path.exists() and not self.config.overwrite:
            raise RuntimeError(f"Output zarr path already exists and Overwrite is off: {paths.output_zarr_path}")
        paths.output_zarr_path.parent.mkdir(parents=True, exist_ok=True)
        if self.config.num_points <= 0:
            raise RuntimeError("Num points must be greater than 0.")
        if self.config.stride < 1:
            raise RuntimeError("Stride must be at least 1.")
        if self.config.min_depth <= 0:
            raise RuntimeError("Min depth must be greater than 0.")
        if self.config.max_depth <= self.config.min_depth:
            raise RuntimeError("Max depth must be greater than min depth.")
        if self.config.sample_method not in {"random", "voxel-average"}:
            raise RuntimeError("Sample method must be random or voxel-average.")
        if self.config.voxel_size <= 0:
            raise RuntimeError("Voxel size must be greater than 0.")
        if self.config.workspace_enabled:
            xmin, xmax, ymin, ymax, zmin, zmax = self.config.workspace
            if xmin >= xmax or ymin >= ymax or zmin >= zmax:
                raise RuntimeError("Workspace crop bounds must satisfy xmin < xmax, ymin < ymax, and zmin < zmax.")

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
        tail: list[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            text = line.rstrip()
            if text:
                self.log.emit(text)
                tail.append(text)
                tail = tail[-12:]
            if self._stop_event.is_set():
                self._terminate_process(proc, label)
                raise RuntimeError(f"{label} cancelled")
        code = proc.wait()
        self._current_process = None
        if code != 0:
            detail = "\n".join(tail)
            self.log.emit(f"{label} failed with exit code {code}.")
            raise RuntimeError(f"{label} failed with exit code {code}. Last output:\n{detail}")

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


def build_export_command(config: ExportConfig) -> list[str]:
    paths = _ExportPaths(config)
    cmd = [
        sys.executable,
        "-u",
        str(WORKSPACE_ROOT / "export_dp3_from_raw_rgbd.py"),
        "--raw-dir",
        str(paths.raw_dir),
        "--output",
        str(paths.output_zarr_path),
        "--extrinsics",
        str(paths.extrinsics_path),
        "--num-points",
        str(config.num_points),
        "--stride",
        str(config.stride),
        "--min-depth",
        str(config.min_depth),
        "--max-depth",
        str(config.max_depth),
        "--sample-method",
        config.sample_method,
        "--voxel-size",
        str(config.voxel_size),
    ]
    if config.workspace_enabled:
        cmd.extend(["--workspace", *[str(value) for value in config.workspace]])
    if config.overwrite:
        cmd.append("--overwrite")
    return cmd


class _ExportPaths:
    def __init__(self, config: ExportConfig) -> None:
        self.raw_dir = _resolve_workspace_path(config.raw_dir)
        self.output_zarr_path = _resolve_workspace_path(config.output_zarr_path)
        self.extrinsics_path = _resolve_workspace_path(config.extrinsics_path)


def _resolve_workspace_path(path: Path) -> Path:
    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    return WORKSPACE_ROOT / path


def _command_for_log(cmd: Iterable[str]) -> str:
    return " ".join(_quote_arg(part) for part in cmd)


def _quote_arg(value: str) -> str:
    if not value:
        return "''"
    if any(ch.isspace() for ch in value):
        return repr(value)
    return value
