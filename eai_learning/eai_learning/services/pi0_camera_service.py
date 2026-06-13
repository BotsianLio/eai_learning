from __future__ import annotations

import threading
import time

from PySide6.QtCore import QThread, Signal

from eai_learning.services.pi0_common import OpenCVCapture


class OpenCVCameraThread(QThread):
    frame_ready = Signal(object)
    log = Signal(str)
    error = Signal(str)
    stopped_capture = Signal()

    def __init__(self, source: str, width: int = 640, height: int = 480, fps: int = 30, parent=None) -> None:
        super().__init__(parent)
        self.source = source
        self.width = width
        self.height = height
        self.fps = fps
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        try:
            with OpenCVCapture(self.source, self.width, self.height, self.fps) as camera:
                self.log.emit(f"OpenCV gripper camera running from source {self.source}.")
                period = 1.0 / max(float(self.fps), 1.0)
                next_frame = time.monotonic()
                while not self._stop_event.is_set():
                    frame = camera.read_frame()
                    self.frame_ready.emit(frame)
                    next_frame += period
                    while not self._stop_event.is_set():
                        remaining = next_frame - time.monotonic()
                        if remaining <= 0:
                            break
                        time.sleep(min(remaining, 0.01))
        except Exception as exc:
            if not self._stop_event.is_set():
                self.error.emit(f"OpenCV gripper camera failed: {exc}")
        finally:
            self.log.emit("OpenCV gripper camera stopped.")
            self.stopped_capture.emit()
