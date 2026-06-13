from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Slot
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout


class _ScaledImageLabel(QLabel):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._pixmap: QPixmap | None = None
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(360, 260)
        self.setStyleSheet("background: #0b1020; border-radius: 6px;")

    def set_source_pixmap(self, pixmap: QPixmap) -> None:
        self._pixmap = pixmap
        self._update_scaled_pixmap()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_scaled_pixmap()

    def _update_scaled_pixmap(self) -> None:
        if self._pixmap is None or self.width() <= 0 or self.height() <= 0:
            return
        scaled = self._pixmap.scaled(
            self.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.setPixmap(scaled)


class VideoPanel(QFrame):
    def __init__(self, title: str, parent=None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.NoFrame)
        self.title = QLabel(title)
        self.title.setProperty("sectionTitle", True)
        self.image = _ScaledImageLabel()
        self.status = QLabel("Waiting")
        self.status.setProperty("muted", True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(self.title)
        layout.addWidget(self.image, 1)
        layout.addWidget(self.status)

    @Slot(object)
    def set_frame(self, frame) -> None:
        try:
            array = np.asarray(frame)
            if array.ndim == 2:
                array = np.repeat(array[..., None], 3, axis=2)
            if array.ndim != 3 or array.shape[2] not in (3, 4):
                raise ValueError(f"expected HxWx3 or HxWx4 frame, got {array.shape}")
            if array.dtype != np.uint8:
                array = np.clip(array, 0, 255).astype(np.uint8)
            array = np.ascontiguousarray(array)

            height, width, channels = array.shape
            fmt = QImage.Format_RGBA8888 if channels == 4 else QImage.Format_RGB888
            image = QImage(array.data, width, height, channels * width, fmt).copy()
            self.image.set_source_pixmap(QPixmap.fromImage(image))
            self.status.setText(f"{width}x{height}")
        except Exception as exc:
            self.status.setText(f"Frame error: {exc}")

    def clear_frame(self, status: str = "Stopped") -> None:
        self.image.clear()
        self.image._pixmap = None
        self.status.setText(status)
