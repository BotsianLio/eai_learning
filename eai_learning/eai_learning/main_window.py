from __future__ import annotations

from PySide6.QtCore import Qt, Slot
from PySide6.QtGui import QCloseEvent, QGuiApplication
from PySide6.QtWidgets import QDialog, QMainWindow, QStackedWidget, QWidget

from eai_learning.services.realsense_service import RealSenseService
from eai_learning.services.settings_service import SettingsStore
from eai_learning.ui.dp_camera_dialog import DPCameraDialog
from eai_learning.ui.dp3_camera_dialog import DP3CameraDialog
from eai_learning.ui.dp3_workspace import DP3Workspace
from eai_learning.ui.dp_workspace import DPWorkspace
from eai_learning.ui.home_page import HomePage
from eai_learning.ui.vla_camera_dialog import VLACameraDialog
from eai_learning.ui.vla_workspace import VLAWorkspace


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("EAI Learning")
        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)
        self.settings = SettingsStore()

        self.home = HomePage()
        self.home.dp_requested.connect(self.open_dp_setup)
        self.home.dp3_requested.connect(self.open_dp3_setup)
        self.home.vla_requested.connect(self.open_vla_setup)
        self.stack.addWidget(self.home)
        self.workspace: QWidget | None = None

    @Slot()
    def open_dp_setup(self) -> None:
        QGuiApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            scan_result = RealSenseService.scan_devices()
        finally:
            QGuiApplication.restoreOverrideCursor()

        dialog = DPCameraDialog(self.settings.dp_config(), scan_result, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            self.stack.setCurrentWidget(self.home)
            return

        config = dialog.selected_config()
        self.settings.save_dp_config(config)
        self._replace_workspace(DPWorkspace(config, self.settings))

    @Slot()
    def open_dp3_setup(self) -> None:
        QGuiApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            scan_result = RealSenseService.scan_devices()
        finally:
            QGuiApplication.restoreOverrideCursor()

        dialog = DP3CameraDialog(scan_result, self.settings.camera_config(), self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            self.stack.setCurrentWidget(self.home)
            return

        camera_config = dialog.selected_config()
        self.settings.save_camera_config(camera_config)
        self._replace_workspace(DP3Workspace(camera_config, self.settings))

    @Slot()
    def open_vla_setup(self) -> None:
        QGuiApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            scan_result = RealSenseService.scan_devices()
        finally:
            QGuiApplication.restoreOverrideCursor()

        dialog = VLACameraDialog(self.settings.vla_config(), scan_result, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            self.stack.setCurrentWidget(self.home)
            return

        config = dialog.selected_config()
        self.settings.save_vla_config(config)
        self._replace_workspace(VLAWorkspace(config, self.settings))

    @Slot()
    def return_home(self) -> None:
        if self.workspace is not None:
            if hasattr(self.workspace, "shutdown"):
                self.workspace.shutdown()
            self.stack.removeWidget(self.workspace)
            self.workspace.deleteLater()
            self.workspace = None
        self.stack.setCurrentWidget(self.home)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.workspace is not None:
            if hasattr(self.workspace, "shutdown"):
                self.workspace.shutdown()
        super().closeEvent(event)

    def _replace_workspace(self, workspace: QWidget) -> None:
        if self.workspace is not None:
            if hasattr(self.workspace, "shutdown"):
                self.workspace.shutdown()
            self.stack.removeWidget(self.workspace)
            self.workspace.deleteLater()
        self.workspace = workspace
        workspace.leave_requested.connect(self.return_home)
        self.stack.addWidget(workspace)
        self.stack.setCurrentWidget(workspace)
