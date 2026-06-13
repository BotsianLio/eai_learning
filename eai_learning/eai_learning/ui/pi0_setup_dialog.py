from __future__ import annotations

from eai_learning.config import Pi0Config
from eai_learning.services.realsense_service import RealSenseScanResult
from eai_learning.ui.rgb_setup_dialog_base import RGBSetupDialogBase


class Pi0SetupDialog(RGBSetupDialogBase):
    def __init__(self, config: Pi0Config, scan_result: RealSenseScanResult, parent=None) -> None:
        super().__init__(
            config,
            scan_result,
            title="pi0 Setup",
            include_robot_type=True,
            episodes_label="Number of episodes",
            parent=parent,
        )

    def selected_config(self) -> Pi0Config:
        values = self.selected_values()
        return Pi0Config(**values)
