from __future__ import annotations

from eai_learning.config import DPConfig
from eai_learning.services.rgb_policy_common import RGBRecordStats, RGBRecordThread


DPRecordStats = RGBRecordStats


class DPRecordThread(RGBRecordThread):
    def __init__(self, config: DPConfig, parent=None) -> None:
        super().__init__(
            config,
            workflow_label="DP",
            start_note="DP Record creates a LeRobot RGB dataset for 2D Diffusion Policy.",
            summary_note="Use this local LeRobot v3 folder for 2D Diffusion Policy training.",
            resume_existing_dataset=True,
            parent=parent,
        )
