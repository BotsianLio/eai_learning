from __future__ import annotations

from eai_learning.config import Pi0Config
from eai_learning.services.rgb_policy_common import RGBRecordStats, RGBRecordThread


Pi0RecordStats = RGBRecordStats


class Pi0RecordThread(RGBRecordThread):
    def __init__(self, config: Pi0Config, parent=None) -> None:
        super().__init__(
            config,
            workflow_label="pi0",
            summary_note="Upload/copy this local dataset folder to the GPU server for pi0 fine-tuning.",
            parent=parent,
        )
