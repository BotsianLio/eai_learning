from __future__ import annotations

from eai_learning.config import Pi0Config
from eai_learning.services.pi0_record_service import Pi0RecordThread
from eai_learning.services.pi0_run_policy_service import Pi0RunPolicyThread
from eai_learning.services.settings_service import SettingsStore
from eai_learning.ui.pi0_run_policy_dialog import Pi0RunPolicyDialog
from eai_learning.ui.rgb_policy_workspace import RGBPolicyWorkspaceBase


class Pi0Workspace(RGBPolicyWorkspaceBase):
    def __init__(self, config: Pi0Config, settings: SettingsStore | None = None, parent=None) -> None:
        super().__init__(
            config,
            settings,
            workflow_label="pi0",
            record_thread_cls=Pi0RecordThread,
            policy_thread_cls=Pi0RunPolicyThread,
            policy_dialog_cls=Pi0RunPolicyDialog,
            policy_config_getter=lambda store, setup: store.pi0_run_policy_config(setup),
            policy_config_saver=lambda store, policy_config: store.save_pi0_run_policy_config(policy_config),
            policy_episode_label="Pi0 Episode",
            policy_status_extra="latency",
            policy_show_dry_run=False,
            parent=parent,
        )
