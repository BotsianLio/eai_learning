#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lightweight DP3 checkpoint loader for inference.

This avoids importing DP3's training workspace (``train.py``), which imports
training-only packages such as wandb and dataset code. It only needs the DP3
model package, torch, dill, hydra/omegaconf, diffusers, einops, and termcolor.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import dill
import torch
from omegaconf import OmegaConf


def add_dp3_to_path(dp3_root: Path) -> None:
    dp3_root = Path(dp3_root)
    inner = dp3_root / "3D-Diffusion-Policy"
    if inner.exists():
        sys.path.insert(0, str(inner))
        return
    if (dp3_root / "diffusion_policy_3d").exists():
        sys.path.insert(0, str(dp3_root))
        return
    raise FileNotFoundError(
        f"Could not find DP3 python package under {dp3_root}. "
        "Pass --dp3-root /path/to/3D-Diffusion-Policy-master"
    )


def load_dp3_policy(checkpoint: Path, dp3_root: Path, device: str) -> tuple[Any, Any, dict[str, Any]]:
    checkpoint = Path(checkpoint)
    dp3_root = Path(dp3_root)
    add_dp3_to_path(dp3_root)
    OmegaConf.register_new_resolver("eval", eval, replace=True)

    payload = torch.load(str(checkpoint), pickle_module=dill, map_location="cpu")
    cfg = payload["cfg"]

    # Avoid hydra.utils.instantiate here. Hydra 1.2 is not compatible with
    # Python 3.12, while LeRobot 0.5.x commonly runs on Python 3.12. For
    # inference we only need to instantiate the scheduler and policy objects.
    # Only resolve the policy subtree. The full training config contains Hydra
    # runtime fields such as ${now:%Y.%m.%d}; those are irrelevant for inference
    # and may not be registered in a LeRobot/Python 3.12 environment.
    OmegaConf.resolve(cfg.policy)
    scheduler_cfg = cfg.policy.noise_scheduler
    scheduler_target = str(scheduler_cfg["_target_"])
    scheduler_module, scheduler_class = scheduler_target.rsplit(".", 1)
    SchedulerCls = getattr(importlib.import_module(scheduler_module), scheduler_class)
    scheduler_kwargs = {
        key: value
        for key, value in OmegaConf.to_container(scheduler_cfg, resolve=True).items()
        if key != "_target_"
    }
    noise_scheduler = SchedulerCls(**scheduler_kwargs)

    policy_target = str(cfg.policy["_target_"])
    policy_module, policy_class = policy_target.rsplit(".", 1)
    PolicyCls = getattr(importlib.import_module(policy_module), policy_class)
    policy_kwargs = dict(cfg.policy)
    policy_kwargs.pop("_target_", None)
    policy_kwargs["noise_scheduler"] = noise_scheduler
    policy = PolicyCls(**policy_kwargs)

    state_dicts = payload.get("state_dicts", {})
    if bool(cfg.training.use_ema) and "ema_model" in state_dicts:
        policy.load_state_dict(state_dicts["ema_model"])
        source = "ema_model"
    elif "model" in state_dicts:
        policy.load_state_dict(state_dicts["model"])
        source = "model"
    else:
        raise KeyError(f"Checkpoint has no model state. Available keys: {list(state_dicts.keys())}")

    policy.eval()
    policy.to(torch.device(device))
    meta = {
        "source": source,
        "epoch": dill.loads(payload["pickles"]["epoch"]) if "epoch" in payload.get("pickles", {}) else None,
        "global_step": dill.loads(payload["pickles"]["global_step"]) if "global_step" in payload.get("pickles", {}) else None,
    }
    return policy, cfg, meta
