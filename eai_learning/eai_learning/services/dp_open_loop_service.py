from __future__ import annotations

import importlib
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal

from eai_learning.config import DPOpenLoopConfig
from eai_learning.services.dp_run_policy_service import (
    _feature_summary,
    _image_keys_from_config,
    _import_control_utils,
    _predict_action_compat,
    _prepare_lerobot_import,
    _resolve_path,
    _validate_torch_device,
)
from eai_learning.services.open_loop_common import write_open_loop_outputs
from eai_learning.services.pi0_common import load_record_module
from eai_learning.services.vla_open_loop_service import (
    _LocalLeRobotDataset,
    _image_to_rgb_uint8,
    _save_rgb_jpeg,
    _scalar_to_float,
    _scalar_to_int,
    _to_vector,
)


@dataclass(frozen=True)
class DPOpenLoopStats:
    episode_position: int
    episode_total: int
    frame_position: int
    frame_total: int
    mode: str
    mean_l1: float
    mean_latency_ms: float

    @property
    def status_text(self) -> str:
        return (
            "DP Open-Loop Test    "
            f"Episode: {self.episode_position}/{self.episode_total}    "
            f"Frame: {self.frame_position}/{self.frame_total}    "
            f"Mean L1: {self.mean_l1:.4f}    "
            f"Mean latency: {self.mean_latency_ms:.0f} ms    "
            f"Mode: {self.mode.title()}"
        )


class DPOpenLoopThread(QThread):
    log = Signal(str)
    error = Signal(str)
    status_changed = Signal(object)
    finished_test = Signal(bool, str)

    def __init__(self, config: DPOpenLoopConfig, parent=None) -> None:
        super().__init__(parent)
        self.config = config
        self._stop = False
        self._mode = "starting"
        self._episode_position = 0
        self._episode_total = 0
        self._frame_position = 0
        self._frame_total = 0
        self._l1_errors: list[float] = []
        self._latencies_ms: list[float] = []
        self._rows: list[dict[str, Any]] = []
        self._pred_actions: list[Any] = []
        self._gt_actions: list[Any] = []
        self._sample_image_count = 0
        self._task_warning_logged = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        success = False
        message = ""
        try:
            self._np = importlib.import_module("numpy")
            self._validate()
            self.config.output_dir.expanduser().mkdir(parents=True, exist_ok=True)
            dataset = self._load_dataset()
            self._load_policy()
            self._validate_dataset_features(dataset)
            plan = self._build_plan(dataset)
            self._episode_total = len(plan)
            self._mode = "running"
            self.log.emit(f"DP open-loop plan: {self._episode_total} episodes, {sum(len(i) for _, i in plan)} frames.")
            self._emit_status()

            for ep_offset, (episode_index, indices) in enumerate(plan, start=1):
                if self._stop:
                    break
                self._episode_position = ep_offset
                self._frame_position = 0
                self._frame_total = len(indices)
                self.log.emit(f"DP open-loop episode {episode_index} started ({ep_offset}/{self._episode_total}).")
                if hasattr(self._policy, "reset"):
                    self._policy.reset()
                for frame_offset, dataset_index in enumerate(indices, start=1):
                    if self._stop:
                        break
                    self._frame_position = frame_offset
                    self._evaluate_frame(dataset, dataset_index, episode_index)
                    self._emit_status()
                self.log.emit(f"DP open-loop episode {episode_index} finished.")
            self._mode = "stopped" if self._stop else "finished"
            outputs = write_open_loop_outputs(
                workflow_label="DP",
                output_dir=self.config.output_dir,
                rows=self._rows,
                pred_actions=self._pred_actions,
                gt_actions=self._gt_actions,
                latencies_ms=self._latencies_ms,
                metadata={
                    "checkpoint_path": str(_resolve_path(self.config.checkpoint_path)),
                    "dataset_root": str(self.config.dataset_root.expanduser()),
                    "front_camera_key": self.config.front_camera_key,
                    "gripper_camera_key": self.config.gripper_camera_key if self.config.use_gripper_camera else "",
                    "device": self.config.device,
                },
                np_module=self._np,
                save_plots=self.config.save_plots,
            )
            self.log.emit(f"DP open-loop output directory: {self.config.output_dir}")
            self.log.emit(
                "DP open-loop final metrics: "
                f"frames={outputs.get('evaluated_frames', 0)}, "
                f"mean_l1={outputs.get('mean_l1_action_error', 0.0):.4f}, "
                f"rmse={outputs.get('rmse_action_error', 0.0):.4f}, "
                f"mean_latency_ms={outputs.get('mean_inference_latency_ms', 0.0):.1f}."
            )
            success = not self._stop
            message = "DP open-loop test finished." if success else "DP open-loop test stopped."
        except Exception as exc:
            self._mode = "error"
            message = str(exc)
            self.error.emit(message)
        self._emit_status()
        self.finished_test.emit(success, message)

    def _validate(self) -> None:
        checkpoint = _resolve_path(self.config.checkpoint_path)
        dataset_root = self.config.dataset_root.expanduser()
        if not (checkpoint / "config.json").exists():
            raise RuntimeError(f"DP pretrained_model folder is missing config.json: {checkpoint}")
        if str(self.config.lerobot_source) != "installed" and not Path(str(self.config.lerobot_source)).expanduser().exists():
            raise RuntimeError(f"LeRobot source path does not exist: {self.config.lerobot_source}")
        if not (dataset_root / "meta" / "info.json").exists():
            raise RuntimeError(f"LeRobot dataset metadata missing: {dataset_root / 'meta' / 'info.json'}")
        if self.config.frame_stride < 1:
            raise RuntimeError("Frame stride must be at least 1.")
        if self.config.max_frames_per_episode < 0:
            raise RuntimeError("Max frames per episode must be 0 or greater.")
        if self.config.task_source == "override" and not self.config.override_task:
            raise RuntimeError("Override task text is required.")

    def _load_dataset(self):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
        if str(self.config.lerobot_source) != "installed":
            import_path = _prepare_lerobot_import(self.config.lerobot_source)
            self.log.emit(f"Using LeRobot source for DP open-loop dataset: {import_path}")
        try:
            metadata_module = importlib.import_module("lerobot.datasets.dataset_metadata")
            reader_module = importlib.import_module("lerobot.datasets.dataset_reader")
            video_module = importlib.import_module("lerobot.datasets.video_utils")
            LeRobotDatasetMetadata = getattr(metadata_module, "LeRobotDatasetMetadata")
            CODEBASE_VERSION = getattr(metadata_module, "CODEBASE_VERSION", "v3.0")
            DatasetReader = getattr(reader_module, "DatasetReader")
            get_safe_default_codec = getattr(video_module, "get_safe_default_codec")
        except Exception as exc:
            raise RuntimeError(f"Could not import local LeRobot dataset reader modules: {exc}") from exc
        root = self.config.dataset_root.expanduser()
        repo_id = _infer_repo_id(root)
        meta = object.__new__(LeRobotDatasetMetadata)
        meta.repo_id = repo_id
        meta.revision = CODEBASE_VERSION
        meta._requested_root = root
        meta.root = root
        meta._pq_writer = None
        meta.latest_episode = None
        meta._metadata_buffer = []
        meta._metadata_buffer_size = 10
        meta._finalized = False
        meta._load_metadata()
        reader = DatasetReader(
            meta=meta,
            root=root,
            episodes=None,
            tolerance_s=1e-4,
            video_backend=get_safe_default_codec(),
            delta_timestamps=None,
            image_transforms=None,
        )
        reader.load_and_activate()
        dataset = _LocalLeRobotDataset(repo_id=repo_id, root=root, meta=meta, reader=reader)
        self.log.emit(f"Loaded local DP LeRobot dataset: {root} ({dataset.num_episodes} episodes, {len(dataset)} frames).")
        return dataset

    def _load_policy(self) -> None:
        checkpoint_path = _resolve_path(self.config.checkpoint_path)
        import_path = _prepare_lerobot_import(self.config.lerobot_source)
        self.log.emit(f"Selected LeRobot source/path: {self.config.lerobot_source}")
        self.log.emit(f"Resolved LeRobot import path: {import_path if import_path is not None else 'installed package'}")
        self.log.emit(f"Loading DP checkpoint for open-loop: {checkpoint_path}")
        self._torch = importlib.import_module("torch")
        _validate_torch_device(self._torch, self.config.device)
        policies_cfg = importlib.import_module("lerobot.configs.policies")
        factory = importlib.import_module("lerobot.policies.factory")
        control_utils = _import_control_utils(self.log.emit)
        self._predict_action = control_utils.predict_action if control_utils is not None else _predict_action_compat
        cfg = policies_cfg.PreTrainedConfig.from_pretrained(checkpoint_path, local_files_only=True)
        cfg.device = self.config.device
        cfg.use_amp = bool(self.config.use_amp and str(self.config.device).startswith("cuda"))
        cfg.pretrained_path = checkpoint_path
        policy_cls = factory.get_policy_class(cfg.type)
        policy = policy_cls.from_pretrained(checkpoint_path, config=cfg, local_files_only=True)
        policy.to(cfg.device)
        policy.eval()
        try:
            preprocessor, postprocessor = factory.make_pre_post_processors(
                policy_cfg=cfg,
                pretrained_path=str(checkpoint_path),
                preprocessor_overrides={"device_processor": {"device": str(cfg.device)}},
            )
        except TypeError:
            preprocessor, postprocessor = factory.make_pre_post_processors(policy_cfg=cfg, pretrained_path=str(checkpoint_path))
        self._policy = policy
        self._policy_cfg = cfg
        self._preprocessor = preprocessor
        self._postprocessor = postprocessor
        self._expected_image_keys = _image_keys_from_config(cfg)
        self._record_module = load_record_module()
        self.log.emit(f"Loaded LeRobot policy type: {cfg.type}")
        self.log.emit(f"Policy input features: {_feature_summary(getattr(cfg, 'input_features', {}) or {})}")
        self.log.emit(f"Policy expected image keys: {', '.join(self._expected_image_keys) or '(none)'}")

    def _validate_dataset_features(self, dataset) -> None:
        features = getattr(dataset, "features", {})
        required = [self.config.front_camera_key, "observation.state", "action"]
        if self.config.use_gripper_camera:
            required.append(self.config.gripper_camera_key)
        missing = [key for key in required if key not in features]
        if missing:
            raise RuntimeError(f"DP open-loop dataset is missing required key(s): {missing}")
        image_keys = set(self._expected_image_keys)
        if image_keys and self.config.front_camera_key not in image_keys:
            raise RuntimeError(f"Checkpoint expects image key(s) {sorted(image_keys)}, but dialog front key is {self.config.front_camera_key}.")
        if self.config.use_gripper_camera and image_keys and self.config.gripper_camera_key not in image_keys:
            raise RuntimeError(f"Checkpoint expects image key(s) {sorted(image_keys)}, but dialog gripper key is {self.config.gripper_camera_key}.")

    def _build_plan(self, dataset) -> list[tuple[int, list[int]]]:
        episode_column = dataset.select_columns("episode_index")
        episode_ids = [_scalar_to_int(episode_column[idx]["episode_index"]) for idx in range(len(episode_column))]
        available = sorted(set(episode_ids))
        selected = _select_episodes(available, self.config.episode_selection, self.config.first_n_episodes, self.config.explicit_episode_ids)
        plan: list[tuple[int, list[int]]] = []
        for episode in selected:
            indices = [idx for idx, value in enumerate(episode_ids) if value == episode]
            indices = indices[:: self.config.frame_stride]
            if self.config.max_frames_per_episode > 0:
                indices = indices[: self.config.max_frames_per_episode]
            if indices:
                plan.append((episode, indices))
        if not plan:
            raise RuntimeError("Episode selection produced no frames.")
        return plan

    def _evaluate_frame(self, dataset, dataset_index: int, episode_index: int) -> None:
        try:
            item = dataset[dataset_index]
            front_rgb = _image_to_rgb_uint8(item[self.config.front_camera_key], self._np)
            state = _to_vector(item["observation.state"], self._np)
            gt_action = _to_vector(item["action"], self._np)
            obs: dict[str, Any] = {
                "observation.state": state.astype(self._np.float32),
                self.config.front_camera_key: front_rgb,
            }
            if self.config.use_gripper_camera:
                obs[self.config.gripper_camera_key] = _image_to_rgb_uint8(item[self.config.gripper_camera_key], self._np)
            task = self._task_for_item(item)
            if self.config.save_sample_images and self._sample_image_count < 20:
                sample_dir = self.config.output_dir.expanduser() / "sample_images"
                sample_dir.mkdir(parents=True, exist_ok=True)
                _save_rgb_jpeg(front_rgb, sample_dir / f"sample_episode_{episode_index}_frame_{_scalar_to_int(item.get('frame_index', self._frame_position - 1))}.jpg")
                self._sample_image_count += 1
            started = time.monotonic()
            action = self._predict_action(
                observation=obs,
                policy=self._policy,
                device=self._torch.device(self.config.device),
                preprocessor=self._preprocessor,
                postprocessor=self._postprocessor,
                use_amp=self.config.use_amp,
                task=task,
                robot_type="so101_follower",
            )
            latency_ms = (time.monotonic() - started) * 1000.0
            pred = self._action_to_vector(action, gt_action)
            if pred.shape != gt_action.shape:
                raise RuntimeError(f"Predicted action shape {pred.shape} != ground-truth {gt_action.shape}")
            diff = pred - gt_action
            l1 = float(self._np.abs(diff).sum())
            mse = float((diff**2).mean())
            self._l1_errors.append(l1)
            self._latencies_ms.append(latency_ms)
            self._pred_actions.append(pred.copy())
            self._gt_actions.append(gt_action.copy())
            row = {
                "episode_index": episode_index,
                "frame_index": _scalar_to_int(item.get("frame_index", self._frame_position - 1)),
                "timestamp": _scalar_to_float(item.get("timestamp", "")),
                "task": task,
                "ground_truth_action": json.dumps([float(v) for v in gt_action.tolist()]),
                "predicted_action": json.dumps([float(v) for v in pred.tolist()]),
                "action_error_l1": l1,
                "action_error_mse": mse,
                "latency_ms": latency_ms,
                "status": "ok",
                "error": "",
                "_gt": gt_action.copy(),
                "_pred": pred.copy(),
            }
            self._rows.append(row)
        except Exception as exc:
            self._rows.append(
                {
                    "episode_index": episode_index,
                    "frame_index": self._frame_position - 1,
                    "timestamp": "",
                    "task": "",
                    "ground_truth_action": "",
                    "predicted_action": "",
                    "action_error_l1": "",
                    "action_error_mse": "",
                    "latency_ms": "",
                    "status": "error",
                    "error": str(exc),
                }
            )
            self.error.emit(f"DP open-loop frame skipped: episode {episode_index}, frame {self._frame_position}: {exc}")

    def _task_for_item(self, item: dict[str, Any]) -> str:
        if self.config.task_source == "override":
            return self.config.override_task
        task = item.get("task", "")
        if task:
            return str(task)
        if not self._task_warning_logged:
            self.log.emit("Dataset task text was not available; using override task text.")
            self._task_warning_logged = True
        return self.config.override_task

    def _action_to_vector(self, action, reference):
        if isinstance(action, dict):
            return self._record_module.joint_vector_from_dict(action).astype(self._np.float32)
        if hasattr(action, "detach"):
            arr = action.detach().cpu().numpy()
        else:
            arr = self._np.asarray(action)
        arr = self._np.asarray(arr, dtype=self._np.float32).squeeze()
        if arr.ndim == 2:
            arr = arr[0]
        if arr.ndim != 1:
            raise RuntimeError(f"DP policy action has shape {arr.shape}, expected 1D.")
        if arr.shape[0] != reference.shape[0]:
            raise RuntimeError(f"DP policy action has shape {arr.shape}, expected {reference.shape}.")
        return arr

    def _mean_l1(self) -> float:
        return sum(self._l1_errors) / len(self._l1_errors) if self._l1_errors else 0.0

    def _mean_latency(self) -> float:
        return sum(self._latencies_ms) / len(self._latencies_ms) if self._latencies_ms else 0.0

    def _emit_status(self) -> None:
        self.status_changed.emit(
            DPOpenLoopStats(
                episode_position=self._episode_position,
                episode_total=max(self._episode_total, 1),
                frame_position=self._frame_position,
                frame_total=max(self._frame_total, 1),
                mode=self._mode,
                mean_l1=self._mean_l1(),
                mean_latency_ms=self._mean_latency(),
            )
        )


def _infer_repo_id(root: Path) -> str:
    try:
        with (root / "meta" / "info.json").open("r", encoding="utf-8") as fp:
            info = json.load(fp)
        repo_id = str(info.get("repo_id", "")).strip()
        if repo_id:
            return repo_id
    except Exception:
        pass
    return f"local/{root.name or 'dp_open_loop_dataset'}"


def _select_episodes(available: list[int], selection: str, first_n: int, explicit_ids: str) -> list[int]:
    if selection == "all":
        return available
    if selection == "first_n":
        return available[:first_n]
    requested = [int(part.strip()) for part in explicit_ids.split(",") if part.strip()]
    return [episode for episode in requested if episode in available]
