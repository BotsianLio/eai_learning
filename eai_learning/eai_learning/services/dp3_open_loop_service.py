from __future__ import annotations

import importlib
import json
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal

from eai_learning.config import DP3OpenLoopConfig, WORKSPACE_ROOT
from eai_learning.services.open_loop_common import write_open_loop_outputs
from eai_learning.services.run_policy_service import _load_policy_module, _resolve_workspace_path, inspect_checkpoint


@dataclass(frozen=True)
class DP3OpenLoopStats:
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
            "DP3 Open-Loop Test    "
            f"Episode: {self.episode_position}/{self.episode_total}    "
            f"Frame: {self.frame_position}/{self.frame_total}    "
            f"Mean L1: {self.mean_l1:.4f}    "
            f"Mean latency: {self.mean_latency_ms:.0f} ms    "
            f"Mode: {self.mode.title()}"
        )


class DP3OpenLoopThread(QThread):
    log = Signal(str)
    error = Signal(str)
    status_changed = Signal(object)
    finished_test = Signal(bool, str)

    def __init__(self, config: DP3OpenLoopConfig, parent=None) -> None:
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

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        success = False
        message = ""
        try:
            self._np = importlib.import_module("numpy")
            self._validate()
            self.config.output_dir.expanduser().mkdir(parents=True, exist_ok=True)
            self._load_policy()
            arrays = self._load_zarr()
            plan = self._build_plan(arrays["episode_ends"])
            self._episode_total = len(plan)
            self._mode = "running"
            self.log.emit(f"DP3 open-loop plan: {self._episode_total} episodes, {sum(len(i) for _, i in plan)} frames.")
            self._emit_status()
            for ep_offset, (episode_index, indices) in enumerate(plan, start=1):
                if self._stop:
                    break
                self._episode_position = ep_offset
                self._frame_position = 0
                self._frame_total = len(indices)
                pc_hist = deque(maxlen=self._n_obs_steps)
                state_hist = deque(maxlen=self._n_obs_steps)
                self.log.emit(f"DP3 open-loop episode {episode_index} started ({ep_offset}/{self._episode_total}).")
                for frame_offset, dataset_index in enumerate(indices, start=1):
                    if self._stop:
                        break
                    self._frame_position = frame_offset
                    self._evaluate_frame(arrays, dataset_index, episode_index, pc_hist, state_hist)
                    self._emit_status()
                self.log.emit(f"DP3 open-loop episode {episode_index} finished.")
            self._mode = "stopped" if self._stop else "finished"
            outputs = write_open_loop_outputs(
                workflow_label="DP3",
                output_dir=self.config.output_dir,
                rows=self._rows,
                pred_actions=self._pred_actions,
                gt_actions=self._gt_actions,
                latencies_ms=self._latencies_ms,
                metadata={
                    "checkpoint_path": str(_resolve_workspace_path(self.config.checkpoint_path)),
                    "dp3_root": str(_resolve_workspace_path(self.config.dp3_root)),
                    "zarr_path": str(_resolve_workspace_path(self.config.zarr_path)),
                    "device": self.config.device,
                    "n_obs_steps": self._n_obs_steps,
                    "expected_points": self._expected_points,
                    "expected_channels": self._expected_channels,
                },
                np_module=self._np,
                save_plots=self.config.save_plots,
            )
            self.log.emit(f"DP3 open-loop output directory: {self.config.output_dir}")
            self.log.emit(
                "DP3 open-loop final metrics: "
                f"frames={outputs.get('evaluated_frames', 0)}, "
                f"mean_l1={outputs.get('mean_l1_action_error', 0.0):.4f}, "
                f"rmse={outputs.get('rmse_action_error', 0.0):.4f}, "
                f"mean_latency_ms={outputs.get('mean_inference_latency_ms', 0.0):.1f}."
            )
            success = not self._stop
            message = "DP3 open-loop test finished." if success else "DP3 open-loop test stopped."
        except Exception as exc:
            self._mode = "error"
            message = str(exc)
            self.error.emit(message)
        self._emit_status()
        self.finished_test.emit(success, message)

    def _validate(self) -> None:
        checkpoint = _resolve_workspace_path(self.config.checkpoint_path)
        dp3_root = _resolve_workspace_path(self.config.dp3_root)
        zarr_path = _resolve_workspace_path(self.config.zarr_path)
        if not (WORKSPACE_ROOT / "run_so101_dp3_policy.py").exists():
            raise RuntimeError("run_so101_dp3_policy.py missing from workspace root")
        if not checkpoint.exists():
            raise RuntimeError(f"DP3 checkpoint path does not exist: {checkpoint}")
        if not dp3_root.exists():
            raise RuntimeError(f"DP3 root does not exist: {dp3_root}")
        if not zarr_path.exists():
            raise RuntimeError(f"Exported DP3 zarr path does not exist: {zarr_path}")
        if self.config.num_inference_steps <= 0:
            raise RuntimeError("Num inference steps must be greater than 0.")
        if self.config.frame_stride < 1:
            raise RuntimeError("Frame stride must be at least 1.")
        if self.config.max_frames_per_episode < 0:
            raise RuntimeError("Max frames per episode must be 0 or greater.")

    def _load_policy(self) -> None:
        paths_checkpoint = _resolve_workspace_path(self.config.checkpoint_path)
        paths_dp3_root = _resolve_workspace_path(self.config.dp3_root)
        module = _load_policy_module()
        self._policy_module = module
        self._torch = module.torch
        self.log.emit(f"Loading DP3 checkpoint for open-loop: {paths_checkpoint}")
        policy, n_obs_steps, _n_action_steps, expected_points, expected_channels, meta = module.load_policy(
            paths_checkpoint,
            paths_dp3_root,
            self.config.device,
        )
        if self.config.num_inference_steps > 0:
            policy.num_inference_steps = int(self.config.num_inference_steps)
        self._policy = policy
        self._n_obs_steps = int(n_obs_steps)
        self._expected_points = int(expected_points)
        self._expected_channels = int(expected_channels)
        self.log.emit(f"Loaded DP3 checkpoint metadata: source={meta.get('source')}, epoch={meta.get('epoch')}, global_step={meta.get('global_step')}")
        self.log.emit(f"Checkpoint point cloud shape: [{self._expected_points}, {self._expected_channels}]")
        info = inspect_checkpoint(paths_checkpoint)
        if info.warning:
            self.log.emit(f"Checkpoint inspection warning: {info.warning}")

    def _load_zarr(self) -> dict[str, Any]:
        zarr = importlib.import_module("zarr")
        path = _resolve_workspace_path(self.config.zarr_path)
        root = zarr.open_group(str(path), mode="r")
        data = root["data"]
        meta = root["meta"]
        required = ["point_cloud", "state", "action"]
        missing = [name for name in required if name not in data]
        if missing:
            raise RuntimeError(f"DP3 zarr data group is missing: {missing}")
        if "episode_ends" not in meta:
            raise RuntimeError("DP3 zarr meta group is missing episode_ends.")
        pc = data["point_cloud"]
        state = data["state"]
        action = data["action"]
        episode_ends = self._np.asarray(meta["episode_ends"][:], dtype=self._np.int64)
        if pc.shape[0] != state.shape[0] or pc.shape[0] != action.shape[0]:
            raise RuntimeError(f"Zarr length mismatch: point_cloud={pc.shape}, state={state.shape}, action={action.shape}")
        if pc.shape[1] != self._expected_points:
            raise RuntimeError(f"Zarr point count {pc.shape[1]} does not match checkpoint expected {self._expected_points}.")
        if pc.shape[2] < self._expected_channels:
            raise RuntimeError(f"Zarr point channels {pc.shape[2]} cannot satisfy checkpoint expected {self._expected_channels}.")
        self.log.emit(f"Loaded DP3 zarr: {path}; point_cloud={pc.shape}, state={state.shape}, action={action.shape}")
        return {"point_cloud": pc, "state": state, "action": action, "episode_ends": episode_ends}

    def _build_plan(self, episode_ends) -> list[tuple[int, list[int]]]:
        starts = [0] + [int(value) for value in episode_ends[:-1]]
        ends = [int(value) for value in episode_ends]
        available = list(range(len(ends)))
        selected = _select_episodes(available, self.config.episode_selection, self.config.first_n_episodes, self.config.explicit_episode_ids)
        plan: list[tuple[int, list[int]]] = []
        for episode in selected:
            indices = list(range(starts[episode], ends[episode], self.config.frame_stride))
            if self.config.max_frames_per_episode > 0:
                indices = indices[: self.config.max_frames_per_episode]
            if indices:
                plan.append((episode, indices))
        if not plan:
            raise RuntimeError("Episode selection produced no frames.")
        return plan

    def _evaluate_frame(self, arrays, dataset_index: int, episode_index: int, pc_hist, state_hist) -> None:
        try:
            pc = self._np.asarray(arrays["point_cloud"][dataset_index], dtype=self._np.float32)
            pc = self._policy_module.adapt_point_cloud_shape(pc, self._expected_channels)
            state = self._np.asarray(arrays["state"][dataset_index], dtype=self._np.float32)
            gt_action = self._np.asarray(arrays["action"][dataset_index], dtype=self._np.float32)
            pc_hist.append(pc)
            state_hist.append(state)
            if len(pc_hist) < self._n_obs_steps:
                return
            obs_batch = {
                "point_cloud": self._torch.from_numpy(self._np.stack(pc_hist)[None]).to(self.config.device),
                "agent_pos": self._torch.from_numpy(self._np.stack(state_hist)[None]).to(self.config.device),
            }
            started = time.monotonic()
            with self._torch.no_grad():
                result = self._policy.predict_action(obs_batch)
            latency_ms = (time.monotonic() - started) * 1000.0
            pred_seq = result["action"][0].detach().cpu().numpy().astype(self._np.float32)
            pred = self._np.asarray(pred_seq[0], dtype=self._np.float32).reshape(-1)
            gt_action = gt_action.reshape(-1)
            if pred.shape != gt_action.shape:
                raise RuntimeError(f"Predicted action shape {pred.shape} != ground-truth {gt_action.shape}")
            diff = pred - gt_action
            l1 = float(self._np.abs(diff).sum())
            mse = float((diff**2).mean())
            self._l1_errors.append(l1)
            self._latencies_ms.append(latency_ms)
            self._pred_actions.append(pred.copy())
            self._gt_actions.append(gt_action.copy())
            self._rows.append(
                {
                    "episode_index": episode_index,
                    "frame_index": dataset_index,
                    "timestamp": "",
                    "task": "",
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
            )
        except Exception as exc:
            self._rows.append(
                {
                    "episode_index": episode_index,
                    "frame_index": dataset_index,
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
            self.error.emit(f"DP3 open-loop frame skipped: episode {episode_index}, frame {self._frame_position}: {exc}")

    def _mean_l1(self) -> float:
        return sum(self._l1_errors) / len(self._l1_errors) if self._l1_errors else 0.0

    def _mean_latency(self) -> float:
        return sum(self._latencies_ms) / len(self._latencies_ms) if self._latencies_ms else 0.0

    def _emit_status(self) -> None:
        self.status_changed.emit(
            DP3OpenLoopStats(
                episode_position=self._episode_position,
                episode_total=max(self._episode_total, 1),
                frame_position=self._frame_position,
                frame_total=max(self._frame_total, 1),
                mode=self._mode,
                mean_l1=self._mean_l1(),
                mean_latency_ms=self._mean_latency(),
            )
        )


def _select_episodes(available: list[int], selection: str, first_n: int, explicit_ids: str) -> list[int]:
    if selection == "all":
        return available
    if selection == "first_n":
        return available[:first_n]
    requested = [int(part.strip()) for part in explicit_ids.split(",") if part.strip()]
    return [episode for episode in requested if episode in available]
