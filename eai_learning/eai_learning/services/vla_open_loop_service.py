from __future__ import annotations

import base64
import csv
import importlib
import json
import os
import queue
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal

from eai_learning.config import DEFAULT_PI0_LEROBOT_SOURCE, VLAOpenLoopConfig


@dataclass(frozen=True)
class VLAOpenLoopStats:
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
            "Open-Loop Test    "
            f"Episode: {self.episode_position}/{self.episode_total}    "
            f"Frame: {self.frame_position}/{self.frame_total}    "
            f"Mean L1: {self.mean_l1:.4f}    "
            f"Mean latency: {self.mean_latency_ms:.0f} ms    "
            f"Mode: {self.mode.title()}"
        )


class VLAOpenLoopThread(QThread):
    log = Signal(str)
    error = Signal(str)
    status_changed = Signal(object)
    finished_test = Signal(bool, str)

    def __init__(self, config: VLAOpenLoopConfig, parent=None) -> None:
        super().__init__(parent)
        self.config = config
        self._stop_event = threading.Event()
        self._commands: queue.Queue[str] = queue.Queue()
        self._mode = "starting"
        self._episode_position = 0
        self._episode_total = 0
        self._frame_position = 0
        self._frame_total = 0
        self._latencies_ms: list[float] = []
        self._l1_errors: list[float] = []
        self._mse_errors: list[float] = []
        self._pred_actions: list[Any] = []
        self._gt_actions: list[Any] = []
        self._rows: list[dict[str, Any]] = []
        self._successful_rows: list[dict[str, Any]] = []
        self._server_error_count = 0
        self._skipped_frame_count = 0
        self._planned_frame_total = 0
        self._sample_image_count = 0
        self._used_action_chunk_logged = False
        self._task_warning_logged = False
        self._health_payload: dict[str, Any] = {}
        self._image_key = ""
        self._url_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def stop(self) -> None:
        self._stop_event.set()
        self._commands.put("stop")

    def request_pause(self) -> None:
        self._commands.put("pause")

    def run(self) -> None:
        success = False
        message = ""
        try:
            self._np = importlib.import_module("numpy")
            self._validate()
            self._server_url = f"http://{self.config.server_host}:{self.config.server_port}"
            self.config.output_dir.expanduser().mkdir(parents=True, exist_ok=True)
            self.log.emit(f"VLA open-loop server: {self._server_url}")
            try:
                self._health_payload = self._check_server_health()
            except Exception as exc:
                raise RuntimeError(
                    f"Could not reach VLA open-loop server at {self._server_url}/health. "
                    f"Details: {exc}"
                ) from exc

            dataset = self._load_dataset()
            self._image_key = self._detect_image_key(dataset)
            self.log.emit(f"Selected dataset image key: {self._image_key}")
            plan = self._build_plan(dataset)
            self._episode_total = len(plan)
            self._planned_frame_total = sum(len(indices) for _, indices in plan)
            self.log.emit(
                f"Open-loop plan: {self._episode_total} episodes, "
                f"{self._planned_frame_total} planned frames."
            )
            self._mode = "running"
            self._emit_status()

            for episode_offset, (episode_index, indices) in enumerate(plan, start=1):
                if self._stop_event.is_set():
                    break
                self._episode_position = episode_offset
                self._frame_position = 0
                self._frame_total = len(indices)
                self.log.emit(f"Open-loop episode {episode_index} started ({episode_offset}/{self._episode_total}).")
                self._send_reset()
                self._emit_status()
                for frame_offset, dataset_index in enumerate(indices, start=1):
                    self._process_commands()
                    self._wait_while_paused()
                    if self._stop_event.is_set():
                        break
                    self._frame_position = frame_offset
                    self._evaluate_frame(dataset, dataset_index, episode_index)
                    self._emit_status()
                self.log.emit(f"Open-loop episode {episode_index} finished.")
            if self._stop_event.is_set():
                self._mode = "stopped"
                message = "VLA open-loop test stopped."
            else:
                self._mode = "finished"
                success = True
                message = "VLA open-loop test finished."
            outputs = self._write_outputs()
            self.log.emit(f"Open-loop output directory: {self.config.output_dir}")
            self.log.emit(
                "Open-loop final metrics: "
                f"frames={outputs.get('evaluated_frames', 0)}, "
                f"mean_l1={outputs.get('mean_l1_action_error', 0.0):.4f}, "
                f"rmse={outputs.get('rmse_action_error', 0.0):.4f}, "
                f"mean_latency_ms={outputs.get('mean_inference_latency_ms', 0.0):.1f}."
            )
            self._emit_status()
        except Exception as exc:
            self._mode = "error"
            message = str(exc)
            self.error.emit(message)
            self._emit_status()
        self.finished_test.emit(success, message)

    def _validate(self) -> None:
        if not self.config.server_host:
            raise RuntimeError("Server host is required.")
        if self.config.server_port < 1 or self.config.server_port > 65535:
            raise RuntimeError("Server port must be between 1 and 65535.")
        if self.config.timeout_s <= 0:
            raise RuntimeError("HTTP timeout seconds must be greater than 0.")
        dataset_root = self.config.dataset_root.expanduser()
        if not dataset_root.exists():
            raise RuntimeError(f"Dataset root does not exist: {dataset_root}")
        if not (dataset_root / "meta" / "info.json").exists():
            raise RuntimeError(f"LeRobot v3 dataset metadata missing: {dataset_root / 'meta' / 'info.json'}")
        if self.config.frame_stride < 1:
            raise RuntimeError("Frame stride must be at least 1.")
        if self.config.max_frames_per_episode < 0:
            raise RuntimeError("Max frames per episode must be 0 or greater.")
        if self.config.episode_selection not in {"all", "first_n", "explicit"}:
            raise RuntimeError("Episode selection must be all, first_n, or explicit.")
        if self.config.episode_selection == "first_n" and self.config.first_n_episodes <= 0:
            raise RuntimeError("First N episodes must be greater than 0.")
        if self.config.task_source not in {"dataset", "override"}:
            raise RuntimeError("Task source must be dataset or override.")
        if self.config.task_source == "override" and not self.config.override_task:
            raise RuntimeError("Override task text is required.")

    def _load_dataset(self):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
        self.log.emit("Open-loop dataset loading uses local/offline LeRobot files only.")
        lerobot_source = Path(DEFAULT_PI0_LEROBOT_SOURCE).expanduser()
        if lerobot_source.exists():
            import_path = lerobot_source / "src"
            if not import_path.exists():
                import_path = lerobot_source
            import_text = str(import_path)
            if import_text not in sys.path:
                sys.path.insert(0, import_text)
            self.log.emit(f"Using LeRobot source for open-loop dataset: {import_path}")
        try:
            metadata_module = importlib.import_module("lerobot.datasets.dataset_metadata")
            reader_module = importlib.import_module("lerobot.datasets.dataset_reader")
            video_module = importlib.import_module("lerobot.datasets.video_utils")
            LeRobotDatasetMetadata = getattr(metadata_module, "LeRobotDatasetMetadata")
            CODEBASE_VERSION = getattr(metadata_module, "CODEBASE_VERSION", "v3.0")
            DatasetReader = getattr(reader_module, "DatasetReader")
            get_safe_default_codec = getattr(video_module, "get_safe_default_codec")
        except Exception as exc:
            raise RuntimeError(
                "Could not import LeRobot dataset reader modules. Run open-loop from the LeRobot environment "
                "or keep eai10/lerobot_source available."
            ) from exc
        root = self.config.dataset_root.expanduser()
        repo_id = self._infer_repo_id(root)
        self.log.emit(f"Loading local LeRobot v3 dataset root: {root}")
        try:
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
        except Exception as exc:
            raise RuntimeError(
                "Could not load the local LeRobot v3 dataset for open-loop evaluation. "
                "Open-Loop Test is offline-only and will not download from Hugging Face. "
                f"Check that the dataset root has local meta/, data/, and videos/ files. Details: {exc}"
            ) from exc
        self.log.emit(f"Dataset loaded: {dataset.num_episodes} episodes, {len(dataset)} frames.")
        return dataset

    @staticmethod
    def _infer_repo_id(root: Path) -> str:
        info_path = root / "meta" / "info.json"
        try:
            with info_path.open("r", encoding="utf-8") as fp:
                info = json.load(fp)
            repo_id = str(info.get("repo_id", "")).strip()
            if repo_id:
                return repo_id
        except Exception:
            pass
        return f"local/{root.name or 'vla_open_loop_dataset'}"

    def _detect_image_key(self, dataset) -> str:
        features = getattr(dataset, "features", {})
        image_keys = []
        for key, spec in features.items():
            dtype = str(spec.get("dtype", ""))
            if key.startswith("observation.images") or dtype in {"image", "video"}:
                image_keys.append(key)
        if "observation.images.front" in image_keys:
            return "observation.images.front"
        if image_keys:
            return image_keys[0]
        raise RuntimeError("No observation image key found in LeRobot dataset features.")

    def _build_plan(self, dataset) -> list[tuple[int, list[int]]]:
        episode_ids_by_index: list[int] = []
        try:
            episode_column = dataset.select_columns("episode_index")
            for idx in range(len(episode_column)):
                episode_ids_by_index.append(_scalar_to_int(episode_column[idx]["episode_index"]))
        except Exception:
            episode_ids_by_index = [
                _scalar_to_int(dataset.get_raw_item(idx)["episode_index"])
                for idx in range(len(dataset))
            ]
        available = sorted(set(episode_ids_by_index))
        selected = self._select_episodes(available)
        if not selected:
            raise RuntimeError("No matching episodes found for open-loop evaluation.")
        plan: list[tuple[int, list[int]]] = []
        for episode in selected:
            indices = [idx for idx, value in enumerate(episode_ids_by_index) if value == episode]
            indices = indices[:: self.config.frame_stride]
            if self.config.max_frames_per_episode > 0:
                indices = indices[: self.config.max_frames_per_episode]
            if indices:
                plan.append((episode, indices))
        if not plan:
            raise RuntimeError("Episode selection produced no frames after stride/max-frame filtering.")
        return plan

    def _select_episodes(self, available: list[int]) -> list[int]:
        if self.config.episode_selection == "all":
            return available
        if self.config.episode_selection == "first_n":
            return available[: self.config.first_n_episodes]
        requested = [
            int(part.strip())
            for part in self.config.explicit_episode_ids.split(",")
            if part.strip()
        ]
        missing = [episode for episode in requested if episode not in available]
        if missing:
            self.log.emit(f"Open-loop warning: requested episode ids not found: {missing}")
        return [episode for episode in requested if episode in available]

    def _evaluate_frame(self, dataset, dataset_index: int, episode_index: int) -> None:
        stage = "dataset"
        try:
            item = dataset[dataset_index]
            rgb = _image_to_rgb_uint8(item[self._image_key], self._np)
            state = _to_vector(item["observation.state"], self._np)
            gt_action = _to_vector(item["action"], self._np)
            timestamp = _scalar_to_float(item.get("timestamp", ""))
            task = self._task_for_item(item)
            if self.config.save_sample_images and self._sample_image_count < 20:
                self._save_sample_image(rgb, episode_index, _scalar_to_int(item.get("frame_index", self._frame_position - 1)))
            stage = "server"
            response = self._request_remote_action(rgb, state, task)
            pred_action = response["action"]
            latency_ms = float(response["latency_ms"])
            stage = "compare"
            if pred_action.shape != gt_action.shape:
                raise RuntimeError(f"Predicted action shape {pred_action.shape} != ground-truth {gt_action.shape}")
            abs_error = self._np.abs(pred_action - gt_action)
            l1_error = float(abs_error.sum())
            mse_error = float(((pred_action - gt_action) ** 2).mean())
            self._l1_errors.append(l1_error)
            self._mse_errors.append(mse_error)
            self._latencies_ms.append(latency_ms)
            self._pred_actions.append(pred_action.copy())
            self._gt_actions.append(gt_action.copy())
            row = {
                "episode_index": episode_index,
                "frame_index": _scalar_to_int(item.get("frame_index", self._frame_position - 1)),
                "timestamp": timestamp,
                "task": task,
                "ground_truth_action": json.dumps([float(v) for v in gt_action.tolist()]),
                "predicted_action": json.dumps([float(v) for v in pred_action.tolist()]),
                "action_error_l1": l1_error,
                "action_error_mse": mse_error,
                "latency_ms": latency_ms,
                "status": "ok",
                "error": "",
            }
            self._rows.append(row)
            self._successful_rows.append({**row, "gt": gt_action.copy(), "pred": pred_action.copy()})
        except Exception as exc:
            self._skipped_frame_count += 1
            if stage == "server" or isinstance(exc, (urllib.error.URLError, TimeoutError)):
                self._server_error_count += 1
            row = {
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
            self._rows.append(row)
            self.error.emit(f"Open-loop frame skipped: episode {episode_index}, frame {self._frame_position}: {exc}")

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

    def _check_server_health(self) -> dict[str, Any]:
        url = f"{self._server_url}/health"
        try:
            with self._url_opener.open(url, timeout=self.config.timeout_s) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"GET {url} returned HTTP {exc.code}: {body}") from exc
        except (OSError, urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"GET {url} failed: {_format_url_error(exc)}") from exc
        if payload.get("ready", True) is False:
            raise RuntimeError(f"VLA backend is reachable but not ready: {payload}")
        self.log.emit(f"Connected to VLA backend: {url} ({payload})")
        return payload

    def _send_reset(self) -> None:
        payload = {
            "image_jpeg_base64": "",
            "state": [0.0] * 6,
            "task": self.config.override_task,
            "reset": True,
        }
        try:
            self._post_json(f"{self._server_url}/predict", payload)
        except Exception as exc:
            self.log.emit(f"Open-loop reset warning: {exc}")

    def _request_remote_action(self, rgb, state, task: str) -> dict[str, Any]:
        payload = {
            "image_jpeg_base64": _encode_jpeg_base64(rgb),
            "state": [float(value) for value in state.tolist()],
            "task": task,
            "reset": False,
        }
        started = time.monotonic()
        response = self._post_json(f"{self._server_url}/predict", payload)
        latency_ms = float(response.get("latency_ms", (time.monotonic() - started) * 1000.0))
        if response.get("error"):
            raise RuntimeError(str(response["error"]))
        action = response.get("action")
        if action is None:
            actions = response.get("actions")
            if isinstance(actions, list) and actions:
                action = actions[0]
                if not self._used_action_chunk_logged:
                    self.log.emit("Remote VLA returned an action chunk; open-loop comparison uses the first action.")
                    self._used_action_chunk_logged = True
        if action is None:
            raise RuntimeError("Remote VLA response did not contain action/actions.")
        arr = self._np.asarray(action, dtype=self._np.float32)
        if arr.ndim == 2:
            arr = arr[0]
            if not self._used_action_chunk_logged:
                self.log.emit("Remote VLA returned a 2D action chunk; open-loop comparison uses row 0.")
                self._used_action_chunk_logged = True
        return {"action": arr, "latency_ms": latency_ms}

    def _post_json(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._url_opener.open(request, timeout=self.config.timeout_s) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code}: {body}") from exc
        except (OSError, urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"POST {url} failed: {_format_url_error(exc)}") from exc

    def _process_commands(self) -> None:
        while True:
            try:
                command = self._commands.get_nowait()
            except queue.Empty:
                return
            if command == "stop":
                self._stop_event.set()
                self._mode = "stopping"
                self._emit_status()
                return
            if command == "pause":
                if self._mode == "running":
                    self._mode = "paused"
                    self.log.emit("VLA open-loop test paused.")
                elif self._mode == "paused":
                    self._mode = "running"
                    self.log.emit("VLA open-loop test resumed.")
                self._emit_status()

    def _wait_while_paused(self) -> None:
        while self._mode == "paused" and not self._stop_event.is_set():
            self._process_commands()
            time.sleep(0.05)

    def _write_outputs(self) -> dict[str, Any]:
        output_dir = self.config.output_dir.expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)
        pred_arr = self._np.asarray(self._pred_actions, dtype=self._np.float32)
        gt_arr = self._np.asarray(self._gt_actions, dtype=self._np.float32)
        if pred_arr.size == 0:
            pred_arr = self._np.empty((0, 0), dtype=self._np.float32)
            gt_arr = self._np.empty((0, 0), dtype=self._np.float32)
        per_joint_mae = (
            self._np.mean(self._np.abs(pred_arr - gt_arr), axis=0)
            if pred_arr.size and gt_arr.size
            else self._np.asarray([], dtype=self._np.float32)
        )
        metrics = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "server_url": self._server_url,
            "server_health": self._health_payload,
            "dataset_root": str(self.config.dataset_root.expanduser()),
            "selected_image_key": self._image_key,
            "total_planned_episodes": self._episode_total,
            "total_planned_frames": self._planned_frame_total,
            "total_evaluated_episodes": len({row["episode_index"] for row in self._successful_rows}),
            "evaluated_frames": int(pred_arr.shape[0]),
            "mean_l1_action_error": float(self._np.mean(self._l1_errors)) if self._l1_errors else 0.0,
            "mean_mse_action_error": float(self._np.mean(self._mse_errors)) if self._mse_errors else 0.0,
            "rmse_action_error": float(self._np.sqrt(self._np.mean(self._mse_errors))) if self._mse_errors else 0.0,
            "per_joint_mean_absolute_error": [float(v) for v in per_joint_mae.tolist()],
            "gripper_action_error": float(per_joint_mae[-1]) if per_joint_mae.size else 0.0,
            "mean_inference_latency_ms": self._mean_latency_ms(),
            "p50_inference_latency_ms": float(self._np.percentile(self._latencies_ms, 50)) if self._latencies_ms else 0.0,
            "p95_inference_latency_ms": float(self._np.percentile(self._latencies_ms, 95)) if self._latencies_ms else 0.0,
            "server_error_count": self._server_error_count,
            "skipped_frame_count": self._skipped_frame_count,
        }
        with (output_dir / "open_loop_metrics.json").open("w", encoding="utf-8") as fp:
            json.dump(metrics, fp, indent=2)
        self._write_csv(output_dir / "open_loop_results.csv")
        self._np.save(output_dir / "pred_actions.npy", pred_arr)
        self._np.save(output_dir / "gt_actions.npy", gt_arr)
        self._np.save(output_dir / "per_joint_mae.npy", per_joint_mae)
        if self.config.save_plots:
            self._write_plots(output_dir, pred_arr, gt_arr, per_joint_mae)
        self._write_report(output_dir / "open_loop_report.md", metrics)
        return metrics

    def _write_csv(self, path: Path) -> None:
        fieldnames = [
            "episode_index",
            "frame_index",
            "timestamp",
            "task",
            "ground_truth_action",
            "predicted_action",
            "action_error_l1",
            "action_error_mse",
            "latency_ms",
            "status",
            "error",
        ]
        with path.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=fieldnames)
            writer.writeheader()
            for row in self._rows:
                writer.writerow({key: row.get(key, "") for key in fieldnames})

    def _write_plots(self, output_dir: Path, pred_arr, gt_arr, per_joint_mae) -> None:
        if pred_arr.size == 0:
            return
        try:
            matplotlib = importlib.import_module("matplotlib")
            matplotlib.use("Agg")
            plt = importlib.import_module("matplotlib.pyplot")
        except Exception as exc:
            self.log.emit(f"Open-loop plot save warning: matplotlib unavailable: {exc}")
            return
        plot_dir = output_dir / "plots"
        plot_dir.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(7, 4))
        plt.bar(list(range(len(per_joint_mae))), per_joint_mae)
        plt.xlabel("Joint index")
        plt.ylabel("Mean absolute error")
        plt.title("Per-joint open-loop action error")
        plt.tight_layout()
        plt.savefig(plot_dir / "per_joint_error_bar.png", dpi=150)
        plt.close()

        if self._latencies_ms:
            plt.figure(figsize=(7, 4))
            plt.hist(self._latencies_ms, bins=min(30, max(5, len(self._latencies_ms) // 2)))
            plt.xlabel("Latency (ms)")
            plt.ylabel("Frames")
            plt.title("VLA server latency")
            plt.tight_layout()
            plt.savefig(plot_dir / "latency_hist.png", dpi=150)
            plt.close()

        first_episode = self._successful_rows[0]["episode_index"] if self._successful_rows else None
        if first_episode is None:
            return
        rows = [row for row in self._successful_rows if row["episode_index"] == first_episode]
        if not rows:
            return
        frames = [int(row["frame_index"]) for row in rows]
        gt_ep = self._np.asarray([row["gt"] for row in rows], dtype=self._np.float32)
        pred_ep = self._np.asarray([row["pred"] for row in rows], dtype=self._np.float32)
        for joint_idx in range(min(pred_ep.shape[1], 6)):
            plt.figure(figsize=(8, 4))
            plt.plot(frames, gt_ep[:, joint_idx], label="ground truth")
            plt.plot(frames, pred_ep[:, joint_idx], label="predicted")
            plt.xlabel("Frame index")
            plt.ylabel(f"Action joint {joint_idx}")
            plt.title(f"Predicted vs GT joint {joint_idx}, episode {first_episode}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(plot_dir / f"pred_vs_gt_joint_{joint_idx}_episode_{first_episode}.png", dpi=150)
            plt.close()

    def _write_report(self, path: Path, metrics: dict[str, Any]) -> None:
        tunnel = (
            "caffeinate -dimsu ssh -i ~/.ssh/id_ed25519 -p 20016 -N -g "
            "-L '*:5556:127.0.0.1:5556' root@183.222.230.88"
        )
        lines = [
            "# VLA Open-Loop Evaluation Report",
            "",
            f"- Created: {metrics['created_at']}",
            f"- Server URL: {metrics['server_url']}",
            f"- Server health: `{json.dumps(metrics['server_health'], ensure_ascii=False)}`",
            f"- Dataset root: `{metrics['dataset_root']}`",
            f"- Selected image key: `{metrics['selected_image_key']}`",
            f"- Planned episodes: {metrics['total_planned_episodes']}",
            f"- Evaluated episodes: {metrics['total_evaluated_episodes']}",
            f"- Evaluated frames: {metrics['evaluated_frames']}",
            "",
            "## Metrics",
            "",
            f"- Mean L1 action error: {metrics['mean_l1_action_error']:.6f}",
            f"- Mean MSE action error: {metrics['mean_mse_action_error']:.6f}",
            f"- RMSE action error: {metrics['rmse_action_error']:.6f}",
            f"- Per-joint MAE: {metrics['per_joint_mean_absolute_error']}",
            f"- Gripper action error: {metrics['gripper_action_error']:.6f}",
            f"- Mean latency: {metrics['mean_inference_latency_ms']:.2f} ms",
            f"- p50 latency: {metrics['p50_inference_latency_ms']:.2f} ms",
            f"- p95 latency: {metrics['p95_inference_latency_ms']:.2f} ms",
            f"- Server errors: {metrics['server_error_count']}",
            f"- Skipped frames: {metrics['skipped_frame_count']}",
            "",
            "## Reproduce Connection",
            "",
            "Run the VLA policy server on the GPU machine, then run this Mac tunnel:",
            "",
            f"```bash\n{tunnel}\n```",
            "",
            "Ubuntu/eai10 then connects to the Mac LAN address and calls `/predict`.",
            "",
            "## Interpretation",
            "",
            "Open-loop error checks whether policy actions match recorded demonstrations on fixed observations. "
            "It does not prove closed-loop robot success.",
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _save_sample_image(self, rgb, episode_index: int, frame_index: int) -> None:
        sample_dir = self.config.output_dir.expanduser() / "sample_images"
        sample_dir.mkdir(parents=True, exist_ok=True)
        path = sample_dir / f"sample_episode_{episode_index}_frame_{frame_index}.jpg"
        try:
            _save_rgb_jpeg(rgb, path)
            self._sample_image_count += 1
        except Exception as exc:
            self.log.emit(f"Open-loop sample image save warning: {exc}")

    def _mean_latency_ms(self) -> float:
        return sum(self._latencies_ms) / len(self._latencies_ms) if self._latencies_ms else 0.0

    def _mean_l1(self) -> float:
        return sum(self._l1_errors) / len(self._l1_errors) if self._l1_errors else 0.0

    def _emit_status(self) -> None:
        self.status_changed.emit(
            VLAOpenLoopStats(
                episode_position=self._episode_position,
                episode_total=max(self._episode_total, 1),
                frame_position=self._frame_position,
                frame_total=max(self._frame_total, 1),
                mode=self._mode,
                mean_l1=self._mean_l1(),
                mean_latency_ms=self._mean_latency_ms(),
            )
        )


class _LocalLeRobotDataset:
    def __init__(self, repo_id: str, root: Path, meta, reader) -> None:
        self.repo_id = repo_id
        self.root = root
        self.meta = meta
        self.reader = reader

    @property
    def features(self) -> dict[str, dict]:
        return self.meta.features

    @property
    def num_episodes(self) -> int:
        return self.reader.num_episodes

    def __len__(self) -> int:
        return self.reader.num_frames

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.reader.get_item(idx)

    def select_columns(self, column_names: str | list[str]):
        if isinstance(column_names, str):
            column_names = [column_names]
        return self.reader.hf_dataset.select_columns(column_names)

    def get_raw_item(self, idx: int) -> dict[str, Any]:
        return self.reader.hf_dataset[idx]


def _scalar_to_int(value: Any) -> int:
    if hasattr(value, "item"):
        value = value.item()
    return int(value)


def _format_url_error(exc: BaseException) -> str:
    reason = getattr(exc, "reason", None)
    if reason is not None:
        return str(reason)
    return str(exc)


def _scalar_to_float(value: Any) -> float | str:
    if value == "":
        return ""
    if hasattr(value, "item"):
        value = value.item()
    try:
        return float(value)
    except Exception:
        return ""


def _to_vector(value: Any, np_module):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    elif hasattr(value, "numpy"):
        value = value.numpy()
    return np_module.asarray(value, dtype=np_module.float32).reshape(-1)


def _image_to_rgb_uint8(value: Any, np_module):
    if hasattr(value, "convert"):
        arr = np_module.asarray(value.convert("RGB"))
    elif isinstance(value, dict):
        if value.get("bytes"):
            from PIL import Image

            arr = np_module.asarray(Image.open(BytesIO(value["bytes"])).convert("RGB"))
        elif value.get("path"):
            from PIL import Image

            arr = np_module.asarray(Image.open(value["path"]).convert("RGB"))
        else:
            raise RuntimeError("Unsupported dataset image dictionary format.")
    elif hasattr(value, "detach"):
        arr = value.detach().cpu().numpy()
    elif hasattr(value, "numpy"):
        arr = value.numpy()
    else:
        arr = np_module.asarray(value)
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3, 4):
        arr = np_module.moveaxis(arr, 0, -1)
    if arr.ndim == 2:
        arr = np_module.repeat(arr[..., None], 3, axis=2)
    if arr.ndim != 3:
        raise RuntimeError(f"Unsupported image shape: {arr.shape}")
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.shape[-1] == 1:
        arr = np_module.repeat(arr, 3, axis=2)
    if arr.dtype != np_module.uint8:
        max_value = float(arr.max()) if arr.size else 0.0
        if max_value <= 1.0:
            arr = arr * 255.0
        arr = np_module.clip(arr, 0, 255).astype(np_module.uint8)
    return arr


def _encode_jpeg_base64(rgb) -> str:
    try:
        cv2 = importlib.import_module("cv2")
        bgr = rgb[..., ::-1]
        ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            raise RuntimeError("cv2.imencode returned false")
        return base64.b64encode(encoded.tobytes()).decode("ascii")
    except Exception:
        from PIL import Image

        buffer = BytesIO()
        Image.fromarray(rgb).save(buffer, format="JPEG", quality=90)
        return base64.b64encode(buffer.getvalue()).decode("ascii")


def _save_rgb_jpeg(rgb, path: Path) -> None:
    try:
        cv2 = importlib.import_module("cv2")
        cv2.imwrite(str(path), rgb[..., ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    except Exception:
        from PIL import Image

        Image.fromarray(rgb).save(path, format="JPEG", quality=90)
