from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from eai_learning.config import VLAConfig


def write_vla_report(
    config: VLAConfig,
    trials: list[dict[str, Any]],
    *,
    average_latency_ms: float,
    mean_action_delta: float,
    max_action_delta_observed: float,
    clamp_count: int,
) -> Path:
    output_dir = Path(config.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    success_count = sum(1 for trial in trials if trial.get("result") == "success")
    fail_count = sum(1 for trial in trials if trial.get("result") == "fail")
    skip_count = sum(1 for trial in trials if trial.get("result") == "skip")
    total = int(config.num_trials)
    success_rate = success_count / total if total > 0 else 0.0
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "server_host": config.server_host,
        "server_port": config.server_port,
        "task": config.task,
        "camera": {
            "serial": config.front_camera_serial,
            "width": config.front_width,
            "height": config.front_height,
            "fps": config.front_fps,
            "color_format": config.front_color_format,
            "front_key": config.front_camera_key,
            "use_gripper_camera": config.use_gripper_camera,
            "gripper_source": config.gripper_camera_source,
            "gripper_key": config.gripper_camera_key,
        },
        "robot": {
            "follower_port": config.follower_port,
            "follower_id": config.follower_id,
            "robot_type": config.robot_type,
        },
        "settings": {
            "total_trials": total,
            "duration_s": config.duration_s,
            "control_fps": config.control_fps,
            "timeout_s": config.timeout_s,
            "max_action_delta": config.max_action_delta,
            "dry_run": config.dry_run,
        },
        "results": {
            "success": success_count,
            "fail": fail_count,
            "skip": skip_count,
            "success_rate": success_rate,
            "average_latency_ms": average_latency_ms,
            "mean_action_delta": mean_action_delta,
            "max_action_delta_observed": max_action_delta_observed,
            "clamp_count": clamp_count,
        },
        "trials": trials,
    }
    json_path = output_dir / "vla_eval_log.json"
    with json_path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)

    report_path = output_dir / "vla_report.md"
    with report_path.open("w", encoding="utf-8") as fp:
        fp.write(_markdown_report(payload))
    return report_path


def _markdown_report(payload: dict[str, Any]) -> str:
    total = int(payload["settings"]["total_trials"])
    result = payload["results"]
    trials = payload["trials"]
    trial_rows = "\n".join(
        "| {idx} | {result} | {frames} | {latency:.1f} | {mean_delta:.3f} | {max_delta:.3f} | {clamps} | {image} |".format(
            idx=int(trial.get("trial_index", 0)) + 1,
            result=trial.get("result", "pending"),
            frames=int(trial.get("frames", 0)),
            latency=float(trial.get("average_latency_ms", 0.0)),
            mean_delta=float(trial.get("mean_action_delta", 0.0)),
            max_delta=float(trial.get("max_action_delta", 0.0)),
            clamps=int(trial.get("clamp_count", 0)),
            image=trial.get("image_path", ""),
        )
        for trial in trials
    )
    if not trial_rows:
        trial_rows = "| - | no completed trials | 0 | 0 | 0 | 0 | 0 | |"
    return f"""# VLA Evaluation Report

Generated: {payload["generated_at"]}

## Remote Policy Server

- Server URL: http://{payload["server_host"]}:{payload["server_port"]}
- Model selection: configured by the command running on the GPU server.

## Environment And Hardware

- Robot: {payload["robot"]["robot_type"]} follower
- Follower port/id: {payload["robot"]["follower_port"]} / {payload["robot"]["follower_id"]}
- Front camera: RealSense {payload["camera"]["serial"]}, {payload["camera"]["width"]}x{payload["camera"]["height"]} @ {payload["camera"]["fps"]} fps, {payload["camera"]["color_format"]}
- Front camera key: {payload["camera"]["front_key"]}
- Gripper camera enabled: {payload["camera"]["use_gripper_camera"]}
- Gripper source/key: {payload["camera"]["gripper_source"]} / {payload["camera"]["gripper_key"]}
- Dry run: {payload["settings"]["dry_run"]}

## Reproducible Startup

GPU server:

```bash
cd /path/to/eai10
python3 vla_policy_server.py [model-specific arguments] \\
  --host 127.0.0.1 \\
  --port {payload["server_port"]}
```

Use the exact server command from the GPU machine for pi0, pi0.5, XVLA, SmolVLA, or any other compatible VLA backend.

Mac bridge:

```bash
caffeinate -dimsu ssh -i ~/.ssh/id_ed25519 -p 20016 -N -g \\
  -L '*:{payload["server_port"]}:127.0.0.1:{payload["server_port"]}' \\
  root@183.222.230.88
```

Ubuntu robot:

```bash
curl http://MAC_LAN_IP:{payload["server_port"]}/health
cd /path/to/eai10/eai_learning
python -m eai_learning.app
```

## Inference Pipeline

Input per control step: front RGB image, optional gripper RGB image, SO101 follower joint state, and text task.

Remote inference returns an action or action chunk. The Ubuntu robot computer clamps action deltas locally before sending any real motor command.

Task instruction: {payload["task"]}

## Metrics

- Total target trials: {total}
- Successful runs: {result["success"]}/{total}
- Failed runs: {result["fail"]}
- Skipped runs: {result["skip"]}
- Success rate: {result["success_rate"]:.3f}
- Average server latency: {result["average_latency_ms"]:.1f} ms
- Mean absolute action delta: {result["mean_action_delta"]:.3f}
- Max action delta observed: {result["max_action_delta_observed"]:.3f}
- Clamp events: {result["clamp_count"]}

## Trial Table

| Trial | Result | Frames | Avg latency ms | Mean action delta | Max action delta | Clamp count | Visual evidence |
|---:|---|---:|---:|---:|---:|---:|---|
{trial_rows}

## Submission Contents

- Environment config and startup instructions: this report
- Inference command record: startup commands above
- Evaluation result: metrics and trial table above
- Visual evidence: image paths listed in the trial table
"""
