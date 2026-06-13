from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any


def write_open_loop_outputs(
    *,
    workflow_label: str,
    output_dir: Path,
    rows: list[dict[str, Any]],
    pred_actions,
    gt_actions,
    latencies_ms: list[float],
    metadata: dict[str, Any],
    np_module,
    save_plots: bool,
) -> dict[str, Any]:
    output_dir = output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_arr = np_module.asarray(pred_actions, dtype=np_module.float32)
    gt_arr = np_module.asarray(gt_actions, dtype=np_module.float32)
    if pred_arr.size == 0:
        pred_arr = np_module.empty((0, 0), dtype=np_module.float32)
        gt_arr = np_module.empty((0, 0), dtype=np_module.float32)
    per_joint_mae = (
        np_module.mean(np_module.abs(pred_arr - gt_arr), axis=0)
        if pred_arr.size and gt_arr.size
        else np_module.asarray([], dtype=np_module.float32)
    )
    l1_errors = [float(row["action_error_l1"]) for row in rows if row.get("status") == "ok"]
    mse_errors = [float(row["action_error_mse"]) for row in rows if row.get("status") == "ok"]
    successful_rows = [row for row in rows if row.get("status") == "ok"]
    metrics = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "workflow": workflow_label,
        **metadata,
        "total_evaluated_episodes": len({row["episode_index"] for row in successful_rows}),
        "evaluated_frames": int(pred_arr.shape[0]),
        "mean_l1_action_error": float(np_module.mean(l1_errors)) if l1_errors else 0.0,
        "mean_mse_action_error": float(np_module.mean(mse_errors)) if mse_errors else 0.0,
        "rmse_action_error": float(np_module.sqrt(np_module.mean(mse_errors))) if mse_errors else 0.0,
        "per_joint_mean_absolute_error": [float(v) for v in per_joint_mae.tolist()],
        "gripper_action_error": float(per_joint_mae[-1]) if per_joint_mae.size else 0.0,
        "mean_inference_latency_ms": float(np_module.mean(latencies_ms)) if latencies_ms else 0.0,
        "p50_inference_latency_ms": float(np_module.percentile(latencies_ms, 50)) if latencies_ms else 0.0,
        "p95_inference_latency_ms": float(np_module.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
        "error_frame_count": len([row for row in rows if row.get("status") != "ok"]),
    }
    with (output_dir / "open_loop_metrics.json").open("w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=2)
    _write_csv(output_dir / "open_loop_results.csv", rows)
    np_module.save(output_dir / "pred_actions.npy", pred_arr)
    np_module.save(output_dir / "gt_actions.npy", gt_arr)
    np_module.save(output_dir / "per_joint_mae.npy", per_joint_mae)
    if save_plots:
        _write_plots(output_dir, pred_arr, gt_arr, per_joint_mae, latencies_ms, successful_rows, np_module)
    _write_report(output_dir / "open_loop_report.md", workflow_label, metrics)
    return metrics


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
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
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def _write_plots(output_dir: Path, pred_arr, gt_arr, per_joint_mae, latencies_ms, successful_rows, np_module) -> None:
    if pred_arr.size == 0:
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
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

    if latencies_ms:
        plt.figure(figsize=(7, 4))
        plt.hist(latencies_ms, bins=min(30, max(5, len(latencies_ms) // 2)))
        plt.xlabel("Latency (ms)")
        plt.ylabel("Frames")
        plt.title("Open-loop inference latency")
        plt.tight_layout()
        plt.savefig(plot_dir / "latency_hist.png", dpi=150)
        plt.close()

    first_episode = successful_rows[0]["episode_index"] if successful_rows else None
    if first_episode is None:
        return
    rows = [row for row in successful_rows if row["episode_index"] == first_episode]
    frames = [int(row["frame_index"]) for row in rows]
    gt_ep = np_module.asarray([row["_gt"] for row in rows], dtype=np_module.float32)
    pred_ep = np_module.asarray([row["_pred"] for row in rows], dtype=np_module.float32)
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


def _write_report(path: Path, workflow_label: str, metrics: dict[str, Any]) -> None:
    lines = [
        f"# {workflow_label} Open-Loop Evaluation Report",
        "",
        f"- Created: {metrics['created_at']}",
        f"- Workflow: {workflow_label}",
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
        f"- Error frames: {metrics['error_frame_count']}",
        "",
        "## Metadata",
        "",
    ]
    for key, value in metrics.items():
        if key in {
            "created_at",
            "workflow",
            "total_evaluated_episodes",
            "evaluated_frames",
            "mean_l1_action_error",
            "mean_mse_action_error",
            "rmse_action_error",
            "per_joint_mean_absolute_error",
            "gripper_action_error",
            "mean_inference_latency_ms",
            "p50_inference_latency_ms",
            "p95_inference_latency_ms",
            "error_frame_count",
        }:
            continue
        lines.append(f"- {key}: `{value}`")
    lines += [
        "",
        "## Interpretation",
        "",
        "Open-loop error checks whether policy actions match recorded demonstrations on fixed observations. "
        "It does not prove closed-loop robot success.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
