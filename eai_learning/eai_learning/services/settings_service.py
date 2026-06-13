from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from eai_learning.config import (
    CameraConfig,
    CalibrationConfig,
    DEFAULT_CAMERA_FORMAT,
    DEFAULT_CALIBRATION_OUTPUT_DIR,
    DEFAULT_DP_CHECKPOINT,
    DEFAULT_DP_CONTROL_FPS,
    DEFAULT_DP_DATASET_FPS,
    DEFAULT_DP_DATASET_ROOT,
    DEFAULT_DP_DURATION_S,
    DEFAULT_DP_LEROBOT_SOURCE,
    DEFAULT_DP_NUM_EPISODES,
    DEFAULT_DP_OPEN_LOOP_OUTPUT_DIR,
    DEFAULT_DP_POLICY_EPISODES,
    DEFAULT_DP_REPO_ID,
    DEFAULT_DP_REMOTE_SERVER_PORT,
    DEFAULT_DP_REMOTE_TIMEOUT_S,
    DEFAULT_DP_TASK,
    DEFAULT_DP3_OPEN_LOOP_OUTPUT_DIR,
    DEFAULT_DP3_OPEN_LOOP_ZARR_PATH,
    DEFAULT_EE_FRAME,
    DEFAULT_EXPORT_EXTRINSICS_PATH,
    DEFAULT_EXPORT_OUTPUT_NAME,
    DEFAULT_EXPORT_RAW_DIR,
    DEFAULT_FOLLOWER_ID,
    DEFAULT_LEADER_ID,
    DEFAULT_MARKER_DICTIONARY,
    DEFAULT_MARKER_SIZE_M,
    DEFAULT_PI0_DATASET_FPS,
    DEFAULT_PI0_DATASET_ROOT,
    DEFAULT_PI0_LEROBOT_SOURCE,
    DEFAULT_PI0_NUM_EPISODES,
    DEFAULT_PI0_POLICY_EPISODES,
    DEFAULT_PI0_REPO_ID,
    DEFAULT_PI0_SERVER_HOST,
    DEFAULT_PI0_SERVER_PORT,
    DEFAULT_PI0_TASK,
    DEFAULT_PI0_TIMEOUT_S,
    DEFAULT_POINTCLOUD_DATA_DIR,
    DEFAULT_POINTCLOUD_OUT_DIR,
    DEFAULT_POINTCLOUD_VIEWER_PORT,
    DEFAULT_RECORD_DATASET_FPS,
    DEFAULT_RECORD_DATASET_ROOT,
    DEFAULT_RECORD_EPISODE_TIME_S,
    DEFAULT_RECORD_NUM_EPISODES,
    DEFAULT_RECORD_RESET_TIME_S,
    DEFAULT_RECORD_TASK,
    DEFAULT_RUN_POLICY_CHECKPOINT,
    DEFAULT_RUN_POLICY_DP3_ROOT,
    DEFAULT_RUN_POLICY_EXTRINSICS_PATH,
    DEFAULT_TELEOP_HZ,
    DEFAULT_URDF_PATH,
    DEFAULT_VLA_CONTROL_FPS,
    DEFAULT_VLA_DATASET_FPS,
    DEFAULT_VLA_DATASET_ROOT,
    DEFAULT_VLA_DURATION_S,
    DEFAULT_VLA_LEROBOT_SOURCE,
    DEFAULT_VLA_NUM_EPISODES,
    DEFAULT_VLA_NUM_TRIALS,
    DEFAULT_VLA_OPEN_LOOP_DATASET_ROOT,
    DEFAULT_VLA_OPEN_LOOP_OUTPUT_DIR,
    DEFAULT_VLA_OUTPUT_DIR,
    DEFAULT_VLA_REPO_ID,
    DEFAULT_VLA_SERVER_PORT,
    DEFAULT_VLA_TASK,
    DEFAULT_VLA_TIMEOUT_S,
    DPConfig,
    DP3OpenLoopConfig,
    DPOpenLoopConfig,
    DPRemotePolicyConfig,
    DPRunPolicyConfig,
    ExportConfig,
    Pi0Config,
    Pi0RunPolicyConfig,
    PointCloudConfig,
    RecordConfig,
    RunPolicyConfig,
    TeleopConfig,
    VLAConfig,
    VLAOpenLoopConfig,
)


class SettingsStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or Path.home() / ".config" / "eai10" / "settings.json"
        self._data = self._load()

    def camera_config(self) -> CameraConfig | None:
        data = self._data.get("camera", {})
        try:
            return CameraConfig(
                serial=str(data["serial"]),
                width=int(data["width"]),
                height=int(data["height"]),
                fps=int(data["fps"]),
                color_format=str(data.get("color_format", DEFAULT_CAMERA_FORMAT)),
            )
        except Exception:
            return None

    def save_camera_config(self, config: CameraConfig) -> None:
        self._data["camera"] = asdict(config)
        self._save()

    def teleop_config(self) -> TeleopConfig:
        data = self._data.get("teleop", {})
        return TeleopConfig(
            follower_port=str(data.get("follower_port", "")),
            follower_id=str(data.get("follower_id", DEFAULT_FOLLOWER_ID)),
            leader_port=str(data.get("leader_port", "")),
            leader_id=str(data.get("leader_id", DEFAULT_LEADER_ID)),
            calibrate_follower=bool(data.get("calibrate_follower", False)),
            calibrate_leader=bool(data.get("calibrate_leader", False)),
            control_hz=float(data.get("control_hz", DEFAULT_TELEOP_HZ)),
        )

    def save_teleop_config(self, config: TeleopConfig) -> None:
        self._data["teleop"] = asdict(config)
        self._save()

    def calibration_config(self) -> CalibrationConfig:
        data = self._data.get("calibration", {})
        return CalibrationConfig(
            output_dir=Path(str(data.get("output_dir", DEFAULT_CALIBRATION_OUTPUT_DIR))),
            follower_port=str(data.get("follower_port", "")),
            follower_id=str(data.get("follower_id", DEFAULT_FOLLOWER_ID)),
            leader_port=str(data.get("leader_port", "")),
            leader_id=str(data.get("leader_id", DEFAULT_LEADER_ID)),
            urdf_path=Path(str(data.get("urdf_path", DEFAULT_URDF_PATH))),
            ee_frame=str(data.get("ee_frame", DEFAULT_EE_FRAME)),
            marker_type=str(data.get("marker_type", "AprilTag/ArUco")),
            dictionary=str(data.get("dictionary", DEFAULT_MARKER_DICTIONARY)),
            marker_size_m=float(data.get("marker_size_m", DEFAULT_MARKER_SIZE_M)),
            save_depth=bool(data.get("save_depth", False)),
            robot_calibrate=bool(data.get("robot_calibrate", False)),
        )

    def save_calibration_config(self, config: CalibrationConfig) -> None:
        data = asdict(config)
        data["output_dir"] = str(config.output_dir)
        data["urdf_path"] = str(config.urdf_path)
        self._data["calibration"] = data
        self._save()

    def pointcloud_config(self, camera_config: CameraConfig) -> PointCloudConfig:
        data = self._data.get("pointcloud", {})
        fallback_data_dir = DEFAULT_POINTCLOUD_DATA_DIR
        if not data and isinstance(self._data.get("calibration"), dict):
            calibration_dir = self._data["calibration"].get("output_dir")
            if calibration_dir:
                fallback_data_dir = Path(str(calibration_dir))
        data_dir = Path(str(data.get("data_dir", fallback_data_dir)))
        extrinsics_default = data_dir / "eye_to_hand_extrinsics.base_T_camera.npy"
        workspace = data.get("workspace", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        try:
            workspace_tuple = tuple(float(value) for value in workspace)
            if len(workspace_tuple) != 6:
                raise ValueError
        except Exception:
            workspace_tuple = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return PointCloudConfig(
            camera_serial=camera_config.serial,
            width=camera_config.width,
            height=camera_config.height,
            fps=camera_config.fps,
            color_format=camera_config.color_format,
            data_dir=data_dir,
            run_solve_first=bool(data.get("run_solve_first", True)),
            solve_method=str(data.get("solve_method", "park")),
            extrinsics_path=Path(str(data.get("extrinsics_path", extrinsics_default))),
            out_dir=Path(str(data.get("out_dir", DEFAULT_POINTCLOUD_OUT_DIR))),
            min_depth=float(data.get("min_depth", 0.15)),
            max_depth=float(data.get("max_depth", 1.2)),
            stride=int(data.get("stride", 2)),
            num_points=int(data.get("num_points", 1024)),
            workspace=workspace_tuple,  # type: ignore[arg-type]
            workspace_enabled=bool(data.get("workspace_enabled", False)),
            viewer_port=int(data.get("viewer_port", DEFAULT_POINTCLOUD_VIEWER_PORT)),
            viewer_title=str(data.get("viewer_title", "Cropped D455 Point Cloud")),
            open_browser=bool(data.get("open_browser", True)),
        )

    def save_pointcloud_config(self, config: PointCloudConfig) -> None:
        data = asdict(config)
        data["data_dir"] = str(config.data_dir)
        data["extrinsics_path"] = str(config.extrinsics_path)
        data["out_dir"] = str(config.out_dir)
        data["workspace"] = list(config.workspace)
        self._data["pointcloud"] = data
        self._save()

    def record_config(self, camera_config: CameraConfig) -> RecordConfig:
        data = self._data.get("record", {})
        dataset_root = Path(str(data.get("dataset_root", DEFAULT_RECORD_DATASET_ROOT)))
        lerobot_root = Path(str(data.get("lerobot_root", dataset_root / "lerobot_v3")))
        return RecordConfig(
            follower_port=str(data.get("follower_port", "")),
            follower_id=str(data.get("follower_id", DEFAULT_FOLLOWER_ID)),
            leader_port=str(data.get("leader_port", "")),
            leader_id=str(data.get("leader_id", DEFAULT_LEADER_ID)),
            camera_serial=camera_config.serial,
            width=camera_config.width,
            height=camera_config.height,
            camera_fps=camera_config.fps,
            color_format=camera_config.color_format,
            dataset_root=dataset_root,
            num_episodes=int(data.get("num_episodes", DEFAULT_RECORD_NUM_EPISODES)),
            episode_time_s=float(data.get("episode_time_s", DEFAULT_RECORD_EPISODE_TIME_S)),
            reset_time_s=float(data.get("reset_time_s", DEFAULT_RECORD_RESET_TIME_S)),
            dataset_fps=float(data.get("dataset_fps", DEFAULT_RECORD_DATASET_FPS)),
            task=str(data.get("task", DEFAULT_RECORD_TASK)),
            urdf_path=Path(str(data.get("urdf_path", DEFAULT_URDF_PATH))),
            ee_frame=str(data.get("ee_frame", DEFAULT_EE_FRAME)),
            robot_calibrate=bool(data.get("robot_calibrate", False)),
            teleop_calibrate=bool(data.get("teleop_calibrate", False)),
            lerobot_enabled=bool(data.get("lerobot_enabled", True)),
            lerobot_root=lerobot_root,
            use_videos=bool(data.get("use_videos", True)),
            overwrite_dataset=False,
        )

    def save_record_config(self, config: RecordConfig) -> None:
        data = asdict(config)
        data["dataset_root"] = str(config.dataset_root)
        data["urdf_path"] = str(config.urdf_path)
        data["lerobot_root"] = str(config.lerobot_root)
        data.pop("repo_id", None)
        data.pop("lerobot_repo_id", None)
        data.pop("overwrite_dataset", None)
        self._data["record"] = data
        self._save()

    def export_config(self) -> ExportConfig:
        data = self._data.get("export", {})
        raw_dir_default = DEFAULT_EXPORT_RAW_DIR
        record_data = self._data.get("record", {})
        if isinstance(record_data, dict) and record_data.get("dataset_root"):
            raw_dir_default = Path(str(record_data["dataset_root"])) / "raw_rgbd"

        raw_dir = Path(str(data.get("raw_dir", raw_dir_default)))
        output_default = raw_dir.parent / DEFAULT_EXPORT_OUTPUT_NAME

        extrinsics_default = DEFAULT_EXPORT_EXTRINSICS_PATH
        pointcloud_data = self._data.get("pointcloud", {})
        if isinstance(pointcloud_data, dict) and pointcloud_data.get("extrinsics_path"):
            extrinsics_default = Path(str(pointcloud_data["extrinsics_path"]))
        else:
            calibration_data = self._data.get("calibration", {})
            if isinstance(calibration_data, dict) and calibration_data.get("output_dir"):
                extrinsics_default = (
                    Path(str(calibration_data["output_dir"])) / "eye_to_hand_extrinsics.base_T_camera.npy"
                )

        workspace = data.get("workspace", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        try:
            workspace_tuple = tuple(float(value) for value in workspace)
            if len(workspace_tuple) != 6:
                raise ValueError
        except Exception:
            workspace_tuple = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        return ExportConfig(
            raw_dir=raw_dir,
            output_zarr_path=Path(str(data.get("output_zarr_path", output_default))),
            extrinsics_path=Path(str(data.get("extrinsics_path", extrinsics_default))),
            num_points=int(data.get("num_points", 1024)),
            stride=int(data.get("stride", 2)),
            workspace_enabled=bool(data.get("workspace_enabled", False)),
            workspace=workspace_tuple,  # type: ignore[arg-type]
            overwrite=bool(data.get("overwrite", True)),
            min_depth=float(data.get("min_depth", 0.15)),
            max_depth=float(data.get("max_depth", 1.5)),
            sample_method=str(data.get("sample_method", "random")),
            voxel_size=float(data.get("voxel_size", 0.005)),
        )

    def save_export_config(self, config: ExportConfig) -> None:
        data = asdict(config)
        data["raw_dir"] = str(config.raw_dir)
        data["output_zarr_path"] = str(config.output_zarr_path)
        data["extrinsics_path"] = str(config.extrinsics_path)
        data["workspace"] = list(config.workspace)
        self._data["export"] = data
        self._save()

    def run_policy_config(self, camera_config: CameraConfig) -> RunPolicyConfig:
        data = self._data.get("run_policy", {})

        extrinsics_default = DEFAULT_RUN_POLICY_EXTRINSICS_PATH
        for key in ("export", "pointcloud"):
            value = self._data.get(key, {})
            if isinstance(value, dict) and value.get("extrinsics_path"):
                extrinsics_default = Path(str(value["extrinsics_path"]))
                break
        else:
            calibration_data = self._data.get("calibration", {})
            if isinstance(calibration_data, dict) and calibration_data.get("output_dir"):
                extrinsics_default = (
                    Path(str(calibration_data["output_dir"])) / "eye_to_hand_extrinsics.base_T_camera.npy"
                )

        workspace = data.get("workspace", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        try:
            workspace_tuple = tuple(float(value) for value in workspace)
            if len(workspace_tuple) != 6:
                raise ValueError
        except Exception:
            workspace_tuple = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        return RunPolicyConfig(
            checkpoint_path=Path(str(data.get("checkpoint_path", DEFAULT_RUN_POLICY_CHECKPOINT))),
            dp3_root=Path(str(data.get("dp3_root", DEFAULT_RUN_POLICY_DP3_ROOT))),
            follower_port=str(data.get("follower_port", "")),
            follower_id=str(data.get("follower_id", DEFAULT_FOLLOWER_ID)),
            robot_calibrate=bool(data.get("robot_calibrate", False)),
            camera_serial=camera_config.serial,
            width=camera_config.width,
            height=camera_config.height,
            camera_fps=camera_config.fps,
            color_format=camera_config.color_format,
            extrinsics_path=Path(str(data.get("extrinsics_path", extrinsics_default))),
            num_points=int(data.get("num_points", 1024)),
            min_depth=float(data.get("min_depth", 0.15)),
            max_depth=float(data.get("max_depth", 1.5)),
            stride=int(data.get("stride", 2)),
            workspace_enabled=bool(data.get("workspace_enabled", False)),
            workspace=workspace_tuple,  # type: ignore[arg-type]
            sample_method=str(data.get("sample_method", "voxel-average")),
            voxel_size=float(data.get("voxel_size", 0.002)),
            control_fps=float(data.get("control_fps", 5.0)),
            duration_s=float(data.get("duration_s", 20.0)),
            num_policy_episodes=int(data.get("num_policy_episodes", 1)),
            device=str(data.get("device", "cuda:0")),
            num_inference_steps=int(data.get("num_inference_steps", 1)),
            max_action_delta=float(data.get("max_action_delta", 60.0)),
            dry_run=bool(data.get("dry_run", True)),
        )

    def save_run_policy_config(self, config: RunPolicyConfig) -> None:
        data = asdict(config)
        data["checkpoint_path"] = str(config.checkpoint_path)
        data["dp3_root"] = str(config.dp3_root)
        data["extrinsics_path"] = str(config.extrinsics_path)
        data["workspace"] = list(config.workspace)
        self._data["run_policy"] = data
        self._save()

    def dp_config(self) -> DPConfig:
        data = self._data.get("dp", {})
        default_source = DEFAULT_DP_LEROBOT_SOURCE if DEFAULT_DP_LEROBOT_SOURCE.exists() else "installed"
        return DPConfig(
            lerobot_source=Path(str(data.get("lerobot_source", default_source)))
            if str(data.get("lerobot_source", default_source)) != "installed"
            else "installed",
            robot_type=str(data.get("robot_type", "so101_follower")),
            follower_port=str(data.get("follower_port", "")),
            follower_id=str(data.get("follower_id", DEFAULT_FOLLOWER_ID)),
            leader_port=str(data.get("leader_port", "")),
            leader_id=str(data.get("leader_id", DEFAULT_LEADER_ID)),
            front_camera_serial=str(data.get("front_camera_serial", "")),
            front_width=int(data.get("front_width", 640)),
            front_height=int(data.get("front_height", 480)),
            front_fps=int(data.get("front_fps", 30)),
            front_color_format=str(data.get("front_color_format", DEFAULT_CAMERA_FORMAT)),
            front_camera_key=str(data.get("front_camera_key", "observation.images.front")),
            use_gripper_camera=bool(data.get("use_gripper_camera", False)),
            gripper_camera_source=str(data.get("gripper_camera_source", "0")),
            gripper_camera_key=str(data.get("gripper_camera_key", "observation.images.gripper")),
            task=str(data.get("task", DEFAULT_DP_TASK)),
            dataset_repo_id=str(data.get("dataset_repo_id", DEFAULT_DP_REPO_ID)),
            dataset_root=Path(str(data.get("dataset_root", DEFAULT_DP_DATASET_ROOT))),
            dataset_fps=float(data.get("dataset_fps", DEFAULT_DP_DATASET_FPS)),
            num_episodes=int(data.get("num_episodes", DEFAULT_DP_NUM_EPISODES)),
            use_videos=bool(data.get("use_videos", True)),
            robot_calibrate=bool(data.get("robot_calibrate", False)),
            teleop_calibrate=bool(data.get("teleop_calibrate", False)),
        )

    def save_dp_config(self, config: DPConfig) -> None:
        data = asdict(config)
        data["lerobot_source"] = str(config.lerobot_source)
        data["dataset_root"] = str(config.dataset_root)
        self._data["dp"] = data
        self._save()

    def dp_run_policy_config(self, setup: DPConfig) -> DPRunPolicyConfig:
        data = self._data.get("dp_run_policy", {})
        return DPRunPolicyConfig(
            checkpoint_path=Path(str(data.get("checkpoint_path", DEFAULT_DP_CHECKPOINT))),
            lerobot_source=Path(str(data.get("lerobot_source", setup.lerobot_source)))
            if str(data.get("lerobot_source", setup.lerobot_source)) != "installed"
            else "installed",
            robot_type=str(data.get("robot_type", setup.robot_type)),
            follower_port=str(data.get("follower_port", setup.follower_port)),
            follower_id=str(data.get("follower_id", setup.follower_id)),
            robot_calibrate=bool(data.get("robot_calibrate", setup.robot_calibrate)),
            front_camera_serial=setup.front_camera_serial,
            front_width=setup.front_width,
            front_height=setup.front_height,
            front_fps=setup.front_fps,
            front_color_format=setup.front_color_format,
            front_camera_key=str(data.get("front_camera_key", setup.front_camera_key)),
            use_gripper_camera=bool(data.get("use_gripper_camera", setup.use_gripper_camera)),
            gripper_camera_source=str(data.get("gripper_camera_source", setup.gripper_camera_source)),
            gripper_camera_key=str(data.get("gripper_camera_key", setup.gripper_camera_key)),
            task=str(data.get("task", setup.task)),
            device=str(data.get("device", _default_torch_device())),
            use_amp=bool(data.get("use_amp", _default_use_amp())),
            control_fps=float(data.get("control_fps", DEFAULT_DP_CONTROL_FPS)),
            duration_s=float(data.get("duration_s", DEFAULT_DP_DURATION_S)),
            num_episodes=int(data.get("num_episodes", DEFAULT_DP_POLICY_EPISODES)),
            max_action_delta=float(data.get("max_action_delta", 60.0)),
            dry_run=bool(data.get("dry_run", True)),
        )

    def save_dp_run_policy_config(self, config: DPRunPolicyConfig) -> None:
        data = asdict(config)
        data["checkpoint_path"] = str(config.checkpoint_path)
        data["lerobot_source"] = str(config.lerobot_source)
        self._data["dp_run_policy"] = data
        self._save()

    def dp_remote_policy_config(self, setup: DPConfig) -> DPRemotePolicyConfig:
        data = self._data.get("dp_remote_policy", {})
        local_data = self._data.get("dp_run_policy", {})
        return DPRemotePolicyConfig(
            server_host=str(data.get("server_host", DEFAULT_PI0_SERVER_HOST)),
            server_port=int(data.get("server_port", DEFAULT_DP_REMOTE_SERVER_PORT)),
            timeout_s=float(data.get("timeout_s", DEFAULT_DP_REMOTE_TIMEOUT_S)),
            robot_type=str(data.get("robot_type", setup.robot_type)),
            follower_port=str(data.get("follower_port", local_data.get("follower_port", setup.follower_port))),
            follower_id=str(data.get("follower_id", local_data.get("follower_id", setup.follower_id))),
            robot_calibrate=bool(data.get("robot_calibrate", local_data.get("robot_calibrate", setup.robot_calibrate))),
            front_camera_serial=setup.front_camera_serial,
            front_width=setup.front_width,
            front_height=setup.front_height,
            front_fps=setup.front_fps,
            front_color_format=setup.front_color_format,
            task=str(data.get("task", local_data.get("task", setup.task))),
            control_fps=float(data.get("control_fps", local_data.get("control_fps", DEFAULT_DP_CONTROL_FPS))),
            duration_s=float(data.get("duration_s", local_data.get("duration_s", DEFAULT_DP_DURATION_S))),
            num_episodes=int(data.get("num_episodes", local_data.get("num_episodes", DEFAULT_DP_POLICY_EPISODES))),
            max_action_delta=float(data.get("max_action_delta", local_data.get("max_action_delta", 60.0))),
            dry_run=bool(data.get("dry_run", local_data.get("dry_run", True))),
        )

    def save_dp_remote_policy_config(self, config: DPRemotePolicyConfig) -> None:
        self._data["dp_remote_policy"] = asdict(config)
        self._save()

    def dp_open_loop_config(self, setup: DPConfig) -> DPOpenLoopConfig:
        data = self._data.get("dp_open_loop", {})
        policy_data = self._data.get("dp_run_policy", {})
        return DPOpenLoopConfig(
            checkpoint_path=Path(str(data.get("checkpoint_path", policy_data.get("checkpoint_path", DEFAULT_DP_CHECKPOINT)))),
            lerobot_source=Path(str(data.get("lerobot_source", policy_data.get("lerobot_source", setup.lerobot_source))))
            if str(data.get("lerobot_source", policy_data.get("lerobot_source", setup.lerobot_source))) != "installed"
            else "installed",
            dataset_root=Path(str(data.get("dataset_root", setup.dataset_root))),
            output_dir=Path(str(data.get("output_dir", DEFAULT_DP_OPEN_LOOP_OUTPUT_DIR))),
            front_camera_key=str(data.get("front_camera_key", policy_data.get("front_camera_key", setup.front_camera_key))),
            use_gripper_camera=bool(data.get("use_gripper_camera", policy_data.get("use_gripper_camera", setup.use_gripper_camera))),
            gripper_camera_key=str(data.get("gripper_camera_key", policy_data.get("gripper_camera_key", setup.gripper_camera_key))),
            task_source=str(data.get("task_source", "dataset")),
            override_task=str(data.get("override_task", policy_data.get("task", setup.task))),
            episode_selection=str(data.get("episode_selection", "all")),
            first_n_episodes=int(data.get("first_n_episodes", 10)),
            explicit_episode_ids=str(data.get("explicit_episode_ids", "")),
            max_frames_per_episode=int(data.get("max_frames_per_episode", 200)),
            frame_stride=int(data.get("frame_stride", 5)),
            device=str(data.get("device", policy_data.get("device", "cuda:0"))),
            use_amp=bool(data.get("use_amp", policy_data.get("use_amp", True))),
            save_plots=bool(data.get("save_plots", True)),
            save_sample_images=bool(data.get("save_sample_images", True)),
        )

    def save_dp_open_loop_config(self, config: DPOpenLoopConfig) -> None:
        data = asdict(config)
        data["checkpoint_path"] = str(config.checkpoint_path)
        data["lerobot_source"] = str(config.lerobot_source)
        data["dataset_root"] = str(config.dataset_root)
        data["output_dir"] = str(config.output_dir)
        self._data["dp_open_loop"] = data
        self._save()

    def dp3_open_loop_config(self) -> DP3OpenLoopConfig:
        data = self._data.get("dp3_open_loop", {})
        export_data = self._data.get("export", {})
        policy_data = self._data.get("run_policy", {})
        return DP3OpenLoopConfig(
            checkpoint_path=Path(str(data.get("checkpoint_path", policy_data.get("checkpoint_path", DEFAULT_RUN_POLICY_CHECKPOINT)))),
            dp3_root=Path(str(data.get("dp3_root", policy_data.get("dp3_root", DEFAULT_RUN_POLICY_DP3_ROOT)))),
            zarr_path=Path(str(data.get("zarr_path", export_data.get("output_zarr_path", DEFAULT_DP3_OPEN_LOOP_ZARR_PATH)))),
            output_dir=Path(str(data.get("output_dir", DEFAULT_DP3_OPEN_LOOP_OUTPUT_DIR))),
            device=str(data.get("device", policy_data.get("device", "cuda:0"))),
            num_inference_steps=int(data.get("num_inference_steps", policy_data.get("num_inference_steps", 1))),
            episode_selection=str(data.get("episode_selection", "all")),
            first_n_episodes=int(data.get("first_n_episodes", 10)),
            explicit_episode_ids=str(data.get("explicit_episode_ids", "")),
            max_frames_per_episode=int(data.get("max_frames_per_episode", 200)),
            frame_stride=int(data.get("frame_stride", 5)),
            save_plots=bool(data.get("save_plots", True)),
        )

    def save_dp3_open_loop_config(self, config: DP3OpenLoopConfig) -> None:
        data = asdict(config)
        data["checkpoint_path"] = str(config.checkpoint_path)
        data["dp3_root"] = str(config.dp3_root)
        data["zarr_path"] = str(config.zarr_path)
        data["output_dir"] = str(config.output_dir)
        self._data["dp3_open_loop"] = data
        self._save()

    def pi0_config(self) -> Pi0Config:
        data = self._data.get("pi0", {})
        default_source = DEFAULT_PI0_LEROBOT_SOURCE if DEFAULT_PI0_LEROBOT_SOURCE.exists() else "installed"
        return Pi0Config(
            lerobot_source=Path(str(data.get("lerobot_source", default_source)))
            if str(data.get("lerobot_source", default_source)) != "installed"
            else "installed",
            robot_type=str(data.get("robot_type", "so101_follower")),
            follower_port=str(data.get("follower_port", "")),
            follower_id=str(data.get("follower_id", DEFAULT_FOLLOWER_ID)),
            leader_port=str(data.get("leader_port", "")),
            leader_id=str(data.get("leader_id", DEFAULT_LEADER_ID)),
            front_camera_serial=str(data.get("front_camera_serial", "")),
            front_width=int(data.get("front_width", 640)),
            front_height=int(data.get("front_height", 480)),
            front_fps=int(data.get("front_fps", 30)),
            front_color_format=str(data.get("front_color_format", DEFAULT_CAMERA_FORMAT)),
            use_gripper_camera=bool(data.get("use_gripper_camera", False)),
            gripper_camera_source=str(data.get("gripper_camera_source", "0")),
            gripper_camera_key=str(data.get("gripper_camera_key", "observation.images.gripper")),
            front_camera_key=str(data.get("front_camera_key", "observation.images.front")),
            task=str(data.get("task", DEFAULT_PI0_TASK)),
            dataset_repo_id=str(data.get("dataset_repo_id", DEFAULT_PI0_REPO_ID)),
            dataset_root=Path(str(data.get("dataset_root", DEFAULT_PI0_DATASET_ROOT))),
            dataset_fps=float(data.get("dataset_fps", DEFAULT_PI0_DATASET_FPS)),
            use_videos=bool(data.get("use_videos", True)),
            robot_calibrate=bool(data.get("robot_calibrate", False)),
            teleop_calibrate=bool(data.get("teleop_calibrate", False)),
            num_episodes=int(data.get("num_episodes", DEFAULT_PI0_NUM_EPISODES)),
        )

    def save_pi0_config(self, config: Pi0Config) -> None:
        data = asdict(config)
        data["lerobot_source"] = str(config.lerobot_source)
        data["dataset_root"] = str(config.dataset_root)
        self._data["pi0"] = data
        self._save()

    def pi0_run_policy_config(self, setup: Pi0Config) -> Pi0RunPolicyConfig:
        data = self._data.get("pi0_run_policy", {})
        return Pi0RunPolicyConfig(
            server_host=str(data.get("server_host", DEFAULT_PI0_SERVER_HOST)),
            server_port=int(data.get("server_port", DEFAULT_PI0_SERVER_PORT)),
            timeout_s=float(data.get("timeout_s", DEFAULT_PI0_TIMEOUT_S)),
            follower_port=str(data.get("follower_port", setup.follower_port)),
            follower_id=str(data.get("follower_id", setup.follower_id)),
            robot_type=str(data.get("robot_type", setup.robot_type)),
            front_camera_serial=setup.front_camera_serial,
            front_width=setup.front_width,
            front_height=setup.front_height,
            front_fps=setup.front_fps,
            front_color_format=setup.front_color_format,
            use_gripper_camera=bool(data.get("use_gripper_camera", setup.use_gripper_camera)),
            gripper_camera_source=str(data.get("gripper_camera_source", setup.gripper_camera_source)),
            gripper_camera_key=str(data.get("gripper_camera_key", setup.gripper_camera_key)),
            front_camera_key=str(data.get("front_camera_key", setup.front_camera_key)),
            task=str(data.get("task", setup.task)),
            control_fps=float(data.get("control_fps", 5.0)),
            duration_s=float(data.get("duration_s", 20.0)),
            num_episodes=int(data.get("num_episodes", DEFAULT_PI0_POLICY_EPISODES)),
            max_action_delta=float(data.get("max_action_delta", 60.0)),
            dry_run=bool(data.get("dry_run", True)),
            robot_calibrate=bool(data.get("robot_calibrate", setup.robot_calibrate)),
        )

    def save_pi0_run_policy_config(self, config: Pi0RunPolicyConfig) -> None:
        data = asdict(config)
        self._data["pi0_run_policy"] = data
        self._save()

    def vla_config(self) -> VLAConfig:
        data = self._data.get("vla", {})
        pi0_policy = self._data.get("pi0_run_policy", {})
        pi0_setup = self._data.get("pi0", {})
        default_source = DEFAULT_VLA_LEROBOT_SOURCE if DEFAULT_VLA_LEROBOT_SOURCE.exists() else "installed"
        return VLAConfig(
            lerobot_source=Path(str(data.get("lerobot_source", pi0_setup.get("lerobot_source", default_source))))
            if str(data.get("lerobot_source", pi0_setup.get("lerobot_source", default_source))) != "installed"
            else "installed",
            server_host=str(data.get("server_host", pi0_policy.get("server_host", DEFAULT_PI0_SERVER_HOST))),
            server_port=int(data.get("server_port", DEFAULT_VLA_SERVER_PORT)),
            timeout_s=float(data.get("timeout_s", pi0_policy.get("timeout_s", DEFAULT_VLA_TIMEOUT_S))),
            follower_port=str(data.get("follower_port", pi0_policy.get("follower_port", pi0_setup.get("follower_port", "")))),
            follower_id=str(data.get("follower_id", pi0_policy.get("follower_id", pi0_setup.get("follower_id", DEFAULT_FOLLOWER_ID)))),
            leader_port=str(data.get("leader_port", pi0_setup.get("leader_port", ""))),
            leader_id=str(data.get("leader_id", pi0_setup.get("leader_id", DEFAULT_LEADER_ID))),
            robot_type=str(data.get("robot_type", "so101_follower")),
            robot_calibrate=bool(data.get("robot_calibrate", pi0_policy.get("robot_calibrate", False))),
            teleop_calibrate=bool(data.get("teleop_calibrate", pi0_setup.get("teleop_calibrate", False))),
            front_camera_serial=str(data.get("front_camera_serial", pi0_setup.get("front_camera_serial", ""))),
            front_width=int(data.get("front_width", pi0_setup.get("front_width", 640))),
            front_height=int(data.get("front_height", pi0_setup.get("front_height", 480))),
            front_fps=int(data.get("front_fps", pi0_setup.get("front_fps", 30))),
            front_color_format=str(data.get("front_color_format", pi0_setup.get("front_color_format", DEFAULT_CAMERA_FORMAT))),
            front_camera_key=str(data.get("front_camera_key", pi0_policy.get("front_camera_key", pi0_setup.get("front_camera_key", "observation.images.front")))),
            use_gripper_camera=bool(data.get("use_gripper_camera", pi0_setup.get("use_gripper_camera", False))),
            gripper_camera_source=str(data.get("gripper_camera_source", pi0_setup.get("gripper_camera_source", "0"))),
            gripper_camera_key=str(data.get("gripper_camera_key", pi0_setup.get("gripper_camera_key", "observation.images.gripper"))),
            task=str(data.get("task", pi0_policy.get("task", pi0_setup.get("task", DEFAULT_VLA_TASK)))),
            num_trials=int(data.get("num_trials", DEFAULT_VLA_NUM_TRIALS)),
            duration_s=float(data.get("duration_s", pi0_policy.get("duration_s", DEFAULT_VLA_DURATION_S))),
            control_fps=float(data.get("control_fps", pi0_policy.get("control_fps", DEFAULT_VLA_CONTROL_FPS))),
            max_action_delta=float(data.get("max_action_delta", pi0_policy.get("max_action_delta", 60.0))),
            dry_run=bool(data.get("dry_run", pi0_policy.get("dry_run", True))),
            output_dir=Path(str(data.get("output_dir", DEFAULT_VLA_OUTPUT_DIR))),
            dataset_repo_id=str(data.get("dataset_repo_id", pi0_setup.get("dataset_repo_id", DEFAULT_VLA_REPO_ID))),
            dataset_root=Path(str(data.get("dataset_root", pi0_setup.get("dataset_root", DEFAULT_VLA_DATASET_ROOT)))),
            dataset_fps=float(data.get("dataset_fps", pi0_setup.get("dataset_fps", DEFAULT_VLA_DATASET_FPS))),
            num_episodes=int(data.get("num_episodes", pi0_setup.get("num_episodes", DEFAULT_VLA_NUM_EPISODES))),
            use_videos=bool(data.get("use_videos", pi0_setup.get("use_videos", True))),
        )

    def save_vla_config(self, config: VLAConfig) -> None:
        data = asdict(config)
        data["lerobot_source"] = str(config.lerobot_source)
        data["output_dir"] = str(config.output_dir)
        data["dataset_root"] = str(config.dataset_root)
        self._data["vla"] = data
        self._save()

    def vla_open_loop_config(self) -> VLAOpenLoopConfig:
        data = self._data.get("vla_open_loop", {})
        vla_data = self._data.get("vla", {})
        dp_data = self._data.get("dp", {})
        pi0_data = self._data.get("pi0", {})
        dataset_default = DEFAULT_VLA_OPEN_LOOP_DATASET_ROOT
        for source in (data, dp_data, pi0_data):
            if isinstance(source, dict) and source.get("dataset_root"):
                dataset_default = Path(str(source["dataset_root"]))
                break
        return VLAOpenLoopConfig(
            server_host=str(data.get("server_host", vla_data.get("server_host", DEFAULT_PI0_SERVER_HOST))),
            server_port=int(data.get("server_port", vla_data.get("server_port", DEFAULT_VLA_SERVER_PORT))),
            timeout_s=float(data.get("timeout_s", 3.0)),
            dataset_root=Path(str(data.get("dataset_root", dataset_default))),
            output_dir=Path(str(data.get("output_dir", DEFAULT_VLA_OPEN_LOOP_OUTPUT_DIR))),
            episode_selection=str(data.get("episode_selection", "all")),
            first_n_episodes=int(data.get("first_n_episodes", 10)),
            explicit_episode_ids=str(data.get("explicit_episode_ids", "")),
            max_frames_per_episode=int(data.get("max_frames_per_episode", 200)),
            frame_stride=int(data.get("frame_stride", 5)),
            task_source=str(data.get("task_source", "dataset")),
            override_task=str(data.get("override_task", vla_data.get("task", DEFAULT_VLA_TASK))),
            save_plots=bool(data.get("save_plots", True)),
            save_sample_images=bool(data.get("save_sample_images", True)),
        )

    def save_vla_open_loop_config(self, config: VLAOpenLoopConfig) -> None:
        data = asdict(config)
        data["dataset_root"] = str(config.dataset_root)
        data["output_dir"] = str(config.output_dir)
        self._data["vla_open_loop"] = data
        self._save()

    def _load(self) -> dict[str, Any]:
        try:
            with self.path.open("r", encoding="utf-8") as fp:
                data = json.load(fp)
            return data if isinstance(data, dict) else {}
        except FileNotFoundError:
            return {}
        except Exception:
            return {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as fp:
            json.dump(self._data, fp, indent=2)
        tmp.replace(self.path)


def _default_torch_device() -> str:
    try:
        import torch  # type: ignore

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cuda"


def _default_use_amp() -> bool:
    return _default_torch_device().startswith("cuda")
