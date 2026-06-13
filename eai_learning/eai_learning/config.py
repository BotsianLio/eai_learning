from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent

DEFAULT_FOLLOWER_ID = "gbh_so101_follower"
DEFAULT_LEADER_ID = "gbh_so101_leader"
DEFAULT_CAMERA_FORMAT = "bgr8"
DEFAULT_TELEOP_HZ = 50.0
DEFAULT_CALIBRATION_OUTPUT_DIR = "data_so101_eye_to_hand"
DEFAULT_URDF_PATH = "so101_new_calib.urdf"
DEFAULT_EE_FRAME = "gripper_frame_link"
DEFAULT_MARKER_SIZE_M = 0.0765
DEFAULT_MARKER_DICTIONARY = "auto"
DEFAULT_POINTCLOUD_OUT_DIR = "pointcloud_debug_crop"
DEFAULT_POINTCLOUD_VIEWER_PORT = 5003
DEFAULT_POINTCLOUD_DATA_ROOT = Path.home() / "eai_learning" / "realsense_calibration" / "data"
DEFAULT_POINTCLOUD_DATA_DIR = DEFAULT_POINTCLOUD_DATA_ROOT / "cali0"
DEFAULT_RECORD_DATASET_ROOT = Path("/media/megvii-cd/Backupdata/liuboqian/dataset1")
DEFAULT_RECORD_TASK = "examine the cup with cube in it and then dump it"
DEFAULT_RECORD_NUM_EPISODES = 90
DEFAULT_RECORD_EPISODE_TIME_S = 30.0
DEFAULT_RECORD_RESET_TIME_S = 30.0
DEFAULT_RECORD_DATASET_FPS = 15.0
DEFAULT_RECORD_LOCAL_REPO_ID = "local/so101_rgb_front"
DEFAULT_EXPORT_RAW_DIR = Path("dataset_0") / "raw_rgbd"
DEFAULT_EXPORT_OUTPUT_NAME = "dp3_pointcloud.zarr"
DEFAULT_EXPORT_EXTRINSICS_PATH = Path(DEFAULT_CALIBRATION_OUTPUT_DIR) / "eye_to_hand_extrinsics.base_T_camera.npy"
DEFAULT_RUN_POLICY_CHECKPOINT = Path("/media/megvii-cd/Backupdata/guanbinhao/dp3_so101/checkpoints/latest.ckpt")
DEFAULT_RUN_POLICY_DP3_ROOT = Path("3D-Diffusion-Policy-master") / "3D-Diffusion-Policy"
DEFAULT_RUN_POLICY_EXTRINSICS_PATH = Path("data_so101_eye_to_hand0") / "eye_to_hand_extrinsics.base_T_camera.npy"
DEFAULT_PI0_LEROBOT_SOURCE = WORKSPACE_ROOT / "lerobot_source"
DEFAULT_PI0_TASK = "put the cube into the green cup"
DEFAULT_PI0_REPO_ID = "local/so101_pi0_task"
DEFAULT_PI0_DATASET_ROOT = Path.home() / "eai_learning" / "pi0_datasets" / "task0"
DEFAULT_PI0_NUM_EPISODES = 70
DEFAULT_PI0_DATASET_FPS = 15.0
DEFAULT_PI0_POLICY_EPISODES = 10
DEFAULT_PI0_CONTROL_FPS = 5.0
DEFAULT_PI0_DURATION_S = 20.0
DEFAULT_PI0_SERVER_HOST = "192.168.110.70"
DEFAULT_PI0_SERVER_PORT = 5555
DEFAULT_PI0_TIMEOUT_S = 1.0
DEFAULT_DP_LEROBOT_SOURCE = WORKSPACE_ROOT / "lerobot_source"
DEFAULT_DP_TASK = "put the cube into the green cup"
DEFAULT_DP_REPO_ID = "local/so101_dp_task"
DEFAULT_DP_DATASET_ROOT = Path.home() / "eai_learning" / "dp_datasets" / "task0"
DEFAULT_DP_NUM_EPISODES = 70
DEFAULT_DP_DATASET_FPS = 15.0
DEFAULT_DP_POLICY_EPISODES = 10
DEFAULT_DP_CONTROL_FPS = 5.0
DEFAULT_DP_DURATION_S = 20.0
DEFAULT_DP_REMOTE_SERVER_PORT = 5556
DEFAULT_DP_REMOTE_TIMEOUT_S = 1.0
DEFAULT_DP_CHECKPOINT = (
    WORKSPACE_ROOT
    / "outputs"
    / "train"
    / "dp_dataset3_bs128_20k"
    / "checkpoints"
    / "010000"
    / "pretrained_model"
)
DEFAULT_DP_OPEN_LOOP_OUTPUT_DIR = WORKSPACE_ROOT / "dp_eval" / "open_loop" / "run0"
DEFAULT_DP3_OPEN_LOOP_ZARR_PATH = Path("dataset_0") / DEFAULT_EXPORT_OUTPUT_NAME
DEFAULT_DP3_OPEN_LOOP_OUTPUT_DIR = WORKSPACE_ROOT / "dp3_eval" / "open_loop" / "run0"
DEFAULT_VLA_TASK = "pick up the red cup"
DEFAULT_VLA_NUM_TRIALS = 10
DEFAULT_VLA_DURATION_S = 20.0
DEFAULT_VLA_CONTROL_FPS = 5.0
DEFAULT_VLA_SERVER_PORT = 5556
DEFAULT_VLA_TIMEOUT_S = 1.0
DEFAULT_VLA_OUTPUT_DIR = WORKSPACE_ROOT / "vla_eval" / "run0"
DEFAULT_VLA_LEROBOT_SOURCE = WORKSPACE_ROOT / "lerobot_source"
DEFAULT_VLA_REPO_ID = "local/so101_vla_task"
DEFAULT_VLA_DATASET_ROOT = Path.home() / "eai_learning" / "vla_datasets" / "task0"
DEFAULT_VLA_NUM_EPISODES = 70
DEFAULT_VLA_DATASET_FPS = 15.0
DEFAULT_VLA_OPEN_LOOP_DATASET_ROOT = Path.home() / "eai_learning" / "dp_datasets" / "task0"
DEFAULT_VLA_OPEN_LOOP_OUTPUT_DIR = WORKSPACE_ROOT / "vla_eval" / "open_loop" / "run0"


@dataclass(frozen=True)
class CameraConfig:
    serial: str
    width: int
    height: int
    fps: int
    color_format: str = DEFAULT_CAMERA_FORMAT

    @property
    def profile_label(self) -> str:
        return f"{self.width}x{self.height} @ {self.fps}fps"


@dataclass(frozen=True)
class TeleopConfig:
    follower_port: str
    follower_id: str = DEFAULT_FOLLOWER_ID
    leader_port: str = ""
    leader_id: str = DEFAULT_LEADER_ID
    calibrate_follower: bool = False
    calibrate_leader: bool = False
    control_hz: float = DEFAULT_TELEOP_HZ


@dataclass(frozen=True)
class CalibrationConfig:
    output_dir: Path = Path(DEFAULT_CALIBRATION_OUTPUT_DIR)
    follower_port: str = ""
    follower_id: str = DEFAULT_FOLLOWER_ID
    leader_port: str = ""
    leader_id: str = DEFAULT_LEADER_ID
    urdf_path: Path = Path(DEFAULT_URDF_PATH)
    ee_frame: str = DEFAULT_EE_FRAME
    marker_type: str = "AprilTag/ArUco"
    dictionary: str = DEFAULT_MARKER_DICTIONARY
    marker_size_m: float = DEFAULT_MARKER_SIZE_M
    save_depth: bool = False
    robot_calibrate: bool = False


@dataclass(frozen=True)
class PointCloudConfig:
    camera_serial: str = ""
    width: int = 640
    height: int = 480
    fps: int = 30
    color_format: str = DEFAULT_CAMERA_FORMAT
    data_dir: Path = DEFAULT_POINTCLOUD_DATA_DIR
    run_solve_first: bool = True
    out_dir: Path = Path(DEFAULT_POINTCLOUD_OUT_DIR)
    solve_method: str = "park"
    extrinsics_path: Path = DEFAULT_POINTCLOUD_DATA_DIR / "eye_to_hand_extrinsics.base_T_camera.npy"
    min_depth: float = 0.15
    max_depth: float = 1.2
    stride: int = 2
    num_points: int = 1024
    workspace: tuple[float, float, float, float, float, float] = (
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    workspace_enabled: bool = False
    viewer_port: int = DEFAULT_POINTCLOUD_VIEWER_PORT
    viewer_title: str = "Cropped D455 Point Cloud"
    open_browser: bool = True


@dataclass(frozen=True)
class RecordConfig:
    follower_port: str = ""
    follower_id: str = DEFAULT_FOLLOWER_ID
    leader_port: str = ""
    leader_id: str = DEFAULT_LEADER_ID
    camera_serial: str = ""
    width: int = 640
    height: int = 480
    camera_fps: int = 30
    color_format: str = DEFAULT_CAMERA_FORMAT
    dataset_root: Path = DEFAULT_RECORD_DATASET_ROOT
    num_episodes: int = DEFAULT_RECORD_NUM_EPISODES
    episode_time_s: float = DEFAULT_RECORD_EPISODE_TIME_S
    reset_time_s: float = DEFAULT_RECORD_RESET_TIME_S
    dataset_fps: float = DEFAULT_RECORD_DATASET_FPS
    task: str = DEFAULT_RECORD_TASK
    urdf_path: Path = Path(DEFAULT_URDF_PATH)
    ee_frame: str = DEFAULT_EE_FRAME
    robot_calibrate: bool = False
    teleop_calibrate: bool = False
    lerobot_enabled: bool = True
    lerobot_root: Path = DEFAULT_RECORD_DATASET_ROOT / "lerobot_v3"
    use_videos: bool = True
    overwrite_dataset: bool = False


@dataclass(frozen=True)
class ExportConfig:
    raw_dir: Path = DEFAULT_EXPORT_RAW_DIR
    output_zarr_path: Path = Path("dataset_0") / DEFAULT_EXPORT_OUTPUT_NAME
    extrinsics_path: Path = DEFAULT_EXPORT_EXTRINSICS_PATH
    num_points: int = 1024
    stride: int = 2
    workspace_enabled: bool = False
    workspace: tuple[float, float, float, float, float, float] = (
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    overwrite: bool = True
    min_depth: float = 0.15
    max_depth: float = 1.5
    sample_method: str = "random"
    voxel_size: float = 0.005


@dataclass(frozen=True)
class RunPolicyConfig:
    checkpoint_path: Path = DEFAULT_RUN_POLICY_CHECKPOINT
    dp3_root: Path = DEFAULT_RUN_POLICY_DP3_ROOT
    follower_port: str = ""
    follower_id: str = DEFAULT_FOLLOWER_ID
    robot_calibrate: bool = False
    camera_serial: str = ""
    width: int = 640
    height: int = 480
    camera_fps: int = 30
    color_format: str = DEFAULT_CAMERA_FORMAT
    extrinsics_path: Path = DEFAULT_RUN_POLICY_EXTRINSICS_PATH
    num_points: int = 1024
    min_depth: float = 0.15
    max_depth: float = 1.5
    stride: int = 2
    workspace_enabled: bool = False
    workspace: tuple[float, float, float, float, float, float] = (
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    sample_method: str = "voxel-average"
    voxel_size: float = 0.002
    control_fps: float = 5.0
    duration_s: float = 20.0
    num_policy_episodes: int = 1
    device: str = "cuda:0"
    num_inference_steps: int = 1
    max_action_delta: float = 60.0
    dry_run: bool = True


@dataclass(frozen=True)
class DPConfig:
    lerobot_source: Path | str = DEFAULT_DP_LEROBOT_SOURCE
    robot_type: str = "so101_follower"
    follower_port: str = ""
    follower_id: str = DEFAULT_FOLLOWER_ID
    leader_port: str = ""
    leader_id: str = DEFAULT_LEADER_ID
    front_camera_serial: str = ""
    front_width: int = 640
    front_height: int = 480
    front_fps: int = 30
    front_color_format: str = DEFAULT_CAMERA_FORMAT
    front_camera_key: str = "observation.images.front"
    use_gripper_camera: bool = False
    gripper_camera_source: str = "0"
    gripper_camera_key: str = "observation.images.gripper"
    task: str = DEFAULT_DP_TASK
    dataset_repo_id: str = DEFAULT_DP_REPO_ID
    dataset_root: Path = DEFAULT_DP_DATASET_ROOT
    dataset_fps: float = DEFAULT_DP_DATASET_FPS
    num_episodes: int = DEFAULT_DP_NUM_EPISODES
    use_videos: bool = True
    robot_calibrate: bool = False
    teleop_calibrate: bool = False

    @property
    def camera_config(self) -> CameraConfig:
        return CameraConfig(
            serial=self.front_camera_serial,
            width=self.front_width,
            height=self.front_height,
            fps=self.front_fps,
            color_format=self.front_color_format,
        )


@dataclass(frozen=True)
class DPRunPolicyConfig:
    checkpoint_path: Path = DEFAULT_DP_CHECKPOINT
    lerobot_source: Path | str = DEFAULT_DP_LEROBOT_SOURCE
    robot_type: str = "so101_follower"
    follower_port: str = ""
    follower_id: str = DEFAULT_FOLLOWER_ID
    robot_calibrate: bool = False
    front_camera_serial: str = ""
    front_width: int = 640
    front_height: int = 480
    front_fps: int = 30
    front_color_format: str = DEFAULT_CAMERA_FORMAT
    front_camera_key: str = "observation.images.front"
    use_gripper_camera: bool = False
    gripper_camera_source: str = "0"
    gripper_camera_key: str = "observation.images.gripper"
    task: str = DEFAULT_DP_TASK
    device: str = "cuda"
    use_amp: bool = True
    control_fps: float = DEFAULT_DP_CONTROL_FPS
    duration_s: float = DEFAULT_DP_DURATION_S
    num_episodes: int = DEFAULT_DP_POLICY_EPISODES
    max_action_delta: float = 60.0
    dry_run: bool = True


@dataclass(frozen=True)
class DPRemotePolicyConfig:
    server_host: str = DEFAULT_PI0_SERVER_HOST
    server_port: int = DEFAULT_DP_REMOTE_SERVER_PORT
    timeout_s: float = DEFAULT_DP_REMOTE_TIMEOUT_S
    robot_type: str = "so101_follower"
    follower_port: str = ""
    follower_id: str = DEFAULT_FOLLOWER_ID
    robot_calibrate: bool = False
    front_camera_serial: str = ""
    front_width: int = 640
    front_height: int = 480
    front_fps: int = 30
    front_color_format: str = DEFAULT_CAMERA_FORMAT
    task: str = DEFAULT_DP_TASK
    control_fps: float = DEFAULT_DP_CONTROL_FPS
    duration_s: float = DEFAULT_DP_DURATION_S
    num_episodes: int = DEFAULT_DP_POLICY_EPISODES
    max_action_delta: float = 60.0
    dry_run: bool = True


@dataclass(frozen=True)
class DPOpenLoopConfig:
    checkpoint_path: Path = DEFAULT_DP_CHECKPOINT
    lerobot_source: Path | str = DEFAULT_DP_LEROBOT_SOURCE
    dataset_root: Path = DEFAULT_DP_DATASET_ROOT
    output_dir: Path = DEFAULT_DP_OPEN_LOOP_OUTPUT_DIR
    front_camera_key: str = "observation.images.front"
    use_gripper_camera: bool = False
    gripper_camera_key: str = "observation.images.gripper"
    task_source: str = "dataset"
    override_task: str = DEFAULT_DP_TASK
    episode_selection: str = "all"
    first_n_episodes: int = 10
    explicit_episode_ids: str = ""
    max_frames_per_episode: int = 200
    frame_stride: int = 5
    device: str = "cuda:0"
    use_amp: bool = True
    save_plots: bool = True
    save_sample_images: bool = True


@dataclass(frozen=True)
class DP3OpenLoopConfig:
    checkpoint_path: Path = DEFAULT_RUN_POLICY_CHECKPOINT
    dp3_root: Path = DEFAULT_RUN_POLICY_DP3_ROOT
    zarr_path: Path = DEFAULT_DP3_OPEN_LOOP_ZARR_PATH
    output_dir: Path = DEFAULT_DP3_OPEN_LOOP_OUTPUT_DIR
    device: str = "cuda:0"
    num_inference_steps: int = 1
    episode_selection: str = "all"
    first_n_episodes: int = 10
    explicit_episode_ids: str = ""
    max_frames_per_episode: int = 200
    frame_stride: int = 5
    save_plots: bool = True


@dataclass(frozen=True)
class Pi0Config:
    lerobot_source: Path | str = DEFAULT_PI0_LEROBOT_SOURCE
    robot_type: str = "so101_follower"
    follower_port: str = ""
    follower_id: str = DEFAULT_FOLLOWER_ID
    leader_port: str = ""
    leader_id: str = DEFAULT_LEADER_ID
    front_camera_serial: str = ""
    front_width: int = 640
    front_height: int = 480
    front_fps: int = 30
    front_color_format: str = DEFAULT_CAMERA_FORMAT
    use_gripper_camera: bool = False
    gripper_camera_source: str = "0"
    gripper_camera_key: str = "observation.images.gripper"
    front_camera_key: str = "observation.images.front"
    task: str = DEFAULT_PI0_TASK
    dataset_repo_id: str = DEFAULT_PI0_REPO_ID
    dataset_root: Path = DEFAULT_PI0_DATASET_ROOT
    dataset_fps: float = DEFAULT_PI0_DATASET_FPS
    use_videos: bool = True
    robot_calibrate: bool = False
    teleop_calibrate: bool = False
    num_episodes: int = DEFAULT_PI0_NUM_EPISODES

    @property
    def camera_config(self) -> CameraConfig:
        return CameraConfig(
            serial=self.front_camera_serial,
            width=self.front_width,
            height=self.front_height,
            fps=self.front_fps,
            color_format=self.front_color_format,
        )


@dataclass(frozen=True)
class Pi0RunPolicyConfig:
    server_host: str = DEFAULT_PI0_SERVER_HOST
    server_port: int = DEFAULT_PI0_SERVER_PORT
    timeout_s: float = DEFAULT_PI0_TIMEOUT_S
    follower_port: str = ""
    follower_id: str = DEFAULT_FOLLOWER_ID
    robot_type: str = "so101_follower"
    front_camera_serial: str = ""
    front_width: int = 640
    front_height: int = 480
    front_fps: int = 30
    front_color_format: str = DEFAULT_CAMERA_FORMAT
    use_gripper_camera: bool = False
    gripper_camera_source: str = "0"
    gripper_camera_key: str = "observation.images.gripper"
    front_camera_key: str = "observation.images.front"
    task: str = DEFAULT_PI0_TASK
    control_fps: float = DEFAULT_PI0_CONTROL_FPS
    duration_s: float = DEFAULT_PI0_DURATION_S
    num_episodes: int = DEFAULT_PI0_POLICY_EPISODES
    max_action_delta: float = 60.0
    dry_run: bool = True
    robot_calibrate: bool = False


@dataclass(frozen=True)
class VLAConfig:
    lerobot_source: Path | str = DEFAULT_VLA_LEROBOT_SOURCE
    server_host: str = DEFAULT_PI0_SERVER_HOST
    server_port: int = DEFAULT_VLA_SERVER_PORT
    timeout_s: float = DEFAULT_VLA_TIMEOUT_S
    follower_port: str = ""
    follower_id: str = DEFAULT_FOLLOWER_ID
    leader_port: str = ""
    leader_id: str = DEFAULT_LEADER_ID
    robot_type: str = "so101_follower"
    robot_calibrate: bool = False
    teleop_calibrate: bool = False
    front_camera_serial: str = ""
    front_width: int = 640
    front_height: int = 480
    front_fps: int = 30
    front_color_format: str = DEFAULT_CAMERA_FORMAT
    front_camera_key: str = "observation.images.front"
    use_gripper_camera: bool = False
    gripper_camera_source: str = "0"
    gripper_camera_key: str = "observation.images.gripper"
    task: str = DEFAULT_VLA_TASK
    num_trials: int = DEFAULT_VLA_NUM_TRIALS
    duration_s: float = DEFAULT_VLA_DURATION_S
    control_fps: float = DEFAULT_VLA_CONTROL_FPS
    max_action_delta: float = 60.0
    dry_run: bool = True
    output_dir: Path = DEFAULT_VLA_OUTPUT_DIR
    dataset_repo_id: str = DEFAULT_VLA_REPO_ID
    dataset_root: Path = DEFAULT_VLA_DATASET_ROOT
    dataset_fps: float = DEFAULT_VLA_DATASET_FPS
    num_episodes: int = DEFAULT_VLA_NUM_EPISODES
    use_videos: bool = True

    @property
    def camera_config(self) -> CameraConfig:
        return CameraConfig(
            serial=self.front_camera_serial,
            width=self.front_width,
            height=self.front_height,
            fps=self.front_fps,
            color_format=self.front_color_format,
        )


@dataclass(frozen=True)
class VLAOpenLoopConfig:
    server_host: str = DEFAULT_PI0_SERVER_HOST
    server_port: int = DEFAULT_VLA_SERVER_PORT
    timeout_s: float = 3.0
    dataset_root: Path = DEFAULT_VLA_OPEN_LOOP_DATASET_ROOT
    output_dir: Path = DEFAULT_VLA_OPEN_LOOP_OUTPUT_DIR
    episode_selection: str = "all"
    first_n_episodes: int = 10
    explicit_episode_ids: str = ""
    max_frames_per_episode: int = 200
    frame_stride: int = 5
    task_source: str = "dataset"
    override_task: str = DEFAULT_VLA_TASK
    save_plots: bool = True
    save_sample_images: bool = True
