from __future__ import annotations

import importlib
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from eai_learning.config import WORKSPACE_ROOT
from eai_learning.services.teleop_service import _load_record_helpers


def configure_lerobot_source(source: Path | str) -> None:
    text = str(source).strip()
    if not text or text == "installed":
        return
    root = Path(text).expanduser()
    src = root / "src"
    import_path = src if src.exists() else root
    import_text = str(import_path)
    if import_text not in sys.path:
        sys.path.insert(0, import_text)


def resolve_workspace_path(path: Path | str) -> Path:
    resolved = Path(path).expanduser()
    if resolved.is_absolute():
        return resolved
    return WORKSPACE_ROOT / resolved


def is_lerobot_v3_dataset_root(root: Path | str) -> bool:
    return (Path(root) / "meta" / "info.json").is_file()


def _read_lerobot_info(root: Path) -> dict[str, Any]:
    info_path = root / "meta" / "info.json"
    with info_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _has_lerobot_episode_metadata(root: Path) -> bool:
    return any((root / "meta" / "episodes").glob("**/*.parquet"))


def _prepare_lerobot_resume_root(root: Path) -> bool:
    """Return True when root should be resumed, False when it was reset for create()."""
    info = _read_lerobot_info(root)
    total_episodes = int(info.get("total_episodes", 0) or 0)
    total_frames = int(info.get("total_frames", 0) or 0)

    if total_episodes <= 0 and total_frames <= 0:
        shutil.rmtree(root)
        return False

    missing = []
    if not (root / "meta" / "tasks.parquet").is_file():
        missing.append("meta/tasks.parquet")
    if not _has_lerobot_episode_metadata(root):
        missing.append("meta/episodes/*.parquet")
    if missing:
        raise RuntimeError(
            "Existing LeRobot dataset is incomplete and cannot be resumed locally. "
            f"Missing: {', '.join(missing)}. If this was a failed zero-episode run, "
            "choose a new empty folder or delete this incomplete dataset folder."
        )
    return True


def load_record_module():
    workspace_text = str(WORKSPACE_ROOT)
    if workspace_text not in sys.path:
        sys.path.insert(0, workspace_text)
    return importlib.import_module("record_so101_rgbd_raw")


def import_lerobot_dataset():
    for module_name in ("lerobot.datasets.lerobot_dataset", "lerobot.datasets"):
        module = importlib.import_module(module_name)
        if hasattr(module, "LeRobotDataset"):
            return getattr(module, "LeRobotDataset")
    raise RuntimeError("Could not import LeRobotDataset from LeRobot")


def parse_opencv_source(source: str) -> int | str:
    text = source.strip()
    if text.isdigit():
        return int(text)
    return text


class OpenCVCapture:
    def __init__(self, source: str, width: int | None = None, height: int | None = None, fps: int | None = None) -> None:
        self.source = source
        self.width = width
        self.height = height
        self.fps = fps
        self.capture = None

    def __enter__(self) -> "OpenCVCapture":
        cv2 = importlib.import_module("cv2")
        self._cv2 = cv2
        parsed_source = parse_opencv_source(self.source)
        if isinstance(parsed_source, int) and sys.platform.startswith("linux"):
            device_path = Path(f"/dev/video{parsed_source}")
            if not device_path.exists():
                raise RuntimeError(
                    f"OpenCV camera source {self.source} is not available "
                    f"({device_path} does not exist)."
                )
        self.capture = cv2.VideoCapture(parsed_source)
        if not self.capture.isOpened():
            raise RuntimeError(f"Could not open OpenCV camera source: {self.source}")
        if self.width:
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.width))
        if self.height:
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.height))
        if self.fps:
            self.capture.set(cv2.CAP_PROP_FPS, int(self.fps))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.capture is not None:
            self.capture.release()

    def read_frame(self):
        if self.capture is None:
            raise RuntimeError("OpenCV camera is not open")
        ok, frame = self.capture.read()
        if not ok or frame is None:
            raise RuntimeError(f"Could not read frame from OpenCV camera source: {self.source}")
        return frame[..., ::-1].copy()


class Pi0LeRobotDatasetWriter:
    def __init__(
        self,
        *,
        repo_id: str,
        root: Path,
        robot_type: str,
        fps: float,
        front_key: str,
        gripper_key: str,
        use_gripper: bool,
        height: int,
        width: int,
        use_videos: bool,
        resume_existing: bool = False,
    ) -> None:
        record_module = load_record_module()
        LeRobotDataset = import_lerobot_dataset()
        features: dict[str, dict[str, Any]] = {
            "observation.state": {
                "dtype": "float32",
                "shape": (len(record_module.MOTOR_ORDER),),
                "names": [f"{name}.pos" for name in record_module.MOTOR_ORDER],
            },
            "action": {
                "dtype": "float32",
                "shape": (len(record_module.MOTOR_ORDER),),
                "names": [f"{name}.pos" for name in record_module.MOTOR_ORDER],
            },
            front_key: {
                "dtype": "image",
                "shape": (height, width, 3),
                "names": ["height", "width", "channels"],
            },
        }
        if use_gripper:
            features[gripper_key] = {
                "dtype": "image",
                "shape": (height, width, 3),
                "names": ["height", "width", "channels"],
            }
        self.root = Path(root)
        self.repo_id = repo_id
        self.front_key = front_key
        self.gripper_key = gripper_key
        self.use_gripper = use_gripper
        self.resumed = False
        self.reset_existing = False

        kwargs = {
            "repo_id": repo_id,
            "fps": int(fps),
            "root": self.root,
            "robot_type": robot_type,
            "features": features,
            "use_videos": use_videos,
        }
        found_existing_root = resume_existing and is_lerobot_v3_dataset_root(self.root)
        should_resume = found_existing_root
        if should_resume:
            should_resume = _prepare_lerobot_resume_root(self.root)
            self.reset_existing = not should_resume

        if should_resume:
            if not hasattr(LeRobotDataset, "resume"):
                raise RuntimeError(
                    "The selected LeRobot source does not support resuming existing datasets. "
                    "Use the bundled LeRobot source or choose a new empty dataset folder."
                )
            self.dataset = LeRobotDataset.resume(repo_id=repo_id, root=self.root)
            self.resumed = True
            self._validate_resumed_dataset(features, int(fps))
            self.clear_episode_buffer()
        else:
            try:
                self.dataset = LeRobotDataset.create(**kwargs)
            except TypeError:
                self.dataset = LeRobotDataset.create(
                    repo_id,
                    int(fps),
                    root=self.root,
                    robot_type=robot_type,
                    features=features,
                    use_videos=use_videos,
                )

    @property
    def num_episodes(self) -> int:
        meta = getattr(self.dataset, "meta", None)
        return int(getattr(meta, "total_episodes", 0) or 0)

    def _validate_resumed_dataset(self, expected_features: dict[str, dict[str, Any]], fps: int) -> None:
        meta = getattr(self.dataset, "meta", None)
        existing_features = dict(getattr(meta, "features", {}) or {})
        default_features = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
        existing_user_keys = set(existing_features) - default_features
        expected_user_keys = set(expected_features)
        if existing_user_keys != expected_user_keys:
            missing = sorted(expected_user_keys - existing_user_keys)
            extra = sorted(existing_user_keys - expected_user_keys)
            details = []
            if missing:
                details.append(f"missing keys: {', '.join(missing)}")
            if extra:
                details.append(f"extra keys: {', '.join(extra)}")
            raise RuntimeError(
                "Existing LeRobot dataset schema does not match the current record settings "
                f"({'; '.join(details)}). Use the same camera keys/options or choose a new dataset root."
            )
        existing_fps = int(getattr(meta, "fps", fps) or fps)
        if existing_fps != int(fps):
            raise RuntimeError(
                f"Existing LeRobot dataset FPS is {existing_fps}, but the dialog is set to {int(fps)}. "
                "Use the original FPS to resume this dataset or choose a new dataset root."
            )
        for key, expected in expected_features.items():
            existing = existing_features.get(key, {})
            expected_shape = tuple(expected.get("shape", ()))
            existing_shape = tuple(existing.get("shape", ()))
            if expected_shape and existing_shape and existing_shape != expected_shape:
                raise RuntimeError(
                    f"Existing LeRobot feature '{key}' has shape {existing_shape}, "
                    f"but the current record settings expect {expected_shape}."
                )
            expected_dtype = expected.get("dtype")
            existing_dtype = existing.get("dtype")
            if expected_dtype == "image":
                if existing_dtype not in {"image", "video"}:
                    raise RuntimeError(f"Existing LeRobot feature '{key}' is not an image/video feature.")
            elif existing_dtype != expected_dtype:
                raise RuntimeError(
                    f"Existing LeRobot feature '{key}' has dtype {existing_dtype}, "
                    f"but the current record settings expect {expected_dtype}."
                )

    def add_frame(self, *, front_rgb, gripper_rgb, state, action, task: str) -> None:
        np = importlib.import_module("numpy")
        frame = {
            self.front_key: np.asarray(front_rgb, dtype=np.uint8),
            "observation.state": np.asarray(state, dtype=np.float32),
            "action": np.asarray(action, dtype=np.float32),
            "task": task,
        }
        if self.use_gripper and gripper_rgb is not None:
            frame[self.gripper_key] = np.asarray(gripper_rgb, dtype=np.uint8)
        self.dataset.add_frame(frame)

    def save_episode(self) -> None:
        self.dataset.save_episode()

    def clear_episode_buffer(self) -> None:
        if hasattr(self.dataset, "clear_episode_buffer"):
            self.dataset.clear_episode_buffer()
        elif hasattr(self.dataset, "episode_buffer"):
            self.dataset.episode_buffer = None

    def consolidate(self) -> None:
        if hasattr(self.dataset, "consolidate"):
            self.dataset.consolidate()
        elif hasattr(self.dataset, "finalize"):
            self.dataset.finalize()


def connect_so101_pair(config) -> tuple[Any, Any, Any]:
    helpers = _load_record_helpers()
    follower_cls, follower_cfg = helpers.import_so101_follower()
    leader_cls, leader_cfg = helpers.import_so101_leader()
    follower = helpers.connect_device(
        follower_cls,
        follower_cfg(port=config.follower_port, id=config.follower_id),
        config.robot_calibrate,
    )
    leader = helpers.connect_device(
        leader_cls,
        leader_cfg(port=config.leader_port, id=config.leader_id),
        config.teleop_calibrate,
    )
    return helpers, follower, leader


def connect_so101_follower(config) -> tuple[Any, Any]:
    helpers = _load_record_helpers()
    follower_cls, follower_cfg = helpers.import_so101_follower()
    follower = helpers.connect_device(
        follower_cls,
        follower_cfg(port=config.follower_port, id=config.follower_id),
        config.robot_calibrate,
    )
    return helpers, follower


def action_vector_from_dict(data: dict[str, Any], fallback, record_module):
    try:
        return record_module.joint_vector_from_dict(data)
    except Exception:
        return fallback.copy()


def action_dict_from_vector(values, observation: dict[str, Any], record_module) -> dict[str, float]:
    action: dict[str, float] = {}
    for name, value in zip(record_module.MOTOR_ORDER, values.tolist()):
        dotted = f"{name}.pos"
        action[dotted if dotted in observation else name] = float(value)
    return action


def resize_rgb(rgb, width: int, height: int):
    np = importlib.import_module("numpy")
    arr = np.asarray(rgb)
    if arr.shape[1] == width and arr.shape[0] == height:
        return arr
    cv2 = importlib.import_module("cv2")
    return cv2.resize(arr, (int(width), int(height)), interpolation=cv2.INTER_AREA)
