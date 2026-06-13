from __future__ import annotations

import importlib
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from PySide6.QtCore import QThread, Signal

from eai_learning.config import TeleopConfig, WORKSPACE_ROOT


@dataclass(frozen=True)
class _RecordHelpers:
    import_so101_follower: Callable[[], tuple[type, type]]
    import_so101_leader: Callable[[], tuple[type, type]]
    connect_device: Callable[[type, Any, bool], Any]
    disconnect_device: Callable[[Any], None]
    get_leader_action: Callable[[Any], dict[str, Any]]
    send_follower_action: Callable[[Any, dict[str, Any]], None]
    source: str


class TeleopThread(QThread):
    log = Signal(str)
    error = Signal(str)
    state_changed = Signal(str)
    stopped = Signal()

    def __init__(self, config: TeleopConfig, parent=None) -> None:
        super().__init__(parent)
        self.config = config
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        follower = None
        leader = None
        cfg = self.config
        try:
            self.state_changed.emit("starting")
            helpers = _load_record_helpers()
            self.log.emit(f"Teleop helper source: {helpers.source}")

            SO101Follower, SO101FollowerConfig = helpers.import_so101_follower()
            SO101Leader, SO101LeaderConfig = helpers.import_so101_leader()

            self.log.emit(f"Connecting follower {cfg.follower_id} on {cfg.follower_port}.")
            follower = helpers.connect_device(
                SO101Follower,
                SO101FollowerConfig(port=cfg.follower_port, id=cfg.follower_id),
                cfg.calibrate_follower,
            )
            self.log.emit(f"Connecting leader {cfg.leader_id} on {cfg.leader_port}.")
            leader = helpers.connect_device(
                SO101Leader,
                SO101LeaderConfig(port=cfg.leader_port, id=cfg.leader_id),
                cfg.calibrate_leader,
            )

            period = 1.0 / max(float(cfg.control_hz), 1.0)
            next_tick = time.monotonic()
            last_status = 0.0
            ticks = 0
            self.state_changed.emit("running")
            self.log.emit("SO101 teleoperation is running.")

            while not self._stop_event.is_set():
                try:
                    action = helpers.get_leader_action(leader)
                    helpers.send_follower_action(follower, action)
                except Exception as exc:
                    raise RuntimeError(f"Teleop control step failed: {exc}") from exc

                ticks += 1
                now = time.monotonic()
                if now - last_status >= 1.0:
                    self.log.emit(f"Teleop active: {ticks} control steps sent.")
                    last_status = now

                next_tick += period
                while not self._stop_event.is_set():
                    remaining = next_tick - time.monotonic()
                    if remaining <= 0:
                        break
                    time.sleep(min(remaining, 0.01))
        except Exception as exc:
            self.error.emit(str(exc))
            self.state_changed.emit("error")
        finally:
            self.log.emit("Stopping SO101 teleoperation and disconnecting devices.")
            helpers = _safe_helpers()
            if leader is not None:
                helpers.disconnect_device(leader)
                self.log.emit("Leader disconnected.")
            if follower is not None:
                helpers.disconnect_device(follower)
                self.log.emit("Follower disconnected.")
            self.state_changed.emit("stopped")
            self.stopped.emit()


def _load_record_helpers() -> _RecordHelpers:
    workspace_text = str(WORKSPACE_ROOT)
    if workspace_text not in sys.path:
        sys.path.insert(0, workspace_text)

    try:
        module = importlib.import_module("record_so101_rgbd_raw")
        return _RecordHelpers(
            import_so101_follower=module.import_so101_follower,
            import_so101_leader=module.import_so101_leader,
            connect_device=module.connect_device,
            disconnect_device=module.disconnect_device,
            get_leader_action=module.get_leader_action,
            send_follower_action=module.send_follower_action,
            source="record_so101_rgbd_raw.py",
        )
    except Exception as exc:
        fallback = _local_helpers()
        return _RecordHelpers(
            import_so101_follower=fallback.import_so101_follower,
            import_so101_leader=fallback.import_so101_leader,
            connect_device=fallback.connect_device,
            disconnect_device=fallback.disconnect_device,
            get_leader_action=fallback.get_leader_action,
            send_follower_action=fallback.send_follower_action,
            source=f"local fallback because record_so101_rgbd_raw.py could not import: {exc}",
        )


def _safe_helpers() -> _RecordHelpers:
    try:
        return _load_record_helpers()
    except Exception:
        return _local_helpers()


def _local_helpers() -> _RecordHelpers:
    return _RecordHelpers(
        import_so101_follower=_import_so101_follower,
        import_so101_leader=_import_so101_leader,
        connect_device=_connect_device,
        disconnect_device=_disconnect_device,
        get_leader_action=_get_leader_action,
        send_follower_action=_send_follower_action,
        source="local fallback",
    )


def _import_first(candidates: list[str], class_names: tuple[str, str]):
    last_exc = None
    for module_name in candidates:
        try:
            module = importlib.import_module(module_name)
            return getattr(module, class_names[0]), getattr(module, class_names[1])
        except Exception as exc:
            last_exc = exc
    raise RuntimeError(f"Could not import {class_names} from LeRobot") from last_exc


def _import_so101_follower():
    return _import_first(
        [
            "lerobot.robots.so_follower",
            "lerobot.robots.so101_follower",
            "lerobot.robots.so_follower.so_follower",
        ],
        ("SO101Follower", "SO101FollowerConfig"),
    )


def _import_so101_leader():
    return _import_first(
        [
            "lerobot.teleoperators.so_leader",
            "lerobot.teleoperators.so101_leader",
            "lerobot.teleoperators.so_leader.so_leader",
            "lerobot.teleoperators.so101_leader.so101_leader",
        ],
        ("SO101Leader", "SO101LeaderConfig"),
    )


def _connect_device(cls, config, calibrate: bool):
    obj = cls(config)
    try:
        obj.connect(calibrate=calibrate)
    except TypeError:
        obj.connect()
    return obj


def _disconnect_device(obj) -> None:
    try:
        obj.disconnect()
    except Exception:
        pass


def _get_leader_action(leader) -> dict[str, Any]:
    for name in ("get_action", "read", "get_observation"):
        if hasattr(leader, name):
            action = getattr(leader, name)()
            if isinstance(action, dict):
                return action
            raise RuntimeError(f"Leader {name} returned {type(action)}, expected dict")
    raise RuntimeError("Could not find leader action method: tried get_action/read/get_observation")


def _send_follower_action(follower, action: dict[str, Any]) -> None:
    for name in ("send_action", "teleop_step"):
        if hasattr(follower, name):
            getattr(follower, name)(action)
            return
    if hasattr(follower, "bus") and hasattr(follower.bus, "write"):
        follower.bus.write("Goal_Position", action)
        return
    raise RuntimeError("Could not find follower action method: tried send_action/teleop_step/bus.write")
