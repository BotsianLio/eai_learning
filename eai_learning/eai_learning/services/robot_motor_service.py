from __future__ import annotations

from typing import Any, Callable


DEFAULT_SO101_MOTORS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


def release_all_motors_for_reset(device: Any, label: str, log: Callable[[str], None]) -> bool:
    ok = _set_torque(device, enable=False, label=label, motors=_available_motors(device), log=log)
    if ok:
        log(f"{label}: motors released for manual reset/repositioning.")
    else:
        log(f"{label}: motor release was not supported by detected APIs; reset manually if needed.")
    return ok


def enable_all_motors_for_policy(device: Any, label: str, log: Callable[[str], None]) -> bool:
    ok = _set_torque(device, enable=True, label=label, motors=_available_motors(device), log=log)
    if ok:
        log(f"{label}: motors enabled for policy control.")
    else:
        log(f"{label}: motor enable was not supported by detected APIs; policy action send may enable motors implicitly.")
    return ok


def _available_motors(device: Any) -> list[str]:
    values: list[str] = []
    for source in (
        getattr(device, "bus", None),
        getattr(device, "motor_bus", None),
        getattr(device, "config", None),
        device,
    ):
        if source is None:
            continue
        for attr in ("motors", "motor_names", "joint_names"):
            obj = getattr(source, attr, None)
            if isinstance(obj, dict):
                values.extend(str(key) for key in obj.keys())
            elif isinstance(obj, (list, tuple)):
                values.extend(str(item) for item in obj)
    values.extend(DEFAULT_SO101_MOTORS)
    seen = set()
    out = []
    for value in values:
        if value and value not in seen:
            out.append(value)
            seen.add(value)
    return out


def _set_torque(device: Any, enable: bool, label: str, motors: list[str], log: Callable[[str], None]) -> bool:
    bus = getattr(device, "bus", None) or getattr(device, "motor_bus", None)
    if bus is None:
        log(f"{label}: no motor bus found for torque control.")
        return False

    method_name = "enable_torque" if enable else "disable_torque"
    value = 1 if enable else 0
    per_motor_ok = False
    for motor in motors:
        if _try_torque_method(bus, method_name, motor) or _try_bus_write_torque(bus, value, motor):
            per_motor_ok = True

    if per_motor_ok:
        return True
    return _try_torque_method(bus, method_name, None) or _try_bus_write_torque(bus, value, None)


def _try_torque_method(bus: Any, method_name: str, motor: str | None) -> bool:
    method = getattr(bus, method_name, None)
    if method is None:
        return False
    attempts = [()] if motor is None else [(motor,), ([motor],)]
    for args in attempts:
        try:
            method(*args)
            return True
        except TypeError:
            continue
        except Exception:
            continue
    return False


def _try_bus_write_torque(bus: Any, value: int, motor: str | None) -> bool:
    write = getattr(bus, "write", None)
    if write is None:
        return False
    attempts = [("Torque_Enable", value)] if motor is None else [
        ("Torque_Enable", value, motor),
        ("Torque_Enable", {motor: value}),
        ("Torque_Enable", value, [motor]),
    ]
    for args in attempts:
        try:
            write(*args)
            return True
        except TypeError:
            continue
        except Exception:
            continue
    return False
