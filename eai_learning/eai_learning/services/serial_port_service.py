from __future__ import annotations

import glob
from dataclasses import dataclass


@dataclass(frozen=True)
class SerialPortInfo:
    device: str
    description: str = ""

    @property
    def label(self) -> str:
        return f"{self.device} - {self.description}" if self.description else self.device


class SerialPortService:
    @staticmethod
    def scan_ports() -> tuple[SerialPortInfo, ...]:
        ports: dict[str, SerialPortInfo] = {}

        for pattern in ("/dev/ttyACM*", "/dev/ttyUSB*"):
            for device in glob.glob(pattern):
                ports.setdefault(device, SerialPortInfo(device=device))

        try:
            from serial.tools import list_ports  # type: ignore

            for port in list_ports.comports():
                device = str(port.device)
                if not device:
                    continue
                if device.startswith(("/dev/ttyACM", "/dev/ttyUSB")):
                    ports[device] = SerialPortInfo(
                        device=device,
                        description=str(port.description or "").strip(),
                    )
        except Exception:
            pass

        return tuple(ports[key] for key in sorted(ports, key=_port_sort_key))


def _port_sort_key(value: str) -> tuple[str, int]:
    prefix = value.rstrip("0123456789")
    suffix = value[len(prefix) :]
    try:
        return prefix, int(suffix)
    except ValueError:
        return value, -1
