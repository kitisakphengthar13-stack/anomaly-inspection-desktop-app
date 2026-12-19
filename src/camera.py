from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from contextlib import ExitStack
from ipaddress import IPv4Address
import re

import cv2
import numpy as np


CaptureFactory = Callable[..., object]


def camera_log(message: str) -> None:
    print(f"[camera] {message}", flush=True)


def camera_backend_candidates(platform_name: str | None = None) -> list[tuple[str, int | None]]:
    platform_value = platform_name or sys.platform
    if platform_value.startswith("win"):
        return [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)]
    return [("DEFAULT", None)]


def open_camera_capture_with_backend(
    camera_index: int,
    capture_factory: CaptureFactory | None = None,
    platform_name: str | None = None,
) -> tuple[object, str, str, int | None]:
    factory = capture_factory or cv2.VideoCapture
    candidates = camera_backend_candidates(platform_name)
    attempted = []
    for backend_name, backend_id in candidates:
        attempted.append(backend_name)
        camera_log(f"trying camera index {camera_index} with backend {backend_name}")
        try:
            capture = factory(camera_index) if backend_id is None else factory(camera_index, backend_id)
        except Exception as exc:
            camera_log(f"backend {backend_name} constructor failed: {exc}")
            continue
        try:
            opened = bool(capture.isOpened())
            camera_log(f"backend {backend_name} isOpened={opened}")
            if opened:
                selected = backend_name
                try:
                    selected = f"{backend_name}/{capture.getBackendName()}"
                except Exception:
                    pass
                camera_log(f"opened camera index {camera_index} with backend {selected}")
                return capture, selected, backend_name, backend_id
        except Exception as exc:
            camera_log(f"backend {backend_name} open check failed: {exc}")
        try:
            capture.release()
        except Exception:
            pass
    raise RuntimeError(f"Unable to open camera index {camera_index} using {' or '.join(attempted)}.")


def open_camera_capture(
    camera_index: int,
    capture_factory: CaptureFactory | None = None,
    platform_name: str | None = None,
) -> tuple[object, str]:
    capture, selected, _, _ = open_camera_capture_with_backend(camera_index, capture_factory, platform_name)
    return capture, selected


def reopen_camera_capture_with_backend(
    camera_index: int,
    backend_name: str,
    backend_id: int | None,
    capture_factory: CaptureFactory | None = None,
) -> tuple[object, str]:
    factory = capture_factory or cv2.VideoCapture
    camera_log(f"reopening camera index {camera_index} with backend {backend_name}")
    capture = factory(camera_index) if backend_id is None else factory(camera_index, backend_id)
    try:
        opened = bool(capture.isOpened())
        camera_log(f"reopened backend {backend_name} isOpened={opened}")
        if opened:
            selected = backend_name
            try:
                selected = f"{backend_name}/{capture.getBackendName()}"
            except Exception:
                pass
            camera_log(f"reopened camera index {camera_index} with backend {selected}")
            return capture, selected
    except Exception as exc:
        camera_log(f"reopened backend {backend_name} open check failed: {exc}")
    try:
        capture.release()
    except Exception:
        pass
    raise RuntimeError(f"Unable to reopen camera index {camera_index} using {backend_name}.")


def configure_webcam(capture: cv2.VideoCapture, width: int, height: int) -> None:
    if width > 0:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height > 0:
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)


@dataclass(frozen=True)
class GigECamera:
    address: str
    interface: str | None = None


class GigECapture:
    """A GigE Vision session that provides BGR inspection frames."""

    def __init__(self, camera: GigECamera, width: int = 0, height: int = 0) -> None:
        import viva_genicam as vg

        address = camera.address.strip()
        if not address:
            raise ValueError("Enter a GigE camera IPv4 address or MAC address.")
        try:
            ip = str(IPv4Address(address))
        except ValueError as exc:
            if not re.fullmatch(r"(?:[0-9a-fA-F]{2}[:-]?){5}[0-9a-fA-F]{2}", address):
                raise ValueError(f"Invalid GigE camera address: {address!r}. Enter an IPv4 or MAC address.") from exc
            mac = address.replace(":", "").replace("-", "").lower()
            device = next(
                (device for device in vg.discover(iface=camera.interface)
                 if device.mac.replace(":", "").replace("-", "").lower() == mac),
                None,
            )
        else:
            device = vg.discover_ip(ip)
        if device is None:
            raise RuntimeError(f"GigE camera {address} did not answer discovery.")

        self.address = address
        with ExitStack() as session:
            connection = session.enter_context(vg.connect_gige(device, iface=camera.interface))
            if width > 0:
                connection.set_integer("Width", width)
            if height > 0:
                connection.set_integer("Height", height)
            self._stream = session.enter_context(connection.stream())
            self._session = session.pop_all()

    def read(self) -> tuple[bool, np.ndarray | None]:
        frame = self._stream.next_frame(timeout_ms=2000)
        if frame is None:
            return False, None
        if not frame.is_complete:
            raise OSError(
                f"GigE camera {self.address} returned an incomplete frame "
                f"(block {frame.block_id}, status {frame.status.value}, missing packets {frame.missing_packets})."
            )
        return True, cv2.cvtColor(frame.to_rgb8(), cv2.COLOR_RGB2BGR)

    def release(self) -> None:
        self._session.close()
