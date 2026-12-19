import numpy as np
from viva_genicam.testing import FakeGigeCamera

from src.camera import GigECamera, GigECapture


def test_gige_simulator_delivers_bgr_frames_and_releases_control():
    with FakeGigeCamera(width=72, height=48, pixel_format="Mono12p") as camera:
        for _ in range(2):
            capture = GigECapture(GigECamera(camera.ip))
            try:
                ok, frame = capture.read()
                assert ok
                assert frame.shape == (48, 72, 3)
                assert frame.dtype == np.uint8
                assert np.array_equal(frame[..., 0], frame[..., 1])
                assert np.array_equal(frame[..., 1], frame[..., 2])
                assert frame.max() > frame.min()
            finally:
                capture.release()
        assert camera.controller() is None
