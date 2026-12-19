"""Pass inspection inputs through the GUI and verify its persisted output."""

import json
import os
from pathlib import Path
from time import monotonic, sleep

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from src.config import load_config
from src.database.database import DATABASE_NAME
from src.database.database import read_results
from src.ui.main_window import MainWindow
from src.ui.widgets import AppState

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def inspection_inputs():
    manifest = Path(os.environ.get("INSPECTION_TEST_INPUTS", ROOT / "outputs" / "inspection_qa.json"))
    if not manifest.is_file():
        pytest.skip("Set INSPECTION_TEST_INPUTS to a local inspection test manifest")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    return manifest.parent, data


@pytest.fixture
def inspection_window(inspection_inputs, tmp_path, monkeypatch):
    root, data = inspection_inputs
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "empty_torch_cache"))
    app = QApplication.instance() or QApplication([])
    output = tmp_path / "results"
    window = MainWindow(AppState(
        config_path=root / data["config"],
        image_output_dir=output / "image",
        camera_output_dir=output / "camera",
        logs_root_dir=output,
    ))
    window.resize(1100, 720)
    window.show()
    try:
        yield app, window, output
    finally:
        window.close()
        wait_until(app, lambda: not window.isVisible(), window.page_status.text)


def wait_until(app, condition, status):
    deadline = monotonic() + 60
    while not condition() and monotonic() < deadline:
        app.processEvents()
        sleep(0.01)
    assert condition(), status()


def test_image_input_displays_inspection_result_and_updates_history(inspection_inputs, inspection_window, tmp_path):
    root, data = inspection_inputs
    app, window, output = inspection_window
    config = load_config(root / data["config"])
    reference = cv2.imread(str(config.presence.reference_image_path))
    assert reference is not None
    invalid = tmp_path / "wrong_resolution.png"
    assert cv2.imwrite(str(invalid), np.pad(reference, ((1, 0), (0, 0), (0, 0))))
    cases = [(root / entry["path"], entry["result"]) for entry in data["images"]]
    cases.append((invalid, "ERROR"))

    window._set_page(3)
    page = window._inspect_image_page
    for image, expected in cases:
        page.image_path_edit.setText(str(image))
        assert page.run_button.isEnabled()
        page.run_button.click()
        wait_until(app, lambda: page._thread is None, page.operation_state_banner.text)

        records = read_results(output / "image" / DATABASE_NAME)
        record = next(row for row in records if Path(row["image_path"]) == image)
        assert page.result_badge.property("result") == record["final_result"] == expected
        if expected in {"OK", "NG"}:
            assert record["anomaly_ran"]
            assert np.isfinite(record["anomaly_score"])
            assert Path(record["heatmap_path"]).is_file()
            assert page.heatmap_preview.source_size().isValid()
        elif expected == "NO_PART":
            assert not record["anomaly_ran"]
        else:
            assert "dimensions" in record["error_message"]

    window._set_page(5)
    history = window._logs_page
    history.load_job_history_button.click()
    wait_until(app, lambda: history.records_proxy_model.rowCount() == len(cases), window.page_status.text)
    assert {row["final_result"] for row in history._rows} == {expected for _, expected in cases}


def test_captured_frame_is_inspected_and_saved(inspection_inputs, inspection_window, monkeypatch):
    root, data = inspection_inputs
    app, window, output = inspection_window
    expected = data["frame"]["result"]
    frame = cv2.imread(str(root / data["frame"]["path"]))
    assert frame is not None

    class FrameSource:
        def isOpened(self):
            return True

        def read(self):
            return True, frame

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: FrameSource())
    window._set_page(4)
    page = window._inspect_camera_page
    page.start_button.click()
    wait_until(app, page.capture_button.isEnabled, page.operation_state_banner.text)
    page.capture_button.click()
    page.inspect_button.click()
    wait_until(app, lambda: page._state == "result_ready", page.operation_state_banner.text)

    [record] = read_results(output / "camera" / DATABASE_NAME)
    assert record["inspection_mode"] == "camera"
    assert record["final_result"] == page.result_badge.property("result") == expected
    assert np.array_equal(cv2.imread(record["image_path"]), frame)



def test_gige_simulator_to_sqlite_history(tmp_path):
    from viva_genicam.testing import FakeGigeCamera

    from src.config import save_config_data, save_reference_image, save_zones
    from src.database.database import read_history

    app = QApplication.instance() or QApplication([])
    output = tmp_path / "results"
    config_path = tmp_path / "inspection.yaml"
    window = MainWindow(AppState(config_path=config_path, camera_output_dir=output / "camera", logs_root_dir=output))
    try:
        with FakeGigeCamera(width=72, height=48, pixel_format="Mono8") as fake:
            window.show()
            window._set_page(4)
            page = window._inspect_camera_page
            settings = page.camera_settings_dialog
            settings.camera_type.setCurrentIndex(settings.camera_type.findData("gige"))
            settings.address_edit.setText(fake.ip)
            page.start_button.click()
            wait_until(app, page.capture_button.isEnabled, window.page_status.text)
            page.capture_button.click()
            frame = page._captured_frame.copy()
            reference = save_reference_image(frame, tmp_path / "empty.png")
            zones = tmp_path / "zones.json"
            save_zones(zones, 72, 48, [[(4, 4), (64, 4), (64, 40), (4, 40)]])
            save_config_data(config_path, {
                "project": {"name": "GigE Transport Test"},
                "model": {"path": "unused-presence-only.pt"},
                "presence": {"reference_image_path": str(reference), "zones_path": str(zones)},
                "output": {"show_images": False, "save_csv_log": False},
            })
            page.inspect_button.click()
            wait_until(app, lambda: page._state == "result_ready", window.page_status.text)
            rows, _ = read_history(output / "camera" / DATABASE_NAME)
            [row] = rows
            assert row["final_result"] == "NO_PART"
            assert row["camera_source"] == f"GigE Vision {fake.ip}"
            assert row["reference_image_path"] == str(reference)
            assert row["zones_path"] == str(zones)
            assert np.array_equal(cv2.imread(row["image_path"]), frame)
            window._set_page(5)
            window._logs_page.load_job_history_button.click()
            wait_until(app, lambda: window._logs_page.records_proxy_model.rowCount() == 1, window.page_status.text)
            assert window._logs_page._rows[0]["run_id"] == row["run_id"]
            window.close()
            wait_until(app, lambda: not window.isVisible(), window.page_status.text)
    finally:
        window.close()
        wait_until(app, lambda: not window.isVisible(), window.page_status.text)
