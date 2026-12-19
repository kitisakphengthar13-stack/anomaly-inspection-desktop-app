import csv

import cv2
import numpy as np
import pytest
import yaml

from src.config import PresenceConfig
from src.inference import EngineCheckpointBackend
from src.inspection import PresenceChecker
from src.inspection import FinalResult, InspectionResult
from src.config import PolygonZone, ZoneConfig, save_zones
from src.database.database import DATABASE_NAME
from src.database.database import save_results
from src.ui.pages.history_page import load_job_history_rows
from src.inspection import PreparedRuntimeManager


def test_camera_frame_enters_pipeline_without_reading_saved_file(tmp_path):
    reference = np.full((32, 48, 3), 200, dtype=np.uint8)
    ref = tmp_path / "reference.png"
    zones = tmp_path / "zones.json"
    cv2.imwrite(str(ref), reference)
    save_zones(zones, 48, 32, [[(0, 0), (47, 0), (47, 31), (0, 31)]])
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "model": {"path": str(tmp_path / "unused.pt")},
        "presence": {"reference_image_path": str(ref), "zones_path": str(zones)},
        "output": {"save_annotated": False, "save_heatmap": False, "save_presence_mask": False,
                   "organize_by_result": False, "save_csv_log": False},
    }), encoding="utf-8")
    runtime = PreparedRuntimeManager()
    missing_capture = tmp_path / "not_read_from_disk.png"
    result, reused = runtime.inspect_image(config, missing_capture, tmp_path / "out", frame=reference)
    assert result.final_result == FinalResult.NO_PART
    assert not reused
    assert not missing_capture.exists()
    result, reused = runtime.inspect_image(config, missing_capture, tmp_path / "out", frame=reference)
    assert reused
    assert result.final_result == FinalResult.NO_PART
    assert runtime.is_current(config)
    save_zones(zones, 48, 32, [[(1, 1), (46, 1), (46, 30), (1, 30)]])
    assert not runtime.is_current(config)


def test_legacy_csv_migration_is_repeatable_and_keeps_native_record(tmp_path):
    folder = tmp_path / "camera"
    folder.mkdir()
    db = folder / DATABASE_NAME
    native = InspectionResult(
        image_path="part.png", final_result=FinalResult.OK, run_id="run1",
        timestamp="2026-12-07T12:00:00", inspection_mode="camera", anomaly_score=0.123456789,
    )
    save_results(db, [native])
    source = folder / "inspection_log.csv"
    rows = [native.to_csv_row(), {**native.to_csv_row(), "run_id": "old", "image_path": "OLD.png",
                                  "image_name": "OLD.png", "final_result": "NG", "custom_field": "keep me"}]
    fields = list(rows[0]) + ["custom_field"]
    with source.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    original = source.read_bytes()
    for _ in range(2):
        results, _ = load_job_history_rows(tmp_path)
        assert len(results) == 2
        assert next(r for r in results if r["run_id"] == "run1")["anomaly_score"] == "0.123456789"
        assert next(r for r in results if r["run_id"] == "old")["custom_field"] == "keep me"
    filtered, _ = load_job_history_rows(tmp_path, result="NG", mode="Camera", search="old")
    assert len(filtered) == 1 and filtered[0]["run_id"] == "old"
    assert source.read_bytes() == original


def test_engine_uses_native_image_batch_and_matches_disk_preprocessing(tmp_path):
    pytest.importorskip("anomalib")
    from anomalib.data.utils import read_image

    image = np.random.default_rng(42).integers(0, 256, (21, 29, 3), dtype=np.uint8)
    original = tmp_path / "original.png"
    cv2.imwrite(str(original), image)
    expected = read_image(original, as_tensor=True)

    class FakeEngine:
        def predict(self, *, model, dataloaders, return_predictions):
            batch = next(iter(dataloaders))
            assert return_predictions
            np.testing.assert_array_equal(batch.image[0].numpy(), expected.numpy())
            return ["result"]

    backend = EngineCheckpointBackend(tmp_path / "unused.ckpt", device="cpu",
                                      model_class=object, model_name="test", model_source="explicit")
    backend.model = object()
    backend.engine = FakeEngine()
    assert backend.predict(image) == "result"


@pytest.mark.skipif(not hasattr(cv2, "cuda") or cv2.cuda.getCudaEnabledDeviceCount() <= 0,
                    reason="OpenCV CUDA device not available")
def test_cuda_mask_matches_cpu_for_multiple_frames(tmp_path):
    rng = np.random.default_rng(8)
    height, width = 128, 192
    reference = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    ref = tmp_path / "reference.png"
    cv2.imwrite(str(ref), reference)
    checker = PresenceChecker(PresenceConfig(ref, tmp_path / "zones.json"),
                              ZoneConfig(width, height, [PolygonZone("zone", [(10, 10), (width-10, 10), (width-10, height-10), (10, height-10)])]))
    checker._initialize_cuda()
    for _ in range(5):
        frame = rng.integers(0, 256, reference.shape, dtype=np.uint8)
        cpu, gpu = checker._diff_cpu(frame), checker._diff_cuda(frame)
        assert cv2.minMaxLoc(cv2.absdiff(cpu, gpu))[1] <= 1
        assert checker._metrics(cpu)[-1] == checker._metrics(gpu)[-1]
