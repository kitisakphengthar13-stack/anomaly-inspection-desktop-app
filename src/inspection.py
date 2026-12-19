"""Presence-gated inspection, artifacts, and prepared runtime."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum
import csv
import json
import logging
import re
import shutil
from pathlib import Path
from statistics import median
from threading import RLock
from time import perf_counter
from typing import Iterable, Optional

import cv2
import numpy as np

from src.config import (
    IMAGE_EXTENSIONS,
    InspectionConfig,
    PresenceConfig,
    ZoneConfig,
    assert_zone_shape_matches,
    config_to_yaml_data,
    load_config,
    load_zones,
    make_project_slug,
    normalize_project_name,
    zones_to_mask,
)
from src.database.database import DATABASE_NAME, save_results
from src.inference import AnomalyInferencer, AnomalyResult, normalize_heatmap_to_uint8

class PresenceStatus(str, Enum):
    PART_PRESENT = "PART_PRESENT"
    NO_PART = "NO_PART"
    ERROR = "ERROR"


class FinalResult(str, Enum):
    NO_PART = "NO_PART"
    OK = "OK"
    NG = "NG"
    ERROR = "ERROR"


@dataclass
class PresenceResult:
    status: PresenceStatus
    foreground_ratio: float = 0.0
    mean_diff: float = 0.0
    largest_blob_area: float = 0.0
    changed_pixel_count: int = 0
    zone_pixel_count: int = 0
    presence_mask_path: Optional[str] = None
    error_message: Optional[str] = None


@dataclass
class InspectionResult:
    image_path: str
    final_result: FinalResult
    run_id: Optional[str] = None
    timestamp: Optional[str] = None
    inspection_job: Optional[str] = None
    inspection_job_slug: Optional[str] = None
    inspection_mode: Optional[str] = None
    presence_status: Optional[PresenceStatus] = None
    foreground_ratio: Optional[float] = None
    mean_diff: Optional[float] = None
    largest_blob_area: Optional[float] = None
    changed_pixel_count: Optional[int] = None
    zone_pixel_count: Optional[int] = None
    anomaly_ran: bool = False
    anomaly_score: Optional[float] = None
    anomaly_pred_label: Optional[bool] = None
    anomaly_backend: Optional[str] = None
    anomaly_model_path: Optional[str] = None
    anomaly_threshold: Optional[float] = None
    annotated_image_path: Optional[str] = None
    heatmap_path: Optional[str] = None
    presence_mask_path: Optional[str] = None
    presence_time_ms: Optional[float] = None
    anomaly_time_ms: Optional[float] = None
    total_time_ms: Optional[float] = None
    error_message: Optional[str] = None

    def to_csv_row(self) -> dict:
        return {
            "run_id": self.run_id or "",
            "timestamp": self.timestamp or "",
            "inspection_job": self.inspection_job or "",
            "inspection_job_slug": self.inspection_job_slug or "",
            "inspection_mode": self.inspection_mode or "",
            "image_name": self.image_path.split("\\")[-1].split("/")[-1],
            "image_path": self.image_path,
            "final_result": self.final_result.value,
            "presence_status": self.presence_status.value if self.presence_status else "",
            "foreground_ratio": "" if self.foreground_ratio is None else f"{self.foreground_ratio:.6f}",
            "mean_diff": "" if self.mean_diff is None else f"{self.mean_diff:.6f}",
            "largest_blob_area": "" if self.largest_blob_area is None else f"{self.largest_blob_area:.2f}",
            "changed_pixel_count": "" if self.changed_pixel_count is None else str(self.changed_pixel_count),
            "zone_pixel_count": "" if self.zone_pixel_count is None else str(self.zone_pixel_count),
            "anomaly_ran": str(self.anomaly_ran).lower(),
            "anomaly_backend": self.anomaly_backend or "",
            "anomaly_pred_label": "" if self.anomaly_pred_label is None else str(self.anomaly_pred_label),
            "anomaly_score": "" if self.anomaly_score is None else f"{self.anomaly_score:.6f}",
            "fallback_anomaly_threshold": "" if self.anomaly_threshold is None else f"{self.anomaly_threshold:.6f}",
            "annotated_image_path": self.annotated_image_path or "",
            "heatmap_path": self.heatmap_path or "",
            "presence_mask_path": self.presence_mask_path or "",
            "presence_time_ms": "" if self.presence_time_ms is None else f"{self.presence_time_ms:.3f}",
            "anomaly_time_ms": "" if self.anomaly_time_ms is None else f"{self.anomaly_time_ms:.3f}",
            "total_time_ms": "" if self.total_time_ms is None else f"{self.total_time_ms:.3f}",
            "error_message": self.error_message or "",
        }


class PresenceChecker:
    def __init__(self, config: PresenceConfig, zone_config: ZoneConfig):
        self.config = config
        self.zone_config = zone_config
        self.reference_image = self._read_image(config.reference_image_path, "reference image")
        assert_zone_shape_matches(zone_config, self.reference_image.shape, "reference image")
        self.zone_mask = zones_to_mask(zone_config)
        self.zone_pixel_count = int(np.count_nonzero(self.zone_mask))
        if self.zone_pixel_count <= 0:
            raise ValueError("Combined polygon mask has zero pixels.")
        size = config.blur_kernel_size
        self._blur_size = (size, size) if size > 1 else None
        self._reference = cv2.GaussianBlur(self.reference_image, self._blur_size, 0) if self._blur_size else self.reference_image
        size = config.morphology_kernel_size
        self._kernel = np.ones((size, size), np.uint8) if size > 1 else None
        self._cuda = None
        self._cuda_gaussian = None
        self._cuda_checked = False
        self.backend = "cpu"

    @staticmethod
    def _read_image(path: str | Path, label: str) -> np.ndarray:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read {label}: {path}")
        return image

    def check_image_path(self, image_path: str | Path, debug_mask_path: Optional[str | Path] = None) -> PresenceResult:
        current = self._read_image(image_path, "inspection image")
        return self.check(current, debug_mask_path=debug_mask_path)

    def check(self, current_image: np.ndarray, debug_mask_path: Optional[str | Path] = None) -> PresenceResult:
        if current_image.shape[:2] != self.reference_image.shape[:2]:
            raise ValueError(
                "Inspection image dimensions "
                f"({current_image.shape[1]}x{current_image.shape[0]}) do not match reference image dimensions "
                f"({self.reference_image.shape[1]}x{self.reference_image.shape[0]})."
            )

        if not self._cuda_checked:
            self._select_backend(current_image)
        diff = self._diff_cuda(current_image) if self.backend == "cuda" else self._diff_cpu(current_image)
        changed, changed_pixel_count, foreground_ratio, mean_diff, largest_blob_area, status = self._metrics(diff)

        saved_mask_path = None
        if debug_mask_path is not None:
            debug_mask_path = Path(debug_mask_path)
            debug_mask_path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(debug_mask_path), changed):
                raise OSError(f"Could not save presence mask: {debug_mask_path}")
            saved_mask_path = str(debug_mask_path)

        return PresenceResult(
            status=status,
            foreground_ratio=foreground_ratio,
            mean_diff=mean_diff,
            largest_blob_area=largest_blob_area,
            changed_pixel_count=changed_pixel_count,
            zone_pixel_count=self.zone_pixel_count,
            presence_mask_path=saved_mask_path,
        )

    def _metrics(self, masked_diff: np.ndarray):
        _, changed = cv2.threshold(masked_diff, self.config.pixel_diff_threshold, 255, cv2.THRESH_BINARY)
        if self._kernel is not None:
            changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, self._kernel)
            changed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, self._kernel)

        changed_pixel_count = cv2.countNonZero(changed)
        foreground_ratio = changed_pixel_count / float(self.zone_pixel_count)
        mean_diff = cv2.mean(masked_diff, mask=self.zone_mask)[0]
        largest_blob_area = self._largest_blob_area(changed)

        ratio_pass = foreground_ratio >= self.config.min_foreground_ratio
        blob_pass = True
        if self.config.use_largest_blob_filter:
            blob_pass = largest_blob_area >= self.config.min_blob_area
        status = PresenceStatus.PART_PRESENT if ratio_pass and blob_pass else PresenceStatus.NO_PART

        return changed, changed_pixel_count, foreground_ratio, mean_diff, largest_blob_area, status

    def _diff_cpu(self, current: np.ndarray) -> np.ndarray:
        if self._blur_size:
            current = cv2.GaussianBlur(current, self._blur_size, 0)
        gray = cv2.cvtColor(cv2.absdiff(current, self._reference), cv2.COLOR_BGR2GRAY)
        return cv2.bitwise_and(gray, self.zone_mask)

    def _diff_cuda(self, current: np.ndarray) -> np.ndarray:
        reference, mask, frame, blurred, diff, gray, masked = self._cuda
        if self._blur_size and self._cuda_gaussian is None:
            current = cv2.GaussianBlur(current, self._blur_size, 0)
        frame.upload(current)
        if self._cuda_gaussian is not None:
            self._cuda_gaussian.apply(frame, dst=blurred)
            current_gpu = blurred
        else:
            current_gpu = frame
        cv2.cuda.absdiff(current_gpu, reference, dst=diff)
        cv2.cuda.cvtColor(diff, cv2.COLOR_BGR2GRAY, dst=gray)
        cv2.cuda.bitwise_and(gray, mask, dst=masked)
        return masked.download()

    def _initialize_cuda(self) -> None:
        self._cuda = tuple(cv2.cuda.GpuMat() for _ in range(7))
        reference, mask, frame, blurred, diff, gray, masked = self._cuda
        height, width = self.zone_mask.shape
        for matrix in (reference, frame, blurred, diff):
            matrix.create(height, width, cv2.CV_8UC3)
        for matrix in (gray, masked):
            matrix.create(height, width, cv2.CV_8UC1)
        mask.upload(self.zone_mask)
        if self._blur_size and hasattr(cv2.cuda, "createGaussianFilter"):
            self._cuda_gaussian = cv2.cuda.createGaussianFilter(cv2.CV_8UC3, cv2.CV_8UC3, self._blur_size, 0)
            frame.upload(self.reference_image)
            self._cuda_gaussian.apply(frame, dst=reference)
        else:
            reference.upload(self._reference)

    def _select_backend(self, current: np.ndarray) -> None:
        self.backend = "cpu"
        self._cuda_checked = True
        if not hasattr(cv2, "cuda") or cv2.cuda.getCudaEnabledDeviceCount() <= 0:
            return
        if not all(hasattr(cv2.cuda, name) for name in ("absdiff", "cvtColor", "bitwise_and", "GpuMat")):
            return
        self._initialize_cuda()
        cpu = self._diff_cpu(current)
        gpu = self._diff_cuda(current)
        # A one-level uint8 rounding difference is acceptable for Gaussian filtering.
        # Never select a GPU path whose initial result changes the presence decision.
        tolerance = 1 if self._cuda_gaussian is not None else 0
        if cv2.minMaxLoc(cv2.absdiff(cpu, gpu))[1] > tolerance or self._metrics(cpu)[-1] != self._metrics(gpu)[-1]:
            self._cuda = None
            self._cuda_gaussian = None
            logging.getLogger(__name__).warning("CUDA output differs from CPU beyond calibration tolerance; using CPU")
            return

        cpu_times, gpu_times = [], []
        for _ in range(5):
            for fn, times in ((self._diff_cpu, cpu_times), (self._diff_cuda, gpu_times)):
                start = perf_counter()
                self._metrics(fn(current))
                times.append(perf_counter() - start)
        cpu_time, gpu_time = median(cpu_times), median(gpu_times)
        if gpu_time < cpu_time:
            self.backend = "cuda"
        else:
            self._cuda = None
            self._cuda_gaussian = None
        logging.getLogger(__name__).info("Presence backend: %s (CPU %.3f ms, CUDA %.3f ms)", self.backend, cpu_time * 1000, gpu_time * 1000)

    @staticmethod
    def _largest_blob_area(binary_mask: np.ndarray) -> float:
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 0.0
        return float(max(cv2.contourArea(contour) for contour in contours))


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def contour_thickness_for_image(image_shape: tuple[int, ...]) -> int:
    min_dim = min(image_shape[:2])
    return int(_clamp(round(min_dim / 360.0), 2, 5))


def build_defect_mask_from_heatmap(
    heatmap: np.ndarray | None,
    image_shape: tuple[int, ...],
    threshold_ratio: float = 0.65,
) -> Optional[np.ndarray]:
    normalized = normalize_heatmap_to_uint8(heatmap, image_shape)
    if normalized is None:
        return None
    threshold_value = int(round(_clamp(threshold_ratio, 0.0, 1.0) * 255))
    _, mask = cv2.threshold(normalized, threshold_value, 255, cv2.THRESH_BINARY)
    if np.count_nonzero(mask) == 0:
        return mask
    kernel = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def extract_defect_contours(mask: np.ndarray | None, min_area: int) -> list[np.ndarray]:
    if mask is None or mask.size == 0:
        return []
    mask_arr = np.asarray(mask)
    if mask_arr.ndim != 2:
        return []
    contours, _ = cv2.findContours(mask_arr.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return sorted(
        [contour for contour in contours if cv2.contourArea(contour) >= min_area],
        key=cv2.contourArea,
        reverse=True,
    )


def draw_defect_contours(image: np.ndarray, contours: list[np.ndarray]) -> np.ndarray:
    output = image.copy()
    if contours:
        cv2.drawContours(
            output,
            contours,
            contourIdx=-1,
            color=(0, 0, 255),
            thickness=contour_thickness_for_image(image.shape),
            lineType=cv2.LINE_AA,
        )
    return output


def save_annotated_image(
    image: np.ndarray,
    result: InspectionResult,
    output_path: str | Path,
    anomaly_heatmap: np.ndarray | None = None,
) -> str:
    annotated = image.copy()
    if result.final_result == FinalResult.NG:
        mask = build_defect_mask_from_heatmap(anomaly_heatmap, image.shape)
        image_area = int(image.shape[0] * image.shape[1])
        min_area = max(20, int(round(image_area * 0.0002)))
        contours = extract_defect_contours(mask, min_area)
        annotated = draw_defect_contours(annotated, contours)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), annotated):
        raise OSError(f"Could not save annotated image: {output_path}")
    return str(output_path)


CSV_FIELDNAMES = [
    "run_id",
    "timestamp",
    "inspection_job",
    "inspection_job_slug",
    "inspection_mode",
    "image_name",
    "image_path",
    "final_result",
    "presence_status",
    "foreground_ratio",
    "mean_diff",
    "largest_blob_area",
    "changed_pixel_count",
    "zone_pixel_count",
    "anomaly_ran",
    "anomaly_backend",
    "anomaly_pred_label",
    "anomaly_score",
    "fallback_anomaly_threshold",
    "annotated_image_path",
    "heatmap_path",
    "presence_mask_path",
    "presence_time_ms",
    "anomaly_time_ms",
    "total_time_ms",
    "error_message",
]


class InspectionPipeline:
    def __init__(self, config: InspectionConfig, anomaly_inferencer: Optional[AnomalyInferencer] = None, *, config_path: str | Path | None = None):
        self.config = config
        self.config_path = None if config_path is None else Path(config_path).resolve()
        self.run_id = make_run_id()
        self.zone_config = load_zones(config.presence.zones_path)
        self.presence_checker = PresenceChecker(config.presence, self.zone_config)
        assert_zone_shape_matches(self.zone_config, self.presence_checker.reference_image.shape, "reference image")
        self.anomaly_inferencer = anomaly_inferencer
        self.last_folder_output_dir: Path | None = None

    def _get_anomaly_inferencer(self) -> AnomalyInferencer:
        if self.anomaly_inferencer is None:
            self.anomaly_inferencer = AnomalyInferencer(
                model_path=self.config.model.path,
                anomaly_threshold=self.config.model.anomaly_threshold,
                device=self.config.model.device,
                model_format=self.config.model.format,
                anomalib_model=self.config.model.anomalib_model,
                checkpoint_inference_mode=self.config.model.checkpoint_inference_mode,
            )
        return self.anomaly_inferencer

    def prepare_anomaly_backend(self) -> None:
        """Load the anomaly backend without running an inspection."""
        self._get_anomaly_inferencer().load()

    def inspect_image(
        self,
        image_path: str | Path,
        output_dir: str | Path,
        write_csv_log: bool = True,
        *,
        artifact_stem: str | None = None,
        run_id: str | None = None,
        inspection_mode: str = "image",
        frame: np.ndarray | None = None,
        camera_source: str | None = None,
    ) -> InspectionResult:
        image_path = Path(image_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = image_path.stem
        result_run_id = run_id or (make_run_id() if write_csv_log else self.run_id)
        if artifact_stem is None:
            artifact_stem = single_inspection_artifact_stem(stem, result_run_id) if write_csv_log else stem
        presence_mask_path = output_dir / "presence_masks" / f"{artifact_stem}_presence_mask.png"
        heatmap_path = output_dir / "heatmaps" / f"{artifact_stem}_heatmap.png"
        annotated_path = output_dir / "annotated" / f"{artifact_stem}_annotated.png"
        total_start = perf_counter()
        result = InspectionResult(
            image_path=str(image_path),
            final_result=FinalResult.ERROR,
            run_id=result_run_id,
            timestamp=current_timestamp(),
            inspection_job=self.inspection_job_name,
            inspection_job_slug=self.inspection_job_slug,
            inspection_mode=inspection_mode,
            anomaly_threshold=self.config.model.anomaly_threshold,
        )

        image = frame if frame is not None else cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            result.error_message = f"Could not read inspection image: {image_path}"
            result.total_time_ms = elapsed_ms(total_start)
            self._write_single_image_log(result, output_dir, write_csv_log, camera_source)
            return result

        anomaly_heatmap = None
        try:
            debug_mask = presence_mask_path if self.config.output.save_presence_mask else None
            presence_start = perf_counter()
            presence = self.presence_checker.check(image, debug_mask_path=debug_mask)
            presence_time_ms = elapsed_ms(presence_start)
            result = InspectionResult(
                image_path=str(image_path),
                final_result=FinalResult.NO_PART,
                run_id=result_run_id,
                timestamp=result.timestamp,
                inspection_job=self.inspection_job_name,
                inspection_job_slug=self.inspection_job_slug,
                inspection_mode=inspection_mode,
                presence_status=presence.status,
                foreground_ratio=presence.foreground_ratio,
                mean_diff=presence.mean_diff,
                largest_blob_area=presence.largest_blob_area,
                changed_pixel_count=presence.changed_pixel_count,
                zone_pixel_count=presence.zone_pixel_count,
                anomaly_threshold=self.config.model.anomaly_threshold,
                presence_mask_path=presence.presence_mask_path,
                presence_time_ms=presence_time_ms,
                anomaly_time_ms=0.0,
            )

            if presence.status == PresenceStatus.NO_PART:
                result.final_result = FinalResult.NO_PART
            else:
                result.anomaly_ran = True
                anomaly_start = perf_counter()
                anomaly = self._get_anomaly_inferencer().predict(
                    image,
                    heatmap_path=heatmap_path if self.config.output.save_heatmap else None,
                )
                result.anomaly_time_ms = elapsed_ms(anomaly_start)
                result.heatmap_path = anomaly.heatmap_path
                anomaly_heatmap = anomaly.heatmap
                if anomaly.error_message:
                    result.final_result = FinalResult.ERROR
                    result.error_message = anomaly.error_message
                else:
                    result.anomaly_score = anomaly.anomaly_score
                    result.anomaly_pred_label = anomaly.pred_label
                    result.anomaly_backend = anomaly.backend_name
                    result.anomaly_model_path = anomaly.model_path
                    if anomaly.pred_label is True:
                        result.final_result = FinalResult.NG
                    elif anomaly.pred_label is False:
                        result.final_result = FinalResult.OK
                    else:
                        result.final_result = (
                            FinalResult.NG
                            if anomaly.anomaly_score is not None
                            and anomaly.anomaly_score >= self.config.model.anomaly_threshold
                            else FinalResult.OK
                        )

        except Exception as exc:
            logging.getLogger(__name__).exception("Inspection failed for %s", image_path)
            result.final_result = FinalResult.ERROR
            result.error_message = str(exc)

        if self.config.output.save_annotated:
            try:
                result.annotated_image_path = save_annotated_image(
                    image,
                    result,
                    annotated_path,
                    anomaly_heatmap=anomaly_heatmap,
                )
            except Exception as exc:
                logging.getLogger(__name__).exception("Annotated output failed for %s", image_path)
                result.error_message = f"{result.error_message or ''} Annotated output failed: {exc}".strip()
                if result.final_result != FinalResult.ERROR:
                    result.final_result = FinalResult.ERROR

        if self.config.output.organize_by_result:
            self._copy_to_result_folder(image_path, result, output_dir, artifact_stem)
        result.total_time_ms = elapsed_ms(total_start)
        self._write_single_image_log(result, output_dir, write_csv_log, camera_source)
        if self.config.output.show_images:
            show_result_images(result)
        return result

    def inspect_folder(self, input_dir: str | Path, output_dir: str | Path) -> list[InspectionResult]:
        input_dir = Path(input_dir)
        output_base_dir = Path(output_dir)
        output_base_dir.mkdir(parents=True, exist_ok=True)
        folder_run_id = make_run_id()
        output_dir = create_folder_run_output_dir(output_base_dir, folder_run_id)
        self.last_folder_output_dir = output_dir
        image_paths = list(iter_image_files(input_dir))
        artifact_stems = unique_folder_artifact_stems(image_paths, input_dir)
        results = [
            self.inspect_image(
                path,
                output_dir,
                write_csv_log=False,
                artifact_stem=artifact_stems[path],
                run_id=folder_run_id,
                inspection_mode="folder",
            )
            for path in image_paths
        ]
        save_results(output_dir / DATABASE_NAME, results, context=self._run_context())
        if self.config.output.save_csv_log:
            write_summary_csv(results, output_dir / "summary.csv")
        return results

    def _run_context(self, camera_source: str | None = None) -> dict[str, str | None]:
        return {
            "config_path": str(self.config_path) if self.config_path is not None else None,
            "config_snapshot": json.dumps(config_to_yaml_data(self.config), ensure_ascii=False),
            "reference_image_path": str(self.config.presence.reference_image_path),
            "zones_path": str(self.config.presence.zones_path),
            "model_path": str(self.config.model.path),
            "camera_source": camera_source,
        }

    def _write_single_image_log(
        self, result: InspectionResult, output_dir: Path, write_csv_log: bool, camera_source: str | None
    ) -> None:
        if write_csv_log:
            save_results(output_dir / DATABASE_NAME, [result], context=self._run_context(camera_source))
            if self.config.output.save_csv_log:
                append_inspection_log_csv(result, output_dir / "inspection_log.csv")

    @property
    def inspection_job_name(self) -> str:
        return normalize_project_name(self.config.project.name)

    @property
    def inspection_job_slug(self) -> str:
        return make_project_slug(self.inspection_job_name)

    @staticmethod
    def _copy_to_result_folder(image_path: Path, result: InspectionResult, output_dir: Path, artifact_stem: str) -> None:
        result_dir = output_dir / result.final_result.value
        result_dir.mkdir(parents=True, exist_ok=True)
        source = Path(result.annotated_image_path) if result.annotated_image_path else image_path
        if source.exists():
            destination_name = source.name if result.annotated_image_path else f"{artifact_stem}{image_path.suffix}"
            shutil.copy2(source, result_dir / destination_name)


def iter_image_files(input_dir: str | Path) -> Iterable[Path]:
    input_dir = Path(input_dir)
    for path in sorted(input_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def single_inspection_artifact_stem(image_stem: str, run_id: str) -> str:
    return f"{image_stem}_{run_id}"


def folder_artifact_stem(relative_image_path: str | Path) -> str:
    relative_path = Path(relative_image_path)
    raw_parts = (*relative_path.parent.parts, relative_path.stem)
    joined = "_".join(part for part in raw_parts if part not in ("", "."))
    stem = re.sub(r"[^A-Za-z0-9]+", "_", joined)
    stem = re.sub(r"_+", "_", stem).strip("_")
    return stem or "image"


def unique_folder_artifact_stems(image_paths: list[Path], input_dir: str | Path) -> dict[Path, str]:
    input_dir = Path(input_dir)
    used: set[str] = set()
    stems: dict[Path, str] = {}
    for image_path in image_paths:
        base_stem = folder_artifact_stem(image_path.relative_to(input_dir))
        candidate = base_stem
        suffix = 2
        while candidate in used:
            candidate = f"{base_stem}_{suffix}"
            suffix += 1
        used.add(candidate)
        stems[image_path] = candidate
    return stems


def folder_run_output_dir(output_base_dir: str | Path, run_id: str) -> Path:
    return Path(output_base_dir) / f"run_{run_id}"


def create_folder_run_output_dir(output_base_dir: str | Path, run_id: str) -> Path:
    base_path = folder_run_output_dir(output_base_dir, run_id)
    candidate = base_path
    suffix = 1
    while candidate.exists():
        candidate = Path(f"{base_path}_{suffix:03d}")
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def write_summary_csv(results: list[InspectionResult], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for result in results:
            writer.writerow(result.to_csv_row())


def append_inspection_log_csv(result: InspectionResult, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and output_path.stat().st_size > 0:
        _upgrade_csv_schema_if_needed(output_path, result)
    should_write_header = not output_path.exists() or output_path.stat().st_size == 0
    with output_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDNAMES)
        if should_write_header:
            writer.writeheader()
        writer.writerow(result.to_csv_row())


def _upgrade_csv_schema_if_needed(output_path: Path, result: InspectionResult) -> None:
    with output_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames or []
        if fieldnames == CSV_FIELDNAMES:
            return
        rows = list(reader)

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(_expanded_legacy_csv_row(row, result))


def _expanded_legacy_csv_row(row: dict[str, str | None], result: InspectionResult) -> dict[str, str]:
    expanded = {field: (row.get(field) or "") for field in CSV_FIELDNAMES}
    expanded["inspection_job"] = expanded["inspection_job"] or result.inspection_job or ""
    expanded["inspection_job_slug"] = expanded["inspection_job_slug"] or result.inspection_job_slug or ""
    expanded["inspection_mode"] = expanded["inspection_mode"] or result.inspection_mode or ""
    return expanded


def make_run_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def current_timestamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


def elapsed_ms(start: float) -> float:
    return (perf_counter() - start) * 1000.0


def show_result_images(result: InspectionResult) -> None:
    windows = [
        ("Annotated", result.annotated_image_path),
        ("Heatmap", result.heatmap_path),
        ("Presence mask", result.presence_mask_path),
    ]
    shown = False
    for title, path in windows:
        if not path or not Path(path).exists():
            continue
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            continue
        cv2.imshow(title, image)
        shown = True
    if shown:
        cv2.waitKey(0)
        cv2.destroyAllWindows()


RUNTIME_NOT_PREPARED = "not_prepared"
RUNTIME_PREPARING = "preparing"
RUNTIME_READY = "ready"
RUNTIME_NEEDS_REFRESH = "needs_refresh"
RUNTIME_ERROR = "error"


@dataclass(frozen=True)
class RuntimeFingerprint:
    config_path: Path
    mtime_ns: int
    size: int
    assets: tuple[tuple[Path, int, int], ...] = ()


def config_for_desktop_runtime(config: InspectionConfig) -> InspectionConfig:
    return replace(config, output=replace(config.output, show_images=False))


def runtime_fingerprint(config_path: str | Path, config: InspectionConfig | None = None) -> RuntimeFingerprint:
    path = Path(config_path).resolve()
    stat = path.stat()
    assets = []
    if config is not None:
        paths = [config.model.path, config.presence.reference_image_path, config.presence.zones_path]
        if config.model.path.suffix.lower() == ".xml":
            paths.append(config.model.path.with_suffix(".bin"))
        for asset in paths:
            try:
                info = asset.stat()
                assets.append((asset, info.st_mtime_ns, info.st_size))
            except FileNotFoundError:
                # Model files can be absent for presence-only inspection.
                assets.append((asset, -1, -1))
    return RuntimeFingerprint(path, stat.st_mtime_ns, stat.st_size, tuple(assets))


class PreparedRuntimeManager:
    def __init__(self) -> None:
        self._state = RUNTIME_NOT_PREPARED
        self._error_message = ""
        self._fingerprint: RuntimeFingerprint | None = None
        self._pipeline: InspectionPipeline | None = None
        self._state_lock = RLock()
        self._inspection_lock = RLock()

    @property
    def state(self) -> str:
        with self._state_lock:
            return self._state

    @property
    def error_message(self) -> str:
        with self._state_lock:
            return self._error_message

    def mark_preparing(self) -> None:
        with self._state_lock:
            self._state = RUNTIME_PREPARING
            self._error_message = ""

    def mark_stale(self) -> None:
        with self._state_lock:
            if self._state in {RUNTIME_READY, RUNTIME_ERROR, RUNTIME_PREPARING} or self._pipeline is not None:
                self._state = RUNTIME_NEEDS_REFRESH
                self._error_message = ""

    def clear(self) -> None:
        with self._state_lock:
            self._state = RUNTIME_NOT_PREPARED
            self._error_message = ""
            self._fingerprint = None
            self._pipeline = None

    def prepare(self, config_path: str | Path) -> None:
        with self._inspection_lock:
            config = config_for_desktop_runtime(load_config(config_path))
            fingerprint = runtime_fingerprint(config_path, config)
            pipeline = InspectionPipeline(config, config_path=config_path)
            pipeline.prepare_anomaly_backend()
            with self._state_lock:
                self._fingerprint = fingerprint
                self._pipeline = pipeline
                self._state = RUNTIME_READY
                self._error_message = ""

    def set_error(self, message: str) -> None:
        with self._state_lock:
            self._state = RUNTIME_ERROR
            self._error_message = message

    def is_current(self, config_path: str | Path) -> bool:
        return self._current_pipeline(config_path) is not None

    def inspect_image(
        self,
        config_path: str | Path,
        image_path: str | Path,
        output_dir: str | Path,
        *,
        inspection_mode: str = "image",
        frame: np.ndarray | None = None,
        camera_source: str | None = None,
    ) -> tuple[InspectionResult, bool]:
        with self._inspection_lock:
            pipeline = self._current_pipeline(config_path)
            reused = pipeline is not None
            if pipeline is None:
                config = config_for_desktop_runtime(load_config(config_path))
                fingerprint = runtime_fingerprint(config_path, config)
                pipeline = InspectionPipeline(config, config_path=config_path)
                with self._state_lock:
                    self._fingerprint = fingerprint
                    self._pipeline = pipeline
                    self._state = RUNTIME_READY
                    self._error_message = ""
            kwargs = {"inspection_mode": inspection_mode}
            if frame is not None:
                kwargs["frame"] = frame
            if camera_source is not None:
                kwargs["camera_source"] = camera_source
            return pipeline.inspect_image(image_path, output_dir, **kwargs), reused

    def _current_pipeline(self, config_path: str | Path) -> InspectionPipeline | None:
        with self._state_lock:
            pipeline = self._pipeline
            if self._state != RUNTIME_READY or pipeline is None:
                return None
            try:
                fingerprint = runtime_fingerprint(config_path, pipeline.config)
            except OSError:
                return None
            return pipeline if self._fingerprint == fingerprint else None
