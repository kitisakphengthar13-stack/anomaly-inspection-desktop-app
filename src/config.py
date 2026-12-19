"""Job configuration, paths, and station assets."""

from __future__ import annotations

from dataclasses import dataclass
import json
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import cv2
import numpy as np
import yaml

DEFAULT_PROJECT_NAME = "Default Job"
DEFAULT_PROJECT_SLUG = "default_job"
WINDOWS_RESERVED_PROJECT_SLUGS = {
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{index}" for index in range(1, 10)),
    *(f"lpt{index}" for index in range(1, 10)),
}


@dataclass(frozen=True)
class ModelConfig:
    path: Path
    anomaly_threshold: float
    device: str = "auto"
    format: str = "auto"
    anomalib_model: str | None = None
    checkpoint_inference_mode: str = "engine"

    @property
    def checkpoint_path(self) -> Path:
        return self.path


@dataclass(frozen=True)
class PresenceConfig:
    reference_image_path: Path
    zones_path: Path
    pixel_diff_threshold: int = 30
    min_foreground_ratio: float = 0.08
    min_blob_area: int = 500
    blur_kernel_size: int = 5
    morphology_kernel_size: int = 5
    use_largest_blob_filter: bool = True


@dataclass(frozen=True)
class OutputConfig:
    save_annotated: bool = True
    save_heatmap: bool = True
    save_presence_mask: bool = True
    organize_by_result: bool = True
    show_images: bool = False
    save_csv_log: bool = True


@dataclass(frozen=True)
class ProjectConfig:
    name: str = DEFAULT_PROJECT_NAME

    @property
    def slug(self) -> str:
        return make_project_slug(self.name)


@dataclass(frozen=True)
class InspectionConfig:
    project: ProjectConfig
    model: ModelConfig
    presence: PresenceConfig
    output: OutputConfig
    config_path: Path


def _resolve_path(raw: str, base_dir: Path) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def _require_section(data: Dict[str, Any], section: str) -> Dict[str, Any]:
    value = data.get(section)
    if not isinstance(value, dict):
        raise ValueError(f"Missing or invalid '{section}' section in config.")
    return value


def _validate_odd_kernel(name: str, value: int) -> int:
    if value < 0:
        raise ValueError(f"{name} must be >= 0.")
    if value not in (0, 1) and value % 2 == 0:
        raise ValueError(f"{name} must be 0, 1, or an odd integer.")
    return value


def load_config(config_path: str | Path) -> InspectionConfig:
    config_path = Path(config_path).resolve()
    with config_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}

    return parse_config(data, config_path)


def parse_config(data: dict[str, Any], config_path: str | Path) -> InspectionConfig:
    config_path = Path(config_path).resolve()
    if not isinstance(data, dict):
        raise ValueError("Config file must contain a YAML mapping.")

    base_dir = config_path.parent.parent if config_path.parent.name == "configs" else config_path.parent
    project_data = data.get("project", {}) or {}
    if not isinstance(project_data, dict):
        raise ValueError("Missing or invalid 'project' section in config.")
    model_data = _require_section(data, "model")
    presence_data = _require_section(data, "presence")
    output_data = data.get("output", {}) or {}

    threshold = float(model_data.get("anomaly_threshold", 0.5))
    if threshold < 0:
        raise ValueError("model.anomaly_threshold must be >= 0.")

    pixel_diff_threshold = int(presence_data.get("pixel_diff_threshold", 30))
    if not 0 <= pixel_diff_threshold <= 255:
        raise ValueError("presence.pixel_diff_threshold must be between 0 and 255.")

    min_foreground_ratio = float(presence_data.get("min_foreground_ratio", 0.08))
    if not 0 <= min_foreground_ratio <= 1:
        raise ValueError("presence.min_foreground_ratio must be between 0 and 1.")

    min_blob_area = int(presence_data.get("min_blob_area", 500))
    if min_blob_area < 0:
        raise ValueError("presence.min_blob_area must be >= 0.")

    model_path_value = model_data.get("path", model_data.get("checkpoint_path"))
    if not model_path_value:
        raise ValueError("model.path is required. Legacy model.checkpoint_path is also accepted.")
    model_format = str(model_data.get("format", "auto")).lower()
    if model_format not in {"auto", "ckpt", "torch_export", "pt", "torch", "openvino", "xml"}:
        raise ValueError("model.format must be one of: auto, ckpt, torch_export, openvino.")
    checkpoint_inference_mode = str(model_data.get("checkpoint_inference_mode", "engine") or "engine").strip().lower()
    if checkpoint_inference_mode not in {"direct", "engine"}:
        raise ValueError("model.checkpoint_inference_mode must be one of: direct, engine.")
    if checkpoint_inference_mode == "direct":
        warnings.warn(
            "model.checkpoint_inference_mode is deprecated and hidden from the public config contract. "
            "Lightning checkpoints use Anomalib Engine inference by default; direct mode is for internal debugging only.",
            DeprecationWarning,
            stacklevel=2,
        )

    anomalib_model_value = str(model_data["anomalib_model"]).strip() if model_data.get("anomalib_model") is not None else None
    model = ModelConfig(
        path=_resolve_path(str(model_path_value), base_dir),
        anomaly_threshold=threshold,
        device=str(model_data.get("device", "auto")),
        format="torch_export" if model_format in {"pt", "torch"} else "openvino" if model_format == "xml" else model_format,
        anomalib_model=anomalib_model_value or None,
        checkpoint_inference_mode=checkpoint_inference_mode,
    )
    presence = PresenceConfig(
        reference_image_path=_resolve_path(str(presence_data["reference_image_path"]), base_dir),
        zones_path=_resolve_path(str(presence_data["zones_path"]), base_dir),
        pixel_diff_threshold=pixel_diff_threshold,
        min_foreground_ratio=min_foreground_ratio,
        min_blob_area=min_blob_area,
        blur_kernel_size=_validate_odd_kernel("presence.blur_kernel_size", int(presence_data.get("blur_kernel_size", 5))),
        morphology_kernel_size=_validate_odd_kernel("presence.morphology_kernel_size", int(presence_data.get("morphology_kernel_size", 5))),
        use_largest_blob_filter=bool(presence_data.get("use_largest_blob_filter", True)),
    )
    output = OutputConfig(
        save_annotated=bool(output_data.get("save_annotated", True)),
        save_heatmap=bool(output_data.get("save_heatmap", True)),
        save_presence_mask=bool(output_data.get("save_presence_mask", True)),
        organize_by_result=bool(output_data.get("organize_by_result", True)),
        show_images=bool(output_data.get("show_images", False)),
        save_csv_log=bool(output_data.get("save_csv_log", True)),
    )
    project_name = str(project_data.get("name", "")).strip() or DEFAULT_PROJECT_NAME
    project = ProjectConfig(name=project_name)
    return InspectionConfig(project=project, model=model, presence=presence, output=output, config_path=config_path)


def normalize_project_name(name: str | None) -> str:
    value = (name or "").strip()
    return value or DEFAULT_PROJECT_NAME


def make_project_slug(name: str | None) -> str:
    import re

    normalized = normalize_project_name(name).lower()
    slug = re.sub(r"[^a-z0-9]+", "_", normalized)
    slug = re.sub(r"_+", "_", slug).strip("_") or DEFAULT_PROJECT_SLUG
    if slug in WINDOWS_RESERVED_PROJECT_SLUGS:
        return f"job_{slug}"
    return slug


def default_config_data(repo_root: Path | None = None) -> dict[str, Any]:
    root = repo_root or Path.cwd()
    sample_path = root / "configs" / "inspection.sample.yaml"
    if sample_path.exists():
        with sample_path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file) or {}
        if isinstance(data, dict):
            return data

    return {
        "project": {
            "name": "default_job",
        },
        "model": {
            "path": "path/to/anomaly_model.pt",
            "format": "auto",
            "anomalib_model": "",
            "anomaly_threshold": 0.5,
            "device": "auto",
        },
        "presence": {
            "reference_image_path": "data/reference/empty_reference.png",
            "zones_path": "configs/zones.json",
            "pixel_diff_threshold": 30,
            "min_foreground_ratio": 0.08,
            "min_blob_area": 500,
            "blur_kernel_size": 5,
            "morphology_kernel_size": 5,
            "use_largest_blob_filter": True,
        },
        "output": {
            "save_annotated": True,
            "save_heatmap": True,
            "save_presence_mask": True,
            "organize_by_result": True,
            "show_images": True,
            "save_csv_log": True,
        },
    }


def config_to_yaml_data(config: InspectionConfig) -> dict[str, Any]:
    model_data = {
        "path": str(config.model.path),
        "format": config.model.format,
        "anomaly_threshold": config.model.anomaly_threshold,
        "device": config.model.device,
    }
    if config.model.anomalib_model:
        model_data["anomalib_model"] = config.model.anomalib_model
    return {
        "project": {
            "name": config.project.name,
        },
        "model": model_data,
        "presence": {
            "reference_image_path": str(config.presence.reference_image_path),
            "zones_path": str(config.presence.zones_path),
            "pixel_diff_threshold": config.presence.pixel_diff_threshold,
            "min_foreground_ratio": config.presence.min_foreground_ratio,
            "min_blob_area": config.presence.min_blob_area,
            "blur_kernel_size": config.presence.blur_kernel_size,
            "morphology_kernel_size": config.presence.morphology_kernel_size,
            "use_largest_blob_filter": config.presence.use_largest_blob_filter,
        },
        "output": {
            "save_annotated": config.output.save_annotated,
            "save_heatmap": config.output.save_heatmap,
            "save_presence_mask": config.output.save_presence_mask,
            "organize_by_result": config.output.organize_by_result,
            "show_images": config.output.show_images,
            "save_csv_log": config.output.save_csv_log,
        },
    }


def save_config_data(path: str | Path, data: dict[str, Any]) -> None:
    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(data, file, sort_keys=False)


def validate_config_data(
    data: dict[str, Any],
    base_path: str | Path | None = None,
    *,
    require_existing_files: bool = False,
) -> InspectionConfig:
    _validate_required_path_fields(data)
    config = parse_config(data, base_path if base_path else Path.cwd() / "inspection.yaml")
    if require_existing_files:
        validate_required_files_exist(config)
    return config


def validate_required_files_exist(config: InspectionConfig) -> None:
    missing = [
        ("Model file", config.model.path),
        ("Reference image", config.presence.reference_image_path),
        ("Zones JSON", config.presence.zones_path),
    ]
    messages = [f"{label} does not exist: {path}" for label, path in missing if not path.exists()]
    if messages:
        raise ValueError("\n".join(messages))


def _validate_required_path_fields(data: dict[str, Any]) -> None:
    model = data.get("model", {}) if isinstance(data, dict) else {}
    presence = data.get("presence", {}) if isinstance(data, dict) else {}
    required = (
        ("model.path", model.get("path", model.get("checkpoint_path"))),
        ("presence.reference_image_path", presence.get("reference_image_path")),
        ("presence.zones_path", presence.get("zones_path")),
    )
    for name, value in required:
        if not str(value or "").strip():
            raise ValueError(f"{name} is required.")


DEFAULT_INSPECTION_JOB_NAME = DEFAULT_PROJECT_NAME
DEFAULT_JOB_SLUG = DEFAULT_PROJECT_SLUG
LEGACY_REFERENCE_IMAGE_PATH = Path("data/reference/empty_reference.png")
LEGACY_ZONES_PATH = Path("configs/zones.json")


def normalize_inspection_job_name(name: str | None) -> str:
    return normalize_project_name(name)


def make_job_slug(name: str | None) -> str:
    return make_project_slug(name)


def default_camera_output_dir(job_slug: str) -> Path:
    return Path("outputs") / (job_slug or DEFAULT_JOB_SLUG) / "camera"


def default_image_output_dir(job_slug: str) -> Path:
    return Path("outputs") / (job_slug or DEFAULT_JOB_SLUG) / "image"


def default_logs_root_dir(job_slug: str) -> Path:
    return Path("outputs") / (job_slug or DEFAULT_JOB_SLUG)


def default_job_asset_root(job_slug: str) -> Path:
    return Path("data") / "jobs" / (job_slug or DEFAULT_JOB_SLUG)


def default_reference_image_path(job_slug: str) -> Path:
    return default_job_asset_root(job_slug) / "reference" / "empty_reference.png"


def default_zones_path(job_slug: str) -> Path:
    return default_job_asset_root(job_slug) / "zones" / "zones.json"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def save_reference_image(frame: np.ndarray, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), frame):
        raise ValueError(f"Could not save reference image to {output_path}")
    return output_path


Point = Tuple[int, int]


@dataclass(frozen=True)
class PolygonZone:
    id: str
    points: List[Point]
    type: str = "polygon"


@dataclass(frozen=True)
class ZoneConfig:
    image_width: int
    image_height: int
    zones: List[PolygonZone]


def _validate_point(point: Sequence[int], width: int, height: int, zone_id: str) -> Point:
    if len(point) != 2:
        raise ValueError(f"Zone '{zone_id}' contains an invalid point: {point!r}.")
    x, y = int(point[0]), int(point[1])
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError(
            f"Zone '{zone_id}' point ({x}, {y}) is outside image bounds "
            f"width={width}, height={height}."
        )
    return x, y


def validate_zone_config(zone_config: ZoneConfig) -> None:
    if zone_config.image_width <= 0 or zone_config.image_height <= 0:
        raise ValueError("Zone image_width and image_height must be positive.")
    if not zone_config.zones:
        raise ValueError("Zone file must contain at least one polygon zone.")
    for zone in zone_config.zones:
        if zone.type != "polygon":
            raise ValueError(f"Unsupported zone type '{zone.type}' for zone '{zone.id}'.")
        if len(zone.points) < 3:
            raise ValueError(f"Zone '{zone.id}' must contain at least 3 points.")
        for point in zone.points:
            _validate_point(point, zone_config.image_width, zone_config.image_height, zone.id)


def load_zones(path: str | Path) -> ZoneConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    try:
        width = int(data["image_width"])
        height = int(data["image_height"])
        raw_zones = data["zones"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid zone file structure: {path}") from exc

    zones: List[PolygonZone] = []
    if not isinstance(raw_zones, list):
        raise ValueError("Zone file 'zones' field must be a list.")
    for idx, raw_zone in enumerate(raw_zones, start=1):
        if not isinstance(raw_zone, dict):
            raise ValueError(f"Zone entry #{idx} must be an object.")
        zone_id = str(raw_zone.get("id") or f"zone_{idx}")
        zone_type = str(raw_zone.get("type", "polygon"))
        raw_points = raw_zone.get("points")
        if not isinstance(raw_points, list):
            raise ValueError(f"Zone '{zone_id}' points must be a list.")
        points = [_validate_point(point, width, height, zone_id) for point in raw_points]
        zones.append(PolygonZone(id=zone_id, points=points, type=zone_type))

    zone_config = ZoneConfig(image_width=width, image_height=height, zones=zones)
    validate_zone_config(zone_config)
    return zone_config


def save_zones(path: str | Path, image_width: int, image_height: int, polygons: Iterable[Sequence[Point]]) -> None:
    zones = [
        {"id": f"zone_{idx}", "type": "polygon", "points": [[int(x), int(y)] for x, y in points]}
        for idx, points in enumerate(polygons, start=1)
    ]
    config = ZoneConfig(
        image_width=int(image_width),
        image_height=int(image_height),
        zones=[PolygonZone(id=item["id"], points=[tuple(point) for point in item["points"]]) for item in zones],
    )
    validate_zone_config(config)
    payload = {"image_width": int(image_width), "image_height": int(image_height), "zones": zones}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def zones_to_mask(zone_config: ZoneConfig) -> np.ndarray:
    mask = np.zeros((zone_config.image_height, zone_config.image_width), dtype=np.uint8)
    for zone in zone_config.zones:
        points = np.array(zone.points, dtype=np.int32)
        cv2.fillPoly(mask, [points], 255)
    return mask


def assert_zone_shape_matches(zone_config: ZoneConfig, image_shape: tuple[int, ...], label: str = "image") -> None:
    height, width = image_shape[:2]
    if width != zone_config.image_width or height != zone_config.image_height:
        raise ValueError(
            f"Zone dimensions ({zone_config.image_width}x{zone_config.image_height}) do not match "
            f"{label} dimensions ({width}x{height})."
        )
