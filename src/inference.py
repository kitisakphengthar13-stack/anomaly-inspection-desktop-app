"""Anomaly model loading, inference, and model validation."""

from __future__ import annotations

from dataclasses import dataclass
import csv
import logging
import re
import statistics
import tempfile
import warnings
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable, NamedTuple, Optional

import cv2
import numpy as np

from src.config import IMAGE_EXTENSIONS, InspectionConfig

def canonicalize_anomalib_model_name(model_name: str) -> str:
    """Normalize user-facing Anomalib model names to registry keys."""
    value = model_name.strip()
    if not value:
        return ""
    if value.lower() in {"patchcore", "patch_core"}:
        return "patchcore"
    value = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", value)
    value = re.sub(r"[^A-Za-z0-9]+", "_", value)
    return re.sub(r"_+", "_", value).strip("_").lower()


class AnomalibModelRegistry:
    """Class-level registry for installed Anomalib models.

    This intentionally resolves classes from ``anomalib.models`` without
    calling ``get_model()``, which can instantiate models and trigger cache or
    network access for some model families.
    """

    def available_model_names(self) -> set[str]:
        import anomalib.models as models

        return {canonicalize_anomalib_model_name(name) for name in models.list_models()}

    def is_supported(self, model_name: str) -> bool:
        try:
            self._resolve_canonical_name(model_name)
            return True
        except ValueError:
            return False

    def resolve_class(self, model_name: str) -> Any:
        import anomalib.models as models

        canonical_name = self._resolve_canonical_name(model_name)
        class_name = models.convert_snake_to_pascal_case(canonical_name)
        if hasattr(models, class_name):
            return getattr(models, class_name)
        raise ValueError(f"Anomalib model '{model_name}' is listed but class '{class_name}' is not available.")

    def _resolve_canonical_name(self, model_name: str) -> str:
        canonical_name = canonicalize_anomalib_model_name(model_name)
        if not canonical_name:
            raise ValueError("model.anomalib_model must not be blank.")
        available_names = self.available_model_names()
        if canonical_name in available_names:
            return canonical_name

        compact_name = canonical_name.replace("_", "")
        for available_name in available_names:
            if available_name.replace("_", "") == compact_name:
                return available_name

        available = ", ".join(sorted(available_names))
        raise ValueError(f"Unsupported Anomalib model '{model_name}'. Available models: {available}")


LEGACY_DEFAULT_CKPT_MODEL = "patchcore"


@dataclass(frozen=True)
class ResolvedAnomalibModel:
    name: str
    model_class: Any
    source: str


class AnomalibModelResolver:
    """Resolve the Anomalib model class used to load Lightning checkpoints."""

    def __init__(self, registry: AnomalibModelRegistry | None = None) -> None:
        self.registry = registry or AnomalibModelRegistry()

    def resolve_for_checkpoint(self, model_path: str | Path, anomalib_model: str | None) -> ResolvedAnomalibModel:
        requested = (anomalib_model or "").strip()
        if not requested:
            model_class = self.registry.resolve_class(LEGACY_DEFAULT_CKPT_MODEL)
            warnings.warn(
                "model.anomalib_model is not set for a Lightning checkpoint; "
                "using legacy PatchCore fallback. If this checkpoint is not PatchCore, "
                "set model.anomalib_model explicitly.",
                UserWarning,
                stacklevel=2,
            )
            return ResolvedAnomalibModel(
                name=LEGACY_DEFAULT_CKPT_MODEL,
                model_class=model_class,
                source="legacy_default",
            )

        canonical_name = canonicalize_anomalib_model_name(requested)
        if canonical_name == "auto":
            raise NotImplementedError(
                "model.anomalib_model: auto is not implemented for Lightning checkpoints yet. "
                "Set model.anomalib_model explicitly, for example 'patchcore' or 'reverse_distillation'."
            )

        model_class = self.registry.resolve_class(canonical_name)
        return ResolvedAnomalibModel(name=canonical_name, model_class=model_class, source="explicit")


@dataclass
class AnomalyResult:
    anomaly_score: Optional[float] = None
    pred_label: Optional[bool] = None
    backend_name: Optional[str] = None
    model_path: Optional[str] = None
    heatmap_path: Optional[str] = None
    heatmap: Optional[np.ndarray] = None
    error_message: Optional[str] = None


class BaseAnomalyBackend:
    backend_name = "base"

    def __init__(self, model_path: str | Path, device: str = "auto"):
        self.model_path = Path(model_path)
        self.device = resolve_device(device)

    def load(self) -> None:
        raise NotImplementedError

    def predict(self, image_bgr: np.ndarray) -> Any:
        raise NotImplementedError


class ExportedTorchBackend(BaseAnomalyBackend):
    """Backend for Anomalib exported Torch `.pt` artifacts."""

    backend_name = "exported_torch"

    def __init__(self, model_path: str | Path, device: str = "auto"):
        super().__init__(model_path, device)
        self.inferencer: Any = None

    def load(self) -> None:
        from anomalib.deploy import TorchInferencer

        self.inferencer = TorchInferencer(path=str(self.model_path), device=self.device)

    def predict(self, image_bgr: np.ndarray) -> Any:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        try:
            return self.inferencer.predict(image=image_rgb)
        except TypeError:
            return self.inferencer.predict(image_rgb)


class LightningCheckpointBackend(BaseAnomalyBackend):
    """Backend for Anomalib Lightning `.ckpt` checkpoints.

    Verified with Anomalib PatchCore Lightning checkpoints. PyTorch 2.6+
    requires `weights_only=False` for trusted local Anomalib checkpoints that
    contain custom metadata such as enums.
    """

    backend_name = "lightning_checkpoint"

    def __init__(
        self,
        model_path: str | Path,
        device: str = "auto",
        *,
        model_class: Any | None = None,
        model_name: str | None = None,
        model_source: str | None = None,
    ):
        super().__init__(model_path, device)
        self.model: Any = None
        self.model_class = model_class
        self.model_name = model_name or "unknown"
        self.model_source = model_source or "unknown"

    def load(self) -> None:
        if self.model_class is None:
            resolved = AnomalibModelResolver().resolve_for_checkpoint(self.model_path, None)
            self.model_class = resolved.model_class
            self.model_name = resolved.name
            self.model_source = resolved.source
        try:
            self.model = self.model_class.load_from_checkpoint(str(self.model_path), weights_only=False)
        except Exception as exc:
            if self.model_source == "legacy_default":
                raise RuntimeError(
                    "Lightning checkpoint loading failed after using the legacy PatchCore fallback. "
                    "No model.anomalib_model was set, so the checkpoint was loaded as PatchCore. "
                    "If this checkpoint is not PatchCore, set model.anomalib_model explicitly "
                    "(for example, reverse_distillation). "
                    f"Original error: {exc}"
                ) from exc
            raise
        self.model.eval()
        self.model.to(self.device)

    def predict(self, image_bgr: np.ndarray) -> Any:
        import torch

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(image_rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        tensor = tensor.to(self.device)
        with torch.inference_mode():
            try:
                return self.model(tensor)
            except TypeError:
                return self.model({"image": tensor})


class EngineCheckpointBackend(BaseAnomalyBackend):
    """Experimental Anomalib Engine-based backend for Lightning `.ckpt` checkpoints."""

    backend_name = "engine_checkpoint"

    def __init__(
        self,
        model_path: str | Path,
        device: str = "auto",
        *,
        model_class: Any,
        model_name: str,
        model_source: str,
    ):
        super().__init__(model_path, device)
        self.model: Any = None
        self.engine: Any = None
        self._engine_output_dir: tempfile.TemporaryDirectory | None = None
        self.model_class = model_class
        self.model_name = model_name
        self.model_source = model_source

    def load(self) -> None:
        from anomalib.engine import Engine

        try:
            self.model = self.model_class.load_from_checkpoint(str(self.model_path), weights_only=False)
        except Exception as exc:
            if self.model_source == "legacy_default":
                raise RuntimeError(
                    "Engine checkpoint loading failed after using the legacy PatchCore fallback. "
                    "No model.anomalib_model was set, so the checkpoint was loaded as PatchCore. "
                    "If this checkpoint is not PatchCore, set model.anomalib_model explicitly "
                    "(for example, reverse_distillation). "
                    f"Original error: {exc}"
                ) from exc
            raise
        self.model.eval()
        self.model.to(self.device)
        # The app renders its own artifacts, including for camera frames that
        # have no image filename for the Anomalib visualizer to save.
        if hasattr(self.model, "visualizer"):
            self.model.visualizer = None
        self._engine_output_dir = tempfile.TemporaryDirectory(prefix="anomalib_engine_")
        self.engine = Engine(
            accelerator=engine_accelerator(self.device),
            devices=1,
            logger=False,
            default_root_dir=self._engine_output_dir.name,
            enable_progress_bar=False,
        )

    def predict(self, image_bgr: np.ndarray) -> Any:
        if self.model is None or self.engine is None:
            raise RuntimeError("Engine checkpoint backend is not loaded.")
        import torch
        from anomalib.data import ImageBatch, ImageItem
        from torch.utils.data import DataLoader
        from torchvision.transforms.v2.functional import to_dtype, to_image

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = to_dtype(to_image(rgb), torch.float32, scale=True)
        item = ImageItem(image=image)
        loader = DataLoader([item], collate_fn=ImageBatch.collate, pin_memory=self.device.startswith("cuda"))
        predictions = self.engine.predict(model=self.model, dataloaders=loader, return_predictions=True)
        if not predictions:
            raise RuntimeError("Anomalib Engine did not return a prediction.")
        return predictions[0]


class OpenVINOBackend(BaseAnomalyBackend):
    """Backend for Anomalib OpenVINO `.xml` exports."""

    backend_name = "openvino"

    def __init__(self, model_path: str | Path, device: str = "auto"):
        self.model_path = Path(model_path)
        self.device = resolve_openvino_device(device)
        self.core: Any = None
        self.compiled_model: Any = None
        self.input_name: Optional[str] = None
        self.input_size: Optional[tuple[int, int]] = None
        self.input_shape: str = "unknown"
        self.output_names = ("pred_score", "pred_label", "anomaly_map", "pred_mask")

    def load(self) -> None:
        if self.model_path.suffix.lower() == ".xml":
            weights_path = self.model_path.with_suffix(".bin")
            if not weights_path.exists():
                raise FileNotFoundError(f"OpenVINO weights file does not exist: {weights_path}")

        from openvino import Core

        self.core = Core()
        model = self.core.read_model(str(self.model_path))
        self.compiled_model = self.core.compile_model(model, self.device)
        inputs = list(self.compiled_model.inputs)
        if not inputs:
            raise ValueError(f"OpenVINO model has no inputs: {self.model_path}")
        self._configure_input(inputs[0])

    def predict(self, image_bgr: np.ndarray) -> dict[str, Any]:
        if self.compiled_model is None or self.input_name is None or self.input_size is None:
            raise RuntimeError("OpenVINO backend is not loaded.")
        input_tensor = self.preprocess(image_bgr)
        raw_outputs = self.compiled_model({self.input_name: input_tensor})
        return {name: self._output_value(raw_outputs, name) for name in self.output_names}

    def preprocess(self, image_bgr: np.ndarray) -> np.ndarray:
        if self.input_size is None:
            raise RuntimeError("OpenVINO backend input shape has not been configured.")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_rgb = cv2.resize(image_rgb, self.input_size, interpolation=cv2.INTER_AREA)
        tensor = image_rgb.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))
        return np.expand_dims(tensor, axis=0)

    def _configure_input(self, input_port: Any) -> None:
        self.input_name = input_any_name(input_port)
        shape = openvino_shape_values(input_port)
        self.input_shape = shape.representation
        self.input_size = openvino_nchw_input_size(self.model_path, shape)

    def _output_value(self, raw_outputs: Any, output_name: str) -> Any:
        if isinstance(raw_outputs, dict):
            if output_name in raw_outputs:
                return raw_outputs[output_name]
            for key, value in raw_outputs.items():
                if input_any_name(key) == output_name:
                    return value
        if self.compiled_model is not None:
            for output in self.compiled_model.outputs:
                if input_any_name(output) == output_name:
                    try:
                        return raw_outputs[output]
                    except Exception:
                        return None
        return None


class AnomalyInferencer:
    """Model-agnostic Anomalib inference facade used by the pipeline."""

    def __init__(
        self,
        model_path: str | Path,
        anomaly_threshold: float = 0.5,
        device: str = "auto",
        model_format: str = "auto",
        anomalib_model: str | None = None,
        checkpoint_inference_mode: str = "engine",
    ):
        self.model_path = Path(model_path)
        self.anomaly_threshold = float(anomaly_threshold)
        self.requested_device = device
        self.device = resolve_device(device)
        self.model_format = model_format
        self.anomalib_model = anomalib_model
        self.checkpoint_inference_mode = normalize_checkpoint_inference_mode(checkpoint_inference_mode)
        self.backend: Optional[BaseAnomalyBackend] = None
        self.backend_name: Optional[str] = None
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return
        if not self.model_path.exists():
            raise FileNotFoundError(f"Anomaly model does not exist: {self.model_path}")
        self.backend = self._build_backend()
        self.backend.load()
        self.backend_name = self.backend.backend_name
        self._loaded = True

    def _build_backend(self) -> BaseAnomalyBackend:
        model_format = detect_model_format(self.model_path, self.model_format)
        if model_format == "torch_export":
            return ExportedTorchBackend(self.model_path, self.device)
        if model_format == "ckpt":
            resolved = AnomalibModelResolver().resolve_for_checkpoint(self.model_path, self.anomalib_model)
            if self.checkpoint_inference_mode == "direct":
                warnings.warn(
                    "model.checkpoint_inference_mode='direct' uses the legacy/debug Lightning checkpoint path. "
                    "The official default for .ckpt artifacts is Anomalib Engine inference.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            backend_class = (
                LightningCheckpointBackend
                if self.checkpoint_inference_mode == "direct"
                else EngineCheckpointBackend
            )
            return backend_class(
                self.model_path,
                self.device,
                model_class=resolved.model_class,
                model_name=resolved.name,
                model_source=resolved.source,
            )
        if model_format == "openvino":
            return OpenVINOBackend(self.model_path, self.requested_device)
        raise ValueError(f"Unsupported model format '{model_format}'.")

    def predict_image_path(self, image_path: str | Path, heatmap_path: Optional[str | Path] = None) -> AnomalyResult:
        self.load()
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            return AnomalyResult(
                backend_name=self.backend_name,
                model_path=str(self.model_path),
                error_message=f"Could not read image for anomaly inference: {image_path}",
            )
        return self.predict(image, heatmap_path=heatmap_path)

    def predict(self, image_bgr: np.ndarray, heatmap_path: Optional[str | Path] = None) -> AnomalyResult:
        self.load()
        try:
            prediction = self.backend.predict(image_bgr) if self.backend else None
            score = extract_score(prediction)
            pred_label = extract_pred_label(prediction)
            heatmap = extract_heatmap(prediction)
            saved_heatmap = try_save_heatmap(image_bgr, heatmap, heatmap_path) if heatmap_path else None
            if score is None:
                return AnomalyResult(
                    pred_label=pred_label,
                    backend_name=self.backend_name,
                    model_path=str(self.model_path),
                    heatmap_path=saved_heatmap,
                    heatmap=heatmap,
                    error_message="Anomalib prediction did not expose a usable anomaly score.",
                )
            return AnomalyResult(
                anomaly_score=float(score),
                pred_label=pred_label,
                backend_name=self.backend_name,
                model_path=str(self.model_path),
                heatmap_path=saved_heatmap,
                heatmap=heatmap,
            )
        except Exception as exc:
            logging.getLogger(__name__).exception("Anomaly inference failed: %s", self.model_path)
            if self.backend_name == EngineCheckpointBackend.backend_name:
                message = f"Engine checkpoint inference failed: {exc}"
            else:
                message = f"Anomaly inference failed: {exc}"
            return AnomalyResult(
                backend_name=self.backend_name,
                model_path=str(self.model_path),
                error_message=message,
            )


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def resolve_openvino_device(device: str) -> str:
    normalized = device.strip().lower()
    if normalized in {"", "auto", "cpu"}:
        return "CPU"
    if normalized == "cuda":
        return "GPU"
    return device.strip().upper()


def engine_accelerator(device: str) -> str:
    if device.lower().startswith("cuda"):
        return "gpu"
    if device.lower() == "cpu":
        return "cpu"
    return "auto"


def normalize_checkpoint_inference_mode(mode: str) -> str:
    normalized = str(mode or "engine").strip().lower()
    if normalized not in {"direct", "engine"}:
        raise ValueError("model.checkpoint_inference_mode must be one of: direct, engine.")
    return normalized


def detect_model_format(model_path: str | Path, requested_format: str = "auto") -> str:
    requested_format = requested_format.lower()
    aliases = {
        "pt": "torch_export",
        "torch": "torch_export",
        "torch_export": "torch_export",
        "ckpt": "ckpt",
        "openvino": "openvino",
        "xml": "openvino",
    }
    if requested_format != "auto":
        if requested_format not in aliases:
            raise ValueError("model.format must be one of: auto, ckpt, torch_export, openvino.")
        return aliases[requested_format]

    suffix = Path(model_path).suffix.lower()
    if suffix == ".ckpt":
        return "ckpt"
    if suffix == ".pt":
        return "torch_export"
    if suffix == ".xml":
        return "openvino"
    raise ValueError(f"Could not auto-detect model format from extension '{suffix}'.")


def input_any_name(value: Any) -> str:
    if isinstance(value, str):
        return value
    for attr_name in ("get_any_name", "get_node"):
        attr = getattr(value, attr_name, None)
        if attr is None:
            continue
        try:
            candidate = attr()
        except Exception:
            continue
        if isinstance(candidate, str):
            return candidate
        if candidate is not value:
            nested = input_any_name(candidate)
            if nested:
                return nested
    names = getattr(value, "names", None)
    if names:
        try:
            return next(iter(names))
        except Exception:
            pass
    return str(value)


class OpenVINOInputShape(NamedTuple):
    dimensions: tuple[Optional[int], ...]
    representation: str


def openvino_shape_values(input_port: Any) -> OpenVINOInputShape:
    shape = None
    for attr_name in ("get_partial_shape", "partial_shape", "shape"):
        attr = getattr(input_port, attr_name, None)
        if attr is None:
            continue
        try:
            shape = attr() if callable(attr) else attr
        except Exception:
            continue
        if shape is not None:
            break
    if shape is None:
        return OpenVINOInputShape((), "unknown")

    representation = str(shape)
    try:
        raw_dimensions = tuple(shape)
    except TypeError:
        raw_dimensions = tuple(getattr(shape, "dims", ()))
    return OpenVINOInputShape(tuple(openvino_dimension_value(dim) for dim in raw_dimensions), representation)


def openvino_dimension_value(dimension: Any) -> Optional[int]:
    is_dynamic = getattr(dimension, "is_dynamic", None)
    try:
        if bool(is_dynamic() if callable(is_dynamic) else is_dynamic):
            return None
    except Exception:
        pass

    for attr_name in ("get_length", "get_min_length"):
        attr = getattr(dimension, attr_name, None)
        if attr is None:
            continue
        try:
            value = int(attr())
        except Exception:
            continue
        if value >= 0:
            return value

    text = str(dimension).strip()
    if text in {"?", "-1", ""}:
        return None
    try:
        value = int(dimension)
    except Exception:
        try:
            value = int(text)
        except Exception:
            return None
    return value if value >= 0 else None


def openvino_nchw_input_size(model_path: Path, shape: OpenVINOInputShape) -> tuple[int, int]:
    dimensions = shape.dimensions
    if len(dimensions) != 4:
        raise unsupported_openvino_input_shape_error(model_path, shape.representation, "input rank is not 4")

    _, channels, height, width = dimensions
    if channels != 3:
        reason = f"channel dimension is {channels!r}, expected 3 for NCHW RGB input"
        if dimensions[-1] == 3:
            reason = "input appears to be NHWC; only fixed NCHW image input is supported"
        raise unsupported_openvino_input_shape_error(model_path, shape.representation, reason)
    if height is None or width is None:
        raise unsupported_openvino_input_shape_error(
            model_path,
            shape.representation,
            "height or width is dynamic or unavailable",
        )
    if height <= 0 or width <= 0:
        raise unsupported_openvino_input_shape_error(
            model_path,
            shape.representation,
            f"height and width must be positive, got H={height}, W={width}",
        )
    return (width, height)


def unsupported_openvino_input_shape_error(model_path: Path, detected_shape: str, reason: str) -> ValueError:
    return ValueError(
        "Unsupported OpenVINO model input shape. "
        f"Artifact: {model_path}. "
        f"Detected input shape: {detected_shape}. "
        f"Reason: {reason}. "
        "Use a fixed-shape exported OpenVINO image model with NCHW shape [N, 3, H, W]."
    )


def extract_score(prediction: Any) -> Optional[float]:
    candidates = candidate_values(prediction, ("pred_score", "anomaly_score", "score", "image_score"))
    for value in candidates:
        scalar = to_scalar(value)
        if scalar is not None:
            return scalar
    return None


def extract_pred_label(prediction: Any) -> Optional[bool]:
    candidates = candidate_values(prediction, ("pred_label", "label"))
    for value in candidates:
        scalar = to_scalar(value)
        if scalar is not None:
            return bool(scalar)
    return None


def extract_heatmap(prediction: Any) -> Optional[np.ndarray]:
    candidates = candidate_values(prediction, ("heat_map", "heatmap", "anomaly_map", "pred_mask", "prediction"))
    for value in candidates:
        arr = to_numpy(value)
        if arr is not None and arr.size > 1:
            return arr
    return None


def candidate_values(obj: Any, names: tuple[str, ...]) -> list[Any]:
    values = []
    if isinstance(obj, dict):
        values.extend(obj.get(name) for name in names if name in obj)
    for name in names:
        if hasattr(obj, name):
            values.append(getattr(obj, name))
    if isinstance(obj, (tuple, list)):
        for item in obj:
            values.extend(candidate_values(item, names))
    return values


def to_numpy(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    try:
        import torch

        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
    except Exception:
        pass
    try:
        return np.asarray(value)
    except Exception:
        return None


def to_scalar(value: Any) -> Optional[float]:
    arr = to_numpy(value)
    if arr is None or arr.size == 0:
        return None
    try:
        return float(np.ravel(arr)[0])
    except Exception:
        return None


def normalize_heatmap_to_uint8(heatmap: np.ndarray | None, image_shape: tuple[int, ...]) -> Optional[np.ndarray]:
    if heatmap is None:
        return None
    heatmap_arr = np.asarray(heatmap)
    if heatmap_arr.size == 0:
        return None
    heatmap_arr = np.squeeze(heatmap_arr)
    if heatmap_arr.ndim == 3:
        heatmap_arr = np.squeeze(heatmap_arr)
        if heatmap_arr.ndim == 3:
            heatmap_arr = heatmap_arr[..., 0]
    if heatmap_arr.ndim != 2:
        return None

    target_height, target_width = image_shape[:2]
    heatmap_arr = np.nan_to_num(heatmap_arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if heatmap_arr.shape[:2] != (target_height, target_width):
        heatmap_arr = cv2.resize(heatmap_arr, (target_width, target_height), interpolation=cv2.INTER_LINEAR)

    min_value = float(np.min(heatmap_arr))
    max_value = float(np.max(heatmap_arr))
    if max_value <= min_value:
        return np.zeros((target_height, target_width), dtype=np.uint8)
    normalized = (heatmap_arr - min_value) / (max_value - min_value)
    return np.clip(normalized * 255.0, 0, 255).astype(np.uint8)


def save_heatmap_overlay(image: np.ndarray, heatmap: np.ndarray, output_path: str | Path) -> str:
    heatmap_arr = np.asarray(heatmap)
    heatmap_arr = np.squeeze(heatmap_arr)
    if heatmap_arr.ndim == 3:
        heatmap_arr = np.squeeze(heatmap_arr)
        if heatmap_arr.ndim == 3:
            heatmap_arr = heatmap_arr[..., 0]
    if heatmap_arr.ndim != 2:
        raise ValueError(f"Expected 2D heatmap after squeezing, got shape {heatmap_arr.shape}.")
    heatmap_arr = heatmap_arr.astype(np.float32)
    heatmap_arr -= float(np.min(heatmap_arr))
    max_value = float(np.max(heatmap_arr))
    if max_value > 0:
        heatmap_arr /= max_value
    heatmap_arr = (heatmap_arr * 255).astype(np.uint8)
    if heatmap_arr.shape[:2] != image.shape[:2]:
        heatmap_arr = cv2.resize(heatmap_arr, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    colored = cv2.applyColorMap(heatmap_arr, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(image, 0.55, colored, 0.45, 0)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), overlay):
        raise OSError(f"Could not save heatmap: {output_path}")
    return str(output_path)


def try_save_heatmap(image: np.ndarray, heatmap: Optional[np.ndarray], output_path: str | Path) -> Optional[str]:
    if heatmap is None:
        return None
    return save_heatmap_overlay(image, heatmap, output_path)


@dataclass
class ValidationRow:
    image_path: str
    category: str
    ground_truth_label: str
    pred_score: float | None
    pred_label: bool | None
    correct: bool
    error: str = ""
    inference_seconds: float = 0.0
    backend_name: str = ""


def iter_labeled_images(
    test_root: str | Path,
    normal_folders: list[str],
    abnormal_folders: list[str],
) -> Iterable[tuple[Path, str, str]]:
    test_root = Path(test_root)
    folder_labels = {name: "normal" for name in normal_folders}
    folder_labels.update({name: "abnormal" for name in abnormal_folders})
    for folder_name, label in folder_labels.items():
        folder = test_root / folder_name
        if not folder.is_dir():
            raise ValueError(f"Expected test folder does not exist: {folder}")
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                yield path, folder_name, label


def run_anomaly_validation(
    config: InspectionConfig,
    test_root: str | Path,
    normal_folders: list[str],
    abnormal_folders: list[str],
    output_dir: str | Path,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_items = list(iter_labeled_images(test_root, normal_folders, abnormal_folders))
    inferencer = AnomalyInferencer(
        model_path=config.model.path,
        anomaly_threshold=config.model.anomaly_threshold,
        device=config.model.device,
        model_format=config.model.format,
        anomalib_model=config.model.anomalib_model,
        checkpoint_inference_mode=config.model.checkpoint_inference_mode,
    )
    inferencer.load()

    rows: list[ValidationRow] = []
    for image_path, category, gt_label in image_items:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            rows.append(
                ValidationRow(
                    image_path=str(image_path),
                    category=category,
                    ground_truth_label=gt_label,
                    pred_score=None,
                    pred_label=None,
                    correct=False,
                    error="Could not read image.",
                    backend_name=inferencer.backend_name or "",
                )
            )
            continue
        start = perf_counter()
        result = inferencer.predict(image)
        elapsed = perf_counter() - start
        gt_abnormal = gt_label == "abnormal"
        correct = result.pred_label == gt_abnormal if result.pred_label is not None else False
        rows.append(
            ValidationRow(
                image_path=str(image_path),
                category=category,
                ground_truth_label=gt_label,
                pred_score=result.anomaly_score,
                pred_label=result.pred_label,
                correct=correct,
                error=result.error_message or "",
                inference_seconds=elapsed,
                backend_name=result.backend_name or inferencer.backend_name or "",
            )
        )

    predictions_csv = output_dir / "predictions.csv"
    write_predictions_csv(rows, predictions_csv)
    valid_rows = [row for row in rows if not row.error and row.pred_score is not None]
    summary = build_validation_summary(valid_rows)
    folder_metrics = {
        folder: compute_metrics([row for row in valid_rows if row.category == folder])
        for folder in normal_folders + abnormal_folders
    }
    distributions = {
        folder: score_distribution([row.pred_score for row in valid_rows if row.category == folder])
        for folder in normal_folders + abnormal_folders
    }
    distributions["all_abnormal"] = score_distribution(
        [row.pred_score for row in valid_rows if row.ground_truth_label == "abnormal"]
    )
    sweep_rows = threshold_sweep(valid_rows)
    sweep_csv = output_dir / "threshold_sweep.csv"
    write_dict_csv(sweep_rows, sweep_csv)
    best_f1 = max(sweep_rows, key=lambda row: (row["f1"], row["recall"], -row["false_positive_rate"])) if sweep_rows else {}
    current_05 = compute_metrics(valid_rows, threshold=0.5)
    false_negatives = sorted(
        [row for row in valid_rows if row.ground_truth_label == "abnormal" and row.pred_label is False],
        key=lambda row: row.pred_score if row.pred_score is not None else -1,
        reverse=True,
    )
    false_positives = sorted(
        [row for row in valid_rows if row.ground_truth_label == "normal" and row.pred_label is True],
        key=lambda row: row.pred_score if row.pred_score is not None else -1,
        reverse=True,
    )
    write_error_list(false_negatives, output_dir / "false_negatives.csv")
    write_error_list(false_positives, output_dir / "false_positives.csv")

    report = {
        "prediction_csv": str(predictions_csv),
        "threshold_sweep_csv": str(sweep_csv),
        "false_negatives_csv": str(output_dir / "false_negatives.csv"),
        "false_positives_csv": str(output_dir / "false_positives.csv"),
        "total_images": len(valid_rows),
        "backend_name": inferencer.backend_name,
        "overall": summary,
        "threshold_0_5": current_05,
        "best_f1": best_f1,
        "folder_metrics": folder_metrics,
        "score_distributions": distributions,
        "false_negative_count": len(false_negatives),
        "false_positive_count": len(false_positives),
        "mean_inference_seconds": statistics.mean([row.inference_seconds for row in valid_rows])
        if valid_rows
        else 0.0,
    }
    write_summary_txt(report, output_dir / "summary.txt")
    return report


def compute_metrics(rows: list[ValidationRow], threshold: float | None = None) -> dict:
    tp = tn = fp = fn = 0
    for row in rows:
        gt = row.ground_truth_label == "abnormal"
        pred = row.pred_score >= threshold if threshold is not None and row.pred_score is not None else row.pred_label is True
        if gt and pred:
            tp += 1
        elif not gt and not pred:
            tn += 1
        elif not gt and pred:
            fp += 1
        else:
            fn += 1
    total = tp + tn + fp + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "total": total,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_negative_rate": fn / (tp + fn) if tp + fn else 0.0,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
    }


def build_validation_summary(rows: list[ValidationRow]) -> dict:
    return compute_metrics(rows)


def score_distribution(values: list[float | None]) -> dict:
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return {"count": 0, "min": "", "max": "", "mean": "", "median": "", "std": ""}
    return {
        "count": len(clean),
        "min": min(clean),
        "max": max(clean),
        "mean": statistics.mean(clean),
        "median": statistics.median(clean),
        "std": statistics.pstdev(clean),
    }


def threshold_sweep(rows: list[ValidationRow]) -> list[dict]:
    return [{"threshold": i / 100.0, **compute_metrics(rows, threshold=i / 100.0)} for i in range(101)]


def write_predictions_csv(rows: list[ValidationRow], output_path: Path) -> None:
    fieldnames = [
        "image_path",
        "category",
        "ground_truth_label",
        "pred_score",
        "pred_label",
        "correct",
        "error",
        "inference_seconds",
        "backend_name",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def write_dict_csv(rows: list[dict], output_path: Path) -> None:
    if not rows:
        output_path.write_text("", encoding="utf-8")
        return
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_error_list(rows: list[ValidationRow], output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["image_path", "category", "ground_truth_label", "pred_score", "pred_label"])
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "image_path": row.image_path,
                    "category": row.category,
                    "ground_truth_label": row.ground_truth_label,
                    "pred_score": row.pred_score,
                    "pred_label": row.pred_label,
                }
            )


def write_summary_txt(report: dict, output_path: Path) -> None:
    lines = []
    for key in (
        "prediction_csv",
        "threshold_sweep_csv",
        "false_negatives_csv",
        "false_positives_csv",
        "total_images",
        "backend_name",
        "mean_inference_seconds",
    ):
        lines.append(f"{key}={report[key]}")
    for section in ("overall", "threshold_0_5", "best_f1"):
        lines.append(f"{section}: {format_metrics(report[section])}")
    lines.append("folder_metrics:")
    for folder, metrics in report["folder_metrics"].items():
        lines.append(f"  {folder}: {format_metrics(metrics)}")
    lines.append("score_distributions:")
    for folder, distribution in report["score_distributions"].items():
        lines.append(f"  {folder}: {format_metrics(distribution)}")
    lines.append(f"false_negative_count={report['false_negative_count']}")
    lines.append(f"false_positive_count={report['false_positive_count']}")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def format_metrics(values: dict) -> str:
    return ", ".join(f"{key}={value:.6f}" if isinstance(value, float) else f"{key}={value}" for key, value in values.items())
