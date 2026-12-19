from __future__ import annotations

from dataclasses import dataclass
import argparse
from src.camera import GigECamera, GigECapture, configure_webcam, open_camera_capture
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np

from src.config import load_config, load_zones, save_reference_image, save_zones
from src.inference import run_anomaly_validation
from src.inspection import FinalResult, InspectionPipeline, PresenceChecker

def _print_result(result) -> None:
    print(f"Image: {result.image_path}")
    print(f"Final result: {result.final_result.value}")
    print(f"Presence: {result.presence_status.value if result.presence_status else ''}")
    if result.foreground_ratio is not None:
        print(f"Foreground ratio: {result.foreground_ratio:.6f}")
    if result.mean_diff is not None:
        print(f"Mean diff: {result.mean_diff:.6f}")
    if result.largest_blob_area is not None:
        print(f"Largest blob area: {result.largest_blob_area:.2f}")
    if result.anomaly_score is not None:
        print(f"Anomaly score: {result.anomaly_score:.6f}")
        print(f"Anomaly threshold: {result.anomaly_threshold:.6f}")
    if result.anomaly_pred_label is not None:
        print(f"Anomaly pred_label: {result.anomaly_pred_label}")
    if result.anomaly_backend:
        print(f"Anomaly backend: {result.anomaly_backend}")
    if result.annotated_image_path:
        print(f"Annotated image: {result.annotated_image_path}")
    if result.heatmap_path:
        print(f"Heatmap: {result.heatmap_path}")
    if result.presence_mask_path:
        print(f"Presence mask: {result.presence_mask_path}")
    if result.error_message:
        print(f"Error: {result.error_message}")


def setup_zones(args: argparse.Namespace) -> int:
    run_zone_editor(args.image, args.zones)
    return 0


def capture_reference(args: argparse.Namespace) -> int:
    source = GigECamera(args.gige_address, args.gige_interface) if args.gige_address is not None else args.camera_index
    run_reference_capture(args.output, camera_index=source, width=args.width, height=args.height)
    return 0


def inspect_image(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    pipeline = InspectionPipeline(config, config_path=args.config)
    result = pipeline.inspect_image(args.image, args.output)
    _print_result(result)
    if config.output.save_csv_log:
        print(f"Inspection CSV log: {Path(args.output) / 'inspection_log.csv'}")
    return 1 if result.final_result == FinalResult.ERROR else 0


def inspect_folder(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    pipeline = InspectionPipeline(config, config_path=args.config)
    results = pipeline.inspect_folder(args.input, args.output)
    error_count = sum(1 for result in results if result.final_result == FinalResult.ERROR)
    print(f"Processed images: {len(results)}")
    print(f"Errors: {error_count}")
    if pipeline.last_folder_output_dir is not None:
        print(f"Folder inspection run directory: {pipeline.last_folder_output_dir}")
    if config.output.save_csv_log:
        summary_path = (
            pipeline.last_folder_output_dir / "summary.csv"
            if pipeline.last_folder_output_dir is not None
            else Path(args.output) / "summary.csv"
        )
        print(f"Folder summary CSV: {summary_path}")
    return 1 if error_count else 0


def test_presence(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    zones = load_zones(config.presence.zones_path)
    checker = PresenceChecker(config.presence, zones)
    output_dir = Path(args.output)
    result = checker.check_image_path(args.image, debug_mask_path=output_dir / "presence_mask.png")
    print(f"Presence: {result.status.value}")
    print(f"Foreground ratio: {result.foreground_ratio:.6f}")
    print(f"Mean diff: {result.mean_diff:.6f}")
    print(f"Largest blob area: {result.largest_blob_area:.2f}")
    print(f"Changed pixels: {result.changed_pixel_count}")
    print(f"Zone pixels: {result.zone_pixel_count}")
    if result.presence_mask_path:
        print(f"Presence mask: {result.presence_mask_path}")
    return 0


def validate_config(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    zones = load_zones(config.presence.zones_path)
    PresenceChecker(config.presence, zones)
    print("Config is valid.")
    print(f"Reference image: {config.presence.reference_image_path}")
    print(f"Zones: {config.presence.zones_path}")
    print(f"Model path: {config.model.path}")
    print(f"Model format: {config.model.format}")
    return 0


def validate_anomaly_model(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    report = run_anomaly_validation(
        config=config,
        test_root=args.test_root,
        normal_folders=args.normal_folders,
        abnormal_folders=args.abnormal_folders,
        output_dir=args.output,
    )
    print(f"Backend: {report['backend_name']}")
    print(f"Total images: {report['total_images']}")
    print(f"Predictions CSV: {report['prediction_csv']}")
    print(f"Threshold sweep CSV: {report['threshold_sweep_csv']}")
    print(f"Overall: {report['overall']}")
    print(f"Best F1: {report['best_f1']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Presence-gated anomaly inspection CLI.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    setup = subparsers.add_parser("setup-zones", help="Draw polygon zones on a reference image.")
    setup.add_argument("--image", required=True, help="Reference image path.")
    setup.add_argument("--zones", required=True, help="Output zone JSON path.")
    setup.set_defaults(func=setup_zones)

    capture = subparsers.add_parser("capture-reference", help="Capture an empty reference image from a webcam or GigE Vision camera.")
    capture.add_argument("--output", required=True, help="Output reference image path.")
    input_source = capture.add_mutually_exclusive_group()
    input_source.add_argument("--camera-index", type=int, default=0, help="OpenCV camera index. Default: 0.")
    input_source.add_argument("--gige-address", help="GigE Vision camera IPv4 or MAC address.")
    capture.add_argument("--gige-interface", help="Host interface for a GigE Vision camera.")
    capture.add_argument("--width", type=int, default=None, help="Optional requested capture width.")
    capture.add_argument("--height", type=int, default=None, help="Optional requested capture height.")
    capture.set_defaults(func=capture_reference)

    single = subparsers.add_parser("inspect-image", help="Inspect one image.")
    single.add_argument("--image", required=True, help="Input image path.")
    single.add_argument("--config", required=True, help="Inspection YAML config path.")
    single.add_argument("--output", required=True, help="Output directory.")
    single.set_defaults(func=inspect_image)

    folder = subparsers.add_parser("inspect-folder", help="Inspect a folder of images.")
    folder.add_argument("--input", required=True, help="Input folder.")
    folder.add_argument("--config", required=True, help="Inspection YAML config path.")
    folder.add_argument("--output", required=True, help="Output directory.")
    folder.set_defaults(func=inspect_folder)

    presence = subparsers.add_parser("test-presence", help="Run only the presence checker.")
    presence.add_argument("--image", required=True, help="Input image path.")
    presence.add_argument("--config", required=True, help="Inspection YAML config path.")
    presence.add_argument("--output", required=True, help="Output directory.")
    presence.set_defaults(func=test_presence)

    validate = subparsers.add_parser("validate-config", help="Validate config, zones, and reference image.")
    validate.add_argument("--config", required=True, help="Inspection YAML config path.")
    validate.set_defaults(func=validate_config)

    validate_model = subparsers.add_parser("validate-anomaly-model", help="Validate anomaly model on labeled folders.")
    validate_model.add_argument("--test-root", required=True, help="Root containing normal/abnormal category folders.")
    validate_model.add_argument("--normal-folders", nargs="+", required=True, help="Folder names treated as normal.")
    validate_model.add_argument("--abnormal-folders", nargs="+", required=True, help="Folder names treated as abnormal.")
    validate_model.add_argument("--config", required=True, help="Inspection YAML config path.")
    validate_model.add_argument("--output", required=True, help="Output directory.")
    validate_model.set_defaults(func=validate_anomaly_model)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "capture-reference" and args.gige_interface and not args.gige_address:
        parser.error("--gige-interface requires --gige-address")
    return args.func(args)


TOOLBAR_HEIGHT = 88
MAX_CANVAS_SIZE = (1920, 1080)
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass(frozen=True)
class ToolbarButton:
    action: str
    label: str
    rect: tuple[int, int, int, int]


@dataclass(frozen=True)
class DisplayLayout:
    canvas_width: int
    canvas_height: int
    source_width: int
    source_height: int
    image_rect: tuple[int, int, int, int]
    toolbar_rect: tuple[int, int, int, int]
    scale: float


def initial_canvas_size(source_shape: tuple[int, ...], max_size: tuple[int, int] = MAX_CANVAS_SIZE) -> tuple[int, int]:
    source_height, source_width = source_shape[:2]
    max_width, max_height = max_size
    available_height = max(1, max_height - TOOLBAR_HEIGHT)
    scale = min(1.0, max_width / source_width, available_height / source_height)
    display_width = max(1, int(round(source_width * scale)))
    display_height = max(1, int(round(source_height * scale)))
    return display_width, min(max_height, display_height + TOOLBAR_HEIGHT)


def toolbar_height_for_canvas(canvas_height: int) -> int:
    if canvas_height >= 260:
        return TOOLBAR_HEIGHT
    if canvas_height >= 170:
        return 64
    return max(44, canvas_height // 3)


def compute_display_layout(source_shape: tuple[int, ...], canvas_size: tuple[int, int]) -> DisplayLayout:
    source_height, source_width = source_shape[:2]
    canvas_width = max(80, int(canvas_size[0]))
    canvas_height = max(80, int(canvas_size[1]))
    toolbar_height = min(toolbar_height_for_canvas(canvas_height), max(40, canvas_height - 24))
    image_area_height = max(1, canvas_height - toolbar_height)
    scale = min(canvas_width / source_width, image_area_height / source_height)
    display_width = max(1, int(round(source_width * scale)))
    display_height = max(1, int(round(source_height * scale)))
    image_x = max(0, (canvas_width - display_width) // 2)
    image_y = max(0, (image_area_height - display_height) // 2)
    return DisplayLayout(
        canvas_width=canvas_width,
        canvas_height=canvas_height,
        source_width=source_width,
        source_height=source_height,
        image_rect=(image_x, image_y, display_width, display_height),
        toolbar_rect=(0, image_area_height, canvas_width, toolbar_height),
        scale=scale,
    )


def window_canvas_size(window_name: str, fallback: tuple[int, int], max_size: tuple[int, int] = MAX_CANVAS_SIZE) -> tuple[int, int]:
    try:
        _, _, width, height = cv2.getWindowImageRect(window_name)
        if width > 0 and height > 0:
            capped_width = min(width, max_size[0])
            capped_height = min(height, max_size[1])
            if capped_width != width or capped_height != height:
                cv2.resizeWindow(window_name, capped_width, capped_height)
            width = capped_width
            height = capped_height
            return width, height
    except Exception:
        pass
    return min(fallback[0], max_size[0]), min(fallback[1], max_size[1])


def layout_toolbar_buttons(
    width: int,
    actions: Sequence[tuple[str, str]],
    toolbar_height: int = TOOLBAR_HEIGHT,
    toolbar_y: int = 0,
) -> list[ToolbarButton]:
    if width <= 0:
        raise ValueError("Toolbar width must be positive.")
    margin = 8
    gap = 8
    font_scale = 0.46 if width >= 700 else 0.40
    pad_x = 10
    button_height = 34
    specs = list(actions)

    def total_width(scale: float, padding: int, spacing: int) -> int:
        widths = [cv2.getTextSize(label, FONT, scale, 1)[0][0] + padding * 2 for _, label in specs]
        return sum(widths) + spacing * max(0, len(widths) - 1) + margin * 2

    if total_width(font_scale, pad_x, gap) > width:
        font_scale = 0.36
        pad_x = 6
        gap = 5

    text_widths = [cv2.getTextSize(label, FONT, font_scale, 1)[0][0] + pad_x * 2 for _, label in specs]
    available = width - margin * 2 - gap * max(0, len(specs) - 1)
    if sum(text_widths) > available and specs:
        button_widths = [max(28, available // len(specs)) for _ in specs]
    else:
        button_widths = text_widths

    buttons: list[ToolbarButton] = []
    x = margin
    y1 = toolbar_y + 10
    y2 = toolbar_y + min(10 + button_height, toolbar_height - 28)
    for (action, label), button_width in zip(specs, button_widths):
        x2 = min(width - margin, x + button_width)
        buttons.append(ToolbarButton(action=action, label=label, rect=(x, y1, x2, y2)))
        x = x2 + gap
    return buttons


def draw_toolbar_on_canvas(
    canvas: np.ndarray,
    buttons: Sequence[ToolbarButton],
    toolbar_rect: tuple[int, int, int, int],
    status: str = "",
) -> None:
    x, y, width, height = toolbar_rect
    cv2.rectangle(canvas, (x, y), (x + width, y + height), (42, 42, 42), thickness=-1)
    cv2.line(canvas, (x, y), (x + width, y), (95, 95, 95), 1, cv2.LINE_AA)
    for button in buttons:
        x1, y1, x2, y2 = button.rect
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (72, 72, 72), thickness=-1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (180, 180, 180), thickness=1)
        text_size, _ = cv2.getTextSize(button.label, FONT, 0.42, 1)
        text_x = x1 + max(4, ((x2 - x1) - text_size[0]) // 2)
        text_y = y1 + ((y2 - y1) + text_size[1]) // 2
        cv2.putText(canvas, button.label, (text_x, text_y), FONT, 0.42, (245, 245, 245), 1, cv2.LINE_AA)
    if status:
        cv2.putText(canvas, (status[:160]), (x + 10, y + height - 14), FONT, 0.42, (230, 230, 230), 1, cv2.LINE_AA)


def draw_toolbar(width: int, buttons: Sequence[ToolbarButton], status: str = "", toolbar_height: int = TOOLBAR_HEIGHT) -> np.ndarray:
    toolbar = np.full((toolbar_height, width, 3), (42, 42, 42), dtype=np.uint8)
    draw_toolbar_on_canvas(toolbar, buttons, (0, 0, width, toolbar_height), status=status)
    return toolbar


def compose_with_toolbar(image: np.ndarray, buttons: Sequence[ToolbarButton], status: str = "") -> np.ndarray:
    toolbar = draw_toolbar(image.shape[1], buttons, status=status)
    return np.vstack([image, toolbar])


def render_interactive_canvas(
    source_image: np.ndarray,
    actions: Sequence[tuple[str, str]],
    status: str,
    canvas_size: tuple[int, int],
) -> tuple[np.ndarray, DisplayLayout, list[ToolbarButton]]:
    layout = compute_display_layout(source_image.shape, canvas_size)
    canvas = np.full((layout.canvas_height, layout.canvas_width, 3), (28, 28, 28), dtype=np.uint8)
    image_x, image_y, image_width, image_height = layout.image_rect
    resized = cv2.resize(source_image, (image_width, image_height), interpolation=cv2.INTER_AREA if layout.scale < 1 else cv2.INTER_LINEAR)
    canvas[image_y : image_y + image_height, image_x : image_x + image_width] = resized
    toolbar_x, toolbar_y, toolbar_width, toolbar_height = layout.toolbar_rect
    buttons = layout_toolbar_buttons(toolbar_width, actions, toolbar_height=toolbar_height, toolbar_y=toolbar_y)
    draw_toolbar_on_canvas(canvas, buttons, layout.toolbar_rect, status=status)
    return canvas, layout, buttons


def toolbar_action_at(buttons: Sequence[ToolbarButton], x: int, y: int, image_height: int | None = None) -> str | None:
    if image_height is not None:
        if y < image_height:
            return None
        if all(button.rect[1] < image_height for button in buttons):
            y = y - image_height
    for button in buttons:
        x1, y1, x2, y2 = button.rect
        if x1 <= x <= x2 and y1 <= y <= y2:
            return button.action
    return None


def display_to_source(layout: DisplayLayout, x: int, y: int) -> tuple[int, int] | None:
    image_x, image_y, image_width, image_height = layout.image_rect
    if not (image_x <= x < image_x + image_width and image_y <= y < image_y + image_height):
        return None
    source_x = int((x - image_x) / layout.scale)
    source_y = int((y - image_y) / layout.scale)
    if not (0 <= source_x < layout.source_width and 0 <= source_y < layout.source_height):
        return None
    return source_x, source_y


Point = Tuple[int, int]
ZONE_ACTIONS = (
    ("undo", "Undo Point"),
    ("finish", "Finish Polygon"),
    ("new", "New Polygon"),
    ("clear", "Clear Current"),
    ("save", "Save Zones"),
    ("quit", "Quit"),
)


class OpenCVZoneEditor:
    def __init__(self, image_path: str | Path, zones_path: str | Path):
        self.image_path = Path(image_path)
        self.zones_path = Path(zones_path)
        self.image = cv2.imread(str(self.image_path), cv2.IMREAD_COLOR)
        if self.image is None:
            raise ValueError(f"Could not read reference image: {self.image_path}")
        self.polygons: List[List[Point]] = []
        self.current_points: List[Point] = []
        self.buttons: list[ToolbarButton] = []
        self.layout: DisplayLayout | None = None
        self.canvas_size = initial_canvas_size(self.image.shape)
        self.status = "Click image to add points. Use toolbar to finish and save."
        self.unsaved_changes = False
        self.quit_armed = False
        self.window_name = "Polygon Zone Editor"

    def run(self) -> None:
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, self.canvas_size[0], self.canvas_size[1])
        cv2.setMouseCallback(self.window_name, self._on_mouse)

        while True:
            self.canvas_size = window_canvas_size(self.window_name, self.canvas_size)
            cv2.imshow(self.window_name, self._render(self.canvas_size))
            key = cv2.waitKey(20) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                if self._request_quit():
                    break
            if not self.running:
                break
        cv2.destroyWindow(self.window_name)

    @property
    def running(self) -> bool:
        return not getattr(self, "_should_exit", False)

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        action = toolbar_action_at(self.buttons, x, y)
        if action:
            self._handle_action(action)
            return
        source_point = display_to_source(self.layout, x, y) if self.layout else None
        if source_point is not None:
            self.current_points.append(source_point)
            self.status = f"Current polygon points: {len(self.current_points)}"
            self.unsaved_changes = True
            self.quit_armed = False

    def _finish_polygon(self) -> bool:
        if len(self.current_points) >= 3:
            self.polygons.append(self.current_points.copy())
            self.current_points.clear()
            self.status = f"Finished polygon. Total polygons: {len(self.polygons)}"
            self.unsaved_changes = True
            self.quit_armed = False
            return True
        self.status = "Need at least 3 points to finish polygon."
        return False

    def _handle_action(self, action: str) -> None:
        if action == "undo":
            if self.current_points:
                self.current_points.pop()
                self.status = f"Undid point. Current points: {len(self.current_points)}"
                self.unsaved_changes = True
            else:
                self.status = "No current point to undo."
        elif action == "finish":
            self._finish_polygon()
        elif action == "new":
            if self.current_points:
                self.status = "Finish current polygon before starting another."
            else:
                self.status = "Ready for a new polygon. Click image to add points."
        elif action == "clear":
            if self.current_points:
                self.current_points.clear()
                self.status = "Cleared current unfinished polygon."
                self.unsaved_changes = True
            else:
                self.status = "No current polygon points to clear."
        elif action == "save":
            self._save_zones()
        elif action == "quit":
            self._request_quit()

    def _save_zones(self) -> None:
        skipped_unfinished = False
        if len(self.current_points) >= 3:
            self._finish_polygon()
        elif self.current_points:
            skipped_unfinished = True

        if not self.polygons:
            self.status = "No valid polygon to save."
            return

        save_zones(
            self.zones_path,
            image_width=self.image.shape[1],
            image_height=self.image.shape[0],
            polygons=self.polygons,
        )
        self.unsaved_changes = False
        self.quit_armed = False
        self.status = f"Saved {len(self.polygons)} polygon zone(s) to {self.zones_path}"
        if skipped_unfinished:
            self.status += "; unfinished polygon was not saved."
        print(self.status)

    def _request_quit(self) -> bool:
        if self.unsaved_changes and not self.quit_armed:
            self.quit_armed = True
            self.status = "Unsaved changes. Click Quit again or press Q/Esc again to exit."
            return False
        self._should_exit = True
        return True

    def _render(self, canvas_size: tuple[int, int]):
        canvas = self.image.copy()
        for polygon in self.polygons:
            for idx, point in enumerate(polygon):
                cv2.circle(canvas, point, 4, (0, 255, 255), -1)
                cv2.line(canvas, point, polygon[(idx + 1) % len(polygon)], (0, 255, 255), 2)
        for idx, point in enumerate(self.current_points):
            cv2.circle(canvas, point, 4, (0, 255, 0), -1)
            if idx > 0:
                cv2.line(canvas, self.current_points[idx - 1], point, (0, 255, 0), 2)

        status = f"{self.status} Polygons: {len(self.polygons)} | Current points: {len(self.current_points)}"
        rendered, self.layout, self.buttons = render_interactive_canvas(canvas, ZONE_ACTIONS, status, canvas_size)
        return rendered


def run_zone_editor(image_path: str | Path, zones_path: str | Path) -> None:
    OpenCVZoneEditor(image_path, zones_path).run()


LIVE_ACTIONS = (("capture", "Capture Background"), ("quit", "Quit"))
CAPTURED_ACTIONS = (("save", "Use as Reference"), ("retake", "Retake"), ("quit", "Quit"))


class ReferenceCaptureUI:
    def __init__(self, output_path: str | Path, camera_index: int | GigECamera = 0, width: int | None = None, height: int | None = None):
        self.output_path = Path(output_path)
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.window_name = "Capture Empty Reference"
        self.state = "live"
        self.status = "Point camera at empty station, then capture."
        self.current_frame: np.ndarray | None = None
        self.captured_frame: np.ndarray | None = None
        self.buttons: list[ToolbarButton] = []
        self.layout: DisplayLayout | None = None
        self.canvas_size = (640, 480 + 88)
        self.running = True

    def run(self) -> None:
        gige = isinstance(self.camera_index, GigECamera)
        width, height = self.width or 0, self.height or 0
        capture = GigECapture(self.camera_index, width, height) if gige else open_camera_capture(self.camera_index)[0]
        window_created = False
        try:
            if not gige:
                configure_webcam(capture, width, height)
            ok, frame = capture.read()
            if not ok:
                raise ValueError("Could not read initial camera frame.")
            self.current_frame = frame
            self._report_resolution(frame)
            self.canvas_size = initial_canvas_size(frame.shape)
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            window_created = True
            cv2.resizeWindow(self.window_name, self.canvas_size[0], self.canvas_size[1])
            cv2.setMouseCallback(self.window_name, self._on_mouse)

            while self.running:
                if self.state == "live":
                    ok, frame = capture.read()
                    if not ok:
                        self.status = "Could not read camera frame."
                        key = cv2.waitKey(30) & 0xFF
                        if key in (27, ord("q"), ord("Q")):
                            break
                        continue
                    self.current_frame = frame
                    frame_to_render = frame
                else:
                    frame_to_render = self.captured_frame
                self.canvas_size = window_canvas_size(self.window_name, self.canvas_size)
                canvas = self._render(frame_to_render, self.canvas_size)
                cv2.imshow(self.window_name, canvas)
                key = cv2.waitKey(20) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
        finally:
            try:
                capture.release()
            finally:
                if window_created:
                    cv2.destroyWindow(self.window_name)

    def _report_resolution(self, frame: np.ndarray) -> None:
        actual_width, actual_height = frame.shape[1], frame.shape[0]
        if self.width and self.height and (actual_width != self.width or actual_height != self.height):
            print(
                f"Requested camera resolution {self.width}x{self.height}; "
                f"actual frame resolution is {actual_width}x{actual_height}."
            )

    def _render(self, frame: np.ndarray | None, canvas_size: tuple[int, int]) -> np.ndarray:
        if frame is None:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
        actions = LIVE_ACTIONS if self.state == "live" else CAPTURED_ACTIONS
        canvas, self.layout, self.buttons = render_interactive_canvas(frame, actions, self.status, canvas_size)
        return canvas

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        frame = self.current_frame if self.state == "live" else self.captured_frame
        if frame is None:
            return
        action = toolbar_action_at(self.buttons, x, y)
        if action:
            self._handle_action(action)

    def _handle_action(self, action: str) -> None:
        if action == "capture" and self.current_frame is not None:
            self.captured_frame = self.current_frame.copy()
            self.state = "captured"
            self.status = "Review captured frame. Save, retake, or quit."
        elif action == "retake":
            self.captured_frame = None
            self.state = "live"
            self.status = "Retaking. Point camera at empty station, then capture."
        elif action == "save" and self.captured_frame is not None:
            output_path = save_reference_image(self.captured_frame, self.output_path)
            print(f"Saved reference image to {output_path}")
            print(f"Reference image resolution: {self.captured_frame.shape[1]}x{self.captured_frame.shape[0]}")
            self.running = False
        elif action == "quit":
            self.running = False


def run_reference_capture(output_path: str | Path, camera_index: int | GigECamera = 0, width: int | None = None, height: int | None = None) -> None:
    ReferenceCaptureUI(output_path=output_path, camera_index=camera_index, width=width, height=height).run()


if __name__ == "__main__":
    raise SystemExit(main())
