from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)


from src.ui.components import FlatSection


class InspectionImageView(QGraphicsView):
    def __init__(self, message="No image available"):
        super().__init__()

        self.setObjectName("imagePreviewWidget")

        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self.setDragMode(
            QGraphicsView.DragMode.ScrollHandDrag
        )
        self.setTransformationAnchor(
            QGraphicsView.ViewportAnchor.AnchorUnderMouse
        )
        self.setResizeAnchor(
            QGraphicsView.ViewportAnchor.AnchorViewCenter
        )

        self._image_item = None
        self._message_item = None
        self._fit_mode = True

        self.clear_image(message)

    def set_image_path(self, path):
        if not path:
            self.clear_image("No image available")
            return False

        pixmap = QPixmap(str(path))

        if pixmap.isNull():
            self.clear_image(f"Could not read image:\n{path}")
            return False

        self.set_pixmap(pixmap)
        return True

    def set_pixmap(self, pixmap):
        if pixmap.isNull():
            self.clear_image("No image available")
            return

        if self._image_item is None:
            self._scene.clear()
            self._message_item = None
            self._image_item = self._scene.addPixmap(pixmap)

            self._fit_mode = True
            self.setSceneRect(self._image_item.boundingRect())
            self.fit_image()
            return

        previous_rect = self._image_item.boundingRect()

        self._image_item.setPixmap(pixmap)

        current_rect = self._image_item.boundingRect()

        if current_rect != previous_rect:
            self.setSceneRect(current_rect)

            if self._fit_mode:
                self.fit_image()

    def clear_image(self, message="No image available"):
        self._scene.clear()

        self._image_item = None
        self._message_item = self._scene.addText(message)

        self.resetTransform()
        self.setSceneRect(
            self._message_item.boundingRect()
        )
        self.centerOn(self._message_item)

        self._fit_mode = True

    def fit_image(self):
        if self._image_item is None:
            return

        self.resetTransform()
        self.fitInView(
            self._image_item.boundingRect(),
            Qt.AspectRatioMode.KeepAspectRatio,
        )

        self._fit_mode = True

    def wheelEvent(self, event):
        delta = event.angleDelta().y()

        if self._image_item is None or not delta:
            super().wheelEvent(event)
            return

        factor = 1.15 ** (delta / 120)

        self.scale(factor, factor)
        self._fit_mode = False

        event.accept()

    def resizeEvent(self, event):
        super().resizeEvent(event)

        if self._fit_mode and self._image_item is not None:
            self.fit_image()

    def showEvent(self, event):
        super().showEvent(event)

        if self._fit_mode and self._image_item is not None:
            self.fit_image()


class InspectionResultPanel(QWidget):
    def __init__(self):
        super().__init__()

        self.setObjectName("dockPanelContent")
        self.metric_labels = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(16)

        # Final result
        result_layout = QVBoxLayout()
        result_group = FlatSection("Inspection Result", result_layout)

        self.result_badge = QFrame()
        self.result_badge.setObjectName("resultBadge")
        self.result_badge.setProperty("result", "neutral")

        badge_layout = QVBoxLayout(self.result_badge)
        badge_layout.setContentsMargins(6, 6, 6, 6)

        self.result_text = QLabel("Pending")
        self.result_text.setObjectName("resultBadgeText")
        self.result_text.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        badge_layout.addWidget(self.result_text)
        result_layout.addWidget(self.result_badge)

        layout.addWidget(result_group)

        # Anomaly metrics
        anomaly_layout = QFormLayout()
        anomaly_group = FlatSection("Anomaly", anomaly_layout)

        self._add_metrics(
            anomaly_layout,
            (
                ("Anomaly score", "anomaly_score"),
                (
                    "Fallback threshold",
                    "fallback_anomaly_threshold",
                ),
                ("Anomaly decision", "anomaly_pred_label"),
                ("Backend", "anomaly_backend"),
                ("Anomaly ran", "anomaly_ran"),
            ),
        )

        layout.addWidget(anomaly_group)

        # Presence metrics
        presence_layout = QFormLayout()
        presence_group = FlatSection("Presence", presence_layout)

        self._add_metrics(
            presence_layout,
            (
                ("Status", "presence_status"),
                ("Foreground ratio", "foreground_ratio"),
                ("Mean pixel difference", "mean_diff"),
                ("Largest blob area", "largest_blob_area"),
                ("Changed pixels", "changed_pixel_count"),
                ("Zone pixels", "zone_pixel_count"),
            ),
        )

        layout.addWidget(presence_group)

        # Processing time
        timing_layout = QFormLayout()
        timing_group = FlatSection("Processing Time", timing_layout)

        self._add_metrics(
            timing_layout,
            (
                ("Presence time (ms)", "presence_time_ms"),
                ("Anomaly time (ms)", "anomaly_time_ms"),
                ("Total time (ms)", "total_time_ms"),
            ),
        )

        layout.addWidget(timing_group)

        # Error details
        error_layout = QVBoxLayout()
        self.error_group = FlatSection("Error Details", error_layout)

        self.error_text = QPlainTextEdit()
        self.error_text.setReadOnly(True)

        error_layout.addWidget(self.error_text)

        self.error_group.hide()
        layout.addWidget(self.error_group)

        layout.addStretch()

    def _add_metrics(self, layout, fields):
        layout.setRowWrapPolicy(
            QFormLayout.RowWrapPolicy.WrapLongRows
        )

        for title, key in fields:
            value = QLabel("Unavailable")
            value.setObjectName("metricValue")
            value.setWordWrap(True)
            value.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )

            self.metric_labels[key] = value

            layout.addRow(title, value)

    def set_result(self, result, metrics, error_message=""):
        self.result_text.setText(result or "Pending")

        self.result_badge.setProperty(
            "result",
            result or "neutral",
        )

        for widget in (self.result_badge, self.result_text):
            style = widget.style()
            style.unpolish(widget)
            style.polish(widget)
            widget.update()

        for key, label in self.metric_labels.items():
            value = metrics.get(key)

            label.setText(
                str(value)
                if value is not None and value != ""
                else "Unavailable"
            )

        self.error_text.setPlainText(error_message)
        self.error_group.setVisible(bool(error_message))

    def clear_result(self):
        self.set_result("", {})


class InspectImagePage(QWidget):
    def __init__(self):
        super().__init__()

        self.controls_panel = QScrollArea()
        self.controls_panel.setObjectName("dockPanel")
        self.controls_panel.setWidgetResizable(True)

        self.visualization_panel = QWidget()
        self.visualization_panel.setObjectName("dockPanel")

        self.details_panel = QScrollArea()
        self.details_panel.setObjectName("dockPanel")
        self.details_panel.setWidgetResizable(True)

        self._build_controls()
        self._build_visualization()
        self._build_details()

    def _build_controls(self):
        content = QWidget()
        content.setObjectName("dockPanelContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(16)

        self.controls_panel.setWidget(content)

        # Input image
        input_layout = QVBoxLayout()
        input_group = FlatSection("Input Image", input_layout)

        self.image_path_edit = QLineEdit()
        self.image_path_edit.setPlaceholderText(
            "Select inspection image"
        )
        self.image_path_edit.editingFinished.connect(
            self._load_original_image
        )

        self.browse_image_button = QPushButton("Browse...")
        self.browse_image_button.clicked.connect(
            self._browse_image
        )

        image_path_layout = QHBoxLayout()
        image_path_layout.setContentsMargins(0, 0, 0, 0)
        image_path_layout.setSpacing(6)
        image_path_layout.addWidget(self.image_path_edit, 1)
        image_path_layout.addWidget(self.browse_image_button)

        input_layout.addWidget(QLabel("Image path"))
        input_layout.addLayout(image_path_layout)

        layout.addWidget(input_group)

        # Inspection
        inspection_layout = QVBoxLayout()
        inspection_group = FlatSection("Inspection", inspection_layout)

        self.run_button = QPushButton("Inspect")
        self.run_button.setProperty("buttonRole", "primary")
        self.run_button.setEnabled(False)

        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setProperty("buttonRole", "warning")
        self.cancel_button.setEnabled(False)

        inspection_layout.addWidget(self.run_button)
        inspection_layout.addWidget(self.cancel_button)

        layout.addWidget(inspection_group)

        # Configuration
        config_layout = QVBoxLayout()
        config_group = FlatSection("Configuration", config_layout)

        self.config_path_edit = QLineEdit()
        self.config_path_edit.setReadOnly(True)
        self.config_path_edit.setPlaceholderText(
            "No saved configuration"
        )

        config_layout.addWidget(QLabel("Saved configuration"))
        config_layout.addWidget(self.config_path_edit)

        layout.addWidget(config_group)

        # Output
        output_layout = QVBoxLayout()
        output_group = FlatSection("Output", output_layout)

        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.setPlaceholderText(
            "Select output folder"
        )

        self.browse_output_button = QPushButton("Browse...")
        self.browse_output_button.clicked.connect(
            self._browse_output_folder
        )

        output_path_layout = QHBoxLayout()
        output_path_layout.setContentsMargins(0, 0, 0, 0)
        output_path_layout.setSpacing(6)
        output_path_layout.addWidget(self.output_dir_edit, 1)
        output_path_layout.addWidget(self.browse_output_button)

        self.open_output_button = QPushButton(
            "Open Output Folder"
        )
        self.open_output_button.clicked.connect(
            self._open_output_folder
        )

        output_layout.addWidget(QLabel("Output folder"))
        output_layout.addLayout(output_path_layout)
        output_layout.addWidget(self.open_output_button)

        layout.addWidget(output_group)

        # Runtime
        runtime_layout = QFormLayout()
        runtime_group = FlatSection("Runtime", runtime_layout)

        self.runtime_status = QLabel("Unavailable")
        self.runtime_status.setWordWrap(True)

        runtime_layout.addRow("Status", self.runtime_status)

        layout.addWidget(runtime_group)
        layout.addStretch()

    def _build_visualization(self):
        layout = QVBoxLayout(self.visualization_panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self.tabs = QTabWidget()

        self.original_preview = InspectionImageView(
            "Select an input image"
        )
        self.annotated_preview = InspectionImageView(
            "No annotated image generated"
        )
        self.heatmap_preview = InspectionImageView(
            "No heatmap generated"
        )
        self.mask_preview = InspectionImageView(
            "No presence mask generated"
        )

        self.tabs.addTab(self.original_preview, "Original")
        self.tabs.addTab(self.annotated_preview, "Annotated")
        self.tabs.addTab(self.heatmap_preview, "Heatmap")
        self.tabs.addTab(self.mask_preview, "Presence Mask")

        self.fit_image_button = QPushButton("Fit Image")
        self.fit_image_button.clicked.connect(
            self._fit_active_image
        )

        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(0, 0, 0, 0)
        toolbar.setSpacing(6)
        toolbar.addWidget(QLabel("Inspection Images"))
        toolbar.addStretch()
        toolbar.addWidget(self.fit_image_button)

        self.operation_status = QLabel(
            "Choose an image to begin."
        )
        self.operation_status.setWordWrap(True)

        layout.addLayout(toolbar)
        layout.addWidget(self.tabs, 1)
        layout.addWidget(self.operation_status)

    def _build_details(self):
        self.summary_panel = InspectionResultPanel()
        self.details_panel.setWidget(self.summary_panel)

    def _browse_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self.controls_panel,
            "Choose Inspection Image",
            self.image_path_edit.text(),
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;"
            "All files (*)",
        )

        if path:
            self.image_path_edit.setText(path)
            self._load_original_image()

    def _load_original_image(self):
        path = self.image_path_edit.text().strip()

        self.clear_results()
        self.tabs.setCurrentIndex(0)

        if not path:
            self.original_preview.clear_image(
                "Select an input image"
            )
            self.operation_status.setText(
                "No input image selected."
            )
            return

        loaded = self.original_preview.set_image_path(path)

        self.operation_status.setText(
            "Input image loaded."
            if loaded
            else f"Could not read input image: {path}"
        )

    def _browse_output_folder(self):
        path = QFileDialog.getExistingDirectory(
            self.controls_panel,
            "Choose Output Folder",
            self.output_dir_edit.text(),
        )

        if path:
            self.output_dir_edit.setText(path)

    def _open_output_folder(self):
        text = self.output_dir_edit.text().strip()

        if not text:
            self.operation_status.setText(
                "No output folder selected."
            )
            return

        path = Path(text)

        if not path.is_dir():
            self.operation_status.setText(
                f"Output folder does not exist: {path}"
            )
            return

        if not QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(path.resolve()))
        ):
            self.operation_status.setText(
                f"Could not open output folder: {path}"
            )

    def _fit_active_image(self):
        self.tabs.currentWidget().fit_image()

    def set_result_images(
        self,
        annotated_path=None,
        heatmap_path=None,
        presence_mask_path=None,
    ):
        self.annotated_preview.set_image_path(annotated_path)
        self.heatmap_preview.set_image_path(heatmap_path)
        self.mask_preview.set_image_path(presence_mask_path)

    def clear_results(self):
        self.annotated_preview.clear_image(
            "No annotated image generated"
        )
        self.heatmap_preview.clear_image(
            "No heatmap generated"
        )
        self.mask_preview.clear_image(
            "No presence mask generated"
        )

        self.summary_panel.clear_result()


class InspectCameraPage(QWidget):
    def __init__(self):
        super().__init__()

        self.controls_panel = QScrollArea()
        self.controls_panel.setObjectName("dockPanel")
        self.controls_panel.setWidgetResizable(True)

        self.visualization_panel = QWidget()
        self.visualization_panel.setObjectName("dockPanel")

        self.details_panel = QScrollArea()
        self.details_panel.setObjectName("dockPanel")
        self.details_panel.setWidgetResizable(True)

        self._latest_frame = None
        self._captured_frame = None

        self._build_controls()
        self._build_visualization()
        self._build_details()
        self._build_camera_settings()

    def _build_controls(self):
        content = QWidget()
        content.setObjectName("dockPanelContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(16)

        self.controls_panel.setWidget(content)

        # Camera
        camera_layout = QVBoxLayout()
        camera_group = FlatSection("Camera", camera_layout)

        self.camera_settings_button = QPushButton(
            "Camera Settings..."
        )
        self.camera_settings_button.clicked.connect(
            self._open_camera_settings
        )

        self.start_button = QPushButton("Start")
        self.start_button.setProperty("buttonRole", "primary")

        self.stop_button = QPushButton("Stop")
        self.stop_button.setProperty("buttonRole", "critical")

        camera_layout.addWidget(self.camera_settings_button)
        camera_layout.addWidget(self.start_button)
        camera_layout.addWidget(self.stop_button)

        layout.addWidget(camera_group)

        # Capture
        capture_layout = QVBoxLayout()
        capture_group = FlatSection("Capture", capture_layout)

        self.capture_button = QPushButton("Capture")
        self.capture_button.setProperty("buttonRole", "primary")
        self.capture_button.clicked.connect(self.capture_frame)

        self.retake_button = QPushButton("Retake")
        self.retake_button.clicked.connect(self.retake)

        capture_layout.addWidget(self.capture_button)
        capture_layout.addWidget(self.retake_button)

        layout.addWidget(capture_group)

        # Inspection
        inspection_layout = QVBoxLayout()
        inspection_group = FlatSection("Inspection", inspection_layout)

        self.inspect_button = QPushButton("Inspect")
        self.inspect_button.setProperty("buttonRole", "primary")

        self.cancel_inspection_button = QPushButton("Cancel")
        self.cancel_inspection_button.setProperty(
            "buttonRole", "warning"
        )

        inspection_layout.addWidget(self.inspect_button)
        inspection_layout.addWidget(
            self.cancel_inspection_button
        )

        layout.addWidget(inspection_group)

        # Configuration
        config_layout = QVBoxLayout()
        config_group = FlatSection("Configuration", config_layout)

        self.config_path_edit = QLineEdit()
        self.config_path_edit.setReadOnly(True)
        self.config_path_edit.setPlaceholderText(
            "No saved configuration"
        )

        config_layout.addWidget(QLabel("Saved configuration"))
        config_layout.addWidget(self.config_path_edit)

        layout.addWidget(config_group)

        # Output
        output_layout = QVBoxLayout()
        output_group = FlatSection("Output", output_layout)

        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.setPlaceholderText(
            "Select output folder"
        )

        self.browse_output_button = QPushButton("Browse...")
        self.browse_output_button.clicked.connect(
            self._browse_output_folder
        )

        output_path_layout = QHBoxLayout()
        output_path_layout.setContentsMargins(0, 0, 0, 0)
        output_path_layout.setSpacing(6)
        output_path_layout.addWidget(self.output_dir_edit, 1)
        output_path_layout.addWidget(self.browse_output_button)

        self.open_output_button = QPushButton(
            "Open Output Folder"
        )
        self.open_output_button.clicked.connect(
            self._open_output_folder
        )

        output_layout.addWidget(QLabel("Output folder"))
        output_layout.addLayout(output_path_layout)
        output_layout.addWidget(self.open_output_button)

        layout.addWidget(output_group)

        # Runtime
        runtime_layout = QFormLayout()
        runtime_group = FlatSection("Runtime", runtime_layout)

        self.runtime_status = QLabel("Unavailable")
        self.runtime_status.setWordWrap(True)

        runtime_layout.addRow("Status", self.runtime_status)

        layout.addWidget(runtime_group)
        layout.addStretch()

        # Backend integration pending
        for button in (
            self.start_button,
            self.stop_button,
            self.capture_button,
            self.retake_button,
            self.inspect_button,
            self.cancel_inspection_button,
        ):
            button.setEnabled(False)

    def _build_visualization(self):
        layout = QVBoxLayout(self.visualization_panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self.tabs = QTabWidget()

        self.live_preview = InspectionImageView(
            "Camera is not running"
        )
        self.live_preview.setObjectName("cameraPreview")

        self.annotated_preview = InspectionImageView(
            "No annotated image generated"
        )
        self.heatmap_preview = InspectionImageView(
            "No heatmap generated"
        )
        self.mask_preview = InspectionImageView(
            "No presence mask generated"
        )

        self.tabs.addTab(self.live_preview, "Live Preview")
        self.tabs.addTab(self.annotated_preview, "Annotated")
        self.tabs.addTab(self.heatmap_preview, "Heatmap")
        self.tabs.addTab(self.mask_preview, "Presence Mask")

        self.fit_image_button = QPushButton("Fit Image")
        self.fit_image_button.clicked.connect(
            self._fit_active_image
        )

        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(0, 0, 0, 0)
        toolbar.setSpacing(6)
        toolbar.addWidget(QLabel("Camera Inspection"))
        toolbar.addStretch()
        toolbar.addWidget(self.fit_image_button)

        self.operation_status = QLabel(
            "Start camera to begin preview."
        )
        self.operation_status.setWordWrap(True)

        layout.addLayout(toolbar)
        layout.addWidget(self.tabs, 1)
        layout.addWidget(self.operation_status)

    def _build_details(self):
        content = QWidget()
        content.setObjectName("dockPanelContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(16)

        self.details_panel.setWidget(content)

        # Camera status
        camera_layout = QFormLayout()
        camera_group = FlatSection("Camera Status", camera_layout)
        camera_layout.setRowWrapPolicy(
            QFormLayout.RowWrapPolicy.WrapLongRows
        )

        self.camera_status = QLabel("Stopped")
        self.camera_source = QLabel("Not selected")
        self.requested_resolution = QLabel("Not specified")
        self.actual_resolution = QLabel("Unavailable")

        camera_layout.addRow("Status", self.camera_status)
        camera_layout.addRow("Source", self.camera_source)
        camera_layout.addRow(
            "Requested resolution",
            self.requested_resolution,
        )
        camera_layout.addRow(
            "Actual resolution",
            self.actual_resolution,
        )

        layout.addWidget(camera_group)

        # Capture status
        capture_layout = QFormLayout()
        capture_group = FlatSection("Capture Status", capture_layout)
        capture_layout.setRowWrapPolicy(
            QFormLayout.RowWrapPolicy.WrapLongRows
        )

        self.capture_status = QLabel("Idle")
        self.captured_resolution = QLabel("Unavailable")

        capture_layout.addRow("Status", self.capture_status)
        capture_layout.addRow(
            "Resolution",
            self.captured_resolution,
        )

        layout.addWidget(capture_group)

        # Inspection result
        self.summary_panel = InspectionResultPanel()
        self.summary_panel.layout().setContentsMargins(
            0, 0, 0, 0
        )

        layout.addWidget(self.summary_panel, 1)

    def _build_camera_settings(self):
        self.camera_settings_dialog = QDialog(
            self.controls_panel
        )
        self.camera_settings_dialog.setWindowTitle(
            "Camera Settings"
        )

        layout = QFormLayout(self.camera_settings_dialog)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(6)

        self.camera_index_spin = QSpinBox()
        self.camera_index_spin.setRange(0, 2_147_483_647)

        self.width_spin = QSpinBox()
        self.width_spin.setRange(0, 2_147_483_647)
        self.width_spin.setSpecialValueText("Unspecified")

        self.height_spin = QSpinBox()
        self.height_spin.setRange(0, 2_147_483_647)
        self.height_spin.setSpecialValueText("Unspecified")

        layout.addRow("Camera index", self.camera_index_spin)
        layout.addRow("Width", self.width_spin)
        layout.addRow("Height", self.height_spin)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )

        buttons.accepted.connect(
            self.camera_settings_dialog.accept
        )
        buttons.rejected.connect(
            self.camera_settings_dialog.reject
        )

        layout.addRow(buttons)

    def _open_camera_settings(self):
        fields = (
            self.camera_index_spin,
            self.width_spin,
            self.height_spin,
        )

        values = [field.value() for field in fields]

        if (
            self.camera_settings_dialog.exec()
            != QDialog.DialogCode.Accepted
        ):
            for field, value in zip(fields, values):
                field.setValue(value)

            return

        self.camera_source.setText(
            str(self.camera_index_spin.value())
        )

        width = self.width_spin.value()
        height = self.height_spin.value()

        self.requested_resolution.setText(
            f"{width or 'Unspecified'} × "
            f"{height or 'Unspecified'}"
        )

    def _browse_output_folder(self):
        path = QFileDialog.getExistingDirectory(
            self.controls_panel,
            "Choose Output Folder",
            self.output_dir_edit.text(),
        )

        if path:
            self.output_dir_edit.setText(path)

    def _open_output_folder(self):
        text = self.output_dir_edit.text().strip()

        if not text:
            self.operation_status.setText(
                "No output folder selected."
            )
            return

        path = Path(text)

        if not path.is_dir():
            self.operation_status.setText(
                f"Output folder does not exist: {path}"
            )
            return

        if not QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(path.resolve()))
        ):
            self.operation_status.setText(
                f"Could not open output folder: {path}"
            )

    def _fit_active_image(self):
        self.tabs.currentWidget().fit_image()

    def update_live_frame(self, pixmap):
        if pixmap.isNull():
            return

        self._latest_frame = pixmap

        self.actual_resolution.setText(
            f"{pixmap.width()} × {pixmap.height()}"
        )

        if self._captured_frame is None:
            self.live_preview.set_pixmap(pixmap)
            self.capture_button.setEnabled(True)

    def capture_frame(self):
        if self._latest_frame is None:
            self.operation_status.setText(
                "No camera frame available."
            )
            return

        self._captured_frame = self._latest_frame.copy()

        self.clear_results()

        self.live_preview.set_pixmap(self._captured_frame)
        self.tabs.setTabText(0, "Captured")
        self.tabs.setCurrentIndex(0)

        self.capture_status.setText("Captured")
        self.captured_resolution.setText(
            f"{self._captured_frame.width()} × "
            f"{self._captured_frame.height()}"
        )

        self.capture_button.setEnabled(False)
        self.retake_button.setEnabled(True)

        self.operation_status.setText("Frame captured.")

    def retake(self):
        self._captured_frame = None

        self.clear_results()

        self.capture_status.setText("Idle")
        self.captured_resolution.setText("Unavailable")

        self.tabs.setTabText(0, "Live Preview")
        self.tabs.setCurrentIndex(0)

        self.retake_button.setEnabled(False)

        if self._latest_frame is not None:
            self.live_preview.set_pixmap(self._latest_frame)
            self.capture_button.setEnabled(True)

            self.operation_status.setText(
                "Live preview resumed."
            )
        else:
            self.live_preview.clear_image(
                "Waiting for camera frame"
            )
            self.capture_button.setEnabled(False)

            self.operation_status.setText(
                "Waiting for camera frame."
            )

    def set_result_images(
        self,
        annotated_path=None,
        heatmap_path=None,
        presence_mask_path=None,
    ):
        self.annotated_preview.set_image_path(annotated_path)
        self.heatmap_preview.set_image_path(heatmap_path)
        self.mask_preview.set_image_path(presence_mask_path)

    def clear_results(self):
        self.annotated_preview.clear_image(
            "No annotated image generated"
        )
        self.heatmap_preview.clear_image(
            "No heatmap generated"
        )
        self.mask_preview.clear_image(
            "No presence mask generated"
        )

        self.summary_panel.clear_result()