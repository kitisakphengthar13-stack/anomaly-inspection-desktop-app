from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


from src.ui.components import FlatSection


class ProjectSetupPage(QWidget):
    def __init__(self):
        super().__init__()

        self.controls_panel = QScrollArea()
        self.controls_panel.setObjectName("dockPanel")
        self.controls_panel.setWidgetResizable(True)

        self.visualization_panel = QWidget()
        self.visualization_panel.setObjectName("dockPanel")
        self.details_panel = QWidget()
        self.details_panel.setObjectName("dockPanel")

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

        # Configuration
        config_layout = QVBoxLayout()
        config_group = FlatSection("Configuration", config_layout)

        self.open_button = QPushButton("Open...")
        self.save_button = QPushButton("Save")
        self.save_as_button = QPushButton("Save As...")

        config_layout.addWidget(self.open_button)
        config_layout.addWidget(self.save_button)
        config_layout.addWidget(self.save_as_button)

        config_form = QFormLayout()
        config_form.setContentsMargins(0, 0, 0, 0)
        config_form.setSpacing(6)
        config_form.setRowWrapPolicy(
            QFormLayout.RowWrapPolicy.WrapAllRows
        )

        self.job_name_edit = QLineEdit()
        self.config_path_edit = QLineEdit()
        self.config_path_edit.setPlaceholderText("Not saved")
        self.config_path_edit.setReadOnly(True)

        config_form.addRow("Job name", self.job_name_edit)
        config_form.addRow("Config file", self.config_path_edit)

        config_layout.addLayout(config_form)
        layout.addWidget(config_group)

        # Model
        model_layout = QFormLayout()
        model_group = FlatSection("Model", model_layout)
        model_layout.setRowWrapPolicy(
            QFormLayout.RowWrapPolicy.WrapAllRows
        )

        self.model_path_edit = QLineEdit()
        self.model_browse_button = QPushButton("Browse...")

        model_path_layout = QHBoxLayout()
        model_path_layout.setSpacing(6)
        model_path_layout.addWidget(self.model_path_edit, 1)
        model_path_layout.addWidget(self.model_browse_button)

        self.model_browse_button.clicked.connect(
            self._browse_model
        )

        self.device_combo = QComboBox()
        self.device_combo.addItems(["auto", "cuda", "cpu"])

        self.anomaly_threshold_spin = QDoubleSpinBox()
        self.anomaly_threshold_spin.setRange(0.0, 1_000_000_000.0)
        self.anomaly_threshold_spin.setDecimals(3)
        self.anomaly_threshold_spin.setSingleStep(0.05)

        self.model_settings_button = QPushButton("Advanced Model...")
        self.model_settings_button.clicked.connect(
            self._open_model_settings
        )

        model_layout.addRow("Model path", model_path_layout)
        model_layout.addRow("Device", self.device_combo)
        model_layout.addRow(
            "Decision threshold",
            self.anomaly_threshold_spin,
        )
        model_layout.addRow(self.model_settings_button)

        layout.addWidget(model_group)

        # Presence
        presence_layout = QFormLayout()
        presence_group = FlatSection("Presence", presence_layout)
        presence_layout.setRowWrapPolicy(
            QFormLayout.RowWrapPolicy.WrapAllRows
        )

        self.reference_path_edit = QLineEdit()
        self.reference_browse_button = QPushButton("Browse...")

        reference_path_layout = QHBoxLayout()
        reference_path_layout.setSpacing(6)
        reference_path_layout.addWidget(self.reference_path_edit, 1)
        reference_path_layout.addWidget(self.reference_browse_button)

        self.reference_browse_button.clicked.connect(
            self._browse_reference
        )

        self.zones_path_edit = QLineEdit()
        self.zones_browse_button = QPushButton("Browse...")

        zones_path_layout = QHBoxLayout()
        zones_path_layout.setSpacing(6)
        zones_path_layout.addWidget(self.zones_path_edit, 1)
        zones_path_layout.addWidget(self.zones_browse_button)

        self.zones_browse_button.clicked.connect(
            self._browse_zones
        )

        self.presence_settings_button = QPushButton(
            "Presence Settings..."
        )
        self.presence_settings_button.clicked.connect(
            self._open_presence_settings
        )

        presence_layout.addRow(
            "Reference image",
            reference_path_layout,
        )
        presence_layout.addRow(
            "Zones JSON",
            zones_path_layout,
        )
        presence_layout.addRow(self.presence_settings_button)

        layout.addWidget(presence_group)

        # Output
        output_layout = QVBoxLayout()
        output_group = FlatSection("Output", output_layout)

        self.output_settings_button = QPushButton(
            "Output Settings..."
        )
        self.output_settings_button.clicked.connect(
            self._open_output_settings
        )

        output_layout.addWidget(self.output_settings_button)
        layout.addWidget(output_group)

        layout.addStretch()

        self._build_settings_dialogs()

    def _build_visualization(self):
        layout = QVBoxLayout(self.visualization_panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self.reference_scene = QGraphicsScene(
            self.visualization_panel
        )

        self.reference_view = QGraphicsView(
            self.reference_scene
        )
        self.reference_view.setObjectName("imagePreviewWidget")
        self.reference_view.setDragMode(
            QGraphicsView.DragMode.ScrollHandDrag
        )

        self.preview_status = QLabel(
            "No reference image selected"
        )
        self.preview_status.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self.fit_image_button = QPushButton("Fit Image")
        self.fit_image_button.clicked.connect(
            self._fit_reference_image
        )

        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)
        toolbar.addWidget(QLabel("Reference and Zones"))
        toolbar.addStretch()
        toolbar.addWidget(self.fit_image_button)

        layout.addLayout(toolbar)
        layout.addWidget(self.reference_view, 1)
        layout.addWidget(self.preview_status)

    def _build_details(self):
        layout = QVBoxLayout(self.details_panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(16)

        # Readiness
        readiness_layout = QFormLayout()
        readiness_group = FlatSection("Readiness", readiness_layout)
        readiness_layout.setRowWrapPolicy(
            QFormLayout.RowWrapPolicy.WrapLongRows
        )

        self.path_checks = {}

        for key, title in (
            ("config", "Configuration"),
            ("model", "Model"),
            ("reference", "Reference"),
            ("zones", "Zones"),
        ):
            label = QLabel("Not selected")
            label.setWordWrap(True)
            label.setProperty("level", "warning")

            self.path_checks[key] = label
            readiness_layout.addRow(title, label)

        layout.addWidget(readiness_group)

        # Validation
        validation_layout = QVBoxLayout()
        validation_group = FlatSection("Validation", validation_layout)

        self.validation_message = QLabel("Not performed")
        self.validation_message.setWordWrap(True)

        self.validate_button = QPushButton("Validate")

        validation_layout.addWidget(self.validation_message)
        validation_layout.addWidget(self.validate_button)

        layout.addWidget(validation_group)

        # Runtime
        runtime_layout = QVBoxLayout()
        runtime_group = FlatSection("Runtime", runtime_layout)

        self.runtime_status = QLabel("Not prepared")
        self.runtime_status.setWordWrap(True)

        self.prepare_runtime_button = QPushButton(
            "Prepare Runtime"
        )
        self.prepare_runtime_button.setProperty(
            "buttonRole", "primary"
        )

        self.cancel_runtime_button = QPushButton("Cancel")
        self.cancel_runtime_button.setProperty(
            "buttonRole", "warning"
        )
        self.cancel_runtime_button.setEnabled(False)

        runtime_layout.addWidget(self.runtime_status)
        runtime_layout.addWidget(self.prepare_runtime_button)
        runtime_layout.addWidget(self.cancel_runtime_button)

        layout.addWidget(runtime_group)
        layout.addStretch()

    def _build_settings_dialogs(self):
        # Advanced model settings
        self.model_dialog = QDialog(self)
        self.model_dialog.setWindowTitle("Advanced Model Settings")

        model_layout = QFormLayout(self.model_dialog)

        self.model_format_combo = QComboBox()
        self.model_format_combo.addItems([
            "auto",
            "ckpt",
            "torch_export",
            "openvino",
        ])

        self.anomalib_model_edit = QLineEdit()

        model_layout.addRow(
            "Artifact type",
            self.model_format_combo,
        )
        model_layout.addRow(
            "Anomalib model",
            self.anomalib_model_edit,
        )

        model_buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        model_buttons.accepted.connect(self.model_dialog.accept)
        model_buttons.rejected.connect(self.model_dialog.reject)

        model_layout.addRow(model_buttons)

        # Presence settings
        self.presence_dialog = QDialog(self)
        self.presence_dialog.setWindowTitle("Presence Settings")

        presence_layout = QFormLayout(self.presence_dialog)

        self.pixel_diff_spin = QSpinBox()
        self.pixel_diff_spin.setRange(0, 255)

        self.foreground_ratio_spin = QDoubleSpinBox()
        self.foreground_ratio_spin.setRange(0.0, 1.0)
        self.foreground_ratio_spin.setDecimals(3)
        self.foreground_ratio_spin.setSingleStep(0.01)

        self.min_blob_area_spin = QSpinBox()
        self.min_blob_area_spin.setRange(0, 1_000_000_000)

        self.blur_kernel_spin = QSpinBox()
        self.blur_kernel_spin.setRange(0, 9999)

        self.morphology_kernel_spin = QSpinBox()
        self.morphology_kernel_spin.setRange(0, 9999)

        self.use_largest_blob_checkbox = QCheckBox(
            "Use largest blob filter"
        )

        presence_layout.addRow(
            "Pixel difference threshold",
            self.pixel_diff_spin,
        )
        presence_layout.addRow(
            "Minimum foreground ratio",
            self.foreground_ratio_spin,
        )
        presence_layout.addRow(
            "Minimum blob area (px²)",
            self.min_blob_area_spin,
        )
        presence_layout.addRow(
            "Blur kernel size",
            self.blur_kernel_spin,
        )
        presence_layout.addRow(
            "Morphology kernel size",
            self.morphology_kernel_spin,
        )
        presence_layout.addRow(self.use_largest_blob_checkbox)

        presence_buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        presence_buttons.accepted.connect(
            self.presence_dialog.accept
        )
        presence_buttons.rejected.connect(
            self.presence_dialog.reject
        )

        presence_layout.addRow(presence_buttons)

        # Output settings
        self.output_dialog = QDialog(self)
        self.output_dialog.setWindowTitle("Output Settings")

        output_layout = QVBoxLayout(self.output_dialog)

        self.save_annotated_checkbox = QCheckBox(
            "Save annotated image"
        )
        self.save_heatmap_checkbox = QCheckBox(
            "Save heatmap"
        )
        self.save_presence_mask_checkbox = QCheckBox(
            "Save presence mask"
        )
        self.organize_by_result_checkbox = QCheckBox(
            "Organize by result"
        )
        self.show_images_checkbox = QCheckBox(
            "Show images in CLI runs"
        )
        self.save_csv_log_checkbox = QCheckBox(
            "Save CSV inspection log"
        )

        for checkbox in (
            self.save_annotated_checkbox,
            self.save_heatmap_checkbox,
            self.save_presence_mask_checkbox,
            self.organize_by_result_checkbox,
            self.show_images_checkbox,
            self.save_csv_log_checkbox,
        ):
            output_layout.addWidget(checkbox)

        output_buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        output_buttons.accepted.connect(self.output_dialog.accept)
        output_buttons.rejected.connect(self.output_dialog.reject)

        output_layout.addWidget(output_buttons)

    def _open_model_settings(self):
        fields = (
            self.model_format_combo.currentIndex(),
            self.anomalib_model_edit.text(),
        )

        if self.model_dialog.exec() != QDialog.DialogCode.Accepted:
            self.model_format_combo.setCurrentIndex(fields[0])
            self.anomalib_model_edit.setText(fields[1])

    def _open_presence_settings(self):
        fields = (
            self.pixel_diff_spin,
            self.foreground_ratio_spin,
            self.min_blob_area_spin,
            self.blur_kernel_spin,
            self.morphology_kernel_spin,
        )

        values = [field.value() for field in fields]
        use_largest_blob = self.use_largest_blob_checkbox.isChecked()

        if self.presence_dialog.exec() != QDialog.DialogCode.Accepted:
            for field, value in zip(fields, values):
                field.setValue(value)

            self.use_largest_blob_checkbox.setChecked(
                use_largest_blob
            )

    def _open_output_settings(self):
        fields = (
            self.save_annotated_checkbox,
            self.save_heatmap_checkbox,
            self.save_presence_mask_checkbox,
            self.organize_by_result_checkbox,
            self.show_images_checkbox,
            self.save_csv_log_checkbox,
        )

        values = [field.isChecked() for field in fields]

        if self.output_dialog.exec() != QDialog.DialogCode.Accepted:
            for field, value in zip(fields, values):
                field.setChecked(value)

    def _browse_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self.controls_panel,
            "Choose Model",
            "",
            "Model files (*.ckpt *.pt *.xml);;All files (*)",
        )

        if path:
            self.model_path_edit.setText(path)

    def _browse_reference(self):
        path, _ = QFileDialog.getOpenFileName(
            self.controls_panel,
            "Choose Reference Image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;All files (*)",
        )

        if path:
            self.reference_path_edit.setText(path)

    def _browse_zones(self):
        path, _ = QFileDialog.getOpenFileName(
            self.controls_panel,
            "Choose Zones",
            "",
            "JSON files (*.json)",
        )

        if path:
            self.zones_path_edit.setText(path)

    def _fit_reference_image(self):
        rect = self.reference_scene.itemsBoundingRect()

        if not rect.isEmpty():
            self.reference_view.fitInView(
                rect,
                Qt.AspectRatioMode.KeepAspectRatio,
            )