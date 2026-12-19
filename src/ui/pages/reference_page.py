from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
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


class ReferenceCapturePage(QWidget):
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
        self.stop_button.setEnabled(False)

        camera_layout.addWidget(self.camera_settings_button)
        camera_layout.addWidget(self.start_button)
        camera_layout.addWidget(self.stop_button)

        layout.addWidget(camera_group)

        # Capture
        capture_layout = QVBoxLayout()
        capture_group = FlatSection("Capture", capture_layout)

        self.capture_button = QPushButton("Capture")
        self.capture_button.setProperty("buttonRole", "primary")
        self.capture_button.setEnabled(False)

        self.retake_button = QPushButton("Retake")
        self.retake_button.setEnabled(False)

        capture_layout.addWidget(self.capture_button)
        capture_layout.addWidget(self.retake_button)

        layout.addWidget(capture_group)

        # Reference output
        output_layout = QVBoxLayout()
        output_group = FlatSection(
            "Reference Output", output_layout
        )

        self.output_path_edit = QLineEdit()
        self.output_path_edit.setPlaceholderText(
            "Select reference output path"
        )

        self.output_browse_button = QPushButton("Browse...")
        self.output_browse_button.clicked.connect(
            self._browse_output_path
        )

        path_layout = QHBoxLayout()
        path_layout.setContentsMargins(0, 0, 0, 0)
        path_layout.setSpacing(6)
        path_layout.addWidget(self.output_path_edit, 1)
        path_layout.addWidget(self.output_browse_button)

        self.save_button = QPushButton("Save Reference")
        self.save_button.setProperty("buttonRole", "primary")
        self.save_button.setEnabled(False)

        output_layout.addWidget(QLabel("Save path"))
        output_layout.addLayout(path_layout)
        output_layout.addWidget(self.save_button)

        layout.addWidget(output_group)
        layout.addStretch()

    def _build_visualization(self):
        layout = QVBoxLayout(self.visualization_panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self.preview_scene = QGraphicsScene(
            self.visualization_panel
        )

        self.preview_view = QGraphicsView(self.preview_scene)
        self.preview_view.setObjectName("cameraPreview")
        self.preview_view.setDragMode(
            QGraphicsView.DragMode.ScrollHandDrag
        )

        self.preview_title = QLabel("Reference Preview")

        self.fit_image_button = QPushButton("Fit Image")
        self.fit_image_button.clicked.connect(
            self._fit_preview
        )

        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(0, 0, 0, 0)
        toolbar.setSpacing(6)
        toolbar.addWidget(self.preview_title)
        toolbar.addStretch()
        toolbar.addWidget(self.fit_image_button)

        self.preview_status = QLabel("Camera is not running")
        self.preview_status.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        layout.addLayout(toolbar)
        layout.addWidget(self.preview_view, 1)
        layout.addWidget(self.preview_status)

    def _build_details(self):
        layout = QVBoxLayout(self.details_panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(16)

        # Camera status
        camera_layout = QFormLayout()
        camera_group = FlatSection(
            "Camera Status", camera_layout
        )

        camera_layout.setRowWrapPolicy(
            QFormLayout.RowWrapPolicy.WrapLongRows
        )

        self.camera_status = QLabel("Stopped")
        self.camera_status.setProperty("level", "info")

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

        # Image information
        image_layout = QFormLayout()
        image_group = FlatSection(
            "Image Information", image_layout
        )

        image_layout.setRowWrapPolicy(
            QFormLayout.RowWrapPolicy.WrapLongRows
        )

        self.image_width = QLabel("Unavailable")
        self.image_height = QLabel("Unavailable")
        self.image_channels = QLabel("Unavailable")

        image_layout.addRow("Width", self.image_width)
        image_layout.addRow("Height", self.image_height)
        image_layout.addRow("Channels", self.image_channels)

        layout.addWidget(image_group)

        # Capture status
        capture_layout = QVBoxLayout()
        capture_group = FlatSection(
            "Capture Status", capture_layout
        )

        self.capture_status = QLabel("Idle")
        self.capture_status.setProperty("level", "info")

        self.capture_message = QLabel(
            "Start camera to preview the empty station."
        )
        self.capture_message.setWordWrap(True)

        capture_layout.addWidget(self.capture_status)
        capture_layout.addWidget(self.capture_message)

        layout.addWidget(capture_group)

        # Reference information
        reference_layout = QFormLayout()
        reference_group = FlatSection(
            "Reference Information", reference_layout
        )

        reference_layout.setRowWrapPolicy(
            QFormLayout.RowWrapPolicy.WrapLongRows
        )

        self.reference_status = QLabel("Not saved")
        self.reference_status.setProperty("level", "warning")

        self.saved_reference_path = QLabel("Unavailable")
        self.saved_reference_path.setWordWrap(True)
        self.saved_reference_path.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        reference_layout.addRow(
            "Status",
            self.reference_status,
        )
        reference_layout.addRow(
            "Saved path",
            self.saved_reference_path,
        )

        layout.addWidget(reference_group)
        layout.addStretch()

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

    def _browse_output_path(self):
        path, _ = QFileDialog.getSaveFileName(
            self.controls_panel,
            "Save Reference Image",
            self.output_path_edit.text(),
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)",
        )

        if path:
            self.output_path_edit.setText(path)

    def _fit_preview(self):
        rect = self.preview_scene.itemsBoundingRect()

        if not rect.isEmpty():
            self.preview_view.fitInView(
                rect,
                Qt.AspectRatioMode.KeepAspectRatio,
            )