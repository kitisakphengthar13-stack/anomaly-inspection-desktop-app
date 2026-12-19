from pathlib import Path

from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QSortFilterProxyModel,
    Qt,
    QUrl,
)
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QTableView,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.ui.components import FlatSection

from src.database.database import (
    LOG_MODE_KEY,
    LOG_SOURCE_KEY,
    row_image_name,
)


TABLE_COLUMNS = (
    ("timestamp", "Timestamp"),
    (LOG_MODE_KEY, "Mode"),
    ("final_result", "Result"),
    ("image_name", "Image Name"),
    ("presence_status", "Presence"),
    ("anomaly_score", "Score"),
    ("total_time_ms", "Inspection Time"),
)

DETAIL_FIELDS = (
    ("Mode", LOG_MODE_KEY),
    ("Inspection Job", "inspection_job"),
    ("Job Slug", "inspection_job_slug"),
    ("Timestamp", "timestamp"),
    ("Run ID", "run_id"),
    ("Configuration", "config_path"),
    ("Reference image", "reference_image_path"),
    ("Zones file", "zones_path"),
    ("Configured model", "configured_model_path"),
    ("Camera", "camera_source"),
    ("Image Name", "image_name"),
    ("Image Path", "image_path"),
    ("Final Result", "final_result"),
    ("Presence", "presence_status"),
    ("Foreground", "foreground_ratio"),
    ("Mean pixel difference", "mean_diff"),
    ("Blob area", "largest_blob_area"),
    ("Changed pixels", "changed_pixel_count"),
    ("Zone pixels", "zone_pixel_count"),
    ("Anomaly Ran", "anomaly_ran"),
    ("Backend", "anomaly_backend"),
    ("Anomaly decision", "anomaly_pred_label"),
    ("Score", "anomaly_score"),
    ("Fallback threshold", "fallback_anomaly_threshold"),
    ("Presence check time", "presence_time_ms"),
    ("Anomaly inference time", "anomaly_time_ms"),
    ("Inspection time", "total_time_ms"),
    ("Source", LOG_SOURCE_KEY),
)

IMAGE_FIELDS = (
    ("Input", "image_path"),
    ("Annotated", "annotated_image_path"),
    ("Heatmap", "heatmap_path"),
    ("Presence Mask", "presence_mask_path"),
)


class InspectionLogTableModel(QAbstractTableModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._rows = []

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(TABLE_COLUMNS)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None

        key, _ = TABLE_COLUMNS[index.column()]
        row = self._rows[index.row()]

        value = (
            row_image_name(row)
            if key == "image_name"
            else row.get(key, "")
        )

        if role == Qt.ItemDataRole.DisplayRole:
            return str(value) if value is not None else ""

        if role == Qt.ItemDataRole.ToolTipRole:
            return str(value) if value is not None else ""

        if role == Qt.ItemDataRole.TextAlignmentRole:
            if key == "image_name":
                return (
                    Qt.AlignmentFlag.AlignLeft
                    | Qt.AlignmentFlag.AlignVCenter
                )

            if key in ("anomaly_score", "total_time_ms"):
                return (
                    Qt.AlignmentFlag.AlignRight
                    | Qt.AlignmentFlag.AlignVCenter
                )

            return Qt.AlignmentFlag.AlignCenter

        return None

    def headerData(
        self,
        section,
        orientation,
        role=Qt.ItemDataRole.DisplayRole,
    ):
        if role != Qt.ItemDataRole.DisplayRole:
            return None

        if orientation == Qt.Orientation.Horizontal:
            return TABLE_COLUMNS[section][1]

        return section + 1

    def set_rows(self, rows):
        self.beginResetModel()
        self._rows = list(rows)
        self.endResetModel()

    def row_at(self, index):
        if 0 <= index < len(self._rows):
            return self._rows[index]

        return None


class InspectionLogFilterProxyModel(QSortFilterProxyModel):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.result_filter = "All"
        self.mode_filter = "All Modes"
        self.search_text = ""
        self.errors_only = False

    def set_filters(self, result, mode, search, errors_only):
        self.beginFilterChange()

        self.result_filter = result
        self.mode_filter = mode
        self.search_text = search.strip().casefold()
        self.errors_only = errors_only

        self.endFilterChange(
            QSortFilterProxyModel.Direction.Rows
        )

    def filterAcceptsRow(self, source_row, source_parent):
        row = self.sourceModel().row_at(source_row)

        if row is None:
            return False

        if (
            self.result_filter != "All"
            and row.get("final_result") != self.result_filter
        ):
            return False

        if (
            self.mode_filter != "All Modes"
            and row.get(LOG_MODE_KEY) != self.mode_filter
        ):
            return False

        if self.errors_only:
            if not str(row.get("error_message") or "").strip():
                return False

        if self.search_text:
            text = (
                f"{row_image_name(row)} "
                f"{row.get('image_path', '')}"
            ).casefold()

            if self.search_text not in text:
                return False

        return True


class LogsPage(QWidget):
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

        self._detail_widgets = {}
        self._image_views = {}
        self._image_scenes = {}

        self._build_controls()
        self._build_visualization()
        self._build_details()
        self._build_record_dialog()
        self._build_image_dialog()

        self._update_selected_record()

    def _build_controls(self):
        content = QWidget()
        content.setObjectName("dockPanelContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(16)

        self.controls_panel.setWidget(content)

        # Data source
        source_layout = QVBoxLayout()
        source_group = FlatSection("Data Source", source_layout)

        self.csv_path_edit = QLineEdit()
        self.csv_path_edit.setPlaceholderText("CSV log path")

        self.browse_csv_button = QPushButton("Browse...")
        self.browse_csv_button.clicked.connect(
            self._browse_csv
        )

        csv_layout = QHBoxLayout()
        csv_layout.setContentsMargins(0, 0, 0, 0)
        csv_layout.setSpacing(6)
        csv_layout.addWidget(self.csv_path_edit, 1)
        csv_layout.addWidget(self.browse_csv_button)

        self.load_csv_button = QPushButton("Load Log")
        self.load_csv_button.setProperty(
            "buttonRole", "primary"
        )

        source_layout.addWidget(QLabel("CSV log"))
        source_layout.addLayout(csv_layout)
        source_layout.addWidget(self.load_csv_button)

        self.output_folder_edit = QLineEdit()
        self.output_folder_edit.setPlaceholderText(
            "Inspection job folder"
        )

        self.browse_folder_button = QPushButton("Browse...")
        self.browse_folder_button.clicked.connect(
            self._browse_folder
        )

        folder_layout = QHBoxLayout()
        folder_layout.setContentsMargins(0, 0, 0, 0)
        folder_layout.setSpacing(6)
        folder_layout.addWidget(self.output_folder_edit, 1)
        folder_layout.addWidget(self.browse_folder_button)

        self.load_history_button = QPushButton(
            "Load Job History"
        )
        self.load_history_button.setProperty(
            "buttonRole", "primary"
        )

        source_layout.addWidget(QLabel("Job folder"))
        source_layout.addLayout(folder_layout)
        source_layout.addWidget(self.load_history_button)

        layout.addWidget(source_group)

        # Log discovery
        discovery_layout = QVBoxLayout()
        discovery_group = FlatSection("Log Discovery", discovery_layout)

        self.find_logs_button = QPushButton("Find Logs")

        self.detected_logs_combo = QComboBox()
        self.detected_logs_combo.setEnabled(False)

        self.load_detected_button = QPushButton(
            "Load Selected Log"
        )
        self.load_detected_button.setEnabled(False)

        discovery_layout.addWidget(self.find_logs_button)
        discovery_layout.addWidget(self.detected_logs_combo)
        discovery_layout.addWidget(self.load_detected_button)

        layout.addWidget(discovery_group)

        # Filters
        filters_layout = QFormLayout()
        filters_group = FlatSection("Filters", filters_layout)
        filters_layout.setRowWrapPolicy(
            QFormLayout.RowWrapPolicy.WrapAllRows
        )

        self.result_filter_combo = QComboBox()
        self.result_filter_combo.addItems([
            "All",
            "OK",
            "NG",
            "NO_PART",
            "ERROR",
        ])

        self.mode_filter_combo = QComboBox()
        self.mode_filter_combo.addItems([
            "All Modes",
            "Camera",
            "Image",
            "Folder",
        ])

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText(
            "Search image name or path"
        )

        self.errors_only_checkbox = QCheckBox("Errors only")

        self.result_filter_combo.currentTextChanged.connect(
            self.apply_filters
        )
        self.mode_filter_combo.currentTextChanged.connect(
            self.apply_filters
        )
        self.search_edit.textChanged.connect(
            self.apply_filters
        )
        self.errors_only_checkbox.toggled.connect(
            self.apply_filters
        )

        self.reset_filters_button = QPushButton(
            "Reset Filters"
        )
        self.reset_filters_button.clicked.connect(
            self._reset_filters
        )

        filters_layout.addRow(
            "Result", self.result_filter_combo
        )
        filters_layout.addRow(
            "Mode", self.mode_filter_combo
        )
        filters_layout.addRow("Search", self.search_edit)
        filters_layout.addRow(self.errors_only_checkbox)
        filters_layout.addRow(self.reset_filters_button)

        layout.addWidget(filters_group)

        # Loading status
        loading_layout = QVBoxLayout()
        loading_group = FlatSection("Loading Status", loading_layout)

        self.source_status = QLabel("No logs loaded")
        self.source_status.setWordWrap(True)

        self.cancel_load_button = QPushButton("Cancel")
        self.cancel_load_button.setProperty(
            "buttonRole", "warning"
        )
        self.cancel_load_button.setEnabled(False)

        loading_layout.addWidget(self.source_status)
        loading_layout.addWidget(self.cancel_load_button)

        layout.addWidget(loading_group)
        layout.addStretch()

        # Backend integration pending
        self.load_csv_button.setEnabled(False)
        self.load_history_button.setEnabled(False)
        self.find_logs_button.setEnabled(False)

    def _build_visualization(self):
        layout = QVBoxLayout(self.visualization_panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self.records_model = InspectionLogTableModel(self)

        self.records_proxy_model = (
            InspectionLogFilterProxyModel(self)
        )
        self.records_proxy_model.setSourceModel(
            self.records_model
        )

        self.records_table = QTableView()
        self.records_table.setObjectName("recordsTable")
        self.records_table.setModel(self.records_proxy_model)

        self.records_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.records_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.records_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )

        self.records_table.setAlternatingRowColors(True)
        self.records_table.setShowGrid(False)
        self.records_table.setWordWrap(False)
        self.records_table.verticalHeader().hide()

        header = self.records_table.horizontalHeader()
        header.setSectionResizeMode(
            QHeaderView.ResizeMode.Interactive
        )
        header.setStretchLastSection(True)

        self.records_table.selectionModel().selectionChanged.connect(
            self._update_selected_record
        )

        self.records_table.doubleClicked.connect(
            self._open_record_details
        )

        self.record_count_label = QLabel("0 records")
        self.record_count_label.setObjectName(
            "tableRecordCount"
        )

        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(0, 0, 0, 0)
        toolbar.setSpacing(6)
        toolbar.addWidget(QLabel("Inspection Records"))
        toolbar.addStretch()
        toolbar.addWidget(self.record_count_label)

        self.table_status = QLabel(
            "Load history to review inspection results."
        )
        self.table_status.setWordWrap(True)

        layout.addLayout(toolbar)
        layout.addWidget(self.records_table, 1)
        layout.addWidget(self.table_status)

    def _build_details(self):
        content = QWidget()
        content.setObjectName("dockPanelContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(16)

        self.details_panel.setWidget(content)

        # Result
        result_layout = QVBoxLayout()
        result_group = FlatSection("Selected Record", result_layout)

        self.result_badge = QLabel("No result")
        self.result_badge.setObjectName("resultBadge")
        self.result_badge.setProperty("result", "neutral")
        self.result_badge.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self.image_name_label = QLabel("No record selected")
        self.image_name_label.setWordWrap(True)
        self.image_name_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        result_layout.addWidget(self.result_badge)
        result_layout.addWidget(self.image_name_label)

        layout.addWidget(result_group)

        # Summary
        summary_layout = QFormLayout()
        summary_group = FlatSection("Summary", summary_layout)
        summary_layout.setRowWrapPolicy(
            QFormLayout.RowWrapPolicy.WrapLongRows
        )

        self.summary_labels = {}

        for label, key in (
            ("Inspection Job", "inspection_job"),
            ("Timestamp", "timestamp"),
            ("Mode", LOG_MODE_KEY),
            ("Presence", "presence_status"),
            ("Anomaly Score", "anomaly_score"),
            ("Inspection Time", "total_time_ms"),
        ):
            value = QLabel("Unavailable")
            value.setWordWrap(True)
            value.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )

            self.summary_labels[key] = value
            summary_layout.addRow(label, value)

        layout.addWidget(summary_group)

        # Image preview
        preview_layout = QVBoxLayout()
        preview_group = FlatSection("Image Preview", preview_layout)

        self.preview_scene = QGraphicsScene(self)
        self.preview_view = QGraphicsView(self.preview_scene)
        self.preview_view.setObjectName("imagePreviewWidget")
        self.preview_view.setDragMode(
            QGraphicsView.DragMode.ScrollHandDrag
        )

        self.preview_status = QLabel("No image available")
        self.preview_status.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self.fit_preview_button = QPushButton("Fit Image")
        self.fit_preview_button.clicked.connect(
            self._fit_preview
        )

        self.view_images_button = QPushButton(
            "View Images..."
        )
        self.view_images_button.clicked.connect(
            self._open_record_images
        )

        preview_layout.addWidget(self.preview_view, 1)
        preview_layout.addWidget(self.preview_status)
        preview_layout.addWidget(self.fit_preview_button)
        preview_layout.addWidget(self.view_images_button)

        layout.addWidget(preview_group, 1)

        # Record actions
        actions_layout = QVBoxLayout()
        actions_group = FlatSection("Record Actions", actions_layout)

        self.record_details_button = QPushButton(
            "Record Details..."
        )
        self.record_details_button.clicked.connect(
            self._open_record_details
        )

        self.open_csv_button = QPushButton("Open CSV File")
        self.open_csv_button.clicked.connect(
            self._open_csv_file
        )

        self.open_folder_button = QPushButton(
            "Open Output Folder"
        )
        self.open_folder_button.clicked.connect(
            self._open_output_folder
        )

        actions_layout.addWidget(self.record_details_button)
        actions_layout.addWidget(self.open_csv_button)
        actions_layout.addWidget(self.open_folder_button)

        layout.addWidget(actions_group)

    def _build_record_dialog(self):
        self.record_dialog = QDialog(self.details_panel)
        self.record_dialog.setWindowTitle("Record Details")
        self.record_dialog.resize(640, 720)

        layout = QVBoxLayout(self.record_dialog)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)

        content = QWidget()
        content.setObjectName("dockPanelContent")
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(16)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(6)
        form.setRowWrapPolicy(
            QFormLayout.RowWrapPolicy.WrapLongRows
        )

        for label, key in DETAIL_FIELDS:
            value = QLabel()
            value.setWordWrap(True)
            value.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )

            self._detail_widgets[key] = value
            form.addRow(label, value)

        content_layout.addLayout(form)

        error_layout = QVBoxLayout()
        self.error_group = FlatSection("Error Message", error_layout)

        self.error_text = QPlainTextEdit()
        self.error_text.setReadOnly(True)

        error_layout.addWidget(self.error_text)
        content_layout.addWidget(self.error_group)

        self.error_group.hide()

        scroll.setWidget(content)
        layout.addWidget(scroll, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Close
        )
        buttons.rejected.connect(self.record_dialog.reject)

        layout.addWidget(buttons)

    def _build_image_dialog(self):
        self.image_dialog = QDialog(self.details_panel)
        self.image_dialog.setWindowTitle("Inspection Images")
        self.image_dialog.resize(960, 640)

        layout = QVBoxLayout(self.image_dialog)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self.image_tabs = QTabWidget()

        for title, key in IMAGE_FIELDS:
            scene = QGraphicsScene(self.image_dialog)
            view = QGraphicsView(scene)

            view.setObjectName("imagePreviewWidget")
            view.setDragMode(
                QGraphicsView.DragMode.ScrollHandDrag
            )

            self._image_scenes[key] = scene
            self._image_views[key] = view

            self.image_tabs.addTab(view, title)

        self.image_tabs.currentChanged.connect(
            self._fit_active_image
        )

        fit_button = QPushButton("Fit Image")
        fit_button.clicked.connect(self._fit_active_image)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Close
        )
        buttons.rejected.connect(self.image_dialog.reject)

        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(6)
        actions.addWidget(fit_button)
        actions.addStretch()
        actions.addWidget(buttons)

        layout.addWidget(self.image_tabs, 1)
        layout.addLayout(actions)

    def _browse_csv(self):
        path, _ = QFileDialog.getOpenFileName(
            self.controls_panel,
            "Choose Inspection Log",
            self.csv_path_edit.text(),
            "CSV files (*.csv);;All files (*)",
        )

        if path:
            self.csv_path_edit.setText(path)

    def _browse_folder(self):
        path = QFileDialog.getExistingDirectory(
            self.controls_panel,
            "Choose Inspection Job Folder",
            self.output_folder_edit.text(),
        )

        if path:
            self.output_folder_edit.setText(path)

    def set_records(self, rows):
        self.records_model.set_rows(rows)
        self.apply_filters()

        count = self.records_model.rowCount()

        self.source_status.setText(
            f"Loaded {count} records"
        )

    def apply_filters(self):
        self.records_proxy_model.set_filters(
            self.result_filter_combo.currentText(),
            self.mode_filter_combo.currentText(),
            self.search_edit.text(),
            self.errors_only_checkbox.isChecked(),
        )

        total = self.records_model.rowCount()
        visible = self.records_proxy_model.rowCount()

        self.record_count_label.setText(
            f"{visible} of {total} records"
        )

        if visible:
            self.records_table.selectRow(0)
            self.table_status.setText(
                "Select a record to review its details."
            )
        elif total:
            self.table_status.setText(
                "No records match the current filters."
            )
        else:
            self.table_status.setText(
                "No inspection records available."
            )

        self._update_selected_record()

    def _reset_filters(self):
        self.result_filter_combo.setCurrentIndex(0)
        self.mode_filter_combo.setCurrentIndex(0)
        self.search_edit.clear()
        self.errors_only_checkbox.setChecked(False)

    def _current_record(self):
        selected = (
            self.records_table.selectionModel().selectedRows()
        )

        if not selected:
            return None

        index = self.records_proxy_model.mapToSource(
            selected[0]
        )

        return self.records_model.row_at(index.row())

    def _update_selected_record(self, *_args):
        row = self._current_record()
        has_record = row is not None

        self.record_details_button.setEnabled(has_record)
        self.view_images_button.setEnabled(has_record)

        if row is None:
            row = {}

        result = str(row.get("final_result") or "")

        self.result_badge.setText(result or "No result")
        self.result_badge.setProperty(
            "result", result or "neutral"
        )

        style = self.result_badge.style()
        style.unpolish(self.result_badge)
        style.polish(self.result_badge)

        image_name = (
            row_image_name(row) if has_record else ""
        )

        self.image_name_label.setText(
            image_name or "No record selected"
        )

        for key, label in self.summary_labels.items():
            value = row.get(key)

            label.setText(
                str(value)
                if value is not None and value != ""
                else "Unavailable"
            )

        for key, label in self._detail_widgets.items():
            value = (
                image_name
                if key == "image_name"
                else row.get(key)
            )

            label.setText(
                str(value)
                if value is not None and value != ""
                else "Unavailable"
            )

        error = str(row.get("error_message") or "")

        self.error_text.setPlainText(error)
        self.error_group.setVisible(bool(error.strip()))

        self.preview_scene.clear()
        self.preview_view.resetTransform()

        preview_loaded = False

        for key in ("annotated_image_path", "image_path"):
            path = row.get(key)

            if not path:
                continue

            pixmap = QPixmap(str(path))

            if not pixmap.isNull():
                self.preview_scene.addPixmap(pixmap)
                self.preview_scene.setSceneRect(
                    self.preview_scene.itemsBoundingRect()
                )

                preview_loaded = True
                break

        self.preview_status.setText(
            "Inspection image"
            if preview_loaded
            else "No image available"
        )

        self.fit_preview_button.setEnabled(preview_loaded)

        source = row.get(LOG_SOURCE_KEY)

        self.open_csv_button.setEnabled(
            bool(source)
            and Path(source).suffix.lower() == ".csv"
        )

        self._fit_preview()

        if not has_record:
            self.record_dialog.close()
            self.image_dialog.close()
        elif self.image_dialog.isVisible():
            self._load_record_images(row)
            self._fit_active_image()

    def _open_record_details(self, *_args):
        if self._current_record() is not None:
            self.record_dialog.open()

    def _load_record_images(self, row):
        for _, key in IMAGE_FIELDS:
            scene = self._image_scenes[key]
            view = self._image_views[key]

            scene.clear()
            view.resetTransform()

            path = row.get(key)

            if path:
                pixmap = QPixmap(str(path))

                if not pixmap.isNull():
                    scene.addPixmap(pixmap)
                    scene.setSceneRect(
                        scene.itemsBoundingRect()
                    )
                    continue

            scene.addText("No image available")
            scene.setSceneRect(scene.itemsBoundingRect())

    def _open_record_images(self):
        row = self._current_record()

        if row is None:
            return

        self._load_record_images(row)

        self.image_tabs.setCurrentIndex(0)
        self.image_dialog.show()

        self._fit_active_image()

    def _fit_preview(self):
        rect = self.preview_scene.itemsBoundingRect()

        if not rect.isEmpty():
            self.preview_view.fitInView(
                rect,
                Qt.AspectRatioMode.KeepAspectRatio,
            )

    def _fit_active_image(self, *_args):
        view = self.image_tabs.currentWidget()
        rect = view.scene().itemsBoundingRect()

        if not rect.isEmpty():
            view.fitInView(
                rect,
                Qt.AspectRatioMode.KeepAspectRatio,
            )

    def _open_csv_file(self):
        row = self._current_record()

        if row is None:
            return

        source = row.get(LOG_SOURCE_KEY)

        if source and Path(source).suffix.lower() == ".csv":
            self._open_path(Path(source))

    def _open_output_folder(self):
        path = self.output_folder_edit.text().strip()

        if not path:
            self.table_status.setText(
                "No output folder selected."
            )
            return

        self._open_path(Path(path))

    def _open_path(self, path):
        if not path.exists():
            self.table_status.setText(
                f"Path does not exist: {path}"
            )
            return

        if not QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(path.resolve()))
        ):
            self.table_status.setText(
                f"Could not open path: {path}"
            )