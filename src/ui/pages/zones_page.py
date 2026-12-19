from pathlib import Path

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QFormLayout,
    QGraphicsScene,
    QGraphicsView,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


from src.ui.components import FlatSection


class ZoneGraphicsView(QGraphicsView):
    image_clicked = Signal(int, int)

    def __init__(self, scene):
        super().__init__(scene)

        self.setObjectName("zoneCanvas")
        self.setTransformationAnchor(
            QGraphicsView.ViewportAnchor.AnchorUnderMouse
        )
        self.setResizeAnchor(
            QGraphicsView.ViewportAnchor.AnchorViewCenter
        )

        self.image_width = 0
        self.image_height = 0
        self._pan_position = None
        self._fitted = True

        self.setToolTip(
            "Left click: Draw\n"
            "Mouse wheel: Zoom\n"
            "Middle drag: Pan"
        )

    def set_image_size(self, width, height):
        self.image_width = width
        self.image_height = height

        self.setSceneRect(0, 0, width, height)
        self.fit_image()

    def fit_image(self):
        if self.image_width and self.image_height:
            self.resetTransform()
            self.fitInView(
                self.sceneRect(),
                Qt.AspectRatioMode.KeepAspectRatio,
            )
            self._fitted = True

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan_position = event.position().toPoint()
            self.viewport().setCursor(
                Qt.CursorShape.ClosedHandCursor
            )
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton:
            position = self.mapToScene(
                event.position().toPoint()
            )

            x = int(round(position.x()))
            y = int(round(position.y()))

            if (
                0 <= x < self.image_width
                and 0 <= y < self.image_height
            ):
                self.image_clicked.emit(x, y)
                event.accept()
                return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._pan_position is not None:
            position = event.position().toPoint()
            delta = position - self._pan_position

            self._pan_position = position

            horizontal = self.horizontalScrollBar()
            vertical = self.verticalScrollBar()

            horizontal.setValue(
                horizontal.value() - delta.x()
            )
            vertical.setValue(
                vertical.value() - delta.y()
            )

            event.accept()
            return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan_position = None
            self.viewport().unsetCursor()

            event.accept()
            return

        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        delta = event.angleDelta().y()

        if not self.image_width or not delta:
            super().wheelEvent(event)
            return

        factor = 1.15 ** (delta / 120)

        self.scale(factor, factor)
        self._fitted = False

        event.accept()

    def resizeEvent(self, event):
        super().resizeEvent(event)

        if self._fitted:
            self.fit_image()


class ZoneEditorPage(QWidget):
    def __init__(self):
        super().__init__()

        self.controls_panel = QScrollArea()
        self.controls_panel.setObjectName("dockPanel")
        self.controls_panel.setWidgetResizable(True)

        self.visualization_panel = QWidget()
        self.visualization_panel.setObjectName("dockPanel")
        self.details_panel = QWidget()
        self.details_panel.setObjectName("dockPanel")

        self._image_width = 0
        self._image_height = 0

        self._finalized_polygons = []
        self._current_points = []
        self._overlay_items = []

        self._build_controls()
        self._build_visualization()
        self._build_details()

        self._refresh_drawing()

    def _build_controls(self):
        content = QWidget()
        content.setObjectName("dockPanelContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(16)

        self.controls_panel.setWidget(content)

        # Reference
        reference_layout = QVBoxLayout()
        reference_group = FlatSection("Reference", reference_layout)

        self.reference_path_edit = QLineEdit()
        self.reference_path_edit.setPlaceholderText(
            "Select reference image"
        )

        reference_browse = QPushButton("Browse...")
        reference_browse.clicked.connect(
            self._browse_reference
        )

        reference_path_layout = QHBoxLayout()
        reference_path_layout.setContentsMargins(0, 0, 0, 0)
        reference_path_layout.setSpacing(6)
        reference_path_layout.addWidget(
            self.reference_path_edit, 1
        )
        reference_path_layout.addWidget(reference_browse)

        self.load_button = QPushButton("Load Reference")
        self.load_button.setProperty("buttonRole", "primary")
        self.load_button.clicked.connect(
            self.load_reference_image
        )

        reference_layout.addWidget(QLabel("Reference image"))
        reference_layout.addLayout(reference_path_layout)
        reference_layout.addWidget(self.load_button)

        layout.addWidget(reference_group)

        # Polygon
        polygon_layout = QVBoxLayout()
        polygon_group = FlatSection("Polygon", polygon_layout)

        self.new_polygon_button = QPushButton("New Polygon")
        self.new_polygon_button.clicked.connect(
            self.new_polygon
        )

        self.undo_button = QPushButton("Undo Point")
        self.undo_button.clicked.connect(self.undo_point)

        self.finish_button = QPushButton("Finish Polygon")
        self.finish_button.setProperty(
            "buttonRole", "primary"
        )
        self.finish_button.clicked.connect(
            self.finish_polygon
        )

        polygon_layout.addWidget(self.new_polygon_button)
        polygon_layout.addWidget(self.undo_button)
        polygon_layout.addWidget(self.finish_button)

        layout.addWidget(polygon_group)

        # Editing
        editing_layout = QVBoxLayout()
        editing_group = FlatSection("Editing", editing_layout)

        self.clear_current_button = QPushButton(
            "Clear Current"
        )
        self.clear_current_button.setProperty(
            "buttonRole", "warning"
        )
        self.clear_current_button.clicked.connect(
            self.clear_current
        )

        self.clear_all_button = QPushButton(
            "Clear All Zones..."
        )
        self.clear_all_button.setProperty(
            "buttonRole", "critical"
        )
        self.clear_all_button.clicked.connect(
            self._confirm_clear_all
        )

        editing_layout.addWidget(self.clear_current_button)
        editing_layout.addWidget(self.clear_all_button)

        layout.addWidget(editing_group)

        # Output
        output_layout = QVBoxLayout()
        output_group = FlatSection("Zones Output", output_layout)

        self.zones_path_edit = QLineEdit()
        self.zones_path_edit.setPlaceholderText(
            "Select zones JSON path"
        )

        zones_browse = QPushButton("Browse...")
        zones_browse.clicked.connect(
            self._browse_zones_path
        )

        zones_path_layout = QHBoxLayout()
        zones_path_layout.setContentsMargins(0, 0, 0, 0)
        zones_path_layout.setSpacing(6)
        zones_path_layout.addWidget(self.zones_path_edit, 1)
        zones_path_layout.addWidget(zones_browse)

        self.save_button = QPushButton("Save Zones")
        self.save_button.setProperty("buttonRole", "primary")
        self.save_button.setEnabled(False)

        output_layout.addWidget(QLabel("Zones file"))
        output_layout.addLayout(zones_path_layout)
        output_layout.addWidget(self.save_button)

        layout.addWidget(output_group)
        layout.addStretch()

    def _build_visualization(self):
        layout = QVBoxLayout(self.visualization_panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self.scene = QGraphicsScene(
            self.visualization_panel
        )

        self.view = ZoneGraphicsView(self.scene)
        self.view.image_clicked.connect(self._add_point)

        self.fit_button = QPushButton("Fit Image")
        self.fit_button.clicked.connect(self.view.fit_image)

        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(0, 0, 0, 0)
        toolbar.setSpacing(6)
        toolbar.addWidget(QLabel("Zone Canvas"))
        toolbar.addStretch()
        toolbar.addWidget(self.fit_button)

        self.canvas_status = QLabel(
            "No reference image loaded"
        )
        self.canvas_status.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        layout.addLayout(toolbar)
        layout.addWidget(self.view, 1)
        layout.addWidget(self.canvas_status)

    def _build_details(self):
        layout = QVBoxLayout(self.details_panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(16)

        # Image information
        image_layout = QFormLayout()
        image_group = FlatSection("Image Information", image_layout)
        image_layout.setRowWrapPolicy(
            QFormLayout.RowWrapPolicy.WrapLongRows
        )

        self.image_width_label = QLabel("Unavailable")
        self.image_height_label = QLabel("Unavailable")

        self.image_path_label = QLabel("Unavailable")
        self.image_path_label.setWordWrap(True)
        self.image_path_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        image_layout.addRow("Width", self.image_width_label)
        image_layout.addRow("Height", self.image_height_label)
        image_layout.addRow("Source", self.image_path_label)

        layout.addWidget(image_group)

        # Zones
        zones_layout = QVBoxLayout()
        zones_group = FlatSection("Zones", zones_layout)

        self.zones_table = QTableWidget(0, 3)
        self.zones_table.setHorizontalHeaderLabels(
            ["Zone", "Points", "State"]
        )

        self.zones_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.zones_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.zones_table.verticalHeader().hide()
        self.zones_table.setShowGrid(False)

        header = self.zones_table.horizontalHeader()
        header.setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )

        zones_layout.addWidget(self.zones_table)

        layout.addWidget(zones_group, 1)

        # Drawing status
        status_layout = QFormLayout()
        status_group = FlatSection("Drawing Status", status_layout)
        status_layout.setRowWrapPolicy(
            QFormLayout.RowWrapPolicy.WrapLongRows
        )

        self.zone_count_label = QLabel("0")
        self.point_count_label = QLabel("0")

        self.drawing_status = QLabel("Reference not loaded")
        self.drawing_status.setWordWrap(True)

        status_layout.addRow(
            "Finalized zones",
            self.zone_count_label,
        )
        status_layout.addRow(
            "Current points",
            self.point_count_label,
        )
        status_layout.addRow("Status", self.drawing_status)

        layout.addWidget(status_group)

    def _browse_reference(self):
        path, _ = QFileDialog.getOpenFileName(
            self.controls_panel,
            "Choose Reference Image",
            self.reference_path_edit.text(),
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)",
        )

        if path:
            self.reference_path_edit.setText(path)

    def _browse_zones_path(self):
        path, _ = QFileDialog.getSaveFileName(
            self.controls_panel,
            "Save Zones",
            self.zones_path_edit.text(),
            "JSON files (*.json)",
        )

        if path:
            target = Path(path)

            if not target.suffix:
                target = target.with_suffix(".json")

            self.zones_path_edit.setText(str(target))

    def load_reference_image(self):
        path = self.reference_path_edit.text().strip()

        if not path:
            self.canvas_status.setText(
                "Reference image path is required."
            )
            return

        pixmap = QPixmap(path)

        if pixmap.isNull():
            self.canvas_status.setText(
                f"Could not read reference image: {path}"
            )
            return

        self.scene.clear()
        self._overlay_items.clear()
        self._finalized_polygons.clear()
        self._current_points.clear()

        self.scene.addPixmap(pixmap)

        self._image_width = pixmap.width()
        self._image_height = pixmap.height()

        self.view.set_image_size(
            self._image_width,
            self._image_height,
        )

        self.image_width_label.setText(
            f"{self._image_width} px"
        )
        self.image_height_label.setText(
            f"{self._image_height} px"
        )
        self.image_path_label.setText(path)

        self._refresh_drawing()

        self.canvas_status.setText(
            "Reference loaded. Click the image to draw."
        )

    def new_polygon(self):
        if self._current_points:
            self.canvas_status.setText(
                "Finish or clear the current polygon first."
            )
            return

        self.canvas_status.setText(
            "Click the image to add polygon points."
        )

    def _add_point(self, x, y):
        self._current_points.append((x, y))
        self._refresh_drawing()

        self.canvas_status.setText(
            f"Current polygon: {len(self._current_points)} points"
        )

    def undo_point(self):
        if self._current_points:
            self._current_points.pop()
            self._refresh_drawing()

            self.canvas_status.setText("Last point removed.")

    def finish_polygon(self):
        if len(self._current_points) < 3:
            self.canvas_status.setText(
                "A polygon requires at least 3 points."
            )
            return

        self._finalized_polygons.append(
            self._current_points.copy()
        )
        self._current_points.clear()

        self._refresh_drawing()

        self.canvas_status.setText("Polygon finished.")

    def clear_current(self):
        self._current_points.clear()
        self._refresh_drawing()

        self.canvas_status.setText(
            "Current polygon cleared."
        )

    def _confirm_clear_all(self):
        result = QMessageBox.question(
            self.controls_panel,
            "Clear All Zones",
            "Remove all zones from the current drawing session?",
        )

        if result == QMessageBox.StandardButton.Yes:
            self.clear_all_zones()

    def clear_all_zones(self):
        self._finalized_polygons.clear()
        self._current_points.clear()

        self._refresh_drawing()

        self.canvas_status.setText("All zones cleared.")

    def _refresh_drawing(self):
        self._redraw_overlays()
        self._update_zones_table()

        image_loaded = self._image_width > 0
        point_count = len(self._current_points)
        zone_count = len(self._finalized_polygons)

        self.zone_count_label.setText(str(zone_count))
        self.point_count_label.setText(str(point_count))

        self.new_polygon_button.setEnabled(
            image_loaded and not point_count
        )
        self.undo_button.setEnabled(point_count > 0)
        self.finish_button.setEnabled(point_count >= 3)
        self.clear_current_button.setEnabled(point_count > 0)
        self.clear_all_button.setEnabled(
            bool(point_count or zone_count)
        )

        if not image_loaded:
            status = "Reference not loaded"
        elif point_count:
            status = "Polygon in progress"
        elif zone_count:
            status = "Zones ready"
        else:
            status = "Ready to draw"

        self.drawing_status.setText(status)

    def _update_zones_table(self):
        rows = [
            (f"Zone {index}", len(points), "Finished")
            for index, points in enumerate(
                self._finalized_polygons, 1
            )
        ]

        if self._current_points:
            rows.append(
                ("Current", len(self._current_points), "Drawing")
            )

        self.zones_table.setRowCount(len(rows))

        for row, values in enumerate(rows):
            for column, value in enumerate(values):
                self.zones_table.setItem(
                    row,
                    column,
                    QTableWidgetItem(str(value)),
                )

    def _redraw_overlays(self):
        for item in self._overlay_items:
            self.scene.removeItem(item)

        self._overlay_items.clear()

        finalized_color = QColor("#16A34A")
        current_color = QColor("#EAB308")

        finalized_pen = QPen(finalized_color, 2)
        finalized_pen.setCosmetic(True)

        current_pen = QPen(current_color, 2)
        current_pen.setCosmetic(True)

        finalized_brush = QBrush(
            QColor(22, 163, 74, 45)
        )

        # Finalized polygons
        for index, polygon in enumerate(
            self._finalized_polygons, 1
        ):
            points = [
                QPointF(x, y) for x, y in polygon
            ]

            item = self.scene.addPolygon(
                QPolygonF(points),
                finalized_pen,
                finalized_brush,
            )
            item.setZValue(10)
            self._overlay_items.append(item)

            label = self.scene.addSimpleText(
                f"Zone {index}"
            )
            label.setBrush(QBrush(finalized_color))
            label.setPos(points[0])
            label.setZValue(12)

            self._overlay_items.append(label)

            for x, y in polygon:
                self._add_point_marker(
                    x, y, finalized_color
                )

        # Current polygon
        for index, (x, y) in enumerate(
            self._current_points
        ):
            self._add_point_marker(x, y, current_color)

            if index > 0:
                previous_x, previous_y = (
                    self._current_points[index - 1]
                )

                line = self.scene.addLine(
                    previous_x,
                    previous_y,
                    x,
                    y,
                    current_pen,
                )
                line.setZValue(11)

                self._overlay_items.append(line)

    def _add_point_marker(self, x, y, color):
        size = max(
            1.0,
            min(self._image_width, self._image_height) / 150,
        )

        item = self.scene.addEllipse(
            x - size / 2,
            y - size / 2,
            size,
            size,
            QPen(color),
            QBrush(color),
        )
        item.setZValue(12)

        self._overlay_items.append(item)