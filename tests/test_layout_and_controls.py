import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from src.ui.main_window import MainWindow
from src.ui.pages.history_page import LogsPage
from src.ui.pages.zones_page import ZoneEditorPage
from src.ui.widgets import AppState
from src.ui.theme import available_theme_names, active_theme


def drag_column(table, column, distance):
    header = table.horizontalHeader()
    viewport = header.viewport()
    edge = QPoint(header.sectionViewportPosition(column) + header.sectionSize(column) - 1, header.height() // 2)
    target = edge + QPoint(distance, 0)
    QTest.mousePress(viewport, Qt.MouseButton.LeftButton, pos=edge)
    QTest.mouseMove(viewport, target)
    QTest.mouseRelease(viewport, Qt.MouseButton.LeftButton, pos=target)


def test_history_sizes_image_column_from_input_and_preserves_user_resize():
    app = QApplication.instance() or QApplication([])
    page = LogsPage(AppState())
    try:
        page.resize(1280, 720)
        page.show()
        page._rows = [{"image_name": "inspection_frame_with_a_long_filename.png", "final_result": "OK"}]
        page._set_model_rows()
        app.processEvents()
        table = page.records_table
        image_column = 3
        initial = table.columnWidth(image_column)
        assert initial >= table.fontMetrics().horizontalAdvance(page._rows[0]["image_name"])

        drag_column(table, image_column, 40)
        chosen = table.columnWidth(image_column)
        assert chosen > initial
        page.search_edit.setText("inspection_frame")
        page.resize(720, 520)
        app.processEvents()
        assert table.columnWidth(image_column) == chosen
        assert all(not table.isColumnHidden(column) for column in range(table.model().columnCount()))
    finally:
        page.close()


def test_zone_table_keeps_user_column_width_when_zone_rows_change():
    app = QApplication.instance() or QApplication([])
    page = ZoneEditorPage(AppState())
    try:
        page.resize(1280, 720)
        page.show()
        page._current_points = [(2, 2), (8, 2), (8, 8)]
        page._redraw_overlays()
        app.processEvents()
        table = page.zones_table
        initial = table.columnWidth(0)

        drag_column(table, 0, 24)
        chosen = table.columnWidth(0)
        assert chosen > initial
        page.finish_polygon()
        app.processEvents()
        assert table.item(0, 0).text() == "Zone 1"
        assert table.columnWidth(0) == chosen
    finally:
        page.close()


@pytest.mark.parametrize("theme", available_theme_names())
def test_preview_tabs_fill_the_space_before_fit_image(theme):
    app = QApplication.instance() or QApplication([])
    window = MainWindow(AppState(desktop_theme_name=theme))
    try:
        window.resize(1366, 768)
        window.show()
        window._set_page(4)
        app.processEvents()
        page = window._inspect_camera_page
        tabs = page.tabs
        bar = tabs.tabBar()
        assert bar.geometry().left() == 0
        assert bar.geometry().right() + 1 == page.fit_image_button.geometry().left()
        assert bar.count() == 4
        assert bar.elideMode() == Qt.TextElideMode.ElideRight
        tabs.setCurrentIndex(tabs.count() - 1)
        app.processEvents()
        assert bar.rect().intersects(bar.tabRect(tabs.currentIndex()))
        assert tabs.currentWidget().width() == tabs.width()
        rendered = tabs.grab().toImage()
        scale = rendered.devicePixelRatio()
        x = int(page.fit_image_button.geometry().center().x() * scale)
        y = int((bar.geometry().top() + 0.5) * scale)
        assert rendered.pixelColor(x, y) == QColor(active_theme().palette.table_header)
    finally:
        window.close()


def test_button_icon_size_tracks_control_geometry():
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        window.show()
        window._set_page(4)
        page = window._inspect_camera_page
        window.resize(720, 520)
        app.processEvents()
        compact_icon = page.start_button.iconSize().width()
        window.resize(1600, 900)
        app.processEvents()
        assert page.start_button.iconSize().width() > compact_icon
        assert page.fit_image_button.iconSize().width() < page.start_button.iconSize().width()
    finally:
        window.close()


def test_zone_headers_still_fit_when_the_window_font_grows():
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        window.resize(720, 520)
        window.show()
        window._set_page(2)
        app.processEvents()
        header = window._zone_editor_page.zones_table.horizontalHeader()
        window.resize(1600, 900)
        app.processEvents()
        assert all(header.sectionSize(column) >= header.sectionSizeHint(column)
                   for column in range(header.count()))
    finally:
        window.close()


def test_selected_navigation_focus_uses_fill_without_a_second_bottom_line():
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        window.show()
        app.processEvents()
        button = window._nav_buttons[0]
        window.activateWindow()
        app.processEvents()
        window._nav_buttons[1].setFocus()
        button.setFocus(Qt.FocusReason.TabFocusReason)
        app.processEvents()
        assert button.property("keyboardFocus")
        pixels = button.grab().toImage()
        expected = QColor(active_theme().palette.surface_hover)
        x = round(3 * pixels.devicePixelRatio())
        assert pixels.pixelColor(x, pixels.height() // 2) == expected
        assert pixels.pixelColor(x, pixels.height() - 1) == expected
    finally:
        window.close()
