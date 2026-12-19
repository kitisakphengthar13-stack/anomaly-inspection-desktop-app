from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from src.ui.main_window import MainWindow


def test_inspection_modes_share_one_dock_layout():
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        window.show()
        window.resize(960, 640)
        window._set_page(3)
        app.processEvents()
        assert window._detail_views.currentWidget() is window._inspection_page.details_panel
        assert window._inspection_page.details_panel.currentWidget() is window._inspect_image_page.summary_panel

        dock = window.details_dock
        window.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        state = window.saveState(1)
        window._set_page(4)
        assert window._inspection_page.details_panel.currentWidget() is window._inspect_camera_page.summary_panel
        assert window.dockWidgetArea(dock) == Qt.DockWidgetArea.BottomDockWidgetArea
        dock.toggleViewAction().trigger()
        assert dock.isHidden()
        dock.toggleViewAction().trigger()
        assert dock.isVisible()
        window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        assert window.restoreState(state, 1)
        assert window.dockWidgetArea(dock) == Qt.DockWidgetArea.BottomDockWidgetArea
    finally:
        window.close()


def test_camera_controls_and_summary_fit_their_docks():
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        window.resize(960, 640)
        window.show()
        window._set_page(4)
        app.processEvents()
        controls = window.controls_dock.widget().viewport()
        summary = window.details_dock.widget().viewport()
        button = window._inspect_camera_page.camera_settings_button
        panel = window._inspect_camera_page.summary_panel
        assert window.width() == 960
        assert window._top_nav.width() > window.centralWidget().width()
        assert button.width() >= button.minimumSizeHint().width()
        assert controls.width() >= button.mapTo(controls, button.rect().topRight()).x() + 1
        assert summary.width() >= panel.mapTo(summary, panel.rect().topRight()).x() + 1
    finally:
        window.close()
