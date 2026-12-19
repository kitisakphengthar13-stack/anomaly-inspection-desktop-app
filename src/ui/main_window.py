from pathlib import Path

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QActionGroup, QAction
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QMenu,
    QToolBar,
    QToolButton,
    QWidget,
    QSizePolicy,
    QHBoxLayout
)
from src.ui.dock_widgets import (
    ControlsDock,
    VisualizationDock,
    DetailsDock,
)
from src.ui.pages.setup_page import ProjectSetupPage
from src.ui.pages.reference_page import ReferenceCapturePage
from src.ui.pages.zones_page import ZoneEditorPage
from src.ui.pages.inspection_page import (
    InspectImagePage,
    InspectCameraPage,
)
from src.ui.pages.history_page import LogsPage


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Anomaly Inspection Pipeline")
        self.resize(1440, 900)
        self.setDockNestingEnabled(True)

        ui_dir = Path(__file__).resolve().parent
        icons_dir = ui_dir / "assets" / "icons"

        stylesheet = (ui_dir / "style.qss").read_text(
            encoding="utf-8"
        )
        stylesheet = stylesheet.replace(
            "@icons/",
            f"{icons_dir.as_posix()}/",
        )

        self.setStyleSheet(stylesheet)

        self._keyboard_focus = False
        QApplication.instance().installEventFilter(self)

        self.pages = (
            ("Project Setup", ProjectSetupPage()),
            ("Capture Reference", ReferenceCapturePage()),
            ("Draw Zones", ZoneEditorPage()),
            ("Inspect Image", InspectImagePage()),
            ("Inspect Camera", InspectCameraPage()),
            ("Inspection History", LogsPage()),
        )

        self.controls_dock = ControlsDock(self)
        self.visualization_dock = VisualizationDock(self)
        self.details_dock = DetailsDock(self)

        self._build_docks()
        self._build_pages()
        self._build_toolbar()

        self._set_page(0)

        self.resizeDocks(
            [
                self.controls_dock,
                self.visualization_dock,
                self.details_dock,
            ],
            [250, 900, 290],
            Qt.Orientation.Horizontal,
        )

        self.layout().activate()
        self._default_layout = self.saveState(2)

    def _build_docks(self):
        self.addDockWidget(
            Qt.DockWidgetArea.LeftDockWidgetArea,
            self.controls_dock,
        )

        self.splitDockWidget(
            self.controls_dock,
            self.visualization_dock,
            Qt.Orientation.Horizontal,
        )

        self.splitDockWidget(
            self.visualization_dock,
            self.details_dock,
            Qt.Orientation.Horizontal,
        )

    def _build_pages(self):
        for _, page in self.pages:
            self.controls_dock.stack.addWidget(
                page.controls_panel
            )
            self.visualization_dock.stack.addWidget(
                page.visualization_panel
            )
            self.details_dock.stack.addWidget(
                page.details_panel
            )

    def _build_toolbar(self):
        toolbar = QToolBar("Workflows", self)
        toolbar.setObjectName("workflowToolbar")
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        toolbar.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextOnly
        )

        self.addToolBar(
            Qt.ToolBarArea.TopToolBarArea,
            toolbar,
        )

        # File menu
        file_menu = QMenu("File", toolbar)
        file_menu.addAction("Exit", self.close)

        file_button = QToolButton(toolbar)
        file_button.setObjectName("toolbarMenuButton")
        file_button.setText("File")
        file_button.setMenu(file_menu)
        file_button.setPopupMode(
            QToolButton.ToolButtonPopupMode.InstantPopup
        )
        toolbar.addWidget(file_button)

        # View menu
        view_menu = QMenu("View", toolbar)
        view_menu.addAction(
            self.controls_dock.toggleViewAction()
        )
        view_menu.addAction(
            self.visualization_dock.toggleViewAction()
        )
        view_menu.addAction(
            self.details_dock.toggleViewAction()
        )
        view_menu.addSeparator()
        view_menu.addAction("Reset Layout", self._reset_layout)

        view_button = QToolButton(toolbar)
        view_button.setObjectName("toolbarMenuButton")
        view_button.setText("View")
        view_button.setMenu(view_menu)
        view_button.setPopupMode(
            QToolButton.ToolButtonPopupMode.InstantPopup
        )
        toolbar.addWidget(view_button)

        toolbar.addSeparator()

        # Workflow navigation
        navigation_widget = QWidget(toolbar)
        navigation_widget.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )

        navigation_layout = QHBoxLayout(navigation_widget)
        navigation_layout.setContentsMargins(0, 0, 0, 0)
        navigation_layout.setSpacing(4)

        self.navigation = QActionGroup(self)
        self.navigation.setExclusive(True)

        for index, (title, _) in enumerate(self.pages):
            action = QAction(title, self.navigation)
            action.setCheckable(True)
            action.triggered.connect(
                lambda checked, i=index: self._set_page(i)
            )

            self.navigation.addAction(action)

            button = QToolButton(navigation_widget)
            button.setDefaultAction(action)
            button.setToolButtonStyle(
                Qt.ToolButtonStyle.ToolButtonTextOnly
            )
            button.setSizePolicy(
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Fixed,
            )

            navigation_layout.addWidget(button, 1)

        toolbar.addWidget(navigation_widget)

    def _set_page(self, index: int):
        self.controls_dock.stack.setCurrentIndex(index)
        self.visualization_dock.stack.setCurrentIndex(index)
        self.details_dock.stack.setCurrentIndex(index)

        self.navigation.actions()[index].setChecked(True)
        self.statusBar().showMessage(self.pages[index][0])

    def eventFilter(self, watched, event):
        event_type = event.type()

        if event_type == QEvent.Type.MouseButtonPress:
            self._keyboard_focus = False

            focused = QApplication.focusWidget()

            if focused is not None:
                self._set_keyboard_focus(focused, False)

        elif event_type == QEvent.Type.KeyPress:
            self._keyboard_focus = True

            focused = QApplication.focusWidget()

            if focused is not None:
                self._set_keyboard_focus(focused, True)

        elif isinstance(watched, QWidget):
            if event_type == QEvent.Type.FocusIn:
                reason = event.reason()

                if reason == Qt.FocusReason.MouseFocusReason:
                    self._keyboard_focus = False

                elif reason in (
                    Qt.FocusReason.TabFocusReason,
                    Qt.FocusReason.BacktabFocusReason,
                    Qt.FocusReason.ShortcutFocusReason,
                ):
                    self._keyboard_focus = True

                self._set_keyboard_focus(
                    watched,
                    self._keyboard_focus,
                )

            elif event_type == QEvent.Type.FocusOut:
                self._set_keyboard_focus(watched, False)

        return super().eventFilter(watched, event)

    def _set_keyboard_focus(self, widget, enabled: bool):
        if widget.property("keyboardFocus") == enabled:
            return

        widget.setProperty("keyboardFocus", enabled)

        style = widget.style()
        style.unpolish(widget)
        style.polish(widget)
        widget.update()

    def _reset_layout(self):
        self.restoreState(self._default_layout, 2)