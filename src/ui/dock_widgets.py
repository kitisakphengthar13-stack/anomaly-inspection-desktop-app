from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QPainterPath, QRegion
from PySide6.QtWidgets import QDockWidget, QMainWindow, QStackedWidget


class RoundedDockWidget(QDockWidget):
    def __init__(self, title: str, name: str, parent: QMainWindow):
        super().__init__(title, parent)

        self.setObjectName(name)
        self.setAllowedAreas(Qt.DockWidgetArea.AllDockWidgetAreas)

        self.stack = QStackedWidget()
        self.stack.setObjectName("dockContent")
        self.setWidget(self.stack)

        self.topLevelChanged.connect(self._update_mask)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_mask()

    def _update_mask(self, *_args):
        if self.isFloating():
            self.clearMask()
            return

        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()), 8.0, 8.0)

        self.setMask(
            QRegion(path.toFillPolygon().toPolygon())
        )


class ControlsDock(RoundedDockWidget):
    def __init__(self, parent: QMainWindow):
        super().__init__("Controls", "controlsDock", parent)


class VisualizationDock(RoundedDockWidget):
    def __init__(self, parent: QMainWindow):
        super().__init__("Visualization", "visualizationDock", parent)


class DetailsDock(RoundedDockWidget):
    def __init__(self, parent: QMainWindow):
        super().__init__("Details", "detailsDock", parent)