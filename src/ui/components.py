from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QLayout,
    QVBoxLayout,
    QWidget,
)


class FlatSection(QWidget):
    def __init__(
        self,
        title: str,
        content_layout: QLayout,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("flatSection")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.title_label = QLabel(title)
        self.title_label.setObjectName("sectionTitle")

        self.separator = QFrame()
        self.separator.setObjectName("sectionSeparator")
        self.separator.setFixedHeight(1)

        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(6)

        layout.addWidget(self.title_label)
        layout.addSpacing(4)
        layout.addWidget(self.separator)
        layout.addSpacing(8)
        layout.addLayout(content_layout, 1)