"""Exercise the desktop docks and save screenshots when requested."""
import argparse
import os
from pathlib import Path
from time import monotonic, sleep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screenshots", action="store_true")
    parser.add_argument("--scale-factor", type=float)
    parser.add_argument("--screenshot-dir", type=Path, default=Path("outputs/ui_audit"))
    parser.add_argument("--history-root", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--zones", type=Path)
    args = parser.parse_args()
    if args.scale_factor:
        os.environ["QT_SCALE_FACTOR"] = str(args.scale_factor)

    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from src.ui.main_window import MainWindow
    from src.ui.theme import available_theme_names
    from src.ui.widgets import AppState

    app = QApplication([])
    window = MainWindow(AppState(reference_image_path=args.reference, zones_path=args.zones, logs_root_dir=args.history_root))
    window.show()
    try:
        if args.screenshots:
            args.screenshot_dir.mkdir(parents=True, exist_ok=True)
        if args.reference is not None:
            window._set_page(2)
            window._zone_editor_page.load_reference_image()
        if args.history_root is not None:
            window._set_page(5)
            history = window._logs_page
            history.load_job_history()
            deadline = monotonic() + 15
            while history._load_thread is not None and monotonic() < deadline:
                app.processEvents()
                sleep(0.02)
            if history._load_thread is not None or not history._rows:
                raise RuntimeError(f"History did not load the supplied fixture: {history.feedback_label.text()}")

        for theme in available_theme_names():
            window.theme_combo.setCurrentIndex(window.theme_combo.findData(theme))
            for size in ((960, 640), (1320, 850)):
                window.resize(*size)
                for index, mode in enumerate(("setup", "reference", "zones", "image", "camera", "history")):
                    window._set_page(index)
                    app.processEvents()
                    assert window.controls_dock.isVisible()
                    assert window.details_dock.isVisible()
                    assert window.centralWidget().width() > 0
                    if args.screenshots:
                        destination = args.screenshot_dir / f"{theme}-{size[0]}-{mode}.png"
                        if not window.grab().save(str(destination)):
                            raise OSError(f"Could not save screenshot: {destination}")

        details = window.details_dock
        state = window.saveState(1)
        window.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, details)
        assert window.restoreState(state, 1)
        assert window.dockWidgetArea(details) == Qt.DockWidgetArea.RightDockWidgetArea
        print("Desktop workflows, themes, and dock restoration verified.")
    finally:
        window.close()


if __name__ == "__main__":
    main()
