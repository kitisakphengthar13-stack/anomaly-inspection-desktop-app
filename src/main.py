"""Desktop and Windows bundle entry point."""
from __future__ import annotations

from collections.abc import Sequence
import logging
from multiprocessing import freeze_support
import os
from pathlib import Path
import sys


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv if argv is None else argv)

    smoke_paths = []
    if args[1:2] == ["--smoke-image"]:
        if len(args) != 5:
            raise SystemExit("Usage: --smoke-image CONFIG IMAGE OUTPUT")

        smoke_paths = [Path(value).resolve() for value in args[2:]]

    if getattr(sys, "frozen", False):
        workspace = Path(os.environ["LOCALAPPDATA"]) / "Anomaly Inspection"
        workspace.mkdir(parents=True, exist_ok=True)
        os.chdir(workspace)

        if sys.stdout is None:
            sys.stdout = open(os.devnull, "w")

        if sys.stderr is None:
            sys.stderr = open(
                workspace / "startup.log",
                "a",
                encoding="utf-8",
            )

    if smoke_paths:
        from src.inspection import PreparedRuntimeManager

        config, image, output = smoke_paths
        result, _ = PreparedRuntimeManager().inspect_image(
            config, image, output
        )

        if result.error_message:
            raise SystemExit(result.error_message)

        return 0

    if args[1:] == ["--smoke-camera"]:
        from viva_genicam.testing import FakeGigeCamera

        from src.camera import GigECamera, GigECapture

        with FakeGigeCamera(
            width=64,
            height=48,
            pixel_format="Mono8",
        ) as fake:
            camera = GigECapture(GigECamera(fake.ip))

            try:
                ok, frame = camera.read()

                if not ok or frame.shape != (48, 64, 3):
                    raise RuntimeError(
                        "The bundled GigE transport did not "
                        "deliver the expected BGR frame."
                    )
            finally:
                camera.release()

        return 0

    smoke_gui = args[1:] == ["--smoke-gui"]

    from PySide6.QtCore import (
        QByteArray,
        QSettings,
        QStandardPaths,
        QTimer,
    )
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from src.ui import main_window
    from src.ui.main_window import MainWindow

    app = QApplication(args)
    app.setApplicationName("Anomaly Inspection")
    app.setOrganizationName("Anomaly Inspection")

    # Application icon
    ui_dir = Path(main_window.__file__).resolve().parent
    app.setWindowIcon(
        QIcon(str(ui_dir / "assets" / "images" / "logo.png"))
    )

    app_data = Path(
        QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.AppLocalDataLocation
        )
    )
    app_data.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        filename=app_data / "application.log",
        level=logging.INFO,
        encoding="utf-8",
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    settings = None if smoke_gui else QSettings()

    window = MainWindow()

    if settings is not None:
        geometry = settings.value("geometry", type=QByteArray)
        if geometry:
            window.restoreGeometry(geometry)

        dock_state = settings.value("dockLayout", type=QByteArray)
        if dock_state:
            window.restoreState(dock_state, 2)

        def save_settings() -> None:
            settings.setValue("geometry", window.saveGeometry())
            settings.setValue("dockLayout", window.saveState(2))

        app.aboutToQuit.connect(save_settings)

    window.show()

    if smoke_gui:
        QTimer.singleShot(0, app.quit)

    return app.exec()


if __name__ == "__main__":
    freeze_support()
    raise SystemExit(main())