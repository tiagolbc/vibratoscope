from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QIcon

from gui_pyside6_fixed import VibratoGUI
from splash import show_splash, choose_app_mode


APP_ID = "VibratoScope.2.1.0"
APP_ICON_NAME = "logo.ico"


def resource_path(relative_path: str) -> str:
    """
    Return a path that works both in development and in a PyInstaller bundle.
    """
    try:
        base_path = Path(sys._MEIPASS)  # type: ignore[attr-defined]
    except Exception:
        base_path = Path(__file__).resolve().parent

    return str(base_path / relative_path)


def set_windows_app_user_model_id() -> None:
    """
    Helps Windows display the correct icon in the taskbar.
    """
    if os.name != "nt":
        return

    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
    except Exception:
        pass


def main():
    set_windows_app_user_model_id()

    app = QApplication.instance() or QApplication(sys.argv)

    app_icon = QIcon()
    for name in ("logo.png", APP_ICON_NAME):
        path = resource_path(name)
        if os.path.exists(path):
            app_icon.addFile(path)
    if not app_icon.isNull():
        app.setWindowIcon(app_icon)

    show_splash()

    app_mode = choose_app_mode()

    win = VibratoGUI(app_mode=app_mode)

    if not app_icon.isNull():
        win.setWindowIcon(app_icon)

    win.show()

    return app.exec()


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--selftest":
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        import matplotlib
        matplotlib.use("Agg")
        from selftest import run_selftest
        raise SystemExit(run_selftest(sys.argv[2] if len(sys.argv) > 2 else "selftest.json"))
    raise SystemExit(main())