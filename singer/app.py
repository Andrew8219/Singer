"""Entry point: python -m singer [chart.txt [audio]]

2026-09-28 (packaged app): a log file in ~/.singer/singer.log (there is no
console to read in Singer.exe), an error window instead of a silent exit,
the window icon, and ``--run-tool script.py args…`` — Singer.exe running
one of the tools/ scripts with its own bundled Python (song import calls
tools/lyrics_chart.py that way; singer.library.importer.tool_command).
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import sys
from pathlib import Path

LOG_BYTES = 1_000_000
LOG_BACKUPS = 3

logger = logging.getLogger("singer.app")


def _ensure_std_streams() -> None:
    """A windowed Singer.exe starts with sys.stdout/stderr = None; when a
    parent process handed it pipes (song import reading a tool's output),
    use them, else a sink, so print() never crashes.

    Streams that do exist are switched to UTF-8 (2026-10-23): a frozen
    Python ignores PYTHONIOENCODING, so with output redirected to a pipe or
    a file Windows gave it cp1252 and the first Russian line raised
    UnicodeEncodeError (the CI smoke test, and song import reading the
    tools' output, which the importer decodes as UTF-8)."""
    for fd, name in ((1, "stdout"), (2, "stderr")):
        stream = getattr(sys, name)
        if stream is None:
            try:
                stream = open(fd, "w", encoding="utf-8", errors="replace", closefd=False)
            except OSError:
                stream = open(os.devnull, "w", encoding="utf-8")
            setattr(sys, name, stream)
        else:
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (AttributeError, ValueError, OSError):
                pass


def run_tool(argv: list[str]) -> int:
    """``--run-tool script.py args…``: run a tools/ script as __main__."""
    import runpy

    _ensure_std_streams()
    if not argv:
        print("usage: --run-tool script.py [args…]", file=sys.stderr)
        return 2
    script = Path(argv[0]).resolve()
    sys.argv = [str(script), *argv[1:]]
    sys.path.insert(0, str(script.parent))
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        return code if isinstance(code, int) else 1
    return 0


def setup_logging(log_file: Path | None = None) -> Path:
    """INFO to the console (if any) and to a rotating file; returns the file."""
    from singer.paths import log_path

    path = Path(log_file) if log_file is not None else log_path()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if sys.stderr is not None:
        console = logging.StreamHandler()
        console.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        root.addHandler(console)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(path, maxBytes=LOG_BYTES,
                                                  backupCount=LOG_BACKUPS, encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    except OSError:
        pass   # a read-only home must not stop the app
    return path


def error_text(exc: BaseException, log_file: Path) -> str:
    return (f"Что-то пошло не так: {type(exc).__name__}: {exc}\n\n"
            f"Подробности записаны в файл:\n{log_file}\n\n"
            "Приложение продолжит работу; если ошибка повторяется — пришли этот файл.")


def install_excepthook(log_file: Path) -> None:
    """Uncaught errors: into the log, and a window the user can read."""
    def hook(exc_type, exc, tb):
        logger.critical("uncaught error", exc_info=(exc_type, exc, tb))
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox

            if QApplication.instance() is not None:
                QMessageBox.critical(None, "Singer — ошибка", error_text(exc, log_file))
        except Exception:
            pass

    sys.excepthook = hook


def app_icon():
    from PySide6.QtGui import QIcon

    return QIcon(str(Path(__file__).resolve().parent / "assets" / "icon_1024.png"))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--run-tool":
        return run_tool(argv[1:])
    log_file = setup_logging()
    install_excepthook(log_file)

    if os.name == "nt":
        # Own taskbar identity: the icon is Singer's, not python.exe's.
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Singer.App")
        except Exception:
            pass

    from PySide6.QtWidgets import QApplication
    from singer.ui.main_window import MainWindow

    from singer.ui import theme

    app = QApplication(sys.argv)
    app.setApplicationName("Singer")
    app.setWindowIcon(app_icon())
    app.setStyleSheet(theme.stylesheet())
    logger.info("Singer starting (log: %s)", log_file)
    window = MainWindow()
    if argv:
        window.load_chart(Path(argv[0]))
        if len(argv) > 1:
            window.load_audio(Path(argv[1]))
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
