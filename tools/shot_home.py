"""Screenshots of the home screen and the import window (offscreen).

Run from the repo root:
    .venv\\Scripts\\python.exe tools\\shot_home.py

Writes PNGs into shots/ (not committed): the library as it is on this
computer (songs, artists, settings, the light theme), the import form, the progress page mid-import, an error and the
finished state.  Nothing is imported — the progress states are drawn from
prepared snapshots, the import job itself never starts.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from PySide6.QtWidgets import QApplication  # noqa: E402

from singer.library import importer as im  # noqa: E402
from singer.ui import theme  # noqa: E402

OUT = REPO / "shots"


def grab(widget, name: str, w: int, h: int) -> None:
    widget.resize(w, h)
    widget.show()
    QApplication.processEvents()
    QApplication.processEvents()
    path = OUT / name
    widget.grab().save(str(path))
    print(f"saved {path}")


def main() -> int:
    OUT.mkdir(exist_ok=True)
    app = QApplication([])
    app.setStyleSheet(theme.stylesheet())

    from singer.ui.main_window import MainWindow
    from singer.ui.import_dialog import ImportDialog

    MainWindow._offer_calibration_if_needed = lambda self: None  # noqa: E731
    win = MainWindow()
    win.timer.stop()
    grab(win, "01_home.png", 1700, 930)
    home = win.home
    if home._rows:
        home._select(home._rows[0])
        grab(win, "01_home.png", 1700, 930)
    home._nav("artists")
    grab(win, "01b_artists.png", 1700, 930)
    home._nav("settings")
    grab(win, "01c_settings.png", 1700, 930)
    win._set_dark_theme(False)
    home._nav("songs")
    grab(win, "01d_home_light.png", 1700, 930)
    win._set_dark_theme(True)

    paths = im.ImportPaths.for_repo(REPO)
    sample = next(iter(sorted(paths.songs_dir.rglob("*.mp3"))), None)

    dlg = ImportDialog(paths, {}, parent=None)
    if sample is not None:
        dlg.set_audio(sample)
    dlg.lyrics_edit.setPlainText("[Куплет]\nПервая строка песни\nВторая строка песни\n")
    grab(dlg, "02_import_form.png", 760, 680)

    steps = ["check", "separate", "transcribe", "pitch", "chart", "lyrics", "save"]
    dlg._fill_steps(steps)
    dlg.p_title.setText("Импорт: Егор Натс — Мой друг")
    dlg.pages.setCurrentIndex(1)
    dlg._set_buttons(dlg.cancel_button)
    snap = {s: (im.PENDING, 0.0) for s in steps}
    snap.update(check=(im.DONE, 1.0), separate=(im.DONE, 1.0), transcribe=(im.RUNNING, 0.45))
    prog = im.Progress(steps, "fast")
    for s, (st, fr) in snap.items():
        prog.state[s], prog.fraction[s] = st, fr
    dlg._on_progress(snap, prog.overall(), "Распознавание слов")
    dlg.elapsed.setText("1:24")
    grab(dlg, "03_import_progress.png", 760, 680)

    snap.update(transcribe=(im.FAILED, 0.45))
    dlg._on_progress(snap, prog.overall(), "")
    dlg.message.setText("Импорт не получился.")
    dlg._show_banner(im.explain_failure(["CUDA out of memory"], 1, "transcribe"), error=True)
    dlg.log_view.setPlainText("[UltraSinger] Loading whisper with model large-v2 and cuda as worker\n"
                              "torch.OutOfMemoryError: CUDA out of memory.")
    dlg.details_button.setChecked(True)
    dlg._set_buttons(dlg.close_button, dlg.retry_button)
    grab(dlg, "04_import_error.png", 760, 680)

    dlg.details_button.setChecked(False)
    dlg.banner.hide()
    snap = {s: (im.DONE, 1.0) for s in steps}
    snap.update(separate=(im.CACHED, 1.0), transcribe=(im.CACHED, 1.0), pitch=(im.CACHED, 1.0))
    dlg._on_progress(snap, 1.0, "Готово")
    dlg._on_success(im.ImportResult(
        folder=paths.songs_dir / "x", reused_cache=True,
        lyrics_report={"new": {"sung_covered": 0.96}, "voice_only_lines": [9, 18]}))
    grab(dlg, "05_import_done.png", 760, 680)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
