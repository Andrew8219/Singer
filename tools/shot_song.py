"""Screenshot of the song screen (offscreen), for design review.

Run from the repo root:
    .venv\\Scripts\\python.exe tools\\shot_song.py ["part of a song name"]

Opens a song from the library (the first one, or the one whose name
contains the argument), puts the cursor into its second phrase, feeds a
voice line along the notes (slightly sharp, with vibrato) so the painted
line, the ball and its trail show, fills the panel with example numbers,
and saves shots/10_song.png.  No microphone, no sound.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from PySide6.QtWidgets import QApplication  # noqa: E402

from singer.library.catalog import filter_entries, scan_library  # noqa: E402
from singer.ui import theme  # noqa: E402


def main() -> int:
    out = REPO / "shots"
    out.mkdir(exist_ok=True)
    app = QApplication([])
    app.setStyleSheet(theme.stylesheet())
    from singer.ui.main_window import MainWindow

    MainWindow._offer_calibration_if_needed = lambda self: None  # noqa: E731
    win = MainWindow()
    win.timer.stop()
    entries = scan_library(REPO / "Songs")
    if len(sys.argv) > 1:
        entries = filter_entries(entries, sys.argv[1]) or entries
    if not entries:
        print("no songs in Songs/")
        return 1
    win.load_chart(entries[0].default_chart)
    chart = win.chart
    phrases = [p for p in chart.phrases if any(n.is_pitched for n in p.notes)]
    ph = phrases[min(1, len(phrases) - 1)]
    pitched = [n for n in ph.notes if n.is_pitched]
    now = pitched[len(pitched) // 2].start_ms + 60.0
    # a voice along the notes up to "now": +25 cents, 5.5 Hz vibrato
    t = ph.start_ms - 200.0
    while t <= now:
        note = next((n for n in pitched if n.start_ms <= t <= n.end_ms), None)
        if note is not None:
            midi = note.midi + 0.25 + 0.3 * math.sin(2 * math.pi * 5.5 * t / 1000.0)
            win.on_live_frame(t, 440.0 * 2 ** ((midi - 69) / 12), True, 0)
        else:
            win.on_live_frame(t, 0.0, False, 0)
        t += 10.0
    win.roll.set_position(now)
    win._show_panel_numbers({"total": 87.0, "pitch": 78.0, "stability": 72.0})
    win._update_song_header(now, max(1.0, win.player.duration_ms or ph.end_ms * 3))
    win._update_note_readout()
    win.resize(1600, 900)
    win.show()
    for _ in range(3):
        app.processEvents()
    path = out / "10_song.png"
    win.grab().save(str(path))
    print(f"saved {path}")
    # Before Play (2026-09-28): dimmed notes + the start hint; at 0:00 a
    # song with an intro shows its first line ahead.
    win.roll.set_live_data([], 0)
    win.roll._ball.reset()
    win.roll.set_position(0.0)
    win.roll.set_idle(True)
    win._show_panel_numbers({})
    for _ in range(3):
        app.processEvents()
    path = out / "11_song_idle.png"
    win.grab().save(str(path))
    print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
