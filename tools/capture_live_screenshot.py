"""Capture an offscreen screenshot of the piano roll with the live F0 line.

Deterministic: fixed chart, fixed synthetic live frames (mostly in tune
with a drifting section to show the green/yellow colouring).  Used for
the task-14 report screenshot (the live window was never attached).

Usage:
    .venv/Scripts/python.exe tools/capture_live_screenshot.py docs/live_f0_line.png
"""

from __future__ import annotations

import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from singer.chart.model import Chart, Note, NoteType, Phrase
from singer.ui.pianoroll import LiveFrame, PianoRoll


def _make_chart() -> Chart:
    notes = [
        Note(
            type=NoteType.NORMAL, start_beat=0, length_beats=4,
            pitch=9, text="ла", start_ms=1000.0, end_ms=2000.0,
            midi=69, is_scored=True, is_pitched=True, weight=1000.0,
        ),
        Note(
            type=NoteType.GOLDEN, start_beat=4, length_beats=4,
            pitch=12, text="лей", start_ms=2000.0, end_ms=3000.0,
            midi=72, is_scored=True, is_pitched=True, weight=2000.0,
        ),
    ]
    return Chart(
        title="Demo", artist="Demo", bpm=120.0, gap_ms=0.0,
        audio_file="demo.wav",
        phrases=[Phrase(notes=notes, start_ms=1000.0, end_ms=3000.0)],
        beat_ms=125.0, hash="demo",
    )


def _make_live_frames() -> list[LiveFrame]:
    """440 Hz with a slow drift: green while |err| < 20c, yellow after."""
    frames: list[LiveFrame] = []
    t = 1000.0
    while t <= 2000.0:
        # drift from 0 to +35 cents across the note
        err_cents = 35.0 * (t - 1000.0) / 1000.0
        f0 = 440.0 * (2.0 ** (err_cents / 1200.0))
        frames.append(LiveFrame(song_time_ms=t, f0_hz=f0, voiced=True))
        t += 10.0
    return frames


def main(out_path: str) -> None:
    app = QApplication([])
    roll = PianoRoll()
    roll.set_chart(_make_chart())
    roll.set_live_data(_make_live_frames(), k_phrase=0)
    roll.set_position(1600.0)
    roll.resize(900, 420)
    roll.show()
    app.processEvents()
    pixmap = roll.grab()
    ok = pixmap.save(out_path)
    if not ok:
        raise SystemExit(f"failed to save {out_path}")
    print(f"saved {out_path} ({pixmap.width()}x{pixmap.height()})")

    # Sanity: the live line must actually be in the picture (green pixels).
    img = pixmap.toImage()
    green = 0
    for y in range(img.height()):
        for x in range(img.width()):
            c = img.pixelColor(x, y)
            if c.green() > 150 and c.red() < 120 and c.blue() < 120:
                green += 1
    print(f"green-ish pixels: {green}")
    if green == 0:
        raise SystemExit("no live line visible in the screenshot")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "docs/live_f0_line.png")
