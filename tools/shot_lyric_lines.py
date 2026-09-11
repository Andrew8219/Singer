"""18.2 evidence: lyric lines on a real chart, offscreen.

Loads a real fixture chart, seeks mid-phrase, grabs the window.
Asserts the strip actually paints text pixels (white-ish) — a missing
or empty lyric block fails the shot.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

from PySide6.QtWidgets import QApplication

from singer.chart.ultrastar import UltraStarParser
from singer.ui.main_window import MainWindow


def main(out_path: str) -> None:
    app = QApplication([])
    MainWindow._offer_calibration_if_needed = lambda self: None
    window = MainWindow()
    chart_path = (
        Path("tests/fixtures/charts")
        / "Alessia Cara - How Far Ill Go_Alessia Cara - How Far I'll Go.txt"
    )
    chart = UltraStarParser.parse(chart_path)
    window.chart = chart
    window.roll.set_chart(chart)
    phrase = next(p for p in chart.phrases if len(p.notes) > 3)
    mid = (phrase.start_ms + phrase.end_ms) / 2.0
    print(f"phrase: {phrase.text!r} at {mid:.0f} ms")
    window.roll.set_position(mid)
    window.resize(1100, 560)
    window.show()
    app.processEvents()
    pixmap = window.grab()
    if not pixmap.save(out_path):
        raise SystemExit(f"failed to save {out_path}")
    print(f"saved {out_path} ({pixmap.width()}x{pixmap.height()})")

    img = pixmap.toImage()
    h, w = img.height(), img.width()
    white = 0
    for y in range(int(h * 0.80), h):
        for x in range(0, w, 2):
            c = img.pixelColor(x, y)
            if c.red() > 180 and c.green() > 180 and c.blue() > 180:
                white += 1
    print(f"bright pixels in lyric strip: {white}")
    if white == 0:
        raise SystemExit("no lyric text visible in the strip")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "docs/lyric_lines.png")
