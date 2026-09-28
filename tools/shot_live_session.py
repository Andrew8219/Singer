"""Commit 15.1.4 evidence: full MainWindow with a REAL live engine session.

Offscreen: fake stream replays a perfect-tone WAV through
PerformanceEngine.start_live, frames travel engine -> window queue ->
_drain_live_queue -> on_live_frame -> piano roll; grab the window.
No microphone, no sounddevice, deterministic.

Usage:
    .venv/Scripts/python.exe tools/shot_live_session.py shots/live_f0_line.png
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from singer.config.store import ConfigStore
from singer.engine import PerformanceEngine
from singer.ui.main_window import MainWindow
from tests.fixtures.singer import SyntheticSinger
from tests.test_live import FakeStream, _blocks_from_wav


def main(out_path: str, tmp_dir: str) -> None:
    import tempfile
    from pathlib import Path

    app = QApplication([])
    # No modal calibration dialog offscreen.
    MainWindow._offer_calibration_if_needed = lambda self: None

    window = MainWindow()
    singer = SyntheticSinger.with_notes(
        [(500, 1500, 69), (2000, 1500, 72)]
    ).perfect()
    with tempfile.TemporaryDirectory(dir=tmp_dir) as td:
        tmp = Path(td)
        chart, wav = singer.render(tmp, stem="shot")
        window.chart = chart
        window.roll.set_chart(chart)
        store = ConfigStore()
        engine = PerformanceEngine(store)
        blocks = _blocks_from_wav(wav)
        session = engine.start_live(
            chart,
            on_frame=lambda t, f, v, k: window._live_queue.put((t, f, v, k)),
            stream_factory=lambda cb: FakeStream(blocks, cb),
            db_path=tmp / "takes.db",
            trace_dir=tmp / "traces",
            keep_audio=False,
        )
        window._drain_live_queue(flush=True)
        result = session.stop()
        window._drain_live_queue(flush=True)
        total = result.score.score if result.score else None
        print(f"live total: {total:.2f}")
        window.roll.set_position(1200.0)
        window.resize(1100, 560)
        window.show()
        app.processEvents()
        pixmap = window.grab()
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        ok = pixmap.save(out_path)
        if not ok:
            raise SystemExit(f"failed to save {out_path}")
        print(f"saved {out_path} ({pixmap.width()}x{pixmap.height()})")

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
    main(
        sys.argv[1] if len(sys.argv) > 1 else "shots/live_f0_line.png",
        sys.argv[2] if len(sys.argv) > 2 else ".",
    )
