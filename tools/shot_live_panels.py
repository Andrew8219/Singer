"""18.3 evidence: live score label + four tiles, offscreen.

Drives a fake-stream take halfway (one of two notes closed), runs the
production panel update, grabs the window.  Asserts the score label and
every tile show a number, not a dash.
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
    MainWindow._offer_calibration_if_needed = lambda self: None  # noqa: E731
    window = MainWindow()
    singer = SyntheticSinger.with_notes(
        [(500, 1500, 69), (2000, 1500, 72)]
    ).perfect()
    with tempfile.TemporaryDirectory(dir=tmp_dir) as td:
        tmp = Path(td)
        chart, wav = singer.render(tmp, stem="panels")
        window.chart = chart
        window.roll.set_chart(chart)
        engine = PerformanceEngine(ConfigStore())
        session = engine.start_live(
            chart,
            on_frame=lambda t, f, v, k: window._live_queue.put((t, f, v, k)),
            stream_factory=lambda cb: FakeStream(_blocks_from_wav(wav), cb),
            db_path=tmp / "takes.db",
            trace_dir=tmp / "traces",
            keep_audio=False,
        )
        window._drain_live_queue(flush=True)
        # Mid-take: notes are (start, duration): first ends 2000
        # (window closes 2150), second ends 3500.  At 2300 the first is
        # scored and the second still waits.
        window._live_session = session
        window._live_clock = lambda: 2300.0  # noqa: E731
        window.timer.stop()
        window._update_live_score()
        # The recompute runs on a worker thread (freeze fix): wait for
        # it, then let a second update drain the inbox into the panels.
        import time as _time

        for _ in range(200):
            if not window._live_score_busy and not window._live_score_inbox.empty():
                break
            _time.sleep(0.05)
        window._update_live_score()
        session.stop()
        window._live_session = None
        window.roll.set_position(2300.0)
        window.resize(1100, 640)
        window.show()
        app.processEvents()
        pixmap = window.grab()
        if not pixmap.save(out_path):
            raise SystemExit(f"failed to save {out_path}")
        print(f"saved {out_path} ({pixmap.width()}x{pixmap.height()})")

        score = window.score_label.text()
        tiles = {k: lab.text() for k, lab in window._tile_labels.items()}
        print(f"score label: {score!r}")
        for k, text in tiles.items():
            print(f"tile {k}: {text!r}")
        assert any(ch.isdigit() for ch in score), "score label shows no number"
        assert set(tiles) == {"pitch", "stability", "rhythm", "duration"}
        assert all(any(ch.isdigit() for ch in t) for t in tiles.values()), (
            "a tile shows no number"
        )


if __name__ == "__main__":
    main(
        sys.argv[1] if len(sys.argv) > 1 else "docs/live_panels.png",
        sys.argv[2] if len(sys.argv) > 2 else ".",
    )
