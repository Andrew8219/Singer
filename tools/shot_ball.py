"""18.1 evidence: voice ball on a perfect tone, offscreen.

Same real window path as the microphone (engine -> queue -> drain ->
on_live_frame -> piano roll).  Asserts the ball disc is painted where
the geometry says it must be: cursor x, note-center y, green on pitch.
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
        chart, wav = singer.render(tmp, stem="ball")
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
        session.stop()
        window._drain_live_queue(flush=True)
        # The fake stream delivers everything upfront, so the ball sits
        # on the last sung pitch (second note, midi 72).  Park the cursor
        # inside that note: error ~0 -> green ball at the note center.
        # Stop the 60 Hz timer first: _tick would otherwise reset the
        # cursor to the (unloaded) player position.
        window.resize(1100, 560)
        window.show()
        app.processEvents()
        window.timer.stop()
        window.roll.set_position(2500.0)
        window.roll.repaint()
        app.processEvents()
        pixmap = window.grab()
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        if not pixmap.save(out_path):
            raise SystemExit(f"failed to save {out_path}")
        print(f"saved {out_path} ({pixmap.width()}x{pixmap.height()})")

        from singer.ui.pianoroll import LYRIC_STRIP_PX, GUTTER_W_PX

        ball = window.roll._ball
        print(f"ball midi: {ball.midi:.2f}, drop: {ball.drop_fraction():.2f}")
        img = pixmap.toImage()
        bx0 = int(window.roll.width() / 3) + GUTTER_W_PX - 8
        bx1 = bx0 + 16
        # The disc (r=8) leaves a tall vertical green run in its column;
        # the flat line alone leaves only a few pixels.
        best_run, red_in_column = _column_stats(img, bx0, bx1)
        print(f"ball column: longest green run={best_run}, red px={red_in_column}")
        if best_run < 12:
            raise SystemExit("ball disc not visible at the cursor column")
        if red_in_column < 300:
            raise SystemExit("red cursor line missing at its column")

        # Lag case: cursor parked past the song end, where no note is
        # active.  The hit is judged against the note sounding at the
        # ball's own (lagging) time, so the ball stays green — a
        # cursor-time lookup would paint it grey here.
        window.roll.set_position(8000.0)
        window.roll.repaint()
        app.processEvents()
        lag_path = str(Path(out_path).with_name("ball_lag.png"))
        lag = window.grab()
        if not lag.save(lag_path):
            raise SystemExit(f"failed to save {lag_path}")
        lag_run, _ = _column_stats(lag.toImage(), bx0, bx1)
        print(f"lag ball column: longest green run={lag_run}")
        if lag_run < 12:
            raise SystemExit("lagged ball lost its hit colour")


def _column_stats(img, bx0: int, bx1: int) -> tuple[int, int]:
    """Longest vertical green run + red pixels in a cursor column."""
    best_run, red_in_column = 0, 0
    for x in range(bx0, bx1):
        run = 0
        for y in range(img.height()):
            c = img.pixelColor(x, y)
            if c.green() > 150 and c.red() < 120 and c.blue() < 120:
                run += 1
                best_run = max(best_run, run)
            else:
                run = 0
            if c.red() > 150 and c.green() < 120 and c.blue() < 120:
                red_in_column += 1
    return best_run, red_in_column


if __name__ == "__main__":
    main(
        sys.argv[1] if len(sys.argv) > 1 else "shots/ball.png",
        sys.argv[2] if len(sys.argv) > 2 else ".",
    )
