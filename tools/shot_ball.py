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
            on_frame=lambda t, f, v: window._live_queue.put((t, f, v)),
            stream_factory=lambda cb: FakeStream(_blocks_from_wav(wav), cb),
            db_path=tmp / "takes.db",
            trace_dir=tmp / "traces",
            keep_audio=False,
        )
        window._drain_live_queue()
        session.stop()
        window._drain_live_queue()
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
        if not pixmap.save(out_path):
            raise SystemExit(f"failed to save {out_path}")
        print(f"saved {out_path} ({pixmap.width()}x{pixmap.height()})")

        from singer.ui.pianoroll import LYRIC_STRIP_PX

        geo = window.roll.geometry_model
        ball = window.roll._ball
        print(f"ball midi: {ball.midi:.2f}, opacity: {ball.opacity(2500.0):.2f}")
        roll_h = window.roll.height() - LYRIC_STRIP_PX
        bx = int(geo.cursor_x(window.roll.width()))
        by = int(geo.midi_to_y(ball.display_midi(0), roll_h))
        print(f"expected ball at ({bx}, {by})")
        img = pixmap.toImage()
        green = 0
        for y in range(max(0, by - 20), min(img.height(), by + 20)):
            for x in range(max(0, bx - 20), min(img.width(), bx + 20)):
                c = img.pixelColor(x, y)
                if c.green() > 150 and c.red() < 120 and c.blue() < 120:
                    green += 1
        print(f"green-ish pixels near ball: {green}")
        if green == 0:
            raise SystemExit("ball not visible at the expected position")


if __name__ == "__main__":
    main(
        sys.argv[1] if len(sys.argv) > 1 else "docs/ball.png",
        sys.argv[2] if len(sys.argv) > 2 else ".",
    )
