"""Live pipeline flow check: silence 10 s vs tone 10 s through LiveSession.

Instrumental, no singing: a manual stream feeds 100 ms blocks into a
REAL LiveSession; frames travel session -> window queue ->
_drain_live_queue -> on_live_frame -> piano roll (the same path as the
microphone).  After each song-second the production log line is
printed: arrived / voiced / in_window / segments.

Outcome map:
  arrived=0            — LiveSession -> window link is broken;
  arrived>0, voiced=0  — gate rejects everything (too strict / wrong mic);
  voiced>0, in_window=0 — song-time vs cursor axes disagree;
  in_window>0, segments=0 — the pause gap threshold cuts the whole line.

Usage:
    .venv/Scripts/python.exe tools/diag_live_flow.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from singer.config.store import ConfigStore
from singer.engine import PerformanceEngine
from singer.ui.main_window import MainWindow
from tests.fixtures.singer import SyntheticSinger
from tests.test_live import _blocks_from_wav


class ManualStream:
    """Stream the demo drives by hand: start() replays nothing."""

    def __init__(self, on_audio_block):
        self._cb = on_audio_block

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    @property
    def stats(self) -> dict:
        return {}


def _run(label: str, window: MainWindow, chart, wav: Path, tmp: Path) -> None:
    import soundfile as sf

    blocks = _blocks_from_wav(wav)
    engine = PerformanceEngine(ConfigStore())
    session = engine.start_live(
        chart,
        on_frame=lambda t, f, v, k: window._live_queue.put((t, f, v, k)),
        stream_factory=lambda cb: ManualStream(cb),
        db_path=tmp / "takes.db",
        trace_dir=tmp / "traces",
        keep_audio=False,
    )
    # Same reset MainWindow._start_live performs (it needs a mic, so the
    # demo drives the engine directly and resets the take state by hand).
    # The queue drain matters: session.stop() flushes the tail superblock
    # straight into the sink, so a previous run's tail would otherwise
    # leak into this run's first second (94 + 63 residual frames).
    window._live_stats = {"frames": 0, "voiced": 0}
    window.roll.set_live_data([], 0)
    import queue as _queue

    try:
        while True:
            window._live_queue.get_nowait()
    except _queue.Empty:
        pass
    print(f"--- {label} ---")
    per_second = [b for b in blocks]
    idx = 0
    for s in range(1, 11):
        while idx < len(per_second) and per_second[idx][1] < s * 1000.0:
            samples, t0 = per_second[idx]
            session.push_block(samples, t0)
            idx += 1
        window._drain_live_queue(flush=True)
        window.roll.set_position(float(s * 1000))
        print(f"t={s:2d}s {window._live_flow_line()}")
    result = session.stop()
    total = result.score.score if result.score else None
    print(f"take total: {total:.2f}" if total is not None else "take total: None")


def main() -> None:
    app = QApplication([])
    MainWindow._offer_calibration_if_needed = lambda self: None  # noqa: E731
    window = MainWindow()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # Realistic texture: phrases with breath gaps, so the adaptive
        # voicing floor keeps breathing too (a flat 10 s tone pins the
        # 3 s noise window at the tone level and the gate rejects it —
        # same offline and live, see report).
        notes = [
            (0, 1500, 69), (2000, 1500, 72), (4000, 1500, 71),
            (6000, 1500, 74), (8000, 1500, 72),
        ]
        singer = SyntheticSinger.with_notes(notes).perfect()
        chart, wav = singer.render(tmp, stem="flow")
        _run("silence 10 s (zeros, notes in chart)", window, chart,
             _silenced(wav), tmp)
        _run("tone 10 s (phrases with gaps)", window, chart, wav, tmp)
    app.processEvents()


def _silenced(wav: Path) -> Path:
    """Same-length all-zeros twin of *wav* (mic open, nobody sings)."""
    import numpy as np
    import soundfile as sf

    data, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    out = wav.with_name(wav.stem + "_silence.wav")
    sf.write(str(out), np.zeros_like(data), sr, subtype="FLOAT")
    return out


if __name__ == "__main__":
    sys.exit(main())
