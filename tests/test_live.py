"""Task 15.1 commit 4 — live mode without hardware.

Covers, with a fake stream (no sounddevice, no microphone):
* start_live streams gated pitch frames to the sink with increasing
  song_time_ms while blocks arrive;
* session.stop() scores the collected frames through the same phases as
  run_offline and persists (DB row + trace);
* live stop on yin (memoryless backend) matches the offline total;
* double stop() raises instead of writing a second DB row.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from singer.config.store import ConfigStore
from singer.engine import PerformanceEngine

from tests.fixtures.singer import SyntheticSinger


LIVE_NOTES: list[tuple[float, float, int]] = [
    (500, 600, 60),       # C4
    (1200, 600, 64),      # E4
]

_BLOCK_SAMPLES = 1600  # 100 ms @ 16 kHz


class FakeStream:
    """Synchronous stand-in for InputStream: replays blocks on start()."""

    def __init__(
        self,
        blocks: list[tuple[Any, float]],
        on_audio_block: Any,
    ) -> None:
        self._blocks = blocks
        self._cb = on_audio_block
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True
        for samples, t0 in self._blocks:
            self._cb(samples, t0)

    def stop(self) -> None:
        self.stopped = True

    @property
    def stats(self) -> dict[str, int]:
        return {"driver_xruns": 0, "ring_buffer_dropped": 0}


def _blocks_from_wav(wav: Path) -> list[tuple[Any, float]]:
    """Slice a 16 kHz mono WAV into (block, song_time_first_ms) pairs."""
    import soundfile as sf

    data, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    assert sr == 16000, sr
    mono = data.mean(axis=1) if data.shape[1] > 1 else data.ravel()
    out = []
    for i in range(0, len(mono), _BLOCK_SAMPLES):
        chunk = mono[i:i + _BLOCK_SAMPLES]
        out.append((chunk, 1000.0 * i / sr))
    return out


def _start_live_session(tmp_path: Path, *, keep_audio: bool = False):
    singer = SyntheticSinger.with_notes(LIVE_NOTES).perfect()
    chart, wav = singer.render(tmp_path, stem="live")
    blocks = _blocks_from_wav(wav)
    engine = PerformanceEngine(ConfigStore())
    sink: list[tuple[float, float, bool]] = []
    session = engine.start_live(
        chart,
        on_frame=lambda t, f, v: sink.append((t, f, v)),
        stream_factory=lambda cb: FakeStream(blocks, cb),
        db_path=tmp_path / "takes.db",
        trace_dir=tmp_path / "traces",
        keep_audio=keep_audio,
    )
    return singer, chart, wav, sink, session


def test_live_streams_frames_then_scores_on_stop(tmp_path):
    """Frames flow to the sink live; stop() returns a persisted result."""
    from singer.storage.db import PerformanceDB
    from singer.storage.traces import load_trace

    _singer, chart, _wav, sink, session = _start_live_session(tmp_path)
    assert session._stream.started
    assert len(sink) > 10, "no live frames reached the sink"
    times = [t for t, _f, _v in sink]
    assert all(b > a for a, b in zip(times, times[1:])), "sink times not increasing"
    assert all(isinstance(v, bool) for _t, _f, v in sink), "voiced flag not bool"

    result = session.stop()
    assert session._stream.stopped
    assert result.score.score is not None and result.score.score > 0
    assert result.db_id is not None and result.trace_path is not None

    with PerformanceDB(tmp_path / "takes.db") as db:
        takes = db.get_by_chart_hash(result.chart_hash)
        assert len(takes) == 1
        assert takes[0]["total_score"] == pytest.approx(result.score.score)
    trace = load_trace(result.trace_path)
    assert len(trace["f0_hz"]) > 0
    assert trace["backend"] == "yin"


def test_live_stop_matches_offline_total(tmp_path):
    """yin is memoryless: block-wise live scoring == whole-signal offline."""
    singer, chart, wav, _sink, session = _start_live_session(tmp_path)
    live_total = session.stop().score.score
    offline_total = singer.run_offline(wav, chart).score.score
    assert live_total is not None and offline_total is not None
    assert live_total == offline_total, (
        f"live={live_total!r} vs offline={offline_total!r}"
    )


def test_live_frames_land_in_display_trace(tmp_path):
    """Delivery (item 7): session frames reach a LiveTrace like the roll's.

    Same sink contract main_window uses (sink → trace.append): after a
    live take, the visible-window slice at a note time is non-empty and
    segments into a drawable voiced range.  Catches frames lost between
    LiveSession and the piano roll.
    """
    from singer.ui.pianoroll import LiveTrace, segment_live_arrays

    trace = LiveTrace(keep_ms=30000.0, hop_ms=10.0)
    singer = SyntheticSinger.with_notes(LIVE_NOTES).perfect()
    chart, wav = singer.render(tmp_path, stem="delivery")
    blocks = _blocks_from_wav(wav)
    engine = PerformanceEngine(ConfigStore())
    session = engine.start_live(
        chart,
        on_frame=lambda t, f, v: trace.append(t, f, v),
        stream_factory=lambda cb: FakeStream(blocks, cb),
        db_path=tmp_path / "takes.db",
        trace_dir=tmp_path / "traces",
        keep_audio=False,
    )
    result = session.stop()
    assert result.score.score is not None and result.score.score > 0
    assert len(trace) > 100, "frames lost between session and display trace"
    t, f, v = trace.window(800.0, 4000.0, 1.0 / 3.0)
    assert len(t) > 0, "visible window empty although frames were delivered"
    ranges = segment_live_arrays(t, f, v, hop_ms=10.0, gap_hops=3)
    assert len(ranges) >= 1, "no drawable voiced segment in the window"


def test_live_double_stop_raises(tmp_path):
    """Second stop() raises — no silent second DB row."""
    from singer.storage.db import PerformanceDB

    _singer, _chart, _wav, _sink, session = _start_live_session(tmp_path)
    session.stop()
    with pytest.raises(RuntimeError, match="twice"):
        session.stop()
    with PerformanceDB(tmp_path / "takes.db") as db:
        assert len(db.get_last_n(10)) == 1
