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
    sink: list[tuple[float, float, bool, int]] = []
    session = engine.start_live(
        chart,
        on_frame=lambda t, f, v, k: sink.append((t, f, v, k)),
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
    times = [t for t, _f, _v, _k in sink]
    assert all(b > a for a, b in zip(times, times[1:])), "sink times not increasing"
    assert all(isinstance(v, bool) for _t, _f, v, _k in sink), "voiced flag not bool"
    assert all(isinstance(k, int) for _t, _f, _v, k in sink), "k_phrase not int"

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
        on_frame=lambda t, f, v, k: trace.append(t, f, v),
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


def _k_chart():
    """Four one-note phrases; P2 is a silent rest line.

    P1 500-1100 (midi 69), P2 1500-1900 (midi 69, silence),
    P3 2300-2900 (midi 69), P4 3300-3900 (midi 69).  Windows close at
    note end + 150 ms tol_post.
    """
    from singer.chart.model import Chart, Note, NoteType, Phrase

    def note(start_ms, midi=69):
        return Note(
            type=NoteType.NORMAL, start_beat=0, length_beats=1,
            pitch=midi - 60, text="la", start_ms=start_ms,
            end_ms=start_ms + 600.0, midi=midi,
            is_scored=True, is_pitched=True, weight=600.0,
        )

    phrases = []
    for start in (500.0, 1500.0, 2300.0, 3300.0):
        notes = [note(start)]
        phrases.append(Phrase(notes=notes, start_ms=start, end_ms=start + 600.0))
    return Chart(title="K", artist="T", bpm=120.0, gap_ms=0.0,
                 audio_file="k.wav", phrases=phrases)


def _k_wav(tmp_path):
    """440 Hz over P1, silence over P2, 220 Hz over P3+P4 (10 ms-exact)."""
    import numpy as np
    import soundfile as sf

    sr = 16000
    n = int(4.2 * sr)
    audio = np.zeros(n, dtype=np.float32)

    def tone(f0, start_ms, end_ms):
        i0, i1 = int(start_ms * sr / 1000), int(end_ms * sr / 1000)
        t = np.arange(i1 - i0, dtype=np.float64) / sr
        audio[i0:i1] = (0.5 * np.sin(2.0 * np.pi * f0 * t)).astype(np.float32)

    tone(440.0, 500.0, 1100.0)
    tone(220.0, 2300.0, 2900.0)
    tone(220.0, 3300.0, 3900.0)
    path = tmp_path / "k.wav"
    sf.write(str(path), audio, sr, subtype="FLOAT")
    return path


def _start_k_session(tmp_path):
    chart = _k_chart()
    wav = _k_wav(tmp_path)
    engine = PerformanceEngine(ConfigStore())
    sink: list[tuple[float, float, bool, int]] = []
    session = engine.start_live(
        chart,
        on_frame=lambda t, f, v, k: sink.append((t, f, v, k)),
        stream_factory=lambda cb: FakeStream(_blocks_from_wav(wav), cb),
        db_path=tmp_path / "takes.db",
        trace_dir=tmp_path / "traces",
        keep_audio=False,
    )
    return session, sink


def test_live_k_tracks_phrases_with_one_phrase_lag(tmp_path):
    """Committed k rides the sink; the sung phrase shows its predecessor.

    P1 (own octave) shows the initial 0 throughout.  P2 is silent, so it
    carries 0 through.  P3 (octave down) still shows 0 — its own -12
    commits only at its window close.  P4 shows -12 for every frame.
    """
    session, sink = _start_k_session(tmp_path)
    assert len(sink) > 100

    def ks_in(lo_ms, hi_ms):
        return {k for t, _f, _v, k in sink if lo_ms < t <= hi_ms}

    assert ks_in(0.0, 1250.0) == {0}
    assert ks_in(1250.0, 3050.0) == {0}
    assert ks_in(3050.0, 100000.0) == {-12}
    session.stop()


def test_live_k_converges_to_offline_normalizer(tmp_path):
    """Live commits equal the offline normalizer run over the same frames.

    Same constructor, same phrase order, same frames: per-phrase k must
    match, including the transparent (None) silent phrase.  This is the
    proof the live k is not a parallel approximation.
    """
    from singer.engine import _make_phrase_normalizer

    session, sink = _start_k_session(tmp_path)
    session.stop()
    cfg = ConfigStore().default
    normalizer = _make_phrase_normalizer(cfg)
    normalizer.reset()
    # Phrase windows, same bounds the session uses (tol from config).
    tol_pre = float(cfg["window"]["tol_pre_ms"])
    tol_post = float(cfg["window"]["tol_post_ms"])
    offline_ks = []
    for phrase in session._chart.phrases:
        window = [f for f in session._raw
                  if phrase.start_ms - tol_pre <= f.song_time_ms
                  <= phrase.end_ms + tol_post]
        offline_ks.append(normalizer.process_phrase(phrase, window).k_semitones)
    assert offline_ks == [0, None, -12, -12]
    # P4 frames display P3's committed k — the convergence, live.
    p4 = [k for t, _f, _v, k in sink if 3150.0 < t <= 4050.0]
    assert p4 and all(k == offline_ks[2] for k in p4)


def test_live_double_stop_raises(tmp_path):
    """Second stop() raises — no silent second DB row."""
    from singer.storage.db import PerformanceDB

    _singer, _chart, _wav, _sink, session = _start_live_session(tmp_path)
    session.stop()
    with pytest.raises(RuntimeError, match="twice"):
        session.stop()
    with PerformanceDB(tmp_path / "takes.db") as db:
        assert len(db.get_last_n(10)) == 1


def test_stop_unsaved_scores_like_stop_and_writes_nothing(tmp_path):
    """Practice attempts (2026-09-28): the same score as stop(), bit for
    bit, but no DB row, no trace, no WAV."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _s, _c, _w, _sink, saved = _start_live_session(tmp_path / "a", keep_audio=True)
    reference = saved.stop()
    _s, _c, _w, _sink, practice = _start_live_session(tmp_path / "b", keep_audio=True)
    perf, note_rows = practice.stop_unsaved()
    assert perf.score == reference.score.score
    assert len(note_rows) == len(reference.note_rows)
    assert not (tmp_path / "b" / "takes.db").exists()
    assert not (tmp_path / "b" / "traces").exists()
    with pytest.raises(RuntimeError, match="twice"):
        practice.stop()


def test_stop_unsaved_keep_limits_the_scored_notes(tmp_path):
    _s, chart, _w, _sink, session = _start_live_session(tmp_path)
    notes = chart.phrases[0].notes
    assert len(notes) == 2
    first = notes[0]
    perf, _rows = session.stop_unsaved(keep=lambda n: n is first)
    assert perf.n_notes_scored == 1


# ---------------------------------------------------------------------------
# Task 21A — superblock size: latency goes down, results do not move.
# ---------------------------------------------------------------------------

_SIZES = (16000, 4096, 2048, 1184)  # 1184 = frame_len + hop, the floor


def _run_live_with_size(tmp_path, size: int, *, block_samples: int = _BLOCK_SAMPLES):
    """One perfect take through start_live with live.superblock_samples=size."""
    import soundfile as sf

    singer = SyntheticSinger.with_notes(LIVE_NOTES).perfect()
    chart, wav = singer.render(tmp_path, stem=f"sz{size}")
    data, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    mono = data.mean(axis=1) if data.shape[1] > 1 else data.ravel()
    blocks = [
        (mono[i:i + block_samples], 1000.0 * i / sr)
        for i in range(0, len(mono), block_samples)
    ]
    store = ConfigStore()
    store.default["live"]["superblock_samples"] = int(size)
    engine = PerformanceEngine(store)
    sink: list[tuple[float, float, bool, int]] = []
    # (audio pushed so far in ms, newest frame time at that moment)
    progress: list[tuple[float, float | None]] = []

    class _TrackingStream(FakeStream):
        def start(self) -> None:
            self.started = True
            for samples, t0 in self._blocks:
                self._cb(samples, t0)
                end_ms = t0 + 1000.0 * len(samples) / sr
                progress.append((end_ms, sink[-1][0] if sink else None))

    session = engine.start_live(
        chart,
        on_frame=lambda t, f, v, k: sink.append((t, f, v, k)),
        stream_factory=lambda cb: _TrackingStream(blocks, cb),
        db_path=tmp_path / f"takes{size}.db",
        trace_dir=tmp_path / f"traces{size}",
        keep_audio=False,
    )
    result = session.stop()
    return singer, chart, wav, sink, progress, result


@pytest.mark.parametrize("size", _SIZES)
def test_superblock_size_keeps_live_equal_to_offline(tmp_path, size):
    """Any superblock size: live stop() total == offline total, bitwise."""
    singer, chart, wav, _sink, _progress, result = _run_live_with_size(tmp_path, size)
    offline_total = singer.run_offline(wav, chart).score.score
    assert result.score.score == offline_total, (
        f"size={size}: live={result.score.score!r} vs offline={offline_total!r}"
    )


def test_superblock_size_does_not_change_frames(tmp_path):
    """The frame grid is independent of the superblock: same frames, same k."""
    sinks = {}
    for size in _SIZES:
        sub = tmp_path / str(size)
        sub.mkdir()
        _s, _c, _w, sink, _p, _r = _run_live_with_size(sub, size)
        sinks[size] = sink
    ref = sinks[16000]
    for size, sink in sinks.items():
        assert sink == ref, f"size={size}: forwarded frames differ from 16000"


def _max_delivery_lag_ms(progress) -> float:
    """Worst gap between audio pushed and the newest frame forwarded."""
    lags = [end - newest for end, newest in progress if newest is not None]
    assert lags, "no frame was ever forwarded"
    return max(lags)


def test_default_superblock_delivers_frames_within_budget(tmp_path):
    """Default config: a sung frame reaches the sink ~0.1 s after capture.

    Pushed in 5 ms blocks (the real InputStream grain).  Budget =
    new audio per emit (60 ms at 2048) + half window (32 ms) + one hop
    + one block, rounded up to 120 ms.  The old hardcoded 16000 measures
    ~960 ms here — reverting it kills this test.
    """
    store = ConfigStore()
    size = int(store.default["live"]["superblock_samples"])
    _s, _c, _w, _sink, progress, _r = _run_live_with_size(
        tmp_path, size, block_samples=80)
    assert _max_delivery_lag_ms(progress) <= 120.0


def test_old_superblock_had_one_second_delivery_lag(tmp_path):
    """Documents the defect 21A fixes (and that the probe can see it).

    ~0.84 s on this short take (one full 930 ms emit cycle plus the half
    window, minus where the take ends); the bound only has to separate
    it clearly from the 120 ms budget above.
    """
    _s, _c, _w, _sink, progress, _r = _run_live_with_size(
        tmp_path, 16000, block_samples=80)
    assert _max_delivery_lag_ms(progress) >= 700.0
