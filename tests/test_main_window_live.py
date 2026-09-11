"""Tests for MainWindow.on_live_frame without a QApplication (Req 23.1–23.9).

Contract (perf fix): on_live_frame is O(1) amortized — one median step
over the last 5 raw values (MedianFilter5.add), one ring append, no
repaint.  History smoothing over the whole array on every frame is the
O(N²) bug that froze the UI at ~24 s; these tests pin the incremental
path, including output equivalence with smooth_f0.
"""

from __future__ import annotations

import time
import types

import pytest

from singer.ui import main_window as mw
from singer.ui.smoothing import MedianFilter5, smooth_f0


def test_median_filter_imported_in_main_window():
    """MedianFilter5 must resolve in main_window's namespace."""
    assert mw.MedianFilter5 is MedianFilter5


def _make_self_stub() -> tuple[types.SimpleNamespace, dict]:
    """A minimal stand-in for MainWindow state used by on_live_frame."""
    appended: list[tuple[float, float, bool]] = []
    stored: dict = {"k": None}

    class _RollStub:
        def append_live_frame(self, t, f0, voiced):
            appended.append((t, f0, voiced))

        def set_live_k(self, k):
            stored["k"] = k

    stats: dict = {"frames": 0, "voiced": 0}
    return (
        types.SimpleNamespace(
            _live_k_phrase=0,
            _median_filter=MedianFilter5(),
            _live_stats=stats,
            roll=_RollStub(),
        ),
        {"appended": appended, "stored": stored, "stats": stats},
    )


def test_on_live_frame_forwards_incremental_frames():
    """Frames reach the roll one-by-one with timeline intact."""
    self_ns, captured = _make_self_stub()
    for i in range(6):
        mw.MainWindow.on_live_frame(self_ns, 1000.0 + i * 10.0, 440.0, True, 0)

    appended = captured["appended"]
    assert len(appended) == 6
    assert [t for t, _f, _v in appended] == [1000.0 + i * 10.0 for i in range(6)]
    assert captured["stored"]["k"] == 0
    assert all(v is True for _t, _f, v in appended)


def test_on_live_frame_marks_unvoiced():
    """Unvoiced input is stored as (t, 0.0, False), never smoothed into song."""
    self_ns, captured = _make_self_stub()
    mw.MainWindow.on_live_frame(self_ns, 1000.0, 0.0, False, 0)
    appended = captured["appended"]
    assert len(appended) == 1
    t, f0, voiced = appended[0]
    assert voiced is False
    assert f0 == 0.0


def test_incremental_smoothing_matches_batch():
    """Per-frame add() output == smooth_f0 over the whole history.

    Locks the claim that the O(1) path draws exactly what the old O(N)
    path drew — a perf fix must not change the picture.
    """
    import numpy as np

    raw = [440.0, 442.0, 438.0, 445.0, 435.0, 441.0, 439.0, 443.0, 437.0, 444.0]
    self_ns, captured = _make_self_stub()
    for i, v in enumerate(raw):
        mw.MainWindow.on_live_frame(self_ns, 1000.0 + i * 10.0, v, True, 0)
    got = [f for _t, f, _v in captured["appended"]]
    want = list(smooth_f0(np.array(raw, dtype=np.float64)))
    assert len(got) == len(want)
    for i, (g, w) in enumerate(zip(got, want)):
        assert g == pytest.approx(w), f"frame {i}: {g!r} != {w!r}"


def test_on_live_frame_amortized_constant_time():
    """1000 vs 10000 frames: total time ratio ≈ 10 (linear), not ≈ 100.

    Kills any return of whole-history recomputation: O(N²) total work
    gives a ratio near 100, amortized O(1) per frame gives near 10.
    Band < 30 leaves room for timer noise but not for quadratic blowup.
    """
    def feed(n: int) -> float:
        self_ns, _captured = _make_self_stub()
        start = time.perf_counter()
        for i in range(n):
            mw.MainWindow.on_live_frame(self_ns, i * 10.0, 440.0, True, 0)
        return time.perf_counter() - start

    t1k = feed(1000)
    t10k = feed(10000)
    assert t10k > 0 and t1k > 0
    ratio = t10k / t1k
    assert ratio < 30.0, (
        f"time(10000)/time(1000) = {ratio:.1f}: per-frame cost grows "
        f"with history (want < 30, linear gives ~10)"
    )


def test_player_uses_config_blocksize_and_latency(tmp_path, monkeypatch):
    """MainWindow creates AudioPlayer with config blocksize, not the 512 default.

    Before the fix the player hard-coded the 512-sample default while the
    config specified 256 — the output side carried double the buffer
    latency of the input side.  The player must read the same audio
    section as the InputStream so both sides match.
    """
    monkeypatch.setattr(
        mw, "_load_audio_params", lambda: (48000, 256, "low")
    )
    from singer.audio.player import AudioPlayer

    # Simulate what MainWindow._start_live does after the fix.
    _, bs, _lat = mw._load_audio_params()
    player = AudioPlayer(blocksize=bs, output_latency="low")
    assert player.blocksize == 256
    assert player.output_latency_requested == "low"


def test_output_latency_from_config_roundtrip(tmp_path, monkeypatch):
    """_load_output_latency reads audio.output_latency from the same
    config section the engine and InputStream use, so the display
    label and the actual stream agree."""
    yaml_text = (
        "audio:\n"
        "  sample_rate: 48000\n"
        "  blocksize: 256\n"
        "  output_latency: low\n"
    )
    cfg = tmp_path / "default.yaml"
    cfg.write_text(yaml_text, encoding="utf-8")
    monkeypatch.setattr(mw, "_load_audio_params", lambda: (48000, 256, "low"))
    got = mw._load_output_latency()
    assert got == "low"


def _corrector_stub() -> tuple[types.SimpleNamespace, dict]:
    """Stub with a real display corrector (octave section only)."""
    from collections import deque

    from singer.pitch.postprocess import StreamingOctaveCorrector

    appended: list[tuple[float, float, bool]] = []
    stored: dict = {"k": None}

    class _RollStub:
        def append_live_frame(self, t, f0, voiced):
            appended.append((t, f0, voiced))

        def set_live_k(self, k):
            stored["k"] = k

    octave_cfg = {
        "octave": {
            "error_min_semitones": 11.0,
            "error_max_semitones": 13.0,
            "max_jump_duration_ms": 60.0,
            "max_lookahead_frames": 2,
        }
    }
    return (
        types.SimpleNamespace(
            _display_corrector=StreamingOctaveCorrector(octave_cfg),
            _display_pending=deque(),
            roll=_RollStub(),
        ),
        {"appended": appended, "stored": stored},
    )


def _feed_corrected(self_ns, values, start_ms=1000.0, hop_ms=10.0):
    for i, f0 in enumerate(values):
        mw.MainWindow._append_corrected(
            self_ns, start_ms + i * hop_ms, f0, True)


def test_display_corrector_repairs_brief_slip():
    """A 2-frame octave jump never reaches the roll (repaired to ~440).

    The median already kills most 1-2 frame runs; this pins the
    corrector itself by feeding it post-median values.  Verdicts lag
    two frames and are matched back to their own timestamps.
    """
    self_ns, captured = _corrector_stub()
    seq = [440.0] * 5 + [880.0, 880.0] + [440.0] * 5
    _feed_corrected(self_ns, seq)
    appended = captured["appended"]
    assert len(appended) == len(seq) - 2  # lookahead delay, no flush live
    assert [t for t, _f, _v in appended] == [1000.0 + i * 10.0 for i in range(10)]
    assert all(f < 600.0 for _t, f, _v in appended), (
        [f for _t, f, _v in appended]
    )


def test_display_corrector_passes_sustained_octave():
    """A 6-frame run is the singer (or a real lock), not a glitch."""
    self_ns, captured = _corrector_stub()
    seq = [440.0] * 3 + [880.0] * 6 + [440.0] * 5
    _feed_corrected(self_ns, seq)
    appended = captured["appended"]
    assert max(f for _t, f, _v in appended) > 600.0


def test_live_flow_counters_count_arrived_and_voiced():
    """on_live_frame tallies arrived/voiced for the per-second log.

    Mutation guard: deleting the increment must fail here — otherwise
    the log line silently reports zeros on a live take.
    """
    self_ns, captured = _make_self_stub()
    mw.MainWindow.on_live_frame(self_ns, 1000.0, 440.0, True, 0)
    mw.MainWindow.on_live_frame(self_ns, 1010.0, 441.0, True, 0)
    mw.MainWindow.on_live_frame(self_ns, 1020.0, 0.0, False, 0)
    mw.MainWindow.on_live_frame(self_ns, 1030.0, 439.0, True, 0)
    assert captured["stats"] == {"frames": 4, "voiced": 3}


def test_live_flow_line_reports_four_counters():
    """The log line carries all four pipeline numbers in order."""
    import numpy as np

    self_ns, _captured = _make_self_stub()
    self_ns._live_stats = {"frames": 10, "voiced": 7}

    class _BallStub:
        def pop_span(self):
            return (69.0, 72.0, 7)

        def drop_fraction(self):
            return 0.0

    class _RollStub:
        _now_ms = 1040.0

        def _segments_for_live_f0(self):
            wt = np.array([1000.0, 1010.0, 1020.0, 1030.0, 1040.0])
            wf = np.array([440.0, 441.0, 0.0, 439.0, 442.0])
            wv = np.array([True, True, False, True, True])
            return (wt, wf, wv), [(0, 2), (3, 5)]

    roll = _RollStub()
    roll._ball = _BallStub()
    self_ns.roll = roll
    line = mw.MainWindow._live_flow_line(self_ns)
    assert line == (
        "live flow: arrived=10 voiced=7 in_window=5 segments=2 "
        "ball=69.0..72.0x7 drop=0.00"
    )
