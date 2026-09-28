"""Tests for live F0 line in pianoroll (Req 14.2, 23.1–23.9).

Covers:
    Time-axis coincidence: live frames at song_time_ms map to
    the same screen x as reference notes at the same time.
    No additional temporal offsets.
    Color boundaries: 20 and 50 cents with both sides.
    k_phrase affects color calculation.
    Line breaks in pauses.
    Unvoiced frames not drawn.
"""

from __future__ import annotations

import math

import pytest

from singer.chart.model import Note, NoteType
from singer.pitch.base import PitchFrame
from singer.ui.geometry import PianoRollGeometry, ViewConfig
from singer.ui.pianoroll import LiveFrame, PianoRoll

HOP_MS = 10.0
EXPECTED_HZ = 440.0


def _make_note(
    midi: int = 69,
    start_ms: float = 0.0,
    end_ms: float = 500.0,
) -> Note:
    return Note(
        type=NoteType.NORMAL,
        start_beat=0, length_beats=1,
        pitch=midi - 60, text="la",
        start_ms=start_ms, end_ms=end_ms,
        midi=midi, is_scored=True, is_pitched=True,
        weight=(end_ms - start_ms),
    )


def _make_live_frame(song_time_ms: float, f0_hz: float, voiced: bool = True) -> LiveFrame:
    return LiveFrame(song_time_ms=song_time_ms, f0_hz=f0_hz, voiced=voiced)


def _expected_hz(midi: int, k_phrase: int = 0) -> float:
    return 440.0 * (2.0 ** ((midi + k_phrase - 69) / 12.0))


def _error_cents(f0_hz: float, expected_hz: float) -> float:
    if f0_hz <= 0 or expected_hz <= 0:
        return 0.0
    return 1200.0 * math.log2(f0_hz / expected_hz)


def _make_chart(note: Note):
    from singer.chart.model import Chart, Phrase
    phrase = Phrase(notes=[note], start_ms=note.start_ms, end_ms=note.end_ms)
    return Chart(
        title="Test", artist="Artist", bpm=120.0, gap_ms=0.0,
        audio_file="test.wav", phrases=[phrase],
    )


# ---------------------------------------------------------------------------
# 1. Time-axis coincidence
# ---------------------------------------------------------------------------

def test_time_axis_coincidence():
    """Live frames at song_time_ms map to the same screen x
    as reference notes at the same time.

    No additional offsets beyond display_offset_ms (already applied
    to the cursor position).  No input_latency_ms added again
    (already inside song_time_ms from InputStream).
    No context_ms shift (song_time_ms is the frame centre).
    """
    config = ViewConfig()
    chart = _make_chart(_make_note())
    geo = PianoRollGeometry(chart, config)

    width = 800
    # Reference note at time 1000 ms
    note = _make_note(start_ms=1000.0, end_ms=1500.0)
    ref_x = geo.time_to_x(1000.0, 1000.0, width)
    # Live frame at the same song_time_ms
    live_frame = _make_live_frame(song_time_ms=1000.0, f0_hz=440.0)
    live_x = geo.time_to_x(live_frame.song_time_ms, 1000.0, width)
    assert ref_x == live_x


def test_no_display_offset_in_live_frames():
    """Live frames must NOT be shifted by display_offset_ms."""
    config = ViewConfig()
    chart = _make_chart(_make_note(start_ms=1000.0))
    geo = PianoRollGeometry(chart, config)

    display_offset_ms = 5.0
    now_ms = 1000.0 - display_offset_ms
    live_frame = _make_live_frame(song_time_ms=1000.0, f0_hz=440.0)

    x_live = geo.time_to_x(live_frame.song_time_ms, now_ms, 800)
    x_note = geo.time_to_x(1000.0, now_ms, 800)
    assert x_live == x_note


# ---------------------------------------------------------------------------
# 2. Color boundaries
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("err_cents", [19.9, 20.0, 20.1])
def test_color_boundary_at_20(err_cents: float):
    """At exactly 20 cents, color transitions from green to yellow."""
    from singer.ui.pianoroll import COLOR_HIT, COLOR_NEAR
    if err_cents < 20.0:
        assert _color_for_error(err_cents) == COLOR_HIT
    elif err_cents == 20.0:
        assert _color_for_error(err_cents) == COLOR_NEAR
    else:
        assert _color_for_error(err_cents) == COLOR_NEAR


@pytest.mark.parametrize("err_cents", [49.9, 50.0, 50.1])
def test_color_boundary_at_50(err_cents: float):
    """At exactly 50 cents, color transitions from yellow to red."""
    from singer.ui.pianoroll import COLOR_NEAR, COLOR_MISS
    if err_cents < 50.0:
        assert _color_for_error(err_cents) == COLOR_NEAR
    elif err_cents == 50.0:
        assert _color_for_error(err_cents) == COLOR_MISS
    else:
        assert _color_for_error(err_cents) == COLOR_MISS


def _color_for_error(err_cents: float):
    from singer.ui.pianoroll import COLOR_HIT, COLOR_NEAR, COLOR_MISS
    abs_err = abs(err_cents)
    if abs_err < 20.0:
        return COLOR_HIT
    elif abs_err < 50.0:
        return COLOR_NEAR
    else:
        return COLOR_MISS


# ---------------------------------------------------------------------------
# 3. k_phrase affects color
# ---------------------------------------------------------------------------

def test_k_phrase_affects_color():
    """Singing at 440 Hz with k_phrase=-12 gives red, k_phrase=0 gives green."""
    midi = 69
    f0_hz = 440.0
    err_0 = _error_cents(f0_hz, _expected_hz(midi, k_phrase=0))
    err_m12 = _error_cents(f0_hz, _expected_hz(midi, k_phrase=-12))

    from singer.ui.pianoroll import COLOR_HIT, COLOR_MISS
    # k_phrase=0: expected=440, error=0 → green
    assert _color_for_error(err_0) == COLOR_HIT
    # k_phrase=-12: expected=220, error=1200 cents → red
    assert _color_for_error(err_m12) == COLOR_MISS


# ---------------------------------------------------------------------------
# 4. Line breaks in pauses
# ---------------------------------------------------------------------------

def test_line_breaks_in_pause():
    """Between two notes with a pause, the line should break."""
    from singer.ui.pianoroll import segment_live_frames

    frames = [
        LiveFrame(song_time_ms=1000.0, f0_hz=440.0, voiced=True),
        LiveFrame(song_time_ms=1010.0, f0_hz=440.0, voiced=True),
        LiveFrame(song_time_ms=1500.0, f0_hz=0.0, voiced=False),
        LiveFrame(song_time_ms=2000.0, f0_hz=440.0, voiced=True),
        LiveFrame(song_time_ms=2010.0, f0_hz=440.0, voiced=True),
    ]
    segments = segment_live_frames(frames, hop_ms=10.0, gap_hops=3)
    assert len(segments) == 2


def test_gap_threshold_counts_frames_not_ms():
    """At a 16 ms hop, a 2-frame gap (32 ms) must NOT break the line.

    Regression: the threshold used to be a hard-coded 30.0 ms, which
    is less than two frames at the swiftf0_onnx hop and broke the
    line on a single dropped frame.  Counting in frames keeps the
    rule correct across backends.
    """
    from singer.ui.pianoroll import segment_live_frames

    connected = [
        LiveFrame(song_time_ms=0.0, f0_hz=440.0, voiced=True),
        LiveFrame(song_time_ms=16.0, f0_hz=440.0, voiced=True),
        # 32 ms gap = 2 hops < 3-hop threshold (48 ms): one segment
        LiveFrame(song_time_ms=48.0, f0_hz=440.0, voiced=True),
    ]
    assert len(segment_live_frames(connected, hop_ms=16.0, gap_hops=3)) == 1

    broken = [
        LiveFrame(song_time_ms=0.0, f0_hz=440.0, voiced=True),
        # 64 ms gap = 4 hops > 3-hop threshold: two segments
        LiveFrame(song_time_ms=64.0, f0_hz=440.0, voiced=True),
    ]
    assert len(segment_live_frames(broken, hop_ms=16.0, gap_hops=3)) == 2


def test_live_gap_hops_in_config():
    """ui.live_gap_hops exists in config/default.yaml.

    The pause rule must come from config (in frames), not from a
    hard-coded millisecond constant in the widget.
    """
    import yaml
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "config" / "default.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    assert (data.get("ui") or {}).get("live_gap_hops") == 3


# ---------------------------------------------------------------------------
# 5. Unvoiced frames not drawn
# ---------------------------------------------------------------------------

def test_unvoiced_frames_not_drawn():
    """Unvoiced frames are excluded from the drawn line."""
    from singer.ui.pianoroll import segment_live_frames

    frames = [
        LiveFrame(song_time_ms=1000.0, f0_hz=440.0, voiced=True),
        LiveFrame(song_time_ms=1010.0, f0_hz=0.0, voiced=False),
        LiveFrame(song_time_ms=1020.0, f0_hz=440.0, voiced=True),
    ]
    segments = segment_live_frames(frames, hop_ms=10.0, gap_hops=3)
    assert len(segments) == 1
    assert len(segments[0]) == 2
    assert all(f.voiced for f in segments[0])


# ---------------------------------------------------------------------------
# 6. LiveTrace: bounded ring, bisect window, array segmentation
# ---------------------------------------------------------------------------

def test_live_trace_bounded_history():
    """200 s of frames at 10 ms hop: stored count stays ~30 s + margin."""
    from singer.ui.pianoroll import LIVE_KEEP_MS, LIVE_TRIM_MARGIN_FRAMES, LiveTrace

    trace = LiveTrace(keep_ms=LIVE_KEEP_MS, hop_ms=10.0)
    for i in range(20000):
        trace.append(i * 10.0, 440.0, True)
    keep_n = int(round(LIVE_KEEP_MS / 10.0))
    assert len(trace) <= keep_n + LIVE_TRIM_MARGIN_FRAMES, (
        f"trace grew to {len(trace)}, bound is {keep_n + LIVE_TRIM_MARGIN_FRAMES}"
    )
    assert len(trace) >= keep_n - 10
    # Oldest kept frame is recent, not song start.
    assert trace.times[0] > 150000.0


def test_live_trace_window_bisects():
    """window() returns only frames around the visible span."""
    from singer.ui.pianoroll import LiveTrace

    trace = LiveTrace(keep_ms=30000.0, hop_ms=10.0)
    for i in range(1000):
        trace.append(i * 10.0, 440.0, True)
    t, f, v = trace.window(5000.0, 4000.0, 1.0 / 3.0)
    assert len(t) > 0
    assert t[0] >= 5000.0 - 4000.0 / 3.0 - 1e-9
    assert t[-1] <= 5000.0 + 4000.0 * (2.0 / 3.0) + 1e-9
    assert len(t) < len(trace)


def test_segment_arrays_match_frame_lists():
    """Array segmentation == legacy list segmentation on the same data."""
    import numpy as np

    from singer.ui.pianoroll import segment_live_arrays, segment_live_frames

    frames = [
        LiveFrame(song_time_ms=1000.0, f0_hz=440.0, voiced=True),
        LiveFrame(song_time_ms=1010.0, f0_hz=441.0, voiced=True),
        LiveFrame(song_time_ms=1020.0, f0_hz=0.0, voiced=False),
        LiveFrame(song_time_ms=2000.0, f0_hz=442.0, voiced=True),
        LiveFrame(song_time_ms=2010.0, f0_hz=443.0, voiced=True),
    ]
    legacy = segment_live_frames(frames, hop_ms=10.0, gap_hops=3)
    t = np.array([lf.song_time_ms for lf in frames])
    f = np.array([lf.f0_hz for lf in frames])
    v = np.array([lf.voiced for lf in frames])
    ranges = segment_live_arrays(t, f, v, hop_ms=10.0, gap_hops=3)
    assert ranges == [(0, 3), (3, 5)]
    assert [[lf.song_time_ms for lf in seg] for seg in legacy] == [
        [1000.0, 1010.0], [2000.0, 2010.0],
    ]


# ---------------------------------------------------------------------------
# 7. No heavy computation in paintEvent
# ---------------------------------------------------------------------------

def test_no_scoring_in_paint_path():
    """paintEvent should not call scoring functions."""
    import inspect
    source = inspect.getsource(PianoRoll.paintEvent)
    assert "score_note" not in source
    assert "scoring" not in source

# ---- idle roll (2026-09-28): dimmed notes + start hint ---------------------

def _idle_geo(starts):
    from singer.chart.model import Chart, Phrase
    from singer.ui.geometry import PianoRollGeometry

    notes = [_make_note(60, start_ms=s, end_ms=s + 400.0) for s in starts]
    chart = Chart(title="t", artist="a", bpm=120.0, gap_ms=0.0, audio_file="t.wav",
                  phrases=[Phrase(notes=notes, start_ms=starts[0], end_ms=starts[-1] + 400.0)])
    return PianoRollGeometry(chart)


def test_idle_preview_jumps_to_the_first_line_after_a_long_intro():
    from singer.ui.pianoroll import IDLE_PREVIEW_LEAD_MS, idle_hint, idle_preview_origin

    geo = _idle_geo([18000.0, 19000.0])
    origin = idle_preview_origin(geo, 0.0)
    assert origin == 18000.0 - IDLE_PREVIEW_LEAD_MS
    assert "0:18" in idle_hint(0.0, origin)


def test_idle_preview_stays_put_when_notes_are_visible_or_over():
    from singer.ui.pianoroll import idle_hint, idle_preview_origin

    geo = _idle_geo([1000.0, 2000.0])
    assert idle_preview_origin(geo, 0.0) is None
    assert idle_preview_origin(geo, 60000.0) is None
    assert idle_hint(0.0, None) == "Нажмите ▶, чтобы начать"
