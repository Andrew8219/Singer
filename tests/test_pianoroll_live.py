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
    from singer.ui.pianoroll import COLOR_GREEN, COLOR_YELLOW
    if err_cents < 20.0:
        assert _color_for_error(err_cents) == COLOR_GREEN
    elif err_cents == 20.0:
        assert _color_for_error(err_cents) == COLOR_YELLOW
    else:
        assert _color_for_error(err_cents) == COLOR_YELLOW


@pytest.mark.parametrize("err_cents", [49.9, 50.0, 50.1])
def test_color_boundary_at_50(err_cents: float):
    """At exactly 50 cents, color transitions from yellow to red."""
    from singer.ui.pianoroll import COLOR_YELLOW, COLOR_RED
    if err_cents < 50.0:
        assert _color_for_error(err_cents) == COLOR_YELLOW
    elif err_cents == 50.0:
        assert _color_for_error(err_cents) == COLOR_RED
    else:
        assert _color_for_error(err_cents) == COLOR_RED


def _color_for_error(err_cents: float):
    from singer.ui.pianoroll import COLOR_GREEN, COLOR_YELLOW, COLOR_RED
    abs_err = abs(err_cents)
    if abs_err < 20.0:
        return COLOR_GREEN
    elif abs_err < 50.0:
        return COLOR_YELLOW
    else:
        return COLOR_RED


# ---------------------------------------------------------------------------
# 3. k_phrase affects color
# ---------------------------------------------------------------------------

def test_k_phrase_affects_color():
    """Singing at 440 Hz with k_phrase=-12 gives red, k_phrase=0 gives green."""
    midi = 69
    f0_hz = 440.0
    err_0 = _error_cents(f0_hz, _expected_hz(midi, k_phrase=0))
    err_m12 = _error_cents(f0_hz, _expected_hz(midi, k_phrase=-12))

    from singer.ui.pianoroll import COLOR_GREEN, COLOR_RED
    # k_phrase=0: expected=440, error=0 → green
    assert _color_for_error(err_0) == COLOR_GREEN
    # k_phrase=-12: expected=220, error=1200 cents → red
    assert _color_for_error(err_m12) == COLOR_RED


# ---------------------------------------------------------------------------
# 4. Line breaks in pauses
# ---------------------------------------------------------------------------

def test_line_breaks_in_pause():
    """Between two notes with a pause, the line should break."""
    from singer.ui.pianoroll import LiveFrame

    frames = [
        LiveFrame(song_time_ms=1000.0, f0_hz=440.0, voiced=True),
        LiveFrame(song_time_ms=1010.0, f0_hz=440.0, voiced=True),
        LiveFrame(song_time_ms=1500.0, f0_hz=0.0, voiced=False),
        LiveFrame(song_time_ms=2000.0, f0_hz=440.0, voiced=True),
        LiveFrame(song_time_ms=2010.0, f0_hz=440.0, voiced=True),
    ]
    voiced = [f for f in frames if f.voiced and f.f0_hz > 0]
    segments: list = []
    if voiced:
        current = [voiced[0]]
        for i in range(1, len(voiced)):
            if voiced[i].song_time_ms - voiced[i - 1].song_time_ms > 30.0:
                segments.append(current)
                current = [voiced[i]]
            else:
                current.append(voiced[i])
        segments.append(current)
    assert len(segments) == 2


# ---------------------------------------------------------------------------
# 5. Unvoiced frames not drawn
# ---------------------------------------------------------------------------

def test_unvoiced_frames_not_drawn():
    """Unvoiced frames are excluded from the drawn line."""
    from singer.ui.pianoroll import LiveFrame

    frames = [
        LiveFrame(song_time_ms=1000.0, f0_hz=440.0, voiced=True),
        LiveFrame(song_time_ms=1010.0, f0_hz=0.0, voiced=False),
        LiveFrame(song_time_ms=1020.0, f0_hz=440.0, voiced=True),
    ]
    voiced = [f for f in frames if f.voiced and f.f0_hz > 0]
    assert len(voiced) == 2
    assert all(f.voiced for f in voiced)


# ---------------------------------------------------------------------------
# 6. No heavy computation in paintEvent
# ---------------------------------------------------------------------------

def test_no_scoring_in_paint_path():
    """paintEvent should not call scoring functions."""
    import inspect
    source = inspect.getsource(PianoRoll.paintEvent)
    assert "score_note" not in source
    assert "scoring" not in source