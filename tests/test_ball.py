"""Tests for the 18.1 voice ball (Qt-free BallState + geometry).

The ball follows the smoothed sung pitch at the cursor.  Its vertical
must use the same formula and the same k_phrase as the line colouring:
forgetting k_phrase puts an octave-down singer's ball 12 semitones off
the note while the score stays high.
"""

from __future__ import annotations

import pytest

from singer.chart.model import Chart, Note, NoteType, Phrase
from singer.ui.geometry import PianoRollGeometry
from singer.ui.pianoroll import (
    BALL_TAIL_FRAMES,
    COLOR_BALL_IDLE,
    COLOR_BALL_SILENT,
    COLOR_HIT,
    COLOR_MISS,
    BallState,
    ball_color_for_error,
)


def _chart() -> Chart:
    note = Note(
        type=NoteType.NORMAL, start_beat=0, length_beats=4,
        pitch=9, text="ла", start_ms=1000.0, end_ms=2000.0,
        midi=69, is_scored=True, is_pitched=True, weight=1000.0,
    )
    phrase = Phrase(notes=[note], start_ms=1000.0, end_ms=2000.0)
    return Chart(
        title="T", artist="A", bpm=120.0, gap_ms=0.0, audio_file="t.mp3",
        phrases=[phrase],
    )


def test_exact_hit_lands_on_note_center():
    """440 Hz on A4 (midi 69) draws exactly at the note's y."""
    ball = BallState()
    ball.update(1500.0, 440.0, True)
    geo = PianoRollGeometry(_chart())
    assert ball.display_midi(0) == 69.0
    assert geo.midi_to_y(ball.display_midi(0), 400) == geo.midi_to_y(69, 400)


def test_octave_below_needs_k_phrase():
    """220 Hz is midi 57: with k=-12 the ball is on the note (69),
    with k=0 it sits 12 semitones away.

    Mutation guard: dropping `- k_phrase` from the ball geometry fails
    the first assertion while the score (separate code) stays high.
    """
    ball = BallState()
    ball.update(1500.0, 220.0, True)
    assert ball.midi == 57.0
    assert ball.display_midi(-12) == 69.0
    geo = PianoRollGeometry(_chart())
    row = geo.row_height(400)
    assert (
        geo.midi_to_y(ball.display_midi(0), 400) - geo.midi_to_y(69, 400)
        == 12.0 * row
    )


def test_silence_freezes_pitch_and_falls_in_stream_time():
    """voiced=False changes no coordinate; the drop runs 0 -> 1 as the
    stream (not the cursor) advances past the last voiced frame."""
    ball = BallState()
    ball.update(1500.0, 440.0, True)
    assert ball.drop_fraction() == 0.0
    ball.update(1600.0, 0.0, False)
    mid = ball.drop_fraction()
    assert mid == (1600.0 - 1500.0) / 300.0
    assert 0.0 < mid < 1.0
    ball.update(1900.0, 0.0, False)
    assert ball.drop_fraction() == 1.0
    assert ball.midi == 69.0
    # First voiced frame back restores the top at the new pitch.
    ball.update(2000.0, 523.25, True)
    assert ball.drop_fraction() == 0.0
    assert ball.midi > 69.0


def test_drop_ignores_cursor_lag():
    """A ~1 s old voiced frame with a cursor far ahead still reads fresh.

    Regression for the pinned-down ball: frames reach the UI about a
    superblock late, so cursor-relative age was 1.0 in every real take
    while the stream itself kept singing.
    """
    ball = BallState()
    for i in range(100):
        ball.update(100000.0 + i * 10.0, 440.0, True)
    # Cursor (or wall clock) 5 s ahead of the stream changes nothing.
    assert ball.drop_fraction() == 0.0


def test_fresh_ball_rests_at_the_bottom():
    """No voice ever: no coordinate, fully dropped (black, bottom)."""
    ball = BallState()
    assert ball.display_midi(0) is None
    assert ball.drop_fraction() == 1.0


def test_ball_colour_hit_close_off():
    """User, 2026-09-28: the ball is the current pitch (cyan); emerald on a
    hit, amber only when really off; cyan without glow without a note."""
    assert ball_color_for_error(5.0) == (COLOR_HIT, True)
    assert ball_color_for_error(-19.9) == (COLOR_HIT, True)
    assert ball_color_for_error(20.0) == (COLOR_BALL_IDLE, True)
    assert ball_color_for_error(-49.9) == (COLOR_BALL_IDLE, True)
    assert ball_color_for_error(50.0) == (COLOR_MISS, True)
    assert ball_color_for_error(60.0, 30.0, 100.0) == (COLOR_BALL_IDLE, True)
    assert ball_color_for_error(-100.0, 30.0, 100.0) == (COLOR_MISS, True)
    assert ball_color_for_error(None) == (COLOR_BALL_IDLE, False)


def test_silent_ball_color_is_near_black():
    """The resting ball must read as black on the dark background."""
    assert COLOR_BALL_SILENT.red() < 30
    assert COLOR_BALL_SILENT.green() < 30
    assert COLOR_BALL_SILENT.blue() < 30


def test_tail_is_bounded_by_frame_count():
    """1000 voiced frames keep at most BALL_TAIL_FRAMES trail points."""
    ball = BallState()
    for i in range(1000):
        ball.update(1000.0 + i * 10.0, 440.0, True)
    assert len(ball.tail) == BALL_TAIL_FRAMES
    assert ball.tail[0][0] > 1000.0  # oldest frames fell off the front


def test_unvoiced_frames_never_enter_the_trail():
    ball = BallState()
    ball.update(1000.0, 440.0, True)
    for i in range(1, 50):
        ball.update(1000.0 + i * 10.0, 0.0, False)
    assert len(ball.tail) == 1


def test_span_reports_sung_range_then_resets():
    """pop_span answers 'does the ball move' per log interval."""
    ball = BallState()
    assert ball.pop_span() == (None, None, 0)
    ball.update(1000.0, 440.0, True)    # 69.0
    ball.update(1010.0, 523.25, True)   # ~72.0
    ball.update(1020.0, 0.0, False)     # silence: not counted
    ball.update(1030.0, 493.88, True)   # ~71.0
    lo, hi, n = ball.pop_span()
    assert (lo, n) == (69.0, 3)
    assert hi == pytest.approx(72.0, abs=0.01)
    assert ball.pop_span() == (None, None, 0)


def test_span_ignores_silence():
    ball = BallState()
    ball.update(1000.0, 0.0, False)
    assert ball.pop_span() == (None, None, 0)
