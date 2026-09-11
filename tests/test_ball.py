"""Tests for the 18.1 voice ball (Qt-free BallState + geometry).

The ball follows the smoothed sung pitch at the cursor.  Its vertical
must use the same formula and the same k_phrase as the line colouring:
forgetting k_phrase puts an octave-down singer's ball 12 semitones off
the note while the score stays high.
"""

from __future__ import annotations

from singer.chart.model import Chart, Note, NoteType, Phrase
from singer.ui.geometry import PianoRollGeometry
from singer.ui.pianoroll import BALL_TAIL_FRAMES, BallState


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


def test_silence_freezes_and_fades():
    """voiced=False changes no coordinate; opacity decays to zero."""
    ball = BallState()
    ball.update(1500.0, 440.0, True)
    ball.update(1600.0, 0.0, False)
    ball.update(1700.0, 0.0, False)
    assert ball.midi == 69.0
    assert ball.opacity(1500.0) == 1.0
    mid = ball.opacity(1600.0)
    assert 0.0 < mid < 1.0
    assert ball.opacity(1700.0) == 0.0
    # First voiced frame back restores full opacity at the new pitch.
    ball.update(1800.0, 523.25, True)
    assert ball.opacity(1800.0) == 1.0
    assert ball.midi > 69.0


def test_fresh_ball_is_invisible():
    ball = BallState()
    assert ball.display_midi(0) is None
    assert ball.opacity(99999.0) == 0.0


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
