"""Tests for piano-roll geometry (no Qt, no display required)."""

import pytest

from singer.chart.model import Chart, Note, NoteType, Phrase
from singer.ui.geometry import PianoRollGeometry, ViewConfig


def make_note(start_beat, length, pitch, text=" la", beat_ms=125.0, gap_ms=0.0):
    start_ms = gap_ms + start_beat * beat_ms
    end_ms = gap_ms + (start_beat + length) * beat_ms
    return Note(
        type=NoteType.NORMAL, start_beat=start_beat, length_beats=length,
        pitch=pitch, text=text, start_ms=start_ms, end_ms=end_ms, midi=pitch + 60,
        is_scored=True, is_pitched=True, weight=end_ms - start_ms,
    )


def make_chart(notes_per_phrase=((0, 4, 0), (4, 4, 2), (8, 4, 4))):
    notes = [make_note(*n) for n in notes_per_phrase]
    phrase = Phrase(notes=notes, start_ms=notes[0].start_ms, end_ms=notes[-1].end_ms)
    return Chart(title="T", artist="A", bpm=120.0, gap_ms=0.0,
                 audio_file="t.mp3", phrases=[phrase])


def test_cursor_sits_at_one_third():
    geo = PianoRollGeometry(make_chart())
    assert abs(geo.cursor_x(900) - 300.0) < 1e-9


def test_now_maps_to_cursor_x():
    """The current moment must land exactly on the cursor line."""
    geo = PianoRollGeometry(make_chart())
    for now in (0.0, 137.5, 4000.0, 91234.0):
        assert abs(geo.time_to_x(now, now, 900) - geo.cursor_x(900)) < 1e-9


def test_time_axis_is_linear_and_forward():
    geo = PianoRollGeometry(make_chart(), ViewConfig(window_ms=4000.0))
    now = 10_000.0
    x_now = geo.time_to_x(now, now, 800)
    x_later = geo.time_to_x(now + 1000.0, now, 800)
    assert x_later > x_now
    # one quarter of a 4 s window is one quarter of the width
    assert abs((x_later - x_now) - 200.0) < 1e-9


def test_higher_pitch_is_higher_on_screen():
    geo = PianoRollGeometry(make_chart())
    assert geo.midi_to_y(72, 400) < geo.midi_to_y(60, 400)


def test_pitch_range_has_a_minimum_span():
    """A one-note chart must not be zoomed to a single pixel row."""
    chart = make_chart(((0, 4, 0),))
    geo = PianoRollGeometry(chart, ViewConfig(min_semitone_span=24))
    assert geo.midi_hi - geo.midi_lo >= 24


def test_visible_notes_window():
    chart = make_chart(tuple((i * 4, 4, i % 5) for i in range(200)))
    geo = PianoRollGeometry(chart, ViewConfig(window_ms=4000.0))
    now = 10_000.0
    left, right = geo.window_bounds(now)
    visible = geo.visible_notes(now)
    assert visible, "expected some notes in view"
    for note in visible:
        assert note.end_ms >= left and note.start_ms <= right
    # nothing outside the window sneaks in
    outside = [n for n in geo.notes if n.end_ms < left or n.start_ms > right]
    for note in outside:
        assert note not in visible


def test_long_note_started_before_window_is_still_visible():
    chart = make_chart(((0, 200, 0),))          # 25 s long note
    geo = PianoRollGeometry(chart, ViewConfig(window_ms=4000.0))
    assert geo.visible_notes(10_000.0), "sustained note must stay on screen"


def test_active_note_matches_span():
    geo = PianoRollGeometry(make_chart())
    assert geo.active_note(-1.0) is None
    assert geo.active_note(100.0).start_beat == 0
    assert geo.active_note(600.0).start_beat == 4
    assert geo.active_note(99_999.0) is None


def test_phrase_text_concatenates_without_extra_spaces():
    """Leading spaces carry the word boundary; joining with ' ' would double it."""
    notes = [make_note(0, 4, 0, "На"), make_note(4, 4, 2, "до"), make_note(8, 4, 4, " мною")]
    phrase = Phrase(notes=notes, start_ms=0.0, end_ms=1500.0)
    assert phrase.text == "Надо мною"


def _two_phrase_chart():
    p1_notes = [make_note(0, 4, 0, "ла"), make_note(4, 4, 2, "лей")]
    p2_notes = [make_note(16, 4, 4, "лу"), make_note(20, 4, 5, "ли")]
    p1 = Phrase(notes=p1_notes, start_ms=0.0, end_ms=1000.0)
    p2 = Phrase(notes=p2_notes, start_ms=2000.0, end_ms=3000.0)
    return Chart(title="T", artist="A", bpm=120.0, gap_ms=0.0,
                 audio_file="t.mp3", phrases=[p1, p2])


def test_phrase_at_returns_containing_phrase():
    """Inside a phrase span → that phrase (lyric line reads it whole)."""
    geo = PianoRollGeometry(_two_phrase_chart())
    assert [n.text for n in geo.phrase_at(100.0).notes] == ["ла", "лей"]
    assert [n.text for n in geo.phrase_at(2500.0).notes] == ["лу", "ли"]


def test_phrase_at_returns_next_phrase_in_gap():
    """Between phrases → the upcoming one, so the eye reads ahead."""
    geo = PianoRollGeometry(_two_phrase_chart())
    assert [n.text for n in geo.phrase_at(1500.0).notes] == ["лу", "ли"]


def test_phrase_at_none_when_no_phrases():
    """Empty chart → None (lyric painter draws nothing)."""
    chart = Chart(title="T", artist="A", bpm=120.0, gap_ms=0.0,
                  audio_file="t.mp3", phrases=[])
    assert PianoRollGeometry(chart).phrase_at(1000.0) is None


def test_lyric_font_constants_grew():
    """Item 8: phrase syllables 15 pt, active syllable 20 pt bold."""
    from singer.ui.pianoroll import LYRIC_ACTIVE_FONT_PT, LYRIC_FONT_PT, LYRIC_STRIP_PX
    assert LYRIC_FONT_PT >= 14
    assert LYRIC_ACTIVE_FONT_PT > LYRIC_FONT_PT
    assert LYRIC_STRIP_PX >= 60
