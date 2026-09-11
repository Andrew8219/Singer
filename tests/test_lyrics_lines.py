"""Tests for task 18.2 lyric lines (Qt-free, in singer/ui/lyrics.py).

The widget used to draw every syllable as its own time-positioned cell.
Now a chart phrase is one centered line, the next phrase below it, with
a time-interpolated karaoke fill.  Syllable timing still comes from the
notes — only the presentation changes.
"""

from __future__ import annotations

from pathlib import Path

from singer.chart.model import Note, NoteType, Phrase
from singer.chart.ultrastar import UltraStarParser
from singer.ui import lyrics
from singer.ui.lyrics import (
    layout_lyric_lines,
    lyric_lines,
    phrase_fill,
    split_visual_lines,
)


def _note(start_ms: float, end_ms: float, text: str) -> Note:
    return Note(
        type=NoteType.NORMAL, start_beat=0, length_beats=1,
        pitch=9, text=text, start_ms=start_ms, end_ms=end_ms,
        midi=69, is_scored=True, is_pitched=True, weight=end_ms - start_ms,
    )


def _phrase(notes: list[Note]) -> Phrase:
    return Phrase(
        notes=notes,
        start_ms=min(n.start_ms for n in notes),
        end_ms=max(n.end_ms for n in notes),
    )


def test_phrase_text_has_no_double_spaces_on_real_chart():
    """Syllables join with "".join — a " " join would double every gap.

    Mutation guard: rebuilding Phrase.text with " ".join must fail here.
    """
    path = (
        Path(__file__).parent / "fixtures" / "charts"
        / "Alessia Cara - How Far Ill Go_Alessia Cara - How Far I'll Go.txt"
    )
    chart = UltraStarParser.parse(path)
    multi = [p for p in chart.phrases if len(p.notes) > 3]
    assert multi, "fixture has no multi-note phrases"
    assert any(" " in p.text for p in multi), "no spaced line in fixture"
    for p in chart.phrases:
        assert "  " not in p.text, f"double space in {p.text!r}"


def test_fill_monotonic_interpolated_and_complete():
    """Fill grows through time, interpolates inside a syllable, ends at 1."""
    phrase = _phrase([_note(1000.0, 1500.0, "ла"), _note(1500.0, 2500.0, " лей")])
    assert phrase_fill(phrase, 500.0) == 0.0
    assert phrase_fill(phrase, 1000.0) == 0.0
    mid = phrase_fill(phrase, 1250.0)
    assert 0.0 < mid < 1.0, f"no interpolation inside the syllable: {mid}"
    assert mid == 1.0 / 6.0  # half of "ла" (2 chars) out of 6
    assert phrase_fill(phrase, 1500.0) == 2.0 / 6.0
    assert phrase_fill(phrase, 3000.0) == 1.0
    assert phrase_fill(phrase, 99999.0) == 1.0
    prev = 0.0
    for t in range(900, 2600, 37):
        cur = phrase_fill(phrase, float(t))
        assert cur >= prev, f"fill went backwards at {t} ms"
        prev = cur


def test_line_switch_current_then_next():
    """During p1 show (p1, p2); p2 takes over in its lead window."""
    p1 = _phrase([_note(1000.0, 2000.0, "ла")])
    p2 = _phrase([_note(3000.0, 4000.0, "лу")])
    p3 = _phrase([_note(5000.0, 6000.0, "ли")])
    phrases = [p1, p2, p3]
    assert lyric_lines(phrases, 1500.0) == (p1, p2)
    # Far gap: last ended line stays, next waits below.
    assert lyric_lines(phrases, 2500.0) == (p1, p2)
    # Lead window (400 ms): p2 is already the current line (preview).
    assert lyric_lines(phrases, 2700.0) == (p2, p3)
    assert lyric_lines(phrases, 3500.0) == (p2, p3)
    assert lyric_lines(phrases, 7000.0) == (p3, None)
    assert lyric_lines([], 1000.0) == (None, None)


def test_long_line_shrinks_then_wraps():
    """Wide line fits at 22 pt; narrower shrinks; hopeless wraps in two."""
    text = "hello world test line"
    measure = lambda t, pt: len(t) * pt * 0.6  # noqa: E731
    lines, pt = layout_lyric_lines(text, 300.0, measure)
    assert (lines, pt) == ([text], 22)
    lines, pt = layout_lyric_lines(text, 200.0, measure)
    assert lines == [text] and pt < 22
    lines, pt = layout_lyric_lines(text, 50.0, measure)
    assert pt == lyrics.LINE_FONT_MIN_PT
    assert lines == ["hello world", "test line"]
    assert split_visual_lines("oneword") == ["oneword"]
