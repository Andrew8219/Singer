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
    from singer.library.demo import demo_folders

    folder = demo_folders()[0]                  # bundled demo: always in the repo
    chart = UltraStarParser.parse(folder / f"{folder.name}.txt")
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


def test_two_row_karaoke_shows_the_next_line_a_whole_line_ahead():
    """User 2026-09-27: text visible in two rows in advance.  Line i stays
    in row i % 2; a finished line's row is refilled with the line after
    next; the intro already shows the first two lines."""
    p = [_phrase([_note(1000.0 + 3000.0 * i, 2000.0 + 3000.0 * i, f"л{i}")]) for i in range(4)]
    blank = _phrase([_note(1500.0, 1600.0, " ")])
    slots = lyrics.karaoke_slots
    assert slots(p + [blank], 0.0) == (p[0], p[1], 0, 0)          # intro: both rows ready
    assert slots(p, 1500.0) == (p[0], p[1], 0, 0)                  # singing line 0
    assert slots(p, 2200.0) == (p[0], p[1], 0, 0)                  # held 300 ms after its end
    assert slots(p, 2400.0) == (p[2], p[1], 1, 1)                  # top row refilled with line 2
    assert slots(p, 4500.0) == (p[2], p[1], 1, 1)                  # singing line 1 (bottom)
    assert slots(p, 5400.0) == (p[2], p[3], 0, 2)                  # bottom refilled with line 3
    assert slots(p, 11500.0) == (p[2], p[3], None, None)           # song over: last two stay
    assert slots(p[:1], 5000.0) == (p[0], None, None, None)
    assert slots([], 0.0) == (None, None, None, None)
    # every line is on screen, in its own row, before it starts
    for i, line in enumerate(p):
        top, bottom, _a, _i = slots(p, line.start_ms - 1.0)
        assert (top, bottom)[i % 2] is line


def test_countdown_only_after_a_long_pause():
    p0 = _phrase([_note(5000.0, 6000.0, "ла")])
    p1 = _phrase([_note(6500.0, 7000.0, "ли")])        # 500 ms after p0: no countdown
    p2 = _phrase([_note(12000.0, 13000.0, "лу")])      # 5 s pause before it
    ph = [p0, p1, p2]
    cd = lyrics.countdown
    assert cd(ph, 0, 1000.0) == 0          # 4 s before the first line: not yet
    assert cd(ph, 0, 2500.0) == 3 and cd(ph, 0, 3500.0) == 2 and cd(ph, 0, 4500.0) == 1
    assert cd(ph, 0, 5000.0) == 0          # started
    assert cd(ph, 1, 6000.0) == 0          # short gap
    assert cd(ph, 2, 9500.0) == 3 and cd(ph, 2, 11900.0) == 1
    assert cd(ph, None, 0.0) == 0 and cd(ph, 7, 0.0) == 0
