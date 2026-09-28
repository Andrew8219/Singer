"""Shown lyric lines (2026-09-24): '~' hidden, verse-long phrases cut.

Field video: an UltraSinger chart with 46 syllables in one phrase kept the
same karaoke line on screen for ~16 s, and melisma notes showed as
"Го~~ри".  Display only — chart phrases, timing and scoring untouched.
"""

from __future__ import annotations

from singer.chart.model import Note, NoteType, Phrase
from singer.ui import lyrics


def _n(text, start, dur=200):
    return Note(type=NoteType.NORMAL, start_beat=0, length_beats=1, pitch=0,
                text=text, start_ms=start, end_ms=start + dur, midi=60,
                is_scored=True, is_pitched=True, weight=dur)


def _phrase(items):
    notes = [_n(t, s) for t, s in items]
    return Phrase(notes=notes, start_ms=notes[0].start_ms, end_ms=notes[-1].end_ms)


def test_tilde_is_hidden():
    p = _phrase([("Го", 0), ("~", 200), ("~", 400), ("ри ", 600), ("о", 800), ("но ", 1000)])
    shown = lyrics.display_phrases([p])
    assert [s.text for s in shown] == ["Гори оно "]


def test_long_phrase_is_cut_at_word_starts_trailing_space_style():
    # UltraSinger style: the word gap is a TRAILING space.
    words = ["один ", "два ", "три ", "четыре ", "пять ", "шесть ", "семь "]
    p = _phrase([(w, i * 300) for i, w in enumerate(words)])
    shown = lyrics.display_phrases([p], max_chars=12)
    texts = [s.text for s in shown]
    assert "".join(texts) == "".join(words)          # nothing lost or split
    assert all(len(t) <= 12 for t in texts)
    assert len(texts) > 1


def test_leading_space_style_and_no_mid_word_cut():
    p = _phrase([("Ми", 0), ("ра", 200), (" мир", 400), (" у", 600), ("лиц", 800)])
    shown = lyrics.display_phrases([p], max_chars=4)
    assert [s.text for s in shown] == ["Мира", "мир", "улиц"]


def test_pause_starts_a_new_line():
    p = _phrase([("раз ", 0), ("два ", 300), ("три ", 3000)])
    shown = lyrics.display_phrases([p], max_chars=100, break_gap_ms=1200)
    assert [s.text for s in shown] == ["раз два ", "три "]
    assert shown[1].start_ms == 3000


def test_lines_never_merge_across_chart_phrases_and_keep_timing():
    a = _phrase([("а ", 0), ("б ", 200)])
    b = _phrase([("в ", 1000)])
    shown = lyrics.display_phrases([a, b])
    assert [s.text for s in shown] == ["а б ", "в "]
    assert (shown[0].start_ms, shown[0].end_ms) == (0, 400)
    assert lyrics.phrase_fill(shown[0], 300) > 0.0


def test_chart_phrases_are_not_modified():
    p = _phrase([("Го", 0), ("~", 200)])
    lyrics.display_phrases([p])
    assert p.notes[1].text == "~"


def test_wipe_boundary_follows_real_glyph_widths():
    """Proportional font: the wipe must stop at the sung letters, not at
    (sung chars / all chars) of the line width."""
    widths = {"ш": 20.0, "i": 4.0, " ": 6.0}

    def measure(t):
        return sum(widths.get(c, 10.0) for c in t)

    text = "шшi i"
    assert lyrics.sung_width_px(text, 0.0, measure) == 0.0
    assert lyrics.sung_width_px(text, 2.0, measure) == 40.0          # "шш"
    assert lyrics.sung_width_px(text, 2.5, measure) == 42.0          # half of "i"
    assert lyrics.sung_width_px(text, 5.0, measure) == measure(text)
    assert lyrics.sung_width_px(text, 99.0, measure) == measure(text)
    prev = -1.0
    for k in range(0, 51):
        cur = lyrics.sung_width_px(text, k / 10.0, measure)
        assert cur >= prev
        prev = cur


def test_word_progress_per_word():
    from singer.chart.model import Note, NoteType, Phrase

    def n(t, s, e):
        return Note(type=NoteType.NORMAL, start_beat=0, length_beats=1, pitch=0, text=t,
                    start_ms=s, end_ms=e, midi=60, is_scored=True, is_pitched=True,
                    weight=float(e - s))

    notes = [n("Вре", 0, 100), n("мен", 100, 200), n("но", 200, 300),
             n(" всё", 400, 600), n(" прой", 700, 800), n("дёт", 800, 1000)]
    ph = Phrase(notes=notes, start_ms=0, end_ms=1000)
    assert [w for w, _n in lyrics.phrase_words(ph)] == ["Временно", "всё", "пройдёт"]
    wp = lyrics.word_progress(ph, 150)
    assert [w for w, _f in wp] == ["Временно", "всё", "пройдёт"]
    assert 0.3 < wp[0][1] < 0.7 and wp[1][1] == 0.0 and wp[2][1] == 0.0
    wp = lyrics.word_progress(ph, 500)
    assert wp[0][1] == 1.0 and wp[1][1] == 0.5 and wp[2][1] == 0.0
    assert [f for _w, f in lyrics.word_progress(ph, 5000)] == [1.0, 1.0, 1.0]
    # trailing-space style (UltraSinger) splits the same way
    t = [n("Вре", 0, 100), n("менно ", 100, 300), n("всё", 400, 600)]
    assert [w for w, _n in lyrics.phrase_words(Phrase(notes=t, start_ms=0, end_ms=600))] == [
        "Временно", "всё"]
