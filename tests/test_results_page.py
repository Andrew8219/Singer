"""Stage 3 results page: the Qt-free parts (colours, the phrase strip)."""

from __future__ import annotations

from singer.scoring.critique import PhraseMark
from singer.ui import theme
from singer.ui.results_page import phrase_at, score_colour, strip_span


def test_score_colours():
    assert score_colour(None) == "#1c2b45"
    assert score_colour(80) == theme.SUCCESS and score_colour(79.9) == theme.ACCENT
    assert score_colour(60) == theme.ACCENT and score_colour(59) == theme.WARN
    assert score_colour(40) == theme.WARN and score_colour(39) == theme.DANGER


def test_phrase_strip_hit_test():
    marks = [PhraseMark(1000, 2000, 90), PhraseMark(3000, 4000, 50), PhraseMark(9000, 11000, None)]
    assert strip_span(marks) == (1000, 11000)
    # 1000 px wide, no margin: 0.1 px per ms from 1000 ms
    assert phrase_at(50, 1000, marks) == 0
    assert phrase_at(250, 1000, marks) == 1
    assert phrase_at(303, 1000, marks) == 1          # 3 px past the end: nearest
    assert phrase_at(600, 1000, marks) is None      # in a long gap
    assert phrase_at(950, 1000, marks) == 2
    assert phrase_at(10, 1000, []) is None
