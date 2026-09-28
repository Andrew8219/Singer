"""Song-screen feedback (user review, 2026-09-28): phrase-end flash, bar floor."""

from __future__ import annotations

from types import SimpleNamespace

from singer.ui.pianoroll import COLOR_BALL_IDLE, COLOR_HIT, COLOR_MISS, phrase_flash
from singer.ui.window.live_take import BAR_MIN_VISIBLE, bar_value, phrases_to_flash


def _phrases(*ends):
    return [SimpleNamespace(end_ms=float(e)) for e in ends]


def _scores(*values):
    return [SimpleNamespace(score=v) for v in values]


def test_phrase_flashes_once_after_its_window_closes():
    done: set[int] = set()
    phrases, scores = _phrases(1000, 3000), _scores(85.0, 40.0)
    assert phrases_to_flash(phrases, scores, 1100.0, 200.0, done) == []
    assert phrases_to_flash(phrases, scores, 1200.0, 200.0, done) == [(0, 85.0)]
    assert phrases_to_flash(phrases, scores, 1300.0, 200.0, done) == []
    assert phrases_to_flash(phrases, scores, 3300.0, 200.0, done) == [(1, 40.0)]


def test_unsung_and_long_past_phrases_are_not_flashed():
    done: set[int] = set()
    phrases, scores = _phrases(1000, 2000), _scores(None, 70.0)
    # a seek landed far after phrase 1: it is marked, but not flashed late
    assert phrases_to_flash(phrases, scores, 20000.0, 200.0, done) == []
    assert done == {1}


def test_flash_text_and_colour():
    assert phrase_flash(86.4) == ("✓ 86", COLOR_HIT)
    assert phrase_flash(60.0) == ("60", COLOR_BALL_IDLE)
    assert phrase_flash(20.0) == ("мимо", COLOR_MISS)


def test_panel_bar_never_invisible_for_a_nonzero_value():
    assert bar_value(None) == 0
    assert bar_value(0.0) == 0
    assert bar_value(0.5) == BAR_MIN_VISIBLE
    assert bar_value(6.0) == 60
    assert bar_value(150.0) == 1000
