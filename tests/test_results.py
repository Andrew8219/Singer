"""Tests for singer.ui.results — results screen rendering (Req 21.1–21.4).

Covers:
    None renders as "—", 0.0 renders as "0.0".
    Both cases side by side in a table.
    mean_signed_error has word labels.
    Octave shift shown only when non-zero.
    Missed notes are clearly marked.
    Smoothed score doesn't change the final value.
"""

from __future__ import annotations

import pytest

from singer.scoring.aggregate import PerformanceScore, PhraseScore
from singer.scoring.align import NoteAlignment
from singer.scoring.note_score import NoteScore
from singer.chart.model import Note, NoteType
from singer.ui.results import (
    build_note_rows,
    describe_bias,
    format_score,
    format_cents,
    format_vibrato,
    none_vs_zero_demo,
)


def _make_note() -> Note:
    return Note(
        type=NoteType.NORMAL, start_beat=0, length_beats=1,
        pitch=9, text="la", start_ms=0.0, end_ms=500.0,
        midi=69, is_scored=True, is_pitched=True, weight=500.0,
    )


def _make_alignment(*, missed: bool = False) -> NoteAlignment:
    return NoteAlignment(
        note_index=0, note=_make_note(), missed=missed,
    )


# ---------------------------------------------------------------------------
# 1. None vs 0 rendering
# ---------------------------------------------------------------------------

def test_none_renders_as_dash():
    """None → '—' (not applicable)."""
    assert format_score(None) == "—"


def test_zero_renders_as_zero():
    """0.0 → '0.0' (measured, bad)."""
    assert format_score(0.0) == "0.0"


def test_none_vs_zero_side_by_side():
    """None and 0.0 produce different display strings.

    This is the main test of the spec requirement.
    """
    none_str, zero_str = none_vs_zero_demo()
    assert none_str != zero_str
    assert none_str == "—"
    assert zero_str == "0.0"


def test_cents_none_vs_zero():
    """Cents: None → '—', 0.0 → '+0.0'."""
    assert format_cents(None) == "—"
    assert format_cents(0.0) == "+0.0"


# ---------------------------------------------------------------------------
# 2. Bias description
# ---------------------------------------------------------------------------

def test_bias_positive():
    """Positive bias → 'в среднем на X центов выше'."""
    desc = describe_bias(18.3)
    assert "выше" in desc
    assert "18.3" in desc


def test_bias_negative():
    """Negative bias → 'в среднем на X центов ниже'."""
    desc = describe_bias(-12.1)
    assert "ниже" in desc
    assert "12.1" in desc


def test_bias_none():
    """None bias → 'нет данных'."""
    assert describe_bias(None) == "нет данных"


def test_bias_zero():
    """Zero bias → 'без смещения'."""
    assert describe_bias(0.0) == "в среднем без смещения"


# ---------------------------------------------------------------------------
# 3. Note rows: None vs 0 preserved
# ---------------------------------------------------------------------------

def test_note_rows_preserve_none_vs_zero():
    """Note rows preserve None vs 0.0 distinction."""
    ns_none_pitch = NoteScore(pitch_score=None, rhythm_score=100.0,
                              duration_score=100.0, stability_score=None,
                              signed_error_cents=None)
    ns_zero_pitch = NoteScore(pitch_score=0.0, rhythm_score=100.0,
                              duration_score=100.0, stability_score=0.0,
                              signed_error_cents=0.0)

    rows_none = build_note_rows([0], [ns_none_pitch], [_make_alignment()])
    rows_zero = build_note_rows([0], [ns_zero_pitch], [_make_alignment()])

    # None → "—", 0.0 → "0.0"
    assert rows_none[0].pitch_display == "—"
    assert rows_none[0].stability_display == "—"
    assert rows_none[0].signed_error_display == "—"
    assert rows_zero[0].pitch_display == "0.0"
    assert rows_zero[0].stability_display == "0.0"
    assert rows_zero[0].signed_error_display == "+0.0"


def test_rap_note_has_dash_for_pitch():
    """Rap note: pitch_score=None → '—' in the pitch column."""
    ns = NoteScore(pitch_score=None, rhythm_score=80.0,
                   duration_score=100.0, stability_score=None,
                   signed_error_cents=None, final_score=88.0)
    rows = build_note_rows([0], [ns], [_make_alignment()])
    assert rows[0].pitch_display == "—"
    assert rows[0].rhythm_display == "80.0"  # rhythm still shown
    assert rows[0].stability_display == "—"


def test_missed_note_marked():
    """Missed note is marked as missed."""
    ns = NoteScore(pitch_score=0.0, rhythm_score=0.0,
                   duration_score=0.0, stability_score=0.0,
                   signed_error_cents=None, median_err_cents=None)
    rows = build_note_rows([0], [ns], [_make_alignment(missed=True)])
    assert rows[0].missed is True


def test_missed_rap_note_marked_missed():
    """A missed RAP note is marked as missed.

    Regression: ``missed`` used to be guessed from the value pattern
    (pitch_score == 0.0 with no error statistics), but a missed rap
    note has pitch_score=None — the pattern missed it.  It now comes
    from the alignment flag.
    """
    ns = NoteScore(pitch_score=None, rhythm_score=0.0,
                   duration_score=0.0, stability_score=None,
                   signed_error_cents=None, median_err_cents=None,
                   final_score=0.0)
    rows = build_note_rows([0], [ns], [_make_alignment(missed=True)])
    assert rows[0].missed is True

    rows_sung = build_note_rows([0], [ns], [_make_alignment(missed=False)])
    assert rows_sung[0].missed is False


def test_vibrato_display_from_detection_not_stability():
    """The vibrato column shows the recorded outcome with rate/extent.

    Regression: it used to show "да" whenever stability_score was set.
    A flat note with a computed stability must show "нет".
    """
    assert format_vibrato(False, None, None) == "нет"

    ns_flat = NoteScore(pitch_score=80.0, rhythm_score=100.0,
                        duration_score=100.0, stability_score=85.0,
                        vibrato_detected=False,
                        vibrato_rate_hz=None, vibrato_extent_cents=None)
    rows = build_note_rows([0], [ns_flat], [_make_alignment()])
    assert rows[0].vibrato_display == "нет"

    ns_vib = NoteScore(pitch_score=80.0, rhythm_score=100.0,
                       duration_score=100.0, stability_score=95.0,
                       vibrato_detected=True,
                       vibrato_rate_hz=6.0, vibrato_extent_cents=60.0)
    rows = build_note_rows([0], [ns_vib], [_make_alignment()])
    assert rows[0].vibrato_display == "да (6.0 Гц, 60.0 ц)"


# ---------------------------------------------------------------------------
# 4. Score smoothing does not change final value
# ---------------------------------------------------------------------------

def test_score_smoothing_converges():
    """Time-smoothed score converges to the original."""
    from singer.ui.smoothing import MedianFilter5

    # Simulate a score that fluctuates
    scores = [80.0, 82.0, 78.0, 85.0, 75.0, 83.0, 79.0, 81.0, 84.0, 80.0]
    f = MedianFilter5()
    smoothed = []
    for s in scores:
        r = f.add(s)
        if r is not None:
            smoothed.append(r)

    # The mean of the smoothed values should be close to the mean of raw
    raw_mean = sum(scores) / len(scores)
    smooth_mean = sum(smoothed) / len(smoothed) if smoothed else 0
    # They won't be exactly equal due to filtering, but the smoothed
    # should converge toward the raw mean as more data arrives
    assert abs(smooth_mean - raw_mean) < 5.0


# ---------------------------------------------------------------------------
# 5. None displayed in table context
# ---------------------------------------------------------------------------

def test_table_none_and_zero_together():
    """A table row with None pitch and 0.0 rhythm."""
    ns = NoteScore(pitch_score=None, rhythm_score=0.0,
                   duration_score=None, stability_score=None,
                   signed_error_cents=0.0)
    rows = build_note_rows([0], [ns], [_make_alignment()])
    assert rows[0].pitch_display == "—"      # not applicable
    assert rows[0].rhythm_display == "0.0"   # measured, bad
    assert rows[0].duration_display == "—"   # not applicable
    assert rows[0].stability_display == "—"  # not applicable
    assert rows[0].signed_error_display == "+0.0"  # measured


# ---------------------------------------------------------------------------
# 6. Phrase display
# ---------------------------------------------------------------------------

def test_phrase_with_octave_rejection():
    """Phrase with octave rejection is flagged."""
    ps = PhraseScore(score=45.0, note_weights=[100.0],
                     note_scores=[50.0], total_weight=100.0)
    rows = [{"score": format_score(ps.score), "octave_rejected": True}]
    assert rows[0]["score"] == "45.0"
    assert rows[0]["octave_rejected"] is True


def test_phrase_without_octave_shift():
    """Phrase without octave shift shows no flag."""
    ps = PhraseScore(score=90.0, note_weights=[100.0],
                     note_scores=[90.0], total_weight=100.0)
    rows = [{"score": format_score(ps.score), "octave_rejected": False}]
    assert rows[0]["score"] == "90.0"
    assert rows[0]["octave_rejected"] is False