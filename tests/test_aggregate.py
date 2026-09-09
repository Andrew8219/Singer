"""Tests for singer.scoring.aggregate — aggregation (Req 18.1–18.5).

Covers:
    Property 15: golden note weighs exactly golden_weight × more.
    Phrase weight: long phrase dominates over short phrase.
    Missed note: zeros, excluded from signed error stats.
    Rap: pitch_score=None, rhythm computed, final != None.
    Zero vs None: different final scores.
    Renormalisation: implicit weight sum = 1.
    All-None notes: excluded from aggregation.
"""

from __future__ import annotations

import pytest

from singer.chart.model import Note, NoteType
from singer.scoring.aggregate import (
    PerformanceScore,
    PhraseScore,
    aggregate,
    aggregate_performance,
    aggregate_phrases,
    signed_error_stats,
)
from singer.scoring.note_score import NoteScore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

GOLDEN_WEIGHT = 2.0


def make_note(
    midi: int = 69,
    start_ms: float = 1000.0,
    end_ms: float = 1500.0,
    *,
    pitched: bool = True,
    scored: bool = True,
    golden: bool = False,
    rap: bool = False,
) -> Note:
    if not scored:
        ntype = NoteType.FREESTYLE
    elif rap:
        ntype = NoteType.GOLDEN_RAP if golden else NoteType.RAP
    elif golden:
        ntype = NoteType.GOLDEN
    else:
        ntype = NoteType.NORMAL
    return Note(
        type=ntype,
        start_beat=0,
        length_beats=1,
        pitch=midi - 60,
        text="la",
        start_ms=start_ms,
        end_ms=end_ms,
        midi=midi,
        is_scored=scored,
        is_pitched=pitched,
        weight=(end_ms - start_ms) * (GOLDEN_WEIGHT if golden else 1.0),
    )


def make_score(final: float | None = 100.0, *, signed_error: float | None = None) -> NoteScore:
    return NoteScore(
        pitch_score=final,
        rhythm_score=100.0,
        duration_score=100.0,
        stability_score=100.0,
        signed_error_cents=signed_error,
        final_score=final,
    )


# ---------------------------------------------------------------------------
# 1. Property 15: golden weight
# ---------------------------------------------------------------------------


def test_golden_weight_in_aggregation():
    """A golden note of the same duration weighs exactly golden_weight × more.

    Two-phrase performance:
    - Phrase 1: one normal note, score=80, duration=500 ms
    - Phrase 2: one golden note, score=100, duration=500 ms

    Normal weight = 500 × 1.0 = 500
    Golden weight = 500 × 2.0 = 1000
    Expected performance = (80×500 + 100×1000) / (500+1000) = 93.33...
    """
    notes1 = [make_note(start_ms=0, end_ms=500)]
    notes2 = [make_note(start_ms=500, end_ms=1000, golden=True)]
    scores1 = [make_score(80.0)]
    scores2 = [make_score(100.0)]

    perf = aggregate([scores1, scores2], [notes1, notes2])
    expected = (80.0 * 500 + 100.0 * 1000) / (500 + 1000)
    assert perf.score == pytest.approx(expected, abs=0.1)


def test_golden_note_without_golden_weight():
    """If we set golden_weight=1.0, golden notes weigh the same as normal."""
    notes1 = [make_note(start_ms=0, end_ms=500)]
    notes2 = [make_note(start_ms=500, end_ms=1000, golden=True)]
    scores1 = [make_score(80.0)]
    scores2 = [make_score(100.0)]

    perf = aggregate([scores1, scores2], [notes1, notes2], golden_weight=1.0)
    expected = (80.0 * 500 + 100.0 * 500) / (500 + 500)
    assert perf.score == pytest.approx(expected, abs=0.1)


# ---------------------------------------------------------------------------
# 2. Phrase weight: long phrase dominates
# ---------------------------------------------------------------------------


def test_long_phrase_dominates():
    """Phrase with 20 notes vs phrase with 2 notes: result closer to long."""
    # Phrase 1: 20 notes, each 100 ms, score=90
    notes_long = [make_note(start_ms=i * 100, end_ms=(i + 1) * 100) for i in range(20)]
    scores_long = [make_score(90.0) for _ in range(20)]

    # Phrase 2: 2 notes, each 100 ms, score=50
    notes_short = [make_note(start_ms=2000 + i * 100, end_ms=2000 + (i + 1) * 100) for i in range(2)]
    scores_short = [make_score(50.0) for _ in range(2)]

    perf = aggregate([scores_long, scores_short], [notes_long, notes_short])

    # Weight of long phrase = 20 × 100 = 2000
    # Weight of short phrase = 2 × 100 = 200
    # Expected = (90×2000 + 50×200) / 2200 = 86.36...
    expected = (90.0 * 2000 + 50.0 * 200) / 2200
    assert perf.score == pytest.approx(expected, abs=0.1)
    # Must be much closer to 90 than to 50
    assert perf.score > 80.0


# ---------------------------------------------------------------------------
# 3. Missed note
# ---------------------------------------------------------------------------


def test_missed_note_zeros():
    """Missed note: final_score=0.0, included in aggregation as zero."""
    notes = [make_note(start_ms=0, end_ms=500), make_note(start_ms=500, end_ms=1000)]
    scores = [make_score(0.0), make_score(100.0)]

    perf = aggregate([scores], [notes])
    # Equal weights: (0×500 + 100×500) / 1000 = 50
    assert perf.score == pytest.approx(50.0)


def test_missed_note_excluded_from_signed_error():
    """Missed note's signed_error is None → excluded from mean_signed_error."""
    notes = [
        make_note(start_ms=0, end_ms=500),
        make_note(start_ms=500, end_ms=1000),
    ]
    scores = [
        make_score(80.0, signed_error=20.0),   # sharp
        make_score(0.0, signed_error=None),     # missed
    ]

    perf = aggregate([scores], [notes])
    # Only the first note contributes to signed error
    assert perf.mean_signed_error == pytest.approx(20.0)


# ---------------------------------------------------------------------------
# 4. Rap notes
# ---------------------------------------------------------------------------


def test_rap_in_aggregation():
    """Rap: pitch_score=None, rhythm_score computed, final_score != None."""
    notes = [make_note(start_ms=0, end_ms=500, rap=True)]
    ns = NoteScore(
        pitch_score=None,
        rhythm_score=80.0,
        duration_score=100.0,
        stability_score=None,
        final_score=88.0,  # weighted: (80×0.25 + 100×0.15)/0.40 = 88.0
    )
    perf = aggregate([[ns]], [[notes[0]]])
    assert perf.score == pytest.approx(88.0)


# ---------------------------------------------------------------------------
# 5. Zero vs None in aggregation
# ---------------------------------------------------------------------------


def test_zero_vs_none_in_aggregation():
    """A note with final_score=0.0 drags the average down; None is excluded."""
    notes = [make_note(start_ms=0, end_ms=500), make_note(start_ms=500, end_ms=1000)]

    # Case A: both scores = 100
    scores_a = [make_score(100.0), make_score(100.0)]
    perf_a = aggregate([scores_a], [notes])

    # Case B: one score = 0.0, other = 100
    scores_b = [make_score(0.0), make_score(100.0)]
    perf_b = aggregate([scores_b], [notes])

    # Case C: one score = None, other = 100
    scores_c = [make_score(None), make_score(100.0)]
    perf_c = aggregate([scores_c], [notes])

    assert perf_a.score == pytest.approx(100.0)
    assert perf_b.score == pytest.approx(50.0)  # (0+100)/2
    assert perf_c.score == pytest.approx(100.0)  # None excluded
    assert perf_b.score != perf_c.score


# ---------------------------------------------------------------------------
# 6. All notes None → performance None
# ---------------------------------------------------------------------------


def test_all_none_notes():
    """If all notes have final_score=None, performance is None."""
    notes = [make_note(start_ms=0, end_ms=500)]
    scores = [make_score(None)]
    perf = aggregate([scores], [notes])
    assert perf.score is None


# ---------------------------------------------------------------------------
# 7. Freestyle excluded
# ---------------------------------------------------------------------------


def test_freestyle_excluded():
    """Freestyle notes (is_scored=False) don't participate in aggregation."""
    notes = [
        make_note(start_ms=0, end_ms=500, scored=False),  # freestyle
        make_note(start_ms=500, end_ms=1000),               # normal
    ]
    scores = [make_score(None), make_score(100.0)]
    perf = aggregate([scores], [notes])
    assert perf.score == pytest.approx(100.0)
    assert perf.n_notes_total == 1  # only the scored note


# ---------------------------------------------------------------------------
# 8. n_notes counters
# ---------------------------------------------------------------------------


def test_notes_counters():
    """n_notes_total counts scored notes; n_notes_scored counts non-None."""
    notes = [
        make_note(start_ms=0, end_ms=500),       # scored, has score
        make_note(start_ms=500, end_ms=1000),     # scored, has score
        make_note(start_ms=1000, end_ms=1500, scored=False),  # freestyle
    ]
    scores = [make_score(100.0), make_score(None), make_score(None)]
    perf = aggregate([scores], [notes])
    assert perf.n_notes_total == 2  # two scored notes
    assert perf.n_notes_scored == 1  # one has non-None score


# ---------------------------------------------------------------------------
# +. aggregate_performance must be correct when called on its own.
#
# It used to return mean_signed_error=None and zero counts, leaving aggregate()
# to patch the fields afterwards -- so a direct call handed back silently wrong
# numbers, with a `for ... : pass` loop and three notes-to-self where the
# computation belonged.
# ---------------------------------------------------------------------------


def test_aggregate_performance_is_correct_when_called_directly():
    notes = [[make_note(69, 0.0, 1000.0), make_note(71, 1000.0, 2000.0)]]
    scores = [[
        make_score(90.0, signed_error=10.0),
        make_score(70.0, signed_error=30.0),
    ]]

    phrase_scores = aggregate_phrases(scores, notes, golden_weight=GOLDEN_WEIGHT)
    direct = aggregate_performance(
        phrase_scores, notes, scores, golden_weight=GOLDEN_WEIGHT
    )
    via_entry_point = aggregate(scores, notes, golden_weight=GOLDEN_WEIGHT)

    assert direct.mean_signed_error is not None, (
        "a direct call must compute the statistics, not return a placeholder"
    )
    assert direct.mean_signed_error == pytest.approx(20.0)
    assert direct.n_notes_total == 2
    assert direct.n_notes_scored == 2
    assert direct.score == pytest.approx(via_entry_point.score)
    assert direct.mean_signed_error == pytest.approx(
        via_entry_point.mean_signed_error
    )
    assert direct.n_notes_total == via_entry_point.n_notes_total


def test_signed_error_stats_ignores_notes_without_an_error():
    """A note whose signed_error_cents is None must not pull the mean.

    This is the aggregation half of Req 11.6: missed notes and rap notes set
    that field to None at scoring time, so they have to vanish here without a
    special case for either.
    """
    notes = [[
        make_note(69, 0.0, 1000.0),
        make_note(71, 1000.0, 2000.0),
        make_note(72, 2000.0, 3000.0),
    ]]
    scores = [[
        make_score(90.0, signed_error=10.0),
        make_score(0.0, signed_error=None),    # missed
        make_score(90.0, signed_error=None),   # rap: no pitch dimension
    ]]

    mean_err, n_total, n_scored = signed_error_stats(
        scores, notes, golden_weight=GOLDEN_WEIGHT
    )
    assert mean_err == pytest.approx(10.0), (
        "only the one note with a measured error may contribute"
    )
    assert n_total == 3
    assert n_scored == 3


def test_signed_error_is_weighted_by_note_weight():
    """Long notes weigh more in the sharp/flat report, like everywhere else."""
    notes = [[make_note(69, 0.0, 3000.0), make_note(71, 3000.0, 4000.0)]]
    scores = [[
        make_score(90.0, signed_error=0.0),
        make_score(90.0, signed_error=40.0),
    ]]
    mean_err, _, _ = signed_error_stats(scores, notes, golden_weight=GOLDEN_WEIGHT)
    # 3000 ms at 0 cents against 1000 ms at 40 cents.
    assert mean_err == pytest.approx(10.0)

