"""Aggregation of note and phrase scores (Req 18.1–18.5).

Combines per-note ``NoteScore`` objects into phrase-level and
performance-level scores using weighted averaging.

**Weighting rules:**

- Note weight = ``duration_ms × type_weight`` where ``type_weight`` =
  ``golden_weight`` for GOLDEN / GOLDEN_RAP, else 1.0.
- Phrase score = weighted mean of its notes' ``final_score`` values.
- Performance score = weighted mean of phrase scores, where each phrase's
  weight equals the sum of its notes' weights.

**Renormalisation (Req 18.5):**

- Notes with ``final_score = None`` are excluded from aggregation (not
  replaced with 0).
- Phrase scores are computed only from notes with non-None scores.
- Performance score is computed only from phrases with non-None scores.
- If a phrase has no scorable notes, its score is ``None`` and it does not
  participate in the performance average.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from singer.chart.model import Note, NoteType
from singer.scoring.note_score import NoteScore


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class PhraseScore:
    """Aggregated score for one phrase."""

    score: float | None
    """Weighted mean of note scores.  ``None`` when no note has a score."""

    note_weights: list[float] = field(default_factory=list)
    """Individual note weights (for inspection)."""

    note_scores: list[float | None] = field(default_factory=list)
    """Individual note final_score values (for inspection)."""

    total_weight: float = 0.0
    """Sum of weights for notes that contributed to the score."""

    octave_offset: int | None = None
    """Transpose k in semitones from the engine (18.4 display).

    Attached by ``PerformanceEngine`` after aggregation — the aggregator
    itself never sees transposition.  ``None`` means no valid frames
    (transparent empty phrase); shown only when non-zero.
    """

    octave_rejected: bool = False
    """The argmin octave was refused by the accept gate (18.4 display)."""


@dataclass
class PerformanceScore:
    """Aggregated score for the entire performance."""

    score: float | None
    """Weighted mean of phrase scores.  ``None`` when no phrase has a score."""

    phrase_scores: list[PhraseScore] = field(default_factory=list)
    """Per-phrase breakdown."""

    note_scores: list[NoteScore] = field(default_factory=list)
    """Per-note breakdown (flat list across all phrases)."""

    total_weight: float = 0.0
    """Sum of weights for phrases that contributed to the score."""

    mean_signed_error: float | None = None
    """Weighted mean of ``signed_error_cents`` across all pitched, non-missed
    notes.  ``None`` when no note contributes a signed error."""

    n_notes_total: int = 0
    """Total number of scored notes (excluding freestyle)."""

    n_notes_scored: int = 0
    """Notes with a non-None final_score."""

    dimension_means: dict[str, float | None] = field(default_factory=dict)
    """Weighted mean per scored dimension (``pitch``/``rhythm``/
    ``duration``/``stability``), same weights as the total.  The 18.3
    live tiles read this field — never a parallel computation."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _type_weight(note: Note, golden_weight: float = 2.0) -> float:
    """Weight multiplier based on note type."""
    if note.type in (NoteType.GOLDEN, NoteType.GOLDEN_RAP):
        return golden_weight
    return 1.0


def _weighted_mean(values: list[float], weights: list[float]) -> float | None:
    """Weighted mean, returning ``None`` when the weight sum is zero."""
    total = sum(weights)
    if total <= 0:
        return None
    return sum(v * w for v, w in zip(values, weights)) / total


#: Dimension fields every live tile reads.  Exactly these four — the
#: engine scores no others, so the UI must show no others either
#: (no "breath", no duplicate "intonation").
DIMENSION_FIELDS = ("pitch", "rhythm", "duration", "stability")


def dimension_means(
    phrase_note_scores: list[list[NoteScore]],
    phrase_notes: list[list[Note]],
    *,
    golden_weight: float = 2.0,
) -> dict[str, float | None]:
    """Weighted mean per scored dimension, same weights as aggregation.

    Note weight = ``duration_ms × type_weight``; notes whose dimension is
    ``None`` (rap pitch, short-note stability, missed notes) are excluded,
    never zero-filled — the same renormalisation as :func:`aggregate`.
    The live tiles read these values, so the panels can never show a
    dimension the scorer did not compute.
    """
    out: dict[str, float | None] = {}
    for dim in DIMENSION_FIELDS:
        values: list[float] = []
        weights: list[float] = []
        for note_scores, notes in zip(phrase_note_scores, phrase_notes):
            for ns, note in zip(note_scores, notes):
                if not note.is_scored:
                    continue
                value = getattr(ns, f"{dim}_score")
                if value is None:
                    continue
                values.append(value)
                weights.append(
                    (note.end_ms - note.start_ms) * _type_weight(note, golden_weight)
                )
        out[dim] = _weighted_mean(values, weights)
    return out


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def aggregate_phrases(
    phrase_note_scores: list[list[NoteScore]],
    phrase_notes: list[list[Note]],
    *,
    golden_weight: float = 2.0,
) -> list[PhraseScore]:
    """Compute a ``PhraseScore`` for each phrase.

    Parameters
    ----------
    phrase_note_scores : list of lists
        ``phrase_note_scores[i][j]`` is the ``NoteScore`` for the j-th note
        of the i-th phrase.
    phrase_notes : list of lists
        ``phrase_notes[i][j]`` is the ``Note`` object for the same note.
    golden_weight : float
        Weight multiplier for GOLDEN / GOLDEN_RAP notes.
    """
    results: list[PhraseScore] = []

    for note_scores, notes in zip(phrase_note_scores, phrase_notes):
        values: list[float] = []
        weights: list[float] = []

        for ns, note in zip(note_scores, notes):
            if not note.is_scored:
                continue
            if ns.final_score is None:
                continue
            w = (note.end_ms - note.start_ms) * _type_weight(note, golden_weight)
            values.append(ns.final_score)
            weights.append(w)

        score = _weighted_mean(values, weights)
        total_w = sum(weights)

        results.append(PhraseScore(
            score=score,
            note_weights=weights,
            note_scores=[ns.final_score for ns in note_scores],
            total_weight=total_w,
        ))

    return results


def signed_error_stats(
    phrase_note_scores: list[list[NoteScore]],
    phrase_notes: list[list[Note]],
    *,
    golden_weight: float = 2.0,
) -> tuple[float | None, int, int]:
    """Weighted mean signed error, plus note counts.

    Only notes that actually carry a ``signed_error_cents`` contribute. Missed
    notes and rap notes set it to ``None`` at scoring time, so they drop out
    here without a special case (Req 11.6: an unsung note must not distort the
    sharp/flat report).

    Returns ``(mean_signed_error, n_notes_total, n_notes_scored)``.
    """
    err_values: list[float] = []
    err_weights: list[float] = []
    n_total = 0
    n_scored = 0

    for note_scores, notes in zip(phrase_note_scores, phrase_notes):
        for ns, note in zip(note_scores, notes):
            if not note.is_scored:
                continue
            n_total += 1
            if ns.final_score is not None:
                n_scored += 1
            if ns.signed_error_cents is not None:
                err_values.append(ns.signed_error_cents)
                err_weights.append(
                    (note.end_ms - note.start_ms) * _type_weight(note, golden_weight)
                )

    mean_err = _weighted_mean(err_values, err_weights) if err_values else None
    return mean_err, n_total, n_scored


def aggregate_performance(
    phrase_scores: list[PhraseScore],
    phrase_notes: list[list[Note]],
    phrase_note_scores: list[list[NoteScore]],
    *,
    golden_weight: float = 2.0,
) -> PerformanceScore:
    """Combine phrase scores into one performance score.

    Self-contained on purpose: an earlier version returned
    ``mean_signed_error=None`` and zero counts and relied on :func:`aggregate`
    to patch the fields afterwards, so calling this function directly handed
    back silently wrong numbers.

    The weight of each phrase equals the sum of its notes' weights, so a
    twenty-syllable line counts for more than a two-syllable one.
    """
    values: list[float] = []
    weights: list[float] = []

    for ps, notes in zip(phrase_scores, phrase_notes):
        if ps.score is None:
            continue
        phrase_w = sum(
            (n.end_ms - n.start_ms) * _type_weight(n, golden_weight)
            for n in notes
            if n.is_scored
        )
        if phrase_w <= 0:
            continue
        values.append(ps.score)
        weights.append(phrase_w)

    mean_err, n_total, n_scored = signed_error_stats(
        phrase_note_scores, phrase_notes, golden_weight=golden_weight
    )

    return PerformanceScore(
        score=_weighted_mean(values, weights),
        phrase_scores=phrase_scores,
        note_scores=[ns for phrase in phrase_note_scores for ns in phrase],
        total_weight=sum(weights),
        mean_signed_error=mean_err,
        n_notes_total=n_total,
        n_notes_scored=n_scored,
        dimension_means=dimension_means(
            phrase_note_scores, phrase_notes, golden_weight=golden_weight
        ),
    )


def aggregate(
    phrase_note_scores: list[list[NoteScore]],
    phrase_notes: list[list[Note]],
    *,
    golden_weight: float = 2.0,
) -> PerformanceScore:
    """Full aggregation: notes -> phrases -> performance.

    This is the main entry point.
    """
    phrase_scores = aggregate_phrases(
        phrase_note_scores, phrase_notes, golden_weight=golden_weight
    )
    return aggregate_performance(
        phrase_scores,
        phrase_notes,
        phrase_note_scores,
        golden_weight=golden_weight,
    )
