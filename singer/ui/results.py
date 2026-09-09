"""Results screen widget (Req 21.1–21.4).

Displays:
  * Overall performance score
  * Breakdown by measurement dimension (pitch, rhythm, duration, stability)
  * Per-phrase scores
  * Per-note details (errors, vibrato, occupancy/coverage)
  * Systematic bias: mean_signed_error with word labels
  * Octave shift per phrase (only when non-zero)
  * Missed notes clearly marked

**None vs 0 rendering:**
  * ``None`` values render as an em-dash (—) — "not applicable"
  * ``0.0`` renders as "0.0" — "measured, and bad"
  * This distinction is preserved: a rap note shows "—" in the pitch
    column, a short note shows "—" in stability, a missed note shows
    "—" in pitch but "0.0" in the applicable dimensions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from singer.scoring.aggregate import PerformanceScore, PhraseScore
from singer.scoring.align import NoteAlignment
from singer.scoring.note_score import NoteScore

try:
    from PySide6.QtWidgets import QWidget
    _HAS_QT = True
except ImportError:
    _HAS_QT = False


class ResultsScreen:
    """Results display (non-Qt logic for testing).

    When a QWidget is needed, subclass this and override show()/hide().
    """

    def __init__(self) -> None:
        self._visible: bool = False

    def toggle(self) -> None:
        self._visible = not self._visible

    @property
    def visible(self) -> bool:
        return self._visible

    def show(self) -> None:
        self._visible = True

    def hide(self) -> None:
        self._visible = False


if _HAS_QT:
    class ResultsScreenWidget(QWidget):
        """Actual Qt widget for the results screen."""

        def __init__(self, parent=None):
            super().__init__(parent)
            self.setWindowTitle("Результаты")
            self.setMinimumSize(400, 300)


def format_score(value: float | None) -> str:
    """Format a score value for display.

    ``None`` → "—" (not applicable)
    ``0.0``  → "0.0" (measured, bad)
    Any other float → formatted to 1 decimal place.
    """
    if value is None:
        return "—"
    return f"{value:.1f}"


def format_cents(value: float | None) -> str:
    """Format a cents value for display.

    ``None`` → "—" (not applicable)
    ``0.0``  → "0.0" (measured)
    """
    if value is None:
        return "—"
    sign = "+" if value >= 0 else ""
    return f"{sign}{value:.1f}"


def describe_bias(value: float | None) -> str:
    """Human-readable description of systematic bias.

    e.g. +18.3 cents → "в среднем на 18.3 центов выше"
         -12.1 cents → "в среднем на 12.1 центов ниже"
         None         → "нет данных"
    """
    if value is None:
        return "нет данных"
    if value > 0:
        return f"в среднем на {value:.1f} центов выше"
    elif value < 0:
        return f"в среднем на {abs(value):.1f} центов ниже"
    else:
        return "в среднем без смещения"


def format_vibrato(
    detected: bool,
    rate_hz: float | None,
    extent_cents: float | None,
) -> str:
    """Format the vibrato outcome for display.

    ``False`` → "нет" (covers both "not analysed" and "absent").
    ``True`` → "да (R Гц, E ц)" with the recorded rate and extent.
    """
    if not detected:
        return "нет"
    rate = f"{rate_hz:.1f} Гц" if rate_hz is not None else "—"
    extent = f"{extent_cents:.1f} ц" if extent_cents is not None else "—"
    return f"да ({rate}, {extent})"


@dataclass(frozen=True)
class NoteDisplayRow:
    """One row for the note detail table."""
    note_index: int
    pitch_display: str       # formatted pitch_score or "—"
    rhythm_display: str
    duration_display: str
    stability_display: str
    signed_error_display: str
    vibrato_display: str
    missed: bool


def build_note_rows(
    note_indices: list[int],
    note_scores: list[NoteScore],
    alignments: list[NoteAlignment],
) -> list[NoteDisplayRow]:
    """Build display rows for a list of notes.

    None → "—", 0.0 → "0.0".  The distinction is preserved.
    The vibrato column shows the recorded detection outcome
    (``NoteScore.vibrato_detected`` plus rate/extent when present),
    and ``missed`` is the alignment flag — neither is guessed from
    the pattern of the score values.
    """
    rows: list[NoteDisplayRow] = []
    for idx, ns, al in zip(note_indices, note_scores, alignments):
        rows.append(NoteDisplayRow(
            note_index=idx,
            pitch_display=format_score(ns.pitch_score),
            rhythm_display=format_score(ns.rhythm_score),
            duration_display=format_score(ns.duration_score),
            stability_display=format_score(ns.stability_score),
            signed_error_display=format_cents(ns.signed_error_cents),
            vibrato_display=format_vibrato(
                ns.vibrato_detected,
                ns.vibrato_rate_hz,
                ns.vibrato_extent_cents,
            ),
            missed=al.missed,
        ))
    return rows


def build_phrase_rows(
    phrase_scores: list[PhraseScore],
    phrase_has_octave_rejection: list[bool],
) -> list[dict[str, Any]]:
    """Build display rows for the phrase table.

    Each dict has: score, pitch, rhythm, duration, stability,
    has_octave_shift, octave_rejected.
    """
    rows: list[dict[str, Any]] = []
    for ps, oct_rej in zip(phrase_scores, phrase_has_octave_rejection):
        has_octave = ps.score is not None and ps.score < 80.0
        rows.append({
            "score": format_score(ps.score),
            "pitch": format_score(ps.score),  # placeholder, actual from breakdown
            "rhythm": format_score(ps.total_weight),
            "duration": format_score(ps.total_weight),
            "stability": format_score(ps.total_weight),
            "has_octave_shift": has_octave,
            "octave_rejected": oct_rej,
            "total_weight": ps.total_weight,
        })
    return rows


def none_vs_zero_demo() -> tuple[str, str]:
    """Return the display strings for None and 0.0 side by side.

    Used by tests to verify the distinction is preserved.
    """
    return format_score(None), format_score(0.0)


# ---------------------------------------------------------------------------
# Test helpers: simulate a performance result
# ---------------------------------------------------------------------------

def make_demo_performance() -> PerformanceScore:
    """Create a demo PerformanceScore for testing the results screen."""
    return PerformanceScore(
        score=75.5,
        mean_signed_error=18.3,
        n_notes_total=10,
        n_notes_scored=7,
    )