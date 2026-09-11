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


#: (dimension key, tile caption).  Exactly the four dimensions the engine
#: scores — no "breath", no duplicate "intonation".  Lives here (not in
#: main_window) so both the live tiles and this screen read one list.
TILE_DEFS: tuple[tuple[str, str], ...] = (
    ("pitch", "Попадание в ноту"),
    ("stability", "Стабильность"),
    ("rhythm", "Темп"),
    ("duration", "Длительность"),
)


def build_summary(perf: PerformanceScore) -> dict[str, Any]:
    """First-screen data: big total, four dimensions, bias, counts."""
    dims = perf.dimension_means or {}
    return {
        "total": format_score(perf.score),
        "dims": {key: format_score(dims.get(key)) for key, _caption in TILE_DEFS},
        "bias": describe_bias(perf.mean_signed_error),
        "counts": f"{perf.n_notes_scored}/{perf.n_notes_total}",
    }


def format_octave(k_semitones: int | None, rejected: bool) -> str:
    """Phrase octave shift for display: shown only when non-zero.

    ``None`` (no valid frames) and ``0`` both render as a dash.  A refused
    argmin keeps the gate flag visible next to the held value.
    """
    if k_semitones is None or k_semitones == 0:
        return "—"
    text = f"{k_semitones:+d}"
    if rejected:
        text += " (отклонена)"
    return text


if _HAS_QT:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import (
        QLabel, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout,
    )

    class ResultsScreenWidget(QWidget):
        """Results screen in the mock style (18.4).

        First tab: big total, four dimensions, bias, note counts.  Second
        tab: phrase table (score, octave shift with gate flag) and the
        per-note table (missed marks included).  All strings come from the
        builders above — the widget itself computes nothing.
        """

        def __init__(self, perf: PerformanceScore,
                     note_rows: list[tuple[int, NoteAlignment, NoteScore]] | None = None,
                     parent=None):
            super().__init__(parent)
            self.setWindowTitle("Результаты исполнения")
            self.setMinimumSize(560, 420)
            summary = build_summary(perf)
            tabs = QTabWidget()
            tabs.addTab(self._summary_tab(summary), "Итог")
            tabs.addTab(self._detail_tab(perf, note_rows or []), "Фразы и ноты")
            layout = QVBoxLayout(self)
            layout.addWidget(tabs)
            self.setLayout(layout)

        @staticmethod
        def _big(text: str, pt: int, bold: bool = True) -> QLabel:
            lab = QLabel(text)
            lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
            font = lab.font()
            font.setPointSize(pt)
            font.setBold(bold)
            lab.setFont(font)
            return lab

        def _summary_tab(self, summary: dict[str, Any]) -> QWidget:
            page = QWidget()
            layout = QVBoxLayout(page)
            layout.addWidget(self._big(summary["total"], 40))
            dims = QLabel("  ·  ".join(
                f"{caption}: {summary['dims'][key]}"
                for key, caption in TILE_DEFS
            ))
            dims.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(dims)
            bias = QLabel(summary["bias"])
            bias.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(bias)
            counts = QLabel(f"Нот оценено: {summary['counts']}")
            counts.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(counts)
            layout.addStretch(1)
            page.setLayout(layout)
            return page

        def _detail_tab(self, perf: PerformanceScore,
                        note_rows: list[tuple[int, NoteAlignment, NoteScore]]) -> QWidget:
            page = QWidget()
            layout = QVBoxLayout(page)
            phrase_rows = build_phrase_rows(perf.phrase_scores)
            phrases = QTableWidget(len(phrase_rows), 4)
            phrases.setHorizontalHeaderLabels(["Фраза", "Счёт", "Октава", "Нот"])
            for i, row in enumerate(phrase_rows):
                phrases.setItem(i, 0, QTableWidgetItem(str(row["phrase"])))
                phrases.setItem(i, 1, QTableWidgetItem(row["score"]))
                phrases.setItem(i, 2, QTableWidgetItem(row["octave"]))
                phrases.setItem(i, 3, QTableWidgetItem(str(row["n_notes"])))
            layout.addWidget(phrases)
            display = build_note_rows(
                [idx for idx, _al, _ns in note_rows],
                [ns for _idx, _al, ns in note_rows],
                [al for _idx, al, _ns in note_rows],
            )
            notes = QTableWidget(len(display), 8)
            notes.setHorizontalHeaderLabels(
                ["Нота", "Итог", "Высота", "Время", "Длит.", "Ровн.", "±ц", "Статус"])
            for i, ((idx, _al, ns), row) in enumerate(zip(note_rows, display)):
                notes.setItem(i, 0, QTableWidgetItem(str(idx)))
                notes.setItem(i, 1, QTableWidgetItem(format_score(ns.final_score)))
                notes.setItem(i, 2, QTableWidgetItem(row.pitch_display))
                notes.setItem(i, 3, QTableWidgetItem(row.rhythm_display))
                notes.setItem(i, 4, QTableWidgetItem(row.duration_display))
                notes.setItem(i, 5, QTableWidgetItem(row.stability_display))
                notes.setItem(i, 6, QTableWidgetItem(row.signed_error_display))
                notes.setItem(i, 7, QTableWidgetItem(
                    "пропущена" if row.missed else "спета"))
            layout.addWidget(notes)
            page.setLayout(layout)
            return page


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
) -> list[dict[str, Any]]:
    """Build display rows for the phrase table.

    Each dict has: phrase (1-based), score, octave (formatted shift or
    dash), octave_rejected, n_notes.  The octave shift is the engine's
    recorded value — never guessed from the score (the old
    ``score < 80`` heuristic is gone).
    """
    rows: list[dict[str, Any]] = []
    for i, ps in enumerate(phrase_scores):
        rows.append({
            "phrase": i + 1,
            "score": format_score(ps.score),
            "octave": format_octave(ps.octave_offset, ps.octave_rejected),
            "octave_rejected": bool(ps.octave_rejected),
            "n_notes": len(ps.note_scores),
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