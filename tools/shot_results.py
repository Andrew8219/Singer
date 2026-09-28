"""Screenshot of the results page (offscreen), for design review.

Run from the repo root:
    .venv\\Scripts\\python.exe tools\\shot_results.py ["part of a song name"]

Takes a song from the library and a made-up take over it (deterministic:
some phrases clean, one flat, one sharp, one not sung, one far off) — no
microphone, nothing stored — and saves shots/20_results.png.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from PySide6.QtWidgets import QApplication  # noqa: E402

from singer.library.catalog import filter_entries, scan_library  # noqa: E402
from singer.scoring.aggregate import PerformanceScore, PhraseScore  # noqa: E402
from singer.scoring.align import NoteAlignment  # noqa: E402
from singer.scoring.critique import build_critique  # noqa: E402
from singer.scoring.note_score import NoteScore  # noqa: E402
from singer.ui import theme  # noqa: E402


def fake_take(chart):
    """(PerformanceScore, note_rows) of an invented, plausible take."""
    kinds = ["good", "good", "flat", "good", "miss", "good", "sharp", "good", "good", "late"]
    rows, phrase_scores = [], []
    idx = 0
    for p_i, phrase in enumerate(chart.phrases):
        kind = kinds[p_i % len(kinds)]
        finals = []
        for k, note in enumerate(phrase.notes):
            if not note.is_scored:
                idx += 1
                continue
            missed = kind == "miss" or (kind == "late" and k < 3)
            err = {"flat": -48.0, "sharp": 38.0}.get(kind, 6.0 * ((k % 3) - 1))
            pitch = 100.0 / (1.0 + (abs(err) / 40.0) ** 2)
            final = 0.0 if missed else 0.4 * pitch + 0.6 * 92.0
            dur = note.end_ms - note.start_ms
            al = NoteAlignment(note_index=idx, note=note, missed=missed)
            ns = NoteScore(
                pitch_score=None if missed or not note.is_pitched else pitch,
                rhythm_score=0.0 if missed else 92.0,
                duration_score=None if missed else 90.0,
                stability_score=None if missed or dur < 250 else 85.0,
                signed_error_cents=None if missed or not note.is_pitched else err,
                actual_duration_ms=0.0 if missed else dur * 0.95,
                final_score=final)
            rows.append((idx, al, ns))
            finals.append(final)
            idx += 1
        phrase_scores.append(PhraseScore(score=sum(finals) / len(finals) if finals else None))
    vals = [p.score for p in phrase_scores if p.score is not None]
    total = sum(vals) / len(vals) if vals else None
    score = PerformanceScore(
        score=total, phrase_scores=phrase_scores, mean_signed_error=-4.0,
        n_notes_total=len(rows), n_notes_scored=len(rows),
        dimension_means={"pitch": 78.0, "stability": 84.0, "rhythm": 81.0, "duration": 88.0})
    return score, rows


def main() -> int:
    out = REPO / "shots"
    out.mkdir(exist_ok=True)
    app = QApplication([])
    app.setStyleSheet(theme.stylesheet())
    from singer.ui.main_window import MainWindow
    from singer.engine import PerformanceResult

    MainWindow._offer_calibration_if_needed = lambda self: None  # noqa: E731
    win = MainWindow()
    win.timer.stop()
    entries = scan_library(REPO / "Songs")
    if len(sys.argv) > 1:
        entries = filter_entries(entries, sys.argv[1]) or entries
    if not entries:
        print("no songs in Songs/")
        return 1
    win.load_chart(entries[0].default_chart)
    score, rows = fake_take(win.chart)
    result = PerformanceResult(chart_hash="", config_hash="", backend_name="yin",
                               score=score, note_rows=rows)
    crit = build_critique(win.chart, score, rows)
    print(crit.grade, "|", crit.headline)
    for it in crit.issues:
        print(" ", it.title)
    win._show_results(result, note=None)
    win.resize(1600, 1000)
    win.show()
    for _ in range(3):
        app.processEvents()
    path = out / "20_results.png"
    win.grab().save(str(path))
    print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
