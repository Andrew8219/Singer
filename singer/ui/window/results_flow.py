"""After a take: the results page, sing again / from a place, old tables.

Part of MainWindow (split out of main_window.py, 2026-09-27): a mixin,
no state of its own; every attribute lives on the window.
"""

from __future__ import annotations

import logging

from PySide6.QtWidgets import QMessageBox

from singer.library.catalog import best_scores, take_history
from singer.scoring import levels
from singer.scoring.critique import build_critique, take_octave
from singer.ui.results import ResultsScreenWidget

from singer.ui.window.support import _take_db_path

logger = logging.getLogger("singer.ui.main_window")


class ResultsMixin:

    def _show_results(self, result, note: str | None = None) -> None:
        """Stage 3: the results page with the critique, opened by itself."""
        chart = self.chart
        if chart is None:
            return
        level = getattr(self, "_take_level", None) or self._level
        cfg = getattr(self, "_levels_cfg", {}) or {}
        tolerance = float(levels.apply(cfg, level).get("alignment", {})
                          .get("pitch_tolerance_cents", 50.0)) if cfg else 50.0
        try:
            crit = build_critique(chart, result.score, result.note_rows,
                                  octave_semitones=take_octave(result.score),
                                  tolerance_cents=tolerance,
                                  **levels.critique_params(cfg, level))
        except Exception as exc:   # a critique bug must not lose the score
            logger.exception("critique failed: %s", exc)
            from singer.scoring.critique import Critique, grade_for
            crit = Critique(grade=grade_for(result.score.score),
                            headline="Разбор ошибок не удался — смотри таблицу нот.")
        import re as _re
        title = _re.sub(r"\s*\(плюс\)\s*$", "", chart.title or "")
        best = None
        try:
            best = best_scores(_take_db_path(), level).get(
                ((chart.artist or "").casefold(), title.casefold()))
        except Exception:
            best = None
        self.results_page.show_take(
            title=f"{chart.artist} — {title}" if chart.artist else title,
            subtitle=f"Итоги исполнения  •  уровень «{levels.title(level, cfg)}»",
            total=result.score.score,
            dims=dict(result.score.dimension_means or {}),
            critique=crit, best=best, note=note,
            history=[sc for _ts, sc in take_history(_take_db_path(), chart.artist or "", title, level)],
            level_title=levels.title(level, cfg))
        self._pages.setCurrentWidget(self.results_page)

    def _rate_last_take(self, stars: int) -> None:
        """Results page stars -> takes.self_rating of the take shown."""
        take = getattr(self, "_last_take", None)
        db_path = _take_db_path()
        if take is None or take.db_id is None or db_path is None:
            return
        try:
            from singer.storage.db import PerformanceDB

            with PerformanceDB(db_path) as db:
                db.set_self_rating(int(take.db_id), int(stars))
        except Exception:
            logger.exception("saving the self rating failed")

    def _sing_again(self) -> None:
        """"Спеть ещё раз": the whole song from the start."""
        self._sing_from(None)

    def _sing_from(self, start_ms: float | None) -> None:
        """Back to the song screen and start a take at ``start_ms`` minus a
        3 s lead-in (None: from the chart start)."""
        if self.chart is None:
            return
        self._show_song_screen()
        if self._live_session is not None:
            return
        pos = 0.0 if start_ms is None else max(0.0, float(start_ms) - 3000.0)
        if self.player.is_loaded:
            self.player.seek(pos)
        self.roll.set_position(pos)
        self._start_live()

    def _toggle_results(self) -> None:
        """Show the results screen for the last take (18.4)."""
        if self._last_take is None:
            QMessageBox.information(
                self, "Результаты", "Сыграйте take кнопкой «● Петь» — "
                "итог появится здесь.")
            return
        self._showing_results = not self._showing_results
        if self._showing_results:
            self._results_screen = ResultsScreenWidget(
                self._last_take.score, self._last_take.note_rows, self)
            self._results_screen.show()
        elif self._results_screen is not None:
            self._results_screen.hide()
