"""Play / pause / seek; the live take is told when the song stops or moves.

Part of MainWindow (split out of main_window.py, 2026-09-27): a mixin,
no state of its own; every attribute lives on the window.
"""

from __future__ import annotations

import logging

from PySide6.QtWidgets import QMessageBox

from singer.audio.player import AudioLoadError


logger = logging.getLogger("singer.ui.main_window")


class TransportMixin:

    def _big_button_clicked(self) -> None:
        """▶ starts singing; during a take it pauses / resumes the music."""
        if getattr(self, "_practice", None) is not None:
            self._stop_practice()
            return
        if self._live_session is None:
            if self.chart is not None:
                self._toggle_live()
            return
        if self.player.is_playing:
            self._live_hold()
            self.player.pause()
        else:
            try:
                self.player.play()
            except AudioLoadError as exc:
                QMessageBox.critical(self, "Ошибка воспроизведения", str(exc))
                return
            self._live_release()

    def _live_hold(self) -> None:
        """Tell the live take the song stops moving (pause / seek / output
        change): the engine drops mic blocks instead of guessing a seek
        from the clocks.  No-op without a take."""
        session = getattr(self, "_live_session", None)
        if session is not None and hasattr(session, "hold"):
            session.hold()

    def _live_release(self) -> None:
        """The song moves again: the take re-anchors to the song clock."""
        session = getattr(self, "_live_session", None)
        if session is not None and hasattr(session, "release"):
            session.release()

    def _finish_take(self) -> None:
        if getattr(self, "_practice", None) is not None:
            self._stop_practice()
            return
        if self._live_session is not None:
            self._toggle_live()

    # ---- transport -----------------------------------------------------

    def _toggle_play(self) -> None:
        if self.player.is_playing:
            self._live_hold()
            self.player.pause()
            self.play_button.setText("▶ Играть")
        else:
            try:
                self.player.play()
            except AudioLoadError as exc:
                QMessageBox.critical(self, "Ошибка воспроизведения", str(exc))
                return
            self._live_release()
            self.play_button.setText("❚❚ Пауза")

    def _stop(self) -> None:
        self.player.stop()
        self.play_button.setText("▶ Играть")

    def _seek_released(self) -> None:
        self._seeking = False
        if self.player.is_loaded:
            self._seek_to_ms(self.seek.value() / 1000.0 * self.player.duration_ms)

    def _seek_to_ms(self, pos_ms: float) -> None:
        if self.player.is_loaded:
            # Frames still queued are NOT dropped: the window's coverage
            # must see the same frame sequence as the engine's, or the two
            # disagree about what is painted and what is scored.  They are
            # at most ~150 ms of the old place (drain pacer backlog cap).
            self._live_hold()
            self.player.seek(pos_ms)
            if self.player.is_playing:
                self._live_release()
            if self._live_session is not None:
                self._lag_meter.pop_summary()   # lag across a jump is meaningless
