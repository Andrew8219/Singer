"""Phrase practice in the window: loop one phrase, score each attempt (2026-09-28).

Part of MainWindow (like the other window mixins): no state of its own;
every attribute lives on the window.  The logic — which exercise, when
to speed up, the guide tone, the slowed clock — is Qt-free in
singer/practice.py; this file only drives the take, the guide player and
the practice bar on the song screen.

One attempt:
  100 %   — the backing track from 2 s before the phrase, a normal live take;
  < 100 % — the guide (the phrase's notes as soft tones + a 3-2-1 count-in)
            from the guide player, the take on a TempoClock over it.
            On speakers with the guide on, the guide is played first with
            the microphone off ("listen"), then sung over the count-in
            alone: the tone would otherwise reach the mic and score itself.
Each attempt ends by itself after the phrase's last window closes, is
scored with LiveSession.stop_unsaved (nothing saved) and the next one
starts after a short pause, until «Закончить».
"""

from __future__ import annotations

import logging
import time

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QCheckBox, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
)

from singer import practice as pr
from singer.audio.player import AudioPlayer
from singer.scoring import levels
from singer.scoring.critique import build_critique, line_text, mmss, take_octave
from singer.ui import output_mode as om

logger = logging.getLogger("singer.ui.main_window")

GUIDE_RATE = 48000
LISTEN, SING, PAUSE = "listen", "sing", "pause"


class PracticeMixin:

    # ---- the bar on the song screen -----------------------------------------

    def _build_practice_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("Card")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(18, 10, 18, 10)
        lay.setSpacing(16)
        text = QVBoxLayout()
        text.setSpacing(2)
        self.practice_title = QLabel("")
        self.practice_title.setProperty("role", "h2")
        self.practice_tip = QLabel("")
        self.practice_tip.setProperty("role", "dim")
        self.practice_tip.setWordWrap(True)
        self.practice_attempts = QLabel("")
        self.practice_attempts.setProperty("mono", True)
        text.addWidget(self.practice_title)
        text.addWidget(self.practice_tip)
        text.addWidget(self.practice_attempts)
        lay.addLayout(text, 1)
        self.practice_status = QLabel("")
        self.practice_status.setProperty("role", "h2")
        lay.addWidget(self.practice_status)
        self._tempo_buttons = {}
        for tempo in pr.TEMPOS:
            b = QPushButton(pr.tempo_label(tempo))
            b.setProperty("kind", "segment")
            b.setCheckable(True)
            b.setToolTip("Темп фразы" if tempo == 1.0 else
                         "Медленнее: вместо минусовки звучит мелодия фразы")
            b.clicked.connect(lambda _c=False, t=tempo: self._practice_set_tempo(t))
            self._tempo_buttons[tempo] = b
            lay.addWidget(b)
        self.practice_guide = QCheckBox("Опорный звук")
        self.practice_guide.setToolTip("Мелодия фразы простым звуком (в замедленном темпе)")
        self.practice_guide.toggled.connect(self._practice_set_guide)
        lay.addWidget(self.practice_guide)
        stop = QPushButton("■  Закончить")
        stop.clicked.connect(lambda: self._stop_practice())
        lay.addWidget(stop)
        bar.hide()
        self.practice_bar = bar
        return bar

    def _practice_refresh_bar(self, status: str | None = None) -> None:
        st = self._practice
        if st is None:
            return
        phrase = self.chart.phrases[st.phrase_index]
        self.practice_title.setText(
            f"Отработка фразы · {mmss(phrase.start_ms)}  «{line_text(phrase)}»")
        self.practice_tip.setText(st.tip)
        hist = st.history_text()
        self.practice_attempts.setText(f"Попытки: {hist}" if hist else "Попытки: пока нет")
        for tempo, b in self._tempo_buttons.items():
            b.setChecked(tempo == st.tempo)
        self.practice_guide.blockSignals(True)
        self.practice_guide.setChecked(st.guide)
        self.practice_guide.setEnabled(st.tempo < 1.0)
        self.practice_guide.blockSignals(False)
        if status is not None:
            self.practice_status.setText(status)

    # ---- start / stop -------------------------------------------------------

    def _start_practice(self, phrase_index: int, kind: str = "") -> None:
        """Results page -> «Отработать» on a problem place."""
        if self.chart is None or self._live_session is not None:
            return
        if not 0 <= phrase_index < len(self.chart.phrases):
            return
        self._practice = pr.PracticeState.start(phrase_index, kind or None)
        self._practice_phase = None
        self._practice_seq = getattr(self, "_practice_seq", 0) + 1
        self._show_song_screen()
        self.roll.set_idle(False)   # the listen phase returns from the tick early
        self.practice_bar.show()
        self._practice_refresh_bar("")
        self._practice_next_attempt()

    def _stop_practice(self, show_results: bool = True) -> None:
        if getattr(self, "_practice", None) is None:
            return
        self._practice_discard_attempt()
        self._practice = None
        self._practice_phase = None
        self._practice_seq = getattr(self, "_practice_seq", 0) + 1   # cancels a pending restart
        self.practice_bar.hide()
        self.roll.clear_flashes()
        if show_results and getattr(self, "_last_take", None) is not None:
            self._pages.setCurrentWidget(self.results_page)

    def _practice_set_tempo(self, tempo: float) -> None:
        st = self._practice
        if st is None:
            return
        if tempo != st.tempo:
            st.tempo = tempo
            self._practice_restart()
        else:
            self._practice_refresh_bar()

    def _practice_set_guide(self, on: bool) -> None:
        st = self._practice
        if st is None or st.guide == bool(on):
            return
        st.guide = bool(on)
        self._practice_restart()

    def _practice_restart(self) -> None:
        """A setting changed: drop the running attempt, start a fresh one."""
        self._practice_discard_attempt()
        self._practice_seq += 1
        self._practice_refresh_bar("")
        self._practice_next_attempt()

    def _practice_discard_attempt(self) -> None:
        session, self._live_session = self._live_session, None
        if session is not None:
            try:
                session.stop_unsaved()
            except Exception:
                logger.exception("practice: discarding an attempt failed")
            self.live_button.setText("● Петь")
            self._update_mic_button()
        self._stop_guide()
        if self.player.is_playing:
            self.player.pause()

    # ---- one attempt --------------------------------------------------------

    def _practice_next_attempt(self) -> None:
        st = self._practice
        if st is None or self.chart is None:
            return
        phrase = self.chart.phrases[st.phrase_index]
        tol_post = float(self._engine_config()["window"]["tol_post_ms"])
        seek, stop = pr.phrase_window(phrase, tol_post)
        self._practice_window = (seek, stop)
        self.roll.set_position(seek)
        if st.tempo >= 1.0:
            # Full tempo: the backing track, a normal take from the lead-in.
            self._stop_guide()
            self._practice_phase = SING
            if self.player.is_loaded:
                self.player.seek(seek)
                self._practice_clock = None
                self._start_live()
            else:   # no backing track loaded: a cappella on the wall clock
                t0 = time.monotonic()
                self._practice_clock = pr.TempoClock(
                    seek, 1.0, lambda: (time.monotonic() - t0) * 1000.0)
                self._start_live(clock=self._practice_clock)
            self._practice_refresh_bar("Пой!")
            if self._live_session is None:     # no microphone: stop, do not loop
                self._stop_practice(show_results=False)
            return
        if self.player.is_playing:
            self.player.pause()
        listen_first = st.guide and self._output_mode == om.SPEAKERS
        buf = pr.guide_tone(phrase.notes, seek, stop, st.tempo, GUIDE_RATE,
                            tones=st.guide)
        self._practice_clock = self._play_guide(buf, seek, st.tempo)
        if listen_first:
            self._practice_phase = LISTEN
            self._practice_refresh_bar("Слушай…")
            return
        self._practice_phase = SING
        self._start_live(clock=self._practice_clock)
        self._practice_refresh_bar("Пой!")
        if self._live_session is None:
            self._stop_practice(show_results=False)

    def _practice_tick(self) -> bool:
        """Called by the window tick; True = the tick is handled here."""
        st = self._practice
        phase = getattr(self, "_practice_phase", None)
        if st is None or phase is None or phase == PAUSE:
            return False
        seek, stop = self._practice_window
        clock = self._practice_clock or (lambda: self.player.position_ms())
        now = float(clock())
        if phase == LISTEN:
            self.roll.set_position(now)
            if now >= stop - 1.0:
                # Heard it: now sing it over the count-in alone.
                phrase = self.chart.phrases[st.phrase_index]
                buf = pr.guide_tone(phrase.notes, seek, stop, st.tempo, GUIDE_RATE, tones=False)
                self._practice_clock = self._play_guide(buf, seek, st.tempo)
                self._practice_phase = SING
                self._start_live(clock=self._practice_clock)
                self._practice_refresh_bar("Пой!")
                if self._live_session is None:
                    self._stop_practice(show_results=False)
            return True
        if self._live_session is not None and now >= stop - 1.0:
            self._finish_practice_attempt()
            return True
        return False

    def _finish_practice_attempt(self) -> None:
        st = self._practice
        session, self._live_session = self._live_session, None
        self.live_button.setText("● Петь")
        self._update_mic_button()
        self._stop_guide()
        if self.player.is_playing:
            self.player.pause()
        phrase = self.chart.phrases[st.phrase_index]
        mine = {id(n) for n in phrase.notes}
        score, what = None, ""
        try:
            perf, rows = session.stop_unsaved(keep=lambda n: id(n) in mine)
            score = perf.phrase_scores[st.phrase_index].score
            what = self._practice_issue_word(perf, rows, st.phrase_index)
        except Exception:
            logger.exception("practice: scoring an attempt failed")
        msg = st.record(score)
        if score is None:
            result = "Не слышно голоса"
        else:
            result = f"{score:.0f}" + (f" · {what}" if what else " · чисто")
        self._practice_phase = PAUSE
        self._practice_refresh_bar(result)
        if msg:
            self.practice_tip.setText(msg)
        seq = self._practice_seq
        QTimer.singleShot(int(pr.BETWEEN_S * 1000),
                          lambda: self._practice_next_attempt()
                          if getattr(self, "_practice_seq", None) == seq else None)

    def _practice_issue_word(self, perf, rows, phrase_index: int) -> str:
        """The critique's reason for this phrase ("занижаешь"), or ""."""
        level = getattr(self, "_take_level", None) or self._level
        cfg = getattr(self, "_levels_cfg", {}) or {}
        tolerance = float(levels.apply(cfg, level).get("alignment", {})
                          .get("pitch_tolerance_cents", 50.0)) if cfg else 50.0
        crit = build_critique(self.chart, perf, rows, octave_semitones=take_octave(perf),
                              tolerance_cents=tolerance, **levels.critique_params(cfg, level))
        for it in crit.issues:
            if it.phrase_index == phrase_index:
                return it.title.split("·", 1)[-1].strip()
        return ""

    # ---- the guide player ---------------------------------------------------

    def _play_guide(self, buf, seek_ms: float, tempo: float) -> pr.TempoClock:
        """Play ``buf`` and return the attempt's song clock over it.  Without
        an output device the clock runs on the monotonic clock instead."""
        gp = getattr(self, "_guide_player", None)
        if gp is None:
            gp = AudioPlayer(blocksize=self.player.blocksize,
                             output_latency=self.player.output_latency_requested)
            self._guide_player = gp
        gp.preferred_output_name = self.player.preferred_output_name
        gp.stop()
        gp.load_array(buf, GUIDE_RATE)
        try:
            gp.play()
            return pr.TempoClock(seek_ms, tempo, gp.position_ms)
        except Exception as exc:   # no output device: silent, on the wall clock
            logger.warning("practice: guide tone not played: %s", exc)
            t0 = time.monotonic()
            return pr.TempoClock(seek_ms, tempo, lambda: (time.monotonic() - t0) * 1000.0)

    def _stop_guide(self) -> None:
        gp = getattr(self, "_guide_player", None)
        if gp is not None:
            try:
                gp.stop()
            except Exception:
                pass

    def _engine_config(self) -> dict:
        from singer.ui.window.support import _load_config_store
        return _load_config_store().default
