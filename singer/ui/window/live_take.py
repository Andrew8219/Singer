"""The live take: start, frames to the piano roll, live score, stop.

Part of MainWindow (split out of main_window.py, 2026-09-27): a mixin,
no state of its own; every attribute lives on the window.
"""

from __future__ import annotations

import logging
import math
import queue
import threading
import time

from PySide6.QtWidgets import QMessageBox

from singer.audio.calibration import read_latency_from_yaml
from singer.audio.player import AudioLoadError
from singer.engine import PerformanceEngine
from singer.live import score_live_inputs
from singer.pitch.base import PitchFrame
from singer.pitch.postprocess import StreamingOctaveCorrector
from singer.take_coverage import TakeCoverage
from singer.ui.pianoroll import phrase_flash
from singer.ui.results import TILE_DEFS, format_score
from singer.ui import output_mode as om
from singer.ui.smoothing import LagMeter, LiveDrainPacer

from singer.ui.window.support import (
    REFRESH_HZ,
    LIVE_SCORE_TAU_S,
    _smooth_live_numbers,
    _load_config_store,
)

logger = logging.getLogger("singer.ui.main_window")

#: Smallest visible chunk of a 0..1000 panel bar for a non-zero value
#: (user, 2026-09-28: "6 % reads as an empty bar").  ~2 % of the width.
BAR_MIN_VISIBLE = 20


#: A phrase that closed longer ago than this (a seek jumped past it) is
#: not flashed late.
FLASH_STALE_MS = 4000.0


def phrases_to_flash(phrases, phrase_scores, now_ms: float, tol_post_ms: float,
                     done: set[int], stale_ms: float = FLASH_STALE_MS) -> list[tuple[int, float]]:
    """Phrases finished by ``now_ms`` that have a score and were not flashed
    yet, as (index, score); marks them in ``done``.  A phrase is finished
    when its last note's window closed (end + tol_post) — the same rule the
    live score uses, so the flashed number is that phrase's live score."""
    out = []
    for i, (phrase, ps) in enumerate(zip(phrases, phrase_scores)):
        if i in done or ps.score is None or phrase.end_ms + tol_post_ms > now_ms:
            continue
        done.add(i)
        if phrase.end_ms + tol_post_ms >= now_ms - stale_ms:
            out.append((i, float(ps.score)))
    return out


def bar_value(percent: float | None) -> int:
    """Panel bar value (0..1000) for a percentage; a non-zero value never
    draws thinner than BAR_MIN_VISIBLE.  The label keeps the exact number."""
    if percent is None:
        return 0
    v = int(round(10 * max(0.0, min(100.0, percent))))
    return max(v, BAR_MIN_VISIBLE) if percent > 0 else 0


class LiveTakeMixin:

    # ---- live take (15.1.4) --------------------------------------------

    def _toggle_live(self) -> None:
        if self._live_session is not None:
            self._stop_live_and_score()
        else:
            self._start_live()

    def _start_live(self, clock=None) -> None:
        """Начать живое исполнение: плеер + микрофон + движок.

        ``clock`` (practice, 2026-09-28): the take runs on this song clock
        and the backing track is not started — a slowed attempt keeps its
        own time line (singer.practice.TempoClock)."""
        if self.chart is None:
            return
        if not self._confirm_output_before_take():
            return
        store = _load_config_store()
        engine = PerformanceEngine(store, level=self._level)
        self._take_level = engine.level
        try:
            sr, bs, dev_id, dev_name = self._current_audio_params()
        except Exception as exc:
            QMessageBox.warning(self, "Live недоступен", f"{exc}")
            return
        try:
            from singer.paths import devices_path

            yaml_path = devices_path()
            latency = read_latency_from_yaml(yaml_path, dev_id, dev_name, sr, bs)
        except Exception:
            latency = None
        if clock is not None:
            get_position_ms = clock
        elif self.player.is_loaded:
            get_position_ms = self.player.position_ms
        else:
            # Без минусовки часы тикают от старта take.
            wall_t0 = time.monotonic()
            get_position_ms = lambda: (time.monotonic() - wall_t0) * 1000.0  # noqa: E731
        # Свежий take: чистим линию прошлого исполнения.
        self._live_k_phrase = 0
        self._median_filter.reset()
        live_cfg = store.default["live"]
        hop_ms = 1000.0 * int(store.default["pitch"]["yin_hop_size"]) / 16000.0  # pitch domain is 16 kHz
        self._drain_pacer = LiveDrainPacer(
            hop_ms=hop_ms,
            tick_ms=1000.0 / REFRESH_HZ,
            max_backlog_ms=float(live_cfg["max_display_backlog_ms"]),
        )
        self._lag_meter = LagMeter(int(live_cfg["lag_log_samples"]))
        self._live_newest_ms = None
        self._display_corrector = StreamingOctaveCorrector(store.default)
        self._display_corrector.reset()
        self._display_pending.clear()
        self._take_cov = TakeCoverage()
        self._flashed_phrases: set[int] = set()
        self._live_tol_post = float(store.default["window"]["tol_post_ms"])
        self.roll.clear_flashes()
        self._live_stats = {"frames": 0, "voiced": 0}
        self._live_log_next = time.monotonic()
        self._live_clock = get_position_ms
        self._live_last_closed = -1
        self._live_take_seq += 1
        self._live_started_mono = time.monotonic()
        self._live_score_busy = False
        while not self._live_score_inbox.empty():
            try:
                self._live_score_inbox.get_nowait()
            except queue.Empty:
                break
        self._live_score_shown = {
            "total": None, "pitch": None, "stability": None,
            "rhythm": None, "duration": None,
        }
        self._reset_live_panels()
        self.roll.set_live_data([], 0)
        while not self._live_queue.empty():
            try:
                self._live_queue.get_nowait()
            except queue.Empty:
                break
        if clock is None and self.player.is_loaded and not self.player.is_playing:
            try:
                self.player.play()
            except AudioLoadError as exc:
                QMessageBox.critical(self, "Ошибка воспроизведения", str(exc))
                return
        try:
            chosen_input, _in_name = self._selected_input()
            self._live_session = engine.start_live(
                self.chart,
                on_frame=lambda t, f, v, k: self._live_queue.put((t, f, v, k)),
                get_position_ms=get_position_ms,
                audio_config={"device": chosen_input} if chosen_input is not None else None,
                input_latency_ms=float(latency) if latency is not None else 0.0,
                echo_reference=(LiveTakeMixin._echo_reference(self)
                                if clock is None else None),
            )
        except Exception as exc:
            self.player.stop()
            QMessageBox.critical(
                self, "Микрофон недоступен",
                f"Не удалось открыть устройство ввода:\n{exc}",
            )
            return
        self.live_button.setText("■ Стоп + оценка")
        self.status.setText("Идёт исполнение. ■ — закончить и посчитать оценку.")
        self._update_mic_button()

    def _stop_live_and_score(self) -> None:
        """Остановить take, посчитать и показать оценку."""
        session, self._live_session = self._live_session, None
        self.live_button.setText("● Петь")
        self._update_mic_button()
        try:
            self.player.stop()
        except Exception:
            pass
        if session is None:
            return
        try:
            result = session.stop()
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка скоринга", f"{exc}")
            self.status.setText("Ошибка live-скоринга")
            return
        stats = session.stats
        xruns = stats.xrun_count if stats is not None and hasattr(stats, "xrun_count") else 0
        total = result.score.score if result.score else None
        scored = result.score.n_notes_scored if result.score else 0
        self._last_take = result
        self.status.setText(
            f"Итог {format_score(total)} · нот оценено: {scored} · xrun: {xruns}"
        )
        track = self.player.path.name if self.player.path is not None else None
        note = om.result_note(self._output_mode, om.classify_track(track))
        logger.info("take #%s: total %s, notes %s, xruns %s",
                    result.db_id, format_score(total), scored, xruns)
        self._show_results(result, note)

    def _drain_live_queue(self, flush: bool = False) -> None:
        """Перенести кадры из worker-потока в GUI-поток (вызывается из _tick).

        Frames land in bursts, one pitch superblock at a time (engine.py
        LiveSession._emit_chunk).  Releasing a whole burst in one tick
        snapped the ball to the newest sample and skipped the motion in
        between; LiveDrainPacer releases them at their own 10 ms pace and
        catches up after a GUI stall instead of trailing by it forever.

        ``flush=True`` drains everything now — for offscreen tools and
        diagnostics that push a whole take and then grab one picture;
        the live 60 Hz tick never uses it.
        """
        queued = self._live_queue.qsize()
        budget = queued if flush else self._drain_pacer.budget(queued)
        for _ in range(budget):
            try:
                t, f, v, k = self._live_queue.get_nowait()
            except queue.Empty:
                break
            self.on_live_frame(float(t), float(f), bool(v), int(k))

    # ---- live audio ----------------------------------------------------

    def on_live_frame(self, song_time_ms: float, f0_hz: float,
                      voiced: bool, k_phrase: int = 0) -> None:
        """Receive a live pitch frame from the microphone.

        Applies display-only median filtering and sends to the
        piano roll.  Does NOT pass data to the scorer.

        Parameters
        ----------
        song_time_ms : float
            Song time of the frame, already compensated for
            input latency by InputStream.
        f0_hz : float
            Estimated fundamental frequency (0.0 if unvoiced).
        voiced : bool
            Whether the frame is voiced.
        k_phrase : int
            Octave correction for the current phrase.
        """
        # O(1) per frame: one median step over the last 5 raw values
        # (identical output to smooth_f0 over the whole history, which
        # loops the same add() in order), one ring append, no repaint —
        # repaints are driven by the 60 Hz timer via set_position.
        self._live_k_phrase = k_phrase
        t_ms = float(song_time_ms)
        cov = getattr(self, "_take_cov", None)
        counted = True
        if cov is not None:
            segs = cov.segments
            counted = cov.feed(t_ms)
            if cov.segments != segs and segs > 0:
                LiveTakeMixin._on_live_segment(self)
        newest = getattr(self, "_live_newest_ms", None)
        if newest is None or t_ms > newest:
            self._live_newest_ms = t_ms
        stats = getattr(self, "_live_stats", None)
        if stats is not None:
            stats["frames"] += 1
            if voiced:
                stats["voiced"] += 1
        sung = bool(voiced) and f0_hz > 0
        raw = float(f0_hz) if sung else 0.0
        smoothed = self._median_filter.add(raw)
        shown = float(smoothed) if smoothed is not None else raw
        corrector = getattr(self, "_display_corrector", None)
        if corrector is None:
            LiveTakeMixin._show_live_frame(
                self, float(song_time_ms), shown if sung else 0.0, sung, counted)
        else:
            self._append_corrected(float(song_time_ms), shown, sung, counted)
        self.roll.set_live_k(k_phrase)

    def _show_live_frame(self, t_ms: float, f0: float, sung: bool, counted: bool) -> None:
        """Counted frames paint the line and move the ball; practice frames
        (rewound over already sung notes) only move the ball."""
        roll = self.roll
        if counted:
            append = getattr(roll, "append_live_frame_sorted", None) or roll.append_live_frame
            append(t_ms, f0, sung)
        else:
            roll.update_ball_only(t_ms, f0, sung)

    def _on_live_segment(self) -> None:
        """The song position jumped mid-take (seek): restart the display
        filters so nothing smooths across the jump."""
        self._median_filter.reset()
        if getattr(self, "_display_corrector", None) is not None:
            self._display_corrector.reset()
        pending = getattr(self, "_display_pending", None)
        if pending is not None:
            pending.clear()
        self._live_newest_ms = None
        self.roll.new_live_segment()

    def _append_corrected(
        self, song_time_ms: float, f0_hz: float, sung: bool, counted: bool = True
    ) -> None:
        """Display-only octave repair for brief tracker slips.

        The streaming corrector holds each frame back until two frames
        of context exist, so verdicts arrive ~20 ms late; they are
        matched back to their own timestamps from a pending queue.
        Voicing rides along untouched (the corrector never judges it).
        Scoring never sees any of this — it re-derives everything from
        the raw trace at stop().
        """
        # Confidence/RMS are dummies: the corrector reads voiced, f0 and
        # timestamps only (see StreamingOctaveCorrector._decide).
        probe = PitchFrame(song_time_ms, f0_hz, 1.0, -20.0, sung)
        self._display_pending.append((song_time_ms, sung, counted))
        for fixed in self._display_corrector.push(probe):
            past_ms, was_sung, was_counted = self._display_pending.popleft()
            LiveTakeMixin._show_live_frame(
                self, past_ms, float(fixed) if was_sung else 0.0, was_sung, was_counted)

    # ---- frame ---------------------------------------------------------

    def _live_flow_line(self) -> str:
        """One-line live pipeline counters for the per-second log.

        arrived — frames that reached on_live_frame since take start;
        voiced — of them with voiced=True (post display gate); in_window —
        frames inside the piano-roll visible window at the current cursor;
        segments — voiced runs handed to paint; ball — sung-midi range and
        voiced count since the previous line plus the current fall fraction
        (a narrow range with high voiced means the tracker is stuck, not
        the paint).  Each zero/non-zero pattern points at a different
        break, so all are logged, not just a total.
        """
        stats = getattr(self, "_live_stats", None) or {}
        arrived = stats.get("frames", 0)
        voiced = stats.get("voiced", 0)
        try:
            (wt, _wf, _wv), ranges = self.roll._segments_for_live_f0()
            in_window, segments = len(wt), len(ranges)
        except Exception:
            in_window, segments = -1, -1
        try:
            lo, hi, n = self.roll._ball.pop_span()
            drop = self.roll._ball.drop_fraction()
            ball = f"{lo:.1f}..{hi:.1f}x{n}" if lo is not None else "--"
            ball += f" drop={drop:.2f}"
        except Exception:
            ball = "?"
        meter = getattr(self, "_lag_meter", None)
        lag = meter.pop_summary() if meter is not None else None
        if lag is None:
            lag_txt = ""  # no take clock yet: keep the line as before
        else:
            p50, p95, p99, n = lag
            live_q = getattr(self, "_live_queue", None)
            queued = live_q.qsize() if live_q is not None else -1
            lag_txt = (
                f" lag_ms p50={p50:.0f} p95={p95:.0f} p99={p99:.0f} n={n} "
                f"offset={getattr(self, 'display_offset_ms', 0.0):+.0f} "
                f"queued={queued}"
            )
        return (
            f"live flow: arrived={arrived} voiced={voiced} "
            f"in_window={in_window} segments={segments} ball={ball}{lag_txt}"
        )

    def _reset_live_panels(self) -> None:
        """Panels back to dashes at take start."""
        self.score_label.setText("– / 100")
        for (key, caption) in TILE_DEFS:
            self._tile_labels[key].setText(f"{caption}\n–")
        LiveTakeMixin._show_panel_numbers(self, {})

    def _update_live_score(self) -> None:
        """Fold finished background scores into the panels; start new work.

        The number comes from ``LiveSession.live_score`` — the final
        pipeline over closed notes, smoothed here with a ~0.5 s EMA so
        it does not jump.  Nothing is scored twice and nothing is
        approximated: unfinished notes simply wait for their close.
        The full re-run fires only when a new note closed (same rule as
        scoring) — between closes the closed set is identical, so
        re-running would burn O(frames) for the same numbers.  The
        computation itself runs on a worker thread: on a long song it
        takes up to ~1 s, and running it here froze the window.
        """
        # Finished jobs first, newest last; a result from a previous take
        # (restart while it was in flight) is dropped, not painted.
        while True:
            try:
                perf, closed, seq = self._live_score_inbox.get_nowait()
            except queue.Empty:
                break
            if seq == self._live_take_seq:
                self._apply_live_score(perf, closed)
        session = self._live_session
        if session is None or self._live_clock is None:
            return
        if self._live_score_busy:
            return
        try:
            now_song_ms = float(self._live_clock())
        except Exception:
            return
        closed = session.closed_count(now_song_ms)
        if closed == self._live_last_closed:
            return
        self._live_score_busy = True
        threading.Thread(
            target=self._score_live_in_background,
            args=(session, now_song_ms, closed, self._live_take_seq),
            daemon=True,
        ).start()

    def _score_live_in_background(
        self, session, now_song_ms: float, closed: int, seq: int
    ) -> None:
        """Run one live-score pipeline off the GUI thread (18.3).

        2026-09-27: in a separate process when possible (live.score_in_process)
        — a ~1 s pure-Python recompute on a long song held the GIL against
        audio capture and painting.  This thread only snapshots the take and
        waits; the result is the same bit for bit (score_live_inputs)."""
        try:
            pool = LiveTakeMixin._live_score_pool(self)
            if pool is None:
                perf = session.live_score(now_song_ms)
            else:
                inputs = session.live_score_inputs(now_song_ms)
                perf = pool.submit(score_live_inputs, session._engine._config,
                                   session._chart, inputs).result(timeout=30.0)
        except Exception:
            logger.exception("live score background computation failed")
            perf = None
        self._live_score_inbox.put((perf, closed, seq))
        self._live_score_busy = False

    def _echo_reference(self):
        """The track as heard, for the echo canceller — only on speakers
        (headphones: nothing to cancel).  None: no cancelling."""
        if self._output_mode != om.SPEAKERS or not self.player.is_loaded:
            return None
        data = getattr(self.player, "_data", None)
        if data is None:
            return None
        try:
            from singer.audio.echo import reference_16k
            ref = reference_16k(data, self.player.samplerate)
        except Exception:
            logger.exception("echo reference failed; singing without echo cancelling")
            return None
        logger.info("speakers: echo cancelling on (%.0f s of reference)", ref.size / 16000.0)
        return ref

    def _live_score_pool(self):
        """The one worker process for live scores (created on first use);
        None when disabled in the config or it cannot start."""
        pool = getattr(self, "_score_pool", None)
        if pool is not None or getattr(self, "_score_pool_failed", False):
            return pool
        try:
            enabled = bool(_load_config_store().default.get("live", {})
                           .get("score_in_process", True))
        except Exception:
            enabled = False
        if not enabled:
            self._score_pool_failed = True
            return None
        try:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            pool = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
        except Exception:
            logger.exception("live score process could not start; scoring in a thread")
            self._score_pool_failed = True
            return None
        self._score_pool = pool
        return pool

    def _shutdown_live_score_pool(self) -> None:
        pool = getattr(self, "_score_pool", None)
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
            self._score_pool = None

    def _apply_live_score(self, perf, closed: int) -> None:
        """Paint one finished background result (None = failed, retry)."""
        if perf is None:
            return
        self._live_last_closed = closed
        alpha = 1.0 - math.exp(-1.0 / LIVE_SCORE_TAU_S)
        self._live_score_shown = _smooth_live_numbers(
            self._live_score_shown, perf, alpha
        )
        shown = self._live_score_shown
        self.score_label.setText(f"{format_score(shown['total'])} / 100")
        for key, caption in TILE_DEFS:
            self._tile_labels[key].setText(f"{caption}\n{format_score(shown[key])}")
        LiveTakeMixin._show_panel_numbers(self, shown)
        LiveTakeMixin._flash_finished_phrases(self, perf)

    def _flash_finished_phrases(self, perf) -> None:
        """✓ / score / «мимо» over each phrase as it finishes (2026-09-28)."""
        chart = getattr(self, "chart", None)
        clock = getattr(self, "_live_clock", None)
        done = getattr(self, "_flashed_phrases", None)
        if chart is None or clock is None or done is None or not perf.phrase_scores:
            return
        try:
            now = float(clock())
        except Exception:
            return
        for i, score in phrases_to_flash(chart.phrases, perf.phrase_scores, now,
                                         getattr(self, "_live_tol_post", 0.0),
                                         done):
            phrase = chart.phrases[i]
            pitched = [n.midi for n in phrase.notes if n.is_pitched]
            if not pitched:
                continue
            text, colour = phrase_flash(score)
            self.roll.flash_phrase(phrase.end_ms, max(pitched), text, colour)

    def _update_rec_pill(self) -> None:
        """Header "REC" pill while a take runs (user, 2026-09-28: "is my
        performance being saved?").  Blinks at 1 Hz; a practice attempt
        says plainly that it is not saved.  Called from the 60 Hz tick:
        the text is only set when it changes."""
        pill = getattr(self, "rec_pill", None)
        if pill is None:
            return
        live = self._live_session is not None
        if not live:
            if pill.isVisible():
                pill.hide()
            return
        practice = getattr(self, "_practice", None) is not None
        on = int(time.monotonic() * 2.0) % 2 == 0
        text = ("●" if on else "○") + ("  Отработка · не сохраняется" if practice
                                        else "  REC · сохраняется")
        if pill.text() != text:
            if pill.property("practice") != practice:
                pill.setProperty("practice", practice)
                pill.style().unpolish(pill)
                pill.style().polish(pill)
            pill.setText(text)
        if not pill.isVisible():
            pill.show()

    def _show_panel_numbers(self, shown: dict) -> None:
        """Score ring, header pill, hit / stability cards (song screen)."""
        ring = getattr(self, "score_ring", None)
        if ring is None:
            return
        total = shown.get("total")
        ring.set_value(total)
        self.score_pill.setText(f"★  {format_score(total)} / 100")
        for key, label, bar in (("pitch", self.hit_value, self.hit_bar),
                                ("stability", self.stab_value, self.stab_bar)):
            v = shown.get(key)
            label.setText("–" if v is None else f"{v:.0f}%")
            bar.setValue(bar_value(v))
