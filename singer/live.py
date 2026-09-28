"""Live mode: the running take and the live-score snapshot.

Moved verbatim out of :mod:`singer.engine` (2026-09-28) so the offline
pipeline and the real-time capture path live in separate files.  The
scoring itself stays in :class:`singer.engine.PerformanceEngine`:
:class:`LiveSession` collects frames and, at :meth:`LiveSession.stop`,
hands them to the same pipeline as :meth:`PerformanceEngine.run_offline`.
:meth:`PerformanceEngine.start_live` builds the session.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from singer.chart.model import Chart, Note
from singer.engine import (
    PerformanceEngine,
    PerformanceResult,
    _make_backend,
    _make_phrase_normalizer,
)
from singer.pitch.base import PitchBackend, PitchFrame
from singer.pitch.postprocess import VoicingGate
from singer.scoring import levels
from singer.scoring.aggregate import PerformanceScore
from singer.take_coverage import TakeCoverage

#: A resume re-anchors a little before the last emitted frame at most by
#: clock granularity; frames up to it are not emitted twice.
RESUME_OVERLAP_MS = 60.0

# Clock drift (2026-09-27).  The take clock is the microphone's sample
# count; the song clock is the output device's.  Two sound cards run at
# slightly different real rates (0.01-0.1 %), so over a song the two drift
# apart by tens of ms.  The take follows the song slowly: every
# DRIFT_CHECK_MS of audio, the MEDIAN of (song position - take clock) over
# the last DRIFT_WINDOW_MS is taken; beyond DRIFT_DEADBAND_MS the take
# clock moves toward it by at most DRIFT_MAX_STEP_MS.  The median ignores
# a worker stall (blocks stamped late, then early) as long as it is under
# half the window — the reason the old ">250 ms = seek" guess failed.
DRIFT_WINDOW_MS = 4000.0
DRIFT_CHECK_MS = 250.0
DRIFT_DEADBAND_MS = 25.0
DRIFT_MAX_STEP_MS = 2.0


class LiveSession:
    """One ongoing live take (commit 15.1.4).

    Owns the pitch backend, the display gate, the collected raw frames +
    audio, and the capture stream.  Created by
    :meth:`PerformanceEngine.start_live`; finish with :meth:`stop`, which
    scores exactly like :meth:`PerformanceEngine.run_offline` and persists.

    Threading: :meth:`push_block` runs in the input worker thread (pitch
    per block, then sink forwarding).  :meth:`stop` snapshots under a lock;
    double ``stop()`` raises instead of writing a second DB row.
    """

    def __init__(
        self,
        *,
        engine: PerformanceEngine,
        chart: Chart,
        backend: PitchBackend,
        display_gate: VoicingGate,
        on_frame: Callable[[float, float, bool, int], None],
        started_at: str,
        db_path: Path | str | None = None,
        trace_dir: Path | str | None = None,
        keep_audio: bool | None = None,
        echo: Any | None = None,
    ) -> None:
        self._engine = engine
        self._chart = chart
        # Speakers (2026-09-27): singer.audio.echo.EchoCanceller removes the
        # played track from the mic before anything else sees it.  Its
        # output lags by a fixed number of samples; the take clock is
        # shifted by exactly that, so frame times stay exact.
        self._echo = echo
        self._echo_delay_ms = (echo.delay_samples * 1000.0 / 16000.0) if echo is not None else 0.0
        self._backend = backend
        self._display_gate = display_gate
        self._on_frame = on_frame
        self._started_at = started_at
        self._db_path = db_path
        self._trace_dir = trace_dir
        self._keep_audio = keep_audio
        self._lock = threading.Lock()
        self._raw: list[PitchFrame] = []
        self._audio_parts: list[np.ndarray] = []
        self._stream: Any | None = None
        self._stopped = False
        # --- live k tracker (task 19): the same normalizer scoring uses,
        # fed phrase by phrase as frames arrive.  Phrases iterate in chart
        # order — the same order run_offline scores — so the hysteresis
        # chain matches the final pass exactly.
        self._phrase_normalizer = _make_phrase_normalizer(engine._config)
        self._phrase_normalizer.reset()
        self._tol_pre_ms = float(engine._config["window"]["tol_pre_ms"])
        self._tol_post_ms = float(engine._config["window"]["tol_post_ms"])
        self._phrases = list(chart.phrases)
        self._phrase_idx = 0
        self._phrase_buffer: list[PitchFrame] = []
        self._live_k = 0
        # --- superblock accumulator (real input blocks are ~5 ms, far below
        # a pitch window) ---
        # Task 21A: the superblock size is the dominant voice->ball delay.
        # Frames only leave this session once a whole superblock is pitched,
        # so each emit carries (chunk - overlap) of NEW audio and the oldest
        # of it has waited that long.  The old hardcoded max(16000, ...)
        # = 1 s at 16 kHz made the ball trail the voice by ~1 s.  The frame
        # grid (window/hop) does not depend on this value — overlap is
        # hop-aligned and duplicates are dropped by exact timestamp — so
        # live == offline stays bitwise for any size (tests/test_live.py
        # pins that per size).  Floor: one window plus one hop, otherwise
        # an emit would carry no new frame.
        hop = int(getattr(backend, "hop_size", 160) or 160)
        frame_len = int(getattr(backend, "frame_length", 1024) or 1024)
        requested = int(engine._config["live"]["superblock_samples"])
        chunk = max(requested, frame_len + hop)
        self._chunk_samples = chunk + (-chunk % hop)
        overlap = frame_len + ((self._chunk_samples - frame_len) % hop)
        self._overlap_samples = overlap
        self._sample_rate = int(getattr(backend, "sample_rate", 16000) or 16000)
        self._buf = np.zeros(0, dtype=np.float32)
        self._base_ms: float | None = None
        self._consumed_samples = 0
        self._last_emitted_ms = float("-inf")
        # Seek-safe takes (2026-09-25): which song time was already sung.
        # Frames of a rewound, already sung stretch are practice — shown,
        # not stored; notes skipped by a forward seek are left out of the
        # score (see singer.take_coverage).
        self._coverage = TakeCoverage()
        # Song clock control (2026-09-26).  The take's clock is the input
        # sample count, anchored once; it is re-anchored ONLY when the
        # window says the song moved (seek, pause/resume, output change).
        # The old guess — "song position and sample clock disagree by
        # > 250 ms, so it was a seek" — also fired on a worker stall (a
        # GUI paint or a live score holding the GIL: blocks pile up and
        # are all stamped with the read-time position), and on pause
        # (position frozen): frames jumped forward, then back, and the
        # stretch after the jump became practice — neither painted nor
        # scored, the ball reset every time.
        self._drift: deque[tuple[float, float]] = deque()   # (take audio ms, error ms)
        self._audio_ms = 0.0          # audio pushed since the last anchor
        self._drift_next_ms = DRIFT_CHECK_MS
        self._drift_total_ms = 0.0    # correction applied so far (diagnostics)
        self._held = False            # song not moving: drop mic blocks
        self._await_motion = False    # released: re-anchor once it moves
        self._motion_ref: float | None = None

    def hold(self) -> None:
        """The song stops moving (pause, before a seek): mic blocks are
        dropped until :meth:`release` — silence in a paused song is not
        part of the take."""
        with self._lock:
            self._held = True
            self._await_motion = False
            self._motion_ref = None

    def release(self) -> None:
        """The song plays again (resume, after a seek).  The take
        re-anchors to the song clock at the first block where that clock
        has started moving (a restarted output stream reports its start
        position for one output latency first)."""
        with self._lock:
            self._held = False
            self._await_motion = self._base_ms is not None
            self._motion_ref = None

    def attach_stream(self, stream: Any) -> None:
        """Bind the capture stream (real InputStream or test fake)."""
        self._stream = stream

    @property
    def stats(self) -> Any | None:
        """InputStream.stats for the xrun readout (17.2), if a stream is set."""
        stream = self._stream
        return stream.stats if stream is not None and hasattr(stream, "stats") else None

    def push_block(self, samples_16k: np.ndarray, song_time_first_ms: float) -> None:
        """Accumulate one captured block; pitch whole superblocks, forward frames.

        Runs in the input worker thread.  Input blocks (~5 ms) are far
        shorter than a pitch window, so audio accumulates until a
        hop-aligned superblock is ready; consecutive superblocks overlap by
        ``frame_length`` (rounded to whole hops) so no cross-boundary window
        is lost, and re-emitted overlap frames are dropped by exact
        timestamp (grids align by construction at 16 kHz).  Blocks are
        assumed contiguous (true for the InputStream worker); blocks
        arriving after :meth:`stop` are ignored — they are outside the take.

        The display gate mutates only ``voiced`` flags (absolute verdicts);
        final scoring re-runs a FRESH gate over the same frames, so display
        prefixes never leak into scores.  f0 stays raw here — octave
        correction is scoring-only.
        """
        samples = np.asarray(samples_16k, dtype=np.float32)
        with self._lock:
            if self._stopped:
                return
            if self._held:
                return
            t_song = float(song_time_first_ms)
            t = t_song - self._echo_delay_ms
            if self._base_ms is None:
                self._base_ms = t
            elif self._await_motion:
                if self._motion_ref is None or t <= self._motion_ref + 0.5:
                    if self._motion_ref is None:
                        self._motion_ref = t
                    return
                self._await_motion = False
                self._resync(t)
                if self._echo is not None:
                    self._echo.reset_stream(t_song)
            else:
                self._track_drift(t, samples.size)
            if self._echo is not None:
                samples = self._echo.process(samples, t_song)
            self._audio_parts.append(samples)
            self._buf = np.concatenate([self._buf, samples]) if self._buf.size else samples
            while self._buf.size >= self._chunk_samples:
                self._emit_chunk(self._chunk_samples, final=False)
            # NOTE: the sub-frame tail (< frame_length at stop) is dropped;
            # see stop().  At most one pitch window per take is lost.

    def _track_drift(self, song_time_first_ms: float, n_samples: int) -> None:
        """Follow the song clock slowly (see DRIFT_*; lock held)."""
        expected = self._base_ms + (
            self._consumed_samples + self._buf.size) * 1000.0 / self._sample_rate
        self._drift.append((self._audio_ms, song_time_first_ms - expected))
        self._audio_ms += n_samples * 1000.0 / self._sample_rate
        while self._drift and self._drift[0][0] < self._audio_ms - DRIFT_WINDOW_MS:
            self._drift.popleft()
        if self._audio_ms < self._drift_next_ms:
            return
        self._drift_next_ms = self._audio_ms + DRIFT_CHECK_MS
        if self._drift[-1][0] - self._drift[0][0] < 0.9 * DRIFT_WINDOW_MS:
            return
        med = float(np.median([e for _a, e in self._drift]))
        if abs(med) <= DRIFT_DEADBAND_MS:
            return
        step = float(np.clip(med, -DRIFT_MAX_STEP_MS, DRIFT_MAX_STEP_MS))
        self._base_ms += step
        self._drift_total_ms += step
        self._drift = deque((a, e - step) for a, e in self._drift)

    def _resync(self, song_time_ms: float) -> None:
        """Re-anchor the take clock to the song (lock held).

        A jump back past the last emitted frame starts a new coverage
        segment (TakeCoverage sees the time go back); a resume at the same
        place continues the segment: frames already emitted are not
        re-emitted (``_last_emitted_ms`` kept), a gap below the seek
        threshold is not a seek.
        """
        self._base_ms = song_time_ms
        self._consumed_samples = 0
        self._buf = np.zeros(0, dtype=np.float32)
        self._drift.clear()
        self._audio_ms = 0.0
        self._drift_next_ms = DRIFT_CHECK_MS
        if song_time_ms < self._last_emitted_ms - RESUME_OVERLAP_MS:
            self._last_emitted_ms = float("-inf")
        # Live k: continue from the phrase at the new position; phrases
        # passed again are finalized with empty buffers (transparent to
        # the hysteresis), so the display k keeps its last value.  Same
        # phrase (resume after a pause): its collected frames stay.
        idx = 0
        while (idx < len(self._phrases)
               and self._phrases[idx].end_ms + self._tol_post_ms < song_time_ms):
            idx += 1
        if idx != self._phrase_idx:
            self._phrase_idx = idx
            self._phrase_buffer = []

    def _emit_chunk(self, size: int, *, final: bool) -> None:
        """Pitch ``size`` buffered samples as one chunk (lock must be held)."""
        chunk = self._buf[:size]
        t0 = self._base_ms + self._consumed_samples * 1000.0 / self._sample_rate
        frames = self._backend.process_block(chunk, t0)
        kept = [f for f in frames if f.song_time_ms > self._last_emitted_ms]
        if kept:
            self._last_emitted_ms = kept[-1].song_time_ms
        counted = [self._coverage.feed(f.song_time_ms) for f in kept]
        self._raw.extend(f for f, c in zip(kept, counted) if c)
        if not final:
            drop = size - self._overlap_samples
            self._buf = self._buf[drop:]
            self._consumed_samples += drop
        else:
            self._buf = np.zeros(0, dtype=np.float32)
            self._consumed_samples += size
        # Gate + sink run under the session lock (push order == frame order
        # for the stateful display gate).  on_frame MUST NOT block — the UI
        # passes a non-blocking queue put; blocking here stalls the worker.
        if kept:
            self._display_gate(kept)
            for f, c in zip(kept, counted):
                self._advance_phrase(f.song_time_ms)
                if c:
                    self._buffer_phrase_frame(f)
                self._on_frame(
                    f.song_time_ms, f.f0_hz, bool(f.voiced), self._live_k)

    def _advance_phrase(self, t_ms: float) -> None:
        """Finalize phrases whose window the stream has left behind.

        A phrase's k commits the moment a frame arrives past its window
        (end + tol_post): frames are time-ordered, so no later frame can
        belong to it anymore, and its buffer already holds the window's
        frames (raw f0 — isolated brief slips don't move a phrase median,
        so this agrees with the offline pass built on corrected f0).
        An empty buffer (silence / rest line) leaves the carried k
        unchanged — empty phrases are transparent to hysteresis, same as
        offline.  Several phrases may finalize on one frame
        (skipped/instrumental stretch).
        """
        while self._phrase_idx < len(self._phrases):
            phrase = self._phrases[self._phrase_idx]
            if t_ms <= phrase.end_ms + self._tol_post_ms:
                break
            result = self._phrase_normalizer.process_phrase(
                phrase, self._phrase_buffer)
            if result.k_semitones is not None:
                self._live_k = int(result.k_semitones)
            self._phrase_idx += 1
            self._phrase_buffer = []

    def _buffer_phrase_frame(self, frame: PitchFrame) -> None:
        """Collect a frame into the current phrase's window, if inside."""
        if self._phrase_idx >= len(self._phrases):
            return
        phrase = self._phrases[self._phrase_idx]
        if (phrase.start_ms - self._tol_pre_ms
                <= frame.song_time_ms
                <= phrase.end_ms + self._tol_post_ms):
            self._phrase_buffer.append(frame)

    def _finish_capture(self) -> tuple[list[PitchFrame], np.ndarray, TakeCoverage]:
        """Stop capture once: flush the tail, return (sorted raw frames,
        audio, coverage).  A second call raises instead of scoring twice."""
        with self._lock:
            if self._stopped:
                raise RuntimeError("LiveSession.stop() called twice")
            self._stopped = True
            frame_len = int(getattr(self._backend, "frame_length", 1024) or 1024)
            if self._buf.size >= frame_len:
                self._emit_chunk(int(self._buf.size), final=True)
            raw = list(self._raw)
            parts = list(self._audio_parts)
        # self._stream stays bound so session.stats (xrun readout) works after stop.
        if self._stream is not None and hasattr(self._stream, "stop"):
            self._stream.stop()
        raw.sort(key=lambda f: f.song_time_ms)
        if parts:
            audio = np.concatenate(parts).astype(np.float32)
        else:
            audio = np.zeros(0, dtype=np.float32)
        return raw, audio, self._coverage.copy()

    def stop_unsaved(
        self, keep: Callable[[Note], bool] | None = None,
    ) -> tuple[PerformanceScore, list]:
        """Stop and score like :meth:`stop`, but write nothing (practice
        attempts, 2026-09-28): no DB row, no trace, no WAV — a phrase sung
        twenty times must not enter the song's history or records.

        Same pipeline, same coverage rule; ``keep`` narrows the scored notes
        further (the practised phrase only).  Returns ``(score, note_rows)``.
        """
        raw, _audio, coverage = self._finish_capture()
        perf, note_rows, _working = self._engine._run_scoring_pipeline(
            self._chart, raw, self._backend,
            note_filter=lambda n: (coverage.note_counts(n.start_ms, n.end_ms)
                                   and (keep is None or keep(n))),
        )
        return perf, note_rows

    def stop(self) -> PerformanceResult:
        """Stop capture, score the collected frames, persist, return result."""
        raw, audio, coverage = self._finish_capture()
        return self._engine._score_raw_frames(
            self._chart, raw, self._backend, audio, self._started_at,
            db_path=self._db_path, trace_dir=self._trace_dir,
            keep_audio=self._keep_audio,
            note_filter=lambda n: coverage.note_counts(n.start_ms, n.end_ms),
        )

    def live_score(self, now_ms: float) -> PerformanceScore:
        """Score collected frames for notes whose window closed by now.

        Runs the SAME pipeline as :meth:`stop` (fresh gate, corrector,
        transpose, align, score, aggregate) over a snapshot of the frames
        collected so far, skipping notes with
        ``note.end_ms + tol_post > now_ms``.  Nothing is persisted, and the
        session state is untouched: the unflushed superblock tail is
        pitched as a read-only peek (same chunk grid :meth:`stop` will
        use, filtered to frames newer than the collected ones), so a later
        :meth:`stop` still sees every window exactly once.  Once the last
        window closes, the inputs match the final run and the result is
        bitwise identical to :meth:`stop` — that is the whole live number,
        no parallel formula.  Mid-take values may still move as phrase
        context grows; the UI smooths the display number.
        """
        return score_live_inputs(self._engine._config, self._chart,
                                 self.live_score_inputs(now_ms), backend=self._backend)

    def live_score_inputs(self, now_ms: float) -> "LiveScoreInputs":
        """Everything :meth:`live_score` needs, as plain picklable data
        (2026-09-27): the window runs the pipeline in a separate process
        (score_live_inputs) so a ~1 s recompute on a long song no longer
        competes with audio capture and painting for the GIL."""
        with self._lock:
            if self._stopped:
                raise RuntimeError("LiveSession.live_score() after stop()")
            # Deep copy: the pipeline's fresh gate rewrites voiced flags,
            # and the worker thread keeps appending beside us.  Scoring our
            # own copies means a preview can never disturb the take — the
            # final stop() re-derives every verdict from the raw fields.
            raw = [
                PitchFrame(
                    f.song_time_ms, f.f0_hz, f.confidence, f.rms_db, f.voiced
                )
                for f in self._raw
            ]
            tail = self._peek_tail_frames()
            if tail:
                latest = max(
                    (f.song_time_ms for f in raw), default=float("-inf")
                )
                if self._coverage.current is not None:
                    tail = [f for f in tail
                            if not self._coverage.is_new_segment(f.song_time_ms)]
                raw = raw + [f for f in tail
                             if f.song_time_ms > latest
                             and not self._coverage.in_closed(f.song_time_ms)]
            coverage = self._coverage.copy()
        return LiveScoreInputs(frames=frames_to_array(raw), coverage=coverage,
                               now_ms=float(now_ms))

    def closed_count(self, now_ms: float) -> int:
        """Notes whose window closed by ``now_ms`` (same rule as scoring).

        The UI uses this as a cheap recompute trigger: the live score can
        only gain notes when this grows, so a full pipeline re-run between
        note closes would burn O(frames) for an identical closed set.
        """
        tol_post = float(self._engine._config["window"]["tol_post_ms"])
        now = float(now_ms)
        with self._lock:
            coverage = self._coverage.copy()
        if coverage.current is None:   # nothing heard yet: the old count
            return sum(1 for phrase in self._chart.phrases for note in phrase.notes
                       if note.end_ms + tol_post <= now)
        return sum(
            1
            for phrase in self._chart.phrases
            for note in phrase.notes
            if coverage.note_counts(note.start_ms, note.end_ms, now_ms=now,
                                    tol_post_ms=tol_post)
        )

    def _peek_tail_frames(self) -> list[PitchFrame]:
        """Pitch the unflushed buffer without consuming it (lock held).

        Backends are deterministic functions of their input (yin is
        documented memoryless), so peeking the same samples :meth:`stop`
        will later flush yields bitwise-identical frames — and the later
        flush drops them as overlap duplicates by exact timestamp.
        """
        frame_len = int(getattr(self._backend, "frame_length", 1024) or 1024)
        if self._base_ms is None or self._buf.size < frame_len:
            return []
        t0 = self._base_ms + self._consumed_samples * 1000.0 / self._sample_rate
        return self._backend.process_block(self._buf.copy(), t0)


@dataclass
class LiveScoreInputs:
    """A live-score snapshot: frames (N x 5 float64: time, f0, confidence,
    rms, voiced), the take coverage and the song time.  Picklable."""

    frames: np.ndarray
    coverage: TakeCoverage
    now_ms: float


def frames_to_array(frames: list[PitchFrame]) -> np.ndarray:
    """PitchFrames -> (N, 5) float64; exact round trip (float64 in, out)."""
    out = np.empty((len(frames), 5), dtype=np.float64)
    for i, f in enumerate(frames):
        out[i] = (f.song_time_ms, f.f0_hz, f.confidence, f.rms_db, 1.0 if f.voiced else 0.0)
    return out


def frames_from_array(arr: np.ndarray) -> list[PitchFrame]:
    return [PitchFrame(float(r[0]), float(r[1]), float(r[2]), float(r[3]), bool(r[4] != 0.0))
            for r in np.asarray(arr, dtype=np.float64)]


def score_live_inputs(config: dict, chart: Chart, inputs: LiveScoreInputs,
                      backend: PitchBackend | None = None) -> PerformanceScore:
    """The live score of one snapshot — the same pipeline as the final
    score, over notes whose window closed by ``inputs.now_ms``.

    A plain function of picklable arguments, so it runs in a worker
    process (the window's ProcessPoolExecutor) or in-thread with the same
    result bit for bit.  ``backend`` only supplies the frame spacing; a
    fresh one is built from ``config`` when not given.
    """
    engine = PerformanceEngine.__new__(PerformanceEngine)
    engine._config = config
    engine._config_hash = ""
    engine._level = levels.PRO
    engine._config_store = None
    if backend is None:
        backend = _make_backend(config)
    coverage = inputs.coverage
    tol_post = float(config["window"]["tol_post_ms"])
    now = float(inputs.now_ms)
    perf_score, _note_rows, _working = engine._run_scoring_pipeline(
        chart, frames_from_array(inputs.frames), backend,
        note_filter=lambda n: coverage.note_counts(
            n.start_ms, n.end_ms, now_ms=now, tol_post_ms=tol_post),
    )
    return perf_score
