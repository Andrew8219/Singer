"""End-to-end performance pipeline (Task 15.1).

Two entry points:

* :meth:`PerformanceEngine.run_offline` — process a pre-recorded WAV through
  the same scoring pipeline as live mode, without touching audio devices.
  Required for determinism tests (Task 15.4) and the 10-run acceptance
  criterion (Req 17.3).

* :meth:`PerformanceEngine.start_live` — real-time mode backed by
  :class:`singer.audio.input.InputStream`.  Feeds frames into the UI via
  :meth:`singer.ui.main_window.MainWindow.on_live_frame`.

Phase order is a module-level constant so a single failing test can catch a
reversal.  The high-risk ordering is that :class:`PhraseOctaveNormalizer`
runs **before** :class:`NoteAligner` and :func:`score_note`: a swapped order
would not crash, it would merely hand aligner and scorer the wrong octave
reference and produce low-but-plausible scores that take days to trace back.
"""
from __future__ import annotations

import datetime as _dt
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np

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
from singer.chart.model import Chart, Note, Phrase
from singer.config.store import ConfigStore
from singer.pitch import YinBackend
from singer.pitch.base import PitchBackend, PitchFrame
from singer.pitch.postprocess import OctaveCorrector, VoicingGate
from singer.scoring import levels
from singer.scoring.aggregate import PerformanceScore, aggregate
from singer.scoring.align import NoteAligner, NoteAlignment
from singer.scoring.note_score import NoteScore, score_note
from singer.scoring.transpose import PhraseOctaveNormalizer, PhraseTransposeResult
from singer.storage.db import PerformanceDB
from singer.storage.traces import make_trace_filename, save_audio, save_trace


# ---------------------------------------------------------------------------
# Phase order
# ---------------------------------------------------------------------------

ScoringPhase = Literal[
    "voicing_gate",
    "octave_corrector",
    "phrase_transpose",
    "note_align",
    "note_score",
    "aggregate",
]

SCORING_PHASE_ORDER: tuple[ScoringPhase, ...] = (
    "voicing_gate",
    "octave_corrector",
    "phrase_transpose",
    "note_align",
    "note_score",
    "aggregate",
)
"""Hard-coded scoring phase order.

Phases whose relative order is critical (and whose reversal would silently
produce wrong scores instead of crashing):

1. ``phrase_transpose`` computes ``k_phrase`` per phrase.
2. ``note_align`` receives that ``k_phrase`` as a mandatory positional arg.
3. ``note_score`` receives that same ``k_phrase`` for pitch error.
4. ``aggregate`` is last because it consumes note scores.

``voicing_gate`` and ``octave_corrector`` are listed here for completeness
of the scoring pipeline; their relative order among themselves is also fixed
(gate first, then corrector applies only to voiced frames).

NOTE: the ordering constraint used to be enforced here with a module-level
assert.  That was removed on purpose: asserts are stripped by ``python -O``,
duplicate the dedicated test in ``tests/test_engine.py``, and interfere with
mutation testing.  The test file is the single source of truth.
"""


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class PerformanceResult:
    """Final result of one performance (offline or live).

    Scoring lives in :attr:`score`; the rest is provenance so later analysis
    can reproduce the run.
    """

    chart_hash: str
    config_hash: str
    backend_name: str
    score: PerformanceScore = field(
        default_factory=lambda: PerformanceScore(score=None),
    )
    trace_path: Path | None = None
    db_id: int | None = None
    note_rows: list = field(default_factory=list)
    """Per-note ``(index, NoteAlignment, NoteScore)`` for detail screens.

    Carries the real alignment flags (18.4 missed marks) — never
    re-derived from score patterns.  Empty only for results built by
    hand (tests); every engine run fills it.
    """


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_wav_mono_at_rate(
    wav_path: Path | str,
    target_rate: int,
) -> tuple[np.ndarray, int]:
    """Load a WAV file as float32 mono at *target_rate*.

    Raises ``ImportError`` when soundfile is not installed; raises on any
    decode failure.  If the file already has *target_rate* no resampling is
    performed, otherwise linear resampling is used (we score pitch, not
    timbre, and linear interpolation is adequate for short test WAVs; a
    production install would substitute a high-quality converter).
    """
    import soundfile as sf  # local import: engine must still importable with no audio

    data, src_rate = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if data.shape[1] > 1:
        mono = data.mean(axis=1, dtype=np.float32)
    else:
        mono = data.ravel()
    if int(src_rate) == int(target_rate):
        return mono, int(src_rate)
    ratio = float(target_rate) / float(src_rate)
    new_len = int(round(mono.size * ratio))
    if new_len <= 0:
        return np.zeros(0, dtype=np.float32), int(target_rate)
    xp = np.arange(mono.size, dtype=np.float64)
    fp = mono.astype(np.float64)
    x = np.arange(new_len, dtype=np.float64) / ratio
    resampled = np.interp(x, xp, fp).astype(np.float32)
    return resampled, int(target_rate)


def _apply_octave_correction(
    frames: list[PitchFrame],
    corrected_hz: list[float],
) -> list[PitchFrame]:
    """Return a new list of frames with f0_hz replaced by *corrected_hz*.

    PitchFrame is an attrs-like dataclass (see base.py) so we construct fresh
    instances to keep the original raw estimates intact.  Voiced flag and
    timestamps are copied verbatim — correction only touches f0.
    """
    assert len(frames) == len(corrected_hz)
    out: list[PitchFrame] = []
    for frame, new_f0 in zip(frames, corrected_hz):
        out.append(PitchFrame(
            song_time_ms=frame.song_time_ms,
            f0_hz=float(new_f0),
            confidence=frame.confidence,
            rms_db=frame.rms_db,
            voiced=frame.voiced,
        ))
    return out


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

    def stop(self) -> PerformanceResult:
        """Stop capture, score the collected frames, persist, return result."""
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
        coverage = self._coverage.copy()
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


def _make_echo(config: dict, reference: np.ndarray | None):
    """EchoCanceller for a take on speakers (config ``echo``), or None."""
    if reference is None:
        return None
    ecfg = dict(config.get("echo", {}) or {})
    if not ecfg.get("enabled", True):
        return None
    from singer.audio.echo import EchoCanceller

    return EchoCanceller(reference, filter_ms=float(ecfg.get("filter_ms", 256.0)),
                         pre_ms=float(ecfg.get("pre_ms", 64.0)), mu=float(ecfg.get("mu", 0.4)),
                         align=int(config.get("pitch", {}).get("yin_hop_size", 160)))


def _make_phrase_normalizer(config: dict) -> PhraseOctaveNormalizer:
    """One construction site for the octave normalizer (task 19).

    Offline scoring and the live k tracker must instantiate the exact
    same object from the exact same config keys — a second hardcoded
    copy would silently diverge the display octave from the scored one.
    """
    return PhraseOctaveNormalizer(
        hysteresis_semitones=float(config["transpose"]["hysteresis_semitones"]),
        accept_max_semitones=float(config["transpose"]["accept_max_semitones"]),
        tol_pre_ms=float(config["window"]["tol_pre_ms"]),
        tol_post_ms=float(config["window"]["tol_post_ms"]),
    )


def _make_backend(config: dict) -> PitchBackend:
    """Instantiate the pitch backend from config keys.

    Currently only ``yin`` is wired up — it has no optional dependencies.
    Other backends are gated behind explicit opt-in (see pitch/__init__.py).
    """
    backend_name = str(config.get("pitch", {}).get("backend", "yin"))
    if backend_name == "yin":
        return YinBackend(config)
    raise ValueError(
        f"Unsupported pitch backend {backend_name!r} for run_offline. "
        "Only 'yin' is wired up in the engine so far; it requires no model "
        "downloads and matches the project's default config."
    )


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class PerformanceEngine:
    """Orchestrates the full scoring pipeline.

    The engine owns no audio-device state across runs; create one per
    performance or reuse with explicit reset as preferred.
    """

    def __init__(self, config: ConfigStore, level: str | None = None) -> None:
        """``level``: difficulty (singer.scoring.levels) — its values are laid
        over the base config.  None = Professional, the base config itself
        (offline tools and tests keep the original rules)."""
        self._config_store = config
        self._level = levels.PRO if level is None else levels.normalize(level, config.default)
        if self._level == levels.PRO:
            self._config_hash = config.hash
            self._config: dict = config.default
        else:
            self._config = levels.apply(config.default, self._level)
            self._config_hash = ConfigStore.hash_of(self._config)

    @property
    def level(self) -> str:
        return self._level

    # ------------------------------------------------------------------ API

    def run_offline(
        self,
        chart: Chart,
        wav_path: Path | str,
        *,
        db_path: Path | str | None = None,
        trace_dir: Path | str | None = None,
        keep_audio: bool | None = None,
    ) -> PerformanceResult:
        """Score a pre-recorded WAV against *chart* (no audio hardware).

        Phase order (``SCORING_PHASE_ORDER``):
            load WAV → pitch → voicing_gate → octave_corrector →
            **sort by song_time_ms** → phrase_transpose → note_align →
            note_score → aggregate → trace + DB → PerformanceResult.

        The take is ALWAYS persisted: an NPZ trace of the scored frames,
        an optional WAV copy, and one DB take row with all note rows in a
        single transaction.  ``db_path`` / ``trace_dir`` / ``keep_audio``
        override the ``storage.*`` config (tests point them at ``tmp_path``;
        production uses ``storage.db_path`` / ``storage.trace_dir``).

        Determinism rules (Task 15.1 Obligatory):
            No ``time.time()``, no ``random`` without seed, no dict/set
            iteration order used as an outcome.  Phrase and note iteration
            always follows ``chart.phrases`` and ``phrase.notes`` in order.
            (``started_at`` and the trace filename differ per run by design —
            they are provenance, not scores.  Score determinism is covered
            by tests comparing only the score payload.)
        """
        cfg = self._config
        started_at = _dt.datetime.now(_dt.timezone.utc).isoformat()
        # -- 1. WAV → audio ------------------------------------------------
        backend = _make_backend(cfg)
        backend.reset()
        audio, _sr = _load_wav_mono_at_rate(wav_path, backend.sample_rate)

        # -- 2. Pitch -------------------------------------------------------
        raw_frames: list[PitchFrame] = []
        if audio.size > 0:
            raw_frames = backend.process_block(audio, block_start_ms=0.0)

        return self._score_raw_frames(
            chart, raw_frames, backend, audio, started_at,
            db_path=db_path, trace_dir=trace_dir, keep_audio=keep_audio,
        )

    def _run_scoring_pipeline(
        self,
        chart: Chart,
        raw_frames: list[PitchFrame],
        backend: PitchBackend,
        *,
        skip_open_after_ms: float | None = None,
        note_filter=None,
    ) -> tuple[
        PerformanceScore,
        list[tuple[int, NoteAlignment, NoteScore]],
        list[PitchFrame],
    ]:
        """Phases 1-6 over backend pitch frames (18.3 live score reuses this).

        The exact code that scores a finished take, parameterized by which
        notes may enter it.  ``skip_open_after_ms=None`` scores every note
        (offline, live stop).  A timestamp scores only notes whose window
        has closed (``note.end_ms + tol_post``): a note still being sung
        has no defined occupancy or duration, so it waits instead of
        entering half-scored.  There is no second scoring formula — the
        live number is this pipeline on a prefix of the frames, and once
        the last window closes the inputs match the final run bitwise.

        Returns ``(perf_score, note_rows, working_frames)`` — the trace
        persists the gated, corrected, sorted working frames.
        """
        cfg = self._config
        # -- 3. VoicingGate (phase #1) -------------------------------------
        gate = VoicingGate(cfg, hop_ms=backend.hop_ms)
        # VoicingGate.__call__ mutates each frame's .voiced in-place and
        # returns the same list.  Run it over the raw frame list so we can
        # hand it raw (uncorrected) voiced flags to OctaveCorrector.
        gate(raw_frames)

        # -- 4. OctaveCorrector (phase #2) ---------------------------------
        corrector = OctaveCorrector(cfg)
        corrected_f0 = corrector.correct(raw_frames)
        # Build working frames: same voiced/timestamps/rms/confidence, fixed f0
        working_frames = _apply_octave_correction(raw_frames, corrected_f0)

        # -- DETERMINISM SORT: worker-thread delivery order is non-deterministic
        #    in live mode.  Offline produces an in-order list from one block,
        #    but we sort anyway so the same guarantee holds for both modes and
        #    the downstream code never depends on arrival order.
        working_frames.sort(key=lambda f: f.song_time_ms)

        # -- 5. PhraseOctaveNormalizer (phase #3) --------------------------
        tol_pre = float(cfg["window"]["tol_pre_ms"])
        tol_post = float(cfg["window"]["tol_post_ms"])
        normalizer = _make_phrase_normalizer(cfg)
        normalizer.reset()

        # -- 6. NoteAligner (phase #4) -------------------------------------
        aligner = NoteAligner(
            tol_pre_ms=tol_pre,
            tol_post_ms=tol_post,
            pitch_tolerance_cents=float(cfg["alignment"]["pitch_tolerance_cents"]),
            missed_note_coverage=float(cfg["alignment"]["missed_note_coverage"]),
            hop_ms=backend.hop_ms,
        )

        # -- 7. score_note (phase #5) + aggregation (phase #6) -------------
        scoring_cfg = cfg["scoring"]
        all_note_scores: list[list[NoteScore]] = []
        all_notes: list[list[Note]] = []
        note_idx = 0
        transpose_results: list[PhraseTransposeResult] = []
        alignments_flat: list[NoteAlignment] = []
        note_rows: list[tuple[int, NoteAlignment, NoteScore]] = []

        for phrase in chart.phrases:
            phrase_scores: list[NoteScore] = []
            phrase_notes: list[Note] = []

            # Frames for this phrase, with window margins so tolerance
            # windows at phrase edges are not clipped.  (See transpose.py
            # docstring for the same note.)
            lo_ms = phrase.start_ms - tol_pre
            hi_ms = phrase.end_ms + tol_post
            phrase_frames = [
                f for f in working_frames
                if lo_ms <= f.song_time_ms <= hi_ms
            ]

            tr = normalizer.process_phrase(phrase, phrase_frames)
            transpose_results.append(tr)
            # NOTE: k_phrase falls back to 0 when a phrase has no valid pitched
            # frames.  This is safe because: (1) PhraseOctaveNormalizer
            # returned k_semitones=None only when n_valid_frames==0, meaning
            # no (frame, pitched note) pair existed for that phrase — so all
            # notes here are either unpitched rap (k is unused by definition) or
            # the phrase contains only silence (coverage will be 0 and all notes
            # flagged missed anyway; (2) the normalizer's internal hysteresis state
            # (_last_k) is intentionally NOT exposed publicly, and adding a public
            # accessor would widen API surface just to optimise the no-valid-frames
            # edge case, which currently has no observable effect on scores.
            k_phrase = int(tr.k_semitones) if tr.k_semitones is not None else 0

            note_alignments = aligner.align_notes(
                phrase.notes,
                phrase_frames,
                k_phrase,
                first_index=note_idx,
            )
            alignments_flat.extend(note_alignments)

            for alignment in note_alignments:
                note = alignment.note
                if (
                    skip_open_after_ms is not None
                    and note.end_ms + tol_post > skip_open_after_ms
                ):
                    # Live preview: this window is still open, so the
                    # occupancy and duration it would report are undefined.
                    continue
                if note_filter is not None and not note_filter(note):
                    # Live take: skipped by a seek, or (preview) still open.
                    continue
                phrase_notes.append(note)
                ns = score_note(
                    alignment,
                    alignment.frames,
                    k_phrase=k_phrase,
                    pitch_c50_cents=float(scoring_cfg["pitch_c50_cents"]),
                    pitch_curve=scoring_cfg.get("pitch_curve"),
                    rhythm_gamma=float(scoring_cfg["rhythm_gamma"]),
                    duration_tolerance=float(scoring_cfg["duration_tolerance"]),
                    duration_d50=float(scoring_cfg["duration_d50"]),
                    stability_s50_cents=float(scoring_cfg["stability_s50_cents"]),
                    stability_min_note_ms=float(scoring_cfg["stability_min_note_ms"]),
                    hop_ms=backend.hop_ms,
                    # 17.3: weights and vibrato thresholds live in the config;
                    # the engine threads them so config_hash is truthful.
                    weights=dict(scoring_cfg.get("weights", {})) or None,
                    vibrato_params=dict(cfg.get("vibrato", {})) or None,
                )
                phrase_scores.append(ns)
                note_rows.append((alignment.note_index, alignment, ns))

            note_idx += len(phrase.notes)

            all_note_scores.append(phrase_scores)
            all_notes.append(phrase_notes)

        perf_score = aggregate(
            all_note_scores,
            all_notes,
            golden_weight=float(scoring_cfg["golden_weight"]),
        )
        # 18.4: the results screen shows the phrase octave offset (when
        # non-zero) with the gate flag — attached here, where the
        # transpose results still line up 1:1 with the phrase scores.
        for ps, tr in zip(perf_score.phrase_scores, transpose_results):
            ps.octave_offset = tr.k_semitones
            ps.octave_rejected = bool(tr.octave_rejected)
        return perf_score, note_rows, working_frames

    def _score_raw_frames(
        self,
        chart: Chart,
        raw_frames: list[PitchFrame],
        backend: PitchBackend,
        audio: np.ndarray,
        started_at: str,
        *,
        db_path: Path | str | None = None,
        trace_dir: Path | str | None = None,
        keep_audio: bool | None = None,
        note_filter=None,
    ) -> PerformanceResult:
        """Score backend pitch frames (shared by offline and live paths).

        Offline calls this with whole-signal frames; live calls it at stop
        with the frames collected block-by-block.  A FRESH VoicingGate runs
        here in both cases, so display-time gating (live prefixes) never
        leaks into scores.  ``started_at`` is the take start captured by
        the caller (run_offline / start_live), not the scoring time.
        """
        cfg = self._config
        perf_score, note_rows, working_frames = self._run_scoring_pipeline(
            chart, raw_frames, backend, note_filter=note_filter
        )

        # -- 8. Persist: trace + optional WAV + DB take (commit 15.1.3) ----
        chart_hash = str(chart.hash) if chart.hash is not None else ""
        storage_cfg = cfg.get("storage", {})
        resolved_db = Path(db_path) if db_path is not None else Path(
            str(storage_cfg.get("db_path", "~/.singer/performances.db"))
        ).expanduser()
        resolved_traces = Path(trace_dir) if trace_dir is not None else Path(
            str(storage_cfg.get("trace_dir", "~/.singer/traces/"))
        ).expanduser()
        resolved_keep_audio = keep_audio if keep_audio is not None else bool(
            storage_cfg.get("keep_audio", True)
        )
        trace_path, audio_path, db_id = self._persist_take(
            chart=chart,
            chart_hash=chart_hash,
            started_at=started_at,
            backend_name=backend.name,
            backend_hop_ms=backend.hop_ms,
            backend_sample_rate=backend.sample_rate,
            audio=audio,
            frames=working_frames,
            perf_score=perf_score,
            note_rows=note_rows,
            db_path=resolved_db,
            trace_dir=resolved_traces,
            keep_audio=resolved_keep_audio,
        )

        # -- 9. Assemble result --------------------------------------------
        return PerformanceResult(
            chart_hash=chart_hash,
            config_hash=self._config_hash,
            backend_name=backend.name,
            score=perf_score,
            trace_path=trace_path,
            db_id=db_id,
            note_rows=note_rows,
        )

    # ------------------------------------------------------- persistence

    def _persist_take(
        self,
        *,
        chart: Chart,
        chart_hash: str,
        started_at: str,
        backend_name: str,
        backend_hop_ms: float,
        backend_sample_rate: int,
        audio: np.ndarray,
        frames: list[PitchFrame],
        perf_score: PerformanceScore,
        note_rows: list[tuple[int, NoteAlignment, NoteScore]],
        db_path: Path,
        trace_dir: Path,
        keep_audio: bool,
    ) -> tuple[Path, Path | None, int]:
        """Write the NPZ trace, the optional WAV, and the DB take row.

        The trace stores the *scored* frames (post-gate, post-corrector —
        exactly what the alignment and the scores were computed from), not
        the raw backend output.  Returns ``(trace_path, audio_path|None,
        take_id)``.  The DB insert is one transaction (take + all notes).
        """
        trace_dir.mkdir(parents=True, exist_ok=True)
        trace_path = trace_dir / make_trace_filename(
            chart_hash or "nochart", started_at
        )
        save_trace(
            trace_path,
            f0_hz=np.array([f.f0_hz for f in frames], dtype=np.float64),
            confidence=np.array([f.confidence for f in frames], dtype=np.float64),
            rms_db=np.array([f.rms_db for f in frames], dtype=np.float64),
            voiced=np.array([bool(f.voiced) for f in frames], dtype=bool),
            timestamps_ms=np.array(
                [f.song_time_ms for f in frames], dtype=np.float64
            ),
            backend=backend_name,
            hop_ms=backend_hop_ms,
            sample_rate=backend_sample_rate,
            chart_hash=chart_hash,
            config_hash=self._config_hash,
        )
        audio_path: Path | None = None
        if keep_audio:
            audio_path = trace_path.with_suffix(".wav")
            save_audio(audio_path, np.asarray(audio, dtype=np.float32),
                       backend_sample_rate)
        engine_version = str(
            self._config.get("engine", {}).get("version", "unknown")
            if isinstance(self._config.get("engine"), dict) else "unknown"
        )
        with PerformanceDB(db_path) as db:
            db_id = db.insert_take_simple(
                chart_hash=chart_hash,
                song_title=str(getattr(chart, "title", "") or ""),
                artist=str(getattr(chart, "artist", "") or ""),
                started_at=started_at,
                backend=backend_name,
                config_hash=self._config_hash,
                engine_version=engine_version,
                input_device="offline",
                measured_latency_ms=None,
                trace_path=str(trace_path),
                audio_path=str(audio_path) if audio_path is not None else None,
                performance=perf_score,
                note_scores=note_rows,
                level=self._level,
            )
        return trace_path, audio_path, db_id

    def start_live(
        self,
        chart: Chart,
        *,
        on_frame: Callable[[float, float, bool, int], None] | None = None,
        get_position_ms: Callable[[], float] | None = None,
        audio_config: Any | None = None,
        input_latency_ms: float = 0.0,
        stream_factory: Callable[[Callable[[np.ndarray, float], None]], Any] | None = None,
        db_path: Path | str | None = None,
        trace_dir: Path | str | None = None,
        keep_audio: bool | None = None,
        echo_reference: np.ndarray | None = None,
    ) -> LiveSession:
        """Start live capture + scoring against *chart* (commit 15.1.4).

        Each captured 16 kHz block is pitched in the input worker thread;
        frames are collected for the final score AND forwarded to
        ``on_frame(song_time_ms, f0_hz, voiced, k_phrase)`` for the live
        line.  ``session.stop()`` scores the collected frames through the
        same phases as :meth:`run_offline`, persists, and returns the
        result.

        Args:
            on_frame: UI sink (e.g. ``MainWindow.on_live_frame``).  Called
                from the worker thread — the UI must marshal to its own
                thread (MainWindow drains a queue in ``_tick``).
            get_position_ms: song clock (``AudioPlayer.position_ms``).
                Required when the engine builds the real InputStream.
            audio_config: override for the ``audio`` config section
                (sample_rate, blocksize, device, buffer_size_s).
            input_latency_ms: measured loopback latency (0.0 = uncalibrated;
                InputStream warns in that case).
            stream_factory: ``factory(on_audio_block) -> stream`` with
                ``start()`` / ``stop()`` / ``stats``.  Tests inject a fake;
                production passes None for a real InputStream (needs
                sounddevice hardware — raises without it).

        Live k tracking (task 19): each frame carries the octave offset
        committed by the last fully-finished phrase, computed by the same
        ``PhraseOctaveNormalizer`` scoring uses — not a parallel formula.
        A phrase's own k commits only after its window closes (the
        normalizer needs the whole phrase, exactly like the offline pass),
        so the displayed k lags the sung phrase by one: the first phrase
        shows the initial 0, every later phrase shows its predecessor's
        committed k, and a singer holding one octave choice sees the
        correct coloring from the second phrase on for the whole take.
        Scores still use the full pipeline at :meth:`stop`.
        """
        cfg = self._config
        started_at = _dt.datetime.now(_dt.timezone.utc).isoformat()
        backend = _make_backend(cfg)
        backend.reset()
        session = LiveSession(
            engine=self,
            chart=chart,
            backend=backend,
            display_gate=VoicingGate(cfg, hop_ms=backend.hop_ms),
            on_frame=on_frame or (lambda _t, _f, _v, _k: None),
            started_at=started_at,
            db_path=db_path,
            trace_dir=trace_dir,
            keep_audio=keep_audio,
            echo=_make_echo(cfg, echo_reference),
        )
        if stream_factory is not None:
            stream = stream_factory(session.push_block)
        else:
            if get_position_ms is None:
                raise ValueError(
                    "start_live needs get_position_ms (song clock) unless "
                    "stream_factory is given"
                )
            from singer.audio.input import AudioConfig, InputStream
            from singer.audio.ringbuffer import RingBuffer

            audio_cfg = dict(cfg.get("audio", {}))
            if audio_config is not None:
                audio_cfg.update(dict(audio_config))
            sample_rate = int(audio_cfg.get("sample_rate", 48000))
            blocksize = int(audio_cfg.get("blocksize", 256))
            buffer_s = float(audio_cfg.get("buffer_size_s", 2.0))
            device = audio_cfg.get("device", None)
            stream = InputStream(
                AudioConfig(
                    sample_rate=sample_rate, blocksize=blocksize, device=device
                ),
                RingBuffer(max(1, int(round(sample_rate * buffer_s)))),
                get_position_ms,
                input_latency_ms=float(input_latency_ms),
                on_audio_block=session.push_block,
            )
        session.attach_stream(stream)
        stream.start()
        return session

    # ------------------------------------------------------------- internal
