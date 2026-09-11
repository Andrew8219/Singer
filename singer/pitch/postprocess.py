"""Voicing gate (Req 7.1-7.6) and octave-jump correction (Req 8.1-8.5).

Both run identically for every backend (Req 6.10), and neither one ever
overwrites ``PitchFrame.f0_hz`` or ``confidence``: the raw trace is what
Req 20.1 stores so that a performance can be re-scored later by a better gate.
The gate expresses itself through ``voiced``; the corrector returns a separate
array of corrected frequencies and leaves the frames untouched.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Iterable

import numpy as np

from singer.pitch.base import PitchFrame


class VoicingGate:
    """Decides which frames carry a sung pitch.

    Processing is strictly one frame at a time, in order. That is not an
    implementation detail: if the noise floor were updated from a whole block
    before any decision, a frame's verdict would depend on frames that arrive
    later in the same block, and the result would change with the block size.
    Req 22.1 wants the same audio to produce the same score every time, so the
    gate must not be able to tell how the stream was chopped up.
    """

    def __init__(self, config: dict[str, Any], hop_ms: float) -> None:
        """
        Args:
            hop_ms: Frame spacing, taken from the backend. It is passed in
                rather than inferred from consecutive timestamps: a gap in the
                stream would then be read as one enormous frame, and every
                duration the gate tracks -- the noise window, the silence that
                defines an onset -- would be wrong for as long as it took to
                recover.
        """
        if hop_ms <= 0.0:
            raise ValueError("hop_ms must be positive")
        self.hop_ms = float(hop_ms)
        voicing = config["voicing"]
        self.min_confidence = float(voicing["min_confidence"])
        self.min_snr_db = float(voicing["min_snr_db"])
        self.attack_skip_ms = float(voicing["attack_skip_ms"])
        self.f0_min_hz = float(voicing["f0_min_hz"])
        self.f0_max_hz = float(voicing["f0_max_hz"])
        self.noise_percentile = float(voicing["noise_floor_percentile"])
        self.noise_window_s = float(voicing["noise_floor_window_s"])
        self.startup_threshold_db = float(voicing["startup_threshold_db"])
        self.noise_floor_min_db = float(voicing["noise_floor_min_db"])
        self.silence_gap_ms = float(voicing["silence_gap_ms"])
        self.reset()

    def reset(self) -> None:
        self._levels: deque[float] = deque()
        self._elapsed_ms = 0.0
        # We begin in silence, so the first sound counts as an onset. Stored as
        # a finite value: an infinity here would never come back down, because
        # adding a hop to it changes nothing, and the onset test would then be
        # true forever.
        self._silence_ms = self.silence_gap_ms
        self._attack_until_ms: float | None = None

    # ---- noise floor ---------------------------------------------------

    @property
    def noise_floor_db(self) -> float:
        """Current adaptive floor.

        For the first ``noise_floor_window_s`` there is no history to take a
        percentile of. Estimating from the handful of frames that have arrived
        would put the floor far too low and swallow the opening notes of a
        song, so a fixed conservative value from the config is used instead
        until the window has actually filled. This is a stated decision, not
        "whatever we happen to have".

        The history holds background-level frames only (see ``_process``):
        voiced frames are signal, not background, and must not move the
        percentile they are judged against.
        """
        # math constant: 1000.0 = секунды → мс (заполнение окна порога шума)
        if self._elapsed_ms < self.noise_window_s * 1000.0 or not self._levels:
            return self.startup_threshold_db
        percentile = float(np.percentile(np.fromiter(self._levels, dtype=np.float64),
                                         self.noise_percentile))
        # After true digital silence the percentile would chase the floor down
        # towards the quantisation noise and start calling it signal.
        return max(percentile, self.noise_floor_min_db)

    # ---- main pass -----------------------------------------------------

    def __call__(self, frames: Iterable[PitchFrame]) -> list[PitchFrame]:
        result = list(frames)
        for frame in result:
            self._process(frame)
        return result

    def _process(self, frame: PitchFrame) -> None:
        step_ms = self.hop_ms
        self._elapsed_ms += step_ms

        # The floor is judged from background history only: the current
        # frame never votes on its own verdict, and voiced frames never
        # feed the estimator at all.  Feeding every frame let the 3 s
        # percentile catch up with a sustained loud note, after which
        # `rms - floor >= min_snr_db` became unpassable and the gate went
        # deaf to the very signal it had accepted (line and score to zero
        # from ~3 s on a flat tone).  A frame that fails the SNR check is
        # background *by level* regardless of why it fails otherwise, so
        # only those frames teach the floor.  In particular a loud frame
        # rejected for low confidence (a tracker glitch mid-note) or an
        # out-of-range f0 (a whistle) must not raise the floor — otherwise
        # one glitch would lock out the notes that follow it.
        floor = self.noise_floor_db
        snr_ok = frame.rms_db - floor >= self.min_snr_db
        passes = (
            self.f0_min_hz <= frame.f0_hz <= self.f0_max_hz
            and frame.confidence >= self.min_confidence
            and snr_ok
        )

        # Req 7.5: the skip follows the start of SOUND, not the start of a
        # note. The pitch engine has no notion of notes and must not acquire
        # one -- that knowledge lives above it, in alignment.
        # Arm the skip once per onset. Re-arming it on every suppressed frame
        # would push its end forward in step with the frames it suppresses, and
        # the window would never close.
        if (
            passes
            and self._attack_until_ms is None
            and self._silence_ms >= self.silence_gap_ms
        ):
            self._attack_until_ms = frame.song_time_ms + self.attack_skip_ms

        if self._attack_until_ms is not None:
            if frame.song_time_ms < self._attack_until_ms:
                passes = False
            else:
                self._attack_until_ms = None

        self._silence_ms = (
            0.0 if passes else min(self._silence_ms + step_ms, self.silence_gap_ms)
        )

        if not snr_ok:
            self._levels.append(frame.rms_db)
            # math constant: 1000.0 = секунды → мс (ёмкость окна порога шума)
            capacity = max(1, int(round(self.noise_window_s * 1000.0 / step_ms)))
            while len(self._levels) > capacity:
                self._levels.popleft()

        # Req 20.1: only the verdict is written back.
        frame.voiced = bool(passes)


def _to_midi(frequencies: np.ndarray) -> np.ndarray:
    """Hz to MIDI, with non-positive frequencies mapped to NaN."""
    out = np.full(frequencies.shape, np.nan, dtype=np.float64)
    positive = frequencies > 0.0
    out[positive] = 69.0 + 12.0 * np.log2(frequencies[positive] / 440.0)
    return out


def _to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


class OctaveCorrector:
    """Repairs brief octave slips, the classic artefact of every tracker.

    A frame is a slip when it sits 11 to 13 semitones away from the median of
    its neighbours and stays there only briefly; a genuine octave leap by the
    singer lasts longer than ``max_jump_duration_ms`` and is left alone.

    Corrected frequencies are returned as a separate array. ``PitchFrame.f0_hz``
    keeps the raw estimate (Req 20.1).
    """

    def __init__(self, config: dict[str, Any]) -> None:
        octave = config["octave"]
        self.error_min = float(octave["error_min_semitones"])
        self.error_max = float(octave["error_max_semitones"])
        self.max_jump_ms = float(octave["max_jump_duration_ms"])
        self.lookahead = int(octave["max_lookahead_frames"])

    def correct(self, frames: list[PitchFrame]) -> list[float]:
        """Offline pass over a whole trace, using a centred window."""
        if not frames:
            return []
        raw = np.array(
            [f.f0_hz if f.voiced else 0.0 for f in frames], dtype=np.float64
        )
        midi = _to_midi(raw)
        hop_ms = self._hop_ms(frames)
        max_run = max(1, int(np.ceil(self.max_jump_ms / hop_ms)))
        # The reference median has to out-vote the slip itself. Inside a run of
        # R slipped frames, a window of +-W contains R-1 slipped neighbours and
        # 2W-(R-1) clean ones, so W must exceed R-1 or the median follows the
        # slip and the run is never recognised. With W tied to the real-time
        # lookahead of 2, nothing longer than two frames could ever be
        # repaired, and max_jump_duration_ms would be a number with no effect.
        return self._repair(midi, raw, max_run, width=max_run + 1)

    # ---- shared core ---------------------------------------------------

    def _repair(
        self, midi: np.ndarray, raw: np.ndarray, max_run: int, width: int
    ) -> list[float]:
        out = raw.copy()
        n = midi.size
        i = 0
        while i < n:
            if np.isnan(midi[i]):
                i += 1
                continue
            reference = self._neighbour_median(midi, i, width)
            if reference is None:
                i += 1
                continue
            offset = midi[i] - reference
            if not (self.error_min <= abs(offset) <= self.error_max):
                i += 1
                continue

            run = 1
            while (
                i + run < n
                and run < max_run + 1
                and not np.isnan(midi[i + run])
                and self.error_min <= abs(midi[i + run] - reference) <= self.error_max
            ):
                run += 1

            if run > max_run:
                # Sustained: this is the singer, not the tracker. Skip past it
                # so the following frames are judged against their own context.
                i += run
                continue

            shift = round(offset / 12.0) * 12.0
            for k in range(i, i + run):
                out[k] = _to_hz(midi[k] - shift)
            i += run
        return [float(max(0.0, v)) for v in out]

    def _neighbour_median(
        self, midi: np.ndarray, index: int, width: int
    ) -> float | None:
        lo = max(0, index - width)
        hi = min(midi.size, index + width + 1)
        neighbours = np.concatenate([midi[lo:index], midi[index + 1 : hi]])
        finite = neighbours[np.isfinite(neighbours)]
        if finite.size == 0:
            return None
        return float(np.median(finite))

    @staticmethod
    def _hop_ms(frames: list[PitchFrame]) -> float:
        # math constant: 10.0 = nominal pipeline hop in ms when unmeasurable (0/1 frames or flat clock)
        if len(frames) < 2:
            return 10.0  # math constant: номинальный hop (см. выше)
        step = frames[1].song_time_ms - frames[0].song_time_ms
        return step if step > 0.0 else 10.0  # math constant: номинальный hop (см. выше)


class StreamingOctaveCorrector:
    """The same repair, arranged so it can run while audio is still arriving.

    Deciding about a frame needs ``lookahead`` frames of context on both sides.
    In a live stream the later ones do not exist yet, so the corrector holds
    each frame back until they do: push frame *i* and you get frame *i - L*.
    The delay is real and is part of the latency budget of Req 26 -- which is
    the whole point of Req 8.5 asking for a bounded lookahead rather than an
    unbounded one.

    Anything that returns a verdict about frame *i* before frame *i + L* has
    been pushed is not causal, however closely its numbers match the offline
    pass.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self._core = OctaveCorrector(config)
        self.lookahead = self._core.lookahead
        self.reset()

    def reset(self) -> None:
        self._frames: list[PitchFrame] = []
        self._next_index = 0

    @property
    def delay_frames(self) -> int:
        """How far behind the input the output runs, in frames."""
        return self.lookahead

    def push(self, frame: PitchFrame) -> list[float]:
        """Accept one frame; return the verdicts it made decidable.

        Verdicts come out in frame order, each one exactly ``lookahead``
        frames behind the input. Emitting sooner would mean deciding without
        the context the decision needs; emitting out of order would put a
        repaired value on the wrong frame, which is worse than not repairing
        it at all.
        """
        self._frames.append(frame)
        newest = len(self._frames) - 1
        out: list[float] = []
        while self._next_index + self.lookahead <= newest:
            out.append(self._decide_at(self._next_index))
            self._next_index += 1
        return out

    def flush(self) -> list[float]:
        """Decide the tail, which will never get its full context."""
        out: list[float] = []
        while self._next_index < len(self._frames):
            out.append(self._decide_at(self._next_index))
            self._next_index += 1
        return out

    def _decide_at(self, index: int) -> float:
        lo = max(0, index - self.lookahead)
        hi = min(len(self._frames), index + self.lookahead + 1)
        return self._decide(self._frames[lo:hi], index - lo)

    def _decide(self, window: list[PitchFrame], centre: int) -> float:
        raw = np.array(
            [f.f0_hz if f.voiced else 0.0 for f in window], dtype=np.float64
        )
        midi = _to_midi(raw)
        hop_ms = OctaveCorrector._hop_ms(window)
        offline_run = max(1, int(np.ceil(self._core.max_jump_ms / hop_ms)))
        # A bounded lookahead cannot measure a run longer than it can see. With
        # L frames of context the longest slip whose end is observable is L
        # frames, so the live pass only repairs those and leaves anything
        # longer to the raw trace. The offline pass, which has the whole
        # recording, still repairs slips up to max_jump_duration_ms -- so a
        # performance re-scored later can come out slightly cleaner than it
        # looked live. That asymmetry is the price of causality, not a defect,
        # and it is bounded: at most max_jump_duration_ms of any single slip.
        max_run = min(offline_run, self.lookahead)
        repaired = self._core._repair(midi, raw, max_run, width=self.lookahead)
        return repaired[centre]
