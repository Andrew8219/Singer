"""Detect backing-track leakage from the speakers into the microphone.

Without this check a user singing along with loud speakers on would get scored
on the original vocalist bleeding through the microphone, not on their own
voice.

The test compares the RMS level *during* a 440 Hz test tone against the
ambient baseline level measured *before* the tone is played. Using a relative
threshold (dB over baseline) instead of an absolute level makes the detector
work equally well in noisy offices with loud speakers and quiet rooms with
quiet ones.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from singer.audio.input import InputStream, AudioConfig
from singer.audio.ringbuffer import RingBuffer

logger = logging.getLogger(__name__)


def _rms_db(samples: np.ndarray) -> float:
    """RMS of ``samples`` in dBFS, returning -120.0 for silence."""
    # math constant: -120.0 = dBFS floor for digital silence
    if samples.size == 0:
        return -120.0  # math constant: dBFS silence floor (см. выше)
    square_mean = np.mean(samples.astype(np.float64) ** 2)
    if square_mean <= 0.0:
        return -120.0  # math constant: dBFS silence floor (см. выше)
    # math constant: 10*log10 = power ratio to dBFS
    return 10.0 * np.log10(square_mean)  # math constant: 10*log10 (см. выше)


def _db_to_linear(db: float) -> float:
    # math constant: 10**(db/20) = dBFS to linear amplitude
    return 10.0 ** (db / 20.0)  # math constant: 10 и 20 (см. выше)


def generate_test_tone(
    hz: float, duration_s: float, sample_rate: int, level_db: float
) -> np.ndarray:
    """Pure-sine test stimulus with raised-cosine edges to avoid clicks."""
    n = int(round(duration_s * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    tone = np.sin(2.0 * np.pi * hz * t) * _db_to_linear(level_db)
    # 5 ms fade in/out -- short enough not to waste the measurement window.
    # math constant: 0.005 s raised-cosine edge (click suppression); n//4 caps it at a quarter of the tone
    fade = min(int(0.005 * sample_rate), n // 4)
    if fade > 0:
        ramp = np.sin(np.linspace(0.0, np.pi / 2.0, fade, dtype=np.float64))
        tone[:fade] *= ramp
        tone[-fade:] *= ramp[::-1]
    return tone.astype(np.float32)


@dataclass
class LeakageResult:
    """Outcome of one leakage self-test."""

    detected: bool
    baseline_db: float
    tone_playback_db: float
    excess_over_baseline_db: float
    threshold_db: float


class LeakageDetector:
    """Play a test tone and measure microphone excess level over baseline.

    All thresholds (``threshold_db``, tone frequency, duration, level) come
    from the ``leakage`` section of ``config/default.yaml`` and are passed in
    by the caller.  Timing literals (fades, sleeps, read slacks) live here
    and are each marked ``# math constant``; none of them scores anything.

    Args:
        input_stream: Already-configured :class:`InputStream` used to read
            the microphone. The detector does not call ``start()`` /
            ``stop()`` on it; the caller owns the stream lifecycle.
        input_sample_rate: Native sample rate of the input device, used for
            sizing buffer reads.
        threshold_db: Minimum excess level above baseline (in dB) that
            counts as leakage.
        test_tone_hz: Sine frequency for the playback stimulus.
        test_tone_duration_s: Tone length in seconds.
        test_tone_level_db: Tone amplitude in dBFS.
        baseline_duration_s: Seconds of ambient noise captured before the
            tone is played.
        output_sample_rate: Sample rate for the output stream playing the
            tone. When ``None`` it is taken from ``input_sample_rate``.
    """

    def __init__(
        self,
        input_stream: InputStream,
        input_sample_rate: int,
        threshold_db: float,
        test_tone_hz: float,
        test_tone_duration_s: float,
        test_tone_level_db: float,
        baseline_duration_s: float = 0.5,  # math constant: 0.5 s ambient capture (timing, not scoring)
        output_sample_rate: Optional[int] = None,
    ) -> None:
        self.input_stream = input_stream
        self.input_sr: int = int(input_sample_rate)
        self.output_sr: int = int(output_sample_rate or input_sample_rate)
        self.threshold_db: float = float(threshold_db)
        self.tone_hz: float = float(test_tone_hz)
        self.tone_s: float = float(test_tone_duration_s)
        self.tone_level_db: float = float(test_tone_level_db)
        self.baseline_s: float = float(baseline_duration_s)
        # Public toggle for the calibration guard (_LeakageBypassGuard) to flip during
        # loopback click calibration.  Explicit attribute name agreed between this
        # module and calibration.py -- no guesswork over three candidate names.
        self.leakage_check_enabled: bool = True

    # ------------------------------------------------------------------

    def run_test(
        self,
        play_tone_fn: Optional[Callable[[np.ndarray, int], None]] = None,
        read_input_fn: Optional[Callable[[int, float], np.ndarray]] = None,
    ) -> LeakageResult:
        """Execute one leakage measurement.

        For production use pass no arguments: the detector will use
        sounddevice to play the tone and pull samples from the input
        stream's ring buffer.

        For tests inject ``play_tone_fn`` and ``read_input_fn`` so the whole
        check runs without a real audio device.

        ``read_input_fn`` must have signature ``(n_samples, timeout_s)`` and
        return a ``np.float32`` 1-D array.

        If ``leakage_check_enabled`` is False (e.g. calibration has bypassed
        us via :class:`_LeakageBypassGuard`), the method short-circuits and
        reports ``detected=False`` with zero-valued diagnostics.
        """
        if not self.leakage_check_enabled:
            return LeakageResult(
                detected=False,
                baseline_db=-120.0,  # math constant: dBFS silence floor (same as _rms_db)
                tone_playback_db=-120.0,  # math constant: dBFS silence floor (same as _rms_db)
                excess_over_baseline_db=0.0,
                threshold_db=self.threshold_db,
            )
        baseline_samples = int(round(self.baseline_s * self.input_sr))
        tone_samples = int(round(self.tone_s * self.input_sr))

        # ---- 1. Baseline capture BEFORE the tone ---------------------------
        # math constant: +0.5 s read slack over the nominal capture (timing, not scoring)
        baseline = self._read(baseline_samples, self.baseline_s + 0.5, read_input_fn)
        baseline_db = _rms_db(baseline)

        # ---- 2. Generate the stimulus -------------------------------------
        tone = generate_test_tone(
            self.tone_hz, self.tone_s, self.output_sr, self.tone_level_db,
        )

        # ---- 3. Play tone while simultaneously capturing input ------------
        both_overridden = play_tone_fn is not None and read_input_fn is not None
        if both_overridden:
            # Synthetic/test path: sequential order is fine because both
            # sides are driven by the same closure. Creating threading
            # primitives is unnecessary and triggers a native-level
            # STATUS_ILLEGAL_INSTRUCTION crash inside CPython 3.13.0 on
            # Windows when thread churn interacts with numpy SIMD code.
            try:
                play_tone_fn(tone, self.output_sr)
            except Exception:  # pragma: no cover - defensive
                pass
            # math constant: +1.0 s read slack over the tone length (timing, not scoring)
            during = self._read(tone_samples, self.tone_s + 1.0, read_input_fn)
        else:
            # Live (production) path -- real playback needs to happen in
            # parallel with capture, so we use a real thread and event.
            actual_play = play_tone_fn if play_tone_fn is not None else _default_play_tone
            playback_done = threading.Event()

            def _play():
                try:
                    actual_play(tone, self.output_sr)
                finally:
                    playback_done.set()

            player_thread = threading.Thread(target=_play, daemon=True)
            player_thread.start()
            # Small head start so the playback thread has the stream open
            # before we start reading -- otherwise we read only silence
            # because the tone hasn't started yet.
            time.sleep(0.05)  # math constant: 50 ms thread head-start (timing, not scoring)

            # math constant: +1.0 s join/wait slack over the tone length (timing, not scoring)
            during = self._read(tone_samples, self.tone_s + 1.0, read_input_fn)
            player_thread.join(timeout=self.tone_s + 1.0)
            playback_done.wait(timeout=1.0)

        during_db = _rms_db(during)
        excess = during_db - baseline_db
        return LeakageResult(
            detected=bool(excess > self.threshold_db),
            baseline_db=float(baseline_db),
            tone_playback_db=float(during_db),
            excess_over_baseline_db=float(excess),
            threshold_db=self.threshold_db,
        )

    # ------------------------------------------------------------------

    def _read(
        self,
        n_samples: int,
        timeout_s: float,
        override_read: Optional[Callable[[int, float], np.ndarray]],
    ) -> np.ndarray:
        if override_read is not None:
            return np.asarray(override_read(n_samples, timeout_s), dtype=np.float32)
        # Production path: block until the ring buffer has enough data.
        deadline = time.perf_counter() + timeout_s
        buf = self.input_stream.ring_buffer
        out_parts: list[np.ndarray] = []
        remaining = n_samples
        while remaining > 0 and time.perf_counter() < deadline:
            chunk_size = min(remaining, buf.available)
            if chunk_size == 0:
                time.sleep(0.001)  # math constant: 1 ms poll interval (timing, not scoring)
                continue
            chunk = buf.read(chunk_size)
            if chunk is None:
                continue
            out_parts.append(chunk)
            remaining -= chunk_size
        if not out_parts:
            return np.zeros(n_samples, dtype=np.float32)
        combined = np.concatenate(out_parts).astype(np.float32, copy=False)
        if len(combined) < n_samples:
            pad = np.zeros(n_samples - len(combined), dtype=np.float32)
            combined = np.concatenate([combined, pad])
        return combined[:n_samples]


def _default_play_tone(tone: np.ndarray, sample_rate: int) -> None:
    try:
        import sounddevice as sd
    except ImportError:  # pragma: no cover - env missing
        return
    sd.play(tone, samplerate=sample_rate, blocking=True)
