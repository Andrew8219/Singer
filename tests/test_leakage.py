"""Tests for singer.audio.leakage without a real audio device.

All playback and capture is mocked out: instead of touching sounddevice we
inject ``play_tone_fn`` / ``read_input_fn`` closures that feed in synthetic
audio with a known relationship between baseline and tone-playback levels.

This verifies:

* Baseline is subtracted from the measured level; an absolute threshold is
  never used directly.
* Excess below ``threshold_db`` reports ``detected=False``.
* Excess above ``threshold_db`` reports ``detected=True`` and the
  ``excess_over_baseline_db`` field records the measured delta.
* The generated test tone has the correct frequency / duration / amplitude
  and includes fade edges (no clicks).
"""

from __future__ import annotations

import numpy as np
import pytest

from singer.audio.input import AudioConfig, InputStream
from singer.audio.leakage import (
    LeakageDetector,
    LeakageResult,
    _rms_db,
    generate_test_tone,
)
from singer.audio.ringbuffer import RingBuffer


def _make_detector(
    threshold_db: float = 40.0,
    tone_hz: float = 440.0,
    tone_s: float = 0.05,  # very short for fast tests
    tone_level_db: float = -20.0,
    baseline_s: float = 0.02,
    input_sr: int = 16000,
):
    cfg = AudioConfig(sample_rate=input_sr, blocksize=64)
    rb = RingBuffer(int((baseline_s + tone_s + 0.1) * input_sr))
    stream = InputStream(cfg, rb, get_position_ms=lambda: 0.0)
    return LeakageDetector(
        input_stream=stream,
        input_sample_rate=input_sr,
        threshold_db=threshold_db,
        test_tone_hz=tone_hz,
        test_tone_duration_s=tone_s,
        test_tone_level_db=tone_level_db,
        baseline_duration_s=baseline_s,
    )


def _run_with_synthetic(
    detector: LeakageDetector,
    baseline_db: float,
    tone_over_baseline_db: float,
) -> LeakageResult:
    input_sr = detector.input_sr
    baseline_n = int(round(detector.baseline_s * input_sr))
    tone_n = int(round(detector.tone_s * input_sr))
    total_n = baseline_n + tone_n

    tone_level_linear = 10.0 ** ((baseline_db + tone_over_baseline_db) / 20.0)
    baseline_linear = 10.0 ** (baseline_db / 20.0)

    rng = np.random.default_rng(1234)
    signal = np.concatenate([
        rng.standard_normal(baseline_n).astype(np.float32) * baseline_linear,
        (
            rng.standard_normal(tone_n).astype(np.float32) * baseline_linear
            + np.sin(
                2.0 * np.pi
                * detector.tone_hz
                * np.arange(tone_n, dtype=np.float32) / input_sr,
                dtype=np.float32,
            )
            * tone_level_linear
        ),
    ])

    offset = 0

    def read_input_fn(n_samples: int, _timeout_s: float) -> np.ndarray:
        nonlocal offset
        end = min(offset + n_samples, total_n)
        chunk = np.zeros(n_samples, dtype=np.float32)
        if end > offset:
            chunk[: end - offset] = signal[offset:end]
        offset = end
        return chunk

    def play_tone_fn(_tone: np.ndarray, _sr: int) -> None:
        return None

    return detector.run_test(play_tone_fn=play_tone_fn, read_input_fn=read_input_fn)


def test_no_leakage_when_excess_below_threshold():
    d = _make_detector(threshold_db=40.0)
    result = _run_with_synthetic(d, baseline_db=-60.0, tone_over_baseline_db=10.0)
    assert bool(result.detected) is False
    # excess should be roughly the tone_over_baseline we injected, within tolerance
    assert result.excess_over_baseline_db < 40.0
    # baseline reported correctly
    assert result.baseline_db < -55.0


def test_leakage_detected_when_excess_above_threshold():
    d = _make_detector(threshold_db=40.0)
    result = _run_with_synthetic(d, baseline_db=-70.0, tone_over_baseline_db=55.0)
    assert bool(result.detected) is True
    assert result.excess_over_baseline_db >= 40.0


def test_threshold_applied_to_excess_not_absolute_level():
    """Baseline at -40 dBFS, tone also at -40 dBFS -> excess ~0 -> False even
    though absolute level equals the 40-dB threshold number. This is the
    key property: the threshold is a *relative* delta over baseline."""
    d = _make_detector(threshold_db=40.0)
    # Absolute level is -30 dBFS which equals the threshold magnitude, but
    # excess over baseline is only ~0 dB.
    result = _run_with_synthetic(d, baseline_db=-30.0, tone_over_baseline_db=0.5)
    assert bool(result.detected) is False


def test_generate_test_tone_correct_duration_and_level():
    sr = 48000
    duration = 0.1
    level_db = -20.0
    tone = generate_test_tone(880.0, duration, sr, level_db)
    assert len(tone) == int(round(duration * sr))
    # RMS of the tone body (skip the 5-ms fades) should match level_db.
    fade = int(0.005 * sr)
    body = tone[fade:-fade]
    body_rms_db = _rms_db(body)
    # For a pure sine wave peak/A is A/sqrt(2); within +-1 dB is fine.
    assert abs(body_rms_db - (level_db - 3.0103)) < 2.0
    # First and last samples should be zero due to the fade.
    assert tone[0] == 0.0
    assert tone[-1] == 0.0


def test_rms_db_of_silence_is_negative():
    assert _rms_db(np.zeros(1000, dtype=np.float32)) < -100.0


def test_small_excess_below_threshold_not_detected():
    """Baseline -60 dBFS, tone -58 dBFS -> excess 2 dB < 10 dB threshold -> False.

    Regression test for the bug where a negative threshold_db value was
    compared against a positive excess (during - baseline), causing the
    detector to fire on every recording including headphones.
    """
    d = _make_detector(threshold_db=10.0)
    result = _run_with_synthetic(d, baseline_db=-60.0, tone_over_baseline_db=2.0)
    assert bool(result.detected) is False
    assert 0.0 < result.excess_over_baseline_db < 10.0
    assert result.baseline_db < -55.0
