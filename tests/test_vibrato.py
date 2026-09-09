"""Tests for singer.scoring.vibrato — vibrato detector (Req 16.1–16.6).

Covers:
    Extent boundaries — signals with extent well above and below bounds.
    Rate boundaries   — LSQ grid 4.0–8.0 Hz; out-of-range rates not detected.
    Period count      — exactly min_periods and one fewer, at a safe rate.
    Short notes       — below min_note_ms → no vibrato.
    Stability bonus   — vibrato subtracted → higher stability than equal-std noise.
    Unvoiced gaps     — every other frame unvoiced, still detects.
    Flat pitch        — no vibrato → not detected.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from singer.chart.model import Note, NoteType
from singer.pitch.base import PitchFrame
from singer.scoring.vibrato import detect_vibrato


# ---------------------------------------------------------------------------
# Defaults matching config/default.yaml
# ---------------------------------------------------------------------------

HOP_MS = 10.0
MIN_NOTE_MS = 300.0
RATE_MIN_HZ = 4.0
RATE_MAX_HZ = 8.0
EXTENT_MIN = 20.0
EXTENT_MAX = 150.0
MIN_PERIODS = 2
PROMINENCE_THRESH = 0.6


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_note(
    midi: int = 69,
    start_ms: float = 0.0,
    duration_ms: float = 500.0,
) -> Note:
    return Note(
        type=NoteType.NORMAL,
        start_beat=0,
        length_beats=1,
        pitch=midi - 60,
        text="la",
        start_ms=start_ms,
        end_ms=start_ms + duration_ms,
        midi=midi,
        is_scored=True,
        is_pitched=True,
        weight=duration_ms,
    )


def vibrato_frames(
    midi: int,
    duration_ms: float,
    rate_hz: float,
    extent_cents: float,
    *,
    hop_ms: float = HOP_MS,
    noise_std: float = 0.0,
) -> list[PitchFrame]:
    """Generate F0 frames with sinusoidal vibrato at the given rate and extent.

    Extent is peak-to-trough in cents.  The sinusoidal amplitude is
    extent/2 cents.
    """
    expected_hz = 440.0 * (2.0 ** ((midi - 69) / 12.0))
    n_frames = max(1, int(round(duration_ms / hop_ms)))
    rng = np.random.default_rng(42)
    frames: list[PitchFrame] = []
    for i in range(n_frames):
        t = i * hop_ms
        cents_mod = (extent_cents / 2.0) * math.sin(2.0 * math.pi * rate_hz * t / 1000.0)
        f0 = expected_hz * (2.0 ** (cents_mod / 1200.0))
        if noise_std > 0:
            f0 *= 2.0 ** (rng.normal(0, noise_std / 1200.0))
        frames.append(PitchFrame(
            song_time_ms=t,
            f0_hz=f0,
            confidence=1.0,
            rms_db=-20.0,
            voiced=True,
        ))
    return frames


def flat_frames(
    midi: int,
    duration_ms: float,
    *,
    hop_ms: float = HOP_MS,
    noise_std: float = 0.0,
) -> list[PitchFrame]:
    """Generate F0 frames with no vibrato (flat pitch)."""
    expected_hz = 440.0 * (2.0 ** ((midi - 69) / 12.0))
    n_frames = max(1, int(round(duration_ms / hop_ms)))
    rng = np.random.default_rng(99)
    frames: list[PitchFrame] = []
    for i in range(n_frames):
        t = i * hop_ms
        f0 = expected_hz
        if noise_std > 0:
            f0 *= 2.0 ** (rng.normal(0, noise_std / 1200.0))
        frames.append(PitchFrame(
            song_time_ms=t,
            f0_hz=f0,
            confidence=1.0,
            rms_db=-20.0,
            voiced=True,
        ))
    return frames


# ---------------------------------------------------------------------------
# 1. Extent boundaries — clear signals, well inside bounds
# ---------------------------------------------------------------------------


def test_extent_above_lower_bound():
    """Extent = 40 cents (above 20) at 5 Hz, 500 ms → vibrato detected.

    The joint trend+sinusoid fit recovers the true extent on clean
    synthetic vibrato.
    """
    note = make_note(duration_ms=500)
    frames = vibrato_frames(69, 500, rate_hz=5.0, extent_cents=40.0)
    r = detect_vibrato(frames, note)
    assert r.detected is True
    assert r.extent_cents is not None
    assert r.extent_cents >= EXTENT_MIN


def test_extent_below_upper_bound():
    """Extent = 120 cents (well below 150) at 5 Hz, 500 ms → vibrato detected."""
    note = make_note(duration_ms=500)
    frames = vibrato_frames(69, 500, rate_hz=5.0, extent_cents=120.0)
    r = detect_vibrato(frames, note)
    assert r.detected is True
    assert r.extent_cents is not None
    assert r.extent_cents <= EXTENT_MAX


def test_extent_too_small():
    """Extent = 5 cents at 5 Hz, 500 ms → no vibrato (below extent_min_cents)."""
    note = make_note(duration_ms=500)
    frames = vibrato_frames(69, 500, rate_hz=5.0, extent_cents=5.0)
    r = detect_vibrato(frames, note)
    assert r.detected is False


def test_extent_too_large():
    """Extent = 300 cents at 5 Hz, 500 ms → no vibrato (above extent_max_cents)."""
    note = make_note(duration_ms=500)
    frames = vibrato_frames(69, 500, rate_hz=5.0, extent_cents=300.0)
    r = detect_vibrato(frames, note)
    assert r.detected is False


# ---------------------------------------------------------------------------
# 2. Rate boundaries — LSQ grid 4.0–8.0 Hz
# ---------------------------------------------------------------------------


def test_rate_at_grid_lower_bound():
    """Rate = 4.5 Hz (on grid) at 1000 ms → vibrato detected.

    1000 ms × 4.5 Hz = 4.5 periods, well above min_periods=2.
    """
    note = make_note(duration_ms=1000)
    frames = vibrato_frames(69, 1000, rate_hz=4.5, extent_cents=60.0)
    r = detect_vibrato(frames, note)
    assert r.detected is True
    assert r.rate_hz is not None
    assert r.rate_hz == pytest.approx(4.5, abs=0.5)


def test_rate_at_grid_upper_bound():
    """Rate = 8.0 Hz (on grid) at 500 ms → vibrato detected.

    500 ms × 8 Hz = 4 periods.
    """
    note = make_note(duration_ms=500)
    frames = vibrato_frames(69, 500, rate_hz=8.0, extent_cents=60.0)
    r = detect_vibrato(frames, note)
    assert r.detected is True
    assert r.rate_hz is not None
    assert r.rate_hz == pytest.approx(8.0, abs=0.1)


def test_rate_below_grid():
    """Rate = 3.0 Hz (below grid) → no vibrato.

    Even if the LSQ fits some energy at 4.0 Hz, the true rate is outside the
    search range and the fit should not pass the R² threshold for a 3 Hz signal.
    """
    note = make_note(duration_ms=800)
    frames = vibrato_frames(69, 800, rate_hz=3.0, extent_cents=60.0)
    r = detect_vibrato(frames, note)
    # 3 Hz has only 2.4 periods in 800 ms; the LSQ at 4.0 Hz captures
    # partial energy but R² should be below threshold for a clean signal.
    assert r.detected is False


def test_rate_above_grid():
    """Rate = 10.0 Hz (above grid) → no vibrato.

    10 Hz at 500 ms = 5 periods, but the frequency is outside [4, 8].
    """
    note = make_note(duration_ms=500)
    frames = vibrato_frames(69, 500, rate_hz=10.0, extent_cents=60.0)
    r = detect_vibrato(frames, note)
    assert r.detected is False


# ---------------------------------------------------------------------------
# 3. Period count — at a safe frequency (5 Hz, on grid)
# ---------------------------------------------------------------------------


def test_exactly_min_periods():
    """500 ms at 5 Hz = 2.5 periods → vibrato detected."""
    note = make_note(duration_ms=500)
    frames = vibrato_frames(69, 500, rate_hz=5.0, extent_cents=60.0)
    r = detect_vibrato(frames, note)
    assert r.detected is True


def test_one_fewer_than_min_periods():
    """300 ms at 5 Hz = 1.5 periods → no vibrato.

    min_periods=2 requires 400 ms at 5 Hz; 300 ms is the minimum note
    duration and clearly below the threshold even if the detected rate
    drifts upward.
    """
    note = make_note(duration_ms=300)
    frames = vibrato_frames(69, 300, rate_hz=5.0, extent_cents=60.0)
    r = detect_vibrato(frames, note)
    assert r.detected is False


# ---------------------------------------------------------------------------
# 4. Short notes — below min_note_ms
# ---------------------------------------------------------------------------


def test_note_below_min_note_ms():
    """200 ms note → no vibrato regardless of signal."""
    note = make_note(duration_ms=200)
    frames = vibrato_frames(69, 200, rate_hz=5.0, extent_cents=60.0)
    r = detect_vibrato(frames, note)
    assert r.detected is False
    assert r.rate_hz is None
    assert r.extent_cents is None
    assert r.component is None


# ---------------------------------------------------------------------------
# 5. Flat pitch → no vibrato
# ---------------------------------------------------------------------------


def test_flat_pitch_no_vibrato():
    """A perfectly flat pitch with tiny noise → no vibrato."""
    note = make_note(duration_ms=500)
    frames = flat_frames(69, 500, noise_std=0.5)
    r = detect_vibrato(frames, note)
    assert r.detected is False


# ---------------------------------------------------------------------------
# 6. Component subtraction improves stability
# ---------------------------------------------------------------------------


def test_vibrato_component_subtracted():
    """A note with pure 5 Hz, 60-cent vibrato must yield a higher stability
    score than a note with random jitter of the same RMS.

    This tests the *purpose* of vibrato detection: subtract the deterministic
    component so that the singer's vibrato does not penalise stability.
    """
    midi = 69
    dur = 600.0
    rate = 5.0
    extent = 60.0

    note = make_note(duration_ms=dur)

    # Vibrato signal
    vib_frames = vibrato_frames(midi, dur, rate_hz=rate, extent_cents=extent)
    vib_result = detect_vibrato(vib_frames, note)
    assert vib_result.detected is True
    assert vib_result.component is not None

    # Compute residual (in cents) for vibrato frames.
    # The component is the sinusoidal part of a joint trend+sinusoid
    # fit on the RAW cents, so it is subtracted from the raw trace —
    # no separate detrending.
    expected_hz = 440.0 * (2.0 ** ((midi - 69) / 12.0))
    cents_vib = np.array([
        1200.0 * math.log2(f.f0_hz / expected_hz) for f in vib_frames
    ])
    # After subtracting component
    residual_vib_corrected = cents_vib - vib_result.component
    std_corrected = float(np.std(residual_vib_corrected))

    # Noise-only signal
    rng = np.random.default_rng(123)
    noise_std_cents = 30.0
    noise_frames = flat_frames(midi, dur, noise_std=noise_std_cents)
    cents_noise = np.array([
        1200.0 * math.log2(f.f0_hz / expected_hz) for f in noise_frames
    ])
    std_noise = float(np.std(cents_noise))

    # The corrected vibrato residual must have MUCH LOWER std than the noise
    # residual, meaning stability_score will be higher.
    assert std_corrected < std_noise * 0.3, (
        f"corrected vibrato std ({std_corrected:.2f}) should be much less than "
        f"noise std ({std_noise:.2f})"
    )


# ---------------------------------------------------------------------------
# 7. No voiced frames → no vibrato
# ---------------------------------------------------------------------------


def test_no_voiced_frames():
    note = make_note(duration_ms=500)
    frames = [
        PitchFrame(song_time_ms=i * HOP_MS, f0_hz=0.0, confidence=0.0,
                   rms_db=-60.0, voiced=False)
        for i in range(50)
    ]
    r = detect_vibrato(frames, note)
    assert r.detected is False


# ---------------------------------------------------------------------------
# 8. Unvoiced gaps — every other frame unvoiced, still detects
# ---------------------------------------------------------------------------


def test_unvoiced_gaps():
    """Every other frame unvoiced → still detects vibrato if enough remain.

    800 ms at 5 Hz, every other frame voiced → 40 voiced frames, 4 periods.
    """
    midi = 69
    dur = 800.0
    note = make_note(duration_ms=dur)
    all_frames = vibrato_frames(midi, dur, rate_hz=5.0, extent_cents=60.0)
    # Mark even frames unvoiced
    for i, fr in enumerate(all_frames):
        if i % 2 == 0:
            fr.voiced = False
    r = detect_vibrato(all_frames, note)
    # 40 voiced frames at 10 ms hop = 400 ms of data, 5 Hz = 2 periods
    assert r.detected is True


# ---------------------------------------------------------------------------
# 9. Joint-fit accuracy across the whole rate grid.
#
# Regression for the median-detrend bias (user measurement): the old
# sliding-median stage attenuated the modulation from −71% (4 Hz) to
# +26% (8 Hz); at 4 Hz a 60-cent vibrato read as ~18 cents and fell
# below extent_min_cents, so vibrato was missed entirely.  The joint
# [1, t, t², sin, cos] fit on raw cents recovers the true values at
# every grid point.  Restoring the median detrend must fail this test.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rate_hz", [4.0, 5.0, 6.0, 7.0, 8.0])
def test_joint_fit_accuracy_across_grid(rate_hz: float):
    """60-cent vibrato at 4–8 Hz, 600 ms: detected, rate ±0.1, extent ±10."""
    note = make_note(duration_ms=600)
    frames = vibrato_frames(69, 600, rate_hz=rate_hz, extent_cents=60.0)
    r = detect_vibrato(frames, note)
    assert r.detected is True
    assert r.rate_hz is not None
    assert r.rate_hz == pytest.approx(rate_hz, abs=0.1)
    assert r.extent_cents is not None
    assert r.extent_cents == pytest.approx(60.0, abs=10.0)


# ---------------------------------------------------------------------------
# 10. Partial-R² gate verdicts on eight reference signals.
#
# The Req 16.4 gate metric is the partial R² = 1 − SSE(trend+sinusoid) /
# SSE(trend-only): what the sinusoid adds beyond the trend.  A full-model
# R² lets the trend do the explaining (a ±35¢ step reaches 0.78); a
# sinusoid-vs-raw-variance R² punishes drift (vibrato on an 80¢/s drift
# scores −1.45).  The partial R² accepts both clean and drifting vibrato
# and rejects steps, noise and pure drift.
#
# The two "vibrato + drift" cases are mandatory here: no other test feeds
# drifting vibrato to the detector, so a regression that breaks drift
# would pass the whole suite unnoticed.
# ---------------------------------------------------------------------------


def _cents_signal(kind: str) -> tuple[list[float], float]:
    """Reference signals for the gate-verdict set.

    Returns (cents, duration_ms).  All cases are 600 ms except the step,
    which reuses the 500 ms square from the stability boundary test —
    the documented full-R² false positive (R² 0.89, extent 40¢).
    """
    dur_ms = 500.0 if kind == "step" else 600.0
    n = int(round(dur_ms / HOP_MS))
    if kind == "weak":
        rng = np.random.default_rng(9)
    elif kind == "noise":
        rng = np.random.default_rng(42)
    else:
        rng = np.random.default_rng(0)  # unused, keeps construction uniform
    cents = []
    for i in range(n):
        t = i * (HOP_MS / 1000.0)
        if kind in ("pure6", "drift80", "drift300"):
            c = 30.0 * math.sin(2.0 * math.pi * 6.0 * t)
        elif kind == "pure4":
            c = 30.0 * math.sin(2.0 * math.pi * 4.0 * t)
        elif kind == "weak":
            c = 10.0 * math.sin(2.0 * math.pi * 6.0 * t) + rng.normal(0, 5.0)
        elif kind == "step":
            c = 35.0 if i < n // 2 else -35.0
        elif kind == "noise":
            c = rng.normal(0, 20.0)
        elif kind == "puredift":
            c = 200.0 * t
        else:
            raise AssertionError(f"unknown signal {kind}")
        if kind == "drift80":
            c += 80.0 * t
        elif kind == "drift300":
            c += 300.0 * t
        cents.append(c)
    return cents, dur_ms


def _frames_from_cents(cents: list[float]) -> list[PitchFrame]:
    expected_hz = 440.0  # midi 69
    return [
        PitchFrame(
            song_time_ms=i * HOP_MS,
            f0_hz=expected_hz * (2.0 ** (c / 1200.0)),
            confidence=1.0,
            rms_db=-20.0,
            voiced=True,
        )
        for i, c in enumerate(cents)
    ]


@pytest.mark.parametrize(
    "kind, expected",
    [
        ("pure6", True),     # clean 6 Hz / 60¢ vibrato
        ("pure4", True),     # clean 4 Hz / 60¢ vibrato
        ("drift80", True),   # 6 Hz / 60¢ vibrato on an 80¢/s drift
        ("drift300", True),  # 6 Hz / 60¢ vibrato on a 300¢/s drift
        ("weak", True),      # 20¢ vibrato in 5¢ noise (seed 9: R²≈0.68,
                             # extent≈21¢ — near-boundary by design)
        ("step", False),     # ±35¢ pitch step, not vibrato
        ("noise", False),    # 20¢ white noise, not vibrato
        ("puredift", False), # 200¢/s pure drift, not vibrato
    ],
)
def test_partial_r2_gate_verdicts(kind: str, expected: bool):
    """Each reference signal gets the specified verdict from the gate."""
    cents, dur_ms = _cents_signal(kind)
    note = make_note(duration_ms=dur_ms)
    frames = _frames_from_cents(cents)
    r = detect_vibrato(frames, note)
    assert r.detected is expected, (
        f"signal {kind!r}: expected detected={expected}, "
        f"got rate={r.rate_hz}, extent={r.extent_cents}"
    )
