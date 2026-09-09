"""Vibrato detector (Req 16.1–16.6).

Detects vibrato in the F0 residual of a note by:

1. Converting F0 to cents relative to the expected pitch.
2. Detrending via sliding median subtraction.
3. Scanning a frequency grid 4.0–8.0 Hz (step 0.05) with LSQ sinusoidal
   fitting and picking the frequency that explains the most energy (R²).
4. Checking three conditions: R² ≥ threshold, extent within bounds, and
   ≥ ``min_periods`` full cycles fit inside the note duration.

**Design decisions (Task 12, Questions A & B):**

- **Question A — Frequency estimation.**  Least-squares sinusoidal fitting on
  a frequency grid 4.0–8.0 Hz, step 0.05 Hz.  For each candidate frequency
  ``f`` we fit ``A·sin(2πft) + B·cos(2πft)`` and select the ``f`` with
  maximum R².  This is a Lomb–Scargle periodogram computed by projection
  rather than FFT — the spirit of Req 16.3 (power spectrum) is preserved,
  but the frequency axis is not quantised to FFT bins.

  ``vibrato.min_note_ms`` stays at 300.  The ``≥ min_periods`` criterion
  naturally filters low frequencies on short notes: at 300 ms only
  6.67–8.0 Hz can accumulate ≥ 2 periods.

- **Question B — Prominence.**  R² = 1 − ‖r − fit‖² / ‖r‖², the fraction
  of residual energy explained by the fitted sinusoid.  Naturally in [0, 1],
  so the threshold 0.6 from Req 16.4 becomes meaningful and testable.

  Band-energy / total-energy was rejected by numerical test: real vibrato at
  5 Hz on a 300 ms note yields 0.285, missing the 0.6 threshold.

  The fitted sinusoid IS the ``component`` for subtraction before stability
  calculation (Req 16.5) — no separate reconstruction needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from singer.chart.model import Note
from singer.pitch.base import PitchFrame


@dataclass
class VibratoResult:
    """Outcome of vibrato detection for a single note."""

    detected: bool
    """``True`` when vibrato is present and passes all three gates."""

    rate_hz: float | None
    """Estimated vibrato rate in Hz.  ``None`` when vibrato is not detected."""

    extent_cents: float | None
    """Peak-to-trough extent of the vibrato component in cents.  ``None`` when
    vibrato is not detected."""

    component: np.ndarray | None
    """The vibrato sinusoid (in cents), same length as the input residual.
    Subtract this from the F0-trace residual before computing stability.
    ``None`` when vibrato is not detected (i.e. use the raw residual)."""


def _hz_to_cents(f0_hz: float, expected_hz: float) -> float:
    """Convert an F0 value to cents relative to ``expected_hz``."""
    if f0_hz <= 0 or expected_hz <= 0:
        return 0.0
    return 1200.0 * math.log2(f0_hz / expected_hz)


def _sliding_median(arr: np.ndarray, window: int) -> np.ndarray:
    """Sliding median, edge-padded to the original length."""
    n = len(arr)
    if window <= 1:
        return arr.copy()
    half = window // 2
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i - half + window)
        out[i] = np.median(arr[lo:hi])
    return out


def _fit_sinusoid(
    residual: np.ndarray, t: np.ndarray, freq_hz: float
) -> tuple[np.ndarray, float]:
    """Fit ``A·sin(2πft) + B·cos(2πft)`` to *residual* via LSQ.

    Returns
    -------
    fitted : ndarray
        The fitted sinusoid, same length as *residual*.
    r_squared : float
        Fraction of energy explained by the fit.
    """
    omega = 2.0 * np.pi * freq_hz
    sin_col = np.sin(omega * t)
    cos_col = np.cos(omega * t)
    A = np.column_stack([sin_col, cos_col])
    coeffs, *_ = np.linalg.lstsq(A, residual, rcond=None)
    fitted = A @ coeffs

    ss_res = float(np.sum((residual - fitted) ** 2))
    ss_tot = float(np.sum(residual ** 2))
    if ss_tot < 1e-12:
        return fitted, 0.0
    r_squared = 1.0 - ss_res / ss_tot
    return fitted, r_squared


def detect_vibrato(
    frames: list[PitchFrame],
    note: Note,
    *,
    min_note_ms: float = 300.0,
    detrend_window_ms: float = 150.0,
    rate_min_hz: float = 4.0,
    rate_max_hz: float = 8.0,
    extent_min_cents: float = 20.0,
    extent_max_cents: float = 150.0,
    min_periods: int = 2,
    prominence_threshold: float = 0.6,
    hop_ms: float = 10.0,
    k_phrase: int = 0,
) -> VibratoResult:
    """Detect vibrato in a note's F0 trace.

    Parameters match the ``vibrato.*`` and ``alignment.*`` config keys.

    Returns
    -------
    VibratoResult
        With ``detected=True`` only when **all three** conditions are met:
        R² ≥ threshold, extent within bounds, and ≥ ``min_periods`` full
        cycles fit inside the note duration.
    """
    no_vibrato = VibratoResult(
        detected=False, rate_hz=None, extent_cents=None, component=None
    )

    duration_ms = note.end_ms - note.start_ms
    if duration_ms < min_note_ms:
        return no_vibrato

    # --- Collect voiced frames inside [start_ms, end_ms] in cents ---
    expected_hz = 440.0 * (2.0 ** ((note.midi + k_phrase - 69) / 12.0))
    cents_list: list[float] = []
    time_list: list[float] = []
    for fr in frames:
        if not fr.voiced or fr.f0_hz <= 0:
            continue
        if note.start_ms <= fr.song_time_ms <= note.end_ms:
            cents_list.append(_hz_to_cents(fr.f0_hz, expected_hz))
            time_list.append(fr.song_time_ms)

    if len(cents_list) < 4:
        return no_vibrato

    raw = np.asarray(cents_list, dtype=np.float64)

    # --- Detrend: subtract sliding median ---
    detrend_window_frames = max(1, round(detrend_window_ms / hop_ms))
    med = _sliding_median(raw, detrend_window_frames)
    residual = raw - med

    total_energy = float(np.sum(residual ** 2))
    if total_energy < 1e-12:
        return no_vibrato

    n = len(residual)
    t = np.asarray(time_list, dtype=np.float64) / 1000.0  # convert ms → seconds

    # --- LSQ frequency scan (Lomb–Scargle by projection) ---
    # Coarse grid to find the neighbourhood of the dominant frequency.
    coarse_step = 0.05
    coarse_r2 = -1.0
    coarse_freq = 0.0

    n_grid = int(round((rate_max_hz - rate_min_hz) / coarse_step)) + 1
    for i in range(n_grid):
        f = rate_min_hz + i * coarse_step
        if f > rate_max_hz:
            break
        _, r2 = _fit_sinusoid(residual, t, f)
        if r2 > coarse_r2:
            coarse_r2 = r2
            coarse_freq = f

    if coarse_r2 < prominence_threshold:
        return no_vibrato

    # Initialize best from the coarse grid result.
    omega_c = 2.0 * np.pi * coarse_freq
    sin_c = np.sin(omega_c * t)
    cos_c = np.cos(omega_c * t)
    A_c = np.column_stack([sin_c, cos_c])
    coarse_coeffs, *_ = np.linalg.lstsq(A_c, residual, rcond=None)
    best_r2 = coarse_r2
    best_freq = coarse_freq
    best_fitted = A_c @ coarse_coeffs
    best_coeffs = coarse_coeffs

    # Refine around the coarse candidate with a finer step (0.005 Hz) to
    # recover the true amplitude accurately.  Without refinement, a frequency
    # that falls between two coarse bins is fitted at the wrong rate and the
    # amplitude is underestimated.
    refine_lo = max(rate_min_hz, coarse_freq - coarse_step)
    refine_hi = min(rate_max_hz, coarse_freq + coarse_step)
    refine_step = 0.005

    n_refine = int(round((refine_hi - refine_lo) / refine_step)) + 1
    for i in range(n_refine):
        f = refine_lo + i * refine_step
        if f > refine_hi:
            break
        fitted, r2 = _fit_sinusoid(residual, t, f)
        if r2 > best_r2:
            best_r2 = r2
            best_freq = f
            omega = 2.0 * np.pi * f
            sin_col = np.sin(omega * t)
            cos_col = np.cos(omega * t)
            A = np.column_stack([sin_col, cos_col])
            best_coeffs, *_ = np.linalg.lstsq(A, residual, rcond=None)
            best_fitted = A @ best_coeffs

    # --- Extent: peak-to-trough of the fitted sinusoid ---
    amplitude_cents = float(np.sqrt(best_coeffs[0] ** 2 + best_coeffs[1] ** 2))
    extent_cents = 2.0 * amplitude_cents

    if extent_cents < extent_min_cents or extent_cents > extent_max_cents:
        return no_vibrato

    # --- Period count check ---
    note_duration_s = duration_ms / 1000.0
    n_periods = note_duration_s * best_freq
    if n_periods < min_periods:
        return no_vibrato

    return VibratoResult(
        detected=True,
        rate_hz=best_freq,
        extent_cents=extent_cents,
        component=best_fitted,
    )
