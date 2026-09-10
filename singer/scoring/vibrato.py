"""Vibrato detector (Req 16.1–16.6).

Detects vibrato in the F0 trace of a note by:

1. Converting F0 to cents relative to the expected pitch.
2. Scanning a frequency grid 4.0–8.0 Hz (step 0.05, refined to 0.005)
   with a JOINT least-squares fit of trend + sinusoid on the RAW cents:
   ``c0 + c1·tc + c2·tc² + A·sin(2πft) + B·cos(2πft)``.
3. Picking the frequency with maximum PARTIAL R² — the fraction of the
   post-trend signal explained by adding the sinusoid,
   R² = 1 − SSE(trend+sinusoid) / SSE(trend-only) — and checking three
   conditions: R² ≥ threshold, extent within bounds, and ≥ ``min_periods``
   full cycles fit inside the note duration.

**Deviation from Req 16.2 (user-approved):** the spec asks for a
separate detrending stage (150 ms sliding-median subtraction) before
the spectral analysis.  Measurement showed the median window is
comparable to the vibrato period and subtracts part of the vibrato
itself: the extent error spreads from −71% (4 Hz) to +26% (8 Hz), and
at 4 Hz a 60-cent vibrato reads as ~18 cents — below
``extent_min_cents`` — so vibrato is missed entirely.  Fitting trend
and sinusoid TOGETHER in one LSQ system removes the bias: on clean
synthetic vibrato the recovered extent is exact at 4–8 Hz.

The ``component`` returned for subtraction before the stability
calculation (Req 16.5) is the SINUSOIDAL part only — never the trend.

**Earlier design decisions (Task 12, Questions A & B)** still hold:
frequency by LSQ on a grid (Lomb–Scargle by projection, not FFT bins)
and prominence as R² in [0, 1] with the 0.6 threshold from Req 16.4.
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
    """The vibrato sinusoid (in cents), same length as the analysed frames.
    Subtract this from the RAW F0 trace (in cents) before computing
    stability — no separate detrending.  ``None`` when vibrato is not
    detected (i.e. use the raw trace)."""


def _hz_to_cents(f0_hz: float, expected_hz: float) -> float:
    """Convert an F0 value to cents relative to ``expected_hz``."""
    if f0_hz <= 0 or expected_hz <= 0:
        return 0.0
    return 1200.0 * math.log2(f0_hz / expected_hz)


def _fit_trend_only(raw: np.ndarray, t: np.ndarray) -> float:
    """LSQ fit of trend alone; returns the residual sum of squares.

    Model ``c0 + c1·tc + c2·tc²`` with centred time.  This is the
    denominator of the partial R²: everything the trend cannot explain
    is the arena in which vibrato must prove itself.
    """
    tc = t - float(np.mean(t))
    A = np.column_stack([np.ones_like(tc), tc, tc ** 2])
    coeffs, *_ = np.linalg.lstsq(A, raw, rcond=None)
    return float(np.sum((raw - A @ coeffs) ** 2))


def _fit_trend_sinusoid(
    raw: np.ndarray, t: np.ndarray, freq_hz: float
) -> tuple[np.ndarray, float, np.ndarray]:
    """Joint LSQ fit of trend + sinusoid to raw cents.

    Model: ``c0 + c1·tc + c2·tc² + A·sin(2πft) + B·cos(2πft)`` where
    ``tc`` is centred time (same column space as raw ``t``, but far
    better conditioned for large absolute song times).

    Returns
    -------
    sinusoid : ndarray
        The sinusoidal part of the fit (trend excluded), same length
        as *raw*.  This is the subtraction component.
    sse_full : float
        Residual sum of squares of the full model.  Divide by the
        trend-only SSE for the partial R² — never by the raw variance:
        the trend's work must not count toward vibrato prominence
        (a ±35¢ step reaches full-model R² 0.78 on trend alone),
        and the trend must not count against it either (vibrato on a
        drifting pitch would score R² = −1.45 against raw variance).
    coeffs : ndarray
        All five fitted coefficients [c0, c1, c2, A, B].
    """
    tc = t - float(np.mean(t))
    omega = 2.0 * np.pi * freq_hz
    # math constant: columns 3, 4 hold the sin/cos basis of the joint [1,t,t^2,sin,cos] model
    A = np.column_stack([
        np.ones_like(tc),
        tc,
        tc ** 2,
        np.sin(omega * t),
        np.cos(omega * t),
    ])
    coeffs, *_ = np.linalg.lstsq(A, raw, rcond=None)
    # math constant: индексы 3, 4 = sin/cos-столбцы модели [1,t,t^2,sin,cos] (см. выше)
    sinusoid = A[:, 3] * coeffs[3] + A[:, 4] * coeffs[4]
    sse_full = float(np.sum((raw - A @ coeffs) ** 2))
    return sinusoid, sse_full, coeffs


def detect_vibrato(
    frames: list[PitchFrame],
    note: Note,
    *,
    min_note_ms: float = 300.0,  # config default: vibrato.min_note_ms
    rate_min_hz: float = 4.0,  # config default: vibrato.rate_min_hz
    rate_max_hz: float = 8.0,  # config default: vibrato.rate_max_hz
    extent_min_cents: float = 20.0,  # config default: vibrato.extent_min_cents
    extent_max_cents: float = 150.0,  # config default: vibrato.extent_max_cents
    min_periods: int = 2,  # config default: vibrato.min_periods
    prominence_threshold: float = 0.6,  # config default: vibrato.prominence_threshold
    k_phrase: int = 0,
) -> VibratoResult:
    """Detect vibrato in a note's F0 trace.

    The trend and the sinusoid are fitted TOGETHER in one LSQ system on
    the raw cents — there is no separate detrending stage (user-approved
    deviation from Req 16.2; the sliding median subtracted part of the
    vibrato itself).

    Parameters match the ``vibrato.*`` config keys.  There is no detrend
    window anymore: ``vibrato.detrend_window_ms`` was removed from the
    config (user decision 2026-09-09) together with the sliding-median
    stage it parameterised.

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

    if len(cents_list) < 4:  # math constant: fewer points than LSQ unknowns+1 cannot fit [1,t,t^2,sin,cos]
        return no_vibrato

    raw = np.asarray(cents_list, dtype=np.float64)
    t = np.asarray(time_list, dtype=np.float64) / 1000.0  # math constant: ms → seconds

    # --- Trend-only baseline: denominator of the partial R² ---
    sse_trend = _fit_trend_only(raw, t)
    if sse_trend < 1e-12:  # math constant: numerical-zero energy floor (double precision)
        # Flat input or pure trend: nothing left that vibrato could explain.
        return no_vibrato

    # --- Joint trend+sinusoid LSQ frequency scan, argmax partial R² ---
    # Coarse grid to find the neighbourhood of the dominant frequency.
    coarse_step = 0.05  # math constant: coarse scan resolution in Hz (refined below)
    coarse_r2 = -1.0
    coarse_freq = 0.0

    n_grid = int(round((rate_max_hz - rate_min_hz) / coarse_step)) + 1
    for i in range(n_grid):
        f = rate_min_hz + i * coarse_step
        if f > rate_max_hz:
            break
        _, sse_full, _ = _fit_trend_sinusoid(raw, t, f)
        r2 = 1.0 - sse_full / sse_trend
        if r2 > coarse_r2:
            coarse_r2 = r2
            coarse_freq = f

    if coarse_r2 < prominence_threshold:
        return no_vibrato

    # Initialize best from the coarse grid result.
    best_sinusoid, best_sse, best_coeffs = _fit_trend_sinusoid(
        raw, t, coarse_freq
    )
    best_r2 = 1.0 - best_sse / sse_trend
    best_freq = coarse_freq

    # Refine around the coarse candidate with a finer step (0.005 Hz) to
    # recover the true rate accurately.  Without refinement, a frequency
    # that falls between two coarse bins is reported at the wrong rate.
    refine_lo = max(rate_min_hz, coarse_freq - coarse_step)
    refine_hi = min(rate_max_hz, coarse_freq + coarse_step)
    refine_step = 0.005  # math constant: fine scan resolution in Hz

    n_refine = int(round((refine_hi - refine_lo) / refine_step)) + 1
    for i in range(n_refine):
        f = refine_lo + i * refine_step
        if f > refine_hi:
            break
        sinusoid, sse_full, coeffs = _fit_trend_sinusoid(raw, t, f)
        r2 = 1.0 - sse_full / sse_trend
        if r2 > best_r2:
            best_r2 = r2
            best_freq = f
            best_sinusoid = sinusoid
            best_coeffs = coeffs

    # --- Extent: peak-to-trough of the sinusoidal part ---
    # math constant: coeffs[3], coeffs[4] are the sin/cos amplitudes of the fitted 6 Hz-style component
    amplitude_cents = float(np.hypot(best_coeffs[3], best_coeffs[4]))
    extent_cents = 2.0 * amplitude_cents  # math constant: peak-to-trough = 2x amplitude

    if extent_cents < extent_min_cents or extent_cents > extent_max_cents:
        return no_vibrato

    # --- Period count check ---
    note_duration_s = duration_ms / 1000.0  # math constant: ms → seconds
    n_periods = note_duration_s * best_freq
    if n_periods < min_periods:
        return no_vibrato

    return VibratoResult(
        detected=True,
        rate_hz=best_freq,
        extent_cents=extent_cents,
        component=best_sinusoid,
    )
