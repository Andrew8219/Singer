"""Per-note scoring (Req 13–17).

Computes pitch, rhythm, duration, and stability scores for a single note,
then combines them into a single weighted score with renormalisation over
available measurements.

**Measurements:**

- ``pitch_score``: 100 / (1 + (median |err| / c50)²) — the "Профессионал"
  level.  The softer levels (singer/scoring/levels.py, 2026-09-27) set
  ``scoring.pitch_curve`` instead: (cents, score) anchors, linear between.
- ``rhythm_score``: 100 × occupancy^γ
- ``duration_score``: symmetric penalty with dead zone around ratio=1
- ``stability_score``: 100 / (1 + (std(residual) / s50)²) after vibrato
  component subtraction

**Renormalisation (Req 18.5):**  weights are divided by the sum of weights
for *available* measurements only.  A ``None`` measurement never contributes
a zero — it is absent from the weighted average.

**Missed notes:**  all measurements = 0.0 (not ``None``), pitch error
excluded from signed error statistics.

**Rap notes:**  ``pitch_score = None``, ``stability_score = None``;
``rhythm_score`` is still computed (Req 14.2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from singer.chart.model import Note
from singer.pitch.base import PitchFrame
from singer.scoring.align import NoteAlignment, error_cents, expected_f0_hz
from singer.scoring.vibrato import VibratoResult, detect_vibrato


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class NoteScore:
    """All measurements for one note."""

    pitch_score: float | None = None
    """0–100, ``None`` for rap / unpitched notes."""

    rhythm_score: float = 0.0
    """0–100, computed for all scored notes including rap."""

    duration_score: float | None = None
    """0–100, ``None`` when no valid frames define the duration."""

    stability_score: float | None = None
    """0–100, ``None`` for notes shorter than ``stability_min_note_ms``."""

    signed_error_cents: float | None = None
    """Median signed pitch error (positive = sharp).  ``None`` when no valid
    pitched frames.  Excludes missed notes from the statistics."""

    median_err_cents: float | None = None
    """Median absolute pitch error in cents.  ``None`` when nothing was
    measured: a rap note, or a note that was missed entirely.  Never 0.0 in
    those cases -- zero here would read as flawless intonation."""

    actual_duration_ms: float = 0.0
    """Duration from first to last valid frame."""

    onset_error_ms: float | None = None
    """Not measured (Req: None for all notes)."""

    final_score: float | None = None
    """Weighted average of available measurements, renormalised."""

    vibrato_detected: bool = False
    """True when vibrato analysis ran and detected vibrato (Req 16.6).

    ``False`` when vibrato was not analysed at all (freestyle, missed,
    rap, or shorter than ``stability_min_note_ms``) and when it was
    analysed but absent.  Never inferred from ``stability_score``."""

    vibrato_rate_hz: float | None = None
    """Detected vibrato rate in Hz.  ``None`` when not detected or not
    analysed — never 0.0 (Req 16.6)."""

    vibrato_extent_cents: float | None = None
    """Peak-to-trough extent of the vibrato component in cents.  ``None``
    when not detected or not analysed — never 0.0 (Req 16.6)."""

    _weight_sum: float = field(default=0.0, repr=False)
    """Sum of weights for available measurements (for aggregation)."""


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

_DEFAULT_DIMENSION_WEIGHTS: dict[str, float] = {
    # math constant: fallback mirror of scoring.weights (config); engine values win in production
    "pitch": 0.40,
    "rhythm": 0.25,
    "duration": 0.15,
    "stability": 0.20,
}
"""Fallback mirror of ``scoring.weights`` from config/default.yaml.

The engine always passes the config values explicitly; this table only
serves direct unit-test callers.  If the config ever changes, this mirror
must follow it (test_config_completeness guards the hash, not this)."""

_VIBRATO_PARAM_KEYS: tuple[str, ...] = (
    "min_note_ms",
    "rate_min_hz",
    "rate_max_hz",
    "extent_min_cents",
    "extent_max_cents",
    "min_periods",
    "prominence_threshold",
)
"""Keys forwarded from the ``vibrato`` config section into detect_vibrato."""


def _pitch_score(median_abs_err: float, c50: float) -> float:
    """100 / (1 + (err/c50)²).  Returns 100 when err=0."""
    return 100.0 / (1.0 + (median_abs_err / c50) ** 2)


def pitch_curve_score(median_abs_err: float, curve) -> float:
    """Pitch score from (cents, score) anchors, linear between them.

    Anchors must start at 0 cents and rise in cents; the score past the
    last anchor is the last anchor's score (0 in the config).  Monotone
    and continuous — no cliff where "51 cents is suddenly zero".
    """
    pts = [(float(c), float(v)) for c, v in curve]
    if not pts or pts[0][0] != 0.0 or any(b[0] <= a[0] for a, b in zip(pts, pts[1:])):
        raise ValueError(f"pitch_curve must start at 0 cents and rise: {curve!r}")
    e = abs(float(median_abs_err))
    for (c0, v0), (c1, v1) in zip(pts, pts[1:]):
        if e <= c1:
            return v0 + (v1 - v0) * (e - c0) / (c1 - c0)
    return pts[-1][1]


def _rhythm_score(occupancy: float, gamma: float) -> float:
    """100 × occupancy^γ."""
    return 100.0 * (occupancy ** gamma)


def _duration_score(duration_ratio: float, tolerance: float, d50: float) -> float:
    """Symmetric penalty with dead zone.

    Inside the dead zone (|ratio − 1| < tolerance) the score is 100.
    Outside, the error is |ratio − 1| − tolerance and the score decays
    via the same Lorentzian as pitch: 100 / (1 + (error/d50)²).
    """
    error = abs(duration_ratio - 1.0) - tolerance
    if error <= 0:
        return 100.0
    return 100.0 / (1.0 + (error / d50) ** 2)


def _stability_score(std_residual: float, s50: float) -> float:
    """100 / (1 + (std/s50)²)."""
    return 100.0 / (1.0 + (std_residual / s50) ** 2)


# ---------------------------------------------------------------------------
# Main scoring function
# ---------------------------------------------------------------------------


def score_note(
    alignment: NoteAlignment,
    frames: list[PitchFrame],
    *,
    k_phrase: int = 0,
    pitch_c50_cents: float = 40.0,  # config default: scoring.pitch_c50_cents
    pitch_curve=None,  # levels: scoring.pitch_curve [(cents, score), ...]
    rhythm_gamma: float = 1.0,
    duration_tolerance: float = 0.15,  # config default: scoring.duration_tolerance
    duration_d50: float = 0.5,  # config default: scoring.duration_d50
    stability_s50_cents: float = 35.0,  # config default: scoring.stability_s50_cents
    stability_min_note_ms: float = 250.0,  # config default: scoring.stability_min_note_ms
    hop_ms: float = 10.0,
    weights: dict[str, float] | None = None,
    vibrato_params: dict[str, float] | None = None,
) -> NoteScore:
    """Score a single note.

    Scalar parameters match the ``scoring.*`` config keys; ``weights``
    carries ``scoring.weights`` and ``vibrato_params`` carries the
    ``vibrato.*`` section.  The engine always passes both explicitly, so
    the config is authoritative in production.  Bare defaults below exist
    only for direct unit-test callers and mirror config/default.yaml.
    """
    note = alignment.note
    result = NoteScore()

    # --- Freestyle: not scored at all ---
    if not note.is_scored:
        return result

    # --- Missed notes: minimum score in every dimension THAT APPLIES ---
    #
    # Req 11.6 asks for the minimum score in every dimension, but Req 13.5 and
    # Req 17.4 say a rap note has no pitch dimension and a short note has no
    # stability dimension.  Missing a note does not conjure up a measurement
    # that never existed: 0.0 means "measured, and bad", None means "not
    # applicable".  Writing 0.0 into an inapplicable field puts a false claim
    # into the record -- and `median_err_cents = 0.0` was the worst of them,
    # since an unsung note was reporting PERFECT intonation, which drags any
    # later average of that field toward zero, the opposite of the truth.
    if alignment.missed:
        result.pitch_score = 0.0 if note.is_pitched else None
        result.rhythm_score = 0.0
        result.duration_score = 0.0
        note_duration_ms = note.end_ms - note.start_ms
        applies_stability = (
            note.is_pitched and note_duration_ms >= stability_min_note_ms
        )
        result.stability_score = 0.0 if applies_stability else None
        result.signed_error_cents = None  # excluded from intonation stats
        result.median_err_cents = None    # nothing was sung: nothing measured
        result.actual_duration_ms = 0.0
        result.onset_error_ms = None
        result.final_score = 0.0
        result._weight_sum = 1.0  # dummy, not used for aggregation
        # Vibrato was not analysed: vibrato_detected/rate/extent keep
        # their defaults (False/None/None).
        return result

    # --- Collect valid frames for this note ---
    expected_hz = expected_f0_hz(note.midi, k_phrase)
    valid_errors: list[float] = []  # signed cents errors
    valid_residuals: list[float] = []  # cents after vibrato subtraction
    valid_times: list[float] = []

    for fr in alignment.valid_frames:
        if fr.f0_hz <= 0:
            continue
        err = error_cents(fr.f0_hz, expected_hz)
        valid_errors.append(err)
        valid_times.append(fr.song_time_ms)

    # --- Pitch score ---
    if note.is_pitched and valid_errors:
        abs_errors = [abs(e) for e in valid_errors]
        result.median_err_cents = float(np.median(abs_errors))
        result.signed_error_cents = float(np.median(valid_errors))
        result.pitch_score = (
            pitch_curve_score(result.median_err_cents, pitch_curve)
            if pitch_curve else _pitch_score(result.median_err_cents, pitch_c50_cents))
    elif not note.is_pitched:
        result.pitch_score = None
        result.signed_error_cents = None
    else:
        # Pitched but no valid frames → error is infinite
        result.pitch_score = 0.0
        result.signed_error_cents = None

    # --- Rhythm score (Req 14.2: computed for rap too) ---
    result.rhythm_score = _rhythm_score(alignment.occupancy, rhythm_gamma)

    # --- Duration score ---
    if len(valid_times) >= 2:
        result.actual_duration_ms = valid_times[-1] - valid_times[0]
        expected_duration_ms = note.end_ms - note.start_ms
        if expected_duration_ms > 0:
            ratio = result.actual_duration_ms / expected_duration_ms
            result.duration_score = _duration_score(
                ratio, duration_tolerance, duration_d50
            )
        else:
            result.duration_score = None
    else:
        result.actual_duration_ms = 0.0
        result.duration_score = None

    # --- Stability score ---
    note_duration_ms = note.end_ms - note.start_ms
    if note.is_pitched and note_duration_ms >= stability_min_note_ms and len(valid_errors) >= 3:  # math constant: fewer than 3 points give no meaningful std
        # Vibrato detection and component subtraction.  Thresholds come from
        # the vibrato config section (forwarded by the engine); missing keys
        # fall back to detect_vibrato's own defaults, which mirror the config.
        vib_cfg = vibrato_params or {}
        vib = detect_vibrato(
            frames, note,
            k_phrase=k_phrase,
            **{k: vib_cfg[k] for k in _VIBRATO_PARAM_KEYS if k in vib_cfg},
        )
        # Req 16.6: record the detection outcome itself, not just the
        # component used for subtraction.  VibratoResult guarantees
        # rate/extent are None when not detected.
        result.vibrato_detected = vib.detected
        result.vibrato_rate_hz = vib.rate_hz
        result.vibrato_extent_cents = vib.extent_cents
        if vib.detected and vib.component is not None:
            # Subtract ONLY the sinusoidal part from the RAW cents.
            # The joint LSQ already separated trend from vibrato, so no
            # median detrending is needed (or wanted) here.
            cents_arr = np.array([
                error_cents(fr.f0_hz, expected_hz)
                for fr in alignment.valid_frames
                if fr.f0_hz > 0
            ])
            # Align component with valid frames
            vib_frames_mask = [
                fr for fr in frames
                if fr.voiced and fr.f0_hz > 0
                and note.start_ms <= fr.song_time_ms <= note.end_ms
            ]
            if len(vib_frames_mask) == len(vib.component):
                comp_by_time = {
                    fr.song_time_ms: vib.component[i]
                    for i, fr in enumerate(vib_frames_mask)
                }
                valid_filtered = [fr for fr in alignment.valid_frames if fr.f0_hz > 0]
                corrected = np.array([
                    error_cents(fr.f0_hz, expected_hz)
                    - comp_by_time.get(fr.song_time_ms, 0.0)
                    for fr in valid_filtered
                ])
            else:
                corrected = cents_arr
        else:
            corrected = np.array([
                error_cents(fr.f0_hz, expected_hz)
                for fr in alignment.valid_frames
                if fr.f0_hz > 0
            ])
        result.stability_score = _stability_score(
            float(np.std(corrected)), stability_s50_cents
        )
    else:
        result.stability_score = None

    # --- Onset error: not measured ---
    result.onset_error_ms = None

    # --- Final score: weighted average with renormalisation ---
    # Weights come from scoring.weights (engine passes them); the fallback
    # mirror above exists for direct callers only.
    # math constant: fallback mirror of scoring.weights (config); engine values win in production
    weight_table = weights if weights is not None else _DEFAULT_DIMENSION_WEIGHTS
    scores = {
        "pitch": result.pitch_score,
        "rhythm": result.rhythm_score,
        "duration": result.duration_score,
        "stability": result.stability_score,
    }

    total_weight = 0.0
    weighted_sum = 0.0
    for key, score in scores.items():
        if score is not None:
            w = weight_table[key]
            weighted_sum += w * score
            total_weight += w

    if total_weight > 0:
        result.final_score = weighted_sum / total_weight
    else:
        result.final_score = None

    result._weight_sum = total_weight

    return result
