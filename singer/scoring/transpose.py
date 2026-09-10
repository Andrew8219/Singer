"""Octave normalization at phrase level (Req 12.1–12.6).

Chooses one of five octave offsets ``k ∈ {-24, -12, 0, +12, +24}`` per phrase
such that the median absolute semitone error between the sung pitch and the
expected chart pitch is minimized.

Open items:
    - ``accept_max_semitones`` is set to 1.5 by reasoning, not by measurement
      on real singing. Re-check after Task 15 (end-to-end validation) has real
      data.

Usage::

    from singer.scoring.transpose import PhraseOctaveNormalizer, PhraseTransposeResult
    from singer.config.store import ConfigStore

    cfg = ConfigStore()
    norm = PhraseOctaveNormalizer(
        hysteresis_semitones=cfg.get("transpose.hysteresis_semitones"),
        accept_max_semitones=cfg.get("transpose.accept_max_semitones"),
        tol_pre_ms=cfg.get("window.tol_pre_ms"),
        tol_post_ms=cfg.get("window.tol_post_ms"),
    )
    for phrase in chart.phrases:
        # NOTE the margins: a frame up to tol_pre_ms before the phrase starts
        # (or tol_post_ms after it ends) still falls inside the tolerance
        # window of the first/last note.  Slicing exactly on phrase bounds
        # silently disables those tolerances at phrase edges.
        lo = phrase.start_ms - cfg.get("window.tol_pre_ms")
        hi = phrase.end_ms + cfg.get("window.tol_post_ms")
        frames = [f for f in all_frames if lo <= f.song_time_ms <= hi]
        result = norm.process_phrase(phrase, frames)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from singer.chart.model import Note, Phrase
from singer.pitch.base import PitchFrame


OCTAVE_CANDIDATES: tuple[int, ...] = (-24, -12, 0, 12, 24)  # math constant: whole-octave offsets in semitones (Req 12.1)


@dataclass
class PhraseTransposeResult:
    """Result of octave normalization for one phrase."""

    k_semitones: int | None
    """Chosen octave offset in semitones. ``None`` when no valid frames."""

    melodic_accuracy: float | None
    """Median absolute error AFTER applying k, in semitones. ``None`` when empty."""

    n_valid_frames: int
    """How many (frame, note) pairs contributed to the cost."""

    costs: dict[int, float] = field(default_factory=dict)
    """Raw cost for each candidate k. Empty when no valid frames."""

    k_argmin: int | None = None
    """Bare argmin over ``costs``, BEFORE the accept gate and hysteresis.

    Kept so that a later look at the data can explain why a singer scored
    zero: without it, a rejected octave and a genuine k=0 are indistinguishable.
    """

    octave_rejected: bool = False
    """True when a non-zero k was refused because its cost exceeded
    ``accept_max_semitones`` — including the case where the refusal applies to
    a k that hysteresis would otherwise have carried over."""


def _freq_to_midi(f_hz: float) -> float:
    """Canonical Hz → MIDI conversion (Req 13.6). Fractional, NEVER rounded."""
    if f_hz <= 0:
        return float("nan")
    return 69.0 + 12.0 * math.log2(f_hz / 440.0)


class PhraseOctaveNormalizer:
    """Pick the best octave offset per phrase, with hysteresis across phrases.

    The object holds inter-phrase state for hysteresis.  Create a fresh
    instance for each new performance (calling ``reset`` between songs on a
    long-lived instance is also fine).
    """

    def __init__(
        self,
        *,
        hysteresis_semitones: float,
        accept_max_semitones: float,
        tol_pre_ms: float,
        tol_post_ms: float,
    ) -> None:
        self._hysteresis = float(hysteresis_semitones)
        self._accept_max = float(accept_max_semitones)
        self._tol_pre_ms = float(tol_pre_ms)
        self._tol_post_ms = float(tol_post_ms)
        self._last_k: int | None = None
        """k from the last phrase that actually had valid frames.

        Phrases with zero valid frames are transparent: they neither set nor
        clear this value, so hysteresis correctly bridges over a silence line.
        The initial ``None`` means "no previous non-empty phrase yet", i.e. the
        very first non-empty phrase wins on pure argmin with no hysteresis.
        """

    # ------------------------------------------------------------------ state

    def reset(self) -> None:
        """Drop hysteresis state. Call before a new performance/song."""
        self._last_k = None

    # --------------------------------------------------------------- internal

    def _collect_valid_pairs(
        self, phrase: Phrase, frames: list[PitchFrame]
    ) -> list[tuple[float, float]]:
        """Return ``(midi_actual, midi_expected)`` for every valid frame/note.

        A frame can match multiple notes (overlapping tolerance windows) — it
        contributes once per match, exactly as the spec requires.
        """
        pairs: list[tuple[float, float]] = []
        notes: list[Note] = phrase.notes

        for frame in frames:
            if not frame.voiced:
                continue
            if frame.f0_hz <= 0:
                continue
            t = frame.song_time_ms
            midi_actual = _freq_to_midi(frame.f0_hz)
            if math.isnan(midi_actual):
                continue
            for note in notes:
                if not note.is_pitched:
                    continue
                if (note.start_ms - self._tol_pre_ms) <= t <= (note.end_ms + self._tol_post_ms):
                    pairs.append((midi_actual, float(note.midi)))
        return pairs

    @staticmethod
    def _compute_costs(pairs: list[tuple[float, float]]) -> dict[int, float]:
        """Compute median |midi_actual - (midi_expected + k)| for each k."""
        actual = np.fromiter((a for a, _ in pairs), dtype=np.float64)
        expected = np.fromiter((e for _, e in pairs), dtype=np.float64)
        costs: dict[int, float] = {}
        for k in OCTAVE_CANDIDATES:
            diff = np.abs(actual - (expected + float(k)))
            costs[k] = float(np.median(diff))
        return costs

    @staticmethod
    def _argmin_cost(costs: dict[int, float]) -> int:
        """k with the smallest cost. Deterministic: lower k wins ties."""
        best_k: int | None = None
        best_cost: float | None = None
        for k in OCTAVE_CANDIDATES:
            c = costs[k]
            if best_cost is None or c < best_cost:
                best_cost = c
                best_k = k
        assert best_k is not None
        return best_k

    # ---------------------------------------------------------------- public

    def process_phrase(
        self, phrase: Phrase, frames: list[PitchFrame]
    ) -> PhraseTransposeResult:
        """Normalize one phrase.  State (``_last_k``) updated in-place."""
        pairs = self._collect_valid_pairs(phrase, frames)
        n_valid = len(pairs)

        if n_valid == 0:
            return PhraseTransposeResult(
                k_semitones=None,
                melodic_accuracy=None,
                n_valid_frames=0,
                costs={},
            )

        costs = self._compute_costs(pairs)
        k_argmin = self._argmin_cost(costs)

        rejected = False

        if k_argmin != 0 and costs[k_argmin] > self._accept_max:
            k_candidate = 0
            rejected = True
        else:
            k_candidate = k_argmin

        if self._last_k is None:
            k_final = k_candidate
        else:
            prev_k = self._last_k
            # The gate applies to the CARRIED-OVER k as well.  Without this,
            # hysteresis silently reinstates an offset the gate just refused:
            # after a phrase genuinely sung an octave up, a phrase sung a fifth
            # up keeps k=+12 with a 5-semitone residual — exactly the outcome
            # the gate exists to prevent.
            if prev_k != 0 and costs[prev_k] > self._accept_max:
                k_final = k_candidate
                rejected = True
            elif costs[k_candidate] < costs[prev_k] - self._hysteresis:
                k_final = k_candidate
            else:
                k_final = prev_k

        self._last_k = k_final

        melodic_accuracy = costs[k_final]

        return PhraseTransposeResult(
            k_semitones=k_final,
            melodic_accuracy=melodic_accuracy,
            n_valid_frames=n_valid,
            costs=costs,
            k_argmin=k_argmin,
            octave_rejected=rejected,
        )
