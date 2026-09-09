"""Tests for singer.scoring.transpose — phrase-level octave normalization.

Covers:
    1. Property 8 (exhaustive argmin + accept gate) by independent naive recomputation.
    2. Exact offsets −24, −12, +12, +24 recover k ≈ target with ≈0 error.
    3. Non-octave +5 and +7 are NOT forgiven: error stays large, k stays 0.
    4. Hysteresis suppresses chatter when Δcost < hysteresis.
       Separate test: Δcost > hysteresis DOES switch.
    5. Hysteresis boundary exactly at threshold, ±1 milli-semitone.
    6. Fractional MIDI (30 cents off) yields a DIFFERENT cost from the exact
       case — catches integer rounding of midi_actual.
    7. Rap / freestyle notes (is_pitched=False) do not shift k, even when
       deliberately sung far off.
    +. Empty phrase: k=None, state preserved across silence lines.
    +. Empty phrase bridges hysteresis state to the next non-empty phrase.
    +. accept_max_semitones boundary exactly at 1.5, ±1 millisemitone —
       catches <= vs <.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from singer.chart.model import Note, NoteType, Phrase
from singer.pitch.base import PitchFrame
from singer.scoring.transpose import (
    OCTAVE_CANDIDATES,
    PhraseOctaveNormalizer,
    PhraseTransposeResult,
    _freq_to_midi,
)


# ---------------------------------------------------------------------------
# Helpers — intentionally NOT reusing module internals.
# ---------------------------------------------------------------------------


def midi_to_freq(midi: float) -> float:
    """Canonical MIDI → Hz (Req 13.6). Fractional."""
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def make_note(
    midi: int,
    start_ms: float,
    end_ms: float,
    *,
    pitched: bool = True,
) -> Note:
    """Build a Note. Pitched notes are NORMAL; unpitched are RAP."""
    if pitched:
        ntype = NoteType.NORMAL
        is_pitched = True
        is_scored = True
    else:
        ntype = NoteType.RAP
        is_pitched = False
        is_scored = True
    weight = float(end_ms - start_ms)
    return Note(
        type=ntype,
        start_beat=0,
        length_beats=0,
        pitch=midi - 60,
        text="x",
        start_ms=start_ms,
        end_ms=end_ms,
        midi=midi,
        is_scored=is_scored,
        is_pitched=is_pitched,
        weight=weight,
    )


def make_frame(t_ms: float, freq_hz: float, *, voiced: bool = True) -> PitchFrame:
    return PitchFrame(
        song_time_ms=float(t_ms),
        f0_hz=float(freq_hz),
        confidence=0.9,
        rms_db=-20.0,
        voiced=voiced,
    )


def make_phrase(notes: list[Note]) -> Phrase:
    start = min(n.start_ms for n in notes)
    end = max(n.end_ms for n in notes)
    return Phrase(notes=list(notes), start_ms=start, end_ms=end)


def build_monotone_phrase_frames(
    *,
    k_true: int,
    note_midi: int = 69,
    n_frames: int = 41,
    frame_step_ms: float = 10.0,
    cent_jitter: float = 0.0,
    start_ms: float = 1000.0,
) -> tuple[Phrase, list[PitchFrame]]:
    """Phrase = 1 pitched note, frames sung exactly at (note_midi + k_true)."""
    total = n_frames * frame_step_ms
    note_start = start_ms - frame_step_ms
    note_end = start_ms + total + frame_step_ms
    note = make_note(note_midi, note_start, note_end, pitched=True)
    frames: list[PitchFrame] = []
    rng = np.random.default_rng(seed=abs(k_true) + n_frames + note_midi)
    for i in range(n_frames):
        t = start_ms + i * frame_step_ms
        detune_cents = rng.uniform(-cent_jitter, cent_jitter)
        actual_midi = note_midi + k_true + detune_cents / 100.0
        freq = midi_to_freq(actual_midi)
        frames.append(make_frame(t, freq, voiced=True))
    return make_phrase([note]), frames


# ---------------------------------------------------------------------------
# Helpers for hysteresis / cost-shaping tests.
#
# Core idea: with one pitched note midi=69 and every frame sung at the same
# pitch 69 + d, we get EXACTLY  cost[k] = |d - k|.  In particular:
#     cost[0]  = d
#     cost[12] = |d - 12|
# For d between 0 and 12:
#     cost[0]  = d
#     cost[12] = 12 - d
#     Δ = cost[12] - cost[0] = 12 - 2d
# Setting d = 6 - Δ/2 yields any desired Δ between -12 and +12.
# Perfect for boundary tests of hysteresis and accept_max.
# ---------------------------------------------------------------------------


def _one_note_phrase_at_d(
    d: float,
    n_frames: int = 51,
    note_midi: int = 69,
) -> tuple[Phrase, list[PitchFrame]]:
    """All frames sing at (note_midi + d) semitones. cost[k] = |d - k|."""
    note = make_note(note_midi, 0.0, 10_000.0, pitched=True)
    frames = [
        make_frame(100.0 + i * 50.0, midi_to_freq(note_midi + d), voiced=True)
        for i in range(n_frames)
    ]
    return make_phrase([note]), frames


def _cost_delta_from_d(d: float) -> float:
    """cost[12] - cost[0] for the one-note phrase with sung offset d (0<=d<=12)."""
    return (12.0 - d) - d  # = 12 - 2d


def _d_for_cost_delta(target_delta: float) -> float:
    """Inverse: given Δ=cost12-cost0, find d (between 0 and 12) that produces it."""
    return (12.0 - target_delta) / 2.0


# ---------------------------------------------------------------------------
# Shared fixture: a normalizer with the default numeric knobs.
# ---------------------------------------------------------------------------


HYSTERESIS = 0.35
ACCEPT_MAX = 1.5
TOL_PRE = 150.0
TOL_POST = 150.0


@pytest.fixture
def norm() -> PhraseOctaveNormalizer:
    return PhraseOctaveNormalizer(
        hysteresis_semitones=HYSTERESIS,
        accept_max_semitones=ACCEPT_MAX,
        tol_pre_ms=TOL_PRE,
        tol_post_ms=TOL_POST,
    )


# ---------------------------------------------------------------------------
# 1. Property 8 — exhaustive cross-check against independent naive cost.
# ---------------------------------------------------------------------------


def _naive_cost_for_k(
    pairs: list[tuple[float, float]], k: int
) -> float:
    """Independent recomputation of cost[k] = median(|a - (e + k)|)."""
    errs = [abs(a - (e + float(k))) for a, e in pairs]
    return float(np.median(np.asarray(errs, dtype=np.float64)))


def _pairs_from_scratch(
    phrase: Phrase,
    frames: list[PitchFrame],
    tol_pre: float,
    tol_post: float,
) -> list[tuple[float, float]]:
    """Independent (a, e) collection."""
    out: list[tuple[float, float]] = []
    for fr in frames:
        if not fr.voiced:
            continue
        if fr.f0_hz <= 0:
            continue
        a = 69.0 + 12.0 * math.log2(fr.f0_hz / 440.0)
        for note in phrase.notes:
            if not note.is_pitched:
                continue
            if (note.start_ms - tol_pre) <= fr.song_time_ms <= (note.end_ms + tol_post):
                out.append((a, float(note.midi)))
    return out


def _naive_apply_accept_gate(
    costs: dict[int, float], accept_max: float
) -> dict[int, float]:
    """Naive accept gate: k=0 always allowed; k≠0 allowed iff cost[k] <= accept_max."""
    return {k: c for k, c in costs.items() if (k == 0 or c <= accept_max)}


@pytest.mark.parametrize("seed", list(range(20)))
def test_property_8_argmin_matches_naive_brute_force(seed: int, norm: PhraseOctaveNormalizer) -> None:
    """Generate random phrase geometries, verify module picks k with min cost
    among gate-admissible candidates, NO hysteresis carry-over between phrases."""
    rng = np.random.default_rng(seed=seed)

    for _phrase_idx in range(5):
        norm.reset()  # each phrase is independent: check pure argmin+gate

        n_notes = rng.integers(1, 5)
        notes: list[Note] = []
        t = 0.0
        for _ in range(n_notes):
            dur_ms = float(rng.uniform(200.0, 600.0))
            midi = int(rng.integers(55, 78))
            pitched = rng.random() > 0.15  # 15% rap notes
            notes.append(make_note(midi, t, t + dur_ms, pitched=pitched))
            t += dur_ms + float(rng.uniform(0.0, 50.0))
        phrase = make_phrase(notes)

        frames: list[PitchFrame] = []
        true_k_global = int(rng.choice([-24, -12, 0, 12, 24, 5, 7]))
        for note in notes:
            nf = int(rng.integers(5, 16))
            for i in range(nf):
                t_ms = note.start_ms + (i + 0.5) * (note.end_ms - note.start_ms) / nf
                if note.is_pitched:
                    detune = rng.uniform(-0.5, 0.5)  # semitones of slop
                    actual_midi = note.midi + true_k_global + detune
                else:
                    # rap note: intentionally sing way off — MUST NOT affect k
                    actual_midi = note.midi + 27.0
                freq = midi_to_freq(actual_midi)
                voiced_flag = note.is_pitched or rng.random() > 0.5
                frames.append(make_frame(t_ms, freq, voiced=voiced_flag))

        result = norm.process_phrase(phrase, frames)

        pairs = _pairs_from_scratch(phrase, frames, TOL_PRE, TOL_POST)
        if len(pairs) == 0:
            assert result.k_semitones is None
            assert result.melodic_accuracy is None
            assert result.n_valid_frames == 0
            assert result.costs == {}
            continue

        naive_costs = {k: _naive_cost_for_k(pairs, k) for k in OCTAVE_CANDIDATES}

        for k in OCTAVE_CANDIDATES:
            assert result.costs[k] == pytest.approx(naive_costs[k], abs=1e-12), (
                f"cost mismatch at k={k}: module={result.costs[k]} naive={naive_costs[k]}"
            )

        # ---- Property 8 check, WITH accept gate (not bare argmin) ----
        admissible = _naive_apply_accept_gate(naive_costs, ACCEPT_MAX)
        # k=0 MUST always be in admissible
        assert 0 in admissible
        min_admissible_cost = min(admissible.values())
        assert admissible[result.k_semitones] <= min_admissible_cost + 1e-12, (
            f"k={result.k_semitones} not min over admissible set.  "
            f"cost={admissible[result.k_semitones]:.6f}, "
            f"min_admissible={min_admissible_cost:.6f}, "
            f"admissible_costs={admissible}, full_costs={naive_costs}"
        )

        # melodic_accuracy must equal cost[k_final]
        assert result.melodic_accuracy == pytest.approx(naive_costs[result.k_semitones], abs=1e-12)

        # n_valid_frames must match pair count
        assert result.n_valid_frames == len(pairs)


# ---------------------------------------------------------------------------
# 2. Exact octave offsets recover k with near-zero error.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k_true", [-24, -12, 0, 12, 24])
def test_exact_octave_offsets_recover_k(k_true: int, norm: PhraseOctaveNormalizer) -> None:
    """Sing a monotone phrase exactly at k_true: k_semitones == k_true and
    melodic_accuracy ≈ 0."""
    phrase, frames = build_monotone_phrase_frames(
        k_true=k_true, note_midi=69, n_frames=41, cent_jitter=0.0
    )
    r = norm.process_phrase(phrase, frames)
    assert r.k_semitones == k_true
    assert r.melodic_accuracy is not None
    assert r.melodic_accuracy == pytest.approx(0.0, abs=1e-9)
    assert r.n_valid_frames == 41


# ---------------------------------------------------------------------------
# 3. Non-octave +5 and +7 are NOT forgiven.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k_non_octave", [5, 7])
def test_non_octave_intervals_not_forgiven(k_non_octave: int, norm: PhraseOctaveNormalizer) -> None:
    """Singing a perfect fourth (+5) or fifth (+7) must NOT get misclassified
    as an octave shift."""
    phrase, frames = build_monotone_phrase_frames(
        k_true=k_non_octave, note_midi=69, n_frames=61, cent_jitter=0.0
    )
    r = norm.process_phrase(phrase, frames)
    assert r.k_semitones == 0, (
        f"non-octave k={k_non_octave} caused octave snap k={r.k_semitones}! "
        f"costs={r.costs}"
    )
    assert r.melodic_accuracy is not None
    assert r.melodic_accuracy >= k_non_octave - 1e-6, (
        f"melodic_accuracy {r.melodic_accuracy:.3f} looks like the octave-snapped "
        f"residual, not the true k={k_non_octave} semitone error."
    )


# ---------------------------------------------------------------------------
# 4. Hysteresis suppresses chatter AND big gap DOES switch.
# ---------------------------------------------------------------------------


def test_hysteresis_suppresses_chatter_small_gap() -> None:
    """Phrase1 → k=0 clearly. Phrase2: argmin = +12 (by tiny margin) but
    Δcost = cost[12] - cost[0] is still GREATER than −H (i.e. absolute gap
    smaller than H) ⇒ keep k=0, no chatter.

    accept_max is cranked up so the gate does not interfere — we test pure
    hysteresis here; the gate has its own three boundary tests below."""
    H = HYSTERESIS
    norm = PhraseOctaveNormalizer(
        hysteresis_semitones=H, accept_max_semitones=100.0,
        tol_pre_ms=TOL_PRE, tol_post_ms=TOL_POST,
    )

    # Phrase 1: d=0.1 → cost[0]=0.1, cost[12]=11.9 → k=0 definitively.
    p1, f1 = _one_note_phrase_at_d(0.1)
    r1 = norm.process_phrase(p1, f1)
    assert r1.k_semitones == 0

    eps = 0.001
    delta = -(H - eps)
    d = _d_for_cost_delta(delta)
    p2, f2 = _one_note_phrase_at_d(d)
    r2 = norm.process_phrase(p2, f2)
    assert math.isclose(r2.costs[12] - r2.costs[0], delta, abs_tol=1e-9)
    assert r2.k_semitones == 0, (
        f"Δ={delta:.4f}=-(H-ε) should NOT switch k.  "
        f"cost[12]={r2.costs[12]:.6f} vs cost[0]-H={r2.costs[0] - H:.6f}.  "
        f"Switch only if cost[12] is STRICTLY LESS than that."
    )


def test_hysteresis_big_gap_does_switch() -> None:
    """If Δcost << -H (new candidate is MUCH better), switching MUST happen.
    Catches buggy implementations that never change k."""
    H = HYSTERESIS
    norm = PhraseOctaveNormalizer(
        hysteresis_semitones=H, accept_max_semitones=100.0,
        tol_pre_ms=TOL_PRE, tol_post_ms=TOL_POST,
    )

    # Phrase 1 → k=0.
    p1, f1 = _one_note_phrase_at_d(0.1)
    r1 = norm.process_phrase(p1, f1)
    assert r1.k_semitones == 0

    # Phrase 2: sing clearly at +12 (d = 11.5).
    p2, f2 = _one_note_phrase_at_d(11.5)
    r2 = norm.process_phrase(p2, f2)
    assert r2.k_semitones == 12, (
        f"big gap should have triggered switch: costs={r2.costs}"
    )


# ---------------------------------------------------------------------------
# 5. Hysteresis boundary: −(H−ε) / −H / −(H+ε)
# ---------------------------------------------------------------------------


def test_hysteresis_boundary_just_below_threshold_no_switch() -> None:
    """Δ = -(H - ε)  →  cost[12] = cost[0] - H + ε  →  cost[12] > cost[0] - H
    strictly ⇒ NO switch."""
    H = HYSTERESIS
    eps = 0.001
    delta = -(H - eps)
    d = _d_for_cost_delta(delta)

    norm = PhraseOctaveNormalizer(
        hysteresis_semitones=H, accept_max_semitones=100.0,
        tol_pre_ms=TOL_PRE, tol_post_ms=TOL_POST,
    )
    p0, f0 = _one_note_phrase_at_d(0.1)  # prev_k = 0
    assert norm.process_phrase(p0, f0).k_semitones == 0

    p1, f1 = _one_note_phrase_at_d(d)
    r1 = norm.process_phrase(p1, f1)
    assert math.isclose(r1.costs[12] - r1.costs[0], delta, abs_tol=1e-9)
    assert r1.k_semitones == 0, (
        f"Δ={delta:.4f}=-(H-ε) must NOT switch (strict <).  "
        f"cost[12]={r1.costs[12]:.6f} vs cost[0]-H={r1.costs[0] - H:.6f}."
    )


def test_hysteresis_boundary_exactly_at_threshold_no_switch() -> None:
    """Δ = -H exactly.  cost[12] = cost[0] - H exactly ⇒ STRICT < fails
    ⇒ NO switch."""
    H = HYSTERESIS
    delta = -H
    d = _d_for_cost_delta(delta)

    norm = PhraseOctaveNormalizer(
        hysteresis_semitones=H, accept_max_semitones=100.0,
        tol_pre_ms=TOL_PRE, tol_post_ms=TOL_POST,
    )
    p0, f0 = _one_note_phrase_at_d(0.1)
    assert norm.process_phrase(p0, f0).k_semitones == 0

    p1, f1 = _one_note_phrase_at_d(d)
    r1 = norm.process_phrase(p1, f1)
    assert math.isclose(r1.costs[12] - r1.costs[0], delta, abs_tol=1e-9)
    assert r1.k_semitones == 0, (
        f"Δ={delta:.4f}=-H exactly: strict < must fail → NO switch.  "
        f"cost[12]={r1.costs[12]:.6f} vs cost[0]-H={r1.costs[0] - H:.6f}."
    )


def test_hysteresis_boundary_just_above_threshold_does_switch() -> None:
    """Δ = -(H + ε)  →  cost[12] = cost[0] - H - ε, strictly < cost[0] - H
    ⇒ switch happens."""
    H = HYSTERESIS
    eps = 0.001
    delta = -(H + eps)
    d = _d_for_cost_delta(delta)

    norm = PhraseOctaveNormalizer(
        hysteresis_semitones=H, accept_max_semitones=100.0,
        tol_pre_ms=TOL_PRE, tol_post_ms=TOL_POST,
    )
    p0, f0 = _one_note_phrase_at_d(0.1)
    assert norm.process_phrase(p0, f0).k_semitones == 0

    p1, f1 = _one_note_phrase_at_d(d)
    r1 = norm.process_phrase(p1, f1)
    assert math.isclose(r1.costs[12] - r1.costs[0], delta, abs_tol=1e-9)
    assert r1.k_semitones == 12, (
        f"Δ={delta:.4f}=-(H+ε) must switch (strict <).  "
        f"cost[12]={r1.costs[12]:.6f} vs cost[0]-H={r1.costs[0] - H:.6f}."
    )


# ---------------------------------------------------------------------------
# 6. Fractional MIDI: 30 cents ≠ 0 cents in the cost output.
# ---------------------------------------------------------------------------


def test_fractional_midi_cost_differs_from_integer_rounding(
    norm: PhraseOctaveNormalizer,
) -> None:
    """If the module rounds midi_actual to int, 30-cent detune yields the
    same cost[k=0] as exact singing.  It must NOT."""
    cents = 30.0
    semitones = cents / 100.0
    note = make_note(69, 0.0, 1000.0, pitched=True)

    def phrase_with_detune(det_semi: float) -> tuple[Phrase, list[PitchFrame]]:
        frames = [
            make_frame(100.0 + i * 10.0, midi_to_freq(69.0 + det_semi), voiced=True)
            for i in range(31)
        ]
        return make_phrase([note]), frames

    phrase, frames_exact = phrase_with_detune(0.0)
    _, frames_off = phrase_with_detune(semitones)

    r_exact = norm.process_phrase(phrase, frames_exact)
    norm.reset()
    r_off = norm.process_phrase(phrase, frames_off)

    cost0_exact = r_exact.costs[0]
    cost0_off = r_off.costs[0]
    assert cost0_off > cost0_exact + 0.1, (
        f"30-cent detune cost {cost0_off:.4f} is too close to exact {cost0_exact:.4f}.  "
        "midi_actual is probably being rounded to int semitones."
    )
    assert cost0_exact == pytest.approx(0.0, abs=1e-9)
    assert cost0_off == pytest.approx(semitones, abs=1e-6)


# ---------------------------------------------------------------------------
# 7. Rap / freestyle notes are excluded from the cost.
# ---------------------------------------------------------------------------


def test_rap_freestyle_frames_do_not_shift_k(norm: PhraseOctaveNormalizer) -> None:
    """Phrase with 50% pitched notes singing near +12 and 50% rap notes
    singing at +36 (insane offset).  Rap frames must be excluded."""
    n_per_population = 41

    pitched_note = make_note(69, 0.0, 2000.0, pitched=True)
    rap_note = make_note(72, 2200.0, 4200.0, pitched=False)

    frames: list[PitchFrame] = []
    for i in range(n_per_population):
        t = 100.0 + i * 40.0
        frames.append(make_frame(t, midi_to_freq(81.0), voiced=True))
    for i in range(n_per_population):
        t = 2300.0 + i * 40.0
        frames.append(make_frame(t, midi_to_freq(105.0), voiced=True))

    phrase = make_phrase([pitched_note, rap_note])
    r = norm.process_phrase(phrase, frames)

    assert r.k_semitones == 12, (
        f"rap frames leaked into cost!  k={r.k_semitones}, costs={r.costs}"
    )
    assert r.n_valid_frames == n_per_population, (
        f"n_valid={r.n_valid_frames}, should be {n_per_population} — rap not excluded?"
    )
    assert r.melodic_accuracy is not None
    assert r.melodic_accuracy < 1e-9


# ---------------------------------------------------------------------------
# +  Empty phrase behaviour (answer to Q1, split result/state).
# ---------------------------------------------------------------------------


def test_empty_phrase_returns_none_fields_preserves_state() -> None:
    """Q1 split semantics: result itself has None fields, but hysteresis
    state (last_k) is UNCHANGED."""
    H = HYSTERESIS
    eps = 0.001
    norm = PhraseOctaveNormalizer(
        hysteresis_semitones=H, accept_max_semitones=100.0,
        tol_pre_ms=TOL_PRE, tol_post_ms=TOL_POST,
    )

    # 1. Non-empty phrase at +12 → last_k = 12.
    p1, f1 = build_monotone_phrase_frames(k_true=12, note_midi=69)
    r1 = norm.process_phrase(p1, f1)
    assert r1.k_semitones == 12

    # 2. Empty phrase: unvoiced frames.
    empty_note = make_note(69, 0.0, 1000.0, pitched=True)
    empty_frames = [
        make_frame(100.0 + i * 10.0, 0.0, voiced=False)
        for i in range(21)
    ]
    r_empty = norm.process_phrase(make_phrase([empty_note]), empty_frames)
    assert r_empty.k_semitones is None
    assert r_empty.melodic_accuracy is None
    assert r_empty.n_valid_frames == 0
    assert r_empty.costs == {}

    # 3. Next non-empty phrase: state still has last_k = 12.
    #    We want cost[0] < cost[12] (so fresh argmin picks 0), but
    #    cost[0] >= cost[12] - H + tiny so hysteresis keeps 12.
    #    cost0 = d, cost12 = 12-d (d in [0,12]).
    #    cost0 < cost12  ⇔  d < 6  ⇔  use - sign not +.
    #    cost0 - cost12 = d - (12-d) = 2d - 12.
    #    Set 2d - 12 = H - eps  →  d = 6 + (H-eps)/2? No that gives d>6 → cost0>cost12.
    #    To have cost0 - cost12 POSITIVE but < H, we need cost12 - cost0 = -(H-eps).
    #    2d - 12 = -(H-eps)  →  d = 6 - (H-eps)/2.  Yes, d < 6 ✓.
    delta_cost12_minus_cost0 = -(H - eps)  # small negative: cost[12] slightly larger
    d = 6.0 + delta_cost12_minus_cost0 / 2.0  # = 6 - (H-eps)/2
    p_amb, f_amb = _one_note_phrase_at_d(d)

    # Sanity check on a FRESH normalizer (no hysteresis carry): argmin = 0
    fresh = PhraseOctaveNormalizer(
        hysteresis_semitones=H, accept_max_semitones=100.0,
        tol_pre_ms=TOL_PRE, tol_post_ms=TOL_POST,
    )
    r_fresh = fresh.process_phrase(p_amb, f_amb)
    assert r_fresh.k_semitones == 0, (
        "test setup broken: without prev_k argmin should be 0; "
        f"got {r_fresh.k_semitones}, costs={r_fresh.costs}"
    )

    # With our norm, last_k = 12 preserved through empty phrase.
    # Switch condition: cost[0] < cost[12] - H
    #   cost[0] - cost[12] = H - eps → cost[0] = cost[12] + H - eps
    #   cost[0] < cost[12] - H → H - eps < -H → FALSE → stay at 12.
    r3 = norm.process_phrase(p_amb, f_amb)
    assert r3.k_semitones == 12, (
        "Empty phrase cleared hysteresis state! Should have kept prev_k=12.  "
        f"Got k={r3.k_semitones} (bare argmin gave 0 on the same phrase).  "
        f"cost[0]={r3.costs[0]:.6f}, cost[12]={r3.costs[12]:.6f}."
    )


def test_first_phrase_empty_then_non_empty_no_hysteresis_first_choice(
    norm: PhraseOctaveNormalizer,
) -> None:
    """Edge case: empty first phrase.  Next non-empty phrase has no
    prev_k set so pure argmin+gate wins (no hysteresis)."""
    empty_note = make_note(69, 0.0, 1000.0, pitched=True)
    r_empty = norm.process_phrase(make_phrase([empty_note]), [])
    assert r_empty.k_semitones is None

    p2, f2 = build_monotone_phrase_frames(k_true=12)
    r2 = norm.process_phrase(p2, f2)
    assert r2.k_semitones == 12


# ---------------------------------------------------------------------------
# +  accept_max boundary: exactly at 1.5, ±1 millisemitone — catches <= vs <.
#
# Strategy: one note midi=69, sing at +12 but with SPREAD so that median
# absolute error from k=+12 = desired threshold.  Odd number of frames,
# sing alternating (12 - spread) and (12 + spread) plus one at exactly 12
# ⇒ median |actual - (69 + 12)| = spread.
# ---------------------------------------------------------------------------


def _phrase_at_octave_with_error_spread(
    target_err_semi: float,
    n_frames: int = 51,
) -> tuple[Phrase, list[PitchFrame]]:
    """Phrase where cost[+12] = target_err_semi (and cost[0] ≈ 12 - target_err_semi
    for small targets)."""
    note = make_note(69, 0.0, 100_000.0, pitched=True)
    frames: list[PitchFrame] = []
    for i in range(n_frames):
        if i < n_frames - 1:
            sign = 1 if (i % 2 == 0) else -1
            sung_midi = 69.0 + 12.0 + sign * target_err_semi
        else:
            sung_midi = 69.0 + 12.0  # odd → median lands exactly on target_err
        t = 100.0 + i * 50.0
        frames.append(make_frame(t, midi_to_freq(sung_midi), voiced=True))
    return make_phrase([note]), frames


def test_accept_max_just_below_threshold_k_nonzero_accepted() -> None:
    """cost[+12] = ACCEPT_MAX − ε → ≤ relation holds, k = +12."""
    eps = 0.001
    target = ACCEPT_MAX - eps
    norm = PhraseOctaveNormalizer(
        hysteresis_semitones=HYSTERESIS, accept_max_semitones=ACCEPT_MAX,
        tol_pre_ms=TOL_PRE, tol_post_ms=TOL_POST,
    )
    p, f = _phrase_at_octave_with_error_spread(target)
    r = norm.process_phrase(p, f)
    assert r.costs[12] == pytest.approx(target, abs=1e-6)
    assert r.k_semitones == 12, (
        f"k=12 with cost={r.costs[12]:.4f} ≤ accept_max={ACCEPT_MAX} should be accepted; "
        f"got k={r.k_semitones}.  Comparison is probably < instead of <=."
    )


def test_accept_max_exactly_at_threshold_still_accepted() -> None:
    """cost[k] = ACCEPT_MAX exactly.  Spec semantics use ≤ (user confirmed)."""
    target = ACCEPT_MAX
    norm = PhraseOctaveNormalizer(
        hysteresis_semitones=HYSTERESIS, accept_max_semitones=ACCEPT_MAX,
        tol_pre_ms=TOL_PRE, tol_post_ms=TOL_POST,
    )
    p, f = _phrase_at_octave_with_error_spread(target)
    r = norm.process_phrase(p, f)
    assert r.costs[12] == pytest.approx(target, abs=1e-6)
    assert r.k_semitones == 12, (
        f"k=12 with cost exactly at accept_max={ACCEPT_MAX} must be accepted (<=); "
        f"got k={r.k_semitones}.  Strict < is wrong here."
    )


def test_accept_max_just_above_threshold_falls_back_to_zero() -> None:
    """cost[+12] = ACCEPT_MAX + ε → fails gate, k = 0 even though argmin=12."""
    eps = 0.001
    target = ACCEPT_MAX + eps
    norm = PhraseOctaveNormalizer(
        hysteresis_semitones=HYSTERESIS, accept_max_semitones=ACCEPT_MAX,
        tol_pre_ms=TOL_PRE, tol_post_ms=TOL_POST,
    )
    p, f = _phrase_at_octave_with_error_spread(target)
    r = norm.process_phrase(p, f)
    assert r.costs[12] == pytest.approx(target, abs=1e-6)
    assert r.k_semitones == 0, (
        f"k=12 with cost={r.costs[12]:.4f} > accept_max={ACCEPT_MAX} must fall back to 0; "
        f"got k={r.k_semitones}.  Gate missing or uses >= instead of >."
    )


# ---------------------------------------------------------------------------
# Small unit: _freq_to_midi agrees with the canonical formula.
# ---------------------------------------------------------------------------


def test_freq_to_midi_canonical_values() -> None:
    assert _freq_to_midi(440.0) == pytest.approx(69.0)
    assert _freq_to_midi(880.0) == pytest.approx(81.0)
    assert _freq_to_midi(220.0) == pytest.approx(57.0)
    assert _freq_to_midi(440.0 * (2.0 ** (0.3 / 12.0))) == pytest.approx(69.3, abs=1e-9)
    assert math.isnan(_freq_to_midi(0.0))


# ---------------------------------------------------------------------------
# +. Interaction of the two mechanisms, at the REAL knob values.
#
# Every other multi-phrase test above disables the gate (accept_max=100.0) so
# that hysteresis can be studied in isolation. That isolation is deliberate and
# stays — but it left the INTERACTION untested, and a real bug lived there:
# hysteresis carried over a k that the gate had just refused, so a phrase sung
# a fifth up was reported as "an octave up" with a 5-semitone residual.
# These tests run with hysteresis=0.35 AND accept_max=1.5 together.
# ---------------------------------------------------------------------------


def _one_note_phrase(expected_midi: int, sung_midi: float, t0: float, n: int = 41):
    """Phrase of one note, sung at a constant `sung_midi`. cost[k] = |d - k|."""
    note = make_note(expected_midi, t0, t0 + 400.0)
    frames = [make_frame(t0 + i * 10.0, midi_to_freq(sung_midi)) for i in range(n)]
    return make_phrase([note]), frames


def test_carried_over_k_is_also_subject_to_the_accept_gate() -> None:
    """A refused octave must not come back through hysteresis.

    Phrase 1 is genuinely an octave up, so k=+12 is accepted. Phrase 2 is a
    perfect FIFTH up: cost[+12]=5.0 exceeds accept_max, so no octave may be
    claimed — not as argmin, and not by carry-over either.
    """
    norm = PhraseOctaveNormalizer(
        hysteresis_semitones=HYSTERESIS,
        accept_max_semitones=ACCEPT_MAX,
        tol_pre_ms=TOL_PRE,
        tol_post_ms=TOL_POST,
    )
    p1, f1 = _one_note_phrase(69, 81.0, 0.0)          # ровно октава вверх
    r1 = norm.process_phrase(p1, f1)
    assert r1.k_semitones == 12
    assert r1.octave_rejected is False

    p2, f2 = _one_note_phrase(69, 76.0, 1000.0)       # квинта вверх
    r2 = norm.process_phrase(p2, f2)

    assert r2.costs[12] == pytest.approx(5.0, abs=1e-9)
    assert r2.k_argmin == 12, "bare argmin still prefers the octave"
    assert r2.k_semitones == 0, (
        "gate refused +12 (cost 5.0 > 1.5); hysteresis must not reinstate it"
    )
    assert r2.octave_rejected is True
    assert r2.melodic_accuracy == pytest.approx(7.0, abs=1e-9)


def test_carried_over_k_survives_when_it_passes_the_gate() -> None:
    """The guard must not break ordinary carry-over.

    Phrase 2 is still an octave up, merely sloppier (0.8 semitones). That is
    inside accept_max, so k=+12 is kept and nothing is flagged.
    """
    norm = PhraseOctaveNormalizer(
        hysteresis_semitones=HYSTERESIS,
        accept_max_semitones=ACCEPT_MAX,
        tol_pre_ms=TOL_PRE,
        tol_post_ms=TOL_POST,
    )
    p1, f1 = _one_note_phrase(69, 81.0, 0.0)
    assert norm.process_phrase(p1, f1).k_semitones == 12

    p2, f2 = _one_note_phrase(69, 81.8, 1000.0)
    r2 = norm.process_phrase(p2, f2)

    assert r2.costs[12] == pytest.approx(0.8, abs=1e-9)
    assert r2.k_semitones == 12
    assert r2.octave_rejected is False
    assert r2.melodic_accuracy == pytest.approx(0.8, abs=1e-9)


@pytest.mark.parametrize(
    ("residual", "kept"),
    [
        (ACCEPT_MAX - 1e-3, True),   # чуть внутри порога — удержание допустимо
        (ACCEPT_MAX, True),          # ровно на пороге — <= , удержание допустимо
        (ACCEPT_MAX + 1e-3, False),  # на волосок выше — удержание запрещено
    ],
)
def test_carried_over_k_gate_boundary(residual: float, kept: bool) -> None:
    """Boundary of the gate as applied to the carried-over k. Catches <= vs <."""
    norm = PhraseOctaveNormalizer(
        hysteresis_semitones=HYSTERESIS,
        accept_max_semitones=ACCEPT_MAX,
        tol_pre_ms=TOL_PRE,
        tol_post_ms=TOL_POST,
    )
    p1, f1 = _one_note_phrase(69, 81.0, 0.0)
    assert norm.process_phrase(p1, f1).k_semitones == 12

    p2, f2 = _one_note_phrase(69, 81.0 + residual, 1000.0)
    r2 = norm.process_phrase(p2, f2)

    assert r2.costs[12] == pytest.approx(residual, abs=1e-9)
    if kept:
        assert r2.k_semitones == 12, f"residual={residual} is within the gate"
        assert r2.octave_rejected is False
    else:
        assert r2.k_semitones == 0, f"residual={residual} exceeds the gate"
        assert r2.octave_rejected is True


def test_k_argmin_and_flag_are_reported_on_a_plain_phrase() -> None:
    """Provenance fields must be filled on the ordinary path too."""
    norm = PhraseOctaveNormalizer(
        hysteresis_semitones=HYSTERESIS,
        accept_max_semitones=ACCEPT_MAX,
        tol_pre_ms=TOL_PRE,
        tol_post_ms=TOL_POST,
    )
    p, f = _one_note_phrase(69, 69.0, 0.0)
    r = norm.process_phrase(p, f)
    assert r.k_argmin == 0
    assert r.k_semitones == 0
    assert r.octave_rejected is False


def test_empty_phrase_reports_no_provenance() -> None:
    """A phrase with no valid frames claims nothing, including k_argmin."""
    norm = PhraseOctaveNormalizer(
        hysteresis_semitones=HYSTERESIS,
        accept_max_semitones=ACCEPT_MAX,
        tol_pre_ms=TOL_PRE,
        tol_post_ms=TOL_POST,
    )
    phrase = make_phrase([make_note(69, 0.0, 400.0)])
    r = norm.process_phrase(phrase, [])
    assert r.k_semitones is None
    assert r.melodic_accuracy is None
    assert r.n_valid_frames == 0
    assert r.costs == {}
    assert r.k_argmin is None
    assert r.octave_rejected is False

