"""Tests for singer.scoring.align — note alignment on the absolute timeline.

Covers:
    Property 7  — occupancy <= coverage, both clipped into [0, 1].
    Raw counts  — cross-checked against an independent naive recomputation.
    Clipping    — the short-note case that makes raw coverage exceed 1.
    Boundaries  — window edges, pitch tolerance, missed threshold, all from
                  both sides, which is what catches < swapped for <=.
    k_phrase    — applied, and mandatory (no silent default).
    hop_ms      — a parameter, not a hard-coded 10.0.
    No DTW      — proven by its consequence: shifting the performance in time
                  must LOWER occupancy.
"""

from __future__ import annotations

import math

import pytest

from singer.chart.model import Note, NoteType, Phrase
from singer.pitch.base import PitchFrame
from singer.scoring.align import NoteAligner, error_cents, expected_f0_hz


TOL_PRE = 150.0
TOL_POST = 150.0
PITCH_TOL = 50.0
MISSED_COVERAGE = 0.3
HOP = 10.0


# ---------------------------------------------------------------------------
# Helpers — deliberately independent of the module under test.
# ---------------------------------------------------------------------------


def midi_to_freq(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def make_note(
    midi: int,
    start_ms: float,
    end_ms: float,
    *,
    pitched: bool = True,
    scored: bool = True,
    golden: bool = False,
) -> Note:
    if not scored:
        ntype = NoteType.FREESTYLE
    elif not pitched:
        ntype = NoteType.RAP
    elif golden:
        ntype = NoteType.GOLDEN
    else:
        ntype = NoteType.NORMAL
    return Note(
        type=ntype,
        start_beat=0,
        length_beats=1,
        pitch=midi - 60,
        text="ла",
        start_ms=start_ms,
        end_ms=end_ms,
        midi=midi,
        is_scored=scored,
        is_pitched=pitched,
        weight=(end_ms - start_ms),
    )


def make_frame(t_ms: float, freq_hz: float, *, voiced: bool = True) -> PitchFrame:
    return PitchFrame(
        song_time_ms=t_ms,
        f0_hz=freq_hz,
        confidence=1.0,
        rms_db=-20.0,
        voiced=voiced,
    )


def frames_over(
    t_from: float,
    t_to: float,
    midi: float,
    *,
    hop: float = HOP,
    voiced: bool = True,
) -> list[PitchFrame]:
    """Frames at `hop` spacing over [t_from, t_to], all at the same pitch."""
    out: list[PitchFrame] = []
    t = t_from
    while t <= t_to + 1e-9:
        out.append(make_frame(t, midi_to_freq(midi), voiced=voiced))
        t += hop
    return out


def aligner(**overrides) -> NoteAligner:
    kwargs = dict(
        tol_pre_ms=TOL_PRE,
        tol_post_ms=TOL_POST,
        pitch_tolerance_cents=PITCH_TOL,
        missed_note_coverage=MISSED_COVERAGE,
        hop_ms=HOP,
    )
    kwargs.update(overrides)
    return NoteAligner(**kwargs)


def naive_counts(
    note: Note,
    frames: list[PitchFrame],
    k_phrase: int,
    *,
    tol_pre: float = TOL_PRE,
    tol_post: float = TOL_POST,
    pitch_tol: float = PITCH_TOL,
    hop: float = HOP,
) -> tuple[int, int, int]:
    """Independent recomputation: (expected, voiced_in_window, valid_in_span)."""
    expected = max(1, int(round((note.end_ms - note.start_ms) / hop)))
    target = 440.0 * (2.0 ** ((note.midi + k_phrase - 69.0) / 12.0))
    lo, hi = note.start_ms - tol_pre, note.end_ms + tol_post
    voiced_in_window = 0
    valid_in_span = 0
    for fr in frames:
        if not fr.voiced or fr.f0_hz <= 0:
            continue
        if not (lo <= fr.song_time_ms <= hi):
            continue
        voiced_in_window += 1
        if not (note.start_ms <= fr.song_time_ms <= note.end_ms):
            continue
        if not note.is_pitched:
            valid_in_span += 1
        elif abs(1200.0 * math.log2(fr.f0_hz / target)) <= pitch_tol:
            valid_in_span += 1
    return expected, voiced_in_window, valid_in_span


# ---------------------------------------------------------------------------
# 1. Property 7.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", list(range(20)))
def test_property_7_ordering_and_bounds(seed: int) -> None:
    """occupancy <= coverage, both inside [0, 1], counts match naive."""
    import numpy as np

    rng = np.random.default_rng(seed)
    al = aligner()

    for _ in range(5):
        midi = int(rng.integers(48, 84))
        start = float(rng.integers(0, 2000))
        dur = float(rng.integers(60, 900))
        note = make_note(midi, start, start + dur)

        k_phrase = int(rng.choice([-24, -12, 0, 12, 24]))
        sung = midi + k_phrase + float(rng.normal(0, 1.5))
        t_from = start - float(rng.integers(0, 300))
        t_to = start + dur + float(rng.integers(0, 300))
        frames = [
            make_frame(t, midi_to_freq(sung), voiced=bool(rng.random() > 0.2))
            for t in np.arange(t_from, t_to, HOP)
        ]

        r = al.align_note(note, frames, k_phrase)

        exp, voiced, valid = naive_counts(note, frames, k_phrase)
        assert r.expected_frame_count == exp
        assert r.n_voiced_in_window == voiced
        assert r.n_valid_in_span == valid

        assert 0.0 <= r.occupancy <= 1.0, r.occupancy
        assert 0.0 <= r.coverage <= 1.0, r.coverage
        assert r.occupancy <= r.coverage + 1e-12, (
            f"occupancy {r.occupancy} exceeded coverage {r.coverage}"
        )
        assert r.occupancy == pytest.approx(min(valid / exp, 1.0), abs=1e-12)
        assert r.coverage == pytest.approx(min(voiced / exp, 1.0), abs=1e-12)


def test_clipping_actually_happens_on_a_short_note() -> None:
    """The case that makes the clip necessary — and keeps it from being
    deleted as dead code.

    A 100 ms note expects 10 frames, but its 400 ms search window holds ~40
    voiced ones, so the raw coverage ratio is about 4.0.
    """
    note = make_note(69, 1000.0, 1100.0)
    frames = frames_over(850.0, 1250.0, 69)
    r = aligner().align_note(note, frames, 0)

    assert r.expected_frame_count == 10
    assert r.n_voiced_in_window > r.expected_frame_count, (
        "the premise of this test is that the window overflows the note"
    )
    assert r.n_voiced_in_window / r.expected_frame_count > 1.0
    assert r.coverage == 1.0
    assert r.occupancy <= 1.0


# ---------------------------------------------------------------------------
# 2. Degenerate and full cases.
# ---------------------------------------------------------------------------


def test_no_frames_at_all() -> None:
    note = make_note(69, 0.0, 500.0)
    r = aligner().align_note(note, [], 0)
    assert r.occupancy == 0.0
    assert r.coverage == 0.0
    assert r.missed is True
    assert r.n_voiced_in_window == 0
    assert r.n_valid_in_span == 0


def test_full_coverage_note_sung_exactly() -> None:
    note = make_note(69, 1000.0, 1500.0)
    frames = frames_over(1000.0, 1500.0, 69)
    r = aligner().align_note(note, frames, 0)
    assert r.occupancy == pytest.approx(1.0, abs=0.05)
    assert r.coverage == pytest.approx(1.0, abs=1e-12)
    assert r.missed is False


def test_half_the_note_sung() -> None:
    """Half the span sung, plus a run-up before the note starts.

    The run-up is the point: it lands inside the search window but outside
    ``[t0, t1]``, which is the only way coverage can exceed occupancy. With
    every frame inside the span the two ratios are equal by construction, and
    a test asserting ``coverage > occupancy`` there would be asserting a
    falsehood.
    """
    note = make_note(69, 1000.0, 1500.0)
    frames = frames_over(900.0, 1250.0, 69)
    r = aligner().align_note(note, frames, 0)
    assert r.occupancy == pytest.approx(0.5, abs=0.06)
    assert r.coverage > r.occupancy
    assert r.missed is False


def test_unvoiced_frames_never_count() -> None:
    note = make_note(69, 1000.0, 1500.0)
    frames = frames_over(1000.0, 1500.0, 69, voiced=False)
    r = aligner().align_note(note, frames, 0)
    assert r.n_voiced_in_window == 0
    assert r.missed is True


# ---------------------------------------------------------------------------
# 3. Boundaries, each from both sides.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("t", "inside"),
    [
        (1500.0 + TOL_POST - 0.001, True),
        (1500.0 + TOL_POST, True),
        (1500.0 + TOL_POST + 0.001, False),
        (1000.0 - TOL_PRE + 0.001, True),
        (1000.0 - TOL_PRE, True),
        (1000.0 - TOL_PRE - 0.001, False),
    ],
)
def test_window_edges(t: float, inside: bool) -> None:
    note = make_note(69, 1000.0, 1500.0)
    r = aligner().align_note(note, [make_frame(t, midi_to_freq(69))], 0)
    assert r.n_voiced_in_window == (1 if inside else 0), f"t={t}"


@pytest.mark.parametrize(
    ("err_cents_value", "counts"),
    [(49.0, True), (51.0, False)],
)
def test_pitch_tolerance_clearly_inside_and_outside(
    err_cents_value: float, counts: bool
) -> None:
    note = make_note(69, 1000.0, 1500.0)
    sung = 69 + err_cents_value / 100.0
    frames = frames_over(1000.0, 1500.0, sung)
    r = aligner().align_note(note, frames, 0)
    if counts:
        assert r.n_valid_in_span > 0, f"error {err_cents_value} c must be inside"
    else:
        assert r.n_valid_in_span == 0, f"error {err_cents_value} c must be outside"


def test_pitch_tolerance_boundary_is_inclusive() -> None:
    """The `<=` in the tolerance test, exercised exactly.

    A frame whose error is *exactly* 50.000 cents cannot be built: no float
    frequency maps to exactly 50.0 through ``1200*log2(f/440)`` (checked by
    walking the neighbouring floats in both directions). So the boundary is
    approached from the other side — the tolerance is set to the error the
    frame actually has. Equal must count as inside; one nanocent less must not.
    Without this, `<=` silently degrading to `<` survives every other test.
    """
    note = make_note(69, 1000.0, 1500.0)
    sung_hz = midi_to_freq(69.5)
    exact_err = abs(error_cents(sung_hz, expected_f0_hz(69, 0)))
    frames = frames_over(1000.0, 1500.0, 69.5)

    at_boundary = aligner(pitch_tolerance_cents=exact_err).align_note(note, frames, 0)
    just_under = aligner(pitch_tolerance_cents=exact_err - 1e-9).align_note(
        note, frames, 0
    )

    assert at_boundary.n_valid_in_span > 0, "error == tolerance must be accepted"
    assert just_under.n_valid_in_span == 0, "error > tolerance must be rejected"


@pytest.mark.parametrize(
    ("n_voiced", "expect_missed"),
    [(2, True), (3, False), (4, False)],
)
def test_missed_threshold_edges(n_voiced: int, expect_missed: bool) -> None:
    """expected=10, so coverage is n/10 against a 0.3 threshold."""
    note = make_note(69, 1000.0, 1100.0)
    frames = [make_frame(1000.0 + i * HOP, midi_to_freq(69)) for i in range(n_voiced)]
    r = aligner().align_note(note, frames, 0)
    assert r.expected_frame_count == 10
    assert r.coverage == pytest.approx(n_voiced / 10.0)
    assert r.missed is expect_missed


# ---------------------------------------------------------------------------
# 4. k_phrase — applied, and mandatory.
# ---------------------------------------------------------------------------


def test_k_phrase_is_applied() -> None:
    note = make_note(69, 1000.0, 1500.0)
    frames = frames_over(1000.0, 1500.0, 81)  # sung an octave up

    hit = aligner().align_note(note, frames, 12)
    miss = aligner().align_note(note, frames, 0)

    assert hit.occupancy == pytest.approx(1.0, abs=0.05)
    assert miss.occupancy == 0.0, "without k_phrase the octave must not match"
    assert hit.coverage == miss.coverage, "coverage does not depend on pitch"


def test_k_phrase_has_no_silent_default() -> None:
    """Calling without k_phrase must fail loudly, not assume 0."""
    note = make_note(69, 1000.0, 1500.0)
    with pytest.raises(TypeError):
        aligner().align_note(note, frames_over(1000.0, 1500.0, 69))  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# 5. hop_ms is a parameter.
# ---------------------------------------------------------------------------


def test_hop_ms_changes_the_denominator() -> None:
    """yin runs at 10 ms, swiftf0_onnx at 16 ms — a hard-coded 10 is a bug."""
    note = make_note(69, 1000.0, 1160.0)
    assert aligner(hop_ms=10.0).expected_frame_count(note) == 16
    assert aligner(hop_ms=16.0).expected_frame_count(note) == 10


def test_zero_hop_is_rejected() -> None:
    with pytest.raises(ValueError):
        aligner(hop_ms=0.0)


def test_expected_frame_count_is_at_least_one() -> None:
    note = make_note(69, 1000.0, 1001.0)
    assert aligner().expected_frame_count(note) == 1


# ---------------------------------------------------------------------------
# 6. No DTW — proven through its consequence.
# ---------------------------------------------------------------------------


def test_shifted_performance_loses_occupancy() -> None:
    """A note sung 200 ms late stays a note sung late.

    Nothing can prove the absence of warping directly, but warping would have
    to show up here: it would drag the shifted frames back onto the note and
    keep occupancy high.
    """
    note = make_note(69, 1000.0, 1500.0)
    on_time = frames_over(1000.0, 1500.0, 69)
    late = frames_over(1200.0, 1700.0, 69)

    r_on = aligner().align_note(note, on_time, 0)
    r_late = aligner().align_note(note, late, 0)

    assert r_on.occupancy > r_late.occupancy, (
        "a 200 ms shift must cost occupancy; if it does not, something is "
        "aligning the performance to the chart"
    )
    assert r_late.occupancy == pytest.approx(0.6, abs=0.05)


# ---------------------------------------------------------------------------
# 7. Note types.
# ---------------------------------------------------------------------------


def test_rap_note_counts_presence_not_pitch() -> None:
    """Rap is scored on rhythm only (Req 14.2)."""
    note = make_note(60, 1000.0, 1500.0, pitched=False)
    frames = frames_over(1000.0, 1500.0, 79)  # far off in pitch, on time
    r = aligner().align_note(note, frames, 0)
    assert r.occupancy == pytest.approx(1.0, abs=0.05)


def test_freestyle_notes_are_not_aligned_at_all() -> None:
    notes = [
        make_note(69, 1000.0, 1200.0),
        make_note(69, 1200.0, 1400.0, scored=False),
        make_note(69, 1400.0, 1600.0),
    ]
    frames = frames_over(1000.0, 1600.0, 69)
    out = aligner().align_notes(notes, frames, 0)
    assert len(out) == 2
    assert [a.note.type for a in out] == [NoteType.NORMAL, NoteType.NORMAL]


def test_align_notes_keeps_chart_indices() -> None:
    notes = [
        make_note(69, 1000.0, 1200.0),
        make_note(71, 1200.0, 1400.0, scored=False),
        make_note(72, 1400.0, 1600.0),
    ]
    out = aligner().align_notes(notes, frames_over(1000.0, 1600.0, 69), 0, first_index=5)
    assert [a.note_index for a in out] == [5, 7], (
        "skipping freestyle must not renumber the notes that follow it"
    )


# ---------------------------------------------------------------------------
# 8. Small helpers.
# ---------------------------------------------------------------------------


def test_expected_f0_matches_canonical_formula() -> None:
    assert expected_f0_hz(69, 0) == pytest.approx(440.0)
    assert expected_f0_hz(69, 12) == pytest.approx(880.0)
    assert expected_f0_hz(69, -12) == pytest.approx(220.0)
    assert expected_f0_hz(60, 0) == pytest.approx(261.6255653, abs=1e-6)


def test_error_cents_signs() -> None:
    assert error_cents(440.0, 440.0) == pytest.approx(0.0)
    assert error_cents(880.0, 440.0) == pytest.approx(1200.0)
    assert error_cents(220.0, 440.0) == pytest.approx(-1200.0)
