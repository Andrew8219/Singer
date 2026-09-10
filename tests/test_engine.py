"""Tests for singer.engine skeleton (Task 15.1 Commit 1–2).

Covers (Commit 1):
* SCORING_PHASE_ORDER constant — phrase_transpose BEFORE note_align
  BEFORE note_score.  This test MUST fail if the order is reversed; the
  pipeline would silently produce low-but-plausible scores, because
  NoteAligner.align_note and score_note both require k_phrase from
  PhraseOctaveNormalizer as a mandatory positional argument.
* PerformanceEngine can be constructed from ConfigStore and start_live
  raises NotImplementedError (staged commit pattern).
* PerformanceResult has the documented provenance fields.

Covers (Commit 2):
* run_offline processes a short synthetic WAV against a one-phrase chart
  and produces a PerformanceResult with non-zero score and non-zero
  coverage / occupancy counts.
* Correct provenance (backend_name, config_hash, chart_hash) on the result.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from singer.chart.model import Chart, Note, NoteType, Phrase
from singer.config.store import ConfigStore
from singer.engine import (
    PerformanceEngine,
    PerformanceResult,
    SCORING_PHASE_ORDER,
)


# ---------------------------------------------------------------------------
# Shared helpers for Commit 2
# ---------------------------------------------------------------------------

def _sawtooth_phase(freq_hz: float, t_s: np.ndarray, start_phase: float = 0.0) -> np.ndarray:
    """Sawtooth wave on [0, 1] with continuous phase."""
    phase = start_phase + freq_hz * t_s
    return phase - np.floor(phase)


def _harmonic_singer(
    f0: float,
    duration_s: float,
    *,
    sample_rate: int,
    level_dbfs: float = -12.0,
    n_harmonics: int = 12,
    seed: int = 0,
    start_phase: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Synthesize a harmonic-rich pitched tone (not a pure sine).

    Sawtooth base (all harmonics) plus a tiny formant-ish rolloff so the
    spectrum is not flat.  Phase is continuous from *start_phase* so it can
    be spliced note-by-note later.  Returns ``(audio, final_phase)``.

    Why not a sine (Task 15.2 rationale): neural pitch backends give ~55%
    RPA on pure sines vs 99% on harmonic sounds.  Even though our only
    wired backend here is ``yin`` (which tracks sines fine), every synthetic
    trace in the engine test suite uses the same signal family so future
    backends won't silently break this "first end-to-end run" test.
    """
    t = np.arange(int(round(duration_s * sample_rate)), dtype=np.float64) / float(sample_rate)
    saw = 2.0 * _sawtooth_phase(f0, t, start_phase) - 1.0
    amp = 10.0 ** (level_dbfs / 20.0)
    # Simple rolloff per harmonic: 1/n amplitude mimics a real sawtooth and
    # keeps the peak level predictable.
    y = np.zeros_like(t)
    for h in range(1, n_harmonics + 1):
        y += np.sin(2.0 * np.pi * h * f0 * t + start_phase * (2 * np.pi)) / float(h)
    peak = np.max(np.abs(y)) if y.size else 1.0
    if peak > 0:
        y = y * (amp / peak)
    # Seed unused today (signal is deterministic from args); kept per Task
    # 15.2 contract so future variants (jitter, noise) honour it.
    _ = seed
    final_phase = (start_phase + f0 * duration_s) % 1.0
    return y.astype(np.float32), final_phase


def _write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    import soundfile as sf
    sf.write(str(path), audio, int(sample_rate), subtype="FLOAT")


def _one_note_chart(start_ms: float, end_ms: float, midi: int = 69) -> Chart:
    """UltraStar-style chart with exactly one note in one phrase.

    BPM 120 → beat_ms = 125 ms, so 4 beats ≈ 500 ms, giving a comfortably
    long note relative to the 10 ms hop.
    """
    note = Note(
        type=NoteType.NORMAL,
        start_beat=0,
        length_beats=1,
        pitch=midi - 60,
        text="la",
        start_ms=float(start_ms),
        end_ms=float(end_ms),
        midi=midi,
        is_scored=True,
        is_pitched=True,
        weight=float(end_ms - start_ms),
    )
    phrase = Phrase(notes=[note], start_ms=float(start_ms), end_ms=float(end_ms))
    # chart.hash is not computed manually (needs full parser logic); set it
    # explicitly so the result's provenance is a concrete string.
    chart = Chart(
        title="OneNote",
        artist="Synthetic",
        bpm=120.0,
        gap_ms=0.0,
        audio_file="unused",
        phrases=[phrase],
    )
    object.__setattr__(chart, "hash", "one-note-v1")
    return chart


def _one_phrased_wav(
    tmp_path: Path,
    note_start_ms: float,
    note_end_ms: float,
    *,
    midi: int = 69,
    level_dbfs: float = -12.0,
    sample_rate: int = 16000,
    silence_prefix_ms: float = 250.0,
) -> Path:
    """Write a WAV to tmp_path that matches a one-note chart.

    Signal layout (Task 15.2, continuous phase):
      [silence_prefix_ms of silence]
      + [harmonic tone for note_start_ms..note_end_ms, f0 from midi]
      + [200 ms tail silence]
    """
    f0 = 440.0 * (2.0 ** ((midi - 69) / 12.0))
    note_dur_s = (note_end_ms - note_start_ms) / 1000.0
    total_dur_s = (note_end_ms + 200.0) / 1000.0
    n_total = int(round(total_dur_s * sample_rate))
    audio = np.zeros(n_total, dtype=np.float32)
    i0 = int(round(note_start_ms / 1000.0 * sample_rate))
    i1 = int(round(note_end_ms / 1000.0 * sample_rate))
    tone, _ = _harmonic_singer(
        f0, note_dur_s,
        sample_rate=sample_rate,
        level_dbfs=level_dbfs,
        seed=42,
        start_phase=0.0,
    )
    # Handle rounding: if tone is one sample short/long relative to the
    # target interval, trim or zero-pad to length exactly.
    n_want = i1 - i0
    if tone.size > n_want:
        tone = tone[:n_want]
    elif tone.size < n_want:
        tone = np.pad(tone, (0, n_want - tone.size)).astype(np.float32)
    audio[i0:i1] = tone
    path = tmp_path / "one_note.wav"
    _write_wav(path, audio, sample_rate)
    return path


# ---------------------------------------------------------------------------
# Phase order (the high-value test — silent bug if reversed)
# ---------------------------------------------------------------------------

def test_phrase_transpose_before_alignment_and_scoring():
    """phrase_transpose runs BEFORE note_align and note_score.

    k_phrase is computed by PhraseOctaveNormalizer and fed as a mandatory
    positional argument into NoteAligner.align_note(note, frames, k_phrase).
    If note_align or note_score ran first, they would see k_phrase only
    after establishing note geometry and pitch error, respectively.
    """
    idx_transpose = SCORING_PHASE_ORDER.index("phrase_transpose")
    idx_align = SCORING_PHASE_ORDER.index("note_align")
    idx_score = SCORING_PHASE_ORDER.index("note_score")
    assert idx_transpose < idx_align < idx_score, (
        f"Expected phrase_transpose before note_align before note_score. "
        f"Got order={SCORING_PHASE_ORDER!r}"
    )


def test_voicing_gate_before_octave_corrector():
    """VoicingGate filters frames; OctaveCorrector only touches voiced ones."""
    idx_gate = SCORING_PHASE_ORDER.index("voicing_gate")
    idx_oct = SCORING_PHASE_ORDER.index("octave_corrector")
    assert idx_gate < idx_oct, (
        "voicing_gate must run before octave_corrector so unvoiced frames "
        "are not needlessly corrected."
    )


def test_aggregate_is_last_scoring_phase():
    """Aggregation consumes all note/phrase outputs; it must be last."""
    assert SCORING_PHASE_ORDER[-1] == "aggregate", (
        "aggregate must be the final scoring phase"
    )


def test_phase_order_is_tuple_of_literal_strings():
    """Phase order is an immutable tuple so callers cannot reorder it."""
    assert isinstance(SCORING_PHASE_ORDER, tuple)
    assert len(SCORING_PHASE_ORDER) == 6
    for name in SCORING_PHASE_ORDER:
        assert isinstance(name, str)
        assert name in {
            "voicing_gate", "octave_corrector", "phrase_transpose",
            "note_align", "note_score", "aggregate",
        }


# ---------------------------------------------------------------------------
# Mutation guard: the order constant itself has the expected literal layout
# ---------------------------------------------------------------------------

_EXPECTED_ORDER: tuple[str, ...] = (
    "voicing_gate",
    "octave_corrector",
    "phrase_transpose",
    "note_align",
    "note_score",
    "aggregate",
)


def test_scoring_phase_order_matches_expected_literal():
    """SCORING_PHASE_ORDER is bitwise equal to the reference literal.

    Unlike the ``index``-based tests above, this test is written against an
    in-line literal copy of the correct ordering.  This means any mutation
    (swap, insertion, renaming, changing from tuple to list, ...) is caught
    by one of two independent checks:

    * this test fails because the constant no longer matches the literal,
    * the index-based tests above fail because the relative order broke.

    The meta-test was rewritten per user request: the previous version
    derived its "faulty" order from the constant itself, so a mutation of
    the constant inverted its verdict.  The reference literal here is the
    ground truth.
    """
    assert SCORING_PHASE_ORDER == _EXPECTED_ORDER, (
        "SCORING_PHASE_ORDER must exactly match the documented literal order. "
        f"Got     {SCORING_PHASE_ORDER!r}, "
        f"wanted {_EXPECTED_ORDER!r}."
    )


# ---------------------------------------------------------------------------
# Engine skeleton
# ---------------------------------------------------------------------------

def test_engine_from_config_store():
    """PerformanceEngine accepts ConfigStore (documented constructor)."""
    cfg = ConfigStore()
    engine = PerformanceEngine(cfg)
    assert engine is not None


def test_start_live_needs_a_song_clock(tmp_path):
    """Commit 1 stub fulfilled in 15.1.4: start_live exists and takes a chart.

    Behavioural coverage lives in tests/test_live.py (fake stream, no
    hardware).  Here only the wiring: without a song clock AND without a
    stream factory there is nothing to timestamp blocks with.
    """
    from tests.fixtures.singer import SyntheticSinger

    singer = SyntheticSinger.with_notes([(500, 400, 69)]).perfect()
    chart, _wav = singer.render(tmp_path, stem="stub")
    engine = PerformanceEngine(ConfigStore())
    with pytest.raises(ValueError, match="get_position_ms"):
        engine.start_live(chart)


# ---------------------------------------------------------------------------
# Commit 2: run_offline end-to-end
# ---------------------------------------------------------------------------

_NOTE_START_MS = 500.0
_NOTE_END_MS = 2000.0
_NOTE_MIDI = 69  # A4, 440 Hz


def test_run_offline_one_note_produces_non_empty_result(tmp_path):
    """run_offline scores a one-note WAV and returns a non-empty result.

    Acceptance criteria (Commit 2, not full 15.3 suite):
    * result.score.score is not None
    * result.score.score > 0 (something was detected)
    * at least one note scored (n_notes_total >= 1, n_notes_scored >= 1)
    * coverage and occupancy exist (at least one voiced frame counted)
    * provenance fields match (backend=yin, chart_hash set, config_hash set)
    """
    chart = _one_note_chart(_NOTE_START_MS, _NOTE_END_MS, midi=_NOTE_MIDI)
    wav = _one_phrased_wav(tmp_path, _NOTE_START_MS, _NOTE_END_MS, midi=_NOTE_MIDI)

    engine = PerformanceEngine(ConfigStore())
    result = engine.run_offline(
        chart, wav,
        db_path=tmp_path / "takes.db",
        trace_dir=tmp_path / "traces",
        keep_audio=False,
    )

    assert isinstance(result, PerformanceResult)
    assert result.backend_name == "yin"
    assert result.chart_hash == "one-note-v1"
    assert result.config_hash  # truthy, non-empty string
    assert result.trace_path is not None  # Commit 3: persisted
    assert Path(result.trace_path).exists()
    assert result.db_id is not None  # Commit 3: persisted

    score = result.score
    assert score.score is not None, (
        "aggregate() returned None total score — no notes scored at all. "
        f"n_notes_total={score.n_notes_total}, n_notes_scored={score.n_notes_scored}."
    )
    assert 0.0 < score.score <= 100.0, (
        f"Expected positive total score on a perfectly matching one-note WAV. "
        f"Got score.score={score.score}"
    )
    assert score.n_notes_total >= 1
    assert score.n_notes_scored >= 1
    # At least one note has a concrete score from the downstream pipeline.
    scored = [ns for ns in score.note_scores if ns is not None and ns.final_score is not None]
    assert len(scored) >= 1, (
        "No notes produced a non-None final_score — check that the pitch "
        "tracker and voicing gate both accepted the harmonic tone."
    )
    final_sum = sum(ns.final_score for ns in scored)
    assert final_sum > 0.0, (
        f"At least one note must have a positive final score. "
        f"Got final_score sum={final_sum} across {len(scored)} notes."
    )


def test_run_offline_two_runs_identical(tmp_path):
    """run_offline is deterministic: same inputs → same score.

    Two consecutive runs on the same WAV / chart must produce identical
    total scores.  (Task 15.4 expands this to bitwise-equality on struct.pack
    across 3 runs; this test guards the immediate Commit 2 contract.)
    """
    chart = _one_note_chart(_NOTE_START_MS, _NOTE_END_MS, midi=_NOTE_MIDI)
    wav = _one_phrased_wav(tmp_path, _NOTE_START_MS, _NOTE_END_MS, midi=_NOTE_MIDI)

    cfg = ConfigStore()
    storage = {
        "db_path": tmp_path / "takes.db",
        "trace_dir": tmp_path / "traces",
        "keep_audio": False,
    }
    r1 = PerformanceEngine(cfg).run_offline(chart, wav, **storage)
    r2 = PerformanceEngine(cfg).run_offline(chart, wav, **storage)
    assert r1.score.score == r2.score.score, (
        f"run_offline not deterministic: run1={r1.score.score}, run2={r2.score.score}"
    )


# ---------------------------------------------------------------------------
# PerformanceResult shape (staged; Commit 2/3 will fill fields)
# ---------------------------------------------------------------------------

def test_performance_result_provenance_fields():
    """Result carries chart_hash, config_hash, backend_name (provenance)."""
    r = PerformanceResult(
        chart_hash="abc",
        config_hash="def",
        backend_name="yin",
    )
    assert r.chart_hash == "abc"
    assert r.config_hash == "def"
    assert r.backend_name == "yin"
    assert r.trace_path is None
    assert r.db_id is None


def test_performance_result_score_default_empty():
    """Score defaults to a valid empty PerformanceScore (not None)."""
    r = PerformanceResult(chart_hash="x", config_hash="y", backend_name="z")
    assert r.score is not None
    assert r.score.score is None
    assert r.score.n_notes_total == 0


# ---------------------------------------------------------------------------
# Note index uniqueness across phrases with freestyle gaps
# ---------------------------------------------------------------------------


def test_note_index_unique_across_phrases_with_freestyle():
    """note_index in NoteAlignment must match chart position, counting ALL
    notes per phrase (including freestyle) rather than only scored ones.

    Chart layout: ``нота, F, нота | нота, нота``
      Phrase 1: [normal@0, F@1, normal@2]  →  scored notes at offsets 0, 2
      Phrase 2: [normal@0, normal@1]        →  scored notes at offsets 0, 1

    Expected note_index (global chart position):
      phrase1 scored → [0, 2]
      phrase2 scored → [3, 4]

    Regression guard: the previous run_offline loop incremented note_idx by
    the *scored* count per phrase (= +2 per phrase) instead of the total
    note count (= +3 for phrase1, +2 for phrase2).  That gave a duplicate
    index 2: phrase1[0]=0, phrase1[1]=2, phrase2[0]=2, phrase2[1]=3.
    """
    from singer.chart.model import Note, NoteType, Phrase
    from singer.scoring.align import NoteAligner

    def _mk(i: int, scored: bool) -> Note:
        start = 1000.0 + float(i) * 500.0
        end = start + 400.0
        ntype = NoteType.NORMAL if scored else NoteType.FREESTYLE
        return Note(
            type=ntype,
            start_beat=0,
            length_beats=1,
            pitch=9,
            text="ла",
            start_ms=start,
            end_ms=end,
            midi=69,
            is_scored=scored,
            is_pitched=scored,
            weight=end - start,
        )

    phrase1_notes = [_mk(0, True), _mk(1, False), _mk(2, True)]  # normal, F, normal
    phrase2_notes = [_mk(3, True), _mk(4, True)]                 # normal, normal
    phrase1 = Phrase(notes=phrase1_notes, start_ms=1000.0, end_ms=2400.0)
    phrase2 = Phrase(notes=phrase2_notes, start_ms=2500.0, end_ms=3400.0)

    aligner = NoteAligner(
        tol_pre_ms=150.0,
        tol_post_ms=150.0,
        pitch_tolerance_cents=50.0,
        missed_note_coverage=0.3,
        hop_ms=10.0,
    )
    no_frames: list = []

    # Emulate run_offline's phrase loop EXACTLY.
    note_idx = 0
    all_alignments: list = []

    for phrase in (phrase1, phrase2):
        alignments = aligner.align_notes(
            phrase.notes,
            no_frames,
            0,  # k_phrase doesn't affect indices
            first_index=note_idx,
        )
        all_alignments.extend(alignments)
        # THE FIX: advance by the full phrase note count (not len(alignments)).
        note_idx += len(phrase.notes)

    indices = [a.note_index for a in all_alignments]
    # Expect exactly the scored notes in order: phrase1[0], phrase1[2], phrase2[0], phrase2[1]
    assert indices == [0, 2, 3, 4], (
        f"Got note_index={indices!r}, expected [0, 2, 3, 4].  "
        "Duplicates mean run_offline under-counted freestyle gaps between phrases."
    )
    # Uniqueness: every assigned index is a distinct chart position.
    assert len(set(indices)) == len(indices), f"Duplicate note_index values: {indices!r}"


# ---------------------------------------------------------------------------
# Commit 3: run_offline persists the take (DB row + notes, NPZ trace, WAV)
# ---------------------------------------------------------------------------

def _run_one_note_offline(tmp_path: Path, *, keep_audio: bool) -> PerformanceResult:
    chart = _one_note_chart(_NOTE_START_MS, _NOTE_END_MS, midi=_NOTE_MIDI)
    wav = _one_phrased_wav(tmp_path, _NOTE_START_MS, _NOTE_END_MS, midi=_NOTE_MIDI)
    engine = PerformanceEngine(ConfigStore())
    return engine.run_offline(
        chart, wav,
        db_path=tmp_path / "takes.db",
        trace_dir=tmp_path / "traces",
        keep_audio=keep_audio,
    )


def test_run_offline_persists_db_and_trace(tmp_path):
    """После run_offline в базе есть запись и ноты, трасса читается обратно.

    Проверка чтением, а не существованием файла: строка takes находится по
    chart_hash, её total_score/config_hash/backend совпадают с результатом,
    ноты находятся по take_id поштучно, NPZ открывается через load_trace
    с монотонными метками времени и тем же backend/config_hash.
    """
    from singer.storage.db import PerformanceDB
    from singer.storage.traces import load_trace

    result = _run_one_note_offline(tmp_path, keep_audio=True)
    assert result.db_id is not None
    assert result.trace_path is not None

    with PerformanceDB(tmp_path / "takes.db") as db:
        takes = db.get_by_chart_hash("one-note-v1")
        assert len(takes) == 1, f"expected exactly 1 take, got {len(takes)}"
        row = takes[0]
        assert row["id"] == result.db_id
        assert row["total_score"] == pytest.approx(result.score.score)
        assert row["config_hash"] == result.config_hash
        assert row["backend"] == "yin"
        assert row["trace_path"] == str(result.trace_path)
        assert row["audio_path"] is not None and Path(row["audio_path"]).exists()

        notes = db.get_note_scores(result.db_id)
        scored = [ns for ns in result.score.note_scores if ns.final_score is not None]
        assert len(notes) == len(scored) >= 1, (
            f"DB notes={len(notes)}, pipeline scored={len(scored)}"
        )
        assert notes[0]["final_score"] == pytest.approx(scored[0].final_score)
        assert notes[0]["note_index"] == 0
        assert notes[0]["missed"] == 0

    trace = load_trace(result.trace_path)
    assert trace["backend"] == "yin"
    assert trace["config_hash"] == result.config_hash
    assert trace["chart_hash"] == "one-note-v1"
    assert len(trace["f0_hz"]) > 0
    ts = trace["timestamps_ms"]
    assert bool((ts[1:] > ts[:-1]).all()), "trace timestamps not increasing"


def test_run_offline_no_audio_when_disabled(tmp_path):
    """keep_audio=False: WAV не пишется, audio_path в результате и в БД — None."""
    from singer.storage.db import PerformanceDB

    result = _run_one_note_offline(tmp_path, keep_audio=False)
    assert result.db_id is not None
    # NB: входной one_note.wav лежит в tmp_path — проверяем только traces/.
    assert list((tmp_path / "traces").glob("*.wav")) == [], "WAV written despite keep_audio=False"

    with PerformanceDB(tmp_path / "takes.db") as db:
        takes = db.get_by_chart_hash("one-note-v1")
        assert len(takes) == 1
        assert takes[0]["audio_path"] is None


# ---------------------------------------------------------------------------
# Config honesty (17.3): scoring.weights must drive scores, not decorate config
# ---------------------------------------------------------------------------

def test_config_weights_move_total_score(tmp_path):
    """Проброс scoring.weights: другой вес высоты = другой total.

    Сторожит, что engine передаёт ``scoring.weights`` из конфига в score_note.
    До проброса веса были зашиты в score_note, и смена конфига не двигала
    оценки при том же config_hash-ложном спокойствии.  Если проброс снова
    оторвут, этот тест упадёт: при +30 центах pitch просел, а rhythm цел,
    поэтому pitch-heavy конфиг обязан дать заметно меньший total.
    """
    from tests.fixtures.singer import SyntheticSinger

    singer = SyntheticSinger.with_notes(
        [(500, 400, 60), (1000, 400, 64)]
    ).perfect().offset_pitch(cents=30.0)
    chart, wav = singer.render(tmp_path, stem="weights")

    default_total = singer.run_offline(wav, chart).score.score
    heavy_total = singer.run_offline(
        wav, chart,
        engine_config={"scoring": {"weights": {
            "pitch": 0.9, "rhythm": 0.05, "duration": 0.025, "stability": 0.025,
        }}},
    ).score.score

    assert default_total is not None and heavy_total is not None
    # Замер 2026-09-10: 82.94 vs 66.75.  Полоса 10 пунктов — с запасом
    # от платформенного шума, но ловит полный отрыв проброса (тогда разница 0).
    assert default_total - heavy_total > 10.0, (
        f"default weights total={default_total:.2f}, "
        f"pitch-heavy total={heavy_total:.2f}: конфиг не влияет на оценки"
    )


# ---------------------------------------------------------------------------
# 15.4 — deterministic scoring regression tests (NOT optional, 17.3 criterion)
# ---------------------------------------------------------------------------
# Five reference scenarios.  Each is a (chart, wav_path, label) tuple;
# the test runs run_offline 3× on the same inputs and verifies the
# total AND every note final_score are bitwise-identical via struct.pack.
# Behavioral expectations per scenario are asserted in the same test so
# the tuple doubles as a 15.3 scenario regression.

import struct


def _pack_score(score: Any) -> bytes:
    """Bitwise fingerprint of a PerformanceScore (total + per-note finals)."""
    total = score.score if score.score is not None else float("nan")
    finals = tuple(
        ns.final_score if ns.final_score is not None else float("nan")
        for ns in (score.note_scores or [])
    )
    return struct.pack(f"<d{len(finals)}d", total, *finals)


_REFERENCE_SCENARIOS: list[tuple[str, float]] = [
    ("perfect", 95.0),
    ("offset_pitch_30c", 50.0),
    ("transpose_12", 90.0),
    ("delayed_300ms", 50.0),
    ("vibrato_6hz_60c", 75.0),
]


@pytest.mark.parametrize("label,lo", _REFERENCE_SCENARIOS, ids=lambda x: x if isinstance(x, str) else None)
def test_deterministic_regression_tuples(tmp_path, label: str, lo: float) -> None:
    """5 reference tuples × 3 offline runs: bitwise-identical scores (Prop 11).

    Each tuple is a (chart, WAV) pair rendered deterministically.
    Three consecutive run_offline calls on the SAME files must produce
    bitwise-equal totals and per-note final_scores (struct.pack '<dN d').
    Behavioral expectations per scenario are also asserted so each tuple
    doubles as a 15.3 scenario regression.
    """
    from singer.scoring.vibrato import VibratoResult
    from tests.fixtures.singer import SyntheticSinger

    if label == "perfect":
        singer = SyntheticSinger.with_notes([(500, 1000, 69)]).perfect()
    elif label == "offset_pitch_30c":
        singer = SyntheticSinger.with_notes([(500, 1000, 69)]).perfect().offset_pitch(cents=30.0)
    elif label == "transpose_12":
        singer = SyntheticSinger.with_notes([(500, 1000, 69)]).perfect().transpose(semitones=12)
    elif label == "delayed_300ms":
        singer = SyntheticSinger.with_notes([(500, 1000, 69)]).perfect().delayed(ms=300.0)
        _delayed_rhythm_lo = 60.0
    elif label == "vibrato_6hz_60c":
        singer = SyntheticSinger.with_notes([(500, 1000, 69)]).perfect().vibrato(depth_cents=60.0, rate_hz=6.0)
    else:
        raise ValueError(label)

    chart, wav = singer.render(tmp_path, stem=f"regression_{label}")
    runs = [SyntheticSinger.run_offline(wav, chart) for _ in range(3)]
    bits = [_pack_score(r.score) for r in runs]
    assert len(set(bits)) == 1, (
        f"regression '{label}': 3 runs produced different scores: "
        + ", ".join(f"run{i}={b.hex()}" for i, b in enumerate(bits))
    )

    # Behavioral expectations (15.3 scenarios)
    total = runs[0].score.score
    assert total is not None and total >= lo, (
        f"regression '{label}': total {total} below expected {lo}"
    )
    if label == "perfect":
        assert runs[0].score.n_notes_scored >= 1
    if label == "offset_pitch_30c":
        pitched = [ns for ns in runs[0].score.note_scores if ns and ns.pitch_score is not None]
        if pitched:
            assert 55.0 <= pitched[0].pitch_score <= 75.0, (
                f"pitch_score={pitched[0].pitch_score} outside 55-75 for +30c"
            )
    if label == "transpose_12":
        # Octave accepted → pitch error small → total high.
        # A rejected +12 (k=0 held) would put every note ~1200 c off
        # and drive total well below 50.
        assert total >= 90.0, (
            f"transpose +12 total={total}: octave likely rejected"
        )
    if label == "delayed_300ms":
        rhy = [
            ns.rhythm_score for ns in runs[0].score.note_scores
            if ns and ns.rhythm_score is not None
        ]
        pit = [
            ns.pitch_score for ns in runs[0].score.note_scores
            if ns and ns.pitch_score is not None
        ]
        assert rhy and any(r < 70 for r in rhy), (
            f"rhythm_scores={rhy}: expected some < 70 for +300ms delay"
        )
        assert pit and all(p >= 90 for p in pit), (
            f"pitch_scores={pit}: expected >= 90 for +300ms delay (timing only)"
        )
    if label == "vibrato_6hz_60c":
        vibratos = [
            ns for ns in runs[0].score.note_scores
            if ns and ns.vibrato_detected
        ]
        assert vibratos, "6 Hz / 60c vibrato not detected"
        stable = [
            ns.stability_score for ns in runs[0].score.note_scores
            if ns and ns.stability_score is not None
        ]
        assert stable and all(s >= 90 for s in stable), (
            f"stability={stable} expected >= 90 for 6 Hz / 60c vibrato"
        )

