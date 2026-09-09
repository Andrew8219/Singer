"""Tests for singer.storage.db — SQLite persistence (Req 20).

Covers:
    Schema: tables, columns, indexes, NULL vs 0.
    NULL against zero round-trip: pitch_score=None ≠ pitch_score=0.0.
    Atomic transaction: mid-insert failure → no partial data.
    Repeated open: idempotent, no data loss.
    Cascade delete: removing a take removes its notes.
    PRAGMA foreign_keys: explicitly verified ON.
    Query methods: by chart_hash, last N, best by total_score.
    measured_latency_ms None when no calibration.
    started_at UTC ISO-8601 with timezone.
    note_index preserved (not renumbered).
"""

from __future__ import annotations

import sqlite3 as _sqlite3
from pathlib import Path

import pytest

from singer.chart.model import Note, NoteType
from singer.scoring.aggregate import PerformanceScore, PhraseScore
from singer.scoring.align import NoteAlignment
from singer.scoring.note_score import NoteScore
from singer.storage.db import PerformanceDB


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    """Unique DB path per test."""
    return tmp_path / "test.db"


@pytest.fixture
def db(db_path: Path) -> PerformanceDB:
    """Fresh PerformanceDB for each test."""
    return PerformanceDB(db_path)


def _make_note(
    midi: int = 69,
    start_ms: float = 1000.0,
    end_ms: float = 1500.0,
    *,
    scored: bool = True,
    pitched: bool = True,
    golden: bool = False,
) -> Note:
    if not scored:
        ntype = NoteType.FREESTYLE
    elif golden:
        ntype = NoteType.GOLDEN
    elif not pitched:
        ntype = NoteType.RAP
    else:
        ntype = NoteType.NORMAL
    return Note(
        type=ntype, start_beat=0, length_beats=1,
        pitch=midi - 60, text="la",
        start_ms=start_ms, end_ms=end_ms,
        midi=midi, is_scored=scored, is_pitched=pitched,
        weight=(end_ms - start_ms),
    )


def _make_alignment(
    note: Note | None = None,
    *,
    occupancy: float = 1.0,
    coverage: float = 1.0,
    missed: bool = False,
    n_valid_in_span: int = 10,
    n_voiced_in_window: int = 10,
    expected_frame_count: int = 10,
) -> NoteAlignment:
    """A real alignment carrying note identity + metrics for storage tests."""
    return NoteAlignment(
        note_index=0,
        note=note if note is not None else _make_note(),
        expected_frame_count=expected_frame_count,
        n_voiced_in_window=n_voiced_in_window,
        n_valid_in_span=n_valid_in_span,
        occupancy=occupancy,
        coverage=coverage,
        missed=missed,
    )


def _make_score(
    pitch_score: float | None = 80.0,
    rhythm_score: float = 100.0,
    duration_score: float = 100.0,
    stability_score: float | None = 80.0,
    final_score: float | None = 80.0,
    signed_error_cents: float | None = 0.0,
    median_err_cents: float | None = 10.0,
    actual_duration_ms: float = 500.0,
    onset_error_ms: float | None = None,
    vibrato_detected: bool = False,
    vibrato_rate_hz: float | None = None,
    vibrato_extent_cents: float | None = None,
) -> NoteScore:
    return NoteScore(
        pitch_score=pitch_score, rhythm_score=rhythm_score,
        duration_score=duration_score, stability_score=stability_score,
        signed_error_cents=signed_error_cents,
        median_err_cents=median_err_cents,
        actual_duration_ms=actual_duration_ms,
        onset_error_ms=onset_error_ms,
        final_score=final_score,
        vibrato_detected=vibrato_detected,
        vibrato_rate_hz=vibrato_rate_hz,
        vibrato_extent_cents=vibrato_extent_cents,
    )


def _make_performance(
    score: float | None = 80.0,
    mean_signed_error: float | None = 5.0,
    n_notes_total: int = 1,
    n_notes_scored: int = 1,
) -> PerformanceScore:
    return PerformanceScore(
        score=score, mean_signed_error=mean_signed_error,
        n_notes_total=n_notes_total, n_notes_scored=n_notes_scored,
    )


# ---------------------------------------------------------------------------
# 1. Schema: tables and columns exist, NULLable
# ---------------------------------------------------------------------------


def test_schema_has_takes_table(db: PerformanceDB) -> None:
    """takes table exists after init."""
    cols = [r[1] for r in db.conn.execute(
        "PRAGMA table_info(takes)"
    )]
    assert "id" in cols
    assert "chart_hash" in cols
    assert "started_at" in cols
    assert "total_score" in cols
    assert "measured_latency_ms" in cols
    assert "audio_path" in cols


def test_schema_has_note_scores_table(db: PerformanceDB) -> None:
    """note_scores table exists."""
    cols = [r[1] for r in db.conn.execute(
        "PRAGMA table_info(note_scores)"
    )]
    assert "take_id" in cols
    assert "note_index" in cols
    assert "pitch_score" in cols
    assert "stability_score" in cols
    assert "onset_error_ms" in cols


def test_schema_score_columns_are_nullable(db: PerformanceDB) -> None:
    """All score columns in note_scores are NULLABLE (NOT NULL flag is 0)."""
    cols = db.conn.execute(
        "PRAGMA table_info(note_scores)"
    ).fetchall()
    nullable = {r[1]: r[3] for r in cols}
    for col in ("pitch_score", "rhythm_score", "duration_score",
                "stability_score", "signed_error_cents", "median_err_cents",
                "final_score"):
        assert nullable[col] == 0, (
            f"{col} should be nullable"
        )


# ---------------------------------------------------------------------------
# 2. NULL vs zero round-trip (the main test)
# ---------------------------------------------------------------------------


def test_none_vs_zero_round_trip(db: PerformanceDB) -> None:
    """pitch_score=None and pitch_score=0.0 survive a round-trip.

    Insert one note with pitch_score=None and another with pitch_score=0.0.
    Read back and confirm the distinction is preserved.
    """
    note1 = _make_note(start_ms=0, end_ms=500)
    note2 = _make_note(start_ms=1000, end_ms=1500)
    ns1 = _make_score(pitch_score=None, stability_score=None, median_err_cents=None)
    ns2 = _make_score(pitch_score=0.0, stability_score=0.0, median_err_cents=0.0)

    perf = _make_performance(score=70.0)
    db.insert_take_simple(
        chart_hash="chart1", song_title="song", artist="artist",
        started_at="2024-01-01T00:00:00+00:00",
        backend="yin", config_hash="cfg1",
        engine_version="0.1.0", input_device="mic",
        measured_latency_ms=None,
        trace_path="/tmp/trace.npz",
        audio_path=None,
        performance=perf,
        note_scores=[
            (0, _make_alignment(note1), ns1),
            (1, _make_alignment(note2), ns2),
        ],
    )

    notes = db.get_note_scores(1)
    # First note: None
    assert notes[0]["pitch_score"] is None
    assert notes[0]["stability_score"] is None
    assert notes[0]["median_err_cents"] is None
    # Second note: 0.0
    assert notes[1]["pitch_score"] == 0.0
    assert notes[1]["stability_score"] == 0.0
    assert notes[1]["median_err_cents"] == 0.0


def test_missed_note_zero_vs_none(db: PerformanceDB) -> None:
    """Missed note: signed_error_cents=None, pitch_score=0.0.

    Missed notes return 0.0 in pitch_score (measured as bad)
    but None in signed_error_cents (excluded from statistics).
    """
    ns = _make_score(pitch_score=0.0, signed_error_cents=None)
    perf = _make_performance(score=0.0)
    db.insert_take_simple(
        chart_hash="chart1", song_title="song", artist="artist",
        started_at="2024-01-01T00:00:00+00:00",
        backend="yin", config_hash="cfg1",
        engine_version="0.1.0", input_device="mic",
        measured_latency_ms=None,
        trace_path="/tmp/trace.npz",
        audio_path=None,
        performance=perf,
        note_scores=[(0, _make_alignment(), ns)],
    )
    notes = db.get_note_scores(1)
    assert notes[0]["pitch_score"] == 0.0
    assert notes[0]["signed_error_cents"] is None


# ---------------------------------------------------------------------------
# 3. Atomic transaction
# ---------------------------------------------------------------------------


def test_atomic_insert_failure_no_partial_data(db: PerformanceDB) -> None:
    """If inserting notes fails, no take row remains.

    We simulate an error during note insertion by passing a bad
    note_score object that raises on attribute access.
    """
    import datetime as _dt

    perf = _make_performance(score=70.0)

    # Build a bad NoteScore that raises on attribute access
    class BadNoteScore:
        @property
        def pitch_score(self):
            raise ValueError("Boom")
        @property
        def rhythm_score(self): return 0.0
        @property
        def duration_score(self): return 0.0
        @property
        def stability_score(self): return 0.0
        @property
        def signed_error_cents(self): return 0.0
        @property
        def median_err_cents(self): return 0.0
        @property
        def actual_duration_ms(self): return 0.0
        @property
        def onset_error_ms(self): return None
        @property
        def final_score(self): return 0.0

    with pytest.raises(Exception):
        db.insert_take_simple(
            chart_hash="chart1", song_title="song", artist="artist",
            started_at="2024-01-01T00:00:00+00:00",
            backend="yin", config_hash="cfg1",
            engine_version="0.1.0", input_device="mic",
            measured_latency_ms=None,
            trace_path="/tmp/trace.npz",
            audio_path=None,
            performance=perf,
            note_scores=[(0, _make_alignment(), BadNoteScore())],
        )

    # No takes should exist
    takes = db.get_last_n(10)
    assert len(takes) == 0


# ---------------------------------------------------------------------------
# 4. Repeated open is idempotent
# ---------------------------------------------------------------------------


def test_reopen_db_preserves_data(db: PerformanceDB) -> None:
    """Opening an existing DB does not recreate or corrupt data."""
    db.insert_take_simple(
        chart_hash="chart1", song_title="song", artist="artist",
        started_at="2024-01-01T00:00:00+00:00",
        backend="yin", config_hash="cfg1",
        engine_version="0.1.0", input_device="mic",
        measured_latency_ms=None,
        trace_path="/tmp/trace.npz",
        audio_path=None,
        performance=_make_performance(score=70.0),
        note_scores=[(0, _make_alignment(), _make_score())],
    )
    db.close()

    # Reopen same path
    db2 = PerformanceDB(db._db_path)
    takes = db2.get_last_n(10)
    assert len(takes) == 1
    notes = db2.get_note_scores(takes[0]["id"])
    assert len(notes) == 1
    db2.close()


# ---------------------------------------------------------------------------
# 5. PRAGMA foreign_keys = ON and cascade delete
# ---------------------------------------------------------------------------


def test_foreign_keys_pragma_is_on(db: PerformanceDB) -> None:
    """PRAGMA foreign_keys must be ON for cascade delete to work."""
    result = db.conn.execute("PRAGMA foreign_keys").fetchone()
    assert result[0] == 1, (
        "PRAGMA foreign_keys must be ON for cascade delete to work"
    )


def test_cascade_delete_removes_note_scores(db: PerformanceDB) -> None:
    """Deleting a take removes its note_scores (FK ON DELETE CASCADE).

    Also tests that PRAGMA foreign_keys is ON — without it, the
    cascade would silently not work and this test would pass
    even with the bug.
    """
    assert db.conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1

    db.insert_take_simple(
        chart_hash="chart1", song_title="song", artist="artist",
        started_at="2024-01-01T00:00:00+00:00",
        backend="yin", config_hash="cfg1",
        engine_version="0.1.0", input_device="mic",
        measured_latency_ms=None,
        trace_path="/tmp/trace.npz",
        audio_path=None,
        performance=_make_performance(score=70.0),
        note_scores=[(0, _make_alignment(), _make_score())],
    )
    take_id = db.get_last_n(1)[0]["id"]
    assert len(db.get_note_scores(take_id)) == 1

    db.delete_take(take_id)

    # Check note_scores table is empty
    remaining = db.conn.execute(
        "SELECT COUNT(*) FROM note_scores"
    ).fetchone()[0]
    assert remaining == 0

    # Check takes table is empty
    remaining_takes = db.conn.execute(
        "SELECT COUNT(*) FROM takes"
    ).fetchone()[0]
    assert remaining_takes == 0


# ---------------------------------------------------------------------------
# 6. Query methods
# ---------------------------------------------------------------------------


def test_get_by_chart_hash(db: PerformanceDB) -> None:
    """get_by_chart_hash returns matching takes ordered by started_at desc."""
    db.insert_take_simple(
        chart_hash="chartA", song_title="s1", artist="a1",
        started_at="2024-01-01T10:00:00+00:00",
        backend="yin", config_hash="c1",
        engine_version="0.1.0", input_device="mic",
        measured_latency_ms=None, trace_path="/tmp/1.npz", audio_path=None,
        performance=_make_performance(score=80.0),
        note_scores=[(0, _make_alignment(), _make_score())],
    )
    db.insert_take_simple(
        chart_hash="chartA", song_title="s2", artist="a2",
        started_at="2024-01-01T12:00:00+00:00",
        backend="yin", config_hash="c2",
        engine_version="0.1.0", input_device="mic",
        measured_latency_ms=None, trace_path="/tmp/2.npz", audio_path=None,
        performance=_make_performance(score=90.0),
        note_scores=[(0, _make_alignment(), _make_score())],
    )
    results = db.get_by_chart_hash("chartA")
    assert len(results) == 2
    # Most recent first
    assert results[0]["started_at"] > results[1]["started_at"]


def test_get_last_n(db: PerformanceDB) -> None:
    """get_last_n returns the N most recent takes."""
    for i in range(5):
        db.insert_take_simple(
            chart_hash=f"chart{i}", song_title="s", artist="a",
            started_at=f"2024-01-01T{i:02d}:00:00+00:00",
            backend="yin", config_hash=f"c{i}",
            engine_version="0.1.0", input_device="mic",
            measured_latency_ms=None, trace_path="/tmp/x.npz", audio_path=None,
            performance=_make_performance(score=70.0),
            note_scores=[(0, _make_alignment(), _make_score())],
        )
    last3 = db.get_last_n(3)
    assert len(last3) == 3


def test_get_best_by_total_score(db: PerformanceDB) -> None:
    """get_best_by_total_score returns takes ordered by score desc."""
    db.insert_take_simple(
        chart_hash="chart1", song_title="s1", artist="a1",
        started_at="2024-01-01T10:00:00+00:00",
        backend="yin", config_hash="c1",
        engine_version="0.1.0", input_device="mic",
        measured_latency_ms=None, trace_path="/tmp/1.npz", audio_path=None,
        performance=_make_performance(score=90.0),
        note_scores=[(0, _make_alignment(), _make_score())],
    )
    db.insert_take_simple(
        chart_hash="chart2", song_title="s2", artist="a2",
        started_at="2024-01-01T12:00:00+00:00",
        backend="yin", config_hash="c2",
        engine_version="0.1.0", input_device="mic",
        measured_latency_ms=None, trace_path="/tmp/2.npz", audio_path=None,
        performance=_make_performance(score=60.0),
        note_scores=[(0, _make_alignment(), _make_score())],
    )
    best = db.get_best_by_total_score(1)
    assert len(best) == 1
    assert best[0]["total_score"] == pytest.approx(90.0)


# ---------------------------------------------------------------------------
# 7. started_at is UTC ISO-8601 with timezone
# ---------------------------------------------------------------------------


def test_started_at_iso_with_timezone(db: PerformanceDB) -> None:
    """started_at contains '+' or 'Z' to indicate timezone."""
    db.insert_take_simple(
        chart_hash="chart1", song_title="song", artist="artist",
        started_at="2024-06-15T14:30:00+00:00",
        backend="yin", config_hash="cfg1",
        engine_version="0.1.0", input_device="mic",
        measured_latency_ms=None, trace_path="/tmp/trace.npz", audio_path=None,
        performance=_make_performance(score=70.0),
        note_scores=[(0, _make_alignment(), _make_score())],
    )
    takes = db.get_by_chart_hash("chart1")
    assert "+" in takes[0]["started_at"] or "Z" in takes[0]["started_at"]


# ---------------------------------------------------------------------------
# 8. measured_latency_ms is None when no calibration
# ---------------------------------------------------------------------------


def test_measured_latency_none_when_no_calibration(db: PerformanceDB) -> None:
    """measured_latency_ms should be None, not 0, when no calibration."""
    db.insert_take_simple(
        chart_hash="chart1", song_title="song", artist="artist",
        started_at="2024-01-01T00:00:00+00:00",
        backend="yin", config_hash="cfg1",
        engine_version="0.1.0", input_device="mic",
        measured_latency_ms=None, trace_path="/tmp/trace.npz", audio_path=None,
        performance=_make_performance(score=70.0),
        note_scores=[(0, _make_alignment(), _make_score())],
    )
    takes = db.get_last_n(1)
    assert takes[0]["measured_latency_ms"] is None


def test_measured_latency_stored_when_calibrated(db: PerformanceDB) -> None:
    """measured_latency_ms is stored as a float when calibration exists."""
    db.insert_take_simple(
        chart_hash="chart1", song_title="song", artist="artist",
        started_at="2024-01-01T00:00:00+00:00",
        backend="yin", config_hash="cfg1",
        engine_version="0.1.0", input_device="mic",
        measured_latency_ms=12.5, trace_path="/tmp/trace.npz", audio_path=None,
        performance=_make_performance(score=70.0),
        note_scores=[(0, _make_alignment(), _make_score())],
    )
    takes = db.get_last_n(1)
    assert takes[0]["measured_latency_ms"] == pytest.approx(12.5)


# ---------------------------------------------------------------------------
# 9. note_index preserved (not renumbered)
# ---------------------------------------------------------------------------


def test_note_index_preserved(db: PerformanceDB) -> None:
    """note_index values are stored as-is, not renumbered.

    Freestyle notes (index 0) are skipped, so the remaining notes
    should have their original indices.
    """
    db.insert_take_simple(
        chart_hash="chart1", song_title="song", artist="artist",
        started_at="2024-01-01T00:00:00+00:00",
        backend="yin", config_hash="cfg1",
        engine_version="0.1.0", input_device="mic",
        measured_latency_ms=None, trace_path="/tmp/trace.npz", audio_path=None,
        performance=_make_performance(score=70.0),
        note_scores=[
            (2, _make_alignment(), _make_score()),
            (5, _make_alignment(), _make_score()),
        ],
    )
    notes = db.get_note_scores(1)
    assert notes[0]["note_index"] == 2
    assert notes[1]["note_index"] == 5


# ---------------------------------------------------------------------------
# 10. indexes exist
# ---------------------------------------------------------------------------


def test_indexes_exist(db: PerformanceDB) -> None:
    """Verify chart_hash, started_at, total_score indexes exist."""
    indexes = [r[1] for r in db.conn.execute(
        "PRAGMA index_list(takes)"
    )]
    assert "idx_takes_chart_hash" in indexes
    assert "idx_takes_started_at" in indexes
    assert "idx_takes_total_score" in indexes


# ---------------------------------------------------------------------------
# 11. keep_audio=false → audio_path is None
# ---------------------------------------------------------------------------


def test_audio_path_none_when_not_recording(db: PerformanceDB) -> None:
    """When keep_audio is false, audio_path in DB should be None."""
    db.insert_take_simple(
        chart_hash="chart1", song_title="song", artist="artist",
        started_at="2024-01-01T00:00:00+00:00",
        backend="yin", config_hash="cfg1",
        engine_version="0.1.0", input_device="mic",
        measured_latency_ms=None, trace_path="/tmp/trace.npz",
        audio_path=None,
        performance=_make_performance(score=70.0),
        note_scores=[(0, _make_alignment(), _make_score())],
    )
    takes = db.get_last_n(1)
    assert takes[0]["audio_path"] is None


# ---------------------------------------------------------------------------
# 12. Identity + metrics + vibrato survive the round-trip verbatim.
#
# Regression: note_type was hard-coded "N", detected_vibrato was inferred
# from stability_score, and occupancy/coverage/missed were NULL/0.
# The GOLDEN note below has stability_score set but no vibrato — the old
# proxy would have marked it "vibrato present".
# ---------------------------------------------------------------------------


def test_note_type_alignment_vibrato_round_trip(db: PerformanceDB) -> None:
    """One note of each type: identity, metrics and vibrato come back
    exactly as the alignment and the score carried them."""
    normal = _make_note(start_ms=0, end_ms=500)
    golden = _make_note(start_ms=1000, end_ms=1500, golden=True)
    rap = _make_note(start_ms=2000, end_ms=2500, pitched=False)

    al_normal = _make_alignment(
        normal, occupancy=0.9, coverage=1.0, missed=False,
        n_valid_in_span=45, n_voiced_in_window=50,
        expected_frame_count=50,
    )
    al_golden = _make_alignment(
        golden, occupancy=1.0, coverage=1.0, missed=False,
        n_valid_in_span=50, n_voiced_in_window=50,
        expected_frame_count=50,
    )
    al_rap = _make_alignment(
        rap, occupancy=0.0, coverage=0.04, missed=True,
        n_valid_in_span=0, n_voiced_in_window=2,
        expected_frame_count=50,
    )

    ns_vib = _make_score(
        vibrato_detected=True, vibrato_rate_hz=6.0, vibrato_extent_cents=60.0,
    )
    ns_flat = _make_score()  # stability set, vibrato absent
    ns_rap = _make_score(
        pitch_score=None, stability_score=None,
        signed_error_cents=None, median_err_cents=None,
    )

    db.insert_take_simple(
        chart_hash="chart1", song_title="song", artist="artist",
        started_at="2024-01-01T00:00:00+00:00",
        backend="yin", config_hash="cfg1",
        engine_version="0.1.0", input_device="mic",
        measured_latency_ms=None, trace_path="/tmp/trace.npz",
        audio_path=None,
        performance=_make_performance(score=70.0),
        note_scores=[
            (0, al_normal, ns_vib),
            (1, al_golden, ns_flat),
            (2, al_rap, ns_rap),
        ],
    )
    rows = db.get_note_scores(1)
    assert len(rows) == 3

    # Note identity is preserved per type, not hard-coded.
    assert rows[0]["note_type"] == NoteType.NORMAL.value
    assert rows[1]["note_type"] == NoteType.GOLDEN.value
    assert rows[2]["note_type"] == NoteType.RAP.value

    # Alignment metrics match the alignment, not NULL/0.
    assert rows[0]["occupancy"] == pytest.approx(0.9)
    assert rows[0]["coverage"] == pytest.approx(1.0)
    assert rows[0]["missed"] == 0
    assert rows[0]["n_valid_frames"] == 45
    assert rows[0]["n_voiced_frames"] == 50
    assert rows[2]["occupancy"] == pytest.approx(0.0)
    assert rows[2]["coverage"] == pytest.approx(0.04)
    assert rows[2]["missed"] == 1
    assert rows[2]["n_valid_frames"] == 0
    assert rows[2]["n_voiced_frames"] == 2

    # Vibrato outcome comes from the score, not from stability.
    assert rows[0]["detected_vibrato"] == 1
    assert rows[0]["vibrato_rate_hz"] == pytest.approx(6.0)
    assert rows[0]["vibrato_extent_cents"] == pytest.approx(60.0)
    assert rows[1]["detected_vibrato"] == 0
    assert rows[1]["vibrato_rate_hz"] is None
    assert rows[1]["vibrato_extent_cents"] is None
    assert rows[2]["detected_vibrato"] == 0
    assert rows[2]["vibrato_rate_hz"] is None
