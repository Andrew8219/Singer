"""SQLite persistence for performance takes and note scores (Req 20).

Stores one take per row in ``takes``, with per-note detail in ``note_scores``.
All score columns are NULLABLE: ``None`` is written as SQL NULL, never as 0,
to preserve the distinction between "not measured" and "measured as bad".
"""

from __future__ import annotations

import datetime as _dt
import sqlite3 as _sqlite3
from pathlib import Path
from typing import Any

from singer.chart.model import Note
from singer.scoring.aggregate import PerformanceScore, PhraseScore
from singer.scoring.align import NoteAlignment
from singer.scoring.note_score import NoteScore


_SCHEMA = """
CREATE TABLE IF NOT EXISTS takes (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    chart_hash          TEXT NOT NULL,
    song_title          TEXT NOT NULL DEFAULT '',
    artist              TEXT NOT NULL DEFAULT '',
    started_at          TEXT NOT NULL,
    backend             TEXT NOT NULL DEFAULT '',
    config_hash         TEXT NOT NULL DEFAULT '',
    engine_version      TEXT NOT NULL DEFAULT '',
    input_device        TEXT NOT NULL DEFAULT '',
    measured_latency_ms REAL,
    phrase_scores       TEXT,
    total_score         REAL,
    mean_signed_error_cents REAL,
    n_notes_total       INTEGER,
    n_notes_scored      INTEGER,
    trace_path          TEXT,
    audio_path          TEXT,
    level               TEXT NOT NULL DEFAULT 'pro',
    self_rating         INTEGER
);

CREATE TABLE IF NOT EXISTS note_scores (
    take_id             INTEGER NOT NULL,
    note_index          INTEGER NOT NULL,
    note_type           TEXT NOT NULL DEFAULT '',
    pitch_score         REAL,
    rhythm_score        REAL,
    duration_score      REAL,
    stability_score     REAL,
    signed_error_cents  REAL,
    median_err_cents    REAL,
    actual_duration_ms  REAL,
    onset_error_ms      REAL,
    final_score         REAL,
    detected_vibrato    INTEGER NOT NULL DEFAULT 0,
    vibrato_rate_hz     REAL,
    vibrato_extent_cents REAL,
    n_valid_frames      INTEGER,
    n_voiced_frames     INTEGER,
    occupancy           REAL,
    coverage            REAL,
    missed              INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (take_id) REFERENCES takes(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_takes_chart_hash ON takes(chart_hash);
CREATE INDEX IF NOT EXISTS idx_takes_started_at ON takes(started_at);
CREATE INDEX IF NOT EXISTS idx_takes_total_score ON takes(total_score);
"""


def _now_iso() -> str:
    """Current UTC time in ISO-8601 with explicit timezone."""
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


class PerformanceDB:
    """SQLite-backed store for performance takes.

    Parameters
    ----------
    db_path : path-like or str
        Path to the ``.db`` file.  Created if it does not exist.
    """

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = _sqlite3.connect(str(self._db_path))
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(_SCHEMA)
        # 2026-09-27: difficulty levels.  Databases made before them get the
        # column; their takes were scored by the original strict rules, so
        # they are Professional takes.
        cols = {row[1] for row in self._conn.execute("PRAGMA table_info(takes)")}
        if "level" not in cols:
            self._conn.execute(
                "ALTER TABLE takes ADD COLUMN level TEXT NOT NULL DEFAULT 'pro'")
        # 2026-09-28: the singer's own 1-5 stars for a take (results page),
        # to check the app's score against a human one.  NULL = not rated.
        if "self_rating" not in cols:
            self._conn.execute("ALTER TABLE takes ADD COLUMN self_rating INTEGER")
        self._conn.commit()

    def __enter__(self) -> PerformanceDB:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def conn(self) -> _sqlite3.Connection:
        return self._conn

    def _insert_note_row(
        self,
        cur: _sqlite3.Cursor,
        take_id: int,
        note_index: int,
        alignment: NoteAlignment,
        ns: NoteScore,
    ) -> None:
        """Insert one note_scores row from the real alignment + score.

        Every column is copied verbatim from its source — nothing is
        derived from anything else:

        * note identity (``note_type``) and the alignment metrics
          (``n_valid_frames``, ``n_voiced_frames``, ``occupancy``,
          ``coverage``, ``missed``) come from ``NoteAlignment``;
        * the dimensions and the vibrato outcome (``detected_vibrato``,
          ``vibrato_rate_hz``, ``vibrato_extent_cents``) come from
          ``NoteScore`` (Req 16.6 fields).

        ``None`` is stored as SQL NULL, never as 0.
        """
        cur.execute(
            "INSERT INTO note_scores ("
            "take_id, note_index, note_type, "
            "pitch_score, rhythm_score, duration_score, stability_score, "
            "signed_error_cents, median_err_cents, actual_duration_ms, "
            "onset_error_ms, final_score, "
            "detected_vibrato, vibrato_rate_hz, vibrato_extent_cents, "
            "n_valid_frames, n_voiced_frames, occupancy, coverage, missed"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                take_id, note_index, alignment.note.type.value,
                ns.pitch_score, ns.rhythm_score, ns.duration_score,
                ns.stability_score, ns.signed_error_cents,
                ns.median_err_cents, ns.actual_duration_ms,
                ns.onset_error_ms, ns.final_score,
                1 if ns.vibrato_detected else 0,
                ns.vibrato_rate_hz, ns.vibrato_extent_cents,
                alignment.n_valid_in_span, alignment.n_voiced_in_window,
                alignment.occupancy, alignment.coverage,
                1 if alignment.missed else 0,
            ),
        )

    def insert_take(
        self,
        *,
        chart_hash: str,
        song_title: str,
        artist: str,
        started_at: str,
        backend: str,
        config_hash: str,
        engine_version: str,
        input_device: str,
        measured_latency_ms: float | None,
        trace_path: str | None,
        audio_path: str | None,
        performance: PerformanceScore,
        note_scores: list[tuple[int, NoteAlignment, NoteScore]],
        level: str = "pro",
    ) -> int:
        """Insert one take with all note scores in a single transaction.

        ``note_scores`` pairs each stored index with the note's alignment
        (identity + metrics) and its score (dimensions + vibrato outcome).

        Raises on any failure — the entire take is atomic.
        Returns the inserted take ``id``.
        """
        cur = self._conn.cursor()
        try:
            cur.execute("BEGIN")
            cur.execute(
                "INSERT INTO takes ("
                "chart_hash, song_title, artist, started_at, backend, "
                "config_hash, engine_version, input_device, "
                "measured_latency_ms, phrase_scores, total_score, "
                "mean_signed_error_cents, n_notes_total, n_notes_scored, "
                "trace_path, audio_path, level"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    chart_hash, song_title, artist, started_at, backend,
                    config_hash, engine_version, input_device,
                    measured_latency_ms,
                    None,
                    performance.score, performance.mean_signed_error,
                    performance.n_notes_total, performance.n_notes_scored,
                    trace_path, audio_path, str(level),
                ),
            )
            take_id = cur.lastrowid
            for note_index, alignment, ns in note_scores:
                self._insert_note_row(cur, take_id, note_index, alignment, ns)
            self._conn.commit()
            return take_id
        except Exception:
            self._conn.rollback()
            raise

    def insert_take_simple(
        self,
        *,
        chart_hash: str,
        song_title: str,
        artist: str,
        started_at: str,
        backend: str,
        config_hash: str,
        engine_version: str,
        input_device: str,
        measured_latency_ms: float | None,
        trace_path: str | None,
        audio_path: str | None,
        performance: PerformanceScore,
        note_scores: list[tuple[int, NoteAlignment, NoteScore]],
        level: str = "pro",
    ) -> int:
        """Insert a flat list of (note_index, alignment, NoteScore) triples.

        Simpler API for callers that don't have phrase structure.
        Inserts one take with all note scores in a single transaction.
        """
        cur = self._conn.cursor()
        try:
            cur.execute("BEGIN")
            cur.execute(
                "INSERT INTO takes ("
                "chart_hash, song_title, artist, started_at, backend, "
                "config_hash, engine_version, input_device, "
                "measured_latency_ms, phrase_scores, total_score, "
                "mean_signed_error_cents, n_notes_total, n_notes_scored, "
                "trace_path, audio_path, level"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    chart_hash, song_title, artist, started_at, backend,
                    config_hash, engine_version, input_device,
                    measured_latency_ms,
                    None,
                    performance.score, performance.mean_signed_error,
                    performance.n_notes_total, performance.n_notes_scored,
                    trace_path, audio_path, str(level),
                ),
            )
            take_id = cur.lastrowid
            for note_index, alignment, ns in note_scores:
                self._insert_note_row(cur, take_id, note_index, alignment, ns)
            self._conn.commit()
            return take_id
        except Exception:
            self._conn.rollback()
            raise

    def get_by_chart_hash(self, chart_hash: str) -> list[dict[str, Any]]:
        """Return all takes matching chart_hash, ordered by started_at desc."""
        rows = self._conn.execute(
            "SELECT * FROM takes WHERE chart_hash = ? ORDER BY started_at DESC",
            (chart_hash,),
        ).fetchall()
        cols = [d[1] for d in self._conn.execute("PRAGMA table_info(takes)")]
        return [dict(zip(cols, row)) for row in rows]

    def get_last_n(self, n: int) -> list[dict[str, Any]]:
        """Return the last N takes by started_at descending."""
        rows = self._conn.execute(
            "SELECT * FROM takes ORDER BY started_at DESC LIMIT ?", (n,)
        ).fetchall()
        cols = [d[1] for d in self._conn.execute("PRAGMA table_info(takes)")]
        return [dict(zip(cols, row)) for row in rows]

    def get_best_by_total_score(self, n: int) -> list[dict[str, Any]]:
        """Return the top N takes by total_score descending."""
        rows = self._conn.execute(
            "SELECT * FROM takes WHERE total_score IS NOT NULL ORDER BY total_score DESC LIMIT ?",
            (n,),
        ).fetchall()
        cols = [d[1] for d in self._conn.execute("PRAGMA table_info(takes)")]
        return [dict(zip(cols, row)) for row in rows]

    def get_note_scores(self, take_id: int) -> list[dict[str, Any]]:
        """Return all note_scores for a given take."""
        rows = self._conn.execute(
            "SELECT * FROM note_scores WHERE take_id = ?", (take_id,)
        ).fetchall()
        cols = [d[1] for d in self._conn.execute("PRAGMA table_info(note_scores)")]
        return [dict(zip(cols, row)) for row in rows]

    def set_self_rating(self, take_id: int, stars: int | None) -> None:
        """The singer's own rating of a take: 1..5 stars, None clears it."""
        if stars is not None and not 1 <= int(stars) <= 5:
            raise ValueError(f"self rating must be 1..5, got {stars!r}")
        self._conn.execute("UPDATE takes SET self_rating = ? WHERE id = ?",
                           (None if stars is None else int(stars), int(take_id)))
        self._conn.commit()

    def rated_takes(self) -> list[dict[str, Any]]:
        """Takes with a self rating and a score, oldest first."""
        rows = self._conn.execute(
            "SELECT id, total_score, self_rating, level, song_title, artist, started_at "
            "FROM takes WHERE self_rating IS NOT NULL AND total_score IS NOT NULL "
            "ORDER BY id").fetchall()
        keys = ("id", "total_score", "self_rating", "level", "song_title", "artist", "started_at")
        return [dict(zip(keys, r)) for r in rows]

    def delete_take(self, take_id: int) -> None:
        """Delete a take and its notes (CASCADE via FK)."""
        self._conn.execute("DELETE FROM takes WHERE id = ?", (take_id,))
        self._conn.commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None  # type: ignore[assignment]
