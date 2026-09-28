"""Difficulty levels (2026-09-27): Любитель / Хорошо пою / Профессионал.

Professional = the base config, unchanged (every older test pins it).
These tests pin what the softer levels promise the user: a note held
60-70 cents off is punished for pitch, not scored like silence; time and
length keep their credit; the levels are ordered amateur >= good >= pro.
"""

from __future__ import annotations

import sqlite3

import pytest

from singer.config.store import ConfigStore
from singer.engine import PerformanceEngine
from singer.library import catalog
from singer.scoring import levels
from singer.scoring.critique import build_critique
from singer.scoring.note_score import pitch_curve_score
from singer.storage.db import PerformanceDB
from tests.fixtures.singer import SyntheticSinger

NOTES = [(500 + 700 * i, 600, 60 + (i % 3) * 2) for i in range(6)]


def _engine(tmp_path, level):
    store = ConfigStore()
    store.default = {**store.default, "storage": {
        "db_path": str(tmp_path / "takes.db"), "trace_dir": str(tmp_path / "tr"),
        "keep_audio": False}}
    store.hash = ConfigStore.hash_of(store.default)
    return PerformanceEngine(store, level=level)


def _take(tmp_path, cents, level, stem):
    singer = SyntheticSinger.with_notes(NOTES).perfect().offset_pitch(cents)
    chart, wav = singer.render(tmp_path, stem=stem)
    return chart, _engine(tmp_path, level).run_offline(chart, wav)


def test_pro_is_the_base_config_untouched():
    store = ConfigStore()
    eng = PerformanceEngine(store)
    assert eng.level == "pro" and eng._config is store.default
    assert eng._config_hash == store.hash
    pro = PerformanceEngine(store, level="pro")
    assert pro._config is store.default and pro._config_hash == store.hash
    am = PerformanceEngine(store, level="amateur")
    assert am._config_hash != store.hash
    assert am._config["alignment"]["pitch_tolerance_cents"] == 150.0
    assert store.default["alignment"]["pitch_tolerance_cents"] == 50.0   # not mutated
    assert "pitch_curve" not in store.default["scoring"]


def test_level_config_values_as_approved():
    cfg = ConfigStore().default
    am, good = levels.apply(cfg, "amateur"), levels.apply(cfg, "good")
    assert am["alignment"]["pitch_tolerance_cents"] == 150.0
    assert good["alignment"]["pitch_tolerance_cents"] == 100.0
    assert (am["window"]["tol_pre_ms"], good["window"]["tol_pre_ms"]) == (250.0, 200.0)
    assert (am["scoring"]["duration_tolerance"], good["scoring"]["duration_tolerance"]) == (0.35, 0.25)
    assert (am["scoring"]["stability_s50_cents"], good["scoring"]["stability_s50_cents"]) == (60.0, 45.0)
    # untouched keys survive the overlay
    assert am["scoring"]["weights"] == cfg["scoring"]["weights"]
    assert am["alignment"]["missed_note_coverage"] == cfg["alignment"]["missed_note_coverage"]
    table = {10: 95, 25: 85, 50: 67, 75: 38, 100: 13, 150: 0}
    for c, v in table.items():
        assert pitch_curve_score(c, am["scoring"]["pitch_curve"]) == pytest.approx(v)
    assert pitch_curve_score(100, good["scoring"]["pitch_curve"]) == 0.0
    assert pitch_curve_score(300, am["scoring"]["pitch_curve"]) == 0.0
    assert levels.normalize(None, cfg) == "amateur"          # default for a new user
    assert levels.normalize("bogus", cfg) == "amateur"
    assert [levels.title(l, cfg) for l in levels.LEVELS] == ["Любитель", "Хорошо пою", "Профессионал"]
    assert levels.critique_params(cfg, "amateur")["bias_cents"] == 35.0
    assert levels.critique_params(cfg, None)["bias_cents"] == 15.0


def test_curves_are_ordered_and_have_no_cliff():
    cfg = ConfigStore().default
    am = levels.apply(cfg, "amateur")["scoring"]["pitch_curve"]
    good = levels.apply(cfg, "good")["scoring"]["pitch_curve"]
    prev_a = prev_g = 101.0
    for c in range(0, 200):
        a, g = pitch_curve_score(c, am), pitch_curve_score(c, good)
        pro = 100.0 / (1.0 + (c / 40.0) ** 2) if c <= 50 else 0.0
        assert a >= g >= pro - 0.5, c          # amateur >= good >= pro (Lorentzian is flat at 0)
        assert a <= prev_a and g <= prev_g     # monotone
        assert prev_a - a < 2.5 and prev_g - g < 3.5   # no cliff (per cent)
        prev_a, prev_g = a, g
    with pytest.raises(ValueError):
        pitch_curve_score(10, [[5, 100], [50, 0]])


def test_seventy_cents_off_amateur_punishes_pitch_not_time(tmp_path):
    """User 2026-09-27: 70 cents off is not silence for an amateur."""
    chart, pro = _take(tmp_path, -70.0, None, "pro")
    _chart, good = _take(tmp_path, -70.0, "good", "good")
    _chart, am = _take(tmp_path, -70.0, "amateur", "am")
    assert pro.score.score == pytest.approx(0.0, abs=1.0)        # the strict rule, unchanged
    dims = am.score.dimension_means
    assert 30.0 <= dims["pitch"] <= 55.0                          # curve: 50c 67, 75c 38
    assert dims["rhythm"] > 85.0 and dims["duration"] > 85.0
    assert 65.0 <= am.score.score <= 85.0
    assert pro.score.score < good.score.score < am.score.score
    crit = build_critique(chart, am.score, am.note_rows,
                          **levels.critique_params(ConfigStore().default, "amateur"),
                          tolerance_cents=150.0)
    assert [i.kind for i in crit.issues] == ["flat"]
    assert "70 центов ниже" in crit.issues[0].detail


def test_accurate_singing_scores_alike_on_every_level(tmp_path):
    scores = [_take(tmp_path, 5.0, lv, f"acc_{lv}")[1].score.score for lv in ("amateur", "good", "pro")]
    assert min(scores) > 90.0 and max(scores) - min(scores) < 3.0


def test_far_off_is_far_on_amateur_too(tmp_path):
    chart, am = _take(tmp_path, -200.0, "amateur", "far")
    crit = build_critique(chart, am.score, am.note_rows, tolerance_cents=150.0)
    assert am.score.score == pytest.approx(0.0, abs=1.0)
    assert [i.kind for i in crit.issues] == ["far"]
    assert "полтора полутона" in crit.issues[0].detail and "200 центов" in crit.issues[0].detail


def test_take_stores_its_level_and_records_are_per_level(tmp_path):
    _take(tmp_path, 5.0, "amateur", "a")
    _take(tmp_path, -30.0, None, "p")
    db = tmp_path / "takes.db"
    with sqlite3.connect(db) as con:
        rows = con.execute("SELECT level, total_score FROM takes ORDER BY id").fetchall()
    assert [r[0] for r in rows] == ["amateur", "pro"]
    by = {lv: catalog.best_scores(db, lv) for lv in ("amateur", "good", "pro")}
    assert len(by["amateur"]) == 1 and by["good"] == {} and len(by["pro"]) == 1
    (a_best, a_n), = by["amateur"].values()
    (p_best, p_n), = by["pro"].values()
    assert a_n == p_n == 1 and a_best == pytest.approx(rows[0][1]) and p_best == pytest.approx(rows[1][1])
    assert list(catalog.best_scores(db).values())[0][1] == 2      # None: all takes


def test_old_database_gets_the_level_column_as_pro(tmp_path):
    db = tmp_path / "old.db"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE takes (id INTEGER PRIMARY KEY AUTOINCREMENT, chart_hash TEXT NOT NULL,"
                    " song_title TEXT NOT NULL DEFAULT '', artist TEXT NOT NULL DEFAULT '',"
                    " started_at TEXT NOT NULL, backend TEXT NOT NULL DEFAULT '',"
                    " config_hash TEXT NOT NULL DEFAULT '', engine_version TEXT NOT NULL DEFAULT '',"
                    " input_device TEXT NOT NULL DEFAULT '', measured_latency_ms REAL,"
                    " phrase_scores TEXT, total_score REAL, mean_signed_error_cents REAL,"
                    " n_notes_total INTEGER, n_notes_scored INTEGER, trace_path TEXT, audio_path TEXT)")
        con.execute("INSERT INTO takes (chart_hash, song_title, artist, started_at, total_score)"
                    " VALUES ('h', 'Song', 'Band', 'now', 61.0)")
    # read-only before migration: old takes are "pro"
    assert catalog.best_scores(db, "pro") == {("band", "song"): (61.0, 1)}
    assert catalog.best_scores(db, "amateur") == {}
    PerformanceDB(db).close()                                     # migrates
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT level FROM takes").fetchall() == [("pro",)]


def test_take_history_per_song_and_level(tmp_path):
    db = tmp_path / "h.db"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE takes (id INTEGER PRIMARY KEY, artist TEXT, song_title TEXT,"
                    " started_at TEXT, total_score REAL, level TEXT)")
        rows = [("Band", "Song", "2026-09-01", 40.0, "amateur"),
                ("Band", "Song (плюс)", "2026-09-03", 55.5, "amateur"),
                ("Band", "Song", "2026-09-02", 70.0, "pro"),
                ("Band", "Other", "2026-09-04", 90.0, "amateur"),
                ("Band", "Song", "2026-09-05", None, "amateur")]
        con.executemany("INSERT INTO takes (artist, song_title, started_at, total_score, level)"
                        " VALUES (?, ?, ?, ?, ?)", rows)
    assert catalog.take_history(db, "Band", "Song (плюс)", "amateur") == [
        ("2026-09-01", 40.0), ("2026-09-03", 55.5)]
    assert catalog.take_history(db, "band", "song", "pro") == [("2026-09-02", 70.0)]
    assert len(catalog.take_history(db, "Band", "Song")) == 3
    assert catalog.take_history(db, "Band", "Song", "amateur", limit=1) == [("2026-09-03", 55.5)]
    assert catalog.take_history(tmp_path / "none.db", "Band", "Song") == []
