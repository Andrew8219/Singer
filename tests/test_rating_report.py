"""Self rating vs the app's score (2026-09-28): storage, report, results page stars."""

from __future__ import annotations

import os
import sqlite3

import pytest

from singer import rating_report as rr
from singer.storage.db import PerformanceDB


def _take(db, score, level="amateur"):
    cur = db.conn.execute("INSERT INTO takes (chart_hash, started_at, total_score, level) "
                          "VALUES ('h', '2026-09-28T00:00:00', ?, ?)", (score, level))
    db.conn.commit()
    return cur.lastrowid


def test_self_rating_is_stored_cleared_and_checked(tmp_path):
    with PerformanceDB(tmp_path / "t.db") as db:
        a, b = _take(db, 80.0), _take(db, 50.0)
        db.set_self_rating(a, 4)
        assert [(r["id"], r["self_rating"]) for r in db.rated_takes()] == [(a, 4)]
        db.set_self_rating(b, 2)
        db.set_self_rating(a, None)
        assert [r["id"] for r in db.rated_takes()] == [b]
        with pytest.raises(ValueError):
            db.set_self_rating(b, 6)


def test_old_database_gets_the_column(tmp_path):
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    # the takes table as it was before 2026-09-27 (no level, no self_rating)
    con.execute("CREATE TABLE takes (id INTEGER PRIMARY KEY, chart_hash TEXT NOT NULL, "
                "song_title TEXT NOT NULL DEFAULT '', artist TEXT NOT NULL DEFAULT '', "
                "started_at TEXT NOT NULL, total_score REAL)")
    con.execute("INSERT INTO takes (chart_hash, started_at, total_score) VALUES ('h', 't', 70)")
    con.commit()
    con.close()
    with PerformanceDB(path) as db:
        db.set_self_rating(1, 3)
        assert db.rated_takes()[0]["self_rating"] == 3


def test_spearman_and_bands():
    assert rr.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert rr.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert rr.spearman([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(0.9486833, abs=1e-6)
    assert rr.spearman([1, 1, 1], [1, 2, 3]) is None
    assert rr.spearman([1, 2], [1, 2]) is None
    assert [rr.band_of(s) for s in (10, 45, 70, 80, 95, 100)] == [1, 2, 3, 4, 5, 5]


def _rows(pairs):
    return [{"id": i, "total_score": s, "self_rating": st, "level": "amateur"}
            for i, (s, st) in enumerate(pairs, start=1)]


def test_report_needs_enough_takes():
    rep = rr.build_report(_rows([(80, 4), (50, 2)]))
    assert rep.n == 2 and "хотя бы" in rep.verdict


def test_report_agreement_and_a_harsh_outlier():
    # (78, 3): one band apart — close enough, not a disagreement
    good = [(35, 1), (50, 2), (65, 3), (82, 4), (95, 5), (38, 1), (55, 2), (70, 3), (78, 3)]
    rep = rr.build_report(_rows(good))
    assert rep.rho > 0.9 and not rep.disagreements and "хорошо совпадает" in rep.verdict
    assert rep.mean_by_stars[1] == (36.5, 2)
    harsh = good + [(45, 5)]                     # you felt great, the app said 45
    rep = rr.build_report(_rows(harsh))
    assert rep.disagreements[0]["id"] == 10 and rep.disagreements[0]["gap"] == -3
    assert "строже" in rep.verdict
    kind = good + [(96, 1)]                      # you hated it, the app said 96
    assert "мягче" in rr.build_report(_rows(kind)).verdict


def test_report_poor_agreement():
    rows = _rows([(90, 1), (20, 5), (60, 3), (85, 2), (30, 4), (70, 1), (40, 5), (55, 3)])
    assert "почти не совпадает" in rr.build_report(rows).verdict


def test_results_page_stars_emit_and_reset():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from singer.scoring.critique import Critique
    from singer.ui.results_page import ResultsPage

    _app = QApplication.instance() or QApplication([])
    page = ResultsPage()
    got = []
    page.rated.connect(got.append)
    page._stars[3].click()
    assert got == [4] and page.self_rating == 4
    assert [b.text() for b in page._stars] == ["★", "★", "★", "★", "☆"]
    page.show_take(title="t", subtitle="s", total=70.0, dims={}, critique=Critique(grade="g", headline="h"))
    assert page.self_rating is None and page._stars[0].text() == "☆"


def test_window_saves_the_stars_for_the_take_shown(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from singer.ui.window import results_flow

    path = tmp_path / "w.db"
    with PerformanceDB(path) as db:
        tid = _take(db, 64.0)
    monkeypatch.setattr(results_flow, "_take_db_path", lambda: path)
    me = SimpleNamespace(_last_take=SimpleNamespace(db_id=tid))
    results_flow.ResultsMixin._rate_last_take(me, 5)
    with PerformanceDB(path) as db:
        assert db.rated_takes()[0]["self_rating"] == 5
