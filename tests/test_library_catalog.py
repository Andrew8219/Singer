"""singer.library.catalog — the home screen's song list."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from singer.library import catalog


def _chart(path: Path, artist: str, title: str, mp3: str, encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (f"#ARTIST:{artist}\n#TITLE:{title}\n#MP3:{mp3}\n#BPM:300\n#GAP:0\n"
            ": 0 4 0 ла\nE\n")
    path.write_bytes(text.encode(encoding))


def _library(tmp_path: Path) -> Path:
    songs = tmp_path / "Songs"
    # importer layout: minus chart points at "[Karaoke]" audio, plus chart "(плюс)"
    a = songs / "Егор Натс - Мой друг"
    _chart(a / "Егор Натс - Мой друг.txt", "Егор Натс", "Мой друг", "x [Karaoke].mp3")
    _chart(a / "Егор Натс - Мой друг (плюс).txt", "Егор Натс", "Мой друг (плюс)",
           "x (плюс, с вокалом).mp3")
    (a / "cover.jpg").write_bytes(b"\xff\xd8")
    # bundled pack layout, nested, cp1251
    b = songs / "d11ef1bd" / "ULTRASTAR Караоке - Сборник" / "Кино - Группа крови"
    _chart(b / "Группа крови текст минус.txt", "Кино", "Группа крови", "gk минус.mp3", "cp1251")
    _chart(b / "Группа крови текст.txt", "Кино", "Группа крови", "gk.mp3", "cp1251")
    # only one chart, kind unknown
    c = songs / "Martin - Временно"
    _chart(c / "Martin - Временно.txt", "Martin", "Временно", "vremenno.mp3")
    # never songs
    (songs / "lyrics").mkdir()
    (songs / "lyrics" / "Егор Натс - Мой друг.txt").write_text("Мой друг\n", encoding="utf-8")
    _chart(songs / ".import_cache" / "k" / "out.txt", "Z", "Z", "z.mp3")
    _chart(songs / "_trash" / "old.txt", "Z", "Z", "z.mp3")
    (songs / "empty").mkdir()
    # plus only: the card title must drop "(плюс)"; "ё" for the search test
    d = songs / "Егор Натс - Зелёные глаза"
    _chart(d / "Егор Натс - Зелёные глаза (плюс).txt", "Егор Натс", "Зелёные глаза (плюс)", "z.mp3")
    return songs


def _db(tmp_path: Path, rows) -> Path:
    p = tmp_path / "takes.db"
    con = sqlite3.connect(p)
    con.execute("CREATE TABLE takes (id INTEGER PRIMARY KEY, chart_hash TEXT, song_title TEXT,"
                " artist TEXT, total_score REAL)")
    con.executemany("INSERT INTO takes (chart_hash, song_title, artist, total_score) "
                    "VALUES ('h', ?, ?, ?)", rows)
    con.commit()
    con.close()
    return p


def test_scan_finds_songs_in_both_layouts_and_skips_service_folders(tmp_path):
    songs = _library(tmp_path)
    entries = catalog.scan_library(songs)
    assert [e.display for e in entries] == [
        "Martin — Временно", "Егор Натс — Зелёные глаза", "Егор Натс — Мой друг",
        "Кино — Группа крови"]
    zg = entries[1]
    assert zg.plus is not None and zg.minus is None and zg.default_chart == zg.plus
    moy = entries[2]
    assert moy.minus.name == "Егор Натс - Мой друг.txt"
    assert moy.plus.name == "Егор Натс - Мой друг (плюс).txt"
    assert moy.title == "Мой друг"                    # "(плюс)" not in the card title
    assert moy.cover.name == "cover.jpg"
    assert moy.has_lyrics and moy.lyrics.parent.name == "lyrics"
    kino = entries[3]
    assert kino.minus.name.endswith("текст минус.txt") and kino.plus.name == "Группа крови текст.txt"
    assert kino.default_chart == kino.minus
    martin = entries[0]
    assert martin.minus is None and martin.plus is None and martin.default_chart.name == "Martin - Временно.txt"
    assert not martin.has_lyrics


def test_best_scores_merge_minus_and_plus_takes(tmp_path):
    songs = _library(tmp_path)
    db = _db(tmp_path, [("Мой друг", "Егор Натс", 71.5), ("Мой друг (плюс)", "Егор Натс", 88.0),
                        ("Мой друг", "Егор Натс", None), ("Другая", "Кто-то", 50.0)])
    entries = {e.title: e for e in catalog.scan_library(songs, db_path=db)}
    assert entries["Мой друг"].best_score == 88.0 and entries["Мой друг"].takes == 3
    assert entries["Временно"].best_score is None and entries["Временно"].takes == 0


def test_broken_or_missing_database_still_lists_songs(tmp_path):
    songs = _library(tmp_path)
    bad = tmp_path / "bad.db"
    bad.write_bytes(b"not a database")
    assert len(catalog.scan_library(songs, db_path=bad)) == 4
    assert len(catalog.scan_library(songs, db_path=tmp_path / "none.db")) == 4
    assert catalog.scan_library(tmp_path / "no_such_dir") == []


def test_filter_is_case_and_yo_insensitive_and_matches_all_words(tmp_path):
    entries = catalog.scan_library(_library(tmp_path))
    assert [e.title for e in catalog.filter_entries(entries, "мой ДРУГ")] == ["Мой друг"]
    assert [e.title for e in catalog.filter_entries(entries, "натс друг")] == ["Мой друг"]
    assert [e.title for e in catalog.filter_entries(entries, "кровИ")] == ["Группа крови"]
    assert [e.title for e in catalog.filter_entries(entries, "зеленые")] == ["Зелёные глаза"]
    assert [e.title for e in catalog.filter_entries(entries, "ЗЕЛЁНЫЕ")] == ["Зелёные глаза"]
    assert len(catalog.filter_entries(entries, "  ")) == 4
    assert catalog.filter_entries(entries, "друг кино") == []


def test_headers_stop_at_notes_and_handle_crlf(tmp_path):
    p = tmp_path / "x.txt"
    p.write_bytes("#TITLE:А\r\n#ARTIST:Б\r\n#TITLE:второй\r\n: 0 1 0 ла\r\nE\r\n".encode("utf-8-sig"))
    assert catalog.read_headers(p) == {"TITLE": "А", "ARTIST": "Б"}   # first value wins
