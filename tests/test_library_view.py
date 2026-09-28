"""The new home screen's data (2026-09-28): favourites/playlists, sorting,
artists, recent, song lengths."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from singer.library import catalog
from singer.library.catalog import SongEntry
from singer.library.prefs import LibraryPrefs, song_key


def _e(title, artist="", best=None, played=None):
    e = SongEntry(folder=Path("/x") / title, artist=artist, title=title)
    e.best_score, e.last_played = best, played
    return e


def test_prefs_round_trip(tmp_path):
    p = LibraryPrefs(tmp_path / "lib.json")
    assert p.toggle_favorite("A - B") is True
    n = p.create_playlist("  Вечер  ")
    assert n == "Вечер" and p.create_playlist("Вечер") == "Вечер 2"
    p.add_to_playlist("Вечер", "A - B")
    p.add_to_playlist("Вечер", "A - B")
    q = LibraryPrefs(tmp_path / "lib.json")
    assert q.is_favorite("A - B") and q.playlists["Вечер"] == ["A - B"]
    assert q.toggle_favorite("A - B") is False
    q.remove_from_playlist("Вечер", "A - B")
    q.delete_playlist("Вечер 2")
    r = LibraryPrefs(tmp_path / "lib.json")
    assert r.favorites == set() and r.playlists == {"Вечер": []}
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    assert LibraryPrefs(tmp_path / "bad.json").favorites == set()
    assert song_key(tmp_path / "Songs" / "A - B", tmp_path / "Songs") == "A - B"


def test_sorting_and_artists():
    es = [_e("ёлка", "Б", 50, "2026-09-02"), _e("Арбуз", "а", None, None),
          _e("Дом", "Б", 90, "2026-09-05"), _e("Вода", "", 70, None)]
    t = lambda xs: [e.title for e in xs]  # noqa: E731
    assert t(catalog.sort_entries(es, "title")) == ["Арбуз", "Вода", "Дом", "ёлка"]
    assert t(catalog.sort_entries(es, "artist")) == ["Вода", "Арбуз", "Дом", "ёлка"]
    assert t(catalog.sort_entries(es, "best")) == ["Дом", "Вода", "ёлка", "Арбуз"]
    assert t(catalog.sort_entries(es, "recent")) == ["Дом", "ёлка", "Арбуз", "Вода"]
    assert catalog.artists(es) == [("", 1), ("а", 1), ("Б", 2)]


def test_last_played(tmp_path):
    db = tmp_path / "t.db"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE takes (artist TEXT, song_title TEXT, started_at TEXT)")
        con.executemany("INSERT INTO takes VALUES (?, ?, ?)", [
            ("A", "S", "2026-09-01"), ("A", "S (плюс)", "2026-09-03"), ("B", "T", "2026-08-01")])
    assert catalog.last_played(db) == {("a", "s"): "2026-09-03", ("b", "t"): "2026-08-01"}
    assert catalog.last_played(tmp_path / "none.db") == {}


def test_duration_cache(tmp_path):
    import soundfile as sf

    wav = tmp_path / "a.wav"
    sf.write(str(wav), np.zeros(16000 * 3, np.float32), 16000)
    c = catalog.DurationCache(tmp_path / "d.json")
    assert c.measure(wav) == 3.0
    c.save()
    c2 = catalog.DurationCache(tmp_path / "d.json")
    assert c2.get(wav) == 3.0
    assert c2.measure(tmp_path / "missing.wav") is None
    assert catalog.mmss(222.4) == "3:42" and catalog.mmss(None) == "—"


def test_audio_of(tmp_path):
    folder = tmp_path / "A - S"
    folder.mkdir()
    (folder / "A - S.txt").write_text("#TITLE:S\n#ARTIST:A\n#MP3:s.mp3\n", encoding="utf-8")
    e = catalog.entry_for_folder(folder)
    assert catalog.audio_of(e) is None
    (folder / "s.mp3").write_bytes(b"x")
    assert catalog.audio_of(e) == folder / "s.mp3"
