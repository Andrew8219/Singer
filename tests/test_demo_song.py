"""The bundled demo song (singer/library/demo.py, singer/assets/demo/)."""

from __future__ import annotations

import re
from pathlib import Path

import soundfile as sf

import singer
from singer.chart.ultrastar import UltraStarParser
from singer.library import demo
from singer.library.catalog import entry_for_folder, scan_library

REPO = Path(__file__).resolve().parent.parent


def test_demo_is_bundled_with_both_tracks_cover_and_lyrics():
    folders = demo.demo_folders()
    assert folders, "singer/assets/demo has no song (run tools/make_demo_songs.py)"
    entry = entry_for_folder(folders[0], demo.DEMO_ROOT / "lyrics")
    assert entry is not None
    assert entry.minus is not None and entry.plus is not None
    assert entry.cover is not None and entry.lyrics is not None


def test_demo_chart_parses_and_its_audio_covers_every_note():
    entry = entry_for_folder(demo.demo_folders()[0])
    for chart_path in (entry.minus, entry.plus):
        chart = UltraStarParser.parse(chart_path)
        notes = [n for p in chart.phrases for n in p.notes]
        assert len(chart.phrases) >= 4 and len(notes) >= 30
        assert all(60 <= n.midi <= 72 for n in notes)       # C4..C5: any voice, octave-free
        audio = chart_path.parent / re.search(r"^#MP3:(.+)$", chart_path.read_text(
            encoding="utf-8"), re.M).group(1).strip()
        info = sf.info(str(audio))
        assert info.duration * 1000.0 > max(n.end_ms for n in notes)


def test_install_copies_once_and_never_overwrites(tmp_path):
    songs = tmp_path / "Songs"
    added = demo.install_demo(songs)
    assert [p.name for p in added] == [p.name for p in demo.demo_folders()]
    assert len(scan_library(songs)) == len(added)
    assert (songs / "lyrics" / f"{added[0].name}.txt").is_file()
    chart = next(added[0].glob("*.txt"))
    chart.write_text(chart.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    edited = chart.read_bytes()
    assert demo.install_demo(songs) == []
    assert chart.read_bytes() == edited                     # the user's copy wins


def test_first_start_fills_only_an_empty_library_and_only_once(tmp_path):
    settings: dict = {}
    songs = tmp_path / "Songs"
    assert demo.install_on_first_start(settings, songs)
    assert settings[demo.SETTINGS_KEY] is True
    for p in songs.iterdir():                                # user deleted the demo
        if p.name != "lyrics":
            import shutil
            shutil.rmtree(p)
    assert demo.install_on_first_start(settings, songs) == []
    assert demo.library_is_empty(songs)

    own = tmp_path / "Own"
    (own / "Artist - Song").mkdir(parents=True)
    (own / "Artist - Song" / "Artist - Song.txt").write_text(
        "#TITLE:Song\n#ARTIST:Artist\n#BPM:120\n: 0 4 0 a\nE\n", encoding="utf-8")
    fresh: dict = {}
    assert demo.install_on_first_start(fresh, own) == []
    assert fresh[demo.SETTINGS_KEY] is True
    assert len(scan_library(own)) == 1


def test_version_matches_pyproject():
    text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^version\s*=\s*"([^"]+)"', text, re.M).group(1) == singer.__version__
