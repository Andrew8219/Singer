"""tools/make_portable.py: the program plus every ready song in one folder."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

import make_portable as mp  # noqa: E402
from singer.library import demo  # noqa: E402
from singer.library.catalog import scan_library  # noqa: E402


def _library(tmp_path: Path) -> Path:
    songs = tmp_path / "Songs"
    demo.install_demo(songs)                                   # a ready song with lyrics
    ready = demo.demo_folders()[0].name
    (songs / ready / "old.ultrasinger.bak").write_text("x", encoding="utf-8")
    (songs / ready / "clip.mp4").write_bytes(b"\0" * 10)
    nested = songs / "pack-2019" / "Artist - Nested"            # a collection, one level deeper
    nested.mkdir(parents=True)
    shutil.copy2(next((songs / ready).glob("*[[]minus[]].ogg")), nested / "song.ogg")
    (nested / "Artist - Nested.txt").write_text(
        "#TITLE:Nested\n#ARTIST:Artist\n#MP3:song.ogg\n#VIDEO:clip.mp4\n#BPM:120\n: 0 4 0 la\nE\n",
        encoding="utf-8")
    (nested / "clip.mp4").write_bytes(b"\0" * 10)
    (songs / "pack-2019" / "pack.torrent").write_bytes(b"d4:infoe")
    broken = songs / "Nobody - No Audio"
    broken.mkdir()
    (broken / "Nobody - No Audio.txt").write_text(
        "#TITLE:No Audio\n#ARTIST:Nobody\n#MP3:missing.mp3\n#BPM:120\n: 0 4 0 la\nE\n",
        encoding="utf-8")
    (songs / ".import_cache" / "abc").mkdir(parents=True)
    return songs


def _app(tmp_path: Path) -> Path:
    app = tmp_path / "dist" / "Singer"
    (app / "_internal").mkdir(parents=True)
    (app / "Singer.exe").write_bytes(b"MZ")
    return app


def test_portable_folder_has_the_program_and_only_ready_songs(tmp_path):
    songs, app = _library(tmp_path), _app(tmp_path)
    out = tmp_path / "Singer-portable"
    res = mp.make_portable(app, songs, out, log=lambda *_: None)
    assert (out / "Singer.exe").is_file() and (out / "_internal").is_dir()
    assert (out / "Как запустить.txt").is_file()
    assert res["copied"] == 2 and res["skipped"] == 1
    lib = scan_library(out / "Songs")
    assert sorted(e.title for e in lib) == ["Nested", "Первая песня"]
    ready = out / "Songs" / demo.demo_folders()[0].name
    assert (out / "Songs" / "lyrics" / f"{ready.name}.txt").is_file()
    assert (out / "Songs" / "pack-2019" / "Artist - Nested" / "song.ogg").is_file()
    assert not list(out.rglob("*.bak")) and not list(out.rglob("*.torrent"))
    assert not list(out.rglob("*.mp4"))                        # video only with --with-video
    assert not (out / "Songs" / ".import_cache").exists()
    assert not (out / "Songs" / "Nobody - No Audio").exists()


def test_video_on_request_and_no_silent_overwrite(tmp_path):
    songs, app = _library(tmp_path), _app(tmp_path)
    out = tmp_path / "P"
    mp.make_portable(app, songs, out, with_video=True, log=lambda *_: None)
    assert (out / "Songs" / "pack-2019" / "Artist - Nested" / "clip.mp4").is_file()
    with pytest.raises(SystemExit):
        mp.make_portable(app, songs, out, log=lambda *_: None)
    mp.make_portable(app, songs, out, replace=True, log=lambda *_: None)
    assert not list(out.rglob("*.mp4"))


def test_missing_build_is_explained(tmp_path):
    with pytest.raises(SystemExit) as ei:
        mp.make_portable(tmp_path / "nope", tmp_path, tmp_path / "out", log=lambda *_: None)
    assert "build_exe.py" in str(ei.value)
