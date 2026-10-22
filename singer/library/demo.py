"""The bundled demo song: something to sing right after installing.

Song import needs UltraSinger (several GB, its own Python), so a fresh
install would open on an empty library.  Singer ships one original song
(melody, words and arrangement made for the app by
tools/make_demo_songs.py) in singer/assets/demo/ and copies it into the
library:

* automatically, once, when the packaged app starts with an empty library
  (settings key ``demo_installed``; deleting the song later is respected);
* on request: Справка → «Добавить демо-песню», or the button on the empty
  library screen.

Qt-free; the copy never overwrites a folder that is already there.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)

DEMO_ROOT = Path(__file__).resolve().parent.parent / "assets" / "demo"
SETTINGS_KEY = "demo_installed"


def demo_folders(root: Path = DEMO_ROOT) -> list[Path]:
    """Song folders of the bundled demo (lyrics/ is not a song)."""
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir()
                  if p.is_dir() and p.name != "lyrics" and any(p.glob("*.txt")))


def library_is_empty(songs_dir: Path) -> bool:
    """No song folder (a folder with a chart) anywhere in the library."""
    from singer.library.catalog import scan_library

    songs_dir = Path(songs_dir)
    if not songs_dir.is_dir():
        return True
    return not scan_library(songs_dir)


def install_demo(songs_dir: Path, lyrics_dir: Path | None = None,
                 root: Path = DEMO_ROOT) -> list[Path]:
    """Copy the demo song(s) into *songs_dir*; returns the folders added.

    A folder with the same name is left alone (the user's copy wins); the
    lyrics file goes to *lyrics_dir* (default ``songs_dir/lyrics``) so the
    library shows the «Текст» badge.
    """
    songs_dir = Path(songs_dir)
    lyrics_dir = Path(lyrics_dir) if lyrics_dir is not None else songs_dir / "lyrics"
    added: list[Path] = []
    for src in demo_folders(root):
        dst = songs_dir / src.name
        if dst.exists():
            continue
        songs_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)
        added.append(dst)
        lyr = root / "lyrics" / f"{src.name}.txt"
        if lyr.is_file():
            lyrics_dir.mkdir(parents=True, exist_ok=True)
            target = lyrics_dir / lyr.name
            if not target.exists():
                shutil.copy2(lyr, target)
        logger.info("demo song added: %s", dst)
    return added


def install_on_first_start(settings: dict, songs_dir: Path,
                           lyrics_dir: Path | None = None) -> list[Path]:
    """The packaged app's first start: demo into an empty library, once.

    Marks *settings* (the caller saves them) whether or not anything was
    copied, so a user who deletes the demo does not get it back.
    """
    if settings.get(SETTINGS_KEY):
        return []
    added: list[Path] = []
    try:
        if library_is_empty(songs_dir):
            added = install_demo(songs_dir, lyrics_dir)
    except OSError as exc:            # read-only or missing folder: not fatal
        logger.warning("demo song not installed: %s", exc)
        return []
    settings[SETTINGS_KEY] = True
    return added
