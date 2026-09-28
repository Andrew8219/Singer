"""Favourites and playlists of the library (2026-09-28, the new home screen).

Kept in ~/.singer/library.json next to settings.json, per user, never in
the song folders.  A song is keyed by its folder relative to Songs/ (so the
library can move with the project).  Qt-free.
"""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_PATH = Path.home() / ".singer" / "library.json"


def song_key(folder: Path, songs_dir: Path) -> str:
    try:
        return Path(folder).resolve().relative_to(Path(songs_dir).resolve()).as_posix()
    except ValueError:
        return Path(folder).resolve().as_posix()


class LibraryPrefs:
    def __init__(self, path: Path = DEFAULT_PATH):
        self.path = Path(path)
        self.favorites: set[str] = set()
        self.playlists: dict[str, list[str]] = {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
        if isinstance(data, dict):
            self.favorites = {str(k) for k in data.get("favorites", []) if isinstance(k, str)}
            pl = data.get("playlists", {})
            if isinstance(pl, dict):
                self.playlists = {str(n): [str(k) for k in ks if isinstance(k, str)]
                                  for n, ks in pl.items() if isinstance(ks, list)}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"favorites": sorted(self.favorites), "playlists": self.playlists},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    # ---- favourites ---------------------------------------------------------

    def is_favorite(self, key: str) -> bool:
        return key in self.favorites

    def toggle_favorite(self, key: str) -> bool:
        if key in self.favorites:
            self.favorites.discard(key)
        else:
            self.favorites.add(key)
        self.save()
        return key in self.favorites

    # ---- playlists ------------------------------------------------------------

    def create_playlist(self, name: str) -> str:
        """A new empty playlist; a taken name gets " 2", " 3" …"""
        base = " ".join(name.split()) or "Плейлист"
        n, i = base, 2
        while n in self.playlists:
            n, i = f"{base} {i}", i + 1
        self.playlists[n] = []
        self.save()
        return n

    def delete_playlist(self, name: str) -> None:
        self.playlists.pop(name, None)
        self.save()

    def add_to_playlist(self, name: str, key: str) -> None:
        songs = self.playlists.setdefault(name, [])
        if key not in songs:
            songs.append(key)
        self.save()

    def remove_from_playlist(self, name: str, key: str) -> None:
        if key in self.playlists.get(name, []):
            self.playlists[name].remove(key)
            self.save()
