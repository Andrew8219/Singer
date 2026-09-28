"""What songs are in the library (Songs/) — for the home screen.

A song is a folder with one or more UltraStar charts.  Folders made by the
importer hold a "минус" chart (instrumental) and a "плюс" chart (with the
original vocal, "X (плюс).txt"); the bundled pack names them "X текст
минус.txt" / "X текст.txt".  Both layouts become one :class:`SongEntry`
with up to two variants, so the home screen shows one card per song.

Only headers are read (no note parsing): a library of hundreds of songs
must list in well under a second.  Best scores come read-only from the take
database; a missing or locked database just means "no score yet".
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from singer.ui.output_mode import MINUS, PLUS, UNKNOWN, classify_track

COVER_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")
#: Folder names under Songs/ that are never songs.
SKIP_DIRS = {"lyrics"}
_PLUS_TITLE = re.compile(r"\s*\(плюс\)\s*$", re.IGNORECASE)
_HEADER = re.compile(r"^#([A-Za-z0-9_-]+):(.*)$")


@dataclass
class SongEntry:
    folder: Path
    artist: str
    title: str
    minus: Path | None = None          # chart to sing to the instrumental
    plus: Path | None = None           # chart with the original vocal
    other: list[Path] = field(default_factory=list)  # charts of unknown kind
    cover: Path | None = None
    lyrics: Path | None = None         # Songs/lyrics/<folder>.txt
    best_score: float | None = None
    takes: int = 0
    last_played: str | None = None     # ISO time of the newest take (any level)

    @property
    def display(self) -> str:
        return f"{self.artist} — {self.title}" if self.artist else self.title

    @property
    def default_chart(self) -> Path | None:
        """What "Петь" opens: the minus when there is one."""
        return self.minus or (self.other[0] if self.other else None) or self.plus

    @property
    def has_lyrics(self) -> bool:
        return self.lyrics is not None


def read_headers(path: Path, limit: int = 60) -> dict[str, str]:
    """#KEY:value headers of a chart (upper-case keys), first ``limit`` lines.

    UTF-8 (with or without BOM) first, then cp1251 — the two encodings the
    user's charts come in (the full parser has the same order).
    """
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp1251"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:  # pragma: no cover - cp1251 decodes any byte string
        return {}
    out: dict[str, str] = {}
    for i, line in enumerate(re.split(r"\r\n|\r|\n", text)):
        if i >= limit:
            break
        m = _HEADER.match(line.strip())
        if m:
            out.setdefault(m.group(1).upper(), m.group(2).strip())
    return out


def chart_kind(chart: Path, headers: dict[str, str]) -> str:
    """minus / plus / unknown for one chart file."""
    if _PLUS_TITLE.search(chart.stem):
        return PLUS
    by_name = classify_track(chart.stem)
    if by_name != UNKNOWN:
        return by_name
    return classify_track(headers.get("MP3") or headers.get("AUDIO"))


def _song_charts(folder: Path) -> list[tuple[Path, dict[str, str]]]:
    charts = []
    for p in sorted(folder.glob("*.txt")):
        try:
            h = read_headers(p)
        except OSError:
            continue
        if "TITLE" in h:
            charts.append((p, h))
    return charts


def _iter_song_dirs(root: Path, max_depth: int):
    stack = [(root, 0)]
    while stack:
        d, depth = stack.pop()
        try:
            children = sorted((c for c in d.iterdir() if c.is_dir()), reverse=True)
        except OSError:
            continue
        for c in children:
            if c.name.startswith((".", "_")) or (depth == 0 and c.name in SKIP_DIRS):
                continue
            yield c
            if depth + 1 < max_depth:
                stack.append((c, depth + 1))


def entry_for_folder(folder: Path, lyrics_dir: Path | None = None) -> SongEntry | None:
    charts = _song_charts(folder)
    if not charts:
        return None
    entry = SongEntry(folder=folder, artist="", title=folder.name)
    first_headers: dict[str, str] | None = None
    for path, h in charts:
        kind = chart_kind(path, h)
        if kind == MINUS and entry.minus is None:
            entry.minus = path
            first_headers = h
        elif kind == PLUS and entry.plus is None:
            entry.plus = path
            first_headers = first_headers or h
        else:
            entry.other.append(path)
            first_headers = first_headers or h
    h = first_headers or charts[0][1]
    entry.artist = h.get("ARTIST", "")
    entry.title = _PLUS_TITLE.sub("", h.get("TITLE", folder.name)) or folder.name
    cover = h.get("COVER")
    if cover and (folder / cover).is_file():
        entry.cover = folder / cover
    else:
        entry.cover = next((p for p in sorted(folder.iterdir())
                            if p.suffix.lower() in COVER_SUFFIXES), None)
    if lyrics_dir is not None:
        lyr = lyrics_dir / f"{folder.name}.txt"
        entry.lyrics = lyr if lyr.is_file() else None
    return entry


def best_scores(db_path: Path | None, level: str | None = None
                ) -> dict[tuple[str, str], tuple[float, int]]:
    """(artist, title) -> (best total score, number of takes); read-only.

    The "(плюс)" suffix is dropped so both variants of a song count
    together.  ``level`` (2026-09-27): records are per difficulty level;
    takes from before levels existed have none and count as "pro".  None =
    all takes.  Any database problem gives {} — the list must still show.
    """
    if db_path is None or not Path(db_path).is_file():
        return {}
    try:
        con = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True, timeout=0.5)
        try:
            cols = {r[1] for r in con.execute("PRAGMA table_info(takes)")}
            if level is None:
                where, args = "", ()
            elif "level" in cols:
                where, args = " WHERE level = ?", (str(level),)
            else:   # a database from before levels: all its takes are "pro"
                where, args = ("", ()) if level == "pro" else (" WHERE 0", ())
            rows = con.execute(
                "SELECT artist, song_title, MAX(total_score), COUNT(*) "
                f"FROM takes{where} GROUP BY artist, song_title", args).fetchall()
        finally:
            con.close()
    except sqlite3.Error:
        return {}
    out: dict[tuple[str, str], tuple[float, int]] = {}
    for artist, title, best, n in rows:
        key = ((artist or "").casefold(), _PLUS_TITLE.sub("", title or "").casefold())
        old_best, old_n = out.get(key, (None, 0))
        if best is not None and (old_best is None or best > old_best):
            old_best = float(best)
        out[key] = (old_best, old_n + int(n))
    return out


def last_played(db_path: Path | None) -> dict[tuple[str, str], str]:
    """(artist, title) -> newest take time (ISO), any level; read-only, {} on
    any problem.  The home screen's «Недавние»."""
    if db_path is None or not Path(db_path).is_file():
        return {}
    try:
        con = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True, timeout=0.5)
        try:
            rows = con.execute("SELECT artist, song_title, MAX(started_at) FROM takes "
                               "GROUP BY artist, song_title").fetchall()
        finally:
            con.close()
    except sqlite3.Error:
        return {}
    out: dict[tuple[str, str], str] = {}
    for artist, title, ts in rows:
        key = ((artist or "").casefold(), _PLUS_TITLE.sub("", title or "").casefold())
        if ts and (key not in out or str(ts) > out[key]):
            out[key] = str(ts)
    return out


def take_history(db_path: Path | None, artist: str, title: str,
                 level: str | None = None, limit: int = 30) -> list[tuple[str, float]]:
    """(started_at, total score) of a song's takes, oldest first, the last
    ``limit`` — the results page's progress line (2026-09-27).  Both
    variants (минус / плюс) count; ``level`` as in :func:`best_scores`.
    Read-only; any database problem gives []."""
    if db_path is None or not Path(db_path).is_file():
        return []
    want = ((artist or "").casefold(), _PLUS_TITLE.sub("", title or "").casefold())
    try:
        con = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True, timeout=0.5)
        try:
            cols = {r[1] for r in con.execute("PRAGMA table_info(takes)")}
            if level is None:
                where, args = "", ()
            elif "level" in cols:
                where, args = " AND level = ?", (str(level),)
            else:
                where, args = ("", ()) if level == "pro" else (" AND 0", ())
            rows = con.execute(
                "SELECT artist, song_title, started_at, total_score FROM takes "
                f"WHERE total_score IS NOT NULL{where} ORDER BY started_at", args).fetchall()
        finally:
            con.close()
    except sqlite3.Error:
        return []
    out = [(str(ts), float(sc)) for a, t, ts, sc in rows
           if ((a or "").casefold(), _PLUS_TITLE.sub("", t or "").casefold()) == want]
    return out[-limit:]


def scan_library(songs_dir: Path, lyrics_dir: Path | None = None,
                 db_path: Path | None = None, max_depth: int = 4,
                 level: str | None = None) -> list[SongEntry]:
    """Every song under ``songs_dir``, sorted by artist then title."""
    songs_dir = Path(songs_dir)
    if lyrics_dir is None:
        lyrics_dir = songs_dir / "lyrics"
    if not songs_dir.is_dir():
        return []
    entries = []
    for d in _iter_song_dirs(songs_dir, max_depth):
        e = entry_for_folder(d, lyrics_dir)
        if e is not None:
            entries.append(e)
    scores = best_scores(db_path, level)
    played = last_played(db_path)
    for e in entries:
        key = (e.artist.casefold(), e.title.casefold())
        best, n = scores.get(key, (None, 0))
        e.best_score, e.takes = best, n
        e.last_played = played.get(key)
    entries.sort(key=lambda e: (e.artist.casefold(), e.title.casefold(), str(e.folder)))
    return entries


def filter_entries(entries: list[SongEntry], query: str) -> list[SongEntry]:
    """Case-insensitive search over artist and title (ё = е)."""
    q = query.strip().casefold().replace("ё", "е")
    if not q:
        return list(entries)
    words = q.split()
    out = []
    for e in entries:
        hay = f"{e.artist} {e.title}".casefold().replace("ё", "е")
        if all(w in hay for w in words):
            out.append(e)
    return out


# ---- the home screen's list (2026-09-28) ---------------------------------------

SORTS = {
    "title": "По названию",
    "artist": "По исполнителю",
    "best": "По лучшему результату",
    "recent": "Недавно пел",
}


def sort_entries(entries: list[SongEntry], how: str) -> list[SongEntry]:
    """Title / artist (then title) / best score (none last) / last played
    (never-played last).  Case-insensitive, ё = е."""
    def k(s: str) -> str:
        return (s or "").casefold().replace("ё", "е")

    if how == "artist":
        return sorted(entries, key=lambda e: (k(e.artist), k(e.title)))
    if how == "best":
        return sorted(entries, key=lambda e: (e.best_score is None, -(e.best_score or 0.0), k(e.title)))
    by_title = sorted(entries, key=lambda e: (k(e.title), k(e.artist)))
    if how == "recent":
        played = sorted((e for e in by_title if e.last_played), key=lambda e: e.last_played,
                        reverse=True)
        return played + [e for e in by_title if not e.last_played]
    return by_title


def artists(entries: list[SongEntry]) -> list[tuple[str, int]]:
    """(artist, number of songs), by name; songs without an artist are
    counted under ""."""
    counts: dict[str, int] = {}
    names: dict[str, str] = {}
    for e in entries:
        key = (e.artist or "").casefold().replace("ё", "е")
        counts[key] = counts.get(key, 0) + 1
        names.setdefault(key, e.artist or "")
    return sorted(((names[k], n) for k, n in counts.items()), key=lambda t: t[0].casefold())


def audio_of(entry: SongEntry) -> Path | None:
    """The audio file of the song's default chart (#MP3), if it exists."""
    chart = entry.default_chart
    if chart is None:
        return None
    try:
        name = read_headers(chart).get("MP3") or read_headers(chart).get("AUDIO")
    except OSError:
        return None
    if not name:
        return None
    p = chart.parent / name
    return p if p.is_file() else None


class DurationCache:
    """Song lengths (s), cached in a JSON file by path + size + mtime —
    reading 300 mp3 headers takes seconds, so the list asks once."""

    def __init__(self, path: Path):
        import json

        self.path = Path(path)
        try:
            self.data: dict[str, list] = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            self.data = {}

    @staticmethod
    def _sig(p: Path) -> list:
        st = p.stat()
        return [st.st_size, int(st.st_mtime)]

    def get(self, p: Path) -> float | None:
        v = self.data.get(str(p))
        try:
            if v and v[:2] == self._sig(p):
                return float(v[2])
        except OSError:
            return None
        return None

    def measure(self, p: Path) -> float | None:
        cached = self.get(p)
        if cached is not None:
            return cached
        try:
            import soundfile as sf

            with sf.SoundFile(str(p)) as f:
                secs = float(f.frames) / float(f.samplerate)
        except Exception:
            return None
        self.data[str(p)] = self._sig(p) + [round(secs, 2)]
        return secs

    def save(self) -> None:
        import json

        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data), encoding="utf-8")
        except OSError:
            pass


def mmss(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    s = int(round(seconds))
    return f"{s // 60}:{s % 60:02d}"
