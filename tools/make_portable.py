"""Make a portable Singer folder: the program plus every ready song.

Run from the repo root after tools/build_exe.py:
    python tools/make_portable.py                       # dist/Singer + Songs/ -> dist/Singer-portable
    python tools/make_portable.py --zip                 # ... and Singer-portable.zip
    python tools/make_portable.py --songs D:/Karaoke --out E:/Singer

Result:
    Singer-portable/
        Singer.exe, _internal/, config/, tools/     the program (copied from dist/Singer)
        Songs/                                      every ready song + Songs/lyrics/
        Как запустить.txt

Copy the folder anywhere (a flash drive, another computer, the cloud) and
open Singer.exe: singer/paths.py sees Songs/ next to the program and uses it
as the library — no installer, no settings.

"Ready" = a song folder whose chart parses headers and whose audio file
(#MP3 / #AUDIO) is there; anything else is listed and skipped.  Copied per
song: the charts, the files they name (audio, cover, background), other
images, and the song's lyrics file.  Left out: backups (*.bak), torrents,
import caches (.import_cache, .staging, .trash) and, unless --with-video,
video files.

Songs you did not make yourself are someone else's work: keep a portable
copy for your own use, do not publish it.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from singer.library.catalog import (  # noqa: E402
    COVER_SUFFIXES, _song_charts, audio_of, scan_library,
)

#: Chart headers that name a file next to the chart.
FILE_HEADERS = ("MP3", "AUDIO", "COVER", "BACKGROUND", "VOCALS", "INSTRUMENTAL")
VIDEO_HEADERS = ("VIDEO",)

README = """Singer — портативная версия
===========================

Как запустить: открой Singer.exe (на Mac — Singer.app).
Установка не нужна. Песни лежат в папке Songs рядом с программой —
Singer берёт их оттуда сам.

Добавить песню: положи папку песни (чарт UltraStar .txt + аудио) в Songs
или импортируй mp3 в самом приложении (нужен UltraSinger, см. проект).

Настройки, история исполнений и калибровка хранятся у пользователя
(папка .singer в домашней папке), а не здесь.

Песен в этой копии: {count}.  Проект: https://github.com/Andrew8219/Singer
"""


def song_files(folder: Path, with_video: bool) -> list[Path]:
    """Files of one song folder worth carrying (see the module docstring)."""
    wanted: set[Path] = set()
    headers = FILE_HEADERS + (VIDEO_HEADERS if with_video else ())
    for chart, h in _song_charts(folder):
        wanted.add(chart)
        for key in headers:
            name = (h.get(key) or "").strip()
            if name and (folder / name).is_file():
                wanted.add(folder / name)
    for p in folder.iterdir():
        if p.is_file() and p.suffix.lower() in COVER_SUFFIXES:
            wanted.add(p)
    return sorted(wanted)


def size_text(n: int) -> str:
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if n < 1024 or unit == "ГБ":
            return f"{n:.0f} {unit}" if unit == "Б" else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} ГБ"


def make_portable(app_dir: Path, songs_dir: Path, out: Path, *, with_video: bool = False,
                  replace: bool = False, log=print) -> dict:
    app_dir, songs_dir, out = Path(app_dir), Path(songs_dir), Path(out)
    if not app_dir.is_dir():
        raise SystemExit(f"Нет собранной программы: {app_dir}\n"
                         "Сначала: python tools/build_exe.py")
    if out.exists():
        if not replace:
            raise SystemExit(f"Папка уже есть: {out}\nУкажи другую (--out) или добавь --replace.")
        shutil.rmtree(out)
    log(f"Программа: {app_dir} -> {out}")
    shutil.copytree(app_dir, out)
    dst_songs = out / "Songs"
    dst_songs.mkdir(exist_ok=True)

    lyrics_src = songs_dir / "lyrics"
    entries = scan_library(songs_dir, lyrics_src)
    copied, skipped, total = 0, [], 0
    for e in entries:
        if e.default_chart is None or audio_of(e) is None:
            skipped.append(e.folder)
            continue
        rel = e.folder.relative_to(songs_dir)
        target = dst_songs / rel
        target.mkdir(parents=True, exist_ok=True)
        for f in song_files(e.folder, with_video):
            shutil.copy2(f, target / f.name)
            total += f.stat().st_size
        if e.lyrics is not None:
            (dst_songs / "lyrics").mkdir(exist_ok=True)
            shutil.copy2(e.lyrics, dst_songs / "lyrics" / e.lyrics.name)
        copied += 1
    (out / "Как запустить.txt").write_text(README.format(count=copied), encoding="utf-8")
    log(f"Песен скопировано: {copied} ({size_text(total)})")
    if skipped:
        log(f"Пропущено (нет чарта или аудио): {len(skipped)}")
        for f in skipped[:20]:
            log(f"  - {f.relative_to(songs_dir)}")
        if len(skipped) > 20:
            log(f"  … и ещё {len(skipped) - 20}")
    return {"copied": copied, "skipped": len(skipped), "bytes": total, "out": out}


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description="Портативная папка Singer: программа + все готовые песни")
    ap.add_argument("--app", type=Path, default=REPO / "dist" / "Singer",
                    help="собранная программа (по умолчанию dist/Singer)")
    ap.add_argument("--songs", type=Path, default=REPO / "Songs",
                    help="библиотека песен (по умолчанию Songs/ проекта)")
    ap.add_argument("--out", type=Path, default=REPO / "dist" / "Singer-portable",
                    help="куда сложить (по умолчанию dist/Singer-portable)")
    ap.add_argument("--with-video", action="store_true", help="копировать и видеофайлы песен")
    ap.add_argument("--replace", action="store_true", help="заменить папку, если она уже есть")
    ap.add_argument("--zip", action="store_true", help="ещё и упаковать в zip рядом")
    args = ap.parse_args(argv)
    res = make_portable(args.app, args.songs, args.out, with_video=args.with_video,
                        replace=args.replace)
    if args.zip:
        z = shutil.make_archive(str(res["out"]), "zip", root_dir=res["out"].parent,
                                base_dir=res["out"].name)
        print(f"Архив: {z}")
    print(f"Готово: {res['out']}  — открой там Singer.exe")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
