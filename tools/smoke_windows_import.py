"""Import into a temporary library through a packaged Singer.exe."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def import_song(audio: Path, work: Path, language: str, lyrics: str | None) -> None:
    from singer.chart.ultrastar import UltraStarParser
    from singer.library.catalog import read_headers
    from singer.library.importer import ImportFailure, ImportJob, ImportPaths, ImportRequest
    from singer.paths import app_root

    artist, title = "Проверка", "Импорт песни"
    paths = ImportPaths.for_repo(app_root(), songs_dir=work / "Songs")
    assert paths.bundled and paths.ultrasinger_python.is_file()
    assert not paths.songs_dir.exists(), "Use a fresh library for the import check."
    job = ImportJob(ImportRequest(audio, artist, title, language=language, lyrics_text=lyrics),
                    paths, on_log=lambda line: print(line, flush=True))
    try:
        result = job.run()
    except ImportFailure as exc:
        print(f"Import error ({exc.step}): {exc.message}\n{exc.details}", flush=True)
        raise
    assert not result.reused_cache
    if lyrics:
        assert not result.warnings, result.warnings
        assert result.lyrics_report is not None
    for suffix in ("", " (плюс)"):
        chart_path = result.folder / f"{artist} - {title}{suffix}.txt"
        chart = UltraStarParser.parse(chart_path)
        assert any(phrase.notes for phrase in chart.phrases), chart_path
        headers = read_headers(chart_path)
        assert headers["ARTIST"] == artist and headers["TITLE"] == title + suffix, headers
        assert (chart_path.parent / headers["MP3"]).stat().st_size > 10_000
    assert not list(paths.staging_root.iterdir())
    (work / "import.ok").write_text(str(result.folder), encoding="utf-8")


def main() -> None:
    packaged = getattr(sys, "frozen", False)
    parser = argparse.ArgumentParser(description=__doc__)
    if not packaged:
        parser.add_argument("exe", type=Path)
        parser.add_argument("--device", choices=("auto", "cpu"), default="cpu")
    parser.add_argument("audio", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--language", default="en")
    parser.add_argument("--lyrics", type=Path)
    args = parser.parse_args()
    if packaged:
        lyrics = args.lyrics.read_text(encoding="utf-8-sig") if args.lyrics else None
        import_song(args.audio, args.work, args.language, lyrics)
        return

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args.work.mkdir(parents=True, exist_ok=True)
    assert not (args.work / "import.ok").exists()
    flags = ["--language", args.language]
    if args.lyrics:
        flags.extend(["--lyrics", str(args.lyrics.resolve())])
    system = Path(os.environ["SystemRoot"])
    env = {**os.environ, "PATH": os.pathsep.join(map(str, (system / "System32", system)))}
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    if args.device == "cpu":
        env["SINGER_IMPORT_DEVICE"] = "cpu"
    log_path = args.work / "import.log"
    cmd = [str(args.exe.resolve()), "--run-tool", str(Path(__file__).resolve()),
           str(args.audio.resolve()), str(args.work.resolve()), *flags]
    try:
        with log_path.open("wb") as log:
            subprocess.run(cmd, check=True, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
        assert (args.work / "import.ok").is_file(), "The packaged import did not produce both charts."
    finally:
        print(log_path.read_text(encoding="utf-8", errors="replace"))


if __name__ == "__main__":
    main()
