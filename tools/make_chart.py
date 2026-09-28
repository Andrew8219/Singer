#!/usr/bin/env python3
"""Song import pipeline: audio -> Singer-compatible UltraStar chart.

This script wraps UltraSinger to generate a chart from an audio file,
validates it through Singer's own UltraStarParser, and copies the
result to the Songs/ directory.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from singer.chart.ultrastar import UltraStarParser, RelativeModeUnsupported, EncodingError
from singer.config.store import ConfigStore

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean_chart_pitches import chart_lines, fold_pitches, write_chart  # noqa: E402

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Generate a Singer-compatible UltraStar chart from an audio file via UltraSinger"
    )
    ap.add_argument("--audio", required=True, type=Path, help="Path to input audio file")
    ap.add_argument("--artist", required=True, help="Artist name")
    ap.add_argument("--title", required=True, help="Song title")
    ap.add_argument(
        "--ultrasinger-venv",
        required=True,
        type=Path,
        help="Path to UltraSinger's virtual environment python",
    )
    ap.add_argument(
        "--ultrasinger-root",
        required=True,
        type=Path,
        help="Path to UltraSinger source root (containing run_ultrasinger.py)",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Songs"),
        help="Root directory for output (default: ./Songs)",
    )
    ap.add_argument(
        "--language",
        default=None,
        help="Language code for Whisper transcription (e.g., 'ru', 'en')",
    )
    ap.add_argument(
        "--format-version",
        default="0.3.0",
        help="UltraStar format version to request from UltraSinger (default: 0.3.0)",
    )
    ap.add_argument(
        "--keep-cache",
        action="store_true",
        help="Keep UltraSinger's cache directory after run",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Run UltraSinger but do not copy results to Songs/",
    )
    return ap.parse_args()


def run_ultrasinger(
    args: argparse.Namespace,
    audio_path: Path,
    tmp_out: Path,
) -> Path:
    """Run UltraSinger as a subprocess and return the generated .txt path."""
    python = args.ultrasinger_venv / "Scripts" / "python.exe"
    # run_ultrasinger.py (not src/UltraSinger.py directly) -- it adds the
    # torchcodec + FFmpeg DLL directories via os.add_dll_directory() before
    # importing anything that needs them. Calling UltraSinger.py straight
    # skips that and reproduces the "missing libtorchcodec_core*.dll" crash
    # every time, even though the underlying fix is already in the repo.
    script = args.ultrasinger_root / "run_ultrasinger.py"

    cmd = [
        str(python),
        str(script),
        "-i", str(audio_path),
        "-o", str(tmp_out),
        "--format_version", args.format_version,
    ]

    if args.language:
        cmd.extend(["--language", args.language])

    if args.keep_cache:
        cmd.append("--keep_cache")

    logger.info("Running UltraSinger: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if result.returncode != 0:
        logger.error("UltraSinger failed (code %d):\n%s", result.returncode, result.stderr)
        raise RuntimeError(f"UltraSinger failed: {result.stderr}")

    # Find the generated .txt file
    txt_files = list(tmp_out.rglob("*.txt"))
    if not txt_files:
        raise RuntimeError(f"No .txt file found in {tmp_out}")
    if len(txt_files) > 1:
        logger.warning("Multiple .txt files found, using first: %s", txt_files)
    return txt_files[0]


def override_chart_metadata(txt_path: Path, artist: str, title: str) -> None:
    """Force #ARTIST/#TITLE to the values the operator asked for.

    UltraSinger fills these from its own (musicbrainz/filename) guess,
    which is often wrong or "Unknown Artist" -- and that guess is what
    ends up in Singer's database and song list if nothing overrides it,
    even though the file lands in a correctly-named Songs/<artist> -
    <title>/ folder. The folder name and the header content are unrelated
    in the parser (singer/chart/ultrastar.py reads chart.artist/chart.title
    straight from the headers), so getting the folder name right is not
    enough on its own.

    Reuses the project's own encoding-detection (UltraStarParser._read_file)
    so a Cyrillic file already saved as cp1251 doesn't get corrupted by a
    naive UTF-8 read/write round trip.
    """
    content, encoding = UltraStarParser._read_file(txt_path)
    lines = chart_lines(content)
    replaced = {"ARTIST": False, "TITLE": False}
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.upper().startswith("#ARTIST:"):
            lines[i] = f"#ARTIST:{artist}"
            replaced["ARTIST"] = True
        elif stripped.upper().startswith("#TITLE:"):
            lines[i] = f"#TITLE:{title}"
            replaced["TITLE"] = True
    missing = [k for k, v in replaced.items() if not v]
    if missing:
        raise RuntimeError(
            f"Could not find header(s) to override in {txt_path}: {missing} "
            "-- UltraSinger's output format may have changed; check by eye "
            "rather than assuming this silently did nothing."
        )
    write_chart(txt_path, lines, encoding)


def clean_chart_pitches(txt_path: Path) -> int:
    """Fold octave-error outlier notes back toward their phrase's median.

    UltraSinger's pitch tracker sometimes locks onto the wrong octave for a
    note (almost always on quiet "~" filler syllables), leaving individual
    notes 3-5 octaves from every neighbor in the same phrase. Singer's own
    live/offline scorer normalizes octave per phrase, but it computes ONE
    shift for the whole phrase -- if the reference chart itself has an
    outlier that extreme sitting in an otherwise-normal phrase, no single
    shift can bring everything into range at once, and the piano-roll ball
    ends up clamped/jumping. See tools/clean_chart_pitches.py for the full
    rationale; this just calls the same logic at import time so every
    chart this pipeline produces is clean without a separate manual step.
    """
    content, encoding = UltraStarParser._read_file(txt_path)
    new_lines, changed = fold_pitches(chart_lines(content))
    write_chart(txt_path, new_lines, encoding)
    return changed


def validate_chart(txt_path: Path) -> tuple:
    """Parse and validate the chart using Singer's parser.

    Returns (chart, warnings) where warnings is a list of strings.
    """
    warnings = []

    def warning_capture(msg):
        warnings.append(msg)

    # Temporarily redirect logger warnings
    logger_ultrastar = logging.getLogger("singer.chart.ultrastar")
    old_handlers = logger_ultrastar.handlers[:]
    logger_ultrastar.handlers.clear()
    handler = logging.StreamHandler()
    handler.setLevel(logging.WARNING)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger_ultrastar.addHandler(handler)
    logger_ultrastar.propagate = False

    try:
        chart = UltraStarParser.parse(txt_path)
    except RelativeModeUnsupported as e:
        raise RuntimeError(f"Relative mode not supported: {e}") from e
    except EncodingError as e:
        raise RuntimeError(f"Encoding error: {e}") from e
    except ValueError as e:
        raise RuntimeError(f"Validation error: {e}") from e
    finally:
        logger_ultrastar.handlers.clear()
        logger_ultrastar.handlers.extend(old_handlers)
        logger_ultrastar.propagate = True

    # Sanity checks
    if not chart.phrases:
        raise RuntimeError("Chart has no phrases")
    if not any(n.is_pitched for p in chart.phrases for n in p.notes):
        raise RuntimeError("Chart has no pitched notes")
    if chart.bpm <= 0:
        raise RuntimeError(f"Invalid BPM: {chart.bpm}")

    # Check audio file
    audio_path = Path(txt_path).parent / chart.audio_file
    if not audio_path.exists():
        raise RuntimeError(f"Audio file not found: {audio_path}")

    return chart, warnings


def copy_to_songs(
    args: argparse.Namespace,
    chart,
    txt_path: Path,
    audio_path: Path,
    tmp_out: Path,
) -> Path:
    """Copy validated chart and audio to Songs/<Artist> - <Title>/."""
    safe_artist = "".join(c for c in args.artist if c.isalnum() or c in " -_")
    safe_title = "".join(c for c in args.title if c.isalnum() or c in " -_")
    target_dir = args.output_dir / f"{safe_artist} - {safe_title}"
    target_dir.mkdir(parents=True, exist_ok=True)

    # Copy .txt
    target_txt = target_dir / f"{safe_artist} - {safe_title}.txt"
    shutil.copy2(txt_path, target_txt)

    # Copy audio (UltraSinger's separated/converted audio) -- this is the
    # "минус" (instrumental) version, the default for actually singing.
    # Find the audio file in the output directory
    audio_candidates = list(tmp_out.rglob("*.wav")) + list(tmp_out.rglob("*.mp3")) + list(tmp_out.rglob("*.ogg"))
    if audio_candidates:
        # Prefer the file that matches the stem
        stem = Path(txt_path).stem
        audio_src = next((f for f in audio_candidates if stem in f.name), audio_candidates[0])
        audio_dst = target_dir / audio_src.name
        shutil.copy2(audio_src, audio_dst)
    else:
        # Fallback: copy the original input audio
        logger.warning("No generated audio found, copying original input")
        shutil.copy2(args.audio, target_dir / args.audio.name)

    write_plus_variant(target_txt, target_dir, args)

    return target_dir


def write_plus_variant(minus_txt: Path, target_dir: Path, args: argparse.Namespace) -> None:
    """Add a second chart+audio pair that keeps the original vocal ("плюс").

    UltraSinger only ever hands back the Demucs instrumental track
    ("минус"); it never copies out the un-separated original into the
    output folder. But the original -- args.audio, the exact file the
    operator pointed --audio at -- IS the "плюс" (with-vocal) version:
    same song, same timing, nothing to regenerate. So this just copies
    that file next to the minus version and writes a second .txt with the
    same notes/timing pointing at it, the same way the existing bundled
    pack (Songs/<hash>/ULTRASTAR Караоке - Сборник русских песен - 2017/)
    ships a "<title> текст.txt/.mp3" (with vocal) alongside a
    "<title> текст минус.txt/.mp3" (instrumental) pair per song.
    """
    plus_audio_name = f"{args.audio.stem} (плюс, с вокалом){args.audio.suffix}"
    plus_audio_dst = target_dir / plus_audio_name
    shutil.copy2(args.audio, plus_audio_dst)

    content, encoding = UltraStarParser._read_file(minus_txt)
    lines = chart_lines(content)
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.upper().startswith("#MP3:") or stripped.upper().startswith("#AUDIO:"):
            tag = stripped.split(":", 1)[0]
            lines[i] = f"{tag}:{plus_audio_name}"
        elif stripped.upper().startswith("#TITLE:"):
            title = stripped.split(":", 1)[1]
            lines[i] = f"#TITLE:{title} (плюс)"

    plus_txt = minus_txt.with_name(f"{minus_txt.stem} (плюс){minus_txt.suffix}")
    write_chart(plus_txt, lines, encoding)
    logger.info("Wrote плюс (with-vocal) variant: %s", plus_txt)


def main() -> int:
    args = parse_args()

    if not args.audio.exists():
        logger.error("Audio file not found: %s", args.audio)
        return 1

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    with tempfile.TemporaryDirectory(prefix="ultrasinger_") as tmp:
        tmp_out = Path(tmp) / "out"
        tmp_out.mkdir(parents=True, exist_ok=True)

        try:
            txt_path = run_ultrasinger(args, args.audio, tmp_out)
            logger.info("Generated chart: %s", txt_path)

            override_chart_metadata(txt_path, args.artist, args.title)
            logger.info("Set #ARTIST/#TITLE to %r / %r", args.artist, args.title)

            n_folded = clean_chart_pitches(txt_path)
            if n_folded:
                logger.info("Folded %d octave-outlier notes back toward their phrase median", n_folded)

            chart, warnings = validate_chart(txt_path)
            if warnings:
                for w in warnings:
                    logger.warning("%s", w)

            logger.info(
                "Chart OK: %s phrases, %d notes, BPM %.1f, language %s",
                len(chart.phrases),
                sum(len(p.notes) for p in chart.phrases),
                chart.bpm,
                chart.language or "unknown",
            )

            if not args.dry_run:
                target_dir = copy_to_songs(args, chart, txt_path, args.audio, tmp_out)
                logger.info("Copied to %s", target_dir)

            return 0
        except Exception as e:
            logger.error("Failed: %s", e)
            return 1


if __name__ == "__main__":
    sys.exit(main())