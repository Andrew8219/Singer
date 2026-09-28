#!/usr/bin/env python3
"""Fold octave-error outlier notes back toward their phrase's pitch center.

Why this exists
----------------
UltraSinger's pitch tracker occasionally locks onto the wrong octave for a
note -- almost always on quiet/breath "~" filler syllables where there is no
clear pitch to lock onto, but it happens on worded notes too. The result is
notes 3-5 octaves away from every neighboring note in the same phrase.

Singer's own live-tracking already corrects for octave drift per phrase
(``PhraseOctaveNormalizer`` in singer/scoring/transpose.py, mirrored in
LiveSession._advance_phrase in engine.py) -- but that normalizer computes
ONE k-shift for the whole phrase. If the *reference chart itself* has one
note sitting 4 octaves from the rest of the phrase, no single k can bring
every note in that phrase into a sane range at once: the piano roll either
clamps the ball to the bottom of the screen (this project's earlier
"шар остаётся внизу" bug) or the note lane briefly jumps somewhere
nonsensical -- both of which look like "the app barely tracks my voice",
even though the live tracking code itself is fine. The bug is in the
*reference data*, not the renderer.

This script applies the exact same octave-folding math at import time,
once, to the stored notes: for each phrase, compute the median pitch, then
push any note that is more than `threshold` semitones from that median
back toward it in 12-semitone (one octave) steps. This only touches notes
that are already implausible octave jumps within their own phrase; it does
not touch normal melodic range between different phrases (verse vs. chorus
sitting an octave apart is real and is left alone).

Usage
-----
    python tools/clean_chart_pitches.py path/to/chart.txt
    python tools/clean_chart_pitches.py --all-songs Songs/

`--all-songs` walks every immediate subdirectory of the given Songs/ root
and cleans every .txt it finds (idempotent -- re-running on an
already-cleaned chart changes nothing, since every note is already within
threshold of its phrase median).
"""

from __future__ import annotations

import argparse
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from singer.chart.ultrastar import UltraStarParser  # noqa: E402

NOTE_PREFIXES = (":", "*", "F", "R", "G")
_NEWLINE = re.compile(r"\r\n|\r|\n")


def chart_lines(content: str) -> list[str]:
    """Split on ANY newline and drop blank lines.

    Repairs the 2026-09-24 corruption: these tools read a Windows chart
    (CRLF) keeping line ends, then wrote it with Path.write_text, which on
    Windows turns every "\n" into "\r\n" again -> "\r\r\n"; a second pass
    read that as an extra empty line after every line.  Blank lines carry
    no meaning in UltraStar, so dropping them is lossless.
    """
    return [line for line in _NEWLINE.split(content) if line.strip()]


def write_chart(path: Path, lines: list[str], encoding: str) -> None:
    """Write chart lines byte-exact: LF, no newline translation.

    Never Path.write_text for charts (see chart_lines for why).
    """
    with open(path, "w", encoding=encoding, newline="") as f:
        f.write("\n".join(lines) + "\n")
DEFAULT_THRESHOLD = 12  # semitones; one octave


def fold_pitches(lines: list[str], threshold: int = DEFAULT_THRESHOLD) -> tuple[list[str], int]:
    """Return (new_lines, count_of_notes_changed)."""
    phrases: list[list[int]] = []
    current: list[int] = []
    for i, line in enumerate(lines):
        if line.startswith(NOTE_PREFIXES):
            current.append(i)
        elif line.startswith("-") or line.startswith("E"):
            if current:
                phrases.append(current)
                current = []
    if current:
        phrases.append(current)

    changed = 0
    for idxs in phrases:
        pitches = []
        for i in idxs:
            parts = lines[i].split(None, 4)
            pitches.append(int(parts[3]))
        if not pitches:
            continue
        median = statistics.median(pitches)
        for i, p in zip(idxs, pitches):
            new_p = p
            while new_p - median > threshold:
                new_p -= 12
            while median - new_p > threshold:
                new_p += 12
            if new_p != p:
                changed += 1
                parts = lines[i].split(None, 4)
                parts[3] = str(new_p)
                lines[i] = " ".join(parts[:4]) + (" " + parts[4] if len(parts) > 4 else "")
    return lines, changed


def clean_file(txt_path: Path, threshold: int = DEFAULT_THRESHOLD) -> tuple[int, bool]:
    """Clean one chart in place: (notes folded, file rewritten at all).

    Also normalizes line ends (see chart_lines), so re-running it over
    Songs/ repairs charts damaged by the old CRLF round trip.
    """
    content, encoding = UltraStarParser._read_file(txt_path)
    lines = chart_lines(content)
    if not any(line.upper().startswith("#TITLE:") for line in lines):
        return 0, False  # not a chart (e.g. Songs/lyrics/*.txt): never touch it
    new_lines, changed = fold_pitches(lines, threshold)
    text = "\n".join(new_lines) + "\n"
    if text != content:
        write_chart(txt_path, new_lines, encoding)
        return changed, True
    return changed, False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", nargs="?", type=Path, help="Single chart .txt to clean")
    ap.add_argument("--all-songs", type=Path, help="Songs/ root: clean every chart under it")
    ap.add_argument("--threshold", type=int, default=DEFAULT_THRESHOLD,
                     help=f"Max semitones from phrase median before folding (default {DEFAULT_THRESHOLD})")
    args = ap.parse_args()

    targets: list[Path] = []
    if args.all_songs:
        targets = sorted(args.all_songs.glob("*/*.txt"))
    elif args.path:
        targets = [args.path]
    else:
        ap.error("Provide a chart path or --all-songs <Songs dir>")

    total_changed = 0
    rewritten = 0
    for t in targets:
        n, wrote = clean_file(t, args.threshold)
        total_changed += n
        rewritten += int(wrote)
        if n:
            print(f"{t}: {n} notes folded back toward phrase median")
        elif wrote:
            print(f"{t}: line endings repaired")
        else:
            print(f"{t}: already clean")
    print(f"\nDone. {total_changed} notes adjusted, {rewritten} file(s) rewritten, "
          f"{len(targets)} checked.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
