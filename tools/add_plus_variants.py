#!/usr/bin/env python3
"""One-off: add the missing плюс (with-vocal) variant to songs that were
already converted before make_chart.py grew that feature.

Doesn't touch UltraSinger or re-run any ML -- just copies the original
audio from singer/incoming/ next to the existing минус chart and writes a
second .txt pointing at it, using the exact same helper make_chart.py now
calls automatically for every new import. Safe to re-run: skips a song if
its плюс .txt already exists.

Run once:
    .venv\\Scripts\\python.exe tools\\add_plus_variants.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))

from make_chart import write_plus_variant  # noqa: E402
from batch_import import SONGS, INCOMING, OUTPUT_DIR, safe_name  # noqa: E402


def main() -> int:
    added = 0
    skipped = 0
    missing = 0
    for filename, artist, title in SONGS:
        audio_path = INCOMING / filename
        target_dir = OUTPUT_DIR / f"{safe_name(artist)} - {safe_name(title)}"
        minus_txt = target_dir / f"{safe_name(artist)} - {safe_name(title)}.txt"
        plus_txt = minus_txt.with_name(f"{minus_txt.stem} (плюс){minus_txt.suffix}")

        if plus_txt.exists():
            print(f"[SKIP] {artist} - {title}: плюс already present")
            skipped += 1
            continue
        if not minus_txt.exists():
            print(f"[SKIP] {artist} - {title}: минус chart not found, nothing to base плюс on")
            missing += 1
            continue
        if not audio_path.exists():
            print(f"[SKIP] {artist} - {title}: original audio {audio_path} not found")
            missing += 1
            continue

        args = argparse.Namespace(audio=audio_path)
        write_plus_variant(minus_txt, target_dir, args)
        print(f"[OK]   {artist} - {title}: added плюс variant")
        added += 1

    print(f"\nDone. {added} added, {skipped} already had it, {missing} could not be matched.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
