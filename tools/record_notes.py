#!/usr/bin/env python3
"""Record labelled sustained notes for tools/octave_bench.py (task 21C).

For every note: a short reference tone plays, then you sing that note
(in THAT octave) for a few seconds.  Files are saved as
<note>_<condition>_<take>.wav, which is exactly the label octave_bench.py
reads: the intended note is the ground truth.

Two conditions matter for the octave question:
    --condition tishina               quiet room, nothing playing
    --condition minus --backing X.mp3 the backing track plays from the
                                      speakers WHILE you sing (real karaoke
                                      noise: pitched music leaking into
                                      the mic, not white noise)

Pick notes you can hold comfortably; cover your low and high range.
Examples (run from the repo root with Singer's venv):
    .venv\\Scripts\\python.exe tools\\record_notes.py --notes "A2 C3 E3 A3 C4 E4" --condition tishina
    .venv\\Scripts\\python.exe tools\\record_notes.py --notes "A2 C3 E3 A3 C4 E4" --condition minus --backing celyjj_mir

--backing takes a path OR a piece of the audio file name, searched under
Songs/ (the minus track, "[Karaoke]", is preferred).  Use a Latin piece of
the file name: the console can drop Cyrillic letters from a pasted path
("Целый" arrived as "елый" once, and the file was "not found").
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO))

from octave_bench import note_to_midi  # noqa: E402

RATE = 48000  # math constant: capture rate of the app's input path


def reference_tone(midi: int, seconds: float, rate: int = RATE) -> np.ndarray:
    """Soft harmonic tone (1/n partials) so the octave is unambiguous."""
    f0 = 440.0 * 2.0 ** ((midi - 69) / 12.0)
    t = np.arange(int(seconds * rate)) / rate
    y = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 5) if f0 * k < rate / 2)
    env = np.minimum(1.0, np.minimum(t / 0.05, (seconds - t) / 0.1))
    return (0.2 * y / np.max(np.abs(y)) * env).astype(np.float32)


def find_backing(arg: str, songs_dir: Path = REPO / "Songs") -> Path:
    """A backing-track path, or one file under Songs/ whose name contains arg.

    Karaoke (minus) tracks win over others; ambiguity is an error listing
    the candidates instead of a silent guess.
    """
    p = Path(arg)
    if p.is_file():
        return p
    needle = arg.lower()
    found = [f for f in songs_dir.rglob("*")
             if f.is_file() and f.suffix.lower() in (".mp3", ".wav", ".ogg", ".flac")
             and needle in f.name.lower()]
    minus = [f for f in found if "karaoke" in f.name.lower() or "минус" in f.name.lower()]
    pick = minus or found
    if len(pick) == 1:
        return pick[0]
    if not pick:
        raise SystemExit(
            f"--backing: no file {arg!r}, and nothing under {songs_dir} has "
            f"{arg!r} in its name. Try a Latin piece of the file name, e.g. celyjj_mir.")
    names = "\n  ".join(str(f.relative_to(songs_dir)) for f in pick[:10])
    raise SystemExit(f"--backing {arg!r} matches several files, be more specific:\n  {names}")


def out_name(note: str, condition: str, take: int) -> str:
    return f"{note}_{condition}_{take}.wav"


def main() -> int:
    ap = argparse.ArgumentParser(description="Record labelled notes for octave_bench.py")
    ap.add_argument("--notes", required=True, help='space separated, e.g. "A2 C3 E3 A3"')
    ap.add_argument("--condition", required=True, help="tishina / minus / ...")
    ap.add_argument("--seconds", type=float, default=3.0, help="sung length per note")
    ap.add_argument("--take", type=int, default=1)
    ap.add_argument("--out", type=Path, default=REPO / "recordings")
    ap.add_argument("--backing", default=None,
                    help="audio to play from the speakers while you sing: a path, "
                         "or part of a file name under Songs/ (e.g. celyjj_mir)")
    ap.add_argument("--no-tone", action="store_true", help="skip the reference tone")
    args = ap.parse_args()

    import sounddevice as sd
    import soundfile as sf

    notes = args.notes.split()
    for n in notes:
        note_to_midi(n)  # fail early on a typo
    args.out.mkdir(parents=True, exist_ok=True)

    backing = None
    if args.backing is not None:
        from singer.audio.player import resample_audio
        backing_path = find_backing(args.backing)
        print(f"backing: {backing_path}")
        data, sr = sf.read(str(backing_path), dtype="float32", always_2d=True)
        backing = resample_audio(data, int(sr), RATE) if int(sr) != RATE else data
        cursor = int(30 * RATE)  # start inside the song, not in its intro
    n_rec = int(args.seconds * RATE)

    for note in notes:
        midi = note_to_midi(note)
        print(f"\n== {note} ({440.0 * 2 ** ((midi - 69) / 12):.1f} Hz)")
        if not args.no_tone:
            print("   reference tone...")
            sd.play(reference_tone(midi, 1.0), RATE)
            sd.wait()
        for k in (3, 2, 1):
            print(f"   {k}...", end=" ", flush=True)
            time.sleep(0.5)
        print("SING")
        if backing is not None:
            seg = backing[cursor:cursor + n_rec]
            if seg.shape[0] < n_rec:
                cursor = 0
                seg = backing[:n_rec]
            cursor += n_rec
            rec = sd.playrec(seg, RATE, channels=1, dtype="float32")
        else:
            rec = sd.rec(n_rec, RATE, channels=1, dtype="float32")
        sd.wait()
        path = args.out / out_name(note, args.condition, args.take)
        sf.write(str(path), rec, RATE, subtype="FLOAT")
        peak = float(np.max(np.abs(rec))) if rec.size else 0.0
        warn = "  <- very quiet, check the mic" if peak < 0.02 else ""
        print(f"   saved {path.name} (peak {peak:.2f}){warn}")
    print(f"\nDone. Now: .venv\\Scripts\\python.exe tools\\octave_bench.py --recordings {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
