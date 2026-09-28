#!/usr/bin/env python3
"""Task 21C: octave-conflict benchmark on REAL vocals (YIN vs SwiftF0).

Narrow question, not "which backend is better overall":
    on frames where YIN and SwiftF0 disagree by about one or two octaves
    (1200 / 2400 cents +/- tolerance), which one is right on a real voice?

Ground truth is the note the singer INTENDED, taken from the file name
(the octave of an intended sustained note is known for sure — exactly what
an octave metric needs).  Record with tools/record_notes.py, or put your
own WAVs in the folder:

    recordings/
        A3_tishina_1.wav        <note>_<condition>[_anything].wav
        A3_minus_1.wav          one sustained note per file, or
        labels.csv              optional: file,start_ms,end_ms,note
                                (several notes in one file, e.g. a scale)

Conditions are free-form words (tishina = quiet room, minus = backing track
playing from the speakers, ...); results are grouped by them.  The
first/last `--edge-ms` of every note are skipped (onsets are not the
question here).

Output: a table per condition and backend (voiced frames, octave-error
rate, in-octave MAE, jitter), the conflict table (YIN right / SwiftF0 right
/ both wrong), a report.md, and every conflict frame with its 64 ms of
audio in benchmarks/<timestamp>/octave_conflicts/ — the data task 21D
must test HPS/SHS on, instead of new guesses.

SwiftF0 needs onnxruntime and the model file (~/.cache/singer/models,
config models.swiftf0_onnx); if either is missing the run still reports
YIN alone and says so — nothing is downloaded (Req 6.6).

Run with Singer's venv from the repo root:
    .venv\\Scripts\\python.exe tools\\octave_bench.py --recordings recordings
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

SR = 16000  # math constant: pipeline-wide pitch analysis rate
_NOTE_RE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d)$")
_SEMITONE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def note_to_midi(name: str) -> int:
    """'A4' -> 69, 'C#3' -> 49, 'Db3' -> 49 (scientific pitch notation)."""
    m = _NOTE_RE.match(name.strip())
    if not m:
        raise ValueError(f"not a note name: {name!r} (expected e.g. A3, C#4, Eb2)")
    letter, acc, octave = m.group(1).upper(), m.group(2), int(m.group(3))
    semi = _SEMITONE[letter] + (1 if acc == "#" else -1 if acc == "b" else 0)
    return 12 * (octave + 1) + semi


@dataclass
class Segment:
    path: Path
    start_ms: float | None  # None = whole file
    end_ms: float | None
    midi: int
    condition: str


def parse_stem(stem: str) -> tuple[int, str]:
    """'A3_tishina_1' -> (57, 'tishina'); condition defaults to 'unknown'."""
    parts = stem.split("_")
    midi = note_to_midi(parts[0])
    condition = parts[1] if len(parts) > 1 and parts[1] else "unknown"
    return midi, condition


def load_segments(folder: Path) -> list[Segment]:
    """Segments from labels.csv (if present) plus <note>_<cond>*.wav files."""
    segs: list[Segment] = []
    labelled: set[str] = set()
    csv_path = folder / "labels.csv"
    if csv_path.exists():
        with csv_path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                p = folder / row["file"]
                labelled.add(p.name)
                parts = p.stem.split("_")
                cond = row.get("condition") or (parts[1] if len(parts) > 1 else "unknown")
                segs.append(Segment(
                    path=p, start_ms=float(row["start_ms"]), end_ms=float(row["end_ms"]),
                    midi=note_to_midi(row["note"]), condition=cond,
                ))
    for p in sorted(folder.glob("*.wav")):
        if p.name in labelled:
            continue
        try:
            midi, cond = parse_stem(p.stem)
        except ValueError:
            print(f"skip {p.name}: name does not start with a note (A3_...)")
            continue
        segs.append(Segment(p, None, None, midi, cond))
    return segs


def load_audio_16k(path: Path) -> np.ndarray:
    """Mono float32 at 16 kHz via the project's own StreamResampler."""
    import soundfile as sf
    from singer.audio.input import StreamResampler

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1).astype(np.float32)
    if int(sr) == SR:
        return mono
    return StreamResampler(int(sr), SR).process(mono)


# ---- per-frame analysis ----------------------------------------------------

@dataclass
class Track:
    """Voiced frames of one backend inside one note: times and midi."""
    times: np.ndarray
    midi: np.ndarray
    hz: np.ndarray


def frames_to_track(frames, t0: float, t1: float, min_conf: float) -> Track:
    t, m, h = [], [], []
    for f in frames:
        if not (t0 <= f.song_time_ms <= t1):
            continue
        if f.f0_hz <= 0 or f.confidence < min_conf:
            continue
        t.append(f.song_time_ms)
        h.append(f.f0_hz)
        m.append(69.0 + 12.0 * math.log2(f.f0_hz / 440.0))
    return Track(np.asarray(t), np.asarray(m), np.asarray(h))


def octave_index(err_semitones: np.ndarray) -> np.ndarray:
    """Nearest whole-octave offset of an error (0 = right octave)."""
    return np.round(np.asarray(err_semitones) / 12.0).astype(int)


@dataclass
class BackendStats:
    voiced: int = 0
    octave_errors: int = 0
    abs_in_octave_cents: list[float] = field(default_factory=list)
    jitter_cents: list[float] = field(default_factory=list)

    def add(self, track: Track, truth_midi: int) -> None:
        if track.midi.size == 0:
            return
        err = track.midi - truth_midi
        k = octave_index(err)
        self.voiced += int(err.size)
        self.octave_errors += int(np.count_nonzero(k))
        self.abs_in_octave_cents.extend((100.0 * np.abs(err - 12 * k)).tolist())
        if track.midi.size > 1:
            self.jitter_cents.extend((100.0 * np.abs(np.diff(track.midi))).tolist())

    def row(self) -> dict:
        v = self.voiced
        return {
            "voiced": v,
            "octave_err_pct": 100.0 * self.octave_errors / v if v else float("nan"),
            "mae_cents": float(np.mean(self.abs_in_octave_cents)) if v else float("nan"),
            "jitter_cents": float(np.median(self.jitter_cents)) if self.jitter_cents else float("nan"),
        }


def match_frames(a: np.ndarray, b: np.ndarray, tol_ms: float) -> list[tuple[int, int]]:
    """Pair each time in ``a`` with the nearest time in ``b`` within tol."""
    if a.size == 0 or b.size == 0:
        return []
    idx = np.searchsorted(b, a)
    pairs = []
    for i, j in enumerate(idx):
        best = None
        for jj in (j - 1, j):
            if 0 <= jj < b.size:
                d = abs(b[jj] - a[i])
                if d <= tol_ms and (best is None or d < best[1]):
                    best = (jj, d)
        if best is not None:
            pairs.append((i, best[0]))
    return pairs


@dataclass
class ConflictStats:
    matched: int = 0
    conflicts: int = 0
    yin_right: int = 0
    swift_right: int = 0
    both_wrong: int = 0
    rows: list[dict] = field(default_factory=list)


def find_conflicts(yin: Track, swift: Track, truth_midi: int, tol_cents: float,
                   match_ms: float) -> tuple[int, list[dict]]:
    """Matched frame count and the octave-conflict rows.

    Conflict: |YIN - SwiftF0| is within tol_cents of 1200 or 2400 cents.
    A backend is "right" when its nearest octave to the truth is 0.
    """
    pairs = match_frames(yin.times, swift.times, match_ms)
    rows = []
    for i, j in pairs:
        d = 100.0 * (yin.midi[i] - swift.midi[j])
        k = round(d / 1200.0)
        if k == 0 or abs(k) > 2 or abs(d - 1200.0 * k) > tol_cents:
            continue
        rows.append({
            "t_ms": float(yin.times[i]),
            "yin_hz": float(yin.hz[i]),
            "swift_hz": float(swift.hz[j]),
            "truth_midi": int(truth_midi),
            "yin_right": bool(octave_index(yin.midi[i] - truth_midi) == 0),
            "swift_right": bool(octave_index(swift.midi[j] - truth_midi) == 0),
        })
    return len(pairs), rows


# ---- run -------------------------------------------------------------------

def _make_backends(config: dict):
    from singer.pitch.backend_yin import YinBackend
    from singer.pitch.backend_extra import Swiftf0OnnxBackend

    yin = YinBackend(config)
    swift = Swiftf0OnnxBackend(config)
    avail = swift.availability()
    if not avail.available:
        print(f"SwiftF0 unavailable: {avail.reason}\n-> YIN-only report "
              "(conflict table needs both backends).")
        swift = None
    return yin, swift


def run(folder: Path, out_dir: Path, *, edge_ms: float, tol_cents: float,
        match_ms: float, config: dict, backends=None) -> dict:
    """Analyse every segment; returns the per-condition summary dict."""
    yin, swift = backends if backends is not None else _make_backends(config)
    min_conf = float(config["voicing"]["min_confidence"])
    segs = load_segments(folder)
    if not segs:
        raise SystemExit(f"no recordings in {folder} (see the docstring for names)")
    per_cond: dict[str, dict] = {}
    conflict_dir = out_dir / "octave_conflicts"
    audio_cache: dict[Path, np.ndarray] = {}
    for seg in segs:
        if seg.path not in audio_cache:
            audio_cache[seg.path] = load_audio_16k(seg.path)
        audio = audio_cache[seg.path]
        dur_ms = 1000.0 * audio.size / SR
        t0 = (seg.start_ms or 0.0) + edge_ms
        t1 = (seg.end_ms if seg.end_ms is not None else dur_ms) - edge_ms
        if t1 <= t0:
            print(f"skip {seg.path.name}: shorter than 2 x edge ({edge_ms} ms)")
            continue
        c = per_cond.setdefault(seg.condition, {
            "yin": BackendStats(), "swift": BackendStats(), "conf": ConflictStats(),
            "files": 0,
        })
        c["files"] += 1
        yt = frames_to_track(yin.process_block(audio, 0.0), t0, t1, min_conf)
        c["yin"].add(yt, seg.midi)
        if swift is None:
            continue
        st = frames_to_track(swift.process_block(audio, 0.0), t0, t1, min_conf)
        c["swift"].add(st, seg.midi)
        matched, rows = find_conflicts(yt, st, seg.midi, tol_cents, match_ms)
        cs: ConflictStats = c["conf"]
        cs.matched += matched
        for r in rows:
            cs.conflicts += 1
            cs.yin_right += r["yin_right"] and not r["swift_right"]
            cs.swift_right += r["swift_right"] and not r["yin_right"]
            cs.both_wrong += (not r["yin_right"]) and (not r["swift_right"])
            r["file"] = seg.path.name
            r["condition"] = seg.condition
            centre = int(round(r["t_ms"] * SR / 1000.0))
            lo, hi = max(0, centre - 512), min(audio.size, centre + 512)  # math constant: 1024 samples = 64 ms window
            r["audio"] = audio[lo:hi].copy()
            cs.rows.append(r)
    if any(c["conf"].rows for c in per_cond.values()):
        conflict_dir.mkdir(parents=True, exist_ok=True)
        for cond, c in per_cond.items():
            rows = c["conf"].rows
            if not rows:
                continue
            np.savez_compressed(
                conflict_dir / f"{cond}.npz",
                t_ms=np.array([r["t_ms"] for r in rows]),
                yin_hz=np.array([r["yin_hz"] for r in rows]),
                swift_hz=np.array([r["swift_hz"] for r in rows]),
                truth_midi=np.array([r["truth_midi"] for r in rows]),
                source_file=np.array([r["file"] for r in rows]),
                audio=np.array([np.pad(r["audio"], (0, 1024 - r["audio"].size)) for r in rows],
                               dtype=np.float32),
                sample_rate=SR,
            )
    return per_cond


def format_report(per_cond: dict, swift_available: bool) -> str:
    lines = ["# Octave-conflict benchmark (task 21C)", ""]
    lines.append("| condition | backend | files | voiced | octave err % | in-octave MAE c | jitter c |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for cond, c in sorted(per_cond.items()):
        for name in ("yin", "swift"):
            if name == "swift" and not swift_available:
                continue
            r = c[name].row()
            lines.append(
                f"| {cond} | {name} | {c['files']} | {r['voiced']} | "
                f"{r['octave_err_pct']:.1f} | {r['mae_cents']:.1f} | {r['jitter_cents']:.1f} |")
    lines.append("")
    if not swift_available:
        lines.append("SwiftF0 unavailable: no conflict table (see the run log).")
        return "\n".join(lines) + "\n"
    lines.append("## Frames where YIN and SwiftF0 disagree by ~1-2 octaves")
    lines.append("")
    lines.append("| condition | matched frames | conflicts | % | YIN right | SwiftF0 right | both wrong |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for cond, c in sorted(per_cond.items()):
        cs: ConflictStats = c["conf"]
        pct = 100.0 * cs.conflicts / cs.matched if cs.matched else float("nan")
        lines.append(f"| {cond} | {cs.matched} | {cs.conflicts} | {pct:.2f} | "
                     f"{cs.yin_right} | {cs.swift_right} | {cs.both_wrong} |")
    lines.append("")
    lines.append("Conflict frames with 64 ms of audio: octave_conflicts/<condition>.npz "
                 "(input for task 21D).")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--recordings", type=Path, default=REPO / "recordings")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: benchmarks/<timestamp>")
    ap.add_argument("--edge-ms", type=float, default=150.0,
                    help="skip this much at the start/end of every note")
    ap.add_argument("--tol-cents", type=float, default=50.0,
                    help="how close to 1200/2400 c counts as an octave conflict")
    ap.add_argument("--match-ms", type=float, default=8.0,
                    help="max time distance when pairing YIN and SwiftF0 frames")
    args = ap.parse_args()

    from singer.config.store import ConfigStore
    config = ConfigStore().default
    out = args.out or REPO / "benchmarks" / (
        _dt.datetime.now().strftime("%Y%m%d-%H%M%S") + "-octave")
    out.mkdir(parents=True, exist_ok=True)
    backends = _make_backends(config)
    per_cond = run(args.recordings, out, edge_ms=args.edge_ms, tol_cents=args.tol_cents,
                   match_ms=args.match_ms, config=config, backends=backends)
    report = format_report(per_cond, backends[1] is not None)
    (out / "report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
