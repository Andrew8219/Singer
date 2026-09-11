"""Octave-slip statistics: NPZ trace or synthetic voice + noise.

Answers "the tracker jumps" with numbers: fraction of voiced frames
sitting 11-13 semitones off their neighbourhood median, run-length
histogram of those slips, and what the offline / streaming correctors
do about them.

Usage:
    .venv/Scripts/python.exe tools/diag_octaves.py --synth
    .venv/Scripts/python.exe tools/diag_octaves.py --trace ~/.singer/traces/take_*.npz
"""

from __future__ import annotations

import argparse
import math
import sys

import numpy as np


def _to_midi(f_hz: np.ndarray) -> np.ndarray:
    out = np.full(f_hz.shape, np.nan, dtype=np.float64)
    pos = f_hz > 0.0
    out[pos] = 69.0 + 12.0 * np.log2(f_hz[pos] / 440.0)
    return out


def slip_runs(midi: np.ndarray, width: int = 2) -> list[int]:
    """Lengths of consecutive runs where each frame is 11-13 st off."""
    n = midi.size
    bad = np.zeros(n, dtype=bool)
    for i in range(n):
        if np.isnan(midi[i]):
            continue
        lo = max(0, i - width)
        hi = min(n, i + width + 1)
        neigh = np.concatenate([midi[lo:i], midi[i + 1:hi]])
        finite = neigh[np.isfinite(neigh)]
        if finite.size == 0:
            continue
        if 11.0 <= abs(midi[i] - float(np.median(finite))) <= 13.0:
            bad[i] = True
    runs: list[int] = []
    cur = 0
    for b in bad:
        if b:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    return runs


def report(tag: str, f0: np.ndarray, voiced: np.ndarray) -> None:
    midi = _to_midi(np.where(voiced, f0, 0.0))
    n_voiced = int(voiced.sum())
    if n_voiced == 0:
        print(f"{tag}: no voiced frames")
        return
    runs = slip_runs(midi)
    slipped = sum(runs)
    hist: dict[int, int] = {}
    for r in runs:
        hist[r] = hist.get(r, 0) + 1
    top = sorted(hist.items(), key=lambda kv: -kv[1])[:6]
    print(
        f"{tag}: voiced={n_voiced} slipped={slipped} "
        f"({100.0 * slipped / n_voiced:.1f}%) runs~{dict(top)} "
        f"maxrun={max(runs) if runs else 0}"
    )


def synth_voice(dur_s: float, f0: float, snr_db: float | None, sr: int = 16000,
                seed: int = 7) -> np.ndarray:
    """Harmonics 1..8 (1/n) with 5.5 Hz / 60 c vibrato + white noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur_s * sr), dtype=np.float64) / sr
    vib = 30.0 * np.sin(2.0 * np.pi * 5.5 * t)  # cents, ±30 = 60 peak-to-peak
    inst = f0 * 2.0 ** (vib / 1200.0)
    phase = 2.0 * np.pi * np.cumsum(inst) / sr
    y = np.zeros_like(t)
    for h in range(1, 9):
        y += np.sin(phase * h + h) / h
    y /= np.max(np.abs(y))
    if snr_db is None:
        return (0.5 * y).astype(np.float32)
    sig_power = float(np.mean(y ** 2))
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    y = y + rng.normal(0.0, math.sqrt(noise_power), size=y.shape)
    peak = float(np.max(np.abs(y)))
    return (0.5 * y / peak).astype(np.float32)


def run_synth() -> None:
    from singer.config.store import ConfigStore
    from singer.pitch import YinBackend
    from singer.pitch.base import PitchFrame
    from singer.pitch.postprocess import (
        OctaveCorrector,
        StreamingOctaveCorrector,
        VoicingGate,
    )

    cfg = ConfigStore().default
    for snr in (None, 20.0, 10.0, 5.0):
        y = synth_voice(3.0, 440.0, snr)
        be = YinBackend(cfg)
        be.reset()
        frames = be.process_block(y, 0.0)
        VoicingGate(cfg, hop_ms=be.hop_ms)(frames)
        f0 = np.array([f.f0_hz for f in frames])
        voiced = np.array([bool(f.voiced) for f in frames])
        tag = "clean" if snr is None else f"SNR {snr:.0f} dB"
        report(f"raw       {tag}", f0, voiced)
        # Offline correction on the same frames.
        fixed = np.array(OctaveCorrector(cfg).correct(frames))
        report(f"corrected {tag}", fixed, voiced)
        # Streaming correction, causal order.
        sc = StreamingOctaveCorrector(cfg)
        sc.reset()
        stream = [v for fr in frames for v in sc.push(fr)] + sc.flush()
        report(f"streaming {tag}", np.array(stream), voiced)


def run_trace(path: str) -> None:
    from singer.storage.traces import load_trace

    tr = load_trace(path)
    f0 = np.asarray(tr["f0_hz"], dtype=np.float64)
    voiced = np.asarray(tr["voiced"], dtype=bool)
    print(f"{path}: {len(f0)} frames, backend={tr.get('backend')}")
    report("trace", f0, voiced)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", action="store_true")
    ap.add_argument("--trace", default=None)
    args = ap.parse_args(argv)
    if args.trace:
        run_trace(args.trace)
    else:
        run_synth()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
