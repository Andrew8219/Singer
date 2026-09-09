"""Trace persistence: NPZ arrays and optional WAV audio (Req 21).

Stores per-frame F0 traces as compressed NumPy archives (.npz) with
metadata, and optionally the audio waveform as 16 kHz mono float32 WAV.

**Loss documentation:**

- ``confidence`` is quantized from [0,1] float to uint8 via
  ``round(confidence * 255)``.  This gives a step of 1/255 ≈ 0.0039.
  The threshold ``voicing.min_confidence = 0.5`` maps to exactly 127.5,
  which rounds to 128.  A value that passes the threshold before
  writing must pass it after reading (within ±1/255).
- ``f0_hz`` is stored as float16.  For frequencies up to 1200 Hz the
  precision is ≤ 0.5 Hz (~1 cent at the upper end).  This is an
  **intentional loss**: float16 has ~3 significant decimal digits and
  cannot represent frequencies above 2048 Hz with 1-Hz precision.
- ``rms_db`` can be ``-inf`` (silence).  float16 preserves infinity;
  ``-inf`` is NOT converted to NaN on round-trip.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

try:
    import soundfile as sf
    _HAS_SOUNDFILE = True
except ImportError:
    _HAS_SOUNDFILE = False


# ---------------------------------------------------------------------------
# Confidence quantization
# ---------------------------------------------------------------------------

def _quantize_confidence(confidence: float) -> int:
    """Quantize confidence [0,1] to uint8 via round(c * 255).

    Step size: 1/255 ≈ 0.0039.
    Threshold voicing.min_confidence=0.5 → round(0.5 * 255) = 128.
    Values ≥ 0.5 will round to ≥ 128, so they still pass the threshold.
    """
    return int(round(confidence * 255))


def _dequantize_confidence(q: int) -> float:
    """Restore confidence from uint8 quantization."""
    return q / 255.0


# ---------------------------------------------------------------------------
# Trace writing
# ---------------------------------------------------------------------------

def save_trace(
    trace_path: str | Path,
    *,
    f0_hz: np.ndarray,
    confidence: np.ndarray,
    rms_db: np.ndarray,
    voiced: np.ndarray,
    timestamps_ms: np.ndarray,
    backend: str,
    hop_ms: float,
    sample_rate: int,
    chart_hash: str,
    config_hash: str,
) -> str:
    """Save a trace as .npz with metadata.

    Parameters
    ----------
    trace_path : path-like
        Destination file path (should end in ``.npz``).
    f0_hz : ndarray
        Fundamental frequency per frame in Hz.
    confidence : ndarray
        Raw confidence per frame in [0, 1].
    rms_db : ndarray
        RMS level in dBFS per frame.  May contain ``-inf``.
    voiced : ndarray
        Boolean voicing decision per frame.
    timestamps_ms : ndarray
        Frame centre times in milliseconds.
    backend : str
        Pitch backend name.
    hop_ms : float
        Frame spacing in ms.
    sample_rate : int
        Audio sample rate.
    chart_hash : str
        Chart content hash for dedup.
    config_hash : str
        Config provenance hash.

    Returns
    -------
    str
        The path that was written (same as ``trace_path``).
    """
    path = Path(trace_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Quantize confidence to uint8
    conf_q = np.array(
        [_quantize_confidence(c) for c in confidence], dtype=np.uint8
    )

    # Convert arrays to the specified dtypes
    f0_hz_f16 = f0_hz.astype(np.float16)
    rms_db_f16 = rms_db.astype(np.float16)
    voiced_bool = voiced.astype(bool)
    timestamps_f32 = timestamps_ms.astype(np.float32)

    np.savez(
        path,
        f0_hz=f0_hz_f16,
        confidence=conf_q,
        rms_db=rms_db_f16,
        voiced=voiced_bool,
        timestamps_ms=timestamps_f32,
        backend=backend,
        hop_ms=hop_ms,
        sample_rate=sample_rate,
        chart_hash=chart_hash,
        config_hash=config_hash,
    )
    return str(path)


def load_trace(trace_path: str | Path) -> dict[str, Any]:
    """Load a trace from .npz.

    Returns a dict with keys: f0_hz, confidence, rms_db, voiced,
    timestamps_ms, and metadata.  float16 arrays are cast back to float64
    for downstream use.

    Note: confidence is returned as the quantized uint8 values divided
    by 255 (float64), so round-trip fidelity is within 1/255 of the
    original.
    """
    path = Path(trace_path)
    data = np.load(path, allow_pickle=False)

    return {
        "f0_hz": np.asarray(data["f0_hz"], dtype=np.float64),
        "confidence": np.asarray(data["confidence"], dtype=np.float64) / 255.0,
        "rms_db": np.asarray(data["rms_db"], dtype=np.float64),
        "voiced": np.asarray(data["voiced"], dtype=bool),
        "timestamps_ms": np.asarray(data["timestamps_ms"], dtype=np.float64),
        "backend": str(data["backend"]),
        "hop_ms": float(data["hop_ms"]),
        "sample_rate": int(data["sample_rate"]),
        "chart_hash": str(data["chart_hash"]),
        "config_hash": str(data["config_hash"]),
    }


# ---------------------------------------------------------------------------
# Filename helper
# ---------------------------------------------------------------------------

def make_trace_filename(
    chart_hash: str, started_at: str, trace_index: int = 0
) -> str:
    """Build a unique trace filename containing chart_hash and timestamp.

    Filename format: ``{chart_hash}_{started_at}_{index:04d}.npz``
    The timestamp uses ISO-8601 with colons replaced by dashes
    to avoid filesystem issues on Windows.
    """
    safe_at = started_at.replace(":", "-").replace("+", "Z_")
    return f"{chart_hash}_{safe_at}_{trace_index:04d}.npz"


# ---------------------------------------------------------------------------
# WAV audio
# ---------------------------------------------------------------------------

def save_audio(
    audio_path: str | Path,
    audio: np.ndarray,
    sample_rate: int = 16000,
) -> str:
    """Save audio as 16 kHz mono float32 WAV.

    Parameters
    ----------
    audio_path : path-like
        Destination file path (should end in ``.wav``).
    audio : ndarray
        Mono audio waveform.
    sample_rate : int
        Target sample rate (default 16000).

    Returns
    -------
    str
        The path that was written.
    """
    if not _HAS_SOUNDFILE:
        raise RuntimeError(
            "soundfile is required for WAV writing. "
            "Install with: pip install soundfile"
        )
    path = Path(audio_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    audio_f32 = np.asarray(audio, dtype=np.float32)
    sf.write(str(path), audio_f32, sample_rate)
    return str(path)
