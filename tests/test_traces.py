"""Tests for singer.storage.traces — NPZ and WAV persistence (Req 21).

Covers:
    Property 10: round-trip f0_hz in cents, confidence ≤ 1/255,
                  voiced bitwise exact, timestamps_ms exact.
    Edge values: f0=0, confidence=0.0 and 1.0, rms_db=-inf, empty arrays.
    Confidence boundary: voicing.min_confidence=0.5 → round(0.5*255)=128.
    Float16 awareness: documented loss in docstring, ≤ 2 cents round-trip.
    Filename contains chart_hash and time to avoid collisions.
    Metadata round-trip.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from singer.storage.traces import (
    _dequantize_confidence,
    _quantize_confidence,
    load_trace,
    make_trace_filename,
    save_trace,
)

HOP_MS = 10.0
EXPECTED_HZ = 440.0
SAMPLE_RATE = 16000


# ---------------------------------------------------------------------------
# 1. Confidence quantization
# ---------------------------------------------------------------------------

def test_confidence_quantization_formula():
    """round(confidence * 255) gives the documented formula."""
    assert _quantize_confidence(0.0) == 0
    assert _quantize_confidence(1.0) == 255
    assert _quantize_confidence(0.5) == 128
    assert _quantize_confidence(0.0039) == 1
    # round(0.999 * 255) = round(254.745) = 255


def test_confidence_boundary_voicing_threshold():
    """After round-trip, confidence ≥ 0.5 still passes the threshold.

    voicing.min_confidence = 0.5.  round(0.5 * 255) = 128.
    Dequantized: 128/255 ≈ 0.50196... ≥ 0.5 ✓
    """
    c = 0.5
    q = _quantize_confidence(c)
    c_restored = _dequantize_confidence(q)
    assert c_restored >= 0.5, (
        f"restored {c_restored:.5f} must be ≥ 0.5"
    )


def test_confidence_roundtrip_error_bound():
    """|original - restored| ≤ 1/255 for any confidence."""
    for c in [0.0, 0.001, 0.0039, 0.1, 0.5, 0.75, 0.9, 0.999, 1.0]:
        q = _quantize_confidence(c)
        c_restored = _dequantize_confidence(q)
        assert abs(c - c_restored) <= 1.0 / 255.0 + 1e-12


# ---------------------------------------------------------------------------
# 2. Round-trip Property 10
# ---------------------------------------------------------------------------

def _save_and_load(
    f0: np.ndarray, conf: np.ndarray, rms: np.ndarray,
    voiced: np.ndarray, ts: np.ndarray,
    tmp_path: Path,
) -> dict:
    """Helper: save to temp file, load back."""
    tmp = tmp_path / f"test_{id(f0)}.npz"
    save_trace(tmp, f0_hz=f0, confidence=conf, rms_db=rms,
               voiced=voiced, timestamps_ms=ts,
               backend="yin", hop_ms=HOP_MS, sample_rate=SAMPLE_RATE,
               chart_hash="chart1", config_hash="cfg1")
    return load_trace(tmp)


def test_roundtrip_f0_hz_in_cents(tmp_path):
    """f0_hz round-trip accuracy ≤ 2 cents for f0 ≤ 1200 Hz."""
    n = 50
    f0 = np.linspace(65, 1200, n)
    conf = np.full(n, 0.9)
    rms = np.full(n, -20.0)
    voiced = np.full(n, True)
    ts = np.arange(n) * HOP_MS

    loaded = _save_and_load(f0, conf, rms, voiced, ts, tmp_path)
    f0_loaded = loaded["f0_hz"]

    err_cents = 1200.0 * np.abs(np.log2(f0_loaded / f0))
    max_err = np.max(err_cents)
    assert max_err <= 2.0, (
        f"max f0 error {max_err:.2f} cents > 2 cents"
    )


def test_f0_hz_dtype_is_float64(tmp_path):
    """load_trace must return f0_hz as float64 for downstream code.

    The spec says float16 is used for storage efficiency, but the
    in-memory representation must be float64 to preserve precision
    for calculations like error_cents.
    """
    n = 5
    tmp = tmp_path / "test_f0_dtype.npz"
    save_trace(tmp, f0_hz=np.arange(n, dtype=np.float64),
               confidence=np.full(n, 0.9), rms_db=np.full(n, -20.0),
               voiced=np.full(n, True), timestamps_ms=np.arange(n) * HOP_MS,
               backend="yin", hop_ms=HOP_MS, sample_rate=SAMPLE_RATE,
               chart_hash="chart1", config_hash="cfg1")
    loaded = load_trace(tmp)
    assert loaded["f0_hz"].dtype == np.float64, (
        "f0_hz must be float64 after load"
    )


def test_roundtrip_confidence(tmp_path):
    """Confidence round-trip error ≤ 1/255."""
    n = 20
    conf = np.array([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0] * 3, dtype=np.float64)[:n]
    ts = np.arange(n) * HOP_MS

    loaded = _save_and_load(
        np.full(n, 440.0), conf, np.full(n, -20.0),
        np.full(n, True), ts, tmp_path,
    )
    restored = loaded["confidence"]
    err = np.abs(conf - restored)
    max_err = np.max(err)
    assert max_err <= 1.0 / 255.0 + 1e-12


def test_roundtrip_voiced_bitwise_exact(tmp_path):
    """Voiced array must be exactly preserved (bool)."""
    n = 100
    voiced = np.zeros(n, dtype=bool)
    voiced[::3] = True
    ts = np.arange(n) * HOP_MS

    loaded = _save_and_load(
        np.full(n, 440.0), np.full(n, 0.9), np.full(n, -20.0),
        voiced, ts, tmp_path,
    )
    assert np.array_equal(loaded["voiced"], voiced), (
        "voiced must be bitwise identical after round-trip"
    )


def test_roundtrip_timestamps_ms(tmp_path):
    """timestamps_ms must be preserved (float32 has enough range)."""
    n = 1000
    ts = np.arange(n) * HOP_MS

    loaded = _save_and_load(
        np.full(n, 440.0), np.full(n, 0.9), np.full(n, -20.0),
        np.full(n, True), ts, tmp_path,
    )
    err = np.max(np.abs(loaded["timestamps_ms"] - ts))
    assert err < 1e-3, f"max timestamp error {err:.6f} ms"


# ---------------------------------------------------------------------------
# 3. Edge values
# ---------------------------------------------------------------------------

def test_edge_f0_zero(tmp_path):
    """f0_hz = 0 must survive round-trip."""
    n = 10
    f0 = np.zeros(n, dtype=np.float64)
    f0[5] = 440.0
    conf = np.array([0.0]*5 + [1.0]*5)
    rms = np.full(n, -float("inf"))
    voiced = np.array([False]*5 + [True]*5)
    ts = np.arange(n) * HOP_MS

    loaded = _save_and_load(f0, conf, rms, voiced, ts, tmp_path)
    assert loaded["f0_hz"][0] == 0.0
    assert loaded["f0_hz"][5] == pytest.approx(440.0)


def test_edge_confidence_zero_and_one(tmp_path):
    """confidence = 0.0 and 1.0 must survive round-trip."""
    n = 4
    conf = np.array([0.0, 0.5, 1.0, 0.0])
    ts = np.arange(n) * HOP_MS

    loaded = _save_and_load(
        np.full(n, 440.0), conf, np.full(n, -20.0),
        np.full(n, True), ts, tmp_path,
    )
    assert loaded["confidence"][0] == pytest.approx(0.0)
    assert loaded["confidence"][1] >= 0.5
    assert loaded["confidence"][2] == pytest.approx(1.0)


def test_edge_rms_db_inf(tmp_path):
    """rms_db = -inf must survive round-trip (not become NaN)."""
    n = 10
    rms = np.full(n, -float("inf"))
    rms[5] = -20.0
    ts = np.arange(n) * HOP_MS

    loaded = _save_and_load(
        np.full(n, 440.0), np.full(n, 0.9), rms,
        np.full(n, True), ts, tmp_path,
    )
    assert np.isneginf(loaded["rms_db"][0])
    assert loaded["rms_db"][5] == pytest.approx(-20.0)
    assert not np.any(np.isnan(loaded["rms_db"]))


def test_edge_empty_arrays(tmp_path):
    """Empty arrays must survive round-trip."""
    f0 = np.array([], dtype=np.float64)
    conf = np.array([], dtype=np.uint8)
    rms = np.array([], dtype=np.float16)
    voiced = np.array([], dtype=bool)
    ts = np.array([], dtype=np.float32)

    loaded = _save_and_load(f0, conf, rms, voiced, ts, tmp_path)
    assert len(loaded["f0_hz"]) == 0
    assert len(loaded["confidence"]) == 0
    assert len(loaded["voiced"]) == 0
    assert len(loaded["timestamps_ms"]) == 0


# ---------------------------------------------------------------------------
# 4. Filename contains chart_hash and timestamp
# ---------------------------------------------------------------------------

def test_trace_filename_contains_chart_hash():
    """Trace filename must contain chart_hash to avoid collisions."""
    fn = make_trace_filename("abc123", "2024-06-15T14:30:00+00:00", 0)
    assert "abc123" in fn
    assert fn.endswith(".npz")


def test_trace_filename_unique_timestamps():
    """Different started_at values produce different filenames."""
    fn1 = make_trace_filename("chart1", "2024-06-15T10:00:00+00:00")
    fn2 = make_trace_filename("chart1", "2024-06-15T12:00:00+00:00")
    assert fn1 != fn2


def test_trace_filename_unique_index():
    """Same chart_hash and time but different index gives different name."""
    fn1 = make_trace_filename("chart1", "2024-06-15T10:00:00+00:00", 0)
    fn2 = make_trace_filename("chart1", "2024-06-15T10:00:00+00:00", 1)
    assert fn1 != fn2


# ---------------------------------------------------------------------------
# 5. Metadata round-trip
# ---------------------------------------------------------------------------

def test_metadata_roundtrip(tmp_path):
    """backend, hop_ms, sample_rate, chart_hash, config_hash survive."""
    n = 5
    ts = np.arange(n) * HOP_MS

    loaded = _save_and_load(
        np.full(n, 440.0), np.full(n, 0.9), np.full(n, -20.0),
        np.full(n, True), ts, tmp_path,
    )
    assert loaded["backend"] == "yin"
    assert loaded["hop_ms"] == HOP_MS
    assert loaded["sample_rate"] == 16000
    assert loaded["chart_hash"] == "chart1"
    assert loaded["config_hash"] == "cfg1"


# ---------------------------------------------------------------------------
# 6. Mathematical constant in docstring
# ---------------------------------------------------------------------------

def test_voicing_min_confidence_boundary():
    """voicing.min_confidence=0.5 maps to round(0.5*255)=128.

    This is the documented boundary case.  The value 128/255 ≈ 0.50196
    ≥ 0.5, so a frame with exactly the threshold confidence still
    passes after round-trip.
    """
    assert _quantize_confidence(0.5) == 128
    assert _dequantize_confidence(128) >= 0.5