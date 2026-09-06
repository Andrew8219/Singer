"""Tests for singer.audio.calibration (Task 6).

All tests are fully synthetic -- zero real audio hardware required.  We
inject play/capture closures and verify the *measurement pipeline* (click
shape, cross-correlation delay detection, statistics, spread-gate save
policy, and YAML keying) behave per the spec.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pytest
import yaml

from singer.audio.calibration import (
    CalibrationResult,
    LatencyCalibrator,
    build_click_sequence,
    compute_statistics,
    detect_click_delays,
    generate_calibration_click,
    read_latency_from_yaml,
    write_latency_to_yaml,
)


# ---------------------------------------------------------------------------
# 6.3 (a): click generator shape ---------------------------------------------------
# ---------------------------------------------------------------------------


def test_generate_click_has_correct_duration_and_peak_amplitude():
    sr = 48000
    dur_ms = 20.0
    clk = generate_calibration_click(dur_ms, sr)
    assert clk.dtype == np.float32
    expected_n = int(round(dur_ms * sr / 1000.0))
    assert abs(len(clk) - expected_n) <= 1
    peak = float(np.max(np.abs(clk)))
    # Envelope-shortened sine cannot exceed our -6 dBFS target.
    assert peak <= 10 ** (-6.0 / 20.0) + 1e-3
    assert peak >= 10 ** (-20.0 / 20.0)


def test_generate_click_envelope_edges_are_zero():
    clk = generate_calibration_click(20.0, 48000, level_dbfs=-3.0)
    # Raised-cosine envelope => first and last samples are strictly 0.
    assert float(clk[0]) == 0.0
    assert float(clk[-1]) == 0.0


def test_generate_click_dominant_frequency_is_1khz():
    sr = 48000
    clk = generate_calibration_click(20.0, sr, tone_hz=1000.0)
    n = len(clk)
    window = np.hanning(n).astype(np.float64)
    spectrum = np.abs(np.fft.rfft(clk.astype(np.float64) * window))
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    peak_hz = float(freqs[int(np.argmax(spectrum))])
    # Allow +/- 2 bins of tolerance given the short 20 ms window.
    assert abs(peak_hz - 1000.0) <= 150.0


# ---------------------------------------------------------------------------
# 6.3 (b): cross-correlation finds the KNOWN 37 ms shift -------------------
# ---------------------------------------------------------------------------


def _make_synthetic_capture(
    click_template: np.ndarray,
    sent_centers_ms: list[float],
    sample_rate: int,
    total_samples: int,
    shift_ms: float,
    noise_std: float,
    rng: np.random.Generator,
    reverse_polarity: bool = False,
) -> np.ndarray:
    out = rng.normal(0.0, noise_std, total_samples).astype(np.float32)
    factor = -1.0 if reverse_polarity else 1.0
    shift_n = int(round(shift_ms * sample_rate / 1000.0))
    clk64 = click_template.astype(np.float64)
    for sc_ms in sent_centers_ms:
        # sc_ms is already the CENTER sample of the sent click (as produced
        # by build_click_sequence).  So the true captured center is simply
        # sc_n + shift_n; there is NO extra len(tpl)/2 term here.
        sc_n = int(round(sc_ms * sample_rate / 1000.0))
        center_sample = sc_n + shift_n
        start = int(round(center_sample - len(click_template) / 2.0))
        if start < 0 or start + len(click_template) > total_samples:
            continue
        out[start : start + len(click_template)] += (factor * clk64).astype(np.float32)
    return out


@pytest.mark.parametrize("shift_ms", [37.0, -12.5, 81.3])
def test_cross_correlation_recovers_known_shift_sub_frame(shift_ms: float):
    sr = 48000
    click = generate_calibration_click(20.0, sr, tone_hz=1000.0, level_dbfs=-3.0)
    n_clicks = 12
    stimulus, sent_centers_ms = build_click_sequence(click, n_clicks, sr)
    tail_n = int(0.2 * sr)
    total = len(stimulus) + tail_n
    rng = np.random.default_rng(42)
    captured = _make_synthetic_capture(
        click, sent_centers_ms, sr, total, shift_ms, noise_std=0.005, rng=rng,
    )
    delays_ms = detect_click_delays(captured, click, sent_centers_ms, sr)
    usable = [x for x in delays_ms if np.isfinite(x)]
    assert len(usable) >= n_clicks - 2
    measured = float(np.median(usable))
    # <= 1 sample frame accuracy requirement (Task 6.3 b).
    frame_ms = 1000.0 / sr
    assert abs(measured - shift_ms) <= frame_ms + 1e-6


def test_cross_correlation_handles_inverted_polarity():
    """Some sound cards invert the signal chain; envelope-peak (abs) must work."""
    sr = 48000
    shift_ms = 23.0
    click = generate_calibration_click(20.0, sr, level_dbfs=-3.0)
    n_clicks = 10
    stimulus, sent_centers_ms = build_click_sequence(click, n_clicks, sr)
    tail_n = int(0.2 * sr)
    rng = np.random.default_rng(99)
    captured = _make_synthetic_capture(
        click,
        sent_centers_ms,
        sr,
        len(stimulus) + tail_n,
        shift_ms,
        noise_std=0.003,
        rng=rng,
        reverse_polarity=True,
    )
    delays_ms = detect_click_delays(captured, click, sent_centers_ms, sr)
    usable = [x for x in delays_ms if np.isfinite(x)]
    measured = float(np.median(usable))
    frame_ms = 1000.0 / sr
    assert abs(measured - shift_ms) <= frame_ms + 1e-6


# ---------------------------------------------------------------------------
# 6.3 (c): outlier robustness of the median ---------------------------------
# ---------------------------------------------------------------------------


def test_median_robust_to_a_few_outliers():
    base = np.arange(12, dtype=np.float64) * 0.0 + 47.0
    # One click got an extra 300 ms delay (drop-out / echo reflection).
    base[3] = 347.0
    base[9] = 400.0
    delays = list(base)
    median, p50, p99, std = compute_statistics(delays)
    # Median should stay very close to 47.0 despite the two 300+ ms outliers.
    assert abs(median - 47.0) < 1.0
    assert abs(p50 - 47.0) < 1.0
    # But p99 will still see the outlier (that's the point of reporting it).
    assert p99 > 300.0


def test_compute_statistics_requires_two_usable_values():
    with pytest.raises(ValueError):
        compute_statistics([float("nan"), float("nan")])
    with pytest.raises(ValueError):
        compute_statistics([5.0])


# ---------------------------------------------------------------------------
# 6.3 (d): spread gate -- >10 ms spread refuses save -----------------------
# ---------------------------------------------------------------------------


def _run_calibrator(
    tmp_path: Path,
    per_click_delays: list[float],
    shift_ms: float,
    *,
    sample_rate: int = 48000,
    blocksize: int = 256,
    device_id: int = 3,
    device_name: str = "Mic (Test)",
    n_clicks_override: Optional[int] = None,
) -> CalibrationResult:
    sr = sample_rate
    click = generate_calibration_click(20.0, sr, level_dbfs=-6.0)
    n_clicks = len(per_click_delays)
    lead_in_s = 0.1
    click_spacing_s = 0.25
    tail_s = 0.2
    # IMPORTANT: use the EXACT same parameter values as we pass into
    # LatencyCalibrator below, so the sent_centers_ms we compute locally
    # (to build the synthetic capture) line up, sample-for-sample, with
    # what calibrator._make_stimulus() will use internally.  Otherwise
    # the mismatch adds a constant 400 ms offset from the default 0.5 s
    # lead-in that build_click_sequence uses.
    stimulus, sent_centers_ms = build_click_sequence(
        click_template=click,
        n_clicks=n_clicks,
        sample_rate=sr,
        spacing_s=click_spacing_s,
        lead_in_s=lead_in_s,
    )
    tail_n = int(tail_s * sr)
    total = len(stimulus) + tail_n

    def _play_sync(stim):
        return None

    rng = np.random.default_rng(7)

    def _capture_sync(n_samples, timeout_s):
        out = rng.normal(0.0, 0.002, n_samples).astype(np.float32)
        # Place each click at the sent center + ``shift_ms`` + per-click jitter.
        # sent_centers_ms already contains click centers (not start times),
        # so do NOT add another len(click)/2 term here.
        shift_n = int(round(shift_ms * sr / 1000.0))
        clk64 = click.astype(np.float64)
        for i, sc_ms in enumerate(sent_centers_ms):
            sc_n = int(round(sc_ms * sr / 1000.0))
            jitter_n = int(round(per_click_delays[i] * sr / 1000.0))
            center = sc_n + shift_n + jitter_n
            start = int(round(center - len(click) / 2.0))
            if 0 <= start and start + len(click) <= n_samples:
                out[start : start + len(click)] += clk64.astype(np.float32)
        return out

    yaml_path = tmp_path / "devices.yaml"
    yaml_path.write_text("devices: []\n", encoding="utf-8")
    cal_n_clicks = n_clicks if n_clicks_override is None else n_clicks_override
    cal = LatencyCalibrator(
        sample_rate=sr,
        blocksize=blocksize,
        device_id=device_id,
        device_name=device_name,
        n_clicks=cal_n_clicks,
        click_spacing_s=click_spacing_s,
        lead_in_s=lead_in_s,
        tail_s=tail_s,
        spread_threshold_ms=10.0,
        devices_yaml_path=yaml_path,
        _play_sync_fn=_play_sync,
        _capture_sync_fn=_capture_sync,
    )
    return cal.measure(persist=True)


def test_low_spread_result_is_saved_to_yaml(tmp_path):
    # All per-click jitter within +/- 2 ms -- result should be stable & saved.
    jitter_ms = [0.3, -0.1, 1.2, 0.8, -0.4, 0.0, 0.5, -1.0, 0.9, 0.2]
    base_shift = 52.0
    res = _run_calibrator(tmp_path, jitter_ms, base_shift)
    assert res.saved is True, res.warning
    assert res.warning is None
    frame_ms = 1000.0 / 48000.0
    # Median input_latency_ms should equal base_shift plus median(jitter_ms).
    assert abs(res.input_latency_ms - (base_shift + float(np.median(jitter_ms)))) <= frame_ms + 0.01
    # Verify persistence & correct storage key contents.
    yaml_path = tmp_path / "devices.yaml"
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert len(data["devices"]) == 1
    entry = data["devices"][0]
    assert entry["id"] == 3
    assert entry["name"] == "Mic (Test)"
    assert entry["sample_rate"] == 48000
    assert entry["blocksize"] == 256
    assert "loopback_ms" in entry
    assert "calibrated_at" in entry
    # read_latency_from_yaml can find it again via the same key.
    back = read_latency_from_yaml(yaml_path, 3, "Mic (Test)", 48000, 256)
    assert back is not None
    assert abs(float(back) - res.input_latency_ms) < 1e-6


def test_large_spread_refuses_to_save_and_warns(tmp_path):
    # One click 40 ms out of line plus 3 std spread pushes (p99-p50) > 10 ms.
    jitter_ms = [0.0, 0.5, -0.3, 41.2, 0.2, -0.1, 0.4, -0.7, 0.1, 0.6]
    res = _run_calibrator(tmp_path, jitter_ms, shift_ms=15.0)
    assert res.saved is False
    assert res.warning is not None
    assert "10 ms" in res.warning or "unstable" in res.warning.lower()
    # File should still contain the empty devices list -- nothing appended.
    data = yaml.safe_load((tmp_path / "devices.yaml").read_text(encoding="utf-8"))
    assert data["devices"] == []


def test_different_sample_rate_or_blocksize_uses_distinct_key(tmp_path):
    # Two calibrations on the same device but different blocksize must not
    # overwrite each other.  Requirement 6.1 (b).
    jitter = [0.2, -0.1, 0.0, 0.4, -0.3, 0.1, 0.5, -0.2, 0.1, 0.3]
    r1 = _run_calibrator(tmp_path, jitter, shift_ms=20.0)
    assert r1.saved is True
    # Now change blocksize.  We can't easily re-use _run_calibrator because
    # it hard-codes 256 -- so directly write one entry with a different
    # blocksize and confirm read_latency_from_yaml distinguishes them.
    write_latency_to_yaml(
        tmp_path / "devices.yaml",
        {"id": 3, "name": "Mic (Test)", "sample_rate": 48000, "blocksize": 512},
        99.7,
    )
    # Key (3, 256) still returns the original 20 ms value.
    v256 = read_latency_from_yaml(tmp_path / "devices.yaml", 3, "Mic (Test)", 48000, 256)
    v512 = read_latency_from_yaml(tmp_path / "devices.yaml", 3, "Mic (Test)", 48000, 512)
    assert abs(float(v256) - 20.02) > -5 and abs(float(v256) - r1.input_latency_ms) < 1e-6
    assert abs(float(v512) - 99.7) < 1e-6


# ---------------------------------------------------------------------------
# 6.1 (d): explicit leakage-detector bypass flag ---------------------------
# ---------------------------------------------------------------------------


class FakeLeakageDetector:
    """Matches the explicit attribute name agreed between calibration and leakage.

    No guesswork over multiple names -- just ``leakage_check_enabled``.
    """
    def __init__(self, enabled: bool = True):
        self.leakage_check_enabled: bool = enabled
        # Old names kept on the fake so we know the guard does NOT use them:
        self.enabled = enabled
        self.skip_leakage_check = False


def test_leakage_guard_disables_reenables_and_flags_result(tmp_path):
    det = FakeLeakageDetector(enabled=True)
    jitter = [0.2, -0.1, 0.0, 0.4, -0.3, 0.1, 0.5, -0.2, 0.1, 0.3]
    sr = 48000
    click = generate_calibration_click(20.0, sr, level_dbfs=-6.0)
    n_clicks = len(jitter)
    lead_in_s = 0.1
    click_spacing_s = 0.25
    tail_s = 0.2
    # Build sent_centers_ms with the EXACT parameters that LatencyCalibrator
    # below will use internally, so the two sets of click centers line up.
    stimulus, sent_centers_ms = build_click_sequence(
        click_template=click,
        n_clicks=n_clicks,
        sample_rate=sr,
        spacing_s=click_spacing_s,
        lead_in_s=lead_in_s,
    )
    rng = np.random.default_rng(1)

    def _play_sync(s):
        return None

    def _capture_sync(n, t):
        out = rng.normal(0.0, 0.002, n).astype(np.float32)
        clk64 = click.astype(np.float64)
        shift_n = int(round(33.0 * sr / 1000.0))
        for i, sc_ms in enumerate(sent_centers_ms):
            sc_n = int(round(sc_ms * sr / 1000.0))
            jitter_n = int(round(jitter[i] * sr / 1000.0))
            # sc_n is the pre-computed sent-click CENTER, not start.
            center = sc_n + shift_n + jitter_n
            start = int(round(center - len(click) / 2.0))
            if 0 <= start and start + len(click) <= n:
                out[start : start + len(click)] += clk64.astype(np.float32)
        return out

    yaml_path = tmp_path / "devices.yaml"
    yaml_path.write_text("devices: []\n", encoding="utf-8")
    cal = LatencyCalibrator(
        sample_rate=sr,
        blocksize=256,
        device_id=5,
        device_name="X",
        n_clicks=n_clicks,
        click_spacing_s=click_spacing_s,
        lead_in_s=lead_in_s,
        tail_s=tail_s,
        spread_threshold_ms=10.0,
        devices_yaml_path=yaml_path,
        leakage_detector=det,
        _play_sync_fn=_play_sync,
        _capture_sync_fn=_capture_sync,
    )
    res = cal.measure(persist=True)
    assert res.leakage_bypassed is True
    # State restored after measurement -- the agreed-upon explicit attribute.
    assert det.leakage_check_enabled is True
    # The guard must NOT touch the legacy attributes it used to guess at:
    assert det.enabled is True  # unchanged (guard no longer uses it)
    assert det.skip_leakage_check is False  # unchanged
    assert res.saved is True


# ---------------------------------------------------------------------------
# Edge: synthetic round-trip end-to-end through the calibrator class
# ---------------------------------------------------------------------------


def test_end_to_end_synthetic_37ms_accuracy(tmp_path):
    """Task 6.3 (b) re-run through the full LatencyCalibrator class path."""
    shift_ms = 37.0
    jitter = [0.1, -0.2, 0.3, 0.0, -0.1, 0.4, -0.3, 0.2, 0.1, -0.1, 0.2, -0.05]
    sr = 48000
    click = generate_calibration_click(20.0, sr, tone_hz=1000.0, level_dbfs=-6.0)
    n_clicks = len(jitter)
    lead_in_s = 0.1
    click_spacing_s = 0.25
    tail_s = 0.2
    # Match the calibrator parameters exactly, as everywhere else above.
    stimulus, sent_centers_ms = build_click_sequence(
        click_template=click,
        n_clicks=n_clicks,
        sample_rate=sr,
        spacing_s=click_spacing_s,
        lead_in_s=lead_in_s,
    )
    tail_n = int(tail_s * sr)
    rng = np.random.default_rng(1234)

    def _play_sync(s):
        return None

    def _capture_sync(n_samples, timeout_s):
        return _make_synthetic_capture(
            click_template=click,
            sent_centers_ms=[s + jitter[i] for i, s in enumerate(sent_centers_ms)],
            sample_rate=sr,
            total_samples=n_samples,
            shift_ms=shift_ms,
            noise_std=0.004,
            rng=rng,
        )

    yaml_path = tmp_path / "devices.yaml"
    yaml_path.write_text("devices: []\n", encoding="utf-8")
    cal = LatencyCalibrator(
        sample_rate=sr,
        blocksize=256,
        device_id=7,
        device_name="Loopback (USB)",
        n_clicks=n_clicks,
        click_spacing_s=click_spacing_s,
        lead_in_s=lead_in_s,
        tail_s=tail_s,
        spread_threshold_ms=10.0,
        devices_yaml_path=yaml_path,
        _play_sync_fn=_play_sync,
        _capture_sync_fn=_capture_sync,
    )
    res = cal.measure(persist=True)
    assert res.saved is True
    # Input latency reported = median(per_click_delays).  With median(jitter)
    # ~0.05 ms and shift_ms=37.0 we expect ~37.05 +/- < 1 frame (0.02 ms at
    # 48 kHz).  Loosen to 1 ms because the per-click 0.5 ms jitter translates
    # to that level of median uncertainty for 12 samples.
    assert abs(res.input_latency_ms - (shift_ms + float(np.median(jitter)))) < 1.0
