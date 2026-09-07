"""YIN backend: accuracy, confidence, and the timing contract."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from singer.pitch.backend_yin import YinBackend

SR = 16000


@pytest.fixture(scope="module")
def config():
    """The real config, so a change to a threshold cannot pass unnoticed."""
    path = Path(__file__).resolve().parents[1] / "config" / "default.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def backend(config):
    return YinBackend(config)


def tone(freq_hz: float, duration_s: float = 0.5, harmonics: bool = True) -> np.ndarray:
    """A voice-like tone: a fundamental plus two harmonics.

    A bare sine is not a fair test -- every tracker flatters itself on one.
    """
    t = np.arange(int(SR * duration_s)) / SR
    y = np.sin(2 * np.pi * freq_hz * t)
    if harmonics:
        y += 0.5 * np.sin(4 * np.pi * freq_hz * t) + 0.25 * np.sin(6 * np.pi * freq_hz * t)
    return (0.2 * y / np.abs(y).max()).astype(np.float32)


@pytest.mark.parametrize("freq", [80.0, 110.0, 196.0, 220.0, 440.0, 880.0, 1100.0])
def test_pitch_within_ten_cents(backend, freq):
    frames = backend.process_block(tone(freq), 0.0)
    estimates = np.array([f.f0_hz for f in frames if f.f0_hz > 0])
    assert estimates.size > 0.9 * len(frames)
    cents = 1200 * np.log2(float(np.median(estimates)) / freq)
    assert abs(cents) < 10.0, f"{freq} Hz off by {cents:.1f} cents"


def test_confidence_separates_tone_from_noise(backend):
    """The gate leans on this separation; without it nothing downstream works."""
    tone_conf = np.median([f.confidence for f in backend.process_block(tone(220.0), 0.0)])
    noise = (0.1 * np.random.RandomState(0).randn(SR // 2)).astype(np.float32)
    noise_conf = np.median([f.confidence for f in backend.process_block(noise, 0.0)])
    assert tone_conf > 0.9
    assert noise_conf < 0.4
    assert tone_conf - noise_conf > 0.5


def test_silence_gives_zero_confidence(backend):
    frames = backend.process_block(np.zeros(SR // 2, dtype=np.float32), 0.0)
    assert frames
    assert all(f.confidence == 0.0 for f in frames)
    assert all(f.f0_hz == 0.0 for f in frames)


def test_first_frame_is_centred_on_its_window(backend):
    """block_start_ms is the time of the FIRST SAMPLE, not of a window centre.

    Treating it as a centre would shift every frame by half a window -- 32 ms
    here, more than half the whole latency budget of Req 26, and invisible to
    any test that only checks the frequency.
    """
    frames = backend.process_block(tone(220.0), 1000.0)
    expected = 1000.0 + 500.0 * backend.frame_length / backend.sample_rate
    assert frames[0].song_time_ms == pytest.approx(expected, abs=1e-6)


def test_frames_advance_by_one_hop(backend):
    frames = backend.process_block(tone(220.0), 0.0)
    steps = np.diff([f.song_time_ms for f in frames])
    assert np.allclose(steps, backend.hop_ms)


def test_context_is_the_window_not_the_hop(backend):
    """context_ms feeds the latency budget; understating it understates it all."""
    assert backend.context_ms == pytest.approx(
        1000.0 * backend.frame_length / backend.sample_rate
    )
    assert backend.context_ms > backend.hop_ms


def test_voiced_is_unset_before_the_gate(backend):
    for frame in backend.process_block(tone(440.0), 0.0):
        assert frame.voiced is None


def test_window_too_short_for_f0_min_is_rejected(config):
    """Two periods of f0_min must fit, or the difference function has no trough."""
    broken = {
        "pitch": dict(config["pitch"], yin_frame_length=256),
        "voicing": config["voicing"],
    }
    with pytest.raises(ValueError, match="too short"):
        YinBackend(broken)
