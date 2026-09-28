"""Tests for singer.audio.input without a real microphone.

We drive the callback directly via ``simulate_callback`` and verify:

* xrun status flags bump the counter and (on the first occurrence) trigger
  blocksize escalation from 256 to 512 (Req 3.4 / Req 27.2).
* Resampling from 48 kHz to 16 kHz produces the expected number of samples.
* ``song_time_first_ms`` computed by the worker thread monotonically
  increases after input-latency compensation (Property 4).
* Callback exceptions never leak out -- they are captured and logged from
  the worker side.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np
import pytest

from singer.audio.input import AudioConfig, InputStream, PITCH_SAMPLE_RATE
from singer.audio.ringbuffer import RingBuffer


def _make_stream(
    sample_rate: int = 48000,
    blocksize: int = 256,
    input_latency_ms: float = 0.0,
    on_audio_block=None,
):
    buf_s = max(2, 256 * 10 / sample_rate)  # at least 2s, plenty for tests
    capacity = int(buf_s * sample_rate) + 1
    rb = RingBuffer(capacity)
    pos = [0.0]  # mutable cell used as a fake song-time clock

    def get_position_ms() -> float:
        return pos[0]

    cfg = AudioConfig(sample_rate=sample_rate, blocksize=blocksize)
    stream = InputStream(
        cfg, rb, get_position_ms=get_position_ms,
        input_latency_ms=input_latency_ms, on_audio_block=on_audio_block,
    )
    return stream, pos


def test_xrun_status_bumps_counter_and_escalates_blocksize():
    """Req 3.4 / Req 27.2.

    ``_open_stream`` is stubbed out: this test must never touch a real
    audio device. Opening a live PortAudio stream here leaves an orphaned
    native callback thread running after the test returns, which crashes
    the interpreter later (access violation, "no Python frame").
    """
    stream, _ = _make_stream(blocksize=256)
    assert stream.stats.xrun_count == 0
    assert stream.stats.escalated_blocksize is False

    opens: list[int] = []
    stream._open_stream = lambda: opens.append(stream.active_blocksize)

    stream._worker = threading.Thread(target=lambda: None, daemon=True)
    stream._worker.start()
    stream._stop_event.set()  # keep worker loop from doing real work

    block = np.zeros(256, dtype=np.float32)
    stream.simulate_callback(block, status_flags="Input overflow")
    assert stream.stats.xrun_count == 1

    # Escalation happens on the worker side, so simulate one flush pass.
    stream._flush_pending_xrun_logs()
    stream._reopen_with_escalated_blocksize()

    assert stream.active_blocksize == 512
    assert stream.stats.escalated_blocksize is True
    # The stream was reopened exactly once, and with the NEW blocksize.
    assert opens == [512]

    # Escalation is one-shot: a second xrun must not reopen again.
    stream._reopen_with_escalated_blocksize()
    assert opens == [512]
    assert stream.active_blocksize == 512


def test_resampling_48k_to_16k_outputs_correct_length():
    in_sr = 48000
    # 480 samples at 48 kHz -> exactly 160 samples at 16 kHz.
    stream, _ = _make_stream(sample_rate=in_sr, blocksize=480)
    block = np.sin(np.linspace(0, np.pi, 480, dtype=np.float32))
    resampled = stream._resample(block)
    assert resampled.dtype == np.float32
    assert resampled.shape == (160,)


def test_resampling_same_rate_is_no_op():
    stream, _ = _make_stream(sample_rate=PITCH_SAMPLE_RATE, blocksize=256)
    block = np.arange(256, dtype=np.float32)
    resampled = stream._resample(block)
    np.testing.assert_array_equal(resampled, block)


def test_song_time_is_monotonic_with_latency_compensation():
    """Property 4 (tasks.md): song_time never goes backwards in time."""
    received_times: list[float] = []
    lock = threading.Lock()

    def on_block(_samples, t_ms):
        with lock:
            received_times.append(t_ms)

    stream, pos = _make_stream(
        sample_rate=16000,
        blocksize=128,
        input_latency_ms=10.0,
        on_audio_block=on_block,
    )
    # Fake a stream handle so stop() does not crash when there is nothing
    # real to close. start() tries to open sounddevice; we simulate that.
    stream._stream = object()  # sentinel, never called
    stream._stop_event.clear()
    stream._worker = threading.Thread(target=stream._worker_run, daemon=True)
    stream._worker.start()

    N = 20
    for i in range(N):
        # The clock advances by a full block so each block maps to a new
        # song window. This matches playback: as we write more data the
        # reader sees monotonically increasing timestamps.
        samples_per_block = 128
        pos[0] = (i + 1) * (samples_per_block * 1000.0 / 16000)
        block = np.full(samples_per_block, 0.1 * (i + 1), dtype=np.float32)
        stream.simulate_callback(block)
        time.sleep(0.005)

    stream.stop()
    # Make sure we received all (or nearly all) blocks.
    assert len(received_times) >= N - 2
    for i in range(1, len(received_times)):
        assert received_times[i] >= received_times[i - 1] - 1e-3, (
            f"song_time went backwards at {i}: "
            f"{received_times[i-1]} -> {received_times[i]}"
        )


def test_rate_mismatch_note_reports_cents_shift():
    """A silent device/requested rate mismatch retunes every pitch.

    44100 Hz behind a 48000 Hz assumption reads ~148 cents flat, so the
    message must name the device rate and the shift.  Exact agreement
    (within 1 Hz) stays silent.
    """
    assert InputStream._rate_mismatch_note(48000, 48000.0) is None
    assert InputStream._rate_mismatch_note(48000, 48000.5) is None
    note = InputStream._rate_mismatch_note(48000, 44100.0)
    assert note is not None
    assert "44100" in note and "147" in note


def test_resample_then_yin_has_no_systematic_bias():
    """48 kHz 440 Hz tone -> resample -> YIN reads 440 Hz within 5 cents.

    Pins the resampling ratio: a wrong ratio would transpose every sung
    pitch (and the singer would rightly complain the app hears flat).
    """
    from singer.pitch.backend_yin import YinBackend

    sr = 48000
    t = np.arange(sr // 2, dtype=np.float64) / sr
    tone = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    stream, _ = _make_stream(sample_rate=sr, blocksize=480)
    down = stream._resample(tone)
    cfg = {
        "pitch": {"yin_frame_length": 1024, "yin_hop_size": 160,
                  "yin_threshold": 0.15},
        "voicing": {"f0_min_hz": 65.0, "f0_max_hz": 1200.0},
    }
    frames = YinBackend(cfg).process_block(down, 0.0)
    f0s = np.array([f.f0_hz for f in frames])
    assert len(f0s) > 10
    err_cents = 1200.0 * np.log2(float(np.median(f0s)) / 440.0)
    assert abs(err_cents) <= 5.0, f"resample chain biased: {err_cents:.1f} cents"


def test_callback_exception_is_captured_not_raised():
    class BadBuffer(RingBuffer):
        def write(self, samples):
            raise RuntimeError("boom in callback path")

    rb = BadBuffer(1024)
    cfg = AudioConfig(sample_rate=16000, blocksize=64)
    stream = InputStream(cfg, rb, get_position_ms=lambda: 0.0)
    block = np.zeros(64, dtype=np.float32)
    # This MUST NOT raise. Exceptions here silently stop the PortAudio
    # stream which is worse than tracking the error.
    stream.simulate_callback(block)
    assert stream._callback_error is not None
    assert "boom" in str(stream._callback_error)
    assert stream.stats.callback_errors == 1


# ---------------------------------------------------------------------------
# Stateful resampling across blocks (live drift fix, 2026-09-24).
# The per-block version turned 256 -> 85 instead of 85.33: 0.39 % of the
# stream vanished, so live frame times fell ~3.9 ms/s behind the song and
# pitch read ~7 cents sharp.  Every older test used blocksize 480 (a
# multiple of 3), which hid it.
# ---------------------------------------------------------------------------

_YIN_CFG = {
    "pitch": {"yin_frame_length": 1024, "yin_hop_size": 160, "yin_threshold": 0.15},
    "voicing": {"f0_min_hz": 65.0, "f0_max_hz": 1200.0},
}


def _resample_in_blocks(blocksize: int, signal: np.ndarray) -> np.ndarray:
    stream, _ = _make_stream(sample_rate=48000, blocksize=blocksize)
    parts = [
        stream._resample(signal[i:i + blocksize])
        for i in range(0, len(signal), blocksize)
    ]
    return np.concatenate(parts)


@pytest.mark.parametrize("blocksize", [256, 480, 512, 333])
def test_blockwise_resampling_keeps_exact_length(blocksize):
    """10 s at 48 kHz -> 160000 samples at 16 kHz whatever the blocksize."""
    n = 48000 * 10
    out = _resample_in_blocks(blocksize, np.zeros(n, dtype=np.float32))
    assert abs(out.size - n // 3) <= 1, (
        f"blocksize {blocksize}: {out.size} samples, drift "
        f"{1000.0 * (out.size - n / 3) / 16000:+.1f} ms per 10 s"
    )


@pytest.mark.parametrize("blocksize", [256, 512])
def test_blockwise_resampling_equals_one_shot(blocksize):
    """Blocks are one continuous signal: same output as a single call."""
    rng = np.random.default_rng(7)
    sig = rng.standard_normal(48000).astype(np.float32)
    blocks = _resample_in_blocks(blocksize, sig)
    stream, _ = _make_stream(sample_rate=48000, blocksize=blocksize)
    whole = stream._resample(sig)
    m = min(blocks.size, whole.size)
    assert abs(blocks.size - whole.size) <= 1
    np.testing.assert_allclose(blocks[:m], whole[:m], rtol=0, atol=1e-6)


@pytest.mark.parametrize("blocksize", [256, 512])
def test_production_blocksize_resample_then_yin_is_unbiased(blocksize):
    """Real blocksize (256, and 512 after xrun escalation): <= 1 cent."""
    from singer.pitch.backend_yin import YinBackend

    sr = 48000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    tone = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    down = _resample_in_blocks(blocksize, tone)
    frames = YinBackend(_YIN_CFG).process_block(down, 0.0)
    f0 = float(np.median([f.f0_hz for f in frames if f.f0_hz > 0]))
    err = 1200.0 * np.log2(f0 / 440.0)
    assert abs(err) <= 1.0, f"blocksize {blocksize}: {err:+.2f} cents"


def test_resampler_reset_restarts_the_grid():
    from singer.audio.input import StreamResampler

    r = StreamResampler(48000, 16000)
    sig = np.arange(300, dtype=np.float32)
    first = r.process(sig)
    r.reset()
    again = r.process(sig)
    np.testing.assert_array_equal(first, again)
