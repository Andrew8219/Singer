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
