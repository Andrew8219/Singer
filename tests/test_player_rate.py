"""Output path at the device mix rate (live-latency item 3, 2026-09-24).

Field log: a 44.1 kHz MP3 on a 48 kHz device -> WASAPI refused the stream
("Invalid sample rate"), the player fell back to the PortAudio default
device and output latency was 104.5 ms.  The player now converts the song
once to the device rate so WASAPI opens.  These tests pin three things:

* WASAPI is opened at the device rate on the FIRST attempt (no fallback);
* the conversion is band-limited and exact in length, so the song timeline
  does not drift: N device frames == N / 48000 s of song, end to end
  through the real output callback, over a whole minute;
* seeking/pausing carry the position across the rate change.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from singer.audio.player import AudioPlayer, resample_audio

WASAPI = {"name": "Windows WASAPI", "default_output_device": 9}
MME = {"name": "MME", "default_output_device": 1}


class _CallbackStop(Exception):
    pass


def _fake_sd(device_rate: int = 48000, strict_wasapi: bool = True):
    """sounddevice stand-in: WASAPI (device 9) opens only at device_rate."""
    mod = types.ModuleType("sounddevice")
    mod.CallbackStop = _CallbackStop
    mod.opened = []  # (device, samplerate) per open attempt
    mod.streams = []

    def query_hostapis():
        return [MME, WASAPI]

    def query_devices(device=None, kind=None):
        return {"default_samplerate": float(device_rate), "name": "Speakers"}

    class OutputStream:
        def __init__(self, **kw):
            mod.opened.append((kw["device"], kw["samplerate"]))
            if strict_wasapi and kw["device"] == 9 and kw["samplerate"] != device_rate:
                raise RuntimeError("Error opening OutputStream: Invalid sample rate [PaErrorCode -9997]")
            self.kw = kw
            self.callback = kw["callback"]
            self.latency = 0.012
            mod.streams.append(self)

        def start(self):
            pass

        def stop(self):
            pass

        def close(self):
            pass

    mod.query_hostapis = query_hostapis
    mod.query_devices = query_devices
    mod.OutputStream = OutputStream
    return mod


def _loaded(data: np.ndarray, rate: int) -> AudioPlayer:
    """A player with ``data`` 'decoded' at ``rate`` (no file, no device)."""
    from singer.audio.clock import PlaybackClock

    p = AudioPlayer(blocksize=512)
    p._data = data
    p._source_data = data
    p.samplerate = rate
    p.source_samplerate = rate
    p.channels = data.shape[1]
    p._clock = PlaybackClock(rate)
    p._clock.reset(0.0)
    return p


# ---- the conversion itself ------------------------------------------------

def test_resample_length_is_exact_for_a_whole_song():
    n = 44100 * 147 + 13  # the field song length, not a round number
    out = resample_audio(np.zeros((n, 2), np.float32), 44100, 48000)
    assert out.shape == (round(n * 48000 / 44100), 2)


def test_resample_preserves_pitch_and_level():
    sr = 44100
    t = np.arange(sr * 3) / sr
    x = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)[:, None]
    y = resample_audio(x, 44100, 48000)[:, 0]
    t2 = np.arange(y.size) / 48000
    mid = slice(4800, y.size - 4800)
    ref = 0.5 * np.sin(2 * np.pi * 440.0 * t2)
    assert np.max(np.abs(y[mid] - ref[mid])) < 1e-4


def test_resample_keeps_channels_apart():
    sr = 44100
    t = np.arange(sr) / sr
    x = np.stack([np.sin(2 * np.pi * 300 * t), np.zeros_like(t)], axis=1).astype(np.float32)
    y = resample_audio(x, 44100, 48000)
    assert np.max(np.abs(y[:, 1])) < 1e-6
    assert np.max(np.abs(y[:, 0])) > 0.9


# ---- the player opens WASAPI at the device rate ----------------------------

def test_44k1_song_opens_wasapi_at_48k_first_try(monkeypatch):
    sd = _fake_sd(48000)
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    p = _loaded(np.zeros((44100, 2), np.float32), 44100)
    p.play()
    assert sd.opened == [(9, 48000)], (
        "WASAPI must open at the device rate on the first try, "
        f"no fallback; attempts: {sd.opened}"
    )
    assert p.samplerate == 48000 and p.source_samplerate == 44100
    assert p.output_latency_ms == pytest.approx(12.0)


def test_without_conversion_wasapi_would_fall_back(monkeypatch):
    """The fake reproduces the field failure (guards the test above)."""
    sd = _fake_sd(48000)
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    p = _loaded(np.zeros((44100, 2), np.float32), 44100)
    monkeypatch.setattr(AudioPlayer, "_match_device_rate", lambda self, sd_: None)
    p.play()
    assert sd.opened == [(9, 44100), (None, 44100)]


def test_matching_rate_is_left_untouched(monkeypatch):
    sd = _fake_sd(48000)
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    data = np.random.default_rng(1).standard_normal((4800, 1)).astype(np.float32)
    p = _loaded(data, 48000)
    p.play()
    assert p._data is data and sd.opened == [(9, 48000)]


def test_position_survives_the_rate_change(monkeypatch):
    sd = _fake_sd(48000)
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    p = _loaded(np.zeros((44100 * 40, 1), np.float32), 44100)
    p.seek(30000.0)  # not playing: just moves the clock
    p.play()
    assert p.position_ms() == pytest.approx(30000.0, abs=0.1)
    assert p._clock.frame_index() == 30 * 48000


# ---- end to end: the timeline does not drift -------------------------------

def test_song_timeline_does_not_drift_through_the_output_callback(monkeypatch):
    """44.1 kHz song with a click every second, played on a 48 kHz device.

    Drive the real output callback in 256-frame blocks for 60 s and find
    each click in the emitted stream: click k must sit at k * 48000 device
    frames (+/- 1), i.e. the clock's song time and the audible song agree
    to 0.02 ms after a minute.  A per-block rounding error of the kind
    found in the input path would show up here as a linearly growing
    offset.
    """
    sd = _fake_sd(48000)
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    src_rate, dev_rate, secs = 44100, 48000, 60
    src = np.zeros((src_rate * secs, 1), np.float32)
    for k in range(1, secs):
        src[k * src_rate, 0] = 1.0
    p = _loaded(src, src_rate)
    p.play()
    cb = sd.streams[-1].callback
    out = []
    block = 256
    try:
        while True:
            buf = np.zeros((block, 1), np.float32)
            cb(buf, block, None, None)
            out.append(buf[:, 0].copy())
    except _CallbackStop:
        pass
    y = np.concatenate(out)
    for k in range(1, secs):
        lo, hi = k * dev_rate - 200, k * dev_rate + 200
        peak = lo + int(np.argmax(y[lo:hi]))
        assert abs(peak - k * dev_rate) <= 1, (
            f"click {k}: at frame {peak}, expected {k * dev_rate} "
            f"({1000.0 * (peak - k * dev_rate) / dev_rate:+.3f} ms)"
        )
    # And the clock agrees with the frames it handed out.
    assert p._clock.written_ms == pytest.approx(1000.0 * p._clock.frames_written / dev_rate)
    assert p._clock.frames_written == round(src_rate * secs * dev_rate / src_rate)
