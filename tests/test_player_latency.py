"""Item 9: AudioPlayer requests low output latency (no hardware needed).

play() imports sounddevice lazily, so a fake module is injected into
sys.modules.  The fake OutputStream records its kwargs; the test pins
that the latency argument reaches PortAudio instead of falling back to
the device default (measured 192 ms vs ~107 ms for 'low').
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from singer.audio.player import AudioPlayer


class _FakeStream:
    last_kwargs: dict | None = None

    def __init__(self, **kwargs):
        type(self).last_kwargs = dict(kwargs)
        self.latency = 0.05
        self._finished_callback = kwargs.get("finished_callback")

    def start(self):
        pass

    def stop(self):
        pass

    def close(self):
        pass


@pytest.fixture()
def fake_sounddevice(monkeypatch):
    mod = types.ModuleType("sounddevice")
    mod.OutputStream = _FakeStream
    monkeypatch.setitem(sys.modules, "sounddevice", mod)
    return mod


def _loaded_player(**kwargs) -> AudioPlayer:
    player = AudioPlayer(**kwargs)
    player._data = np.zeros(4800, dtype=np.float32).reshape(-1, 1)
    player.samplerate = 48000
    player.channels = 1
    from singer.audio.clock import PlaybackClock
    player._clock = PlaybackClock(48000)
    player._clock.reset(0.0)
    return player


def test_default_latency_is_low(fake_sounddevice):
    """Without arguments the player asks PortAudio for low latency."""
    player = _loaded_player()
    assert player.output_latency_requested == "low"
    player.play()
    assert _FakeStream.last_kwargs is not None
    assert _FakeStream.last_kwargs.get("latency") == "low"
    player.stop()


def test_explicit_latency_seconds_pass_through(fake_sounddevice):
    """A numeric latency (seconds) reaches the stream unchanged."""
    player = _loaded_player(output_latency=0.03)
    player.play()
    assert _FakeStream.last_kwargs is not None
    assert _FakeStream.last_kwargs.get("latency") == 0.03
    player.stop()


def test_reported_latency_lands_in_status_clock(fake_sounddevice):
    """The negotiated latency is what the status bar shows (×1000 ms)."""
    player = _loaded_player()
    player.play()
    assert player.output_latency_ms == 50.0
    player.stop()
