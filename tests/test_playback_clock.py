"""Tests for the playback clock (no audio device required)."""

import pytest

from singer.audio.clock import PlaybackClock


def test_starts_at_zero():
    clock = PlaybackClock(48000, output_latency_ms=0.0)
    clock.reset(0.0)
    assert clock.position_ms() == 0.0


def test_position_follows_frames():
    clock = PlaybackClock(48000, output_latency_ms=0.0)
    clock.reset(0.0)
    clock.advance(48000)
    assert abs(clock.position_ms() - 1000.0) < 1e-9


def test_latency_is_subtracted():
    """Frames handed to the driver are not yet audible."""
    clock = PlaybackClock(48000, output_latency_ms=20.0)
    clock.reset(0.0)
    clock.advance(4800)                    # 100 ms written
    assert abs(clock.position_ms() - 80.0) < 1e-9


def test_position_never_goes_negative():
    """At the very start, less is written than the latency covers."""
    clock = PlaybackClock(48000, output_latency_ms=50.0)
    clock.reset(0.0)
    clock.advance(480)                     # 10 ms written, 50 ms latency
    assert clock.position_ms() == 0.0


def test_seek_offsets_position_and_frame_index():
    clock = PlaybackClock(44100, output_latency_ms=0.0)
    clock.reset(5000.0)
    assert abs(clock.position_ms() - 5000.0) < 1e-9
    assert clock.frame_index() == 44100 * 5
    clock.advance(44100)
    assert abs(clock.position_ms() - 6000.0) < 1e-9
    assert clock.frame_index() == 44100 * 6


def test_monotonic_under_repeated_advance():
    clock = PlaybackClock(48000, output_latency_ms=10.0)
    clock.reset(0.0)
    previous = clock.position_ms()
    for _ in range(500):
        clock.advance(512)
        current = clock.position_ms()
        assert current >= previous
        previous = current


def test_advance_rejects_negative():
    clock = PlaybackClock(48000)
    with pytest.raises(ValueError):
        clock.advance(-1)
