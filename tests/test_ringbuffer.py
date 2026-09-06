"""Tests for singer.audio.ringbuffer.

These tests exercise the ring buffer WITHOUT any real sound device -- they
push samples in directly and verify the internal state. The wrap-around path
where writes/reads straddle the end of the backing array is covered
explicitly.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from singer.audio.ringbuffer import RingBuffer


def _fill(pattern_start: int, n: int) -> np.ndarray:
    return np.arange(pattern_start, pattern_start + n, dtype=np.float32)


def test_constructor_rejects_zero_capacity():
    with pytest.raises(ValueError):
        RingBuffer(0)


def test_write_and_read_basic():
    rb = RingBuffer(32)
    assert rb.available == 0
    assert rb.read(1) is None

    rb.write(_fill(0, 8))
    assert rb.available == 8
    got = rb.read(8)
    assert got is not None
    np.testing.assert_array_equal(got, _fill(0, 8))
    assert rb.available == 0


def test_available_counter_is_exact():
    rb = RingBuffer(100)
    for i in range(10):
        rb.write(np.arange(i * 7, (i + 1) * 7, dtype=np.float32))
        assert rb.available == (i + 1) * 7
    for i in range(10):
        assert rb.read(7).shape == (7,)
        assert rb.available == (9 - i) * 7


def test_wrap_around_write_reads_back_sample_exact(tmp_path=None):
    """Write in two chunks so the second one lands at the start of the buffer.

    This forces the two-copy path inside ``write`` / ``read`` so we know
    np.copyto across the boundary actually works (this catches off-by-one
    mistakes in the slice arithmetic).
    """
    CAP = 64
    rb = RingBuffer(CAP)
    # First write to move the write pointer near the end.
    rb.write(_fill(0, 48))
    # Drain almost everything so read pointer follows.
    rb.read(47)
    assert rb.available == 1
    # (Private pointer fields removed -- the monotonic counters SPSC scheme
    # derives positions on the fly; correctness is checked via data round-trip.)

    # Now write a big block that must straddle the end.
    big = _fill(100, 30)  # len 30 -- first 16 from 48->64, then 14 from 0->14
    rb.write(big)
    assert rb.available == 31  # 1 leftover + 30
    # Drop the leftover so we get exactly our big block next.
    rb.read(1)
    got = rb.read(30)
    np.testing.assert_array_equal(got, big,
        err_msg="Wrap-around read does not match written sample-by-sample")


def test_wrap_around_synthetic_sine_continuity():
    """Synthetic signal through the boundary -- read matches write exactly.

    We set the pointers via write/read pairs that produce the wrap case in
    the ring buffer's two-copy path.  Private pointer fields are not
    inspected -- the monotonic-counter SPSC scheme derives them implicitly;
    correctness is verified via exact sample round-trip.
    """
    cap = 8
    rb = RingBuffer(cap)
    t = np.linspace(0, 1.0, 100, dtype=np.float32, endpoint=False)
    signal = np.sin(2 * np.pi * 3.5 * t, dtype=np.float32)
    # Stage 1: fill exactly cap-1 = 7 samples. After: 7 available.
    rb.write(signal[:7])
    # Drain cap-4=4 samples. 3 remain (indices 4..6 of the original signal).
    rb.read(4)
    assert rb.available == 3
    # Now write a 3-sample block: one at the tail, then two at the head.
    across = signal[50 : 50 + 3].copy()
    rb.write(across)
    assert rb.available == 6
    # Drain the 3 lingering (before the wrap-around write).
    rb.read(3)
    assert rb.available == 3
    # Now the wrap-wrapped samples across are next.
    got = rb.read(3)
    assert got is not None
    np.testing.assert_allclose(got, across, atol=1e-7, rtol=0)


def test_overflow_drops_incoming_newest_and_counts_losses():
    """Overflow policy: the RING drops incoming (newest) samples it cannot fit.

    The producer never touches the read pointer -- each monotonic counter is
    owned by exactly one thread (SPSC invariant).  Therefore old data already
    accepted into the ring is NEVER evicted; we only drop the tail of the
    *incoming* block and count it in dropped_samples (aliased as lost_samples
    for backwards compatibility).
    """
    CAP = 8
    rb = RingBuffer(CAP)
    # Fill the buffer completely: 0..7
    rb.write(_fill(0, 8))
    assert rb.dropped_samples == 0
    assert rb.lost_samples == 0  # alias
    # Now try to write 3 MORE samples (8,9,10) while buffer is full.
    # All 3 incoming samples are dropped.  Old data 0..7 is untouched.
    rb.write(_fill(8, 3))
    assert rb.dropped_samples == 3
    assert rb.lost_samples == 3
    # available == capacity (we kept the old 8 and dropped the new 3).
    assert rb.available == CAP
    # What we read back is the ORIGINAL 8 oldest values (the new ones were dropped).
    expected = _fill(0, 8)
    got = rb.read(8)
    np.testing.assert_array_equal(got, expected)


def test_overflow_partial_accept_prefix_when_some_free_space():
    """If some free space exists we accept the prefix and drop only the suffix."""
    CAP = 8
    rb = RingBuffer(CAP)
    rb.write(_fill(0, 6))  # 6 used, 2 free
    assert rb.available == 6
    # Now write 5 more samples (6,7,8,9,10): only 2 fit (6,7); 3 are dropped (8,9,10).
    rb.write(_fill(6, 5))
    assert rb.dropped_samples == 3
    assert rb.available == 8
    # The ring contains the original 0..5 plus the accepted prefix 6..7.
    got = rb.read(8)
    expected = _fill(0, 8)
    np.testing.assert_array_equal(got, expected)


def test_peek_does_not_advance_read_pointer():
    rb = RingBuffer(64)
    rb.write(_fill(0, 10))
    a = rb.peek(5)
    b = rb.peek(5)
    np.testing.assert_array_equal(a, b)
    assert rb.available == 10  # still all there, nothing consumed


def test_reset_clears_counters_and_data():
    rb = RingBuffer(16)
    rb.write(np.ones(10, dtype=np.float32))
    rb.read(4)
    assert rb.lost_samples == 0
    rb.write(np.ones(20, dtype=np.float32))  # overflow a little
    assert rb.lost_samples > 0
    rb.reset()
    assert rb.available == 0
    assert rb.lost_samples == 0
    assert rb.total_written == 0
    assert rb.read(1) is None


def test_concurrent_single_producer_single_consumer_no_loss_under_load():
    """SPSC sanity check -- writes and reads in two threads should not corrupt.

    This does NOT assert zero lost_samples because it depends on OS
    scheduling, but it asserts that every value we DO read back belongs to
    the contiguous arithmetic progression the writer emitted.
    """
    CAP = 1024
    rb = RingBuffer(CAP)
    N_WRITES = 50_000
    errors: list[str] = []
    consumed: list[int] = []

    def writer():
        for i in range(N_WRITES):
            rb.write(np.array([i], dtype=np.int32).astype(np.float32))

    def reader():
        expected = 0
        seen = 0
        deadline = time.perf_counter() + 10.0
        while seen < N_WRITES and time.perf_counter() < deadline:
            chunk = rb.read(min(128, rb.available))
            if chunk is None:
                time.sleep(0.0005)
                continue
            for v in chunk:
                val = int(round(float(v)))
                if val < expected:
                    errors.append(f"went backwards: {val} < {expected}")
                expected = val + 1
                seen += 1
        consumed.append(seen)

    tw = threading.Thread(target=writer, daemon=True)
    tr = threading.Thread(target=reader, daemon=True)
    tw.start()
    tr.start()
    tw.join(timeout=15)
    tr.join(timeout=15)
    assert not errors, "\n".join(errors)
    assert consumed[0] > 0  # we got at least something
