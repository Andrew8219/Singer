"""Lock-free (single-producer/single-consumer) ring buffer for audio.

One thread writes (the PortAudio callback), one thread reads (the worker).
Synchronisation is done with two monotonic counters, ``_total_written`` and
``_total_read``, each of which is modified by exactly one thread.  The number
of available samples is their difference.  No locks are taken on any hot
path, so the callback never blocks on the worker allocating memory.

The callback path does zero allocations and only performs two ``np.copyto``
calls into a pre-allocated buffer plus a handful of integer stores.

Overflow policy: if the reader has fallen behind and new data would exceed
the ring capacity, the INCOMING (newest) samples that do not fit are dropped
and counted in ``dropped_samples``.  The producer never touches the read
pointer, which keeps the SPSC invariant: each counter is owned by exactly
one writer.  Dropping new data instead of old is the right choice for this
application: a short gap at the *end* of a note is less visible to scoring
than a hole at the *start* of a note (which would look like the singer
started late).
"""

from __future__ import annotations

from typing import Optional

import numpy as np


class RingBuffer:
    """Pre-allocated circular sample buffer (lock-free SPSC).

    Args:
        capacity_samples: Total number of samples the buffer can hold. Must be
            large enough for at least ``audio.buffer_size_s`` seconds of audio
            so the worker thread can fall behind a little without dropping
            frames.
        dtype: Numpy dtype for the stored samples. Always use ``np.float32``
            for audio.
    """

    def __init__(self, capacity_samples: int, dtype=np.float32) -> None:
        if capacity_samples <= 0:
            raise ValueError("capacity_samples must be positive")
        self._capacity: int = int(capacity_samples)
        self._buffer: np.ndarray = np.zeros(self._capacity, dtype=dtype)
        self._total_written: int = 0
        self._total_read: int = 0
        self._dropped_samples: int = 0

    # ---- properties ------------------------------------------------------

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def available(self) -> int:
        """Samples currently available to read."""
        return self._total_written - self._total_read

    @property
    def lost_samples(self) -> int:
        """Samples that had to be dropped because the reader lagged behind.

        Alias of :attr:`dropped_samples` kept for backwards compatibility
        with callers that read the old field name.
        """
        return self._dropped_samples

    @property
    def dropped_samples(self) -> int:
        """Incoming samples that were dropped because the buffer was full."""
        return self._dropped_samples

    @property
    def total_written(self) -> int:
        """Total number of samples ever accepted by write()."""
        return self._total_written

    @property
    def dtype(self) -> np.dtype:
        return self._buffer.dtype

    # ---- operations ------------------------------------------------------

    def reset(self) -> None:
        """Reset positions and counters to the empty state.

        Only safe to call when the buffer is quiescent (no writer running).
        """
        self._total_written = 0
        self._total_read = 0
        self._dropped_samples = 0
        self._buffer.fill(0)

    def write(self, samples: np.ndarray) -> None:
        """Append ``samples`` to the buffer.

        Called from the audio callback. Must not allocate, print, or block.

        Overflow: if there is not enough free space, any suffix of the
        incoming data that does not fit is dropped and counted in
        ``dropped_samples``.  Old data already in the buffer is never
        touched: the read counter is owned by the consumer.
        """
        n: int = samples.shape[0]
        if n == 0:
            return

        cap = self._capacity
        # SPSC-safe: only the writer modifies _total_written, so this
        # snapshot is self-consistent.  _total_read is only *read* here
        # (written by the other thread); an older value is harmless because
        # it would make free_space appear smaller than reality, i.e. we
        # might drop a sample we could have kept, but never corrupt data.
        available = self._total_written - self._total_read
        free = cap - available

        if n > free:
            accept = free
            drop = n - free
            self._dropped_samples += drop
        else:
            accept = n
            drop = 0

        if accept == 0:
            # Nothing fits -- all incoming samples are dropped.  We do NOT
            # bump total_written because it reflects samples actually
            # stored in the ring; available must therefore remain == cap.
            # dropped_samples already tracks the loss count above.
            return

        write_pos = self._total_written % cap
        first = min(accept, cap - write_pos)
        if first > 0:
            np.copyto(
                self._buffer[write_pos : write_pos + first],
                samples[:first],
            )
        second = accept - first
        if second > 0:
            np.copyto(self._buffer[:second], samples[first:first + second])

        self._total_written += accept

    def read(self, n_samples: int) -> Optional[np.ndarray]:
        """Read up to ``n_samples`` from the buffer.

        Called from the worker thread.  The output array is allocated
        *before* we confirm availability, so the allocation can never
        block the producer (no locks, shared state is only touched after
        allocation).

        Returns:
            A 1-D ``np.ndarray`` of length ``n_samples`` if enough data is
            available, otherwise ``None``.
        """
        if n_samples <= 0:
            return None

        # 1. Allocate output OUTSIDE any "critical section" -- the producer
        #    never waits for this.
        out: np.ndarray = np.empty(n_samples, dtype=self._buffer.dtype)

        # 2. Snapshot ownership counters.  SPSC invariant: only *this*
        #    thread writes _total_read, so our read of _total_written is the
        #    only "foreign" value; a stale (smaller) value is safe: we'll
        #    return None even though new data arrived, which the caller
        #    handles by retrying on the next loop.
        cap = self._capacity
        available = self._total_written - self._total_read
        if available < n_samples:
            return None

        # 3. Copy the two contiguous chunks from the ring into the output.
        read_pos = self._total_read % cap
        first = min(n_samples, cap - read_pos)
        if first > 0:
            out[:first] = self._buffer[read_pos : read_pos + first]
        second = n_samples - first
        if second > 0:
            out[first:] = self._buffer[:second]

        # 4. Publish our new read position *after* the data is in `out`.
        self._total_read += n_samples
        return out

    def peek(self, n_samples: int) -> Optional[np.ndarray]:
        """Like :meth:`read` but does not advance the read pointer."""
        if n_samples <= 0:
            return None

        out: np.ndarray = np.empty(n_samples, dtype=self._buffer.dtype)

        cap = self._capacity
        available = self._total_written - self._total_read
        if available < n_samples:
            return None

        read_pos = self._total_read % cap
        first = min(n_samples, cap - read_pos)
        if first > 0:
            out[:first] = self._buffer[read_pos : read_pos + first]
        second = n_samples - first
        if second > 0:
            out[first:] = self._buffer[:second]
        return out
