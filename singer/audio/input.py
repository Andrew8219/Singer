"""Audio input stream with a worker thread for resampling and time-stamping.

The PortAudio callback is deliberately tiny -- it only copies samples into the
ring buffer and bumps counters. Everything else (resampling to 16 kHz,
song-time computation, logging) runs in the worker thread so it can allocate,
sleep, and use libraries without causing xruns.

PortAudio swallows exceptions raised inside the callback, so we never raise
from :meth:`_callback`. Instead we store the error on a flag and re-raise it
from the worker side where it can be handled normally.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from singer.audio.ringbuffer import RingBuffer

logger = logging.getLogger(__name__)

PITCH_SAMPLE_RATE = 16000  # math constant: pitch backends expect 16 kHz audio


@dataclass
class AudioConfig:
    """Parameters for a sounddevice stream."""

    sample_rate: int
    blocksize: int
    device: Optional[int | str] = None
    channels: int = 1
    dtype: str = "float32"
    latency: str | float = "low"


@dataclass
class InputStats:
    """Counters that are updated live during capture.

    Two distinct loss counters with no guesswork (Req 3.6 / 3.7):

    * ``driver_xruns`` -- number of times PortAudio reported an xrun flag
      (input overflow or underflow).  We do NOT convert this to a sample
      count because the driver never tells us how many samples were
      actually lost; an event count is the only honest number.
    * ``ring_buffer_dropped`` -- samples dropped by :class:`RingBuffer`
      because the reader fell behind.  This number is known exactly from
      the ring's counter: it's the tail of each incoming block that did
      not fit.
    """

    driver_xruns: int = 0
    ring_buffer_dropped: int = 0
    blocks_processed: int = 0
    callback_errors: int = 0
    escalated_blocksize: bool = False

    @property
    def xrun_count(self) -> int:
        """Alias of ``driver_xruns`` kept for backwards compatibility."""
        return self.driver_xruns

    @property
    def lost_samples(self) -> int:
        """Alias of ``ring_buffer_dropped`` kept for backwards compatibility."""
        return self.ring_buffer_dropped


class InputStream:
    """Capture microphone audio, resample it, and hand blocks to a callback.

    Args:
        config: Stream parameters (device, sample_rate, blocksize, etc.).
        ring_buffer: Pre-sized :class:`RingBuffer`. Its capacity should be at
            least ``config.sample_rate * buffer_size_s``.
        get_position_ms: A callable returning the current song position on the
            shared timeline in milliseconds. In production this is
            ``AudioPlayer.position_ms``; for tests it is a mock clock.
        input_latency_ms: Measured loopback latency for the current device.
            Until calibration has been run this is 0.0 and a warning is
            emitted so the user knows timing may be off.
        on_audio_block: Invoked from the worker thread with every resampled
            16 kHz block: ``(samples_16k, song_time_first_sample_ms)``. May be
            ``None`` for tests that only care about the raw ring buffer.
        pitch_sample_rate: Sample rate the pitch backends expect. Defaults to
            16000 Hz.
    """

    def __init__(
        self,
        config: AudioConfig,
        ring_buffer: RingBuffer,
        get_position_ms: Callable[[], float],
        input_latency_ms: float = 0.0,
        on_audio_block: Optional[Callable[[np.ndarray, float], None]] = None,
        pitch_sample_rate: int = PITCH_SAMPLE_RATE,
    ) -> None:
        self.config: AudioConfig = config
        self.active_blocksize: int = config.blocksize
        self.ring_buffer: RingBuffer = ring_buffer
        self.get_position_ms: Callable[[], float] = get_position_ms
        self.input_latency_ms: float = float(input_latency_ms)
        self.on_audio_block = on_audio_block
        self.pitch_sample_rate: int = pitch_sample_rate

        self._stream = None
        self._worker: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._callback_error: Optional[BaseException] = None
        self._stats_lock = threading.Lock()
        # ---- honest xrun accounting (no allocations in the callback) ----
        # Only _callback increments driver_xruns; only the worker reads and
        # logs it.  A single int counter is atomic on CPython; the lock is
        # held only when we build the full InputStats snapshot for callers.
        self._driver_xruns: int = 0
        # Single pre-allocated slot: callback sets this to True when any
        # xrun flag fired; worker clears it after logging.  No list, no
        # str(status), no allocations on the hot callback path.
        self._xrun_pending: bool = False
        # callback_errors is small-integer atomic in practice but we still
        # route it through the stats snapshot for consistency.
        self._callback_errors: int = 0
        self._blocks_processed: int = 0
        self._resampler = StreamResampler(config.sample_rate, pitch_sample_rate)

        if self.input_latency_ms == 0.0:
            logger.warning(
                "Input latency is uncalibrated (0.0 ms). Song-time of captured "
                "frames may be shifted by the real hardware capture latency. "
                "Run the loopback calibrator for accurate scoring."
            )

    # ---- public API ------------------------------------------------------

    @property
    def stats(self) -> InputStats:
        with self._stats_lock:
            return InputStats(
                driver_xruns=self._driver_xruns,
                ring_buffer_dropped=self.ring_buffer.dropped_samples,
                blocks_processed=self._blocks_processed_snapshot(),
                callback_errors=self._callback_errors,
                escalated_blocksize=self._escalated_flag,
            )

    # ---- small snapshot helpers (read atomically under the stats lock) ---

    _blocks_processed: int = 0

    def _blocks_processed_snapshot(self) -> int:
        return getattr(self, "_blocks_processed", 0)

    @property
    def _escalated_flag(self) -> bool:
        # math constant: 512 = escalation target in frames
        return self.active_blocksize != self.config.blocksize and self.active_blocksize >= 512

    def start(self) -> None:
        """Start the capture stream and worker thread."""
        if self._stream is not None:
            return
        self._stop_event.clear()
        # Reset the honest counters before the stream produces new events.
        self._driver_xruns = 0
        self._xrun_pending = False
        self._callback_errors = 0
        self._blocks_processed = 0
        self.ring_buffer.reset()
        self._resampler.reset()
        self._open_stream()
        self._worker = threading.Thread(
            target=self._worker_run, name="singer-audio-input", daemon=True
        )
        self._worker.start()
        logger.info(
            "InputStream started: device=%s sr=%d blocksize=%d",
            self.config.device, self.config.sample_rate, self.active_blocksize,
        )

    def stop(self) -> None:
        """Stop the capture stream and worker, logging any pending xruns."""
        self._stop_event.set()
        worker = self._worker
        if worker is not None:
            worker.join(timeout=2.0)
            if worker.is_alive():  # pragma: no cover - thread stuck
                logger.warning("InputStream worker did not exit cleanly")
            self._worker = None
        self._close_stream()
        self._flush_pending_xrun_logs()

    # ---- stream lifecycle ------------------------------------------------

    @staticmethod
    def _rate_mismatch_note(requested_hz: int, actual_hz: float) -> str | None:
        """Explain a device/requested rate mismatch as pitch shift, if any.

        A silent mismatch retunes every tracked pitch by
        ``1200*log2(actual/requested)`` cents (a 44100 Hz mic behind a
        48000 Hz assumption reads ~148 cents flat) and skews every
        timestamp the same ratio.  Returns the human-readable warning or
        ``None`` when the rates agree within 1 Hz.
        """
        if abs(float(actual_hz) - requested_hz) < 1.0:
            return None
        cents = 1200.0 * math.log2(float(actual_hz) / requested_hz)
        return (
            f"input device runs at {actual_hz:.0f} Hz, not the requested "
            f"{requested_hz} Hz: tracked pitch shifts by {cents:+.0f} cents "
            f"and timestamps skew — set audio.sample_rate to the device rate"
        )

    def _open_stream(self) -> None:
        try:
            import sounddevice as sd
        except ImportError as exc:  # pragma: no cover - env check
            raise RuntimeError("sounddevice is required for audio capture") from exc
        self._stream = sd.InputStream(
            device=self.config.device,
            samplerate=self.config.sample_rate,
            blocksize=self.active_blocksize,
            channels=self.config.channels,
            dtype=self.config.dtype,
            latency=self.config.latency,
            callback=self._callback,
        )
        self._stream.start()
        note = self._rate_mismatch_note(
            self.config.sample_rate,
            float(getattr(self._stream, "samplerate", self.config.sample_rate)),
        )
        if note is not None:
            logger.warning("InputStream %s", note)

    def _close_stream(self) -> None:
        stream, self._stream = self._stream, None
        if stream is None:
            return
        try:
            stream.stop()
            stream.close()
        except Exception:  # pragma: no cover - defensive
            pass

    def _reopen_with_escalated_blocksize(self) -> None:
        """Restart the stream with blocksize doubled after xruns (Req 3.4)."""
        # math constant: 512 = escalation target in frames (matches config blocksize option)
        if self.active_blocksize >= 512:
            return
        self._close_stream()
        self.active_blocksize = 512  # math constant: цель эскалации в кадрах (см. выше)
        # escalated_blocksize on InputStats is now derived from
        # active_blocksize != config.blocksize, so no separate flag to flip.
        logger.warning(
            "Escalating InputStream blocksize from %d to %d after xrun(s)",
            self.config.blocksize, self.active_blocksize,
        )
        self._open_stream()

    # ---- callback (real time, DO NOT ALLOCATE / LOG / RAISE) -------------

    def _callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        try:
            mono = indata[:, 0] if indata.ndim > 1 else indata
            self.ring_buffer.write(mono)

            if status:
                # PortAudio `status` is truthy when any xrun flag is set.
                # - ZERO ALLOCATIONS here: no str(status), no list append.
                # - We do NOT estimate lost sample count from `frames`:
                #   `frames` is the size of the block we *received*, not
                #   what the driver dropped.  PortAudio never tells us the
                #   real number, so an event count is the only honest value.
                # - RingBuffer internally tracks `dropped_samples` for the
                #   case where WE are the bottleneck (reader lag).
                self._driver_xruns += 1
                self._xrun_pending = True
        except BaseException as exc:  # noqa: BLE001 - MUST NOT leak from callback
            # PortAudio would silently swallow the exception and the stream
            # would just stall, so we remember it and re-raise from the
            # worker where the application can actually deal with it.
            self._callback_error = exc
            self._callback_errors += 1

    # ---- worker thread ---------------------------------------------------

    def _worker_run(self) -> None:
        min_read = self.active_blocksize
        try:
            while not self._stop_event.is_set():
                self._flush_pending_xrun_logs()
                if self._callback_error is not None:
                    # Re-raise callback errors where the application can see
                    # them -- but keep the thread alive so stop() can be
                    # called cleanly. In production a supervisor thread would
                    # tear the stream down.
                    logger.error(
                        "Audio callback error: %s", self._callback_error,
                        exc_info=self._callback_error,
                    )
                    self._callback_error = None

                # Escalate blocksize once after the first xrun if we are
                # still on the small block size (Req 3.4).
                s = self.stats
                if s.xrun_count > 0 and not s.escalated_blocksize and self.active_blocksize < 512:  # math constant: 512 = escalation target in frames
                    self._reopen_with_escalated_blocksize()
                    min_read = self.active_blocksize

                block = self.ring_buffer.read(min_read)
                if block is None:
                    time.sleep(0.001)  # math constant: 1 ms poll interval (timing, not scoring)
                    continue
                self._blocks_processed += 1

                samples_16k = self._resample(block)

                # Song-time of the FIRST sample in the block we just read.
                # We subtract the block duration and hardware latency from
                # the current playback position because those samples were
                # captured some small amount of time ago.
                block_duration_ms = 1000.0 * len(block) / self.config.sample_rate  # math constant: samples → ms
                playback_now_ms = self.get_position_ms()
                song_time_first_ms = max(0.0, playback_now_ms - block_duration_ms - self.input_latency_ms)

                if self.on_audio_block is not None:
                    self.on_audio_block(samples_16k, song_time_first_ms)
        except Exception as exc:  # pragma: no cover - unexpected
            logger.exception("InputStream worker crashed: %s", exc)

    def _resample(self, block: np.ndarray) -> np.ndarray:
        """Resample ``block`` from ``config.sample_rate`` to ``pitch_sample_rate``.

        Stateful (see :class:`StreamResampler`): consecutive blocks are
        treated as one continuous signal.  The old per-block version
        rounded ``n_in * 16000 / 48000`` for every block — 256 in -> 85
        out instead of 85.33 — so each block silently lost a third of an
        output sample.  With the production blocksize of 256 that
        compressed the 16 kHz stream by 0.39 %: frame timestamps (derived
        from the sample count) fell behind the song by ~3.9 ms per second
        (~0.7 s by the end of a song, beyond the 150 ms alignment window)
        and every pitch read ~7 cents sharp.  Invisible in the tests,
        which all used blocksize 480 (divisible by 3).

        Linear interpolation on numpy only (no librosa/scipy in the hot
        worker path: importing them crashed the CPython 3.13.0 regex
        compiler on the Windows toolchain).  48 kHz -> 16 kHz keeps the
        0-8 kHz band, covering the 65-1200 Hz vocal range we score.
        """
        if self.config.sample_rate == self.pitch_sample_rate:
            return block.astype(np.float32, copy=False)
        return self._resampler.process(block)

    def _flush_pending_xrun_logs(self) -> None:
        """Log any pending xrun events from the callback side.

        The callback side only flips a single bool and bumps an int counter;
        all string allocation + I/O happen HERE, on the worker, where allocation is
        safe and cheap.  We log at most one message per flush (collapsing
        repeated xruns that fired while the worker was busy is fine: the counter
        value is what matters).
        """
        if not self._xrun_pending:
            return
        self._xrun_pending = False
        # The string is formed HERE in the worker, not in the callback.
        logger.info(
            "InputStream PortAudio xrun(s) reported by the driver (total events this stream: %d)",
            self._driver_xruns,
        )

    # ---- helpers for tests (no sounddevice needed) -----------------------

    def simulate_callback(self, samples: np.ndarray, status_flags=None) -> None:
        """Feed ``samples`` as if they came from a real PortAudio callback.

        Tests use this instead of :meth:`start` so they run without a
        microphone or sound device driver present.
        """
        frames = samples.shape[0]
        if samples.ndim == 1:
            indata = samples.reshape(-1, 1)
        else:
            indata = samples
        self._callback(indata, frames, None, status_flags)


class StreamResampler:
    """Linear-interpolation resampler that is continuous across blocks.

    Output sample ``j`` sits at the global input position
    ``(j + 0.5) * in_rate / out_rate - 0.5`` (sample centres aligned, as
    before), counted from the first sample after :meth:`reset` — not from
    the start of each block.  So ``N`` input samples always yield
    ``N * out_rate / in_rate`` outputs (+/- 1), whatever the blocksize,
    and the output stays on one uniform grid (no per-block phase jump).
    Keeps one input sample of history so the interpolation can straddle
    a block boundary.
    """

    def __init__(self, in_rate: int, out_rate: int) -> None:
        if in_rate <= 0 or out_rate <= 0:
            raise ValueError(f"rates must be positive, got {in_rate!r} -> {out_rate!r}")
        self.in_rate = int(in_rate)
        self.out_rate = int(out_rate)
        self._step = self.in_rate / self.out_rate
        self.reset()

    def reset(self) -> None:
        """Fresh stream: global input index 0, no history."""
        self._n_out_done = 0          # outputs produced since reset
        self._in_seen = 0             # inputs consumed since reset
        self._tail = np.zeros(0, dtype=np.float32)  # last input sample(s)

    def process(self, block: np.ndarray) -> np.ndarray:
        block = np.asarray(block, dtype=np.float32).ravel()
        if block.size == 0:
            return np.zeros(0, dtype=np.float32)
        buf = np.concatenate([self._tail, block]) if self._tail.size else block
        buf_start = self._in_seen - self._tail.size   # global index of buf[0]
        last = buf_start + buf.size - 1                # newest global index
        self._in_seen += block.size
        # Global position of output j, computed from j (not accumulated) so
        # float error cannot build up over a long take.
        j0 = self._n_out_done
        first_pos = (j0 + 0.5) * self._step - 0.5
        if first_pos > last:
            self._tail = buf[-1:].copy()
            return np.zeros(0, dtype=np.float32)
        n = int(np.floor((last - first_pos) / self._step)) + 1
        j = np.arange(j0, j0 + n, dtype=np.float64)
        pos = (j + 0.5) * self._step - 0.5
        np.clip(pos, 0.0, None, out=pos)
        local = pos - buf_start
        idx0 = np.floor(local).astype(np.int64)
        idx1 = np.minimum(idx0 + 1, buf.size - 1)
        frac = (local - idx0).astype(np.float32)
        out = buf[idx0] * (1.0 - frac) + buf[idx1] * frac
        self._n_out_done += n
        # Every future output lies beyond `last`, so only the newest input
        # sample can still be a left neighbour.
        self._tail = buf[-1:].copy()
        return out.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Choosing the microphone (2026-09-26: "добавь выбор ввода")
# ---------------------------------------------------------------------------

def list_input_devices(sd) -> list[tuple[int, str]]:
    """(index, name) of the capture devices on PortAudio's default host API.

    The take has always opened the default host API's default input (MME
    on Windows), which accepts the configured 48 kHz on any device;
    listing the same API keeps every choice openable with the same
    settings.  Any sounddevice failure gives [] (the menu then offers only
    "по умолчанию").
    """
    try:
        default_api = sd.default.hostapi
        if default_api is None or int(default_api) < 0:
            default_api = 0
        api = sd.query_hostapis(int(default_api))
    except Exception:
        return []
    out: list[tuple[int, str]] = []
    for idx in api.get("devices", []):
        try:
            info = sd.query_devices(idx)
        except Exception:
            continue
        if int(info.get("max_input_channels", 0)) > 0:
            out.append((int(idx), str(info.get("name", idx))))
    return out


def resolve_input_device(name: str | None, devices: list[tuple[int, str]]) -> int | None:
    """Index for a remembered device name; None = system default.

    Matched by name, not index: indices change when a USB microphone is
    plugged in or out.  A name that is gone falls back to the default
    instead of opening a wrong device.
    """
    if not name:
        return None
    for idx, n in devices:
        if n == name:
            return idx
    for idx, n in devices:          # MME truncates names to 31 chars
        if n and (name.startswith(n) or n.startswith(name)):
            return idx
    return None
