"""Audio playback that owns the song timeline.

The whole file is decoded into memory before playback starts: a four-minute
stereo track is under 100 MB, and reading from RAM in the output callback
removes disk I/O as a source of dropouts.

The output callback does one thing -- copy a slice and advance a counter. No
allocation, no logging, no locks (Req 3.5 applies to the input path, but the
same discipline keeps playback glitch-free).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from pathlib import Path

import numpy as np

from singer.audio.clock import PlaybackClock

logger = logging.getLogger(__name__)


class AudioLoadError(RuntimeError):
    """Raised when an audio file cannot be decoded."""


class AudioPlayer:
    """Plays one audio file and reports the song position.

    ``position_ms()`` is the master clock for the whole application: the piano
    roll, and later the scoring pipeline, read time from here and nowhere else.
    """

    def __init__(self, blocksize: int = 512,  # math constant: 512 = default PortAudio block in frames
                 output_latency: str | float = "low"):
        self.blocksize = blocksize
        # PortAudio preset ("low"/"high") or seconds.  Was: argument omitted
        # (= device default, measured 192 ms here); "low" gives ~107 ms.
        self.output_latency_requested: str | float = output_latency
        # Output device chosen by the user (menu "Звук"), by NAME: indices
        # change when devices are plugged in or out, names do not.  None =
        # default output of the lowest-latency host API.
        self.preferred_output_name: str | None = None
        # Rate of the audio currently in memory and of the output stream.
        # Equals source_samplerate until play() adapts the song to the
        # device rate (see _match_device_rate).
        self.samplerate: int = 0
        # Rate of the decoded file, for display; never changes after load.
        self.source_samplerate: int = 0
        self.channels: int = 0
        self._data: np.ndarray | None = None
        # Decoded file at its own rate: every device-rate conversion starts
        # from here, never from an earlier conversion.
        self._source_data: np.ndarray | None = None
        self._stream = None
        self._clock: PlaybackClock | None = None
        self._playing = False
        self._finished = threading.Event()
        self.path: Path | None = None

    # ---- loading -------------------------------------------------------

    def load(self, path: Path) -> None:
        """Decode ``path`` fully into memory."""
        try:
            import soundfile as sf
        except ImportError as exc:  # pragma: no cover - environment issue
            raise AudioLoadError(
                "soundfile is required for playback; install it with 'pip install soundfile'"
            ) from exc

        try:
            data, samplerate = sf.read(str(path), dtype="float32", always_2d=True)
        except Exception as exc:
            raise AudioLoadError(
                f"Could not decode {path.name}: {exc}. "
                "If this is an MP3, your libsndfile may predate MP3 support; "
                "convert the file to WAV and try again."
            ) from exc

        self.path = path
        self._data = data
        self._source_data = data
        self.samplerate = int(samplerate)
        self.source_samplerate = int(samplerate)
        self.channels = data.shape[1]
        self._clock = PlaybackClock(self.samplerate)
        self._clock.reset(0.0)
        logger.info(
            "Loaded %s: %.1f s, %d Hz, %d ch",
            path.name, len(data) / samplerate, samplerate, self.channels,
        )
        # Convert to the output device rate now, while the user is already
        # waiting for the decode, so pressing play starts instantly.  play()
        # re-checks (no-op if the device did not change).
        try:
            import sounddevice as sd
        except Exception:  # no audio stack (tests, CI): play() will re-check
            return
        try:
            self._match_device_rate(sd)
        except Exception as exc:  # never fail a load over an optimisation
            logger.warning("Could not pre-convert to the device rate: %s", exc)

    def load_array(self, data: np.ndarray, samplerate: int) -> None:
        """Play a buffer made in memory (the practice guide tone, 2026-09-28).

        Mono is duplicated to stereo (the songs are stereo, so every output
        the app has opened takes two channels).  Same clock and device-rate
        path as :meth:`load`; ``path`` stays None.
        """
        a = np.asarray(data, dtype=np.float32)
        if a.ndim == 1:
            a = np.repeat(a[:, None], 2, axis=1)  # math constant: 2 = stereo
        self.path = None
        self._data = a
        self._source_data = a
        self.samplerate = int(samplerate)
        self.source_samplerate = int(samplerate)
        self.channels = a.shape[1]
        self._clock = PlaybackClock(self.samplerate)
        self._clock.reset(0.0)

    @property
    def duration_ms(self) -> float:
        if self._data is None:
            return 0.0
        return len(self._data) * 1000.0 / self.samplerate  # math constant: samples → ms

    @property
    def is_loaded(self) -> bool:
        return self._data is not None

    @property
    def is_playing(self) -> bool:
        return self._playing

    # ---- output device selection ---------------------------------------

    @staticmethod
    def _low_latency_output_device(sd) -> tuple[int | None, str]:
        """Pick the default output device of the lowest-latency host API.

        On Windows PortAudio defaults to the MME host API, which reports
        hundreds of milliseconds of output latency no matter what
        ``latency="low"`` asks for -- a measured 392 ms on this project's
        target machine.  The same speakers are also exposed through WASAPI
        and WDM-KS, where the same request yields 10-30 ms.  The host API,
        not the latency hint, is what decides.

        Returns ``(device_index, human_readable_name)``; ``(None, ...)``
        means "keep PortAudio's default", which is also what happens on
        platforms where none of the preferred APIs exist (Linux, macOS).
        """
        preferred = ("WASAPI", "WDM-KS", "Windows DirectSound")
        try:
            hostapis = sd.query_hostapis()
        except Exception:  # pragma: no cover - defensive
            return None, "default"
        for wanted in preferred:
            for api in hostapis:
                if wanted.lower() not in str(api.get("name", "")).lower():
                    continue
                index = api.get("default_output_device", -1)
                if index is not None and index >= 0:
                    return int(index), str(api.get("name"))
        return None, "default"

    @staticmethod
    def list_output_devices(sd) -> list[tuple[int, str]]:
        """(index, name) of output devices on the lowest-latency host API.

        The same headphones/speakers appear once per host API (MME,
        DirectSound, WASAPI, ...); listing one API keeps the menu short and
        guarantees the choice opens on the fast path.
        """
        try:
            hostapis = list(sd.query_hostapis())
        except Exception:
            return []
        _dev, api_name = AudioPlayer._low_latency_output_device(sd)
        api = next((a for a in hostapis if str(a.get("name")) == api_name), None)
        if api is None:
            return []
        out = []
        for idx in api.get("devices", []):
            try:
                info = sd.query_devices(idx)
            except Exception:
                continue
            if int(info.get("max_output_channels", 0)) > 0:
                out.append((int(idx), str(info.get("name", idx))))
        return out

    def _pick_output_device(self, sd) -> tuple[int | None, str]:
        """The user's device if it is still present, else the API default."""
        if self.preferred_output_name:
            for idx, name in self.list_output_devices(sd):
                if name == self.preferred_output_name:
                    return idx, name
            logger.warning(
                "Output device %r not found; using the default output",
                self.preferred_output_name,
            )
        return self._low_latency_output_device(sd)

    def _open_output_stream(self, sd, callback):
        """Open the output stream, preferring a low-latency host API.

        Falls back to PortAudio's default device if the preferred one
        refuses the stream -- WASAPI in shared mode rejects sample rates
        that do not match the device mix format, and a silent song is a
        far worse outcome than a laggy one.
        """
        device, api_name = self._pick_output_device(sd)

        def _open(dev):
            stream = sd.OutputStream(
                samplerate=self.samplerate,
                channels=self.channels,
                dtype="float32",
                blocksize=self.blocksize,
                latency=self.output_latency_requested,
                device=dev,
                callback=callback,
                finished_callback=self._on_finished,
            )
            stream.start()
            return stream

        if device is not None:
            try:
                stream = _open(device)
                logger.info("Output via %s (device %d)", api_name, device)
                return stream
            except Exception as exc:
                logger.warning(
                    "%s output unavailable (%s); falling back to the default device",
                    api_name, exc,
                )
        stream = _open(None)
        logger.info("Output via PortAudio default device")
        return stream

    @staticmethod
    def _device_rate(sd, device: int | None) -> int | None:
        """Mix rate of ``device`` (PortAudio default if None), if known."""
        try:
            info = sd.query_devices(device, "output") if device is None \
                else sd.query_devices(device)
            rate = int(round(float(info["default_samplerate"])))
        except Exception:
            return None
        return rate if rate > 0 else None

    def _match_device_rate(self, sd) -> None:
        """Convert the song to the output device's mix rate, once.

        WASAPI in shared mode only opens at the device mix rate: a 44.1 kHz
        MP3 on a 48 kHz device was refused ("Invalid sample rate") and the
        player fell back to MME/default with ~100 ms more output latency.
        Converting the decoded song once lets the low-latency host API
        open.  The song position is carried over exactly (the clock is
        rebuilt at the new rate and reset to the same ms), and the whole
        track is converted in one piece with an exact rate ratio, so the
        timeline cannot drift: N device frames always equal N / rate
        seconds of song.  Project rule: no per-block rounding in any
        resampling on the timeline (see input.StreamResampler).
        """
        if self._source_data is None:
            return
        device, _api = self._pick_output_device(sd)
        target = self._device_rate(sd, device)
        if target is None or target == self.samplerate:
            return
        pos = self.position_ms()
        latency = self._clock.output_latency_ms if self._clock else 0.0
        if target == self.source_samplerate:
            data = self._source_data
        else:
            t0 = time.perf_counter()
            data = resample_audio(self._source_data, self.source_samplerate, target)
            logger.info(
                "Resampled song %d -> %d Hz for the output device (%.2f s)",
                self.source_samplerate, target, time.perf_counter() - t0,
            )
        self._data = data
        self.samplerate = int(target)
        self._clock = PlaybackClock(self.samplerate, output_latency_ms=latency)
        self._clock.reset(pos)

    # ---- transport -----------------------------------------------------

    def play(self) -> None:
        if self._data is None:
            raise RuntimeError("No audio loaded")
        if self._playing:
            return
        try:
            import sounddevice as sd
        except Exception as exc:  # pragma: no cover - environment issue
            raise AudioLoadError(f"sounddevice unavailable: {exc}") from exc

        self._finished.clear()
        self._match_device_rate(sd)
        data = self._data
        clock = self._clock
        total = len(data)

        def callback(outdata, frames, time_info, status):  # noqa: ARG001
            start = clock.frame_index()
            end = start + frames
            if start >= total:
                outdata[:] = 0
                raise sd.CallbackStop
            if end > total:
                outdata[: total - start] = data[start:total]
                outdata[total - start :] = 0
                clock.advance(total - start)
                raise sd.CallbackStop
            outdata[:] = data[start:end]
            clock.advance(frames)

        self._stream = self._open_output_stream(sd, callback)
        # PortAudio reports latency only once the stream exists. For an
        # OutputStream `latency` may be a scalar; for duplex streams it is
        # (input, output) -- accept both shapes.
        reported = self._stream.latency
        if isinstance(reported, (tuple, list)):
            reported = reported[-1]
        clock.output_latency_ms = float(reported) * 1000.0  # math constant: seconds → ms
        self._playing = True
        logger.info("Playback started, output latency %.1f ms", clock.output_latency_ms)

    def _on_finished(self) -> None:
        self._playing = False
        self._finished.set()

    def pause(self) -> None:
        """Stop the stream but keep the position."""
        if not self._playing:
            return
        pos = self.position_ms()
        self._close_stream()
        self._clock.reset(pos)

    def stop(self) -> None:
        self._close_stream()
        if self._clock is not None:
            self._clock.reset(0.0)

    def seek(self, position_ms: float) -> None:
        """Jump to ``position_ms``, resuming playback if it was running."""
        was_playing = self._playing
        self._close_stream()
        target = max(0.0, min(position_ms, self.duration_ms))
        self._clock.reset(target)
        if was_playing:
            self.play()

    def _close_stream(self) -> None:
        self._playing = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None

    # ---- the clock -----------------------------------------------------

    def position_ms(self) -> float:
        """Song position that is audible right now."""
        if self._clock is None:
            return 0.0
        return min(self._clock.position_ms(), self.duration_ms)

    @property
    def output_latency_ms(self) -> float:
        return self._clock.output_latency_ms if self._clock else 0.0


def resample_audio(data: np.ndarray, rate_in: int, rate_out: int) -> np.ndarray:
    """Band-limited resampling of a whole decoded track (numpy only).

    FFT method: the spectrum is truncated or zero-padded to the new length,
    which is the ideal low-pass for this length.  The signal is zero-padded
    to ``p * 2**k`` samples, ``p/q`` being the reduced rate ratio, so both
    transform lengths are exact and made of small prime factors (fast), and
    the padding keeps the circular wrap in silence.  Output length is
    ``round(n * rate_out / rate_in)``: the whole song is converted with one
    exact ratio, so its timeline cannot drift.  No scipy on purpose (its
    import crashed CPython 3.13.0 on the Windows toolchain, see input.py).

    ``data`` is (frames, channels) float32; returns the same layout.
    """
    rate_in, rate_out = int(rate_in), int(rate_out)
    if rate_in <= 0 or rate_out <= 0:
        raise ValueError(f"rates must be positive, got {rate_in} -> {rate_out}")
    x = np.asarray(data, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    if rate_in == rate_out:
        return x.copy()
    n_in = x.shape[0]
    n_out = int(round(n_in * rate_out / rate_in))
    g = math.gcd(rate_in, rate_out)
    p, q = rate_in // g, rate_out // g
    pad = 4096  # math constant: guard samples so the circular wrap stays in silence
    m = _next_smooth(-(-(n_in + pad) // p))
    big_n, big_m = p * m, q * m
    out = np.empty((n_out, x.shape[1]), dtype=np.float32)
    for ch in range(x.shape[1]):
        buf = np.zeros(big_n, dtype=np.float64)
        buf[:n_in] = x[:, ch]
        spec = np.fft.rfft(buf)
        del buf
        new = np.zeros(big_m // 2 + 1, dtype=np.complex128)
        k = min(spec.size, new.size)
        new[:k] = spec[:k]
        del spec
        y = np.fft.irfft(new, big_m) * (big_m / big_n)
        out[:, ch] = y[:n_out]
    return out


def _next_smooth(n: int) -> int:
    """Smallest integer >= n whose prime factors are all in {2, 3, 5, 7}.

    FFT sizes made of small primes are fast; a power of two alone can
    overshoot by up to 2x (a 4-minute song took ~6 s, now ~1 s).
    """
    n = max(1, int(n))
    best = None
    p2 = 1
    while p2 < 2 * n:
        p3 = p2
        while p3 < 2 * n:
            p5 = p3
            while p5 < 2 * n:
                p7 = p5
                while p7 < n:
                    p7 *= 7
                if best is None or p7 < best:
                    best = p7
                p5 *= 5
            p3 *= 3
        p2 *= 2
    return best
