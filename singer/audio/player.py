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
import threading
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

    def __init__(self, blocksize: int = 512):  # math constant: 512 = default PortAudio block in frames
        self.blocksize = blocksize
        self.samplerate: int = 0
        self.channels: int = 0
        self._data: np.ndarray | None = None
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
        self.samplerate = int(samplerate)
        self.channels = data.shape[1]
        self._clock = PlaybackClock(self.samplerate)
        self._clock.reset(0.0)
        logger.info(
            "Loaded %s: %.1f s, %d Hz, %d ch",
            path.name, len(data) / samplerate, samplerate, self.channels,
        )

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

        self._stream = sd.OutputStream(
            samplerate=self.samplerate,
            channels=self.channels,
            dtype="float32",
            blocksize=self.blocksize,
            callback=callback,
            finished_callback=self._on_finished,
        )
        self._stream.start()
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
