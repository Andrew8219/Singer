"""Sample-accurate playback clock.

Everything in Singer lives on one timeline: the position inside the song.
That position is derived from the number of audio frames the output stream has
consumed, never from ``time.time()`` -- wall-clock drifts against the sound card
and would silently desynchronise the chart from the music.

This module holds the arithmetic only, so it can be tested without an audio
device.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PlaybackClock:
    """Convert a frame counter into a song position in milliseconds.

    Args:
        sample_rate: Frames per second of the output stream.
        output_latency_ms: Delay between a frame being handed to the driver and
            it being audible. Frames already written but not yet heard must not
            count towards the position, otherwise the chart runs ahead of the
            music by exactly one buffer.
    """

    sample_rate: int
    output_latency_ms: float = 0.0

    _frames_written: int = 0
    _start_offset_ms: float = 0.0

    # ---- state ---------------------------------------------------------

    def reset(self, position_ms: float = 0.0) -> None:
        """Rewind the clock to ``position_ms``."""
        self._frames_written = 0
        self._start_offset_ms = float(position_ms)

    def advance(self, frames: int) -> None:
        """Record that ``frames`` more frames were handed to the driver."""
        if frames < 0:
            raise ValueError("frames must be non-negative")
        self._frames_written += frames

    # ---- queries -------------------------------------------------------

    @property
    def frames_written(self) -> int:
        return self._frames_written

    @property
    def written_ms(self) -> float:
        """Position of the most recently written frame (runs ahead of sound)."""
        # math constant: 1000.0 converts frames-per-second into ms (samples → ms)
        return self._start_offset_ms + self._frames_written * 1000.0 / self.sample_rate

    def position_ms(self) -> float:
        """Song position that is audible right now.

        Never returns less than the start offset: at the very beginning fewer
        frames have been written than the latency covers, and a negative
        position would push the chart backwards before playback starts.
        """
        heard = self.written_ms - self.output_latency_ms
        return max(self._start_offset_ms, heard)

    def frame_index(self) -> int:
        """Index into the decoded audio of the next frame to write."""
        # math constant: 1000.0 converts ms into samples (ms → samples)
        return int(round(self._start_offset_ms * self.sample_rate / 1000.0)) + self._frames_written
