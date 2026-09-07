"""Shared pitch types and the backend protocol (Req 6.1-6.3).

Two invariants hold for every backend in this package.

**Time comes from the input stream.** ``InputStream`` hands the worker a block
together with the song time of the block's FIRST SAMPLE, already compensated
for input latency (Req 3.9). A backend converts that into per-frame times by
adding the analysis-window offset and the hop; it never consults a clock of its
own. A second source of time in this project would be a second truth.

**The raw estimate is never destroyed.** ``f0_hz`` and ``confidence`` are what
the detector produced. The voicing gate marks frames with ``voiced=False`` but
leaves those two fields alone, because Req 20.1 stores the raw trace so that
old performances can be re-scored by a better gate later. A gate that zeroed
``f0_hz`` would throw that away for good.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass
class PitchFrame:
    """One analysis window's worth of pitch information."""

    song_time_ms: float
    """Centre of the analysis window on the song timeline, in milliseconds."""

    f0_hz: float
    """Raw fundamental frequency estimate; 0.0 when the detector found none."""

    confidence: float
    """Raw periodicity measure in [0, 1]. Never modified by post-processing."""

    rms_db: float
    """Level of the analysis window in dBFS."""

    voiced: bool | None = None
    """Gate decision. ``None`` means the gate has not run on this frame yet."""


@runtime_checkable
class PitchBackend(Protocol):
    """Uniform interface every detector implements (Req 6.3).

    Post-processing (gate, octave correction) only ever sees this protocol,
    which is what makes it identical across backends (Req 6.10).
    """

    name: str
    sample_rate: int
    hop_size: int
    frame_length: int
    realtime_capable: bool

    @property
    def hop_ms(self) -> float:
        """Distance between consecutive frames, in milliseconds."""

    @property
    def context_ms(self) -> float:
        """Audio needed for ONE frame, in milliseconds.

        This is the analysis window, not the hop. It is part of the latency
        budget of Req 26, so understating it understates the whole system.
        """

    def reset(self) -> None:
        """Drop any internal state before a new performance."""

    def process_block(
        self, audio: np.ndarray, block_start_ms: float
    ) -> list[PitchFrame]:
        """Analyse one block.

        Args:
            audio: 1-D float32 at ``sample_rate``, as delivered by the worker.
            block_start_ms: Song time of ``audio[0]`` -- the FIRST SAMPLE of
                the block, exactly as ``InputStream`` reports it. The backend
                is responsible for converting this into window centres.
        """
