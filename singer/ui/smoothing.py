"""Display-only smoothing for the live F0 visualization (Req 9.1–9.4).

Applies a median filter to the raw F0 trace purely for drawing.
The smoothed values NEVER reach the scoring engine — this module
does not import anything from ``singer.scoring`` and nothing from
this module is passed to the scorer.

**Design decision — centred window with 20 ms delay.**

A 5-frame median filter (frame_hop = 10 ms) centred on the current
frame looks back 2 frames and forward 2 frames.  This introduces a
fixed 20 ms display delay (2 frames) between the raw and the drawn
signal.  We accept this delay because:

1. The delay is constant and deterministic — the singer hears the
   same delay they always hear, so it does not feel like
   "the picture is behind the sound".
2. A causal 5-frame filter (looking only backwards) would smear
   pitch onsets: the first few frames after a note start would show
   the old pitch until the window fills, which looks like the
   picture is "late" to the singer.
3. 20 ms is below the perceptual threshold for synchronisation
   judgement in karaoke (typically 30–50 ms).

**Why not a smaller window?** A 3-frame median would still blur
single-frame spikes but would also smear pitch edges more.  The 5-frame
window is the smallest size that reliably removes a single-frame
outlier while preserving a step transition (see tests).
"""

from __future__ import annotations

import math
from collections import deque
from typing import Optional

import numpy as np


WINDOW_SIZE = 5
"""Number of frames in the median filter window."""

HALF_WINDOW = WINDOW_SIZE // 2
"""Frames to look back (and forward) = 2."""

DISPLAY_DELAY_MS = 20.0
"""Fixed display delay introduced by the centred 5-frame median
filter (2 frames × 10 ms hop = 20 ms)."""


class MedianFilter5:
    """Online median filter with a 5-frame centred window.

    Values are stored as float64 internally for precision, even though
    the input may be float32.  The filter does not modify the original
    frames — it produces a separate array of smoothed values.
    """

    def __init__(self) -> None:
        self._buf: deque[float] = deque(maxlen=WINDOW_SIZE)
        self._ready: bool = False

    def add(self, value: float) -> Optional[float]:
        """Add a new value and return the current median.

        Returns ``None`` until the window is full (5 frames).
        After that, every call returns the median of the last 5
        values including the one just added.
        """
        self._buf.append(float(value))
        if len(self._buf) < WINDOW_SIZE:
            return None
        self._ready = True
        return float(np.median(np.array(self._buf, dtype=np.float64)))

    @property
    def ready(self) -> bool:
        """Whether the filter has enough history to produce output."""
        return self._ready

    def reset(self) -> None:
        """Clear the filter state."""
        self._buf.clear()
        self._ready = False


def smooth_f0(
    f0_values: np.ndarray,
) -> np.ndarray:
    """Apply the 5-frame median filter to an array of F0 values.

    Returns an array of the same length.  Positions where the window
    is not yet full (first 4) are set to the original value
    (no smoothing yet).  This keeps the beginning of the display
    honest even though the tail is smooth.

    Does not modify the input array.
    """
    if len(f0_values) == 0:
        return f0_values.copy()
    result = np.empty(len(f0_values), dtype=np.float64)
    filter_obj = MedianFilter5()
    for i, v in enumerate(f0_values):
        smoothed = filter_obj.add(float(v))
        result[i] = smoothed if smoothed is not None else float(v)
    return result

class LiveDrainPacer:
    """How many queued live frames the GUI tick should release (Task 21A).

    Frames reach the GUI in bursts, one pitch superblock at a time, but
    each frame carries its own 10 ms slot.  Releasing a whole burst in one
    tick would snap the ball to the newest sample and skip the motion in
    between, so frames are released at their own pace: ``tick_ms / hop_ms``
    per tick on average (a fractional carry, because 16.7 ms ticks and
    10 ms hops do not divide).

    Pace alone cannot catch up: after a GUI stall (dragging the window,
    a slow repaint) the backlog would then be replayed in real time
    forever and the ball would trail the voice by the stall length for
    the rest of the take.  So when the backlog left after the paced
    release would exceed ``max_backlog_ms`` worth of frames, the excess is
    released in the same tick — through the normal frame path, so the
    median filter and octave corrector still see every frame in order.

    Qt-free and deterministic: unit-tested without a window.
    """

    def __init__(self, hop_ms: float, tick_ms: float, max_backlog_ms: float) -> None:
        if hop_ms <= 0 or tick_ms <= 0:
            raise ValueError(f"hop_ms and tick_ms must be positive, got {hop_ms!r}, {tick_ms!r}")
        if max_backlog_ms < 0:
            raise ValueError(f"max_backlog_ms must be >= 0, got {max_backlog_ms!r}")
        self.hop_ms = float(hop_ms)
        self.tick_ms = float(tick_ms)
        self.max_backlog_frames = int(math.ceil(float(max_backlog_ms) / self.hop_ms))
        self._carry = 0.0

    def reset(self) -> None:
        """Fresh take: no fractional carry."""
        self._carry = 0.0

    def budget(self, queued: int) -> int:
        """Frames to release this tick, given ``queued`` frames waiting."""
        queued = max(0, int(queued))
        self._carry += self.tick_ms / self.hop_ms
        paced = int(self._carry)
        self._carry -= paced
        if queued == 0:
            # Nothing to show: this tick's whole-frame credit is dropped,
            # not banked — otherwise the next burst would be dumped at
            # once to "repay" the idle ticks.  Only the sub-frame carry
            # (< 1) survives.
            return 0
        paced = max(paced, 1)
        excess = queued - paced - self.max_backlog_frames
        if excess > 0:
            paced += excess
        return min(paced, queued)


class LagMeter:
    """Voice->ball delay samples with p50/p95/p99 readout (Task 21A).

    One sample per GUI tick: song clock now minus the song time of the
    newest frame shown.  Frame times are already input-latency
    compensated, so this is how old the voice on screen is relative to
    the music — the number the singer feels.
    """

    def __init__(self, max_samples: int) -> None:
        if max_samples <= 0:
            raise ValueError(f"max_samples must be positive, got {max_samples!r}")
        self._buf: deque[float] = deque(maxlen=int(max_samples))

    def reset(self) -> None:
        self._buf.clear()

    def add(self, lag_ms: float) -> None:
        self._buf.append(float(lag_ms))

    def pop_summary(self) -> tuple[float, float, float, int] | None:
        """(p50, p95, p99, n) since the last pop, or None if empty."""
        if not self._buf:
            return None
        a = np.asarray(self._buf, dtype=np.float64)
        self._buf.clear()
        p50, p95, p99 = np.percentile(a, [50.0, 95.0, 99.0])
        return float(p50), float(p95), float(p99), int(a.size)


# ---- the voice-ball trail (2026-09-28) ------------------------------------
#
# User: "the red voice line is too ragged — raw YIN with octave jumps and
# noise".  The trail kept only voiced frames and joined them with straight
# lines, so every pause became a vertical stroke across the roll, and a
# 20 ms breath blip drew a spike.  trail_runs() is what the roll draws
# instead: continuous runs only, short blips dropped, big jumps split,
# a light moving average inside each run.  Display only, like the rest of
# this module.

TRAIL_GAP_MS = 45.0
"""Consecutive trail points further apart than this (silence between
them) are not joined."""

TRAIL_MIN_RUN_MS = 60.0
"""Voiced runs shorter than this are breath noise / clicks: not drawn."""

TRAIL_JUMP_SEMITONES = 2.5
"""A step bigger than this between neighbouring frames (10 ms apart)
splits the run: a leap to the next note, a tracker slip, or the 20 ms
median lag folded into the next note's octave at a note boundary.  A
real glide moves a fraction of a semitone per frame and stays one line."""

TRAIL_SMOOTH_POINTS = 5
"""Centred moving-average width inside a run (odd; ~50 ms at 10 ms)."""


def trail_runs(
    points,
    *,
    gap_ms: float = TRAIL_GAP_MS,
    min_run_ms: float = TRAIL_MIN_RUN_MS,
    jump_semitones: float = TRAIL_JUMP_SEMITONES,
    smooth_points: int = TRAIL_SMOOTH_POINTS,
) -> list[list[tuple[float, float]]]:
    """(time, midi) trail -> smoothed continuous runs, oldest first.

    A run ends at a gap longer than ``gap_ms`` or a step bigger than
    ``jump_semitones``; older runs spanning less than ``min_run_ms`` are
    dropped — the newest run is kept at any length (it is still growing:
    dropping it would hold the ball on the previous note after a leap); inside a run each midi value is the mean of up to
    ``smooth_points`` neighbours centred on it; at the run's ends the
    window is cut, so the newest point (where the ball sits) averages
    itself with the frames just before it instead of staying raw.
    """
    runs: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []
    prev: tuple[float, float] | None = None
    for t, m in points:
        t, m = float(t), float(m)
        if prev is not None and (t - prev[0] > gap_ms or abs(m - prev[1]) > jump_semitones):
            runs.append(cur)
            cur = []
        cur.append((t, m))
        prev = (t, m)
    if cur:
        runs.append(cur)
    half = max(0, int(smooth_points) // 2)
    out: list[list[tuple[float, float]]] = []
    for i, run in enumerate(runs):
        newest = i == len(runs) - 1
        if run[-1][0] - run[0][0] < min_run_ms and not (newest and len(run) >= 2):
            continue
        n = len(run)
        smoothed = []
        for i, (t, _m) in enumerate(run):
            window = run[max(0, i - half):min(n, i + half + 1)]
            smoothed.append((t, sum(v for _t, v in window) / len(window)))
        out.append(smoothed)
    return out
