"""Which parts of the song a live take has already sung (seek-safe takes).

The user's rule (2026-09-25): the take is scored by the notes already
"painted"; rewinding to sing a part again must work (ball alive, nothing
breaks) but must neither repaint nor re-score what was already sung.
Skipping ahead leaves the skipped notes out of the score instead of
counting them as missed.

A take is a series of *segments* — stretches of continuous song time.
A frame whose time jumps back, or forward by more than ``jump_ms``, from
the previous frame starts a new segment; the previous one is closed into
the covered set.  A frame is *counted* (scored, painted) only when it is
not inside an already closed segment; frames inside one are practice:
the ball shows them, nothing stores them.

The engine (scoring) and the window (painting) each run one instance over
the same frame sequence, so both reach the same verdicts.  Qt-free.
"""

from __future__ import annotations

import bisect

#: A jump in song time bigger than this between consecutive frames (10 ms
#: apart normally) is a seek, not jitter.
SEEK_JUMP_MS = 250.0


def _merge(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _overlap(a: float, b: float, intervals: list[tuple[float, float]]) -> float:
    total = 0.0
    for x, y in intervals:
        if y <= a:
            continue
        if x >= b:
            break
        total += min(b, y) - max(a, x)
    return total


class TakeCoverage:
    def __init__(self, jump_ms: float = SEEK_JUMP_MS) -> None:
        self.jump_ms = float(jump_ms)
        self.closed: list[tuple[float, float]] = []   # merged, sorted
        self._starts: list[float] = []
        self.current: tuple[float, float] | None = None
        self.segments = 0

    def copy(self) -> "TakeCoverage":
        c = TakeCoverage(self.jump_ms)
        c.closed = list(self.closed)
        c._starts = list(self._starts)
        c.current = self.current
        c.segments = self.segments
        return c

    def _close_current(self) -> None:
        if self.current is not None:
            self.closed = _merge(self.closed + [self.current])
            self._starts = [a for a, _b in self.closed]
            self.current = None

    def in_closed(self, t: float) -> bool:
        i = bisect.bisect_right(self._starts, t) - 1
        return i >= 0 and self.closed[i][0] <= t <= self.closed[i][1]

    def is_new_segment(self, t: float) -> bool:
        """Would ``t`` start a new segment (a seek) — without feeding it."""
        if self.current is None:
            return True
        last = self.current[1]
        return t < last - 1e-6 or t > last + self.jump_ms

    def feed(self, t_ms: float) -> bool:
        """One frame time, in arrival order.  True = counted (scored/painted)."""
        t = float(t_ms)
        if self.is_new_segment(t):
            self._close_current()
            self.current = (t, t)
            self.segments += 1
        else:
            self.current = (self.current[0], t)
        return not self.in_closed(t)

    def intervals(self) -> list[tuple[float, float]]:
        """Everything traversed so far (closed + current), merged."""
        return _merge(self.closed + ([self.current] if self.current else []))

    def note_counts(self, start_ms: float, end_ms: float, *, now_ms: float | None = None,
                    tol_post_ms: float = 0.0) -> bool:
        """Does a note belong in the score?

        * at least half of it lies in an earlier (closed) pass -> yes, it
          was painted then;
        * else at least half of it lies in what was traversed at all, and
          (live preview, ``now_ms`` given) its window has closed:
          ``end + tol_post <= now`` -> yes;
        * otherwise no: skipped by a seek, or still being sung.
        """
        dur = max(1.0, end_ms - start_ms)
        if _overlap(start_ms, end_ms, self.closed) >= 0.5 * dur:
            return True
        if _overlap(start_ms, end_ms, self.intervals()) < 0.5 * dur:
            return False
        return now_ms is None or end_ms + tol_post_ms <= now_ms
