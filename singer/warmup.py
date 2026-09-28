"""Warm-up: hold one note steady and inflate the balloon (2026-09-28, review idea 6).

Three short rounds before singing.  Round 1 takes whatever note you start
on (no range trouble: the first half second of steady voice becomes the
target); rounds 2 and 3 move it a whole tone up and down.  The balloon
grows while the voice stays within the level's tolerance of the target;
short slips and breaths are forgiven (GRACE_MS), a longer one ends the
round.  What it trains is a steady, supported tone — the app hears the
voice, not the breath, so it is called a note hold, not a breathing
exercise.

Qt-free: the dialog (singer/ui/warmup_dialog.py) feeds one pitch reading
per tick and paints the state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

#: Steady voice needed before round 1 locks its target.
FIND_MS = 500.0
#: Readings in the find window must stay within this of their median.
FIND_SPREAD_CENTS = 60.0
#: No steady note (or never reaching the given one) for this long: the
#: round gives up instead of waiting forever.
FIND_TIMEOUT_MS = 8000.0
#: Off-target or silent for longer than this ends the round.
GRACE_MS = 350.0
#: The balloon is full after this much held time; the round then ends too.
GOAL_MS = 10000.0
#: Round targets relative to the note found in round 1, in semitones.
ROUND_STEPS = (0, 2, -2)


def midi_of(f0_hz: float) -> float:
    return 69.0 + 12.0 * math.log2(f0_hz / 440.0)


@dataclass
class RoundResult:
    held_ms: float
    mean_abs_cents: float | None
    steadiness: float | None      # 0..100, 100 = no wobble at all

    @property
    def score(self) -> float:
        """0..100 for the round: how much of the goal was held."""
        return max(0.0, min(100.0, 100.0 * self.held_ms / GOAL_MS))


@dataclass
class SustainRound:
    """One round.  ``target_midi`` None: found from the voice (round 1)."""

    tolerance_cents: float
    target_midi: int | None = None
    phase: str = "find"               # find -> hold -> done
    held_ms: float = 0.0
    last_cents: float | None = None
    _find: list[tuple[float, float]] = field(default_factory=list)
    _start_t: float | None = None
    _last_t: float | None = None
    _last_good_t: float | None = None
    _cents: list[float] = field(default_factory=list)

    def feed(self, t_ms: float, f0_hz: float, voiced: bool) -> None:
        if self.phase == "done":
            return
        t = float(t_ms)
        if self._start_t is None:
            self._start_t = t
        if self.phase == "find" and t - self._start_t > FIND_TIMEOUT_MS:
            self.phase = "done"
            return
        sung = bool(voiced) and f0_hz > 0
        m = midi_of(f0_hz) if sung else None
        if self.phase == "find":
            self._feed_find(t, m)
            return
        dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
        self._last_t = t
        if m is None:
            self.last_cents = None
        else:
            self.last_cents = 100.0 * (m - self.target_midi)
        if self.last_cents is not None and abs(self.last_cents) <= self.tolerance_cents:
            self.held_ms += dt
            self._last_good_t = t
            self._cents.append(self.last_cents)
            if self.held_ms >= GOAL_MS:
                self.phase = "done"
        elif self._last_good_t is not None and t - self._last_good_t > GRACE_MS:
            self.phase = "done"

    def _feed_find(self, t: float, m: float | None) -> None:
        if m is None:
            self._find.clear()
            return
        if self.target_midi is not None:
            # A given target: start holding as soon as the voice is near it.
            if abs(100.0 * (m - self.target_midi)) <= self.tolerance_cents:
                self._start_hold(t)
            return
        self._find.append((t, m))
        mids = sorted(v for _t, v in self._find)
        med = mids[len(mids) // 2]
        if any(abs(100.0 * (v - med)) > FIND_SPREAD_CENTS for v in mids):
            self._find = [(t, m)]
            return
        if t - self._find[0][0] >= FIND_MS:
            self.target_midi = int(round(med))
            self._start_hold(t)

    def _start_hold(self, t: float) -> None:
        self.phase = "hold"
        self._last_t = t
        self._last_good_t = t

    @property
    def fill(self) -> float:
        """Balloon fill 0..1."""
        return max(0.0, min(1.0, self.held_ms / GOAL_MS))

    def result(self) -> RoundResult:
        c = self._cents
        if not c:
            return RoundResult(self.held_ms, None, None)
        mean_abs = sum(abs(x) for x in c) / len(c)
        mu = sum(c) / len(c)
        sd = math.sqrt(sum((x - mu) ** 2 for x in c) / len(c))
        steadiness = max(0.0, 100.0 - 2.0 * sd)      # 50 cents of wobble -> 0
        return RoundResult(self.held_ms, mean_abs, steadiness)


def round_target(found_midi: int, round_index: int) -> int:
    return int(found_midi) + ROUND_STEPS[round_index % len(ROUND_STEPS)]


def summary(results: list[RoundResult]) -> str:
    """One line for the end of the warm-up."""
    if not results:
        return ""
    total = sum(r.held_ms for r in results) / 1000.0
    steady = [r.steadiness for r in results if r.steadiness is not None]
    s = f"Удержано всего {total:.1f} с"
    if steady:
        s += f" · ровность {sum(steady) / len(steady):.0f}%"
    return s + "."
