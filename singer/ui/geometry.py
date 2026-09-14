"""Pure geometry for the piano roll.

Kept free of Qt so the mapping between song time, pitch and pixels can be
tested without a display server. The widget in ``pianoroll.py`` does nothing
but paint what these functions return.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

from singer.chart.model import Chart, Note


NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#",
              "G", "G#", "A", "A#", "B")


def midi_name(midi: int) -> str:
    """Pitch name for the left gutter (69 -> 'A4').

    Scientific pitch notation: MIDI 60 is C4.  Sharps only — flats
    would double the table for no gain on a 56 px strip.
    """
    return f"{NOTE_NAMES[int(midi) % 12]}{int(midi) // 12 - 1}"


@dataclass(frozen=True)
class ViewConfig:
    """Layout of the scrolling view."""

    window_ms: float = 4000.0     # visible span of time
    cursor_fraction: float = 1 / 3  # where "now" sits, as a fraction of width
    min_semitone_span: int = 24   # never zoom in tighter than two octaves
    pitch_padding: int = 2        # empty semitones above and below the melody

    def __post_init__(self) -> None:
        if self.window_ms <= 0:
            raise ValueError("window_ms must be positive")
        if not 0.0 <= self.cursor_fraction <= 1.0:
            raise ValueError("cursor_fraction must be within [0, 1]")


class PianoRollGeometry:
    """Maps (song time, MIDI pitch) to pixels for one chart.

    Notes are indexed by start time once, so drawing a frame costs
    O(visible notes) rather than O(all notes) -- a chart with several thousand
    notes still repaints in constant time (Req 3.9 in spirit).
    """

    def __init__(self, chart: Chart, config: ViewConfig | None = None):
        self.config = config or ViewConfig()
        self.notes: list[Note] = [n for p in chart.phrases for n in p.notes]
        self.notes.sort(key=lambda n: n.start_ms)
        self._starts = [n.start_ms for n in self.notes]
        self._max_end = max((n.end_ms for n in self.notes), default=0.0)
        self.phrases = sorted(chart.phrases, key=lambda p: p.start_ms)
        self._phrase_starts = [p.start_ms for p in self.phrases]
        self.midi_lo, self.midi_hi = self._pitch_range()

    # ---- pitch axis ----------------------------------------------------

    def _pitch_range(self) -> tuple[int, int]:
        pitched = [n.midi for n in self.notes if n.is_pitched]
        if not pitched:
            pitched = [n.midi for n in self.notes] or [60]
        lo, hi = min(pitched), max(pitched)
        lo -= self.config.pitch_padding
        hi += self.config.pitch_padding
        span = hi - lo
        if span < self.config.min_semitone_span:
            grow = self.config.min_semitone_span - span
            lo -= grow // 2
            hi += grow - grow // 2
        return lo, hi

    def midi_to_y(self, midi: float, height: int) -> float:
        """Vertical centre of a pitch. Higher pitch means smaller y."""
        span = self.midi_hi - self.midi_lo
        rel = (midi - self.midi_lo) / span
        return height - rel * height

    def row_height(self, height: int) -> float:
        """Thickness of one semitone in pixels."""
        return height / (self.midi_hi - self.midi_lo)

    # ---- time axis -----------------------------------------------------

    def window_bounds(self, now_ms: float) -> tuple[float, float]:
        left = now_ms - self.config.window_ms * self.config.cursor_fraction
        return left, left + self.config.window_ms

    def time_to_x(self, t_ms: float, now_ms: float, width: int) -> float:
        left, _ = self.window_bounds(now_ms)
        return (t_ms - left) / self.config.window_ms * width

    def cursor_x(self, width: int) -> float:
        return width * self.config.cursor_fraction

    # ---- lookups -------------------------------------------------------

    def visible_notes(self, now_ms: float) -> list[Note]:
        """Notes overlapping the visible window, in time order.

        A note counts as visible when any part of it falls inside the window,
        including one that started before the left edge and is still sounding.
        """
        left, right = self.window_bounds(now_ms)
        # Longest note in the chart bounds how far back we must look.
        first = bisect_left(self._starts, left - self._longest_note_ms())
        last = bisect_right(self._starts, right)
        return [n for n in self.notes[first:last] if n.end_ms >= left and n.start_ms <= right]

    def _longest_note_ms(self) -> float:
        if not hasattr(self, "_longest"):
            self._longest = max((n.end_ms - n.start_ms for n in self.notes), default=0.0)
        return self._longest

    def active_note(self, now_ms: float) -> Note | None:
        """The note whose span contains ``now_ms``, if any."""
        i = bisect_right(self._starts, now_ms) - 1
        while i >= 0:
            n = self.notes[i]
            if n.start_ms <= now_ms <= n.end_ms:
                return n
            if n.start_ms < now_ms - self._longest_note_ms():
                break
            i -= 1
        return None

    def phrase_at(self, now_ms: float):
        """The phrase containing ``now_ms``, else the next upcoming one.

        Karaoke lyric line shows the whole current phrase (not just the
        syllables under the cursor), so the singer reads ahead.  Bisect
        on phrase starts — O(log P).
        """
        if not self.phrases:
            return None
        i = bisect_right(self._phrase_starts, now_ms) - 1
        if i >= 0:
            p = self.phrases[i]
            if p.start_ms <= now_ms <= p.end_ms:
                return p
        nxt = i + 1
        if 0 <= nxt < len(self.phrases):
            return self.phrases[nxt]
        return None

    @property
    def duration_ms(self) -> float:
        """End of the last note; used to size the seek bar."""
        return self._max_end
