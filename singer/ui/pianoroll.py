"""Scrolling piano-roll widget.

Draws the reference melody against the song timeline. All coordinate maths
lives in :mod:`singer.ui.geometry`; this file only paints.

Note text is rendered by concatenation, not by joining with spaces: UltraStar
stores the space that separates two words as a leading space on the following
syllable (Req 1.5), so ``"".join`` reproduces the lyric exactly while
``" ".join`` would double every gap.
"""

from __future__ import annotations

import math
import time
from bisect import bisect_left, bisect_right
from collections import deque
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import (
    QBrush, QColor, QFont, QFontMetrics, QLinearGradient, QPainter, QPainterPath, QPen,
    QPixmap, QRadialGradient,
)
from PySide6.QtWidgets import QWidget

from singer.chart.model import Chart, NoteType
from singer.ui import lyrics
from singer.ui.geometry import PianoRollGeometry, ViewConfig, midi_name
from singer.ui.smoothing import trail_runs
from singer.ui.octave_fold import (
    CONTINUITY_SEMITONES,
    fold_continuous,
    fold_to_reference,
    folded_error_cents,
    reference_midi_at,
)

# Song screen look (user's mockup, stage 2, 2026-09-26): deep navy,
# neon notes with a soft glow, thin grid on natural notes only.
BACKGROUND = QColor(7, 14, 30)
BACKGROUND_BOTTOM = QColor(9, 20, 40)
GRID_LINE = QColor(22, 34, 56)
GRID_OCTAVE = QColor(34, 50, 78)
CURSOR = QColor(120, 150, 190, 110)
TEXT = QColor(206, 214, 230)
TEXT_ACTIVE = QColor(255, 255, 255)
TEXT_DIM = QColor(112, 126, 152)
# Karaoke lyrics: bright unsung text, sung part wiped in blue (the note
# colour, a shade lighter so it reads on the dark strip), dark outline so
# the letters stay crisp over any background.
LYRIC_UNSUNG = QColor(150, 166, 196)
LYRIC_SUNG = QColor(43, 227, 154)
LYRIC_NEXT = QColor(92, 106, 134)
LYRIC_BAR_TRACK = QColor(36, 52, 80)
LYRIC_BAR_FILL = QColor(43, 227, 154)
LYRIC_OUTLINE = QColor(6, 8, 14, 235)
LYRIC_OUTLINE_PX = 3.0
LYRIC_FONT_FAMILIES = ["Segoe UI", "Arial"]

# Palette (user, 2026-09-28): cyan = neutral / active, emerald = hits and
# golden notes, amber = misses; red is not used on the roll at all.
NOTE_COLOURS = {
    NoteType.NORMAL: QColor(34, 211, 238),
    NoteType.GOLDEN: QColor(46, 229, 157),
    # Unpitched / not scored: slate, clearly visible (freestyle drawn
    # near-black read as "no blocks here", user 2026-09-25) but not amber,
    # which now means "miss".
    NoteType.RAP: QColor(124, 147, 184),
    NoteType.GOLDEN_RAP: QColor(120, 214, 170),
    NoteType.FREESTYLE: QColor(124, 147, 184),
}
NOTE_GLOW_ALPHA = 55

LYRIC_STRIP_PX = 150   # two karaoke rows (2026-09-27), 75 px each

LYRIC_FONT_PT = 16
LYRIC_ACTIVE_FONT_PT = 26
LYRIC_ROW_FONT_PT = 24   # each of the two karaoke rows

# Left pitch gutter: note names per semitone row so the singer sees
# which pitches the chart uses and which row to aim at.
GUTTER_W_PX = 56
GUTTER_FONT_PT = 11
GUTTER_ACTIVE_BAND = QColor(34, 211, 238, 30)
GUTTER_STRIP = QColor(7, 14, 30)


def is_natural(midi: int) -> bool:
    """C D E F G A B (no sharps) — the rows the calm grid shows."""
    return int(midi) % 12 in (0, 2, 4, 5, 7, 9, 11)


GUTTER_PAD_PX = 6     # label's right edge sits this far inside the gutter


def gutter_text_x(text_width: float) -> float:
    """Left x of a right-aligned gutter label (Qt-free, tested).

    Before 2026-10-22 the label was drawn starting AT ``GUTTER_W_PX - 4``,
    so every name spilled out of the gutter onto the roll; never wider than
    the gutter, never left of 0.
    """
    return max(0.0, GUTTER_W_PX - GUTTER_PAD_PX - float(text_width))


def gutter_style(
    midi: int, used: frozenset[int], active_midi: int | None
) -> str:
    """Row style for the gutter: 'active' wins over 'used' over 'idle'."""
    if active_midi is not None and midi == active_midi:
        return "active"
    return "used" if midi in used else "idle"

# Live F0 line colours by pitch error (cents)
COLOR_HIT = QColor(46, 229, 157)      # emerald: inside the level's green band
COLOR_NEAR = QColor(165, 243, 252)    # light cyan: close (inside the yellow band)
COLOR_MISS = QColor(255, 181, 71)     # amber: really off
COLOR_BALL_IDLE = QColor(34, 211, 238)  # cyan: the current pitch, no note to judge
COLOR_BALL_SILENT = QColor(20, 28, 26)  # no voice: near-black resting ball

# Voice ball (18.1): trail length in frames (~400 ms at the 10 ms hop),
# fall time from the last sung pitch to the bottom, hit boundary.
# The trail is a bounded deque, never the whole trace — the 24-second
# freeze must not come back through the ball.
BALL_TAIL_FRAMES = 40
BALL_FALL_MS = 300.0
BALL_CORRECT_CENTS = 20.0
BALL_NEAR_CENTS = 50.0   # default yellow band; the level overrides both
BALL_RADIUS_PX = 9
BALL_HALO_RADIUS_PX = 24
BALL_REST_PX = 12  # bottom margin the silent ball rests above


def ball_color_for_error(err_cents: float | None,
                         correct_cents: float = BALL_CORRECT_CENTS,
                         near_cents: float = BALL_NEAR_CENTS) -> tuple[QColor, bool]:
    """Ball colour (user, 2026-09-28: "red means bad, but the ball is just
    the current pitch — cyan, and a miss colour only when really off").

    Emerald inside ``correct_cents`` (hit), cyan up to ``near_cents``
    (close — the ball simply shows where you are), amber beyond (off).
    ``None`` (no note to judge) is cyan without the glow.
    """
    if err_cents is None:
        return COLOR_BALL_IDLE, False
    if abs(err_cents) < correct_cents:
        return COLOR_HIT, True
    if abs(err_cents) < near_cents:
        return COLOR_BALL_IDLE, True
    return COLOR_MISS, True


class BallState:
    """Display-only voice-ball state (Qt-free, O(1) per frame).

    The ball follows the *smoothed* sung pitch; the scorer never sees it.
    Pitch is stored as MIDI without octave correction — ``k_phrase`` is
    applied at draw time by the widget, which owns the current value
    (same correction as the line colouring, so the ball and the line can
    never disagree about the octave).
    """

    def __init__(
        self,
        tail_frames: int = BALL_TAIL_FRAMES,
        fall_ms: float = BALL_FALL_MS,
    ) -> None:
        self._tail: deque[tuple[float, float]] = deque(maxlen=tail_frames)
        self._fall_ms = float(fall_ms)
        self.midi: float | None = None
        self.last_voiced_ms: float | None = None
        # Newest frame seen, voiced or not: the ball's age is measured
        # inside the stream (last seen minus last voiced), never against
        # the cursor.  Frames reach the UI late by construction (the
        # pitch superblock: ~1 s before task 21A, ~0.1 s after), so a
        # cursor-relative age would mix pipeline delay into the fall —
        # at the old ~1 s it was always 1.0 in real singing and the ball
        # sat black at the bottom forever.
        self.last_seen_ms: float | None = None
        # Motion window for the flow log: min/max sung midi and voiced
        # count since the last pop_span().  Answers "the ball does not
        # move" with numbers — a narrow span means the tracker, not the
        # paint, is stuck.
        self._span_min: float | None = None
        self._span_max: float | None = None
        self._span_n = 0

    def reset(self) -> None:
        """Fresh take: no position, no trail."""
        self._tail.clear()
        self.midi = None
        self.last_voiced_ms = None
        self.last_seen_ms = None
        self._span_min = None
        self._span_max = None
        self._span_n = 0

    @property
    def tail(self) -> deque[tuple[float, float]]:
        """Bounded (time, sung midi) trail, oldest first."""
        return self._tail

    def update(self, song_time_ms: float, f0_hz: float, voiced: bool) -> None:
        """One display frame.  Silence freezes the ball (no coordinate)."""
        self.last_seen_ms = float(song_time_ms)
        if voiced and f0_hz > 0:
            midi = 69.0 + 12.0 * math.log2(f0_hz / 440.0)
            self.midi = midi
            self.last_voiced_ms = float(song_time_ms)
            self._tail.append((float(song_time_ms), midi))
            self._span_min = midi if self._span_min is None else min(self._span_min, midi)
            self._span_max = midi if self._span_max is None else max(self._span_max, midi)
            self._span_n += 1

    def pop_span(self) -> tuple[float | None, float | None, int]:
        """Sung-midi range and voiced count since the previous pop."""
        span = (self._span_min, self._span_max, self._span_n)
        self._span_min = None
        self._span_max = None
        self._span_n = 0
        return span

    def drop_fraction(self) -> float:
        """0.0 while voice flows, 1.0 once the ball has fallen down.

        Measured strictly inside the stream (newest frame seen minus
        last voiced one).  The cursor runs ahead of the frames by
        construction (~1 s before task 21A, ~0.1 s after), so measuring
        against it mixes pipeline delay into the fall — at ~1 s it pinned
        the ball down in every real take.  A ball that never sang rests
        at 1.0.
        """
        if self.last_voiced_ms is None or self.last_seen_ms is None:
            return 1.0
        gap = self.last_seen_ms - self.last_voiced_ms
        return min(1.0, max(0.0, gap / self._fall_ms))

    def display_midi(self, k_phrase: int) -> float | None:
        """Sung midi corrected into the chart octave for drawing."""
        if self.midi is None:
            return None
        return self.midi - k_phrase


@dataclass(frozen=True)
class LiveFrame:
    """One live pitch sample for the F0 overlay."""
    song_time_ms: float
    f0_hz: float
    voiced: bool


# Display history bound: the roll only ever draws the visible window
# (ViewConfig.window_ms = 4 s), so it keeps no more than this much.
# Full per-frame history for scoring lives in LiveSession, not here.
LIVE_KEEP_MS = 30000.0

# Batch watermark for history trimming: when the trace grows past
# keep + margin, the oldest frames are dropped back down to keep.
# Trimming is O(N) but happens at most once per `margin` appends,
# so appends stay amortized O(1) instead of degrading to O(N²).
LIVE_TRIM_MARGIN_FRAMES = 1024


class LiveTrace:
    """Bounded ring of display-only live pitch samples (numpy, no Qt).

    Parallel ``times_ms`` / ``f0_hz`` / ``voiced`` arrays with doubling
    growth (amortized O(1) append) and batched trimming to the last
    ``keep_ms`` (amortized O(1)).  Times must be non-decreasing —
    true for both the backend grid and the engine superblock dedupe.
    """

    def __init__(self, keep_ms: float = LIVE_KEEP_MS, hop_ms: float = 10.0) -> None:
        if hop_ms <= 0:
            raise ValueError(f"hop_ms must be positive, got {hop_ms!r}")
        self._keep_ms = float(keep_ms)
        self._keep_n = max(64, int(round(keep_ms / hop_ms)))
        cap = 1024
        while cap < self._keep_n + LIVE_TRIM_MARGIN_FRAMES:
            cap *= 2
        self._cap = cap
        self._t = np.zeros(cap, dtype=np.float64)
        self._f = np.zeros(cap, dtype=np.float64)
        self._v = np.zeros(cap, dtype=bool)
        self._n = 0

    def __len__(self) -> int:
        return self._n

    @property
    def capacity_frames(self) -> int:
        """Upper bound on stored frames (keep + one trim margin)."""
        return self._keep_n + LIVE_TRIM_MARGIN_FRAMES

    def append(self, song_time_ms: float, f0_hz: float, voiced: bool) -> None:
        if self._n == self._cap:
            self._grow()
        self._t[self._n] = song_time_ms
        self._f[self._n] = f0_hz
        self._v[self._n] = bool(voiced)
        self._n += 1
        if self._n >= self._keep_n + LIVE_TRIM_MARGIN_FRAMES:
            self._trim()

    def _grow(self) -> None:
        new_cap = self._cap * 2
        t = np.zeros(new_cap, dtype=np.float64)
        f = np.zeros(new_cap, dtype=np.float64)
        v = np.zeros(new_cap, dtype=bool)
        t[:self._n] = self._t[:self._n]
        f[:self._n] = self._f[:self._n]
        v[:self._n] = self._v[:self._n]
        self._t, self._f, self._v = t, f, v
        self._cap = new_cap

    def _trim(self) -> None:
        drop = self._n - self._keep_n
        if drop <= 0:
            return
        self._t[:self._keep_n] = self._t[drop:self._n]
        self._f[:self._keep_n] = self._f[drop:self._n]
        self._v[:self._keep_n] = self._v[drop:self._n]
        self._n = self._keep_n

    def clear(self) -> None:
        self._n = 0

    def truncate_after(self, song_time_ms: float) -> None:
        """Drop frames at or after ``song_time_ms`` (keeps times sorted).

        A take rewound into a stretch it never sang (after a forward
        seek) appends earlier times than the newest one; the display
        history beyond that point is dropped so bisect stays valid.
        """
        self._n = bisect_left(self._t, float(song_time_ms), 0, self._n)

    @property
    def times(self) -> np.ndarray:
        """Live portion of the time axis (non-decreasing)."""
        return self._t[:self._n]

    def frame_at(self, i: int) -> LiveFrame:
        """One frame as a dataclass (rare paths only, not paint)."""
        return LiveFrame(
            song_time_ms=float(self._t[i]),
            f0_hz=float(self._f[i]),
            voiced=bool(self._v[i]),
        )

    def window(
        self, now_ms: float, window_ms: float, cursor_fraction: float,
        margin_ms: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Slice frames around the visible window (bisect, O(log N))."""
        left = now_ms - window_ms * cursor_fraction - margin_ms
        right = now_ms + window_ms * (1.0 - cursor_fraction) + margin_ms
        t = self._t[:self._n]
        lo = bisect_left(t, left, 0, self._n)
        hi = bisect_right(t, right, lo, self._n)
        return t[lo:hi], self._f[lo:hi], self._v[lo:hi]


def segment_live_arrays(
    times_ms: np.ndarray,
    f0_hz: np.ndarray,
    voiced: np.ndarray,
    *,
    hop_ms: float,
    gap_hops: int,
) -> list[tuple[int, int]]:
    """Split voiced samples into segments; returns index ranges [lo, hi).

    Same pause rule as :func:`segment_live_frames` (gap counted in frames,
    unvoiced excluded) but on parallel arrays — no per-frame allocation,
    so paintEvent stays O(visible) instead of O(history).
    """
    gap_threshold_ms = gap_hops * hop_ms
    ranges: list[tuple[int, int]] = []
    start: int | None = None
    prev = -1
    n = len(times_ms)
    for i in range(n):
        # Unvoiced holes neither break a segment nor reset the gap clock:
        # the gap is measured between consecutive VOICED samples (as before).
        if not voiced[i] or f0_hz[i] <= 0:
            continue
        if start is None:
            start = i
        elif times_ms[i] - times_ms[prev] > gap_threshold_ms:
            ranges.append((start, i))
            start = i
        prev = i
    if start is not None:
        ranges.append((start, n))
    return ranges


def segment_live_frames(
    frames: list[LiveFrame],
    *,
    hop_ms: float,
    gap_hops: int,
) -> list[list[LiveFrame]]:
    """Split live frames into voiced segments, breaking at pauses.

    Consecutive voiced frames form a segment.  A gap longer than
    ``gap_hops`` pitch frames (``gap_hops * hop_ms`` in ms) means a
    pause and breaks the line.  Counting in frames — not in ms —
    keeps the rule correct when the backend hop changes (yin 10 ms
    vs swiftf0_onnx 16 ms).  Unvoiced frames are excluded entirely.

    Thin wrapper over :func:`segment_live_arrays` (single pause rule).
    """
    if not frames:
        return []
    t = np.array([lf.song_time_ms for lf in frames], dtype=np.float64)
    f = np.array([lf.f0_hz for lf in frames], dtype=np.float64)
    v = np.array([lf.voiced for lf in frames], dtype=bool)
    out: list[list[LiveFrame]] = []
    for lo, hi in segment_live_arrays(t, f, v, hop_ms=hop_ms, gap_hops=gap_hops):
        seg = [frames[j] for j in range(lo, hi) if frames[j].voiced and frames[j].f0_hz > 0]
        if seg:
            out.append(seg)
    return out


#: Phrase-end flash (user, 2026-09-28: "after the last note of a phrase a
#: short ✓ or 'мимо' — feedback in the moment, not only at the end").
PHRASE_FLASH_MS = 1800.0
PHRASE_FLASH_HIT = 80.0
PHRASE_FLASH_OK = 50.0


def phrase_flash(score: float) -> tuple[str, QColor]:
    """Text and colour of the flash for one finished phrase."""
    if score >= PHRASE_FLASH_HIT:
        return f"✓ {score:.0f}", COLOR_HIT
    if score >= PHRASE_FLASH_OK:
        return f"{score:.0f}", COLOR_BALL_IDLE
    return "мимо", COLOR_MISS


#: Idle roll (before Play / paused): notes at this opacity, and the lead
#: before the next note when the window is empty (a long intro).
IDLE_NOTE_OPACITY = 0.45
IDLE_PREVIEW_LEAD_MS = 600.0


def idle_preview_origin(geo: PianoRollGeometry, now_ms: float,
                        lead_ms: float = IDLE_PREVIEW_LEAD_MS) -> float | None:
    """Where to draw the idle roll from when nothing is visible at ``now_ms``.

    User, 2026-09-28: "until the song plays the roll is empty — show the
    notes dimmed so one sees what is coming".  With notes in the window:
    None (draw as usual, dimmed).  Otherwise the time just before the
    next note, so the coming line shows from the cursor on; None after
    the last note.
    """
    if geo.visible_notes(now_ms):
        return None
    i = bisect_left(geo._starts, now_ms)
    if i >= len(geo.notes):
        return None
    return geo.notes[i].start_ms - lead_ms


def idle_hint(now_ms: float, origin: float | None,
              lead_ms: float = IDLE_PREVIEW_LEAD_MS) -> str:
    """The idle overlay text ("press Play", and how long the intro is)."""
    if origin is None:
        return "Нажмите ▶, чтобы начать"
    wait_s = max(0, int(round((origin + lead_ms - now_ms) / 1000.0)))
    return f"Нажмите ▶, чтобы начать  ·  первая строка через {wait_s // 60}:{wait_s % 60:02d}"


class PianoRoll(QWidget):
    """Renders notes scrolling past a fixed cursor."""

    def __init__(self, parent: QWidget | None = None, config: ViewConfig | None = None,
                 *, hop_ms: float = 10.0, live_gap_hops: int = 3,
                 display_octave_fold: bool = True,
                 fold_hysteresis_semitones: float = 1.0):
        super().__init__(parent)
        self.setMinimumSize(640, 320)
        self.setAutoFillBackground(False)
        self._config = config or ViewConfig()
        self._geometry: PianoRollGeometry | None = None
        self._now_ms = 0.0
        self._font = QFont()
        self._font.setPointSize(11)
        self._line_fonts: dict[tuple[int, bool], QFont] = {}
        self._text_paths: dict[tuple[str, int, bool], QPainterPath] = {}
        self._text_sprites: dict[tuple, tuple[QPixmap, float]] = {}
        # Display-only history: bounded ring (full trace lives in LiveSession).
        self._live = LiveTrace(keep_ms=LIVE_KEEP_MS, hop_ms=hop_ms)
        self._ball = BallState()
        self._used_midis: frozenset[int] = frozenset()
        self._k_phrase = 0
        self._active_expected_hz: float | None = None
        # Frame spacing of the pitch backend driving the overlay
        # (yin: 10 ms).  The pause gap is counted in frames
        # (ui.live_gap_hops), never in hard-coded ms.
        self._hop_ms = float(hop_ms)
        self._live_gap_hops = int(live_gap_hops)
        # Task 21B: draw the sung pitch folded by whole octaves toward the
        # expected note (ui.display_octave_fold).  Display only — see
        # singer/ui/octave_fold.py.  _ball_shift is the ball's current
        # octave choice, kept for hysteresis between paints.
        self._fold = bool(display_octave_fold)
        self._fold_hyst = float(fold_hysteresis_semitones)
        self._ball_shift: int | None = None
        self._ball_prev_raw: float | None = None   # for fold_continuous
        # Colour bands (green, yellow, ball-hit) in cents — per difficulty
        # level (config levels.<id>.display); display only, never scoring.
        self._bands: tuple[float, float, float] = (20.0, 50.0, BALL_CORRECT_CENTS)
        # Idle (nothing playing, no take): notes dimmed + a start hint.
        self._idle = False
        # Phrase-end flashes: (phrase end ms, midi, text, colour, born).
        self._flashes: list[tuple[float, float, str, QColor, float]] = []

    # ---- state ---------------------------------------------------------

    def flash_phrase(self, end_ms: float, midi: float, text: str, colour: QColor) -> None:
        """Show ``text`` over the end of a finished phrase for a moment."""
        self._flashes.append((float(end_ms), float(midi), text, QColor(colour), time.monotonic()))

    def clear_flashes(self) -> None:
        self._flashes.clear()

    def set_idle(self, idle: bool) -> None:
        """Nothing plays and no take runs: dim the notes, show the hint."""
        idle = bool(idle)
        if idle != self._idle:
            self._idle = idle
            self.update()

    def set_colour_bands(self, green_cents: float, yellow_cents: float,
                         ball_cents: float) -> None:
        self._bands = (float(green_cents), float(yellow_cents), float(ball_cents))
        self.update()

    def set_chart(self, chart: Chart) -> None:
        self._geometry = PianoRollGeometry(chart, self._config)
        # Shown lyric lines: '~' removed, verse-long phrases cut (display only).
        self._lyric_phrases = lyrics.display_phrases(self._geometry.phrases)
        self._used_midis = frozenset(
            n.midi for p in chart.phrases for n in p.notes if n.is_pitched
        )
        self.update()

    def set_position(self, now_ms: float) -> None:
        self._now_ms = now_ms
        self.update()

    def append_live_frame(self, song_time_ms: float, f0_hz: float, voiced: bool) -> None:
        """Append one display frame (amortized O(1), no repaint).

        Repaints are driven by the 60 Hz timer via set_position — never
        from the data path, which runs up to ~100 Hz from a worker thread.
        """
        self._live.append(float(song_time_ms), float(f0_hz), bool(voiced))
        # The ball reads the same smoothed stream (never raw audio, never
        # scoring data); one deque append, still O(1).
        self._ball.update(float(song_time_ms), float(f0_hz), bool(voiced))

    def update_ball_only(self, song_time_ms: float, f0_hz: float, voiced: bool) -> None:
        """Practice frame (rewound over already sung notes): the ball
        moves, the painted line is left as it was."""
        self._ball.update(float(song_time_ms), float(f0_hz), bool(voiced))

    def new_live_segment(self) -> None:
        """The take jumped (seek): fresh ball, ball trail and octave
        choice.  The painted line stays — a rewind must not erase it."""
        self._ball.reset()
        self._ball_shift = None
        self._ball_prev_raw = None

    def append_live_frame_sorted(self, song_time_ms: float, f0_hz: float, voiced: bool) -> None:
        """append_live_frame that keeps the history sorted after a seek."""
        times = self._live.times
        if len(times) and song_time_ms < float(times[-1]):
            self._live.truncate_after(song_time_ms)
        self.append_live_frame(song_time_ms, f0_hz, voiced)

    def readout(self) -> tuple[float | None, int | None, float | None]:
        """(sung midi, target note midi, error in cents) for the song
        screen's "Текущая нота" card; Qt-free.

        Sung midi is the real, unfolded pitch; the error is the ball's
        (folded, against the note at the ball's own time); nothing while
        the ball rests.
        """
        geo = self._geometry
        if geo is None:
            return None, None, None
        t = self._ball.last_seen_ms if self._ball.last_seen_ms is not None else self._now_ms
        note = geo.active_note(float(t))
        target = int(note.midi) if note is not None and note.is_pitched else None
        if self._ball.drop_fraction() >= 1.0:
            return None, target, None
        # commit=False: a readout must not move the ball's octave choice —
        # only paint does (the hysteresis state belongs to the picture).
        _drawn, err = self._ball_display(geo, commit=False)
        # The card names the note actually sung (a tuner's answer), not the
        # folded height the ball is drawn at: the fold moves an octave-low
        # voice up to the chart's octave for the picture only, and showing
        # it here made every note read one octave too high (user,
        # 2026-09-27, checked against an online tuner).  The cents stay
        # judged against the folded pitch: an octave is not an error.
        return self._ball.midi, target, err

    def set_live_k(self, k_phrase: int) -> None:
        """Update the octave reference for line colouring (no repaint)."""
        self._k_phrase = int(k_phrase)

    def set_live_data(
        self,
        frames: list[LiveFrame],
        k_phrase: int = 0,
    ) -> None:
        """Bulk-load the live F0 overlay (tests, take reset). No repaint.

        Does NOT store smoothed values — the caller is responsible
        for pre-smoothing for display only.  These frames are not
        passed to the scorer.
        """
        self._live.clear()
        self._ball.reset()
        self._ball_shift = None
        self._ball_prev_raw = None
        for lf in frames:
            self._live.append(lf.song_time_ms, lf.f0_hz, lf.voiced)
            self._ball.update(lf.song_time_ms, lf.f0_hz, lf.voiced)
        self._k_phrase = k_phrase

    @property
    def geometry_model(self) -> PianoRollGeometry | None:
        return self._geometry

    # ---- private helpers -----------------------------------------------

    def _expected_hz_for_note(self, note_midi: int) -> float:
        """Expected F0 for a note at midi, adjusted by k_phrase."""
        return 440.0 * (2.0 ** ((note_midi + self._k_phrase - 69) / 12.0))

    def _ball_display(self, geo, commit: bool = True) -> tuple[float | None, float | None]:
        """(midi to draw, error in cents or None) for the voice ball.

        Qt-free on purpose (unit-tested with a stub).  Judged against the
        note at the ball's own time, not the cursor's: frames reach the
        roll after the pitch pipeline delay.  With the fold on (21B) and a
        reference available, both height and error come from the folded
        pitch, so an octave slip neither moves the ball an octave away nor
        turns it red.  Otherwise the old k_phrase path, unchanged.
        """
        raw = self._ball.midi
        if raw is None:
            return None, None
        t = self._ball.last_voiced_ms
        note = geo.active_note(t) if t is not None else None
        ref = reference_midi_at(geo, t) if (self._fold and t is not None) else None
        if ref is not None:
            midi, shift = fold_continuous(raw, ref, getattr(self, "_ball_prev_raw", None),
                                          self._ball_shift, self._fold_hyst)
            if commit:
                self._ball_shift = shift
                self._ball_prev_raw = raw
            if note is None or not note.is_pitched:
                return midi, None
            return midi, 100.0 * (midi - note.midi)
        prev_raw = getattr(self, "_ball_prev_raw", None)
        if (self._fold and self._ball_shift is not None and prev_raw is not None
                and abs(raw - prev_raw) <= CONTINUITY_SEMITONES):
            # Between phrases a voice that is still going keeps the octave
            # it had (the video: a held note across two lines jumped an
            # octave at the line break, k_phrase and the fold disagreeing).
            if commit:
                self._ball_prev_raw = raw
            return raw + 12.0 * self._ball_shift, None
        if commit:
            self._ball_shift = None
            self._ball_prev_raw = None
        midi = raw - self._k_phrase
        if note is None:
            return midi, None
        ball_f0 = 440.0 * (2.0 ** ((raw - 69.0) / 12.0))
        return midi, self._error_cents(ball_f0, self._expected_hz_for_note(note.midi))

    def _tail_display(self, geo) -> list[tuple[float, float]]:
        """(time, midi to draw) for the ball's trail, oldest first.

        Folded dot by dot against the note at each dot's own time, walking
        BACK from the newest dot with the ball's own octave choice, and a
        continuous voice keeps its octave (fold_continuous) — so the trail
        ends exactly where the ball is and a held note is one flat line.
        """
        out: list[tuple[float, float]] = []
        shift: int | None = getattr(self, "_ball_shift", None)
        prev: float | None = getattr(self, "_ball_prev_raw", None)
        for t, m in reversed(self._ball.tail):
            ref = reference_midi_at(geo, t) if self._fold else None
            if ref is None:
                if (self._fold and shift is not None and prev is not None
                        and abs(float(m) - prev) <= CONTINUITY_SEMITONES):
                    out.append((float(t), float(m) + 12.0 * shift))   # same rule as the ball
                    prev = float(m)
                    continue
                out.append((float(t), float(m) - self._k_phrase))
                shift, prev = None, None
                continue
            fm, shift = fold_continuous(float(m), ref, prev, shift, self._fold_hyst)
            prev = float(m)
            out.append((float(t), fm))
        out.reverse()
        return out

    def _line_error_cents(self, f0_hz: float, note_midi: int) -> float:
        """Live-line colour error: octave-folded (21B) or via k_phrase."""
        if self._fold:
            m = 69.0 + 12.0 * math.log2(f0_hz / 440.0)
            return folded_error_cents(m, note_midi)
        return self._error_cents(f0_hz, self._expected_hz_for_note(note_midi))

    def _error_cents(self, f0_hz: float, expected_hz: float) -> float:
        """Signed pitch error in cents."""
        if f0_hz <= 0 or expected_hz <= 0:
            return 0.0
        return 1200.0 * math.log2(f0_hz / expected_hz)

    def _color_for_error(self, err_cents: float) -> QColor:
        """Map pitch error to display colour."""
        abs_err = abs(err_cents)
        green, yellow, _ball = getattr(self, "_bands", (20.0, 50.0, BALL_CORRECT_CENTS))
        if abs_err < green:
            return COLOR_HIT
        elif abs_err < yellow:
            return COLOR_NEAR
        else:
            return COLOR_MISS

    def _find_active_live_frame(self) -> LiveFrame | None:
        """First live frame at/after the current time (bisect, O(log N))."""
        t = self._live.times
        if len(t) == 0:
            return None
        i = bisect_left(t, self._now_ms, 0, len(t))
        if i >= len(t):
            i = len(t) - 1
        return self._live.frame_at(i)

    def _live_window(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Display frames around the visible window (bisect, O(log N))."""
        cfg = self._geometry.config if self._geometry is not None else None
        window_ms = cfg.window_ms if cfg is not None else 4000.0
        cursor = cfg.cursor_fraction if cfg is not None else 1.0 / 3.0
        return self._live.window(
            self._now_ms, window_ms, cursor,
            margin_ms=self._live_gap_hops * self._hop_ms,
        )

    def _segments_for_live_f0(self) -> tuple[
        tuple[np.ndarray, np.ndarray, np.ndarray], list[tuple[int, int]]
    ]:
        """Window slice + its voiced index ranges (both O(visible))."""
        wt, wf, wv = self._live_window()
        return (wt, wf, wv), segment_live_arrays(
            wt, wf, wv,
            hop_ms=self._hop_ms,
            gap_hops=self._live_gap_hops,
        )

    # ---- painting ------------------------------------------------------

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt naming
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        bg = QLinearGradient(0.0, 0.0, 0.0, float(self.height()))
        bg.setColorAt(0.0, BACKGROUND)
        bg.setColorAt(1.0, BACKGROUND_BOTTOM)
        painter.fillRect(self.rect(), QBrush(bg))

        geo = self._geometry
        if geo is None:
            painter.setPen(TEXT)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "Открой чарт и аудио: Файл → Открыть песню")
            painter.end()
            return

        width = self.width()
        roll_height = max(1, self.height() - LYRIC_STRIP_PX)

        self._draw_pitch_gutter(painter, geo, width, roll_height)
        self._draw_pitch_grid(painter, geo, width, roll_height)
        if self._idle:
            origin = idle_preview_origin(geo, self._now_ms)
            self._draw_notes(painter, geo, width, roll_height,
                             now_ms=self._now_ms if origin is None else origin,
                             opacity=IDLE_NOTE_OPACITY)
        else:
            self._draw_notes(painter, geo, width, roll_height)
        self._draw_live_f0(painter, geo, width, roll_height)
        # Cursor line stays (mock format): the ball rides on it.
        self._draw_cursor(painter, width, roll_height)
        self._draw_ball(painter, geo, width, roll_height)
        self._draw_lyrics(painter, geo, width, roll_height)
        if self._flashes:
            self._draw_flashes(painter, geo, width, roll_height)
        if self._idle:
            self._draw_idle_hint(painter, width, roll_height, origin)
        painter.end()

    def _draw_flashes(self, painter, geo, width, height) -> None:
        now = time.monotonic()
        self._flashes = [f for f in self._flashes if (now - f[4]) * 1000.0 < PHRASE_FLASH_MS]
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        font = self._line_font(16, True)
        painter.setFont(font)
        fm = QFontMetrics(font)
        for end_ms, midi, text, colour, born in self._flashes:
            age = (now - born) * 1000.0 / PHRASE_FLASH_MS          # 0..1
            x = geo.time_to_x(end_ms, self._now_ms, width) + GUTTER_W_PX
            y = geo.midi_to_y(midi, height) - 30.0 - 14.0 * age   # drifts up a little
            w = fm.horizontalAdvance(text) + 22
            h = fm.height() + 8
            box = QRectF(x - w / 2.0, y - h / 2.0, w, h)
            painter.setOpacity(max(0.0, 1.0 - age ** 2))
            bg = QColor(colour)
            bg.setAlpha(40)
            painter.setBrush(bg)
            painter.setPen(QPen(colour, 1.2))
            painter.drawRoundedRect(box, h / 2.0, h / 2.0)
            painter.setPen(colour)
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()

    def _draw_idle_hint(self, painter, width, height, origin) -> None:
        text = idle_hint(self._now_ms, origin)
        font = self._line_font(15, True)
        fm = QFontMetrics(font)
        w = fm.horizontalAdvance(text) + 44
        h = fm.height() + 20
        box = QRectF((GUTTER_W_PX + width - w) / 2.0, height * 0.14, w, h)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(7, 14, 30, 215))
        painter.drawRoundedRect(box, h / 2.0, h / 2.0)
        painter.setPen(QPen(QColor(34, 211, 238, 140), 1.2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(box, h / 2.0, h / 2.0)
        painter.setFont(font)
        painter.setPen(TEXT)
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()

    def _draw_pitch_grid(self, painter, geo, width, height) -> None:
        for midi in range(geo.midi_lo, geo.midi_hi + 1):
            if not is_natural(midi):
                continue      # the mockup's calm grid: natural notes only
            y = geo.midi_to_y(midi, height)
            painter.setPen(QPen(GRID_OCTAVE if midi % 12 == 0 else GRID_LINE, 1))
            painter.drawLine(GUTTER_W_PX, int(y), width, int(y))

    def _draw_pitch_gutter(self, painter, geo, width, height) -> None:
        """Draw left pitch gutter with note names for each semitone row."""
        row = geo.row_height(height)
        if row < 6:  # too small to read
            return

        font = self._line_font(GUTTER_FONT_PT)
        fm = QFontMetrics(font)
        painter.setFont(font)

        active = geo.active_note(self._now_ms)
        active_midi = active.midi if active is not None else None
        for midi in range(geo.midi_lo, geo.midi_hi + 1):
            style = gutter_style(midi, self._used_midis, active_midi)
            if not is_natural(midi) and style != "active" and row < 16:
                continue      # sharps only when there is room, or active
            y = geo.midi_to_y(midi, height) + fm.ascent() // 2
            name = midi_name(midi)

            if style == "active":
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(GUTTER_ACTIVE_BAND)
                painter.drawRoundedRect(QRectF(2, y - fm.ascent() - 1, GUTTER_W_PX - 4,
                                               fm.height() + 2), 4, 4)
                painter.setPen(QPen(TEXT_ACTIVE, 1))
            elif style == "used":
                painter.setPen(QPen(TEXT, 1))
            else:
                painter.setPen(QPen(TEXT_DIM, 1))

            painter.drawText(int(gutter_text_x(fm.horizontalAdvance(name))), int(y), name)

    def _draw_notes(self, painter, geo, width, height, *,
                    now_ms: float | None = None, opacity: float = 1.0) -> None:
        """Rounded neon bars with a soft glow (mockup, stage 2).

        Two cheap rounded rects per visible note (glow + body) — no
        gradients per note, no text: the paint stays O(visible notes).
        ``now_ms`` / ``opacity``: the idle preview (dimmed, maybe ahead).
        """
        now = self._now_ms if now_ms is None else float(now_ms)
        row = geo.row_height(height)
        note_h = max(4.0, min(row * 0.62, 14.0))
        radius = note_h / 2.0
        active = geo.active_note(now) if opacity >= 1.0 else None
        painter.save()
        painter.setOpacity(opacity)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        for note in geo.visible_notes(now):
            x0 = geo.time_to_x(note.start_ms, now, width) + GUTTER_W_PX
            x1 = geo.time_to_x(note.end_ms, now, width) + GUTTER_W_PX
            if x1 < GUTTER_W_PX:
                continue
            x0 = max(x0, float(GUTTER_W_PX))
            y = geo.midi_to_y(note.midi, height) - note_h / 2
            colour = NOTE_COLOURS.get(note.type, NOTE_COLOURS[NoteType.NORMAL])
            is_active = note is active
            glow = QColor(colour)
            glow.setAlpha(NOTE_GLOW_ALPHA * (2 if is_active else 1))
            g = 5.0 if is_active else 3.0
            w = max(note_h, x1 - x0)
            painter.setBrush(glow)
            painter.drawRoundedRect(QRectF(x0 - g, y - g, w + 2 * g, note_h + 2 * g),
                                    radius + g, radius + g)
            painter.setBrush(colour.lighter(135) if is_active else colour)
            painter.drawRoundedRect(QRectF(x0, y, w, note_h), radius, radius)
        painter.restore()

    def _draw_live_f0(self, painter, geo, width, height) -> None:
        """Draw the live F0 line with pitch-error colouring.

        Works on the visible-window slice only (bisect) — cost is
        O(visible frames), never O(history).  Segments are index ranges;
        unvoiced holes inside a range are skipped when building points
        (the line connects across them, as before).
        """
        (wt, wf, _wv), ranges = self._segments_for_live_f0()
        if not ranges:
            return

        row = geo.row_height(height)
        line_h = max(2.0, min(row * 0.3, 4.0))
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        for lo, hi in ranges:
            # One polyline per note (2026-09-28): the overlay sits on the
            # note bars, so joining the last point of one note to the first
            # of the next drew a vertical stroke across the roll.
            per_note: list[list[tuple[float, float, QColor]]] = []
            last_note = None
            for j in range(lo, hi):
                if not _wv[j] or wf[j] <= 0:
                    continue
                # Find the active note's expected pitch at this time
                active_note = geo.active_note(float(wt[j]))
                if active_note is None:
                    continue
                err_cents = self._line_error_cents(float(wf[j]), active_note.midi)
                colour = self._color_for_error(err_cents)
                y = geo.midi_to_y(active_note.midi, height)
                x = geo.time_to_x(float(wt[j]), self._now_ms, width)
                if active_note is not last_note:
                    per_note.append([])
                    last_note = active_note
                per_note[-1].append((x, y, colour))
            self._draw_overlay_runs(painter, per_note, line_h)
        painter.restore()

    def _draw_overlay_runs(self, painter, runs, line_h: float) -> None:
        for pts in runs:
            if len(pts) < 2:
                continue
            for i in range(len(pts) - 1):
                x0 = int(pts[i][0]) + GUTTER_W_PX
                y0 = int(pts[i][1])
                x1 = int(pts[i + 1][0]) + GUTTER_W_PX
                y1 = int(pts[i + 1][1])
                pen = QPen(pts[i][2], line_h)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                painter.setPen(pen)
                painter.drawLine(x0, y0, x1, y1)
            # Last segment
            if pts:
                last = pts[-1]
                painter.setPen(QPen(last[2], line_h))
                painter.drawPoint(int(last[0]) + GUTTER_W_PX, int(last[1]))

    def _draw_cursor(self, painter, width, height) -> None:
        x = int(self._geometry.cursor_x(width)) + GUTTER_W_PX
        painter.setPen(QPen(CURSOR, 1))
        painter.drawLine(x, 0, x, height)

    def _draw_ball(self, painter, geo, width, height) -> None:
        """Voice ball on the end of its trail (18.1, user-redesigned; since
        2026-09-28 at the line's end instead of the cursor x).

        Always visible: on the sung note while singing (emerald hit, cyan
        close, amber off), falling to a black rest at the bottom while
        silent.  Vertical from the smoothed sung midi, folded to the
        expected note's octave (21B, _ball_display) or shifted by k_phrase
        when the fold is off / no reference.  Cost is O(trail) — never
        O(history) — and repaints come only from the 60 Hz timer via
        set_position.
        """
        rest_y = height - BALL_REST_PX
        midi, err = self._ball_display(geo)
        drop = self._ball.drop_fraction()
        if midi is None:
            # Never sung: black ball resting at the bottom.
            y, colour, glow = rest_y, COLOR_BALL_SILENT, False
        else:
            top_y = min(geo.midi_to_y(midi, height), rest_y)
            y = top_y + (rest_y - top_y) * drop
            if drop >= 1.0:
                colour, glow = COLOR_BALL_SILENT, False
            elif err is None:
                colour, glow = COLOR_BALL_IDLE, False
            else:
                bands = getattr(self, "_bands", (0, BALL_NEAR_CENTS, BALL_CORRECT_CENTS))
                colour, glow = ball_color_for_error(err, bands[2], bands[1])
        x = int(geo.cursor_x(width)) + GUTTER_W_PX
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        # The voice trail (2026-09-28): continuous smoothed runs only — no
        # strokes across pauses, no breath blips, no spikes (trail_runs).
        runs = []
        for run in trail_runs(self._tail_display(geo)):
            pts = []
            for t, m in run:
                tx = geo.time_to_x(float(t), self._now_ms, width) + GUTTER_W_PX
                if GUTTER_W_PX <= tx <= width:
                    # kept inside the roll: a pitch outside the drawn range
                    # rides its edge instead of crossing the lyrics
                    ty = min(max(geo.midi_to_y(float(m), height), 0.0), float(rest_y))
                    pts.append((tx, ty))
            if len(pts) >= 2:
                runs.append(pts)
        if runs and drop < 1.0:
            # The ball sits on the end of the line it draws (user: "the ball
            # and the line look like two things").  Frames reach the roll a
            # little after they are sung, so the line ends just before the
            # cursor; the ball goes there, at the line's own height, and
            # falls from there when the voice stops.
            end_x, end_y = runs[-1][-1]
            x = int(end_x)
            end_y = min(max(end_y, float(BALL_RADIUS_PX)), float(rest_y))
            y = end_y + (rest_y - end_y) * drop
        y = int(y)
        for pts in (runs if drop < 1.0 else []):
            path = QPainterPath()
            path.moveTo(pts[0][0], pts[0][1])
            for px, py in pts[1:]:
                path.lineTo(px, py)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            wide = QColor(colour)
            wide.setAlpha(int(60 * (1.0 - drop)))
            pen = QPen(wide, 7.0)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.drawPath(path)
            thin = QColor(colour)
            thin.setAlpha(int(230 * (1.0 - drop)))
            pen = QPen(thin, 2.2)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.drawPath(path)
        painter.setPen(Qt.PenStyle.NoPen)
        if glow:
            halo = QRadialGradient(float(x), float(y), float(BALL_HALO_RADIUS_PX))
            inner = QColor(colour)
            inner.setAlpha(150)
            outer = QColor(colour)
            outer.setAlpha(0)
            halo.setColorAt(0.0, inner)
            halo.setColorAt(1.0, outer)
            painter.setBrush(QBrush(halo))
            painter.drawEllipse(
                x - BALL_HALO_RADIUS_PX, y - BALL_HALO_RADIUS_PX,
                2 * BALL_HALO_RADIUS_PX, 2 * BALL_HALO_RADIUS_PX,
            )
        core = QRadialGradient(float(x) - 2.0, float(y) - 2.0, float(BALL_RADIUS_PX))
        core.setColorAt(0.0, QColor(colour).lighter(160))
        core.setColorAt(1.0, colour)
        painter.setBrush(QBrush(core))
        painter.drawEllipse(
            x - BALL_RADIUS_PX, y - BALL_RADIUS_PX,
            2 * BALL_RADIUS_PX, 2 * BALL_RADIUS_PX,
        )
        painter.restore()

    def _line_font(self, pt: int, bold: bool = False) -> QFont:
        """Cached lyric font (paint path must not allocate per frame)."""
        key = (int(pt), bool(bold))
        font = self._line_fonts.get(key)
        if font is None:
            font = QFont()
            font.setFamilies(LYRIC_FONT_FAMILIES)
            font.setPointSize(key[0])
            font.setBold(key[1])
            font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
            font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
            self._line_fonts[key] = font
        return font

    def _text_path(self, text: str, pt: int, bold: bool) -> QPainterPath:
        """Cached outline of ``text`` with its baseline at y = 0."""
        cache = self._text_paths
        key = (text, int(pt), bool(bold))
        path = cache.get(key)
        if path is None:
            if len(cache) > 64:  # a few lines on screen; drop old songs' lines
                cache.clear()
            path = QPainterPath()
            path.addText(0.0, 0.0, self._line_font(pt, bold), text)
            cache[key] = path
        return path

    def _text_sprite(self, text: str, pt: int, bold: bool, fill: QColor) -> tuple[QPixmap, float]:
        """Outlined text rendered ONCE into a pixmap; (pixmap, pad px).

        Stroking the outline path every frame (60 fps, two passes per line)
        held the GIL for several milliseconds per paint; the audio callback
        (5.3 ms blocks) then missed its deadline — the user heard crackles
        (2026-09-25).  A cached sprite makes each frame two cheap blits.
        """
        cache = self._text_sprites
        dpr = float(self.devicePixelRatioF()) if hasattr(self, "devicePixelRatioF") else 1.0
        key = (text, int(pt), bool(bold), fill.rgba(), dpr)
        hit = cache.get(key)
        if hit is not None:
            return hit
        if len(cache) > 200:
            cache.clear()
        fm = QFontMetrics(self._line_font(pt, bold))
        pad = LYRIC_OUTLINE_PX + 2.0
        w = fm.horizontalAdvance(text) + 2 * pad
        h = fm.height() + 2 * pad
        pm = QPixmap(max(1, int(w * dpr + 0.5)), max(1, int(h * dpr + 0.5)))
        pm.setDevicePixelRatio(dpr)
        pm.fill(Qt.GlobalColor.transparent)
        qp = QPainter(pm)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        qp.translate(pad, pad + fm.ascent())
        outline = QPen(LYRIC_OUTLINE, LYRIC_OUTLINE_PX)
        outline.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        path = self._text_path(text, pt, bold)
        qp.strokePath(path, outline)
        qp.fillPath(path, QBrush(fill))
        qp.end()
        cache[key] = (pm, pad)
        return pm, pad

    def _draw_lyric_line(
        self, painter, text: str, cx: float, top_y: float,
        max_width_px: float, fill: float,
        base: QColor, sung: QColor, *,
        preview: bool = False, bold: bool = True, top_pt: int = 22,
    ) -> float:
        """Draw one centered lyric line with a karaoke fill. No repaint.

        Returns the y below the drawn block.  ``fill`` is the fraction of
        characters already sung (see :mod:`singer.ui.lyrics`); the sung
        prefix is painted under a clip rect, so the boundary moves
        smoothly.  Cost is O(visual lines) — one or two — never O(history).
        """
        def measure(t: str, pt: int) -> float:
            return float(QFontMetrics(self._line_font(pt, bold)).horizontalAdvance(t))

        visual, pt = lyrics.layout_lyric_lines(
            text, max_width_px, measure, top_pt=top_pt)
        font = self._line_font(pt, bold)
        fm = QFontMetrics(font)
        y = top_y
        if preview:
            painter.save()
            painter.setOpacity(0.55)
        total_chars = sum(len(part) for part in visual) or 1
        sung_chars = fill * total_chars
        acc = 0.0
        for part in visual:
            if not part:
                continue
            w = float(fm.horizontalAdvance(part))
            x = cx - w / 2.0
            top = y
            part_sung = min(float(len(part)), max(0.0, sung_chars - acc))
            acc += len(part)
            base_pm, pad = self._text_sprite(part, pt, bold, base)
            painter.drawPixmap(int(round(x - pad)), int(round(top - pad)), base_pm)
            if part_sung > 0.0 and not preview:
                sung_w = lyrics.sung_width_px(part, part_sung, fm.horizontalAdvance)
                sung_pm, _ = self._text_sprite(part, pt, bold, sung)
                painter.save()
                painter.setClipRect(QRectF(x - pad, top - pad - 2.0,
                                           sung_w + pad, fm.height() + 2 * pad + 4.0))
                painter.drawPixmap(int(round(x - pad)), int(round(top - pad)), sung_pm)
                painter.restore()
            y += fm.height()
        if preview:
            painter.restore()
        return y

    def _word_rows(self, words: list[tuple[str, float]], max_w: float, bold: bool,
                   start_pt: int = LYRIC_ACTIVE_FONT_PT, one_row: bool = False):
        """(font pt, rows of (word, fill, width)) that fit ``max_w``.

        Shrinks from ``start_pt`` to LINE_FONT_MIN_PT, then (unless
        ``one_row``: a karaoke slot has room for one) splits into two rows
        at the word nearest the middle.
        """
        pt = start_pt
        while True:
            fm = QFontMetrics(self._line_font(pt, bold))
            gap = fm.horizontalAdvance(" ") * 1.8
            items = [(w, f, float(fm.horizontalAdvance(w))) for w, f in words]
            total = sum(i[2] for i in items) + gap * max(0, len(items) - 1)
            if total <= max_w or pt <= lyrics.LINE_FONT_MIN_PT:
                break
            pt -= 2
        if total <= max_w or len(items) < 2 or one_row:
            return pt, gap, [items]
        acc, half, cut = 0.0, total / 2.0, 1
        for i, it in enumerate(items):
            acc += it[2] + gap
            if acc >= half:
                cut = max(1, i + 1)
                break
        return pt, gap, [items[:cut], items[cut:]]

    def _draw_lyric_words(self, painter, phrase, cx: float, top_y: float,
                          max_w: float, preview: bool, start_pt: int = LYRIC_ACTIVE_FONT_PT,
                          one_row: bool = False, opacity: float = 0.6,
                          dots: int = 0) -> float:
        """Current line as words, each with its own progress underline.

        Sung words turn green, the sounding one is wiped green letter by
        letter, the underline under each word fills with its progress
        (mockup, stage 2).  Text comes from cached sprites (see
        _text_sprite: no per-frame path stroking), the bars are rounded
        rects — cost O(words), never O(history).
        """
        bold = True
        words = lyrics.word_progress(phrase, self._now_ms)
        if not words:
            return top_y
        if preview:
            words = [(w, 0.0) for w, _f in words]
        pt, gap, rows = self._word_rows(words, max_w, bold, start_pt, one_row)
        fm = QFontMetrics(self._line_font(pt, bold))
        bar_h = 5.0
        y = top_y
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if preview:
            painter.setOpacity(opacity)
        for ri, row in enumerate(rows):
            row_w = sum(it[2] for it in row) + gap * max(0, len(row) - 1)
            x = cx - row_w / 2.0
            if dots and ri == 0:
                # 3-2-1 countdown before a line that follows a long pause
                r = max(4.0, fm.height() * 0.16)
                for k in range(3):
                    lit = k < dots
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(LYRIC_BAR_FILL if lit else LYRIC_BAR_TRACK)
                    dx = x - 18.0 - (2 - k) * (2.6 * r) - r
                    painter.drawEllipse(QRectF(dx - r, y + fm.height() / 2.0 - r, 2 * r, 2 * r))
            for word, fill, w in row:
                base_pm, pad = self._text_sprite(word, pt, bold, LYRIC_UNSUNG)
                ox, oy = int(round(x - pad)), int(round(y - pad))
                if fill >= 1.0:
                    sung_pm, _ = self._text_sprite(word, pt, bold, LYRIC_SUNG)
                    painter.drawPixmap(ox, oy, sung_pm)
                else:
                    painter.drawPixmap(ox, oy, base_pm)
                    if fill > 0.0:
                        sung_pm, _ = self._text_sprite(word, pt, bold, LYRIC_SUNG)
                        sw = lyrics.sung_width_px(word, fill * len(word), fm.horizontalAdvance)
                        painter.save()
                        painter.setClipRect(QRectF(x - pad, y - pad - 2.0, sw + pad,
                                                   fm.height() + 2 * pad + 4.0))
                        painter.drawPixmap(ox, oy, sung_pm)
                        painter.restore()
                by = y + fm.height() + 4.0
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(LYRIC_BAR_TRACK)
                painter.drawRoundedRect(QRectF(x, by, w, bar_h), bar_h / 2, bar_h / 2)
                if fill > 0.0:
                    painter.setBrush(LYRIC_BAR_FILL)
                    painter.drawRoundedRect(QRectF(x, by, max(bar_h, w * fill), bar_h),
                                            bar_h / 2, bar_h / 2)
                x += w + gap
            y += fm.height() + bar_h + 10.0
        painter.restore()
        return y

    def _draw_lyrics(self, painter, geo, width, roll_height) -> None:
        """Current line big and centered, next line dim below it (18.2).

        The line is a chart phrase (``"".join`` of its syllables); the
        karaoke fill follows syllable times with interpolation inside the
        sounding syllable.  Syllable cells on the timeline are gone —
        only the presentation changed, the notes still carry the timing
        the scorer needs.
        """
        shown = getattr(self, "_lyric_phrases", None) or geo.phrases
        # Two fixed rows (2026-09-27): line i lives in row i % 2; the row of
        # a finished line is refilled with the line after next, so what to
        # sing next is readable a whole line ahead (lyrics.karaoke_slots).
        top, bottom, active_slot, active_idx = lyrics.karaoke_slots(shown, self._now_ms)
        cx = width / 2.0
        max_w = max(50.0, width - 140.0)      # room for the countdown dots
        slot_h = (LYRIC_STRIP_PX - 12.0) / 2.0
        dots = lyrics.countdown(shown, active_idx, self._now_ms)
        for slot, phrase in ((0, top), (1, bottom)):
            if phrase is None or not phrase.text.strip():
                continue
            y = roll_height + 6.0 + slot * slot_h
            active = slot == active_slot
            self._draw_lyric_words(
                painter, phrase, cx, y, max_w, preview=not active,
                start_pt=LYRIC_ROW_FONT_PT, one_row=True, opacity=0.5,
                dots=dots if active else 0)
