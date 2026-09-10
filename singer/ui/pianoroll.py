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
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget

from singer.chart.model import Chart, NoteType
from singer.ui.geometry import PianoRollGeometry, ViewConfig

# Colours chosen to stay legible on the dark background.
BACKGROUND = QColor(24, 26, 32)
GRID_LINE = QColor(40, 44, 54)
GRID_OCTAVE = QColor(58, 64, 78)
CURSOR = QColor(240, 84, 84)
TEXT = QColor(206, 212, 224)
TEXT_ACTIVE = QColor(255, 255, 255)
TEXT_DIM = QColor(130, 136, 152)

NOTE_COLOURS = {
    NoteType.NORMAL: QColor(88, 150, 240),
    NoteType.GOLDEN: QColor(232, 186, 78),
    NoteType.RAP: QColor(126, 132, 148),
    NoteType.GOLDEN_RAP: QColor(184, 158, 96),
    NoteType.FREESTYLE: QColor(70, 76, 92),
}

LYRIC_STRIP_PX = 68

LYRIC_FONT_PT = 15
LYRIC_ACTIVE_FONT_PT = 20

# Live F0 line colours by pitch error (cents)
COLOR_GREEN = QColor(80, 200, 80)     # < 20 cents
COLOR_YELLOW = QColor(200, 200, 50)   # 20–50 cents
COLOR_RED = QColor(220, 60, 60)       # ≥ 50 cents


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


class PianoRoll(QWidget):
    """Renders notes scrolling past a fixed cursor."""

    def __init__(self, parent: QWidget | None = None, config: ViewConfig | None = None,
                 *, hop_ms: float = 10.0, live_gap_hops: int = 3):
        super().__init__(parent)
        self.setMinimumSize(640, 320)
        self.setAutoFillBackground(False)
        self._config = config or ViewConfig()
        self._geometry: PianoRollGeometry | None = None
        self._now_ms = 0.0
        self._font = QFont()
        self._font.setPointSize(11)
        self._font_lyric = QFont()
        self._font_lyric.setPointSize(LYRIC_FONT_PT)
        self._font_lyric_active = QFont()
        self._font_lyric_active.setPointSize(LYRIC_ACTIVE_FONT_PT)
        self._font_lyric_active.setBold(True)
        # Display-only history: bounded ring (full trace lives in LiveSession).
        self._live = LiveTrace(keep_ms=LIVE_KEEP_MS, hop_ms=hop_ms)
        self._k_phrase = 0
        self._active_expected_hz: float | None = None
        # Frame spacing of the pitch backend driving the overlay
        # (yin: 10 ms).  The pause gap is counted in frames
        # (ui.live_gap_hops), never in hard-coded ms.
        self._hop_ms = float(hop_ms)
        self._live_gap_hops = int(live_gap_hops)

    # ---- state ---------------------------------------------------------

    def set_chart(self, chart: Chart) -> None:
        self._geometry = PianoRollGeometry(chart, self._config)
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
        for lf in frames:
            self._live.append(lf.song_time_ms, lf.f0_hz, lf.voiced)
        self._k_phrase = k_phrase

    @property
    def geometry_model(self) -> PianoRollGeometry | None:
        return self._geometry

    # ---- private helpers -----------------------------------------------

    def _expected_hz_for_note(self, note_midi: int) -> float:
        """Expected F0 for a note at midi, adjusted by k_phrase."""
        return 440.0 * (2.0 ** ((note_midi + self._k_phrase - 69) / 12.0))

    def _error_cents(self, f0_hz: float, expected_hz: float) -> float:
        """Signed pitch error in cents."""
        if f0_hz <= 0 or expected_hz <= 0:
            return 0.0
        return 1200.0 * math.log2(f0_hz / expected_hz)

    def _color_for_error(self, err_cents: float) -> QColor:
        """Map pitch error to display colour."""
        abs_err = abs(err_cents)
        if abs_err < 20.0:
            return COLOR_GREEN
        elif abs_err < 50.0:
            return COLOR_YELLOW
        else:
            return COLOR_RED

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
        painter.fillRect(self.rect(), BACKGROUND)

        geo = self._geometry
        if geo is None:
            painter.setPen(TEXT)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "Открой чарт и аудио: Файл → Открыть песню")
            painter.end()
            return

        width = self.width()
        roll_height = max(1, self.height() - LYRIC_STRIP_PX)

        self._draw_pitch_grid(painter, geo, width, roll_height)
        self._draw_notes(painter, geo, width, roll_height)
        self._draw_live_f0(painter, geo, width, roll_height)
        self._draw_cursor(painter, width, roll_height)
        self._draw_lyrics(painter, geo, width, roll_height)
        painter.end()

    def _draw_pitch_grid(self, painter, geo, width, height) -> None:
        row = geo.row_height(height)
        for midi in range(geo.midi_lo, geo.midi_hi + 1):
            y = geo.midi_to_y(midi, height)
            painter.setPen(QPen(GRID_OCTAVE if midi % 12 == 0 else GRID_LINE, 1))
            painter.drawLine(0, int(y), width, int(y))
        if row >= 9:  # only label when rows are tall enough to read
            painter.setPen(QPen(GRID_LINE, 1))

    def _draw_notes(self, painter, geo, width, height) -> None:
        row = geo.row_height(height)
        note_h = max(3.0, row * 0.8)
        active = geo.active_note(self._now_ms)
        for note in geo.visible_notes(self._now_ms):
            x0 = geo.time_to_x(note.start_ms, self._now_ms, width)
            x1 = geo.time_to_x(note.end_ms, self._now_ms, width)
            y = geo.midi_to_y(note.midi, height) - note_h / 2
            colour = NOTE_COLOURS.get(note.type, NOTE_COLOURS[NoteType.NORMAL])
            if note is active:
                colour = colour.lighter(150)
            rect = QRectF(x0, y, max(2.0, x1 - x0), note_h)
            painter.fillRect(rect, colour)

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
        line_h = max(2.0, row * 0.3)

        for lo, hi in ranges:
            pts = []
            for j in range(lo, hi):
                if not _wv[j] or wf[j] <= 0:
                    continue
                # Find the active note's expected pitch at this time
                active_note = geo.active_note(float(wt[j]))
                if active_note is None:
                    continue
                expected_hz = self._expected_hz_for_note(active_note.midi)
                err_cents = self._error_cents(float(wf[j]), expected_hz)
                colour = self._color_for_error(err_cents)
                y = geo.midi_to_y(active_note.midi, height)
                x = geo.time_to_x(float(wt[j]), self._now_ms, width)
                pts.append((x, y, colour))

            if len(pts) < 2:
                continue
            for i in range(len(pts) - 1):
                x0 = int(pts[i][0])
                y0 = int(pts[i][1])
                x1 = int(pts[i + 1][0])
                y1 = int(pts[i + 1][1])
                painter.setPen(QPen(pts[i][2], int(line_h)))
                painter.drawLine(x0, y0, x1, y1)
            # Last segment
            if pts:
                last = pts[-1]
                painter.setPen(QPen(last[2], int(line_h)))
                painter.drawPoint(int(last[0]), int(last[1]))

    def _draw_cursor(self, painter, width, height) -> None:
        x = int(self._geometry.cursor_x(width))
        painter.setPen(QPen(CURSOR, 2))
        painter.drawLine(x, 0, x, height)

    def _draw_lyrics(self, painter, geo, width, roll_height) -> None:
        """Current phrase big next to the notes, sung syllable highlighted.

        Karaoke style: the whole current phrase (``phrase_at``) is drawn
        bright so the eye reads ahead; the active syllable is white, bold
        and larger; neighbouring phrases stay dim.  Baseline sits at the
        top of the strip, right under the notes — not at the screen edge.
        """
        active = geo.active_note(self._now_ms)
        visible = geo.visible_notes(self._now_ms)
        if not visible:
            return
        phrase = geo.phrase_at(self._now_ms)
        phrase_ids = {id(n) for n in phrase.notes} if phrase is not None else set()
        baseline_y = roll_height + LYRIC_STRIP_PX * 0.55
        for note in visible:
            if not note.text:
                continue
            if note is active:
                painter.setFont(self._font_lyric_active)
                painter.setPen(TEXT_ACTIVE)
            elif id(note) in phrase_ids:
                painter.setFont(self._font_lyric)
                painter.setPen(TEXT)
            else:
                painter.setFont(self._font)
                painter.setPen(TEXT_DIM)
            x = geo.time_to_x(note.start_ms, self._now_ms, width)
            text_w = painter.fontMetrics().horizontalAdvance(note.text)
            if x > width or x + text_w < 0:
                continue
            painter.drawText(int(x), int(baseline_y), note.text)
