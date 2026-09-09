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
from dataclasses import dataclass, field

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

NOTE_COLOURS = {
    NoteType.NORMAL: QColor(88, 150, 240),
    NoteType.GOLDEN: QColor(232, 186, 78),
    NoteType.RAP: QColor(126, 132, 148),
    NoteType.GOLDEN_RAP: QColor(184, 158, 96),
    NoteType.FREESTYLE: QColor(70, 76, 92),
}

LYRIC_STRIP_PX = 44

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
    """
    voiced = [lf for lf in frames if lf.voiced and lf.f0_hz > 0]
    if not voiced:
        return []
    gap_threshold_ms = gap_hops * hop_ms
    segments: list[list[LiveFrame]] = []
    current: list[LiveFrame] = [voiced[0]]
    for i in range(1, len(voiced)):
        if voiced[i].song_time_ms - voiced[i - 1].song_time_ms > gap_threshold_ms:
            segments.append(current)
            current = [voiced[i]]
        else:
            current.append(voiced[i])
    segments.append(current)
    return segments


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
        self._live_frames: list[LiveFrame] = []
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

    def set_live_data(
        self,
        frames: list[LiveFrame],
        k_phrase: int = 0,
    ) -> None:
        """Set the live F0 frames for the overlay.

        Does NOT store smoothed values — the caller is responsible
        for pre-smoothing for display only.  These frames are not
        passed to the scorer.
        """
        self._live_frames = frames
        self._k_phrase = k_phrase
        self.update()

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
        """Find the live frame closest to the current time."""
        if not self._live_frames:
            return None
        # Binary-ish search: find frame with song_time_ms closest to _now_ms
        for lf in self._live_frames:
            if lf.song_time_ms >= self._now_ms:
                return lf
        return self._live_frames[-1] if self._live_frames else None

    def _segments_for_live_f0(self) -> list[list[LiveFrame]]:
        """Split live frames into voiced segments with gaps for silence."""
        return segment_live_frames(
            self._live_frames,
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

        Segments are broken at pauses. Unvoiced frames are skipped.
        No allocation in this path — uses pre-computed segments.
        """
        segments = self._segments_for_live_f0()
        if not segments:
            return

        row = geo.row_height(height)
        line_h = max(2.0, row * 0.3)

        for segment in segments:
            if len(segment) < 2:
                continue
            pts = []
            for lf in segment:
                # Find the active note's expected pitch at this time
                active_note = geo.active_note(lf.song_time_ms)
                if active_note is None:
                    continue
                expected_hz = self._expected_hz_for_note(active_note.midi)
                err_cents = self._error_cents(lf.f0_hz, expected_hz)
                colour = self._color_for_error(err_cents)
                y = geo.midi_to_y(active_note.midi, height)
                x = geo.time_to_x(lf.song_time_ms, self._now_ms, width)
                pts.append((x, y, colour))

            if len(pts) < 2:
                continue
            pen = QPen(pts[0][2], int(line_h))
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
        """Current line of lyrics, with the sung syllable highlighted."""
        painter.setFont(self._font)
        active = geo.active_note(self._now_ms)
        visible = geo.visible_notes(self._now_ms)
        if not visible:
            return
        y = roll_height + LYRIC_STRIP_PX * 0.66
        for note in visible:
            if not note.text:
                continue
            x = geo.time_to_x(note.start_ms, self._now_ms, width)
            painter.setPen(TEXT_ACTIVE if note is active else TEXT)
            painter.drawText(QRectF(x, y - 16, 240, 22),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                             note.text)
