"""Scrolling piano-roll widget.

Draws the reference melody against the song timeline. All coordinate maths
lives in :mod:`singer.ui.geometry`; this file only paints.

Note text is rendered by concatenation, not by joining with spaces: UltraStar
stores the space that separates two words as a leading space on the following
syllable (Req 1.5), so ``"".join`` reproduces the lyric exactly while
``" ".join`` would double every gap.
"""

from __future__ import annotations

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


class PianoRoll(QWidget):
    """Renders notes scrolling past a fixed cursor."""

    def __init__(self, parent: QWidget | None = None, config: ViewConfig | None = None):
        super().__init__(parent)
        self.setMinimumSize(640, 320)
        self.setAutoFillBackground(False)
        self._config = config or ViewConfig()
        self._geometry: PianoRollGeometry | None = None
        self._now_ms = 0.0
        self._font = QFont()
        self._font.setPointSize(11)

    # ---- state ---------------------------------------------------------

    def set_chart(self, chart: Chart) -> None:
        self._geometry = PianoRollGeometry(chart, self._config)
        self.update()

    def set_position(self, now_ms: float) -> None:
        self._now_ms = now_ms
        self.update()

    @property
    def geometry_model(self) -> PianoRollGeometry | None:
        return self._geometry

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
            # Draw the syllable at its own start: spacing then comes from the
            # timeline itself, and leading spaces stay visible.
            painter.drawText(QRectF(x, y - 16, 240, 22),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                             note.text)
