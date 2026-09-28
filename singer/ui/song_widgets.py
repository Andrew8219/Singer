"""Small painted widgets of the song screen (user's mockup, stage 2).

SeekBar — the thin green song progress at the top, click/drag to seek;
ScoreRing — the round score gauge in the bottom panel.  Both paint
themselves (no stylesheet), both are cheap enough for the 60 Hz tick.
The arithmetic lives in pure functions so it is tested without Qt.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QEasingCurve, QRectF, Qt, QVariantAnimation, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from singer.ui import theme


def fraction_at(x: float, width: float, margin: float = 0.0) -> float:
    """Seek fraction for a click at ``x`` on a bar ``width`` wide."""
    usable = max(1.0, width - 2 * margin)
    return min(1.0, max(0.0, (x - margin) / usable))


def ring_span_deg(value: float | None) -> float:
    """Arc length of the score ring for a 0..100 score (None -> 0)."""
    if value is None:
        return 0.0
    return 360.0 * min(100.0, max(0.0, float(value))) / 100.0


def cents_text(err_cents: float | None) -> str:
    """"+32 цента ▲" / "−15 центов ▼" / "в ноту" for the note readout."""
    if err_cents is None:
        return ""
    c = int(round(err_cents))
    if abs(c) < 5:
        return "в ноту"
    n = abs(c)
    if n % 10 == 1 and n % 100 != 11:
        word = "цент"
    elif 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        word = "цента"
    else:
        word = "центов"
    sign = "+" if c > 0 else "−"
    arrow = "▲" if c > 0 else "▼"
    return f"{sign}{n} {word} {arrow}"


def progress_points(scores: list[float], width: float, height: float,
                    margin: float = 10.0) -> list[tuple[float, float]]:
    """Screen points of a song's take scores (0..100, oldest first) for the
    progress line: evenly spread in x, 100 at the top."""
    n = len(scores)
    if n == 0:
        return []
    w = max(1.0, width - 2 * margin)
    h = max(1.0, height - 2 * margin)
    out = []
    for i, v in enumerate(scores):
        x = margin + (w * i / (n - 1) if n > 1 else w / 2.0)
        y = margin + h * (1.0 - min(100.0, max(0.0, float(v))) / 100.0)
        out.append((x, y))
    return out


class ProgressChart(QWidget):
    """A song's scores over its takes (results page, 2026-09-27): a line,
    the best take gold, this take green and larger."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(110)
        self._scores: list[float] = []

    def set_scores(self, scores: list[float]) -> None:
        self._scores = [float(v) for v in scores]
        self.setToolTip("  ".join(f"{v:.0f}" for v in self._scores))
        self.update()

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        m = 12.0
        for level in (0, 50, 100):
            y = m + (self.height() - 2 * m) * (1 - level / 100.0)
            p.setPen(QPen(QColor(theme.DARK["BORDER"]), 1))
            p.drawLine(int(m), int(y), int(self.width() - m), int(y))
        pts = progress_points(self._scores, self.width(), self.height(), m)
        if len(pts) >= 2:
            path = QPainterPath()
            path.moveTo(*pts[0])
            for x, y in pts[1:]:
                path.lineTo(x, y)
            p.setPen(QPen(QColor(theme.ACCENT), 2.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
        best = max(range(len(pts)), key=lambda i: self._scores[i]) if pts else -1
        p.setPen(Qt.PenStyle.NoPen)
        for i, (x, y) in enumerate(pts):
            last = i == len(pts) - 1
            r = 6.0 if last else 3.5
            p.setBrush(QColor(theme.ACCENT if last else theme.SUCCESS if i == best else theme.TEXT_DIM))
            p.drawEllipse(QRectF(x - r, y - r, 2 * r, 2 * r))
        p.end()


class SeekBar(QWidget):
    seek_requested = Signal(float)   # fraction 0..1, on release

    MARGIN = 6.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(22)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._value = 0.0
        self._drag: float | None = None
        self._hover = False

    @property
    def dragging(self) -> bool:
        return self._drag is not None

    def set_value(self, fraction: float) -> None:
        f = min(1.0, max(0.0, float(fraction)))
        if abs(f - self._value) > 1e-4:
            self._value = f
            if self._drag is None:
                self.update()

    def mousePressEvent(self, e):  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton:
            self._drag = fraction_at(e.position().x(), self.width(), self.MARGIN)
            self.update()

    def mouseMoveEvent(self, e):  # noqa: N802
        if self._drag is not None:
            self._drag = fraction_at(e.position().x(), self.width(), self.MARGIN)
            self.update()

    def mouseReleaseEvent(self, e):  # noqa: N802
        if self._drag is not None:
            f = self._drag
            self._drag = None
            self._value = f
            self.update()
            self.seek_requested.emit(f)

    def enterEvent(self, e):  # noqa: N802
        self._hover = True
        self.update()

    def leaveEvent(self, e):  # noqa: N802
        self._hover = False
        self.update()

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        h = 6.0
        y = (self.height() - h) / 2.0
        x0 = self.MARGIN
        w = max(1.0, self.width() - 2 * self.MARGIN)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#1c2b45"))
        p.drawRoundedRect(QRectF(x0, y, w, h), h / 2, h / 2)
        f = self._drag if self._drag is not None else self._value
        if f > 0:
            g = QLinearGradient(x0, 0, x0 + w, 0)
            g.setColorAt(0.0, QColor(theme.ACCENT_DARK))
            g.setColorAt(1.0, QColor(theme.ACCENT))
            p.setBrush(QBrush(g))
            p.drawRoundedRect(QRectF(x0, y, max(h, w * f), h), h / 2, h / 2)
        if self._hover or self._drag is not None:
            p.setBrush(QColor(theme.DARK["TEXT"]))
            cx = x0 + w * f
            p.drawEllipse(QRectF(cx - 7, self.height() / 2 - 7, 14, 14))
        p.end()


RING_ANIM_MS = 450
RING_BUMP = 0.12   # the number grows by this fraction at mid-animation


class ScoreRing(QWidget):
    """Round gauge: green arc for the score, the number in the middle."""

    def __init__(self, parent=None, diameter: int = 96):
        super().__init__(parent)
        self.setFixedSize(diameter, diameter)
        self._value: float | None = None
        # Animation (user, 2026-09-28: "a little life"): the arc and the
        # number glide to a new score and the number bumps once.  _value is
        # the real score at once; only the drawing (_shown, _bump) moves.
        self._shown: float | None = None
        self._bump = 0.0
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(RING_ANIM_MS)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim)
        self._anim_from = 0.0

    def set_value(self, value: float | None) -> None:
        if value == self._value:
            return
        old, self._value = self._value, value
        self._anim.stop()
        if value is None or old is None or not self.isVisible():
            self._shown, self._bump = value, 0.0
            self.update()
            return
        self._anim_from = float(self._shown if self._shown is not None else old)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.start()

    def _on_anim(self, t) -> None:
        t = float(t)
        target = float(self._value) if self._value is not None else 0.0
        self._shown = self._anim_from + (target - self._anim_from) * t
        self._bump = math.sin(math.pi * t)
        self.update()

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen_w = 9.0
        r = QRectF(pen_w / 2 + 1, pen_w / 2 + 1,
                   self.width() - pen_w - 2, self.height() - pen_w - 2)
        track = QPen(QColor("#13233d"), pen_w)
        p.setPen(track)
        p.drawEllipse(r)
        span = ring_span_deg(self._shown)
        if span > 0:
            arc = QPen(QColor(theme.ACCENT), pen_w)
            arc.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(arc)
            # Qt angles: 1/16 degree, 0 = 3 o'clock, positive = counter-clockwise.
            p.drawArc(r, 90 * 16, -int(span * 16))
        p.setPen(QColor(theme.DARK["TEXT"]))
        big = QFont(self.font())
        big.setPointSizeF(max(10.0, self.height() / 4.2) * (1.0 + RING_BUMP * self._bump))
        big.setFamilies(["Cascadia Mono", "Consolas", "Segoe UI"])
        big.setBold(True)
        p.setFont(big)
        num = "–" if self._shown is None else f"{self._shown:.0f}"
        p.drawText(QRectF(0, 0, self.width(), self.height() * 0.62),
                   Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom, num)
        small = QFont(self.font())
        small.setPointSizeF(max(7.0, self.height() / 10.0))
        p.setFont(small)
        p.setPen(QColor(theme.DARK["TEXT_DIM"]))
        p.drawText(QRectF(0, self.height() * 0.62, self.width(), self.height() * 0.2),
                   Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, "/ 100")
        p.end()
