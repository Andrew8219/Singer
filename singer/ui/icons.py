"""Line icons of the home screen, painted (no image files, any colour).

``icon(name, colour)`` -> QIcon; names: note, person, list, heart,
heart-fill, gear, clock, headphones, speaker, wave, mic, search, dots,
play, plus, sun, chevron.  Drawn on a 24x24 grid at 2x for crisp HiDPI.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

NAMES = ("note", "person", "list", "heart", "heart-fill", "gear", "clock", "headphones",
         "speaker", "wave", "mic", "search", "dots", "play", "plus", "sun", "chevron")

_cache: dict[tuple, QIcon] = {}


def _heart() -> QPainterPath:
    p = QPainterPath()
    p.moveTo(12, 20)
    p.cubicTo(4, 14.5, 2.5, 10, 4.5, 7)
    p.cubicTo(6.5, 4, 10.5, 4.5, 12, 7.5)
    p.cubicTo(13.5, 4.5, 17.5, 4, 19.5, 7)
    p.cubicTo(21.5, 10, 20, 14.5, 12, 20)
    return p


def _draw(p: QPainter, name: str, c: QColor) -> None:
    pen = QPen(c, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    if name == "note":
        p.drawLine(QPointF(9, 17), QPointF(9, 5))
        p.drawLine(QPointF(9, 5), QPointF(18, 3.5))
        p.drawLine(QPointF(18, 3.5), QPointF(18, 15))
        p.setBrush(c)
        p.drawEllipse(QPointF(6.5, 17.5), 2.8, 2.3)
        p.drawEllipse(QPointF(15.5, 15.5), 2.8, 2.3)
    elif name == "person":
        p.drawEllipse(QPointF(12, 8), 4, 4)
        path = QPainterPath()
        path.moveTo(4.5, 20)
        path.cubicTo(5, 14, 19, 14, 19.5, 20)
        p.drawPath(path)
    elif name == "list":
        for y in (6, 12, 18):
            p.drawLine(QPointF(9, y), QPointF(20, y))
            p.drawPoint(QPointF(4.5, y))
    elif name in ("heart", "heart-fill"):
        if name == "heart-fill":
            p.setBrush(c)
        p.drawPath(_heart())
    elif name == "gear":
        p.drawEllipse(QPointF(12, 12), 3, 3)
        p.drawEllipse(QPointF(12, 12), 6.5, 6.5)
        for k in range(8):
            a = k * math.pi / 4
            p.drawLine(QPointF(12 + 6.5 * math.cos(a), 12 + 6.5 * math.sin(a)),
                       QPointF(12 + 9 * math.cos(a), 12 + 9 * math.sin(a)))
    elif name == "clock":
        p.drawEllipse(QPointF(12, 12), 8.5, 8.5)
        p.drawLine(QPointF(12, 12), QPointF(12, 7))
        p.drawLine(QPointF(12, 12), QPointF(15.5, 14))
    elif name == "headphones":
        path = QPainterPath()
        path.moveTo(4, 15)
        path.cubicTo(4, 4, 20, 4, 20, 15)
        p.drawPath(path)
        p.setBrush(c)
        p.drawRoundedRect(QRectF(3, 13, 4.5, 7), 1.5, 1.5)
        p.drawRoundedRect(QRectF(16.5, 13, 4.5, 7), 1.5, 1.5)
    elif name in ("wave", "speaker"):
        hs = (4, 9, 14, 8, 12, 5) if name == "wave" else (6, 12, 16, 12, 6)
        n = len(hs)
        for i, h in enumerate(hs):
            x = 12 + (i - (n - 1) / 2) * 3.4
            p.drawLine(QPointF(x, 12 - h / 2), QPointF(x, 12 + h / 2))
    elif name == "mic":
        p.drawRoundedRect(QRectF(9, 3, 6, 11), 3, 3)
        path = QPainterPath()
        path.moveTo(5.5, 11)
        path.cubicTo(5.5, 19, 18.5, 19, 18.5, 11)
        p.drawPath(path)
        p.drawLine(QPointF(12, 17.5), QPointF(12, 21))
    elif name == "search":
        p.drawEllipse(QPointF(10.5, 10.5), 6, 6)
        p.drawLine(QPointF(15, 15), QPointF(20, 20))
    elif name == "dots":
        p.setBrush(c)
        for y in (5.5, 12, 18.5):
            p.drawEllipse(QPointF(12, y), 1.6, 1.6)
    elif name == "play":
        p.setBrush(c)
        path = QPainterPath()
        path.moveTo(7, 4.5)
        path.lineTo(19, 12)
        path.lineTo(7, 19.5)
        path.closeSubpath()
        p.drawPath(path)
    elif name == "plus":
        p.drawLine(QPointF(12, 5), QPointF(12, 19))
        p.drawLine(QPointF(5, 12), QPointF(19, 12))
    elif name == "sun":
        p.drawEllipse(QPointF(12, 12), 4, 4)
        for k in range(8):
            a = k * math.pi / 4
            p.drawLine(QPointF(12 + 7 * math.cos(a), 12 + 7 * math.sin(a)),
                       QPointF(12 + 9.5 * math.cos(a), 12 + 9.5 * math.sin(a)))
    elif name == "chevron":
        p.drawLine(QPointF(7, 10), QPointF(12, 15))
        p.drawLine(QPointF(12, 15), QPointF(17, 10))


def pixmap(name: str, colour: str, size: int = 18) -> QPixmap:
    scale = 2
    pm = QPixmap(size * scale, size * scale)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.scale(size * scale / 24.0, size * scale / 24.0)
    _draw(p, name, QColor(colour))
    p.end()
    pm.setDevicePixelRatio(scale)
    return pm


def icon(name: str, colour: str, size: int = 18) -> QIcon:
    if name not in NAMES:
        raise KeyError(name)
    key = (name, colour, size)
    if key not in _cache:
        _cache[key] = QIcon(pixmap(name, colour, size))
    return _cache[key]
