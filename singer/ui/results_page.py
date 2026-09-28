"""Results after a take (UI stage 3, user 2026-09-27).

Opens by itself when the song ends (or the take is stopped): the score
ring, a grade, the four dimensions, a strip of the song's phrases coloured
by score (click one to sing from there), what went well, habits to work
on and the concrete places that cost the most points — each with a
"sing from here" button.  All words come from singer/scoring/critique.py;
this page only lays them out in the app's look (singer/ui/theme.py).
"""

from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPainter
from PySide6.QtWidgets import (
    QFrame, QGraphicsOpacityEffect, QGridLayout, QHBoxLayout, QLabel, QProgressBar, QPushButton, QScrollArea,
    QVBoxLayout, QWidget,
)

from singer.scoring.critique import Critique, PhraseMark, mmss
from singer.ui import theme
from singer.ui.results import TILE_DEFS
from singer.ui.song_widgets import ProgressChart, ScoreRing

#: Issue kind -> accent colour of its card title.
KIND_COLOURS = {   # misses amber, the rest neutral cyan (palette, 2026-09-28)
    "missed": theme.WARN, "late": theme.WARN, "far": theme.WARN,
    "flat": theme.WARN, "sharp": theme.WARN, "off": theme.WARN,
    "unstable": theme.ACCENT, "short": theme.ACCENT, "long": theme.ACCENT,
    "rhythm": theme.ACCENT, "mixed": theme.TEXT_DIM,
}


def score_colour(score: float | None) -> str:
    """Strip colour of one phrase: not sung / red / amber / cyan / emerald."""
    if score is None:
        return "#1c2b45"
    if score >= 80:
        return theme.SUCCESS
    if score >= 60:
        return theme.ACCENT
    if score >= 40:
        return theme.WARN
    return theme.DANGER


def strip_span(marks: list[PhraseMark]) -> tuple[float, float]:
    if not marks:
        return 0.0, 1.0
    a = min(m.start_ms for m in marks)
    b = max(m.end_ms for m in marks)
    return a, max(b, a + 1.0)


def phrase_at(x: float, width: float, marks: list[PhraseMark], margin: float = 0.0) -> int | None:
    """Index of the phrase under ``x`` on the strip (nearest within 6 px)."""
    if not marks or width <= 2 * margin:
        return None
    a, b = strip_span(marks)
    scale = (width - 2 * margin) / (b - a)
    best, best_d = None, 6.0
    for i, m in enumerate(marks):
        x0 = margin + (m.start_ms - a) * scale
        x1 = margin + (m.end_ms - a) * scale
        d = 0.0 if x0 <= x <= x1 else min(abs(x - x0), abs(x - x1))
        if d <= best_d:
            best, best_d = i, d
    return best


class PhraseStrip(QWidget):
    """The song as a row of phrase blocks coloured by their score."""

    jump = Signal(float)      # song ms of the clicked phrase
    MARGIN = 4.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(34)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._marks: list[PhraseMark] = []
        self._hover: int | None = None

    def set_marks(self, marks: list[PhraseMark]) -> None:
        self._marks = list(marks)
        self._hover = None
        self.update()

    def mouseMoveEvent(self, e):  # noqa: N802
        i = phrase_at(e.position().x(), self.width(), self._marks, self.MARGIN)
        if i != self._hover:
            self._hover = i
            if i is None:
                self.setToolTip("")
            else:
                m = self._marks[i]
                sc = "не пелась" if m.score is None else f"{m.score:.0f} баллов"
                self.setToolTip(f"{mmss(m.start_ms)} · фраза {i + 1} · {sc}")
            self.update()

    def leaveEvent(self, _e):  # noqa: N802
        self._hover = None
        self.update()

    def mouseReleaseEvent(self, e):  # noqa: N802
        i = phrase_at(e.position().x(), self.width(), self._marks, self.MARGIN)
        if i is not None:
            self.jump.emit(self._marks[i].start_ms)

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        if not self._marks:
            p.end()
            return
        a, b = strip_span(self._marks)
        w = self.width() - 2 * self.MARGIN
        scale = w / (b - a)
        h = self.height()
        for i, m in enumerate(self._marks):
            x0 = self.MARGIN + (m.start_ms - a) * scale
            x1 = max(x0 + 3.0, self.MARGIN + (m.end_ms - a) * scale - 1.5)
            c = QColor(score_colour(m.score))
            if i == self._hover:
                c = c.lighter(135)
            p.setBrush(c)
            inset = 2.0 if i == self._hover else 6.0
            p.drawRoundedRect(QRectF(x0, inset, x1 - x0, h - 2 * inset), 3, 3)
        p.end()


#: Cards of the "places with mistakes" list fade in one after another
#: (user, 2026-09-28: "smooth appearance of cards").
CARD_FADE_MS = 260
CARD_FADE_STEP_MS = 70


def fade_in(widget: QWidget, delay_ms: int = 0) -> None:
    """Fade ``widget`` in after ``delay_ms``.  Skipped offscreen (the
    screenshot tools grab at once and would catch it transparent)."""
    if QGuiApplication.platformName() == "offscreen":
        return
    effect = QGraphicsOpacityEffect(widget)
    effect.setOpacity(0.0)
    widget.setGraphicsEffect(effect)
    anim = QPropertyAnimation(effect, b"opacity", widget)
    anim.setDuration(CARD_FADE_MS)
    anim.setStartValue(0.0)
    anim.setEndValue(1.0)
    anim.setEasingCurve(QEasingCurve.Type.OutCubic)
    # Drop the effect afterwards: a live opacity effect renders the card
    # through an offscreen buffer for as long as it exists.
    anim.finished.connect(lambda w=widget: w.setGraphicsEffect(None))
    QTimer.singleShot(max(0, int(delay_ms)), anim.start)


STAR_TIPS = {1: "Совсем не получилось", 2: "Слабо", 3: "Нормально", 4: "Хорошо",
             5: "Отлично"}


def _label(text: str, role: str | None = None, wrap: bool = False) -> QLabel:
    lab = QLabel(text)
    if role:
        lab.setProperty("role", role)
    lab.setWordWrap(wrap)
    lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return lab


def _panel() -> tuple[QFrame, QVBoxLayout]:
    f = QFrame()
    f.setObjectName("Panel")
    f.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    lay = QVBoxLayout(f)
    lay.setContentsMargins(20, 16, 20, 16)
    lay.setSpacing(8)
    return f, lay


def _clear(layout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        w = item.widget()
        if w is not None:
            w.deleteLater()
        elif item.layout() is not None:
            _clear(item.layout())


class ResultsPage(QWidget):
    again = Signal()           # sing the whole song again
    library = Signal()         # back to the library
    jump = Signal(float)       # sing again from this song time
    practice = Signal(int, str)  # loop one phrase: (phrase index, issue kind)
    rated = Signal(int)          # the singer's own 1..5 stars for this take
    details = Signal()         # the old per-note tables

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("SongScreen")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        back = QPushButton("←  Библиотека")
        back.setProperty("kind", "ghost")
        back.clicked.connect(self.library.emit)
        self.title = _label("", "h1")
        self.subtitle = _label("", "dim")
        tbox = QVBoxLayout()
        tbox.setSpacing(0)
        tbox.addWidget(self.title)
        tbox.addWidget(self.subtitle)
        more = QPushButton("Таблица нот")
        more.setProperty("kind", "ghost")
        more.setToolTip("Подробно: каждая фраза и каждая нота")
        more.clicked.connect(self.details.emit)
        again = QPushButton("↻  Спеть ещё раз")
        again.setProperty("kind", "primary")
        again.clicked.connect(self.again.emit)
        for b in (back, more, again):
            b.setCursor(Qt.CursorShape.PointingHandCursor)
        header = QHBoxLayout()
        header.setSpacing(12)
        header.addWidget(back)
        header.addLayout(tbox, 1)
        header.addWidget(more)
        header.addWidget(again)

        # --- hero: ring, grade, headline, best | four dimensions ---------------
        hero, hero_l = _panel()
        row = QHBoxLayout()
        row.setSpacing(24)
        self.ring = ScoreRing(diameter=150)
        row.addWidget(self.ring, 0, Qt.AlignmentFlag.AlignTop)
        mid = QVBoxLayout()
        mid.setSpacing(6)
        self.grade = _label("", "brand")
        self.headline = _label("", "dim", wrap=True)
        self.best = _label("", "score-pill")
        self.best.hide()
        self.warn = _label("", "warn-pill", wrap=True)
        self.warn.hide()
        mid.addWidget(self.grade)
        mid.addWidget(self.headline)
        pills = QHBoxLayout()
        pills.addWidget(self.best)
        pills.addWidget(self.warn)
        pills.addStretch(1)
        mid.addLayout(pills)
        # "How was it for you?" (2026-09-28): the singer's own stars, stored
        # with the take, to check the score against (tools/rating_report.py).
        rate = QHBoxLayout()
        rate.setSpacing(2)
        rate.addWidget(_label("А как тебе самому?", "dim"))
        rate.addSpacing(8)
        self._stars: list[QPushButton] = []
        for n in range(1, 6):
            b = QPushButton("☆")
            b.setProperty("kind", "ghost")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setToolTip(STAR_TIPS[n])
            b.clicked.connect(lambda _c=False, k=n: self._rate(k))
            self._stars.append(b)
            rate.addWidget(b)
        self.rate_note = _label("", "faint")
        rate.addSpacing(8)
        rate.addWidget(self.rate_note)
        rate.addStretch(1)
        mid.addLayout(rate)
        mid.addStretch(1)
        row.addLayout(mid, 3)
        dims = QGridLayout()
        dims.setHorizontalSpacing(12)
        dims.setVerticalSpacing(6)
        self._dim_bars: dict[str, tuple[QProgressBar, QLabel]] = {}
        for r, (key, caption) in enumerate(TILE_DEFS):
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setTextVisible(False)
            if key in ("stability", "duration"):
                bar.setObjectName("BlueBar")
            val = _label("–", "h2")
            val.setMinimumWidth(48)
            val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            dims.addWidget(_label(caption, "dim"), r, 0)
            dims.addWidget(bar, r, 1)
            dims.addWidget(val, r, 2)
            self._dim_bars[key] = (bar, val)
        dims.setColumnStretch(1, 1)
        row.addLayout(dims, 3)
        hero_l.addLayout(row)

        # --- the song as phrases ----------------------------------------------------
        strip_panel, strip_l = _panel()
        strip_l.addWidget(_label("По ходу песни", "h2"))
        self.strip = PhraseStrip()
        self.strip.jump.connect(self.jump.emit)
        strip_l.addWidget(self.strip)
        strip_l.addWidget(_label("Зелёный — чисто, бирюзовый — хорошо, янтарный — неточно, "
                                 "красный — мимо, тёмный — не пелось. Нажми на фразу, "
                                 "чтобы спеть с неё.",
                                 "faint", wrap=True))

        # --- progress over the song's takes (2026-09-27) ------------------------------
        prog_panel, prog_l = _panel()
        self.progress_title = _label("Прогресс по песне", "h2")
        self.progress = ProgressChart()
        self.progress_note = _label("", "faint", wrap=True)
        prog_l.addWidget(self.progress_title)
        prog_l.addWidget(self.progress)
        prog_l.addWidget(self.progress_note)
        self._progress_panel = prog_panel

        # --- words ----------------------------------------------------------------------
        good_panel, self._good = _panel()
        work_panel, self._work = _panel()
        cols = QHBoxLayout()
        cols.setSpacing(14)
        cols.addWidget(good_panel, 1)
        cols.addWidget(work_panel, 1)

        self._issues_box = QVBoxLayout()
        self._issues_box.setSpacing(10)

        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(28, 20, 28, 24)
        lay.setSpacing(14)
        lay.addLayout(header)
        lay.addWidget(hero)
        lay.addWidget(strip_panel)
        lay.addWidget(prog_panel)
        lay.addLayout(cols)
        lay.addLayout(self._issues_box)
        lay.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(body)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(scroll)

    # ---- content -------------------------------------------------------------------

    def _show_stars(self, stars: int | None) -> None:
        self.self_rating = stars
        for i, b in enumerate(self._stars, start=1):
            on = stars is not None and i <= stars
            b.setText("★" if on else "☆")
            b.setStyleSheet(f"font-size: 16pt; color: {theme.SUCCESS if on else theme.TEXT_DIM};")

    def _rate(self, stars: int) -> None:
        self._show_stars(stars)
        self.rate_note.setText("Спасибо — это поможет подстроить оценку.")
        self.rated.emit(int(stars))

    def show_take(self, *, title: str, subtitle: str, total: float | None,
                  dims: dict, critique: Critique, best: tuple[float | None, int] | None = None,
                  note: str | None = None, history: list[float] | None = None,
                  level_title: str = "", self_rating: int | None = None) -> None:
        self.title.setText(title)
        self._show_stars(self_rating)
        self.rate_note.setText("")
        self.subtitle.setText(subtitle)
        self.ring.set_value(None if total is None else round(total))
        self.grade.setText(critique.grade)
        self.headline.setText(critique.headline
                              + f"  Нот оценено: {critique.notes_scored}"
                              + (f", не прозвучало: {critique.notes_missed}."
                                 if critique.notes_missed else "."))
        best_score, takes = best if best else (None, 0)
        if best_score is not None and total is not None and takes > 1 and total >= best_score - 0.05:
            self.best.setText("★  Новый рекорд!")
            self.best.show()
        elif best_score is not None and takes > 1:
            self.best.setText(f"★  Лучший результат: {best_score:.0f} · попыток {takes}")
            self.best.show()
        else:
            self.best.hide()
        self.warn.setText(f"⚠  {note}" if note else "")
        self.warn.setVisible(bool(note))
        for key, (bar, val) in self._dim_bars.items():
            v = dims.get(key)
            bar.setValue(0 if v is None else int(round(v)))
            val.setText("–" if v is None else f"{v:.0f}%")
        self.strip.set_marks(critique.phrases)
        hist = list(history or [])
        self.progress_title.setText("Прогресс по песне" + (f" · {level_title}" if level_title else ""))
        self.progress.setVisible(len(hist) >= 2)
        if len(hist) >= 2:
            self.progress.set_scores(hist)
            delta = hist[-1] - hist[-2]
            self.progress_note.setText(
                f"Попыток: {len(hist)}.  По сравнению с прошлой: {delta:+.0f}.  "
                f"Лучшая: {max(hist):.0f}.")
        else:
            self.progress_note.setText("Это первая попытка на этом уровне — "
                                       "со следующей здесь появится график прогресса.")

        _clear(self._good)
        self._good.addWidget(_label("Что получилось", "h2"))
        for s in critique.strengths or ["Пока без явных сильных сторон — всё впереди."]:
            lab = _label(f"✓  {s}", None, wrap=True)
            lab.setStyleSheet(f"color: {theme.SUCCESS};" if critique.strengths else "")
            self._good.addWidget(lab)
        self._good.addStretch(1)
        _clear(self._work)
        self._work.addWidget(_label("Над чем поработать", "h2"))
        for t in critique.tips or ["Общих привычек, которые мешают, не видно."]:
            self._work.addWidget(_label(f"•  {t}", None, wrap=True))
        self._work.addStretch(1)

        _clear(self._issues_box)
        if critique.issues:
            self._issues_box.addWidget(_label("Места с ошибками", "h1"))
        for it in critique.issues:
            card = QFrame()
            card.setObjectName("Card")
            card.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
            cl = QHBoxLayout(card)
            cl.setContentsMargins(16, 12, 16, 12)
            cl.setSpacing(14)
            text = QVBoxLayout()
            text.setSpacing(3)
            head = _label(it.title, "h2")
            head.setStyleSheet(f"color: {KIND_COLOURS.get(it.kind, theme.TEXT)};")
            text.addWidget(head)
            text.addWidget(_label(it.detail, "dim", wrap=True))
            cl.addLayout(text, 1)
            if it.score is not None:
                cl.addWidget(_label(f"{it.score:.0f}", "metric"))
            b = QPushButton("▶  Перепеть")
            b.setToolTip("Спеть заново с этой фразы (за 3 секунды до неё)")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _c=False, ms=it.start_ms: self.jump.emit(ms))
            cl.addWidget(b)
            pb = QPushButton("🔁  Отработать")
            pb.setProperty("kind", "primary")
            pb.setToolTip("Петь только эту фразу по кругу, с оценкой каждой попытки"
                          " (попытки не сохраняются)")
            pb.setCursor(Qt.CursorShape.PointingHandCursor)
            pb.clicked.connect(lambda _c=False, i=it.phrase_index, k=it.kind:
                               self.practice.emit(int(i), str(k)))
            cl.addWidget(pb)
            self._issues_box.addWidget(card)
            fade_in(card, CARD_FADE_STEP_MS * (self._issues_box.count() - 1))
