"""«Проверка и правка чарта» — the song screen's chart tools (2026-09-27).

ChartToolsDialog lists the chart's lines with what the speech recognizer
heard during each one (singer.library.chart_check) and marks the lines
whose text differs from the recording.  From a line: listen to it, or
open LineEditDialog to fix words, move the line earlier / later, or move
it an octave (singer.library.chart_edit; both song variants are edited,
the first save keeps "<name>.edit.bak").

Note: rebuilding the chart from the lyrics (tools/lyrics_chart.py)
replaces manual edits — fix the lyrics file for text errors, use the
editor for timing and notes.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton,
    QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from singer.chart.ultrastar import UltraStarParser
from singer.library import chart_check as cc
from singer.library import chart_edit as ce
from singer.ui import theme
from singer.ui.geometry import midi_name

VERDICT_TEXT = {cc.OK: "совпадает", cc.DIFFERS: "текст другой", cc.UNHEARD: "не распознано"}
VERDICT_COLOUR = {cc.OK: theme.SUCCESS, cc.DIFFERS: theme.WARN, cc.UNHEARD: theme.TEXT_DIM}


def mmss(ms: float) -> str:
    s = max(0, int(ms // 1000))
    return f"{s // 60}:{s % 60:02d}"


def dialog_rows(checks: list[cc.LineCheck], only_problems: bool) -> list[cc.LineCheck]:
    """Lines to list: all, or those whose text differs (worst first in time)."""
    return [c for c in checks if not only_problems or c.verdict == cc.DIFFERS]


class LineEditDialog(QDialog):
    """Edit one chart line: words, octave, timing."""

    saved = Signal()

    def __init__(self, chart_path: Path, phrase: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Правка строки")
        self.setMinimumSize(620, 380)
        self.cf = ce.ChartFile(chart_path)
        self.phrase = int(phrase)
        self._shift_beats = 0

        self.info = QLabel()
        self.info.setProperty("role", "dim")
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Начало", "Длит.", "Нота", "Слог"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)

        def btn(text, fn, tip=""):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            return b

        tools = QHBoxLayout()
        tools.addWidget(btn("← 100 мс", lambda: self._shift(-100.0), "Вся строка раньше"))
        tools.addWidget(btn("← 20 мс", lambda: self._shift(-20.0)))
        tools.addWidget(btn("20 мс →", lambda: self._shift(20.0)))
        tools.addWidget(btn("100 мс →", lambda: self._shift(100.0), "Вся строка позже"))
        tools.addStretch(1)
        tools.addWidget(btn("Октава ↓", lambda: self._octave(-12)))
        tools.addWidget(btn("Октава ↑", lambda: self._octave(12)))

        save = QPushButton("Сохранить")
        save.setProperty("kind", "primary")
        save.clicked.connect(self._save)
        cancel = QPushButton("Отмена")
        cancel.clicked.connect(self.reject)
        foot = QHBoxLayout()
        note = QLabel("Слова лучше исправить в файле текста и пересобрать чарт; "
                      "здесь — время и ноты.")
        note.setProperty("role", "faint")
        note.setWordWrap(True)
        foot.addWidget(note, 1)
        foot.addWidget(cancel)
        foot.addWidget(save)

        lay = QVBoxLayout(self)
        lay.addWidget(self.info)
        lay.addWidget(self.table, 1)
        lay.addLayout(tools)
        lay.addLayout(foot)
        self._fill()

    def _fill(self) -> None:
        notes = self.cf.phrases[self.phrase]
        self.table.setRowCount(len(notes))
        for r, n in enumerate(notes):
            a, b = self.cf.note_ms(n)
            for c, text in ((0, f"{a / 1000:.2f} с"), (1, f"{b - a:.0f} мс")):
                it = QTableWidgetItem(text)
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(r, c, it)
            spin = QSpinBox()
            spin.setRange(-48, 48)
            spin.setValue(n.pitch)
            spin.setSuffix(f"  ({midi_name(n.pitch + 60)})")
            spin.valueChanged.connect(
                lambda v, s=spin: s.setSuffix(f"  ({midi_name(v + 60)})"))
            self.table.setCellWidget(r, 2, spin)
            self.table.setItem(r, 3, QTableWidgetItem(n.text))
        shift = f"  •  сдвиг {self._shift_beats * self.cf.beat_ms:+.0f} мс" if self._shift_beats else ""
        self.info.setText(f"Строка {self.phrase + 1} из {len(self.cf.phrases)}{shift}")

    def _collect(self) -> None:
        for r in range(self.table.rowCount()):
            spin = self.table.cellWidget(r, 2)
            item = self.table.item(r, 3)
            n = self.cf.phrases[self.phrase][r]
            if spin is not None and spin.value() != n.pitch:
                self.cf.set_pitch(self.phrase, r, spin.value())
            if item is not None and item.text() != n.text:
                self.cf.set_text(self.phrase, r, item.text())

    def _shift(self, ms: float) -> None:
        self._collect()
        self._shift_beats += self.cf.shift_line(self.phrase, ms)
        self._fill()

    def _octave(self, semis: int) -> None:
        self._collect()
        self.cf.transpose_line(self.phrase, semis)
        self._fill()

    def _save(self) -> None:
        self._collect()
        try:
            ce.save_with_variant(self.cf)
        except OSError as exc:
            QMessageBox.critical(self, "Не удалось сохранить", str(exc))
            return
        self.saved.emit()
        self.accept()


class ChartToolsDialog(QDialog):
    listen = Signal(float)      # song ms to play from
    changed = Signal()          # the chart file was edited: reload it

    def __init__(self, chart_path: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Проверка и правка чарта")
        self.setMinimumSize(900, 560)
        self.chart_path = Path(chart_path)
        self.checks: list[cc.LineCheck] = []

        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.only = QCheckBox("Только строки, где текст другой")
        self.only.toggled.connect(self._render)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Время", "Строка в чарте", "Что слышно в записи", "Статус"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setWordWrap(True)
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.setColumnWidth(0, 60)
        self.table.setColumnWidth(1, 330)
        self.table.setColumnWidth(2, 330)
        self.table.cellDoubleClicked.connect(lambda r, _c: self._listen_row(r))

        listen = QPushButton("▶  Послушать строку")
        listen.clicked.connect(lambda: self._listen_row(self.table.currentRow()))
        edit = QPushButton("✎  Править строку…")
        edit.clicked.connect(self._edit_row)
        close = QPushButton("Закрыть")
        close.clicked.connect(self.accept)
        foot = QHBoxLayout()
        foot.addWidget(self.only)
        foot.addStretch(1)
        foot.addWidget(listen)
        foot.addWidget(edit)
        foot.addWidget(close)

        lay = QVBoxLayout(self)
        lay.addWidget(self.summary)
        lay.addWidget(self.table, 1)
        lay.addLayout(foot)
        self.reload()

    def reload(self) -> None:
        chart = UltraStarParser.parse(self.chart_path)
        asr = cc.asr_chart_for(self.chart_path)
        if asr is None:
            self.checks = [cc.LineCheck(i, p.start_ms, p.end_ms,
                                        " ".join("".join(n.text for n in p.notes).replace("~", "").split()),
                                        "", 1.0, cc.UNHEARD)
                           for i, p in enumerate(chart.phrases) if p.notes]
            self.summary.setText(
                "Распознанного текста для сравнения нет (чарт не пересобирался из текста песни). "
                "Можно слушать и править строки.")
        else:
            self.checks = cc.check_lines(chart, cc.heard_words(asr))
            bad = sum(c.verdict == cc.DIFFERS for c in self.checks)
            self.summary.setText(
                f"Строк: {len(self.checks)}.  Текст расходится с записью: {bad}. "
                "Если строка «текст другой» — проверь файл текста песни (другая версия, "
                "лишняя или пропущенная строка). «Не распознано» само по себе не ошибка: "
                "распознаватель часто пропускает тихие места.")
            self.only.setChecked(bad > 0)
        self._render()

    def _rows(self) -> list[cc.LineCheck]:
        return dialog_rows(self.checks, self.only.isChecked())

    def _render(self) -> None:
        rows = self._rows()
        self.table.setRowCount(len(rows))
        for r, c in enumerate(rows):
            for col, text in enumerate((mmss(c.start_ms), c.text, c.heard or "—",
                                        VERDICT_TEXT[c.verdict])):
                it = QTableWidgetItem(text)
                if col == 3:
                    it.setForeground(QColor(VERDICT_COLOUR[c.verdict]))
                self.table.setItem(r, col, it)
        self.table.resizeRowsToContents()

    def _listen_row(self, row: int) -> None:
        rows = self._rows()
        if 0 <= row < len(rows):
            self.listen.emit(rows[row].start_ms)

    def _edit_row(self) -> None:
        rows = self._rows()
        row = self.table.currentRow()
        if not 0 <= row < len(rows):
            QMessageBox.information(self, "Правка", "Выбери строку в таблице.")
            return
        dlg = LineEditDialog(self.chart_path, rows[row].phrase_index, self)
        dlg.saved.connect(self._after_edit)
        dlg.exec()

    def _after_edit(self) -> None:
        self.changed.emit()
        self.reload()
