"""Song screen: header, panel, gear menu, per-tick mirrors, offset keys.

Part of MainWindow (split out of main_window.py, 2026-09-27): a mixin,
no state of its own; every attribute lives on the window.
"""

from __future__ import annotations

import logging

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QActionGroup, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QProgressBar,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from singer.scoring import levels
from singer.ui.geometry import midi_name
from singer.ui.song_widgets import ScoreRing, SeekBar, cents_text
from singer.ui import output_mode as om

from singer.ui.window.support import _mmss

logger = logging.getLogger("singer.ui.main_window")


class SongScreenMixin:

    # ---- display offset calibration ------------------------------------

    # ---- song screen (stage 2) -------------------------------------------

    def _build_song_screen(self) -> QWidget:
        """Header · piano roll · bottom panel, as in the user's mockup."""
        page = QWidget()
        page.setObjectName("SongScreen")

        # header -------------------------------------------------------------
        back = QPushButton("←")
        back.setObjectName("RoundButton")
        back.setFixedSize(44, 44)
        back.setToolTip("К библиотеке")
        back.clicked.connect(self.show_home)
        self.song_title = QLabel("Песня не выбрана")
        self.song_title.setProperty("role", "h2")
        self.song_sub = QLabel("")
        self.song_sub.setProperty("role", "dim")
        title_box = QVBoxLayout()
        title_box.setSpacing(0)
        title_box.addWidget(self.song_title)
        title_box.addWidget(self.song_sub)
        self.seek_bar = SeekBar()
        self.seek_bar.seek_requested.connect(
            lambda f: self._seek_to_ms(f * self.player.duration_ms)
            if self.player.is_loaded else None)
        self.song_time = QLabel("00:00 / 00:00")
        self.song_time.setProperty("role", "dim")
        self.song_time.setProperty("mono", True)
        # Recording indicator (user, 2026-09-28: "is my take being saved?").
        self.rec_pill = QLabel("")
        self.rec_pill.setProperty("role", "rec-pill")
        self.rec_pill.hide()
        self.score_pill = QLabel("★  – / 100")
        self.score_pill.setProperty("role", "score-pill")
        self.mode_button = QPushButton()
        self.mode_button.setObjectName("PillButton")
        self.mode_button.setToolTip("Как ты слушаешь музыку — от этого зависит честность оценки")
        self.mode_button.clicked.connect(self._toggle_output_mode)
        gear = QToolButton()
        gear.setObjectName("RoundButton")
        gear.setText("⚙")
        gear.setFixedSize(44, 44)
        gear.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        gear.setMenu(self._build_gear_menu(gear))
        header = QHBoxLayout()
        header.setContentsMargins(20, 14, 20, 8)
        header.setSpacing(14)
        header.addWidget(back)
        header.addLayout(title_box)
        header.addSpacing(18)
        header.addWidget(self.seek_bar, 1)
        header.addWidget(self.song_time)
        header.addSpacing(10)
        header.addWidget(self.rec_pill)
        header.addWidget(self.score_pill)
        header.addWidget(self.mode_button)
        header.addWidget(gear)

        # bottom panel ---------------------------------------------------------
        panel = QFrame()
        panel.setObjectName("Panel")
        row = QHBoxLayout(panel)
        row.setContentsMargins(20, 14, 20, 14)
        row.setSpacing(22)
        self.score_ring = ScoreRing(diameter=92)
        row.addWidget(self.score_ring)

        def block(caption: str):
            box = QVBoxLayout()
            box.setSpacing(2)
            cap = QLabel(caption)
            cap.setProperty("role", "dim")
            val = QLabel("–")
            val.setProperty("role", "metric")
            box.addWidget(cap)
            box.addWidget(val)
            return box, val

        def sep():
            line = QFrame()
            line.setObjectName("VSep")
            line.setFixedWidth(1)
            return line

        row.addWidget(sep())
        note_box, self.note_value = block("♪  Текущая нота")
        self.note_detail = QLabel("")
        self.note_detail.setProperty("role", "dim")
        self.note_detail.setProperty("mono", True)
        note_box.addWidget(self.note_detail)
        row.addLayout(note_box, 2)
        row.addWidget(sep())
        hit_box, self.hit_value = block("◎  Попадание в ноту")
        self.hit_bar = QProgressBar()
        self.hit_bar.setRange(0, 1000)
        hit_box.addWidget(self.hit_bar)
        row.addLayout(hit_box, 3)
        row.addWidget(sep())
        stab_box, self.stab_value = block("∿  Стабильность")
        self.stab_bar = QProgressBar()
        self.stab_bar.setObjectName("BlueBar")
        self.stab_bar.setRange(0, 1000)
        stab_box.addWidget(self.stab_bar)
        row.addLayout(stab_box, 3)
        row.addWidget(sep())
        self.big_button = QPushButton("▶")
        self.big_button.setObjectName("BigRound")
        self.big_button.setFixedSize(68, 68)
        self.big_button.setToolTip("Петь: музыка + микрофон")
        self.big_button.clicked.connect(self._big_button_clicked)
        row.addWidget(self.big_button)
        self.finish_button = QPushButton("■")
        self.finish_button.setObjectName("RoundButton")
        self.finish_button.setFixedSize(44, 44)
        self.finish_button.setToolTip("Закончить и посчитать оценку")
        self.finish_button.clicked.connect(self._finish_take)
        self.finish_button.setEnabled(False)
        row.addWidget(self.finish_button)
        self.mic_button = QToolButton()
        self.mic_button.setObjectName("MicButton")
        self.mic_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.mic_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        mic_menu = QMenu(self.mic_button)
        mic_menu.aboutToShow.connect(lambda m=mic_menu: self._fill_input_menu(m))
        self.mic_button.setMenu(mic_menu)
        row.addWidget(self.mic_button)

        # warnings + status ----------------------------------------------------
        self.speaker_pill = QLabel("")
        self.speaker_pill.setProperty("role", "warn-pill")
        self.speaker_pill.hide()
        self.status.setProperty("role", "faint")
        foot = QHBoxLayout()
        foot.setContentsMargins(20, 0, 20, 10)
        foot.addWidget(self.speaker_pill)
        foot.addSpacing(12)
        foot.addWidget(self.status, 1)

        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.addLayout(header)
        prac_wrap = QHBoxLayout()
        prac_wrap.setContentsMargins(20, 0, 20, 0)
        prac_wrap.addWidget(self._build_practice_bar())
        lay.addLayout(prac_wrap)
        lay.addWidget(self.roll, 1)
        pan_wrap = QHBoxLayout()
        pan_wrap.setContentsMargins(20, 0, 20, 0)
        pan_wrap.addWidget(panel)
        lay.addLayout(pan_wrap)
        lay.addLayout(foot)
        self._panel_tick = 0
        self._update_mode_widgets()
        self._update_mic_button()
        return page

    def _build_gear_menu(self, parent) -> QMenu:
        m = QMenu(parent)
        a = m.addAction("Слушать без пения")
        a.triggered.connect(self._toggle_play)
        a = m.addAction("Стоп")
        a.triggered.connect(self._stop)
        m.addSeparator()
        a = m.addAction("Итоги последнего исполнения")
        a.triggered.connect(self._toggle_results)
        a = m.addAction("Проверка и правка чарта…")
        a.triggered.connect(self._open_chart_tools)
        a = m.addAction("Калибровка задержки микрофона…")
        a.triggered.connect(self._open_calibration_wizard)
        a = m.addAction("Разминка: держи ноту…")
        a.triggered.connect(self._open_warmup)
        m.addSeparator()
        lm = m.addMenu("Уровень оценки")
        group = QActionGroup(lm)
        group.setExclusive(True)
        for lv in levels.LEVELS:
            act = QAction(levels.title(lv, self._levels_cfg), lm, checkable=True)
            act.setChecked(lv == self._level)
            act.triggered.connect(lambda _c=False, lv=lv: self._set_level(lv))
            group.addAction(act)
            lm.addAction(act)
            self._level_actions[lv] = act
        m.addSeparator()
        info = m.addAction("Сдвиг картинки: клавиши [ и ]")
        info.setEnabled(False)
        return m

    def _update_mode_widgets(self) -> None:
        """Header subtitle, mode pill and the speakers warning."""
        if getattr(self, "mode_button", None) is None:
            return
        mode = self._output_mode
        self.mode_button.setText("🎧  Наушники" if mode == om.HEADPHONES
                                 else "🔊  Колонки" if mode == om.SPEAKERS
                                 else "🎧 / 🔊  Вывод?")
        kind = self._track_kind()
        kind_text = {om.MINUS: "Минус", om.PLUS: "Плюс"}.get(kind, "")
        mode_text = {om.HEADPHONES: "Наушники", om.SPEAKERS: "Колонки"}.get(mode or "", "")
        level_text = levels.title(getattr(self, "_level", None),
                                  getattr(self, "_levels_cfg", None))
        self.song_sub.setText("  •  ".join(t for t in (kind_text, mode_text, level_text) if t))
        if mode == om.SPEAKERS:
            self.speaker_pill.setText("⚠  Колонки завышают оценку" if kind == om.PLUS
                                      else "⚠  Колонки: оценка приблизительная")
            self.speaker_pill.show()
        else:
            self.speaker_pill.hide()

    # ---- per-tick mirrors --------------------------------------------------

    def _update_song_header(self, pos_ms: float, total_ms: float) -> None:
        bar = getattr(self, "seek_bar", None)
        if bar is None:
            return
        if total_ms > 0 and not bar.dragging:
            bar.set_value(pos_ms / total_ms)
        self.song_time.setText(f"{_mmss(pos_ms)} / {_mmss(total_ms)}")
        live = self._live_session is not None
        playing = self.player.is_playing
        self.big_button.setText("❚❚" if live and playing else "▶")
        self.big_button.setToolTip(
            "Пауза" if live and playing else "Продолжить" if live else "Петь: музыка + микрофон")
        self.big_button.setEnabled(self.chart is not None)
        self.finish_button.setEnabled(live)
        self._panel_tick = (self._panel_tick + 1) % 6
        if self._panel_tick == 0:      # ~10 Hz is plenty for text
            self._update_note_readout()

    def _update_note_readout(self) -> None:
        sung, target, err = self.roll.readout()
        if sung is None:
            self.note_value.setText("–")
        else:
            self.note_value.setText(midi_name(int(round(sung))))
        parts = []
        if target is not None:
            parts.append(f"Цель: {midi_name(target)}")
        if sung is not None and err is not None:
            parts.append(cents_text(err))
        self.note_detail.setText("  •  ".join(parts))

    def _install_offset_shortcuts(self) -> None:
        """Nudge the picture against the sound, by ear.

        '[' and ']' move by 10 ms, '{' and '}' by 1 ms. If the same value
        locks the picture on every song, it is output latency; if each song
        needs a different value, the charts themselves are timed differently.
        """
        for keys, delta in (("[", -10.0), ("]", +10.0), ("{", -1.0), ("}", +1.0)):
            shortcut = QShortcut(QKeySequence(keys), self)
            shortcut.activated.connect(lambda d=delta: self._nudge_offset(d))
        reset = QShortcut(QKeySequence("\\"), self)
        reset.activated.connect(lambda: self._nudge_offset(-self.display_offset_ms))
        # Toggle results screen
        results_shortcut = QShortcut(QKeySequence("R"), self)
        results_shortcut.activated.connect(self._toggle_results)

    def _nudge_offset(self, delta_ms: float) -> None:
        self.display_offset_ms = round(self.display_offset_ms + delta_ms, 1)
        logger.info("display_offset_ms = %+.1f", self.display_offset_ms)
        self._update_offset_label()

    def _update_offset_label(self) -> None:
        latency = self.player.output_latency_ms
        self.offset_label.setText(
            f"сдвиг {self.display_offset_ms:+.0f} мс   (задержка вывода {latency:.0f} мс)"
        )
