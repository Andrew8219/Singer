"""Singer's main window: library, song screen and results pages, the 60 Hz tick.

Built from parts (2026-09-27): singer/ui/window/ holds the mixins — song
screen, devices, library, transport, live take, results — and the shared
helpers (window/support.py); the latency calibration wizard is
singer/ui/calibration_wizard.py.  This module keeps the constructor, the
menu and the tick, and re-exports the names older callers import from
here.
"""

from __future__ import annotations

import logging
import queue
import time
from collections import deque
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QStackedWidget,
    QWidget,
)

from singer.audio.player import AudioPlayer
from singer.chart.model import Chart
from singer.pitch.postprocess import StreamingOctaveCorrector
from singer.library import importer as song_importer
from singer.scoring import levels
from singer.scoring.critique import take_should_finish
from singer.ui.results_page import ResultsPage
from singer.ui.home import HomeScreen
from singer.take_coverage import TakeCoverage
from singer.ui.geometry import ViewConfig
from singer.ui.pianoroll import PianoRoll
from singer.ui.results import TILE_DEFS
from singer.ui import output_mode as om
from singer.ui.smoothing import LagMeter, LiveDrainPacer, MedianFilter5

from singer.ui.window.support import (
    REFRESH_HZ, _live_cursor_ms, _load_audio_params, _load_config_store, _load_display_fold,
    _load_display_offset, _load_live_gap_hops, _mmss, _project_root,
)
# Re-exported for older callers (tests, tools): these names lived here.
from singer.ui.window.support import (  # noqa: F401
    LIVE_SCORE_TAU_S, _ema_value, _load_output_latency, _smooth_live_numbers, _take_db_path,
)
from singer.ui.calibration_wizard import (  # noqa: F401  (re-exported)
    CalibrationWizard, _CalibrationWorker, has_calibration_for,
)
from singer.ui.window.song_screen import SongScreenMixin
from singer.ui.window.devices import DevicesMixin
from singer.ui.window.library import LibraryMixin
from singer.ui.window.transport import TransportMixin
from singer.ui.window.live_take import LiveTakeMixin
from singer.ui.window.results_flow import ResultsMixin
from singer.ui.window.practice import PracticeMixin

PROJECT_URL = "https://github.com/Andrew8219/Singer"

logger = logging.getLogger(__name__)


class MainWindow(SongScreenMixin, DevicesMixin, LibraryMixin, TransportMixin, LiveTakeMixin,
                 ResultsMixin, PracticeMixin, QMainWindow):
    """The window: pages (library, song, results) and the 60 Hz tick.

    Behaviour lives in the mixins of singer/ui/window/ — song screen,
    devices, library, transport, live take, results — so each part stays
    readable on its own.
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Singer")
        self.resize(1180, 720)

        _sr, _bs, _lat = _load_audio_params()
        self.player = AudioPlayer(blocksize=_bs, output_latency=_lat)
        # Headphones or speakers, and which output device (menu "Звук").
        # Remembered in ~/.singer/settings.json; None until the user says.
        self._settings_path = om.DEFAULT_SETTINGS_PATH
        self._settings = om.load_settings(self._settings_path)
        self._output_mode: str | None = om.output_mode(self._settings)
        self.player.preferred_output_name = self._settings.get("output_device") or None
        # Difficulty level (2026-09-27): Любитель / Хорошо пою / Профессионал,
        # remembered in settings.json; a new user starts at the config default.
        try:
            self._levels_cfg = _load_config_store().default
        except Exception:
            self._levels_cfg = {}
        self._level = levels.normalize(self._settings.get("level"), self._levels_cfg)
        self._take_level = self._level
        self._level_actions: dict = {}
        # Theme (2026-09-28): the library and dialogs follow the switch; the
        # song screen stays dark.  Remembered in settings.json.
        from singer.ui import theme as _theme
        _theme.set_dark(self._settings.get("theme", "dark") != "light")
        from PySide6.QtWidgets import QApplication
        if QApplication.instance() is not None:
            QApplication.instance().setStyleSheet(_theme.stylesheet())
        self.chart: Chart | None = None
        self._chart_path: Path | None = None
        self._seeking = False
        self._calibration_offered = False

        # Visual offset between the audible song position and what the roll
        # draws. PortAudio under-reports output latency on Windows (WASAPI
        # shared mode especially), which makes notes light up before the voice.
        # A positive value delays the picture. Measured by ear, then written
        # into config/default.yaml as ui.display_offset_ms.
        self.display_offset_ms = float(_load_display_offset())

        # Live F0 display: incremental median filter feeding the roll's
        # bounded ring (full history lives in LiveSession, not here).
        self._median_filter = MedianFilter5()
        # Display-only octave repair for brief tracker slips (a singer's
        # complaint: the ball jerks).  Built per take in _start_live;
        # None keeps the old direct path (tests, no-take frames).
        self._display_corrector: StreamingOctaveCorrector | None = None
        self._display_pending: deque = deque()
        # Seek-safe takes: which song time is already painted (same rule
        # as the engine's scoring, see singer.take_coverage).
        self._take_cov = TakeCoverage()
        self._live_k_phrase = 0
        # Live take (15.1.4): engine session + worker→GUI frame queue.
        # The engine calls the sink from the audio worker thread, so frames
        # land in _live_queue and _tick drains them into on_live_frame —
        # Qt widgets are only touched on the GUI thread.
        self._live_session = None
        self._live_queue: queue.Queue = queue.Queue()
        # Phrase practice (2026-09-28, singer/ui/window/practice.py).
        self._practice = None
        self._practice_phase = None
        self._practice_seq = 0
        self._practice_clock = None
        self._practice_window = (0.0, 0.0)
        # Task 21A: paced release of queued frames (see LiveDrainPacer) and
        # the voice->ball delay readout.  Rebuilt from config per take in
        # _start_live; these defaults only serve frames outside a take.
        self._drain_pacer = LiveDrainPacer(
            hop_ms=10.0, tick_ms=1000.0 / REFRESH_HZ, max_backlog_ms=150.0)
        self._lag_meter = LagMeter(120)
        # Song time of the newest frame shown (None until the first frame).
        self._live_newest_ms: float | None = None
        # Live flow diagnostics: frames seen by on_live_frame since take
        # start.  Logged once per second while a take runs (visible in
        # the debug-console build) to tell "no frames" apart from
        # "frames rejected / off-window / no segments".
        self._live_stats = {"frames": 0, "voiced": 0}
        self._live_log_next = 0.0
        # Live score display (18.3): EMA-smoothed total + four tiles.
        # The pipeline re-run (up to ~1 s on a long song) must never run
        # on the GUI thread — that froze the window every couple of
        # seconds.  One background job at a time; results come back
        # through the inbox and are applied on the next tick.  The take
        # sequence drops results from a previous take (restart mid-flight).
        self._live_clock = None
        self._live_last_closed = -1
        self._live_take_seq = 0
        self._live_score_busy = False
        self._live_score_inbox: queue.Queue = queue.Queue()
        self._live_score_shown: dict[str, float | None] = {
            "total": None, "pitch": None, "stability": None,
            "rhythm": None, "duration": None,
        }

        # Results screen
        self._results_screen = None
        self._showing_results = False
        self._last_take = None

        _fold, _fold_hyst = _load_display_fold()
        self.roll = PianoRoll(
            self, config=ViewConfig(window_ms=6000.0, cursor_fraction=0.45,
                                    min_semitone_span=18),
            live_gap_hops=_load_live_gap_hops(),
            display_octave_fold=_fold, fold_hysteresis_semitones=_fold_hyst,
        )
        self.roll.set_colour_bands(*levels.display_bands(self._levels_cfg, self._level))
        self.status = QLabel("Открой чарт: Файл → Открыть чарт (.txt)")
        self.status.setContentsMargins(8, 0, 8, 0)

        self.play_button = QPushButton("▶ Играть")
        self.play_button.clicked.connect(self._toggle_play)
        self.play_button.setEnabled(False)
        self.stop_button = QPushButton("■ Стоп")
        self.stop_button.clicked.connect(self._stop)
        self.stop_button.setEnabled(False)
        self.live_button = QPushButton("● Петь")
        self.live_button.setToolTip(
            "Начать живое исполнение: микрофон → линия на пианоролле, "
            "«Стоп + оценка» посчитает баллы и сохранит take."
        )
        self.live_button.clicked.connect(self._toggle_live)
        self.live_button.setEnabled(False)

        self.seek = QSlider(Qt.Orientation.Horizontal)
        self.seek.setRange(0, 1000)
        self.seek.sliderPressed.connect(lambda: setattr(self, "_seeking", True))
        self.seek.sliderReleased.connect(self._seek_released)

        self.time_label = QLabel("0:00 / 0:00")
        self.offset_label = QLabel("сдвиг +0 мс")
        self.offset_label.setToolTip(
            "[ и ] — сдвиг картинки на 10 мс, { и } — на 1 мс, \\ — сброс.\n"
            "Положительный сдвиг задерживает ноты относительно звука."
        )

        self.back_button = QPushButton("←  Библиотека")
        self.back_button.setToolTip("Вернуться к списку песен")
        self.back_button.clicked.connect(self.show_home)

        # The pre-redesign controls stay as (hidden) objects: the take /
        # transport code and the tests drive them; the song screen below
        # mirrors their state (stage 2, user's mockup).
        self.score_label = QLabel("– / 100")
        self._tile_labels: dict[str, QLabel] = {}
        legacy = QWidget(self)
        legacy_l = QHBoxLayout(legacy)
        for w in (self.back_button, self.play_button, self.stop_button, self.live_button,
                  self.seek, self.time_label, self.offset_label, self.score_label):
            legacy_l.addWidget(w)
        for _key, caption in TILE_DEFS:
            lab = QLabel(f"{caption}\n–")
            legacy_l.addWidget(lab)
            self._tile_labels[_key] = lab
        legacy.hide()
        self._legacy_controls = legacy

        central = self._build_song_screen()
        # Home (library) and the song screen share the window.
        self._rebuild_import_paths()   # library + UltraSinger folders (settings)
        self.home = HomeScreen(self._import_paths.songs_dir, db_path=_take_db_path())
        self.home.songs_dir_requested.connect(self._choose_songs_dir)
        self.home.ultrasinger_dir_requested.connect(self._choose_ultrasinger_dir)
        self._update_paths_info()
        self.home.song_chosen.connect(self._sing_chart)
        self.home.import_requested.connect(self.open_import)
        self.home.lyrics_requested.connect(self._open_lyrics)
        self.home.output_mode_changed.connect(self._set_output_mode)
        self.home.output_device_changed.connect(self._set_output_device)
        self.home.devices_requested.connect(self._refresh_home_devices)
        self.home.input_device_changed.connect(self._set_input_device)
        self.home.set_output_mode(self._output_mode)
        self.home.set_levels(
            [(lv, levels.title(lv, self._levels_cfg)) for lv in levels.LEVELS], self._level)
        self.home.level_changed.connect(self._set_level)
        self.home.theme_changed.connect(self._set_dark_theme)
        self.home.first_run_requested.connect(self._open_first_run)
        self.home.demo_requested.connect(self._add_demo_song)
        self.home.calibration_requested.connect(self._open_calibration_wizard)
        self.home.set_theme_switch(self._settings.get("theme", "dark") != "light")
        self._pages = QStackedWidget()
        self._pages.addWidget(self.home)
        self._pages.addWidget(central)
        # Stage 3: the results after a take (index 2).
        self.results_page = ResultsPage()
        self.results_page.again.connect(self._sing_again)
        self.results_page.library.connect(self.show_home)
        self.results_page.jump.connect(self._sing_from)
        self.results_page.practice.connect(self._start_practice)
        self.results_page.rated.connect(self._rate_last_take)
        self.results_page.details.connect(self._toggle_results)
        self._pages.addWidget(self.results_page)
        self.setCentralWidget(self._pages)
        self.home.refresh()

        self._build_menu()

        self._install_offset_shortcuts()

        self.timer = QTimer(self)
        self.timer.setInterval(int(1000 / REFRESH_HZ))
        self.timer.timeout.connect(self._tick)
        self.timer.start()

        # Offer calibration once the event loop is spinning and the window
        # is visible.  Done via a single-shot timer so the window paints
        # first; otherwise the modal dialog pops up before the main window
        # is visible and looks confusing.
        QTimer.singleShot(300, self._startup_dialogs)

    # ---- menu ----------------------------------------------------------

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("Файл")
        open_chart = QAction("Открыть чарт (.txt)…", self)
        open_chart.triggered.connect(self._open_chart)
        file_menu.addAction(open_chart)

        open_audio = QAction("Открыть аудио…", self)
        open_audio.triggered.connect(self._open_audio)
        file_menu.addAction(open_audio)

        file_menu.addSeparator()
        quit_action = QAction("Выход", self)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        sound_menu = self.menuBar().addMenu("Звук")
        group = QActionGroup(self)
        group.setExclusive(True)
        self._mode_actions: dict[str, QAction] = {}
        for mode, text in ((om.HEADPHONES, "Слушаю в наушниках"),
                           (om.SPEAKERS, "Слушаю через колонки")):
            act = QAction(text, self, checkable=True)
            act.setChecked(self._output_mode == mode)
            act.triggered.connect(lambda _c=False, m=mode: self._set_output_mode(m))
            group.addAction(act)
            sound_menu.addAction(act)
            self._mode_actions[mode] = act
        sound_menu.addSeparator()
        self._device_menu = sound_menu.addMenu("Устройство вывода")
        self._device_menu.aboutToShow.connect(self._fill_device_menu)

        file_menu.insertSeparator(open_chart)
        lib_action = QAction("Библиотека", self)
        lib_action.setShortcut(QKeySequence("Ctrl+L"))
        lib_action.triggered.connect(self.show_home)
        file_menu.insertAction(open_chart, lib_action)
        imp_action = QAction("Импорт песни…", self)
        imp_action.setShortcut(QKeySequence("Ctrl+I"))
        imp_action.triggered.connect(self.open_import)
        file_menu.insertAction(open_chart, imp_action)

        tools_menu = self.menuBar().addMenu("Инструменты")
        setup = QAction("Первая настройка…", self)
        setup.triggered.connect(self._open_first_run)
        tools_menu.addAction(setup)
        calib_action = QAction("Калибровка входной задержки…", self)
        calib_action.triggered.connect(self._open_calibration_wizard)
        tools_menu.addAction(calib_action)
        warm_action = QAction("Разминка: держи ноту…", self)
        warm_action.triggered.connect(self._open_warmup)
        tools_menu.addAction(warm_action)

        help_menu = self.menuBar().addMenu("Справка")
        demo_action = QAction("Добавить демо-песню", self)
        demo_action.triggered.connect(self._add_demo_song)
        help_menu.addAction(demo_action)
        data_action = QAction("Открыть папку с данными", self)
        data_action.triggered.connect(self._open_data_folder)
        help_menu.addAction(data_action)
        help_menu.addSeparator()
        about_action = QAction("О программе Singer", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _open_data_folder(self) -> None:
        """~/.singer: settings, takes, calibration, singer.log."""
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        from singer.paths import user_dir

        folder = user_dir()
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _show_about(self) -> None:
        from singer import __version__
        from singer.paths import log_path

        QMessageBox.about(
            self, "О программе Singer",
            f"<h3>Singer {__version__}</h3>"
            "<p>Караоке, которое оценивает каждую ноту: высоту, ритм, длительность "
            "и стабильность — и объясняет, где именно ошибка.</p>"
            "<p>Всё работает на этом компьютере: без сети, аккаунта и подписки.</p>"
            f"<p><a href='{PROJECT_URL}'>{PROJECT_URL}</a></p>"
            f"<p style='color:gray'>Журнал: {log_path()}</p>")

    def _set_dark_theme(self, dark: bool) -> None:
        """Home screen switch «Тёмная тема»."""
        from PySide6.QtWidgets import QApplication

        from singer.ui import theme as _theme

        _theme.set_dark(dark)
        self._settings["theme"] = "dark" if dark else "light"
        self._save_settings()
        QApplication.instance().setStyleSheet(_theme.stylesheet())
        self.home.retint()
        self.home.refresh()          # rows repaint their icons in the new colours
        self.home.update()

    def _startup_dialogs(self) -> None:
        """First start: the setup wizard, then the latency calibration offer."""
        import os

        if os.environ.get("QT_QPA_PLATFORM") != "offscreen" and \
                not self._settings.get("first_run_done"):
            self._open_first_run()
        self._offer_calibration_if_needed()

    def _open_warmup(self) -> None:
        """Hold-the-note warm-up (singer/ui/warmup_dialog.py, 2026-09-28)."""
        if self._live_session is not None or self._practice is not None:
            QMessageBox.information(self, "Разминка", "Сначала закончи пение.")
            return
        from singer.ui.warmup_dialog import WarmupDialog

        if self.player.is_playing:
            self.player.pause()
        green, yellow, _ball = self.roll._bands
        device, _name = self._selected_input()
        dlg = WarmupDialog(config=_load_config_store().default, input_device=device,
                           tolerance_cents=yellow, green_cents=green,
                           best_s=self._settings.get("warmup_best_s"),
                           output_name=self.player.preferred_output_name, parent=self)
        dlg.exec()
        if dlg.best_s and dlg.best_s != self._settings.get("warmup_best_s"):
            self._settings["warmup_best_s"] = round(float(dlg.best_s), 1)
            self._save_settings()

    def _open_first_run(self) -> None:
        """Level, headphones/speakers, microphone check (singer/ui/first_run.py)."""
        from singer.ui.first_run import FirstRunDialog

        dlg = FirstRunDialog(
            levels=[(lv, levels.title(lv, self._levels_cfg)) for lv in levels.LEVELS],
            level=self._level, output_mode=self._output_mode,
            inputs=[name for _i, name in self._input_devices()], input_device=self._settings.get("input_device"),
            library_empty=not self.home.entries(), config=self._levels_cfg or {},
            parent=self)
        accepted = dlg.exec() == QDialog.DialogCode.Accepted
        self._settings["first_run_done"] = True
        self._save_settings()
        if not accepted:
            return
        self._set_level(dlg.result_level)
        self._set_output_mode(dlg.result_output)
        self._set_input_device(dlg.result_input)
        if dlg.open_import:
            QTimer.singleShot(0, self.open_import)

    def closeEvent(self, event):  # noqa: N802 (Qt naming)
        """Stop the live-score worker process with the window."""
        self._shutdown_live_score_pool()
        super().closeEvent(event)

    def _tick(self) -> None:
        if self._practice is not None and self._practice_tick():
            return
        live_now_ms: float | None = None
        if self._live_session is not None:
            self._drain_live_queue()
            if self._live_clock is not None:
                try:
                    live_now_ms = float(self._live_clock())
                except Exception:
                    live_now_ms = None
            # Task 21A readout: how old the newest voice ON SCREEN is.  The
            # ball's own newest frame already includes the display filters
            # (median + octave-corrector backdating); fall back to the
            # newest frame drained if the roll has none yet.
            shown_ms = getattr(getattr(self.roll, "_ball", None), "last_seen_ms", None)
            if shown_ms is None:
                shown_ms = self._live_newest_ms
            if live_now_ms is not None and shown_ms is not None:
                self._lag_meter.add(live_now_ms - float(shown_ms))
            now = time.monotonic()
            if now >= self._live_log_next:
                self._live_log_next = now + 1.0
                logger.info(self._live_flow_line())
                self._update_live_score()
        self._update_rec_pill()
        self.roll.set_idle(not self.player.is_playing and self._live_session is None
                           and self._practice is None)
        pos = self.player.position_ms()
        if self._live_session is not None and self._practice is None and take_should_finish(
                pos if self.player.is_loaded else (live_now_ms or 0.0),
                self.player.duration_ms if self.player.is_loaded else 0.0,
                getattr(self, "_last_note_end_ms", None),
                time.monotonic() - getattr(self, "_live_started_mono", time.monotonic())):
            # The song is over: score it and show the results by itself.
            self._stop_live_and_score()
            return
        pos = _live_cursor_ms(
            pos, self.player.is_playing,
            self._live_session is not None, live_now_ms,
        )
        # Draw slightly behind the sound when the driver under-reports latency.
        self.roll.set_position(pos - self.display_offset_ms)
        total = self.player.duration_ms
        if total > 0 and not self._seeking:
            self.seek.setValue(int(pos / total * 1000))
        self._update_song_header(pos, total)
        self.time_label.setText(f"{_mmss(pos)} / {_mmss(total)}")
        # PortAudio only reports latency once the stream is running, so the
        # label must be refreshed here rather than at load time.
        self._update_offset_label()
        if not self.player.is_playing and self.play_button.text().startswith("❚"):
            self.play_button.setText("▶ Играть")
