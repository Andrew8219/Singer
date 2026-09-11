"""Main window for the chart visualiser (task 3) + input-latency calibration
wizard (task 6.2).

Purpose of this screen is twofold:
  1. Let a human confirm that the parsed chart lines up with the recording, by
     sight and by ear (task 3).
  2. Offer an input-latency calibration wizard when the current device has no
     stored loopback measurement (Req 5.5).
"""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
    QProgressBar, QPushButton, QSlider, QTextEdit, QVBoxLayout, QWidget,
)

from singer.audio.calibration import (
    CalibrationResult,
    LatencyCalibrator,
    read_latency_from_yaml,
)
from singer.audio.player import AudioLoadError, AudioPlayer
from singer.chart.model import Chart
from singer.chart.ultrastar import UltraStarParser
from singer.config.store import ConfigStore
from singer.engine import PerformanceEngine
from singer.pitch.base import PitchFrame
from singer.pitch.postprocess import StreamingOctaveCorrector
from singer.ui.pianoroll import PianoRoll
from singer.ui.results import (
    ResultsScreenWidget,
    TILE_DEFS,
    format_score,
)
from singer.ui.smoothing import MedianFilter5

logger = logging.getLogger(__name__)

REFRESH_HZ = 60

#: EMA time constant for the live number, in seconds.
#: (TILE_DEFS lives in singer.ui.results, shared by live tiles and the
#: results screen; imported at the top so existing references keep working.)
LIVE_SCORE_TAU_S = 0.5


def _ema_value(
    old: float | None, new: float | None, alpha: float
) -> float | None:
    """One exponential-smoothing step that survives missing values."""
    if new is None:
        return old
    if old is None:
        return new
    return old + alpha * (new - old)


def _live_cursor_ms(
    player_pos_ms: float,
    player_playing: bool,
    live_active: bool,
    live_now_ms: float | None,
) -> float:
    """Song time the cursor (and the roll window) follows.

    With a backing track playing, that is the player position.  Singing
    a cappella the player never advances, so the cursor follows the take
    clock instead — otherwise the window freezes near zero while the
    frames sail past it (``in_window=0`` with a healthy ``arrived``).
    """
    if live_active and not player_playing and live_now_ms is not None:
        return live_now_ms
    return player_pos_ms


def _smooth_live_numbers(
    shown: dict[str, float | None], perf_score, alpha: float
) -> dict[str, float | None]:
    """Fold a fresh live score into the displayed numbers (Qt-free).

    ``perf_score`` is a ``PerformanceScore``; only its ``score`` and
    ``dimension_means`` fields are read.
    """
    out = dict(shown)
    out["total"] = _ema_value(shown.get("total"), perf_score.score, alpha)
    dims = perf_score.dimension_means or {}
    for key, _caption in TILE_DEFS:
        out[key] = _ema_value(shown.get(key), dims.get(key), alpha)
    return out


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_config_store() -> ConfigStore:
    root = _project_root()
    return ConfigStore(root / "config" / "default.yaml", root / "config" / "devices.yaml")


# ---------------------------------------------------------------------------
# Calibration worker thread (keeps the UI responsive)
# ---------------------------------------------------------------------------


class _CalibrationWorker(QThread):
    """Run LatencyCalibrator.measure() in a background thread.

    Emits ``progress(int)`` (per cent) whenever a click's worth of time has
    elapsed, ``finished_result(CalibrationResult)`` on success, and
    ``failed(str)`` if the measurement itself threw.
    """

    progress = Signal(int)
    finished_result = Signal(object)
    failed = Signal(str)

    def __init__(self, calibrator: LatencyCalibrator):
        super().__init__()
        self._calibrator = calibrator

    def run(self) -> None:  # pragma: no cover - hardware-dependent
        try:
            # Rough progress updates: one tick per click plus a small
            # head/tail.  We don't want to introspect the calibrator's
            # internals so we sleep through the expected duration in small
            # increments while the real measurement runs in parallel via
            # sounddevice on the native thread.
            c = self._calibrator
            total_expected_s = (
                c.lead_in_s
                + c.click_spacing_s * c.n_clicks
                + c.tail_s
                + 1.0
            )
            tick_s = max(0.05, total_expected_s / 100.0)

            import threading
            import time

            result_holder: list[CalibrationResult | None] = [None]
            error_holder: list[str] = [""]

            def _do_measure():
                try:
                    result_holder[0] = self._calibrator.measure(persist=True)
                except Exception as exc:  # noqa: BLE001
                    error_holder[0] = f"{type(exc).__name__}: {exc}"

            meas_thread = threading.Thread(target=_do_measure, daemon=True)
            meas_thread.start()

            elapsed = 0.0
            while meas_thread.is_alive() and elapsed < total_expected_s * 3.0:
                time.sleep(tick_s)
                elapsed += tick_s
                pct = min(99, int(100.0 * elapsed / total_expected_s))
                self.progress.emit(pct)

            meas_thread.join(timeout=max(5.0, total_expected_s))

            if error_holder[0]:
                self.failed.emit(error_holder[0])
                return
            if result_holder[0] is None:
                self.failed.emit("calibration thread exited without producing a result")
                return
            self.progress.emit(100)
            self.finished_result.emit(result_holder[0])
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Calibration wizard dialog
# ---------------------------------------------------------------------------


class CalibrationWizard(QDialog):
    """Modal wizard for task 6.2: loopback latency calibration.

    UI contract (Req 5.5 / 6.2):
      * Prominent instructions: put the mic near the speakers or use a
        loopback cable.
      * Explicit warning that the leakage detector is BYPASSED for the
        duration of the procedure (Req 6.1 d).
      * Progress bar + live log.
      * Final result panel with p50 / p99 / std + "saved / not saved"
        status.
      * "Retry" and "Close" buttons.
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        sample_rate: int,
        blocksize: int,
        device_id: int | str = 0,
        device_name: str = "Default",
        leakage_detector: Any = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Калибровка входной задержки")
        self.resize(560, 520)

        self._sr = int(sample_rate)
        self._blocksize = int(blocksize)
        self._device_id = device_id
        self._device_name = str(device_name)
        self._leakage_detector = leakage_detector

        self._worker: _CalibrationWorker | None = None
        self._last_result: CalibrationResult | None = None

        self._build_ui()

    # ---- UI construction ------------------------------------------------

    def _build_ui(self) -> None:
        title = QLabel(
            "Калибровка задержки ввода\n"
            "Измеряется круговая задержка: вывод колонок + воздух + вход микрофона.\n"
            "Значение сохраняется в config/devices.yaml отдельно для каждой "
            "пары (устройство, частота, размер блока)."
        )
        title.setWordWrap(True)
        title.setStyleSheet("font-weight: bold; font-size: 13pt;")

        instr = QLabel(
            "<b>Инструкция:</b> поднесите микрофон близко к колонке или "
            "используйте петлевой кабель (loopback).\n"
            "Во время процедуры будет воспроизведено 20 коротких щелчков."
        )
        instr.setWordWrap(True)

        warn = QLabel(
            "⚠️  <b>Внимание:</b> на время калибровки детектор просачивания "
            "<b>отключён</b>. Микрофон <i>должен</i> слышать колонки — это "
            "не ошибка, это суть измерения."
        )
        warn.setWordWrap(True)
        warn.setStyleSheet(
            "background: #fff3cd; color: #856404; padding: 8px; border-radius: 4px;"
        )

        self.progress = QProgressBar(self)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)

        self.log = QTextEdit(self)
        self.log.setReadOnly(True)
        self.log.setPlaceholderText(
            "Журнал калибровки появится здесь после нажатия «Начать»."
        )

        self.result_label = QLabel("")
        self.result_label.setWordWrap(True)
        self.result_label.hide()

        self.start_button = QPushButton("▶ Начать калибровку")
        self.start_button.clicked.connect(self._on_start)

        self.retry_button = QPushButton("🔁 Повторить")
        self.retry_button.clicked.connect(self._on_start)
        self.retry_button.setEnabled(False)

        self.close_button = QPushButton("Закрыть")
        self.close_button.clicked.connect(self.accept)

        btn_row = QHBoxLayout()
        btn_row.addWidget(self.start_button)
        btn_row.addWidget(self.retry_button)
        btn_row.addStretch(1)
        btn_row.addWidget(self.close_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
        layout.addWidget(title)
        layout.addWidget(instr)
        layout.addWidget(warn)
        layout.addWidget(self.progress)
        layout.addWidget(self.log, 1)
        layout.addWidget(self.result_label)
        layout.addLayout(btn_row)

    # ---- behaviour ------------------------------------------------------

    def _log(self, line: str) -> None:
        self.log.append(line)

    def _make_calibrator(self) -> LatencyCalibrator:
        store = _load_config_store()
        cfg = store.get("calibration") or {}

        yaml_path = _project_root() / "config" / "devices.yaml"
        return LatencyCalibrator(
            sample_rate=self._sr,
            blocksize=self._blocksize,
            device_id=self._device_id,
            device_name=self._device_name,
            n_clicks=int(cfg.get("n_clicks", 20)),
            click_duration_ms=float(cfg.get("click_duration_ms", 20.0)),
            click_hz=float(cfg.get("click_hz", 1000.0)),
            click_level_dbfs=float(cfg.get("click_level_dbfs", -6.0)),
            click_spacing_s=float(cfg.get("click_spacing_s", 1.0)),
            lead_in_s=float(cfg.get("lead_in_s", 0.5)),
            tail_s=float(cfg.get("tail_s", 0.5)),
            spread_threshold_ms=float(cfg.get("spread_threshold_ms", 10.0)),
            devices_yaml_path=yaml_path,
            leakage_detector=self._leakage_detector,
        )

    @Slot()
    def _on_start(self) -> None:
        if self._worker is not None:
            return
        self.progress.setValue(0)
        self.result_label.hide()
        self.start_button.setEnabled(False)
        self.retry_button.setEnabled(False)
        self.log.clear()
        self._log(
            f"Устройство: {self._device_name} (id={self._device_id})\n"
            f"Частота: {self._sr} Гц  •  blocksize: {self._blocksize}\n"
            f"Детектор просачивания: {'обход (выкл.)' if self._leakage_detector is not None else 'отсутствует'}\n"
            "---"
        )

        calibrator = self._make_calibrator()
        # Snapshot the key for the final log line.
        self._log(f"Ключ сохранения: {calibrator.storage_key()}")

        self._worker = _CalibrationWorker(calibrator)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_result.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    @Slot(int)
    def _on_progress(self, pct: int) -> None:
        self.progress.setValue(max(self.progress.value(), pct))

    @Slot(object)
    def _on_finished(self, result: CalibrationResult) -> None:
        self._worker = None
        self._last_result = result
        self.progress.setValue(100)
        self.start_button.setEnabled(False)
        self.retry_button.setEnabled(True)

        self._log(
            f"---\n"
            f"Измерений: {len(result.measurements)}\n"
            f"p50  = {result.p50_ms:.2f} мс\n"
            f"p99  = {result.p99_ms:.2f} мс\n"
            f"σ    = {result.std_ms:.2f} мс\n"
            f"Медиана (input_latency_ms) = {result.input_latency_ms:.2f} мс\n"
        )

        if result.saved:
            self._log("✅ Сохранено в config/devices.yaml.")
            status = (
                "✅ Калибровка <b>сохранена</b>.\n"
                f"Круговая задержка (используется как input_latency_ms): "
                f"<b>{result.input_latency_ms:.1f} мс</b>."
            )
            color = "#155724"
            bg = "#d4edda"
        else:
            self._log(
                f"❌ Не сохранено: разброс превышает порог.\n"
                f"  Предупреждение: {result.warning}"
            )
            status = (
                "❌ Калибровка <b>НЕ сохранена</b> — слишком большой разброс.\n"
                f"{result.warning or ''}\n"
                "Нажмите «Повторить», поднеся микрофон ближе к колонке."
            )
            color = "#721c24"
            bg = "#f8d7da"

        if result.leakage_bypassed:
            self._log("ℹ️  Детектор просачивания был отключён на время процедуры и восстановлен.")

        self.result_label.setText(status)
        self.result_label.setStyleSheet(
            f"background: {bg}; color: {color}; padding: 10px; border-radius: 4px;"
        )
        self.result_label.show()

    @Slot(str)
    def _on_failed(self, msg: str) -> None:
        self._worker = None
        self.progress.setValue(0)
        self.start_button.setEnabled(True)
        self.retry_button.setEnabled(False)
        self._log(f"❌ Ошибка: {msg}")
        self.result_label.setText(
            f"❌ Калибровка завершилась ошибкой:\n{msg}"
        )
        self.result_label.setStyleSheet(
            "background: #f8d7da; color: #721c24; padding: 10px; border-radius: 4px;"
        )
        self.result_label.show()


# ---------------------------------------------------------------------------
# Helpers: prompt for calibration when device uncalibrated (Req 5.5)
# ---------------------------------------------------------------------------


def has_calibration_for(
    device_id: int | str,
    device_name: str,
    sample_rate: int,
    blocksize: int,
) -> bool:
    """True iff a loopback value is already stored for the (device, sr, bs) key."""
    yaml_path = _project_root() / "config" / "devices.yaml"
    return (
        read_latency_from_yaml(yaml_path, device_id, device_name, sample_rate, blocksize)
        is not None
    )


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Singer — просмотр чарта")
        self.resize(1100, 560)

        _sr, _bs, _lat = _load_audio_params()
        self.player = AudioPlayer(blocksize=_bs, output_latency=_lat)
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
        self._live_k_phrase = 0
        # Live take (15.1.4): engine session + worker→GUI frame queue.
        # The engine calls the sink from the audio worker thread, so frames
        # land in _live_queue and _tick drains them into on_live_frame —
        # Qt widgets are only touched on the GUI thread.
        self._live_session = None
        self._live_queue: queue.Queue = queue.Queue()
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

        self.roll = PianoRoll(self, live_gap_hops=_load_live_gap_hops())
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

        controls = QHBoxLayout()
        controls.addWidget(self.play_button)
        controls.addWidget(self.stop_button)
        controls.addWidget(self.live_button)
        controls.addWidget(self.seek, 1)
        controls.addWidget(self.time_label)
        controls.addWidget(self.offset_label)

        self.score_label = QLabel("– / 100")
        self.score_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.score_label.setStyleSheet("font-size: 22pt; font-weight: bold;")
        score_row = QHBoxLayout()
        score_row.addStretch(1)
        score_row.addWidget(self.score_label)
        score_row.addStretch(1)

        self._tile_labels: dict[str, QLabel] = {}
        tiles_row = QHBoxLayout()
        for _key, caption in TILE_DEFS:
            lab = QLabel(f"{caption}\n–")
            lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
            tiles_row.addWidget(lab, 1)
            self._tile_labels[_key] = lab

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 8)
        layout.addLayout(score_row)
        layout.addWidget(self.roll, 1)
        layout.addLayout(controls)
        layout.addLayout(tiles_row)
        layout.addWidget(self.status)

        central = QWidget()
        central.setLayout(layout)
        self.setCentralWidget(central)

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
        QTimer.singleShot(300, self._offer_calibration_if_needed)

    # ---- display offset calibration ------------------------------------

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

        tools_menu = self.menuBar().addMenu("Инструменты")
        calib_action = QAction("Калибровка входной задержки…", self)
        calib_action.triggered.connect(self._open_calibration_wizard)
        tools_menu.addAction(calib_action)

    # ---- calibration wizard --------------------------------------------

    def _current_audio_params(self) -> tuple[int, int, int | str, str]:
        """(sr, blocksize, device_id, device_name) for the default / player
        device.

        We fall back to the config values when sounddevice is not reachable
        or has no open stream (the current window is just the chart viewer
        in task 3).  This keeps the menu action usable even before the
        microphone or player stream exists.
        """
        store = _load_config_store()
        audio_cfg = store.get("audio") or {}
        sr = int(audio_cfg.get("sample_rate", 48000))
        bs = int(audio_cfg.get("blocksize", 256))
        # Prefer the player stream's actual device/sample_rate if one is open
        # (it represents the configured output side).  Otherwise we fall back
        # to the sounddevice default input device queried lazily.
        device_id: int | str = 0
        device_name = "Default"
        try:
            import sounddevice as sd  # lazy -- not needed for UI unit tests

            if self.player is not None and getattr(self.player, "samplerate", 0) > 0:
                sr = int(self.player.samplerate)
            try:
                def_dev = sd.default.device
                if isinstance(def_dev, (tuple, list)) and len(def_dev) >= 1:
                    device_id = def_dev[0] if def_dev[0] != -1 else 0
                query = sd.query_devices(device_id)
                device_name = str(getattr(query, "name", str(device_id)))
            except Exception:
                pass
        except Exception:
            pass
        return sr, bs, device_id, device_name

    def _offer_calibration_if_needed(self) -> None:
        """Req 5.5: prompt on first run / when device is uncalibrated."""
        if self._calibration_offered:
            return
        self._calibration_offered = True
        try:
            sr, bs, dev_id, dev_name = self._current_audio_params()
        except Exception:
            return
        if has_calibration_for(dev_id, dev_name, sr, bs):
            return
        reply = QMessageBox.question(
            self,
            "Калибровка задержки",
            "Для текущего устройства нет сохранённой калибровки задержки ввода.\n"
            "Без неё синхронизация картинки и звука может быть неточной.\n\n"
            "Запустить калибровку сейчас?\n"
            "(Понадобится, чтобы микрофон слышал колонки — либо петлевой кабель.)",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._open_calibration_wizard()

    def _open_calibration_wizard(self) -> None:
        try:
            sr, bs, dev_id, dev_name = self._current_audio_params()
        except Exception as exc:
            QMessageBox.warning(self, "Калибровка недоступна", f"{exc}")
            return
        wizard = CalibrationWizard(
            self,
            sample_rate=sr,
            blocksize=bs,
            device_id=dev_id,
            device_name=dev_name,
        )
        wizard.exec()

    # ---- loading -------------------------------------------------------

    def _open_chart(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Открыть чарт", "", "UltraStar (*.txt)")
        if not path:
            return
        self.load_chart(Path(path))

    def load_chart(self, path: Path) -> None:
        try:
            self.chart = UltraStarParser.parse(path)
        except Exception as exc:
            QMessageBox.critical(self, "Не удалось разобрать чарт", f"{path.name}\n\n{exc}")
            return
        self._chart_path = path
        self.roll.set_chart(self.chart)
        self.live_button.setEnabled(True)
        self.setWindowTitle(f"Singer — {self.chart.artist} — {self.chart.title}")

        # The chart names its own audio file; look for it next to the .txt.
        audio = path.parent / self.chart.audio_file if self.chart.audio_file else None
        if audio and audio.exists():
            self.load_audio(audio)
        else:
            self.status.setText(
                f"Чарт загружен: {len(self.roll.geometry_model.notes)} нот. "
                f"Аудио «{self.chart.audio_file}» не найдено рядом — открой его вручную."
            )

    def _open_audio(self) -> None:
        start_dir = str(self._chart_path.parent) if self._chart_path else ""
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть аудио", start_dir, "Аудио (*.mp3 *.ogg *.wav *.flac *.m4a)")
        if path:
            self.load_audio(Path(path))

    def load_audio(self, path: Path) -> None:
        try:
            self.player.load(path)
        except AudioLoadError as exc:
            QMessageBox.critical(self, "Не удалось открыть аудио", str(exc))
            return
        self.play_button.setEnabled(True)
        self.stop_button.setEnabled(True)
        notes = len(self.roll.geometry_model.notes) if self.roll.geometry_model else 0
        self.status.setText(
            f"{path.name} · {self.player.samplerate} Гц · {notes} нот · "
            f"GAP {self.chart.gap_ms:.0f} мс · BPM {self.chart.bpm:g}"
        )
        self._update_offset_label()

    # ---- transport -----------------------------------------------------

    def _toggle_play(self) -> None:
        if self.player.is_playing:
            self.player.pause()
            self.play_button.setText("▶ Играть")
        else:
            try:
                self.player.play()
            except AudioLoadError as exc:
                QMessageBox.critical(self, "Ошибка воспроизведения", str(exc))
                return
            self.play_button.setText("❚❚ Пауза")

    def _stop(self) -> None:
        self.player.stop()
        self.play_button.setText("▶ Играть")

    def _seek_released(self) -> None:
        self._seeking = False
        if self.player.is_loaded:
            self.player.seek(self.seek.value() / 1000.0 * self.player.duration_ms)

    # ---- live take (15.1.4) --------------------------------------------

    def _toggle_live(self) -> None:
        if self._live_session is not None:
            self._stop_live_and_score()
        else:
            self._start_live()

    def _start_live(self) -> None:
        """Начать живое исполнение: плеер + микрофон + движок."""
        if self.chart is None:
            return
        store = _load_config_store()
        engine = PerformanceEngine(store)
        try:
            sr, bs, dev_id, dev_name = self._current_audio_params()
        except Exception as exc:
            QMessageBox.warning(self, "Live недоступен", f"{exc}")
            return
        try:
            yaml_path = _project_root() / "config" / "devices.yaml"
            latency = read_latency_from_yaml(yaml_path, dev_id, dev_name, sr, bs)
        except Exception:
            latency = None
        if self.player.is_loaded:
            get_position_ms = self.player.position_ms
        else:
            # Без минусовки часы тикают от старта take.
            wall_t0 = time.monotonic()
            get_position_ms = lambda: (time.monotonic() - wall_t0) * 1000.0  # noqa: E731
        # Свежий take: чистим линию прошлого исполнения.
        self._live_k_phrase = 0
        self._median_filter.reset()
        self._display_corrector = StreamingOctaveCorrector(store.default)
        self._display_corrector.reset()
        self._display_pending.clear()
        self._live_stats = {"frames": 0, "voiced": 0}
        self._live_log_next = time.monotonic()
        self._live_clock = get_position_ms
        self._live_last_closed = -1
        self._live_take_seq += 1
        self._live_score_busy = False
        while not self._live_score_inbox.empty():
            try:
                self._live_score_inbox.get_nowait()
            except queue.Empty:
                break
        self._live_score_shown = {
            "total": None, "pitch": None, "stability": None,
            "rhythm": None, "duration": None,
        }
        self._reset_live_panels()
        self.roll.set_live_data([], 0)
        while not self._live_queue.empty():
            try:
                self._live_queue.get_nowait()
            except queue.Empty:
                break
        if self.player.is_loaded and not self.player.is_playing:
            try:
                self.player.play()
            except AudioLoadError as exc:
                QMessageBox.critical(self, "Ошибка воспроизведения", str(exc))
                return
        try:
            self._live_session = engine.start_live(
                self.chart,
                on_frame=lambda t, f, v, k: self._live_queue.put((t, f, v, k)),
                get_position_ms=get_position_ms,
                input_latency_ms=float(latency) if latency is not None else 0.0,
            )
        except Exception as exc:
            self.player.stop()
            QMessageBox.critical(
                self, "Микрофон недоступен",
                f"Не удалось открыть устройство ввода:\n{exc}",
            )
            return
        self.live_button.setText("■ Стоп + оценка")
        self.status.setText("Пою… live идёт. «Стоп + оценка» — посчитать баллы.")

    def _stop_live_and_score(self) -> None:
        """Остановить take, посчитать и показать оценку."""
        session, self._live_session = self._live_session, None
        self.live_button.setText("● Петь")
        try:
            self.player.stop()
        except Exception:
            pass
        if session is None:
            return
        try:
            result = session.stop()
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка скоринга", f"{exc}")
            self.status.setText("Ошибка live-скоринга")
            return
        stats = session.stats
        xruns = stats.xrun_count if stats is not None and hasattr(stats, "xrun_count") else 0
        total = result.score.score if result.score else None
        scored = result.score.n_notes_scored if result.score else 0
        self._last_take = result
        self.status.setText(
            f"Итог {format_score(total)} · нот оценено: {scored} · xrun: {xruns}"
        )
        QMessageBox.information(
            self, "Оценка исполнения",
            f"Итог: {format_score(total)}\n"
            f"Нот оценено: {scored}\n"
            f"xrun за take: {xruns}\n"
            f"Take #{result.db_id} сохранён.",
        )

    def _drain_live_queue(self) -> None:
        """Перенести кадры из worker-потока в GUI-поток (вызывается из _tick)."""
        for _ in range(600):
            try:
                t, f, v, k = self._live_queue.get_nowait()
            except queue.Empty:
                break
            self.on_live_frame(float(t), float(f), bool(v), int(k))

    # ---- live audio ----------------------------------------------------

    def on_live_frame(self, song_time_ms: float, f0_hz: float,
                      voiced: bool, k_phrase: int = 0) -> None:
        """Receive a live pitch frame from the microphone.

        Applies display-only median filtering and sends to the
        piano roll.  Does NOT pass data to the scorer.

        Parameters
        ----------
        song_time_ms : float
            Song time of the frame, already compensated for
            input latency by InputStream.
        f0_hz : float
            Estimated fundamental frequency (0.0 if unvoiced).
        voiced : bool
            Whether the frame is voiced.
        k_phrase : int
            Octave correction for the current phrase.
        """
        # O(1) per frame: one median step over the last 5 raw values
        # (identical output to smooth_f0 over the whole history, which
        # loops the same add() in order), one ring append, no repaint —
        # repaints are driven by the 60 Hz timer via set_position.
        self._live_k_phrase = k_phrase
        stats = getattr(self, "_live_stats", None)
        if stats is not None:
            stats["frames"] += 1
            if voiced:
                stats["voiced"] += 1
        sung = bool(voiced) and f0_hz > 0
        raw = float(f0_hz) if sung else 0.0
        smoothed = self._median_filter.add(raw)
        shown = float(smoothed) if smoothed is not None else raw
        corrector = getattr(self, "_display_corrector", None)
        if corrector is None:
            self.roll.append_live_frame(
                float(song_time_ms), shown if sung else 0.0, sung)
        else:
            self._append_corrected(float(song_time_ms), shown, sung)
        self.roll.set_live_k(k_phrase)

    def _append_corrected(
        self, song_time_ms: float, f0_hz: float, sung: bool
    ) -> None:
        """Display-only octave repair for brief tracker slips.

        The streaming corrector holds each frame back until two frames
        of context exist, so verdicts arrive ~20 ms late; they are
        matched back to their own timestamps from a pending queue.
        Voicing rides along untouched (the corrector never judges it).
        Scoring never sees any of this — it re-derives everything from
        the raw trace at stop().
        """
        # Confidence/RMS are dummies: the corrector reads voiced, f0 and
        # timestamps only (see StreamingOctaveCorrector._decide).
        probe = PitchFrame(song_time_ms, f0_hz, 1.0, -20.0, sung)
        self._display_pending.append((song_time_ms, sung))
        for fixed in self._display_corrector.push(probe):
            past_ms, was_sung = self._display_pending.popleft()
            self.roll.append_live_frame(
                past_ms, float(fixed) if was_sung else 0.0, was_sung)

    def _toggle_results(self) -> None:
        """Show the results screen for the last take (18.4)."""
        if self._last_take is None:
            QMessageBox.information(
                self, "Результаты", "Сыграйте take кнопкой «● Петь» — "
                "итог появится здесь.")
            return
        self._showing_results = not self._showing_results
        if self._showing_results:
            self._results_screen = ResultsScreenWidget(
                self._last_take.score, self._last_take.note_rows, self)
            self._results_screen.show()
        elif self._results_screen is not None:
            self._results_screen.hide()

    # ---- frame ---------------------------------------------------------

    def _live_flow_line(self) -> str:
        """One-line live pipeline counters for the per-second log.

        arrived — frames that reached on_live_frame since take start;
        voiced — of them with voiced=True (post display gate); in_window —
        frames inside the piano-roll visible window at the current cursor;
        segments — voiced runs handed to paint; ball — sung-midi range and
        voiced count since the previous line plus the current fall fraction
        (a narrow range with high voiced means the tracker is stuck, not
        the paint).  Each zero/non-zero pattern points at a different
        break, so all are logged, not just a total.
        """
        stats = getattr(self, "_live_stats", None) or {}
        arrived = stats.get("frames", 0)
        voiced = stats.get("voiced", 0)
        try:
            (wt, _wf, _wv), ranges = self.roll._segments_for_live_f0()
            in_window, segments = len(wt), len(ranges)
        except Exception:
            in_window, segments = -1, -1
        try:
            lo, hi, n = self.roll._ball.pop_span()
            drop = self.roll._ball.drop_fraction()
            ball = f"{lo:.1f}..{hi:.1f}x{n}" if lo is not None else "--"
            ball += f" drop={drop:.2f}"
        except Exception:
            ball = "?"
        return (
            f"live flow: arrived={arrived} voiced={voiced} "
            f"in_window={in_window} segments={segments} ball={ball}"
        )

    def _reset_live_panels(self) -> None:
        """Panels back to dashes at take start."""
        self.score_label.setText("– / 100")
        for (key, caption) in TILE_DEFS:
            self._tile_labels[key].setText(f"{caption}\n–")

    def _update_live_score(self) -> None:
        """Fold finished background scores into the panels; start new work.

        The number comes from ``LiveSession.live_score`` — the final
        pipeline over closed notes, smoothed here with a ~0.5 s EMA so
        it does not jump.  Nothing is scored twice and nothing is
        approximated: unfinished notes simply wait for their close.
        The full re-run fires only when a new note closed (same rule as
        scoring) — between closes the closed set is identical, so
        re-running would burn O(frames) for the same numbers.  The
        computation itself runs on a worker thread: on a long song it
        takes up to ~1 s, and running it here froze the window.
        """
        # Finished jobs first, newest last; a result from a previous take
        # (restart while it was in flight) is dropped, not painted.
        while True:
            try:
                perf, closed, seq = self._live_score_inbox.get_nowait()
            except queue.Empty:
                break
            if seq == self._live_take_seq:
                self._apply_live_score(perf, closed)
        session = self._live_session
        if session is None or self._live_clock is None:
            return
        if self._live_score_busy:
            return
        try:
            now_song_ms = float(self._live_clock())
        except Exception:
            return
        closed = session.closed_count(now_song_ms)
        if closed == self._live_last_closed:
            return
        self._live_score_busy = True
        threading.Thread(
            target=self._score_live_in_background,
            args=(session, now_song_ms, closed, self._live_take_seq),
            daemon=True,
        ).start()

    def _score_live_in_background(
        self, session, now_song_ms: float, closed: int, seq: int
    ) -> None:
        """Run one live-score pipeline off the GUI thread (18.3)."""
        try:
            perf = session.live_score(now_song_ms)
        except Exception:
            logger.exception("live score background computation failed")
            perf = None
        self._live_score_inbox.put((perf, closed, seq))
        self._live_score_busy = False

    def _apply_live_score(self, perf, closed: int) -> None:
        """Paint one finished background result (None = failed, retry)."""
        if perf is None:
            return
        self._live_last_closed = closed
        alpha = 1.0 - math.exp(-1.0 / LIVE_SCORE_TAU_S)
        self._live_score_shown = _smooth_live_numbers(
            self._live_score_shown, perf, alpha
        )
        shown = self._live_score_shown
        self.score_label.setText(f"{format_score(shown['total'])} / 100")
        for key, caption in TILE_DEFS:
            self._tile_labels[key].setText(f"{caption}\n{format_score(shown[key])}")

    def _tick(self) -> None:
        live_now_ms: float | None = None
        if self._live_session is not None:
            self._drain_live_queue()
            if self._live_clock is not None:
                try:
                    live_now_ms = float(self._live_clock())
                except Exception:
                    live_now_ms = None
            now = time.monotonic()
            if now >= self._live_log_next:
                self._live_log_next = now + 1.0
                logger.info(self._live_flow_line())
                self._update_live_score()
        pos = self.player.position_ms()
        pos = _live_cursor_ms(
            pos, self.player.is_playing,
            self._live_session is not None, live_now_ms,
        )
        # Draw slightly behind the sound when the driver under-reports latency.
        self.roll.set_position(pos - self.display_offset_ms)
        total = self.player.duration_ms
        if total > 0 and not self._seeking:
            self.seek.setValue(int(pos / total * 1000))
        self.time_label.setText(f"{_mmss(pos)} / {_mmss(total)}")
        # PortAudio only reports latency once the stream is running, so the
        # label must be refreshed here rather than at load time.
        self._update_offset_label()
        if not self.player.is_playing and self.play_button.text().startswith("❚"):
            self.play_button.setText("▶ Играть")


def _mmss(ms: float) -> str:
    seconds = int(ms // 1000)
    return f"{seconds // 60}:{seconds % 60:02d}"


def _load_audio_params() -> tuple[int, int, str | float]:
    """(sample_rate, blocksize, output_latency) from config."""
    try:
        import yaml
        path = Path(__file__).resolve().parents[2] / "config" / "default.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        audio = data.get("audio") or {}
        sr = int(audio.get("sample_rate", 48000))
        bs = int(audio.get("blocksize", 256))
        lat = audio.get("output_latency", "low")
        return sr, bs, lat
    except Exception:
        return 48000, 256, "low"


def _load_output_latency() -> str | float:
    return _load_audio_params()[2]


def _load_display_offset() -> float:
    """Read ui.display_offset_ms from config, tolerating its absence."""
    try:
        import yaml
        path = Path(__file__).resolve().parents[2] / "config" / "default.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return float((data.get("ui") or {}).get("display_offset_ms", 0.0))
    except Exception:
        return 0.0


def _load_live_gap_hops() -> int:
    """Read ui.live_gap_hops from config, tolerating its absence.

    Frames, not ms: the piano roll multiplies by the backend hop,
    so the pause rule survives a backend change (yin 10 ms vs
    swiftf0_onnx 16 ms).
    """
    try:
        import yaml
        path = Path(__file__).resolve().parents[2] / "config" / "default.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return int((data.get("ui") or {}).get("live_gap_hops", 3))
    except Exception:
        return 3
