"""Input-latency calibration wizard (task 6.2); split out of main_window.py."""

from __future__ import annotations

import logging
from typing import Any

from PySide6.QtCore import QThread, Signal, Slot
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from singer.audio.calibration import (
    CalibrationResult,
    LatencyCalibrator,
    read_latency_from_yaml,
)

from singer.ui.window.support import _load_config_store, _project_root

logger = logging.getLogger("singer.ui.main_window")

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
