"""First start: level, headphones or speakers, microphone check (2026-09-27).

Shown once (settings "first_run_done"), and again from the menu
"Справка -> Первая настройка…".  Three short steps and a finish page;
every step can be skipped, nothing is required.  The microphone check
listens to the chosen input and shows its level and the note it hears —
the same YIN the app scores with — so "the app does not hear me" is
settled before the first song.
"""

from __future__ import annotations

import logging
import math
from collections import deque

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QButtonGroup, QComboBox, QDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton,
    QStackedWidget, QVBoxLayout, QWidget,
)

from singer.ui import output_mode as om
from singer.ui.geometry import midi_name

logger = logging.getLogger(__name__)

LEVEL_TEXT = {
    "amateur": "Прощает промахи до полутора полутонов и неточное время. "
               "Для тех, кто поёт для себя.",
    "good": "Промах больше полутона уже не засчитывается. Для тех, кто уверенно "
            "держит мелодию.",
    "pro": "Строгая оценка: четверть тона — уже ошибка. Как было в Singer до уровней.",
}


# ---- Qt-free helpers (tested) ---------------------------------------------------

def level_percent(samples: np.ndarray) -> tuple[float, float]:
    """(0..100 meter, dBFS) of a block; -60 dBFS and below is 0."""
    x = np.asarray(samples, dtype=np.float64)
    if x.size == 0:
        return 0.0, -120.0
    ms = float(np.mean(x * x))
    db = 10.0 * math.log10(ms) if ms > 0 else -120.0
    return max(0.0, min(100.0, (db + 60.0) / 60.0 * 100.0)), db


def to_16k(samples: np.ndarray, rate: int) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float32)
    if int(rate) == 16000 or x.size == 0:
        return x
    n = int(x.size * 16000 / float(rate))
    return np.interp(np.arange(n) * (rate / 16000.0), np.arange(x.size), x).astype(np.float32)


def heard_note(samples_16k: np.ndarray, backend) -> str | None:
    """The note (e.g. "A3") in the last voiced frames, or None."""
    x = np.asarray(samples_16k, dtype=np.float32)
    if x.size < getattr(backend, "frame_length", 1024):
        return None
    frames = backend.process_block(x, 0.0)
    f0 = [f.f0_hz for f in frames[-6:] if f.f0_hz > 0 and f.confidence >= 0.5]
    if len(f0) < 3:
        return None
    midi = 69.0 + 12.0 * math.log2(float(np.median(f0)) / 440.0)
    return midi_name(int(round(midi)))


# ---- the dialog ---------------------------------------------------------------------

class FirstRunDialog(QDialog):
    def __init__(self, *, levels: list[tuple[str, str]], level: str, output_mode: str | None,
                 inputs: list[str], input_device: str | None, library_empty: bool,
                 config: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Добро пожаловать в Singer")
        self.setMinimumSize(640, 460)
        self.result_level = level
        self.result_output = output_mode or om.HEADPHONES
        self.result_input = input_device
        self.open_import = False
        self._config = config
        self._stream = None
        self._samples: deque = deque(maxlen=48000)
        self._rate = 48000
        self._backend = None

        self.pages = QStackedWidget()
        self.pages.addWidget(self._level_page(levels, level))
        self.pages.addWidget(self._output_page())
        self.pages.addWidget(self._mic_page(inputs, input_device))
        self.pages.addWidget(self._done_page(library_empty))

        self.back = QPushButton("Назад")
        self.back.clicked.connect(lambda: self._go(-1))
        self.skip = QPushButton("Пропустить настройку")
        self.skip.setProperty("kind", "ghost")
        self.skip.clicked.connect(self.reject)
        self.next = QPushButton("Дальше")
        self.next.setProperty("kind", "primary")
        self.next.clicked.connect(lambda: self._go(+1))
        self.step = QLabel()
        self.step.setProperty("role", "faint")
        foot = QHBoxLayout()
        foot.addWidget(self.skip)
        foot.addStretch(1)
        foot.addWidget(self.step)
        foot.addWidget(self.back)
        foot.addWidget(self.next)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 18)
        lay.addWidget(self.pages, 1)
        lay.addLayout(foot)
        self._timer = QTimer(self)
        self._timer.setInterval(80)
        self._timer.timeout.connect(self._meter_tick)
        self._go(0)

    # ---- pages -------------------------------------------------------------

    @staticmethod
    def _page(title: str, sub: str) -> tuple[QWidget, QVBoxLayout]:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(10)
        t = QLabel(title)
        t.setProperty("role", "h1")
        s = QLabel(sub)
        s.setProperty("role", "dim")
        s.setWordWrap(True)
        lay.addWidget(t)
        lay.addWidget(s)
        return w, lay

    def _choice(self, lay, group: QButtonGroup, title: str, text: str, key: str, on: bool):
        b = QPushButton(f"{title}\n{text}")
        b.setProperty("kind", "segment")
        b.setCheckable(True)
        b.setChecked(on)
        b.setMinimumHeight(64)
        b.setProperty("key", key)
        group.addButton(b)
        lay.addWidget(b)
        return b

    def _level_page(self, levels: list[tuple[str, str]], level: str) -> QWidget:
        w, lay = self._page("Как строго оценивать?",
                            "Уровень можно поменять в любой момент — на главном экране или в "
                            "меню ⚙ на экране песни. Рекорды у каждого уровня свои.")
        self.level_group = QButtonGroup(w)
        for key, title in levels:
            self._choice(lay, self.level_group, title, LEVEL_TEXT.get(key, ""), key, key == level)
        lay.addStretch(1)
        return w

    def _output_page(self) -> QWidget:
        w, lay = self._page("Чем слушаешь музыку?",
                            "В наушниках оценка самая честная. С колонками Singer вычитает "
                            "музыку из микрофона, но немного точности всё равно теряется.")
        self.out_group = QButtonGroup(w)
        self._choice(lay, self.out_group, "🎧  Наушники", "Музыка не попадает в микрофон.",
                     om.HEADPHONES, self.result_output == om.HEADPHONES)
        self._choice(lay, self.out_group, "🔊  Колонки", "Сделай музыку потише, микрофон — ближе ко рту.",
                     om.SPEAKERS, self.result_output == om.SPEAKERS)
        lay.addStretch(1)
        return w

    def _mic_page(self, inputs: list[str], current: str | None) -> QWidget:
        w, lay = self._page("Проверим микрофон",
                            "Выбери микрофон и спой или скажи «а-а-а». Полоска должна доходить "
                            "хотя бы до середины, а ниже — появиться нота.")
        self.mic_combo = QComboBox()
        self.mic_combo.addItem("🎤  Микрофон по умолчанию", None)
        for n in inputs:
            self.mic_combo.addItem(f"🎤  {n}", n)
        self.mic_combo.setCurrentIndex(max(0, self.mic_combo.findData(current)) if current else 0)
        self.mic_combo.currentIndexChanged.connect(lambda _i: self._restart_mic())
        self.meter = QProgressBar()
        self.meter.setRange(0, 100)
        self.meter.setTextVisible(False)
        self.mic_state = QLabel("")
        self.mic_state.setProperty("role", "dim")
        self.note = QLabel("–")
        self.note.setProperty("role", "metric")
        self.note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.mic_combo)
        lay.addSpacing(8)
        lay.addWidget(self.meter)
        lay.addWidget(self.mic_state)
        lay.addWidget(self.note)
        lay.addStretch(1)
        return w

    def _done_page(self, library_empty: bool) -> QWidget:
        w, lay = self._page("Готово!",
                            "Выбирай песню в библиотеке и жми «▶ Минус». После песни Singer сам "
                            "покажет итоги и места, где стоит поработать.")
        self.import_btn = None
        if library_empty:
            self.import_btn = QPushButton("＋  Импортировать первую песню")
            self.import_btn.setProperty("kind", "primary")
            self.import_btn.setCheckable(True)
            lay.addWidget(QLabel("Библиотека пока пустая — начни с импорта mp3 с голосом исполнителя."))
            lay.addWidget(self.import_btn, 0, Qt.AlignmentFlag.AlignLeft)
        lay.addStretch(1)
        return w

    # ---- navigation ------------------------------------------------------------

    def _go(self, delta: int) -> None:
        i = self.pages.currentIndex() + delta
        if i >= self.pages.count():
            self._finish()
            return
        i = max(0, i)
        self.pages.setCurrentIndex(i)
        self.back.setEnabled(i > 0)
        last = i == self.pages.count() - 1
        self.next.setText("Начать петь" if last else "Дальше")
        self.step.setText(f"шаг {i + 1} из {self.pages.count()}")
        if i == 2:
            self._restart_mic()
        else:
            self._stop_mic()

    def _finish(self) -> None:
        b = self.level_group.checkedButton()
        if b is not None:
            self.result_level = b.property("key")
        b = self.out_group.checkedButton()
        if b is not None:
            self.result_output = b.property("key")
        self.result_input = self.mic_combo.currentData()
        self.open_import = bool(self.import_btn is not None and self.import_btn.isChecked())
        self._stop_mic()
        self.accept()

    def reject(self) -> None:
        self._stop_mic()
        super().reject()

    # ---- microphone check ------------------------------------------------------

    def _stop_mic(self) -> None:
        self._timer.stop()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def _restart_mic(self) -> None:
        self._stop_mic()
        self._samples.clear()
        try:
            import sounddevice as sd

            from singer.audio.input import list_input_devices, resolve_input_device
            from singer.pitch.backend_yin import YinBackend

            name = self.mic_combo.currentData()
            dev = resolve_input_device(name, list_input_devices(sd)) if name else None
            info = sd.query_devices(dev, "input") if dev is not None else sd.query_devices(kind="input")
            self._rate = int(info["default_samplerate"])
            self._backend = self._backend or YinBackend(self._config)

            def cb(indata, _frames, _time, _status):
                self._samples.extend(indata[:, 0].tolist())

            self._stream = sd.InputStream(device=dev, channels=1, samplerate=self._rate,
                                          callback=cb, blocksize=1024)
            self._stream.start()
            self.mic_state.setText(f"Слушаю: {info['name']}")
            self._timer.start()
        except Exception as exc:  # no device / driver error: say so, never crash
            logger.warning("mic check failed: %s", exc)
            self.mic_state.setText(f"Микрофон не открывается: {exc}")

    def _meter_tick(self) -> None:
        data = np.array(self._samples, dtype=np.float32)
        if data.size == 0:
            return
        pct, db = level_percent(data[-int(self._rate * 0.1):])
        self.meter.setValue(int(pct))
        if db < -50:
            self.mic_state.setText("Тихо — спой погромче или поднеси микрофон ближе.")
        elif db > -3:
            self.mic_state.setText("Слишком громко — звук перегружен, отодвинь микрофон.")
        else:
            self.mic_state.setText("Отлично, микрофон слышит.")
        x = to_16k(data[-int(self._rate * 0.25):], self._rate)
        n = heard_note(x, self._backend) if self._backend is not None else None
        self.note.setText(n or "–")
