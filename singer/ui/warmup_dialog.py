"""Warm-up window: hold a note, inflate the balloon (2026-09-28, review idea 6).

Menu "Инструменты -> Разминка…".  The rules are in singer/warmup.py; this
window listens to the chosen microphone the way the first-start check
does (singer/ui/first_run.py: sounddevice stream, the app's own YIN on
the newest ~120 ms each tick), feeds one reading per tick and paints.

Rounds 2 and 3 have a given note: it is played once before the round, with
the microphone closed (on speakers the tone must not score itself).
"""

from __future__ import annotations

import logging
import time
from collections import deque
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from singer import practice as pr
from singer import warmup as wu
from singer.ui import theme
from singer.ui.first_run import to_16k
from singer.ui.geometry import midi_name

logger = logging.getLogger(__name__)

TICK_MS = 40
READ_MS = 120          # audio per pitch reading
TONE_MS = 1400.0       # the given note, played before rounds 2 and 3
TONE_RATE = 48000


def reading(samples_16k: np.ndarray, backend) -> float:
    """f0 of the newest voiced frames (median, confident ones), 0.0 = none."""
    x = np.asarray(samples_16k, dtype=np.float32)
    if x.size < getattr(backend, "frame_length", 1024):
        return 0.0
    # The backend leaves ``voiced`` to the gate; confidence decides here,
    # as in the first-start microphone check (first_run.heard_note).
    f0 = [f.f0_hz for f in backend.process_block(x, 0.0)[-5:]
          if f.f0_hz > 0 and f.confidence >= 0.5]
    return float(np.median(f0)) if len(f0) >= 2 else 0.0


def _round_pen(colour: QColor, width: float) -> QPen:
    pen = QPen(colour, width)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    return pen


class Balloon(QWidget):
    """The balloon and a cents needle under it."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 330)
        self.fill = 0.0
        self.cents: float | None = None
        self.green = 20.0
        self.tolerance = 50.0

    def colour(self) -> QColor:
        c = self.cents
        if c is None:
            return QColor(theme.DARK["TEXT_FAINT"])
        if abs(c) <= self.green:
            return QColor(theme.SUCCESS)
        if abs(c) <= self.tolerance:
            return QColor(theme.ACCENT)
        return QColor(theme.WARN)

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        meter_h = 46
        cx, cy = w / 2.0, (h - meter_h) / 2.0
        r_min, r_max = 26.0, min(w, h - meter_h) / 2.0 - 10.0
        r = r_min + (r_max - r_min) * self.fill
        col = self.colour()
        p.setPen(QPen(QColor(theme.DARK["TEXT_FAINT"]), 1.5))
        p.drawLine(int(cx), int(cy + r), int(cx), int(h - meter_h - 4))
        g = QRadialGradient(cx - r * 0.35, cy - r * 0.35, r * 1.3)
        g.setColorAt(0.0, col.lighter(150))
        g.setColorAt(1.0, col.darker(140))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(g)
        p.drawEllipse(QRectF(cx - r, cy - r * 1.08, 2 * r, 2 * r * 1.08))
        # cents needle: -100 .. +100 around the target
        y = h - meter_h / 2.0
        x0, x1 = 30.0, w - 30.0
        p.setPen(_round_pen(QColor("#13233d"), 8))
        p.drawLine(int(x0), int(y), int(x1), int(y))
        band = (x1 - x0) / 2.0 * min(1.0, self.tolerance / 100.0)
        ok = QColor(theme.ACCENT)
        ok.setAlpha(70)
        p.setPen(_round_pen(ok, 8))
        p.drawLine(int(cx - band), int(y), int(cx + band), int(y))
        p.setPen(QPen(QColor(theme.DARK["TEXT_DIM"]), 1.5))
        p.drawLine(int(cx), int(y - 12), int(cx), int(y + 12))
        if self.cents is not None:
            c = max(-100.0, min(100.0, self.cents))
            mx = cx + c / 100.0 * (x1 - x0) / 2.0
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            p.drawEllipse(QRectF(mx - 8, y - 8, 16, 16))
        p.end()


class WarmupDialog(QDialog):
    def __init__(self, *, config: dict, input_device: int | None, tolerance_cents: float,
                 green_cents: float, best_s: float | None, output_name: str | None,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle("Разминка")
        self.setObjectName("SongScreen")
        self.setMinimumWidth(560)
        self._config = config
        self._device = input_device
        self._tol = float(tolerance_cents)
        self._green = float(green_cents)
        self.best_s = best_s
        self._output_name = output_name
        self._stream = None
        self._rate = 48000
        self._samples: deque[float] = deque(maxlen=48000)
        self._backend = None
        self._player = None
        self._round_i = 0
        self._found: int | None = None
        self._round: wu.SustainRound | None = None
        self.results: list[wu.RoundResult] = []
        self._t0 = time.monotonic()
        self._tone_until: float | None = None

        self.title = QLabel("Разминка · держи ноту")
        self.title.setProperty("role", "h1")
        self.hint = QLabel("")
        self.hint.setProperty("role", "dim")
        self.hint.setWordWrap(True)
        self.balloon = Balloon()
        self.balloon.green, self.balloon.tolerance = self._green, self._tol
        self.target = QLabel("–")
        self.target.setProperty("role", "metric")
        self.sung = QLabel("")
        self.sung.setProperty("role", "dim")
        self.sung.setProperty("mono", True)
        self.held = QLabel("0.0 с")
        self.held.setProperty("role", "metric")
        self.best = QLabel("")
        self.best.setProperty("role", "dim")
        info = QHBoxLayout()
        left = QVBoxLayout()
        left.addWidget(QLabel("Нота"))
        left.addWidget(self.target)
        left.addWidget(self.sung)
        right = QVBoxLayout()
        right.addWidget(QLabel("Удержано"))
        right.addWidget(self.held)
        right.addWidget(self.best)
        info.addLayout(left, 1)
        info.addLayout(right, 1)
        self.go = QPushButton("Начать")
        self.go.setProperty("kind", "primary")
        self.go.clicked.connect(self._next_round)
        close = QPushButton("Закрыть")
        close.clicked.connect(self.reject)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(close)
        buttons.addWidget(self.go)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(12)
        lay.addWidget(self.title)
        lay.addWidget(self.hint)
        lay.addWidget(self.balloon, 1)
        lay.addLayout(info)
        lay.addLayout(buttons)
        self._timer = QTimer(self)
        self._timer.setInterval(TICK_MS)
        self._timer.timeout.connect(self._tick)
        self._show_best()
        self.hint.setText("Три коротких раунда перед пением. Спой любую удобную ноту и держи её "
                          "ровно — шар надувается, пока нота держится. Короткий вдох не страшен.")

    # ---- rounds ---------------------------------------------------------------

    def _now_ms(self) -> float:
        return (time.monotonic() - self._t0) * 1000.0

    def _next_round(self) -> None:
        if self._round_i >= len(wu.ROUND_STEPS):
            self._round_i, self._found, self.results = 0, None, []
        i = self._round_i
        self.title.setText(f"Разминка · раунд {i + 1} из {len(wu.ROUND_STEPS)}")
        self.go.setEnabled(False)
        if i == 0:
            self._round = wu.SustainRound(self._tol)
            self.target.setText("твоя")
            self.hint.setText("Спой любую удобную ноту и держи её.")
            self._open_mic()
        else:
            target = wu.round_target(self._found, i)
            self._round = wu.SustainRound(self._tol, target_midi=target)
            self.target.setText(midi_name(target))
            self.hint.setText(f"Послушай ноту {midi_name(target)} — и держи её "
                              f"({'на тон выше' if wu.ROUND_STEPS[i] > 0 else 'на тон ниже'}).")
            self._play_tone(target)
        self._timer.start()

    def _finish_round(self) -> None:
        rnd = self._round
        res = rnd.result()
        self.results.append(res)
        if self._found is None and rnd.target_midi is not None:
            self._found = rnd.target_midi
        self._close_mic()
        self._timer.stop()
        held_s = res.held_ms / 1000.0
        if self.best_s is None or held_s > self.best_s:
            self.best_s = held_s
        self._show_best()
        self._round_i += 1
        if self._found is None:          # never found a steady note: try again
            self._round_i = 0
            self.hint.setText("Не получилось поймать ровную ноту — попробуй спеть громче и ровнее.")
            self.go.setText("Ещё раз")
        elif self._round_i >= len(wu.ROUND_STEPS):
            self.hint.setText("Готово! " + wu.summary(self.results) + " Теперь можно петь.")
            self.go.setText("Ещё раз")
        else:
            self.hint.setText(f"Удержано {held_s:.1f} с. Дальше — нота {midi_name(wu.round_target(self._found, self._round_i))}.")
            self.go.setText("Следующий раунд")
        self.go.setEnabled(True)

    def _show_best(self) -> None:
        self.best.setText(f"Рекорд: {self.best_s:.1f} с" if self.best_s else "")

    # ---- tick -------------------------------------------------------------------

    def _tick(self) -> None:
        rnd = self._round
        if rnd is None:
            return
        if self._tone_until is not None:
            if time.monotonic() < self._tone_until:
                return
            self._tone_until = None
            self._stop_tone()
            self._open_mic()
            return
        if self._stream is None:
            return
        data = np.array(self._samples, dtype=np.float32)
        n = int(self._rate * READ_MS / 1000.0)
        f0 = 0.0
        if data.size >= n and self._backend is not None:
            f0 = reading(to_16k(data[-n:], self._rate), self._backend)
        rnd.feed(self._now_ms(), f0, f0 > 0)
        self.balloon.fill = rnd.fill
        self.balloon.cents = rnd.last_cents if rnd.phase == "hold" else None
        self.balloon.update()
        self.held.setText(f"{rnd.held_ms / 1000.0:.1f} с")
        if f0 > 0:
            m = wu.midi_of(f0)
            name = midi_name(int(round(m)))
            self.sung.setText(f"поёшь: {name}" + (f" · {rnd.last_cents:+.0f} ц"
                                                  if rnd.last_cents is not None and rnd.phase == "hold"
                                                  else ""))
        else:
            self.sung.setText("поёшь: –")
        if rnd.phase == "hold" and rnd.target_midi is not None:
            self.target.setText(midi_name(rnd.target_midi))
        if rnd.phase == "done":
            self._finish_round()

    # ---- microphone and tone ------------------------------------------------------

    def _open_mic(self) -> None:
        self._close_mic()
        self._samples.clear()
        try:
            import sounddevice as sd

            from singer.pitch.backend_yin import YinBackend

            info = sd.query_devices(self._device, "input") if self._device is not None \
                else sd.query_devices(kind="input")
            self._rate = int(info["default_samplerate"])
            self._backend = self._backend or YinBackend(self._config)

            def cb(indata, _frames, _time, _status):
                self._samples.extend(indata[:, 0].tolist())

            self._stream = sd.InputStream(device=self._device, channels=1, samplerate=self._rate,
                                          callback=cb, blocksize=1024)
            self._stream.start()
        except Exception as exc:   # no device: say so, never crash
            logger.warning("warm-up: microphone failed: %s", exc)
            self._stream = None
            self.hint.setText(f"Микрофон не открывается: {exc}")
            self._timer.stop()
            self.go.setEnabled(True)

    def _close_mic(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def _play_tone(self, midi: int) -> None:
        note = SimpleNamespace(midi=midi, start_ms=100.0, end_ms=TONE_MS - 100.0, is_pitched=True)
        buf = pr.guide_tone([note], 0.0, TONE_MS, 1.0, TONE_RATE)
        try:
            from singer.audio.player import AudioPlayer

            self._player = self._player or AudioPlayer()
            self._player.preferred_output_name = self._output_name
            self._player.load_array(buf, TONE_RATE)
            self._player.play()
        except Exception as exc:
            logger.warning("warm-up: tone not played: %s", exc)
        self._tone_until = time.monotonic() + TONE_MS / 1000.0 + 0.15

    def _stop_tone(self) -> None:
        if self._player is not None:
            try:
                self._player.stop()
            except Exception:
                pass

    def done(self, r: int) -> None:  # noqa: D401 - Qt override: close = release devices
        self._timer.stop()
        self._close_mic()
        self._stop_tone()
        super().done(r)
