"""Warm-up window (2026-09-28): pitch reading, a round end to end, no devices."""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from singer import warmup as wu  # noqa: E402
from singer.config.store import ConfigStore  # noqa: E402
from singer.pitch.backend_yin import YinBackend  # noqa: E402
from singer.ui import warmup_dialog as wd  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _voice(f0, n, sr=16000):
    t = np.arange(n) / sr
    return (0.3 * np.sin(2 * np.pi * f0 * t) + 0.1 * np.sin(2 * np.pi * 2 * f0 * t)).astype(np.float32)


def test_reading_hears_the_sung_pitch_and_silence():
    backend = YinBackend(ConfigStore().default)
    assert wd.reading(_voice(220.0, 1920), backend) == pytest.approx(220.0, rel=0.01)
    assert wd.reading(np.zeros(1920, dtype=np.float32), backend) == 0.0


def test_a_round_runs_end_to_end_without_devices(app, monkeypatch):
    dlg = wd.WarmupDialog(config=ConfigStore().default, input_device=None, tolerance_cents=50.0,
                          green_cents=20.0, best_s=2.0, output_name=None)
    # no microphone: the test fills the sample buffer itself
    monkeypatch.setattr(dlg, "_open_mic", lambda: setattr(dlg, "_stream", object()))
    monkeypatch.setattr(dlg, "_close_mic", lambda: setattr(dlg, "_stream", None))
    clock = {"ms": 0.0}
    monkeypatch.setattr(dlg, "_now_ms", lambda: clock["ms"])
    dlg._backend = YinBackend(ConfigStore().default)
    dlg._next_round()
    assert dlg._round.phase == "find"
    dlg._rate = 16000
    dlg._samples.extend(_voice(220.0, 16000).tolist())      # A3
    while dlg._round.phase != "done" and clock["ms"] < wu.GOAL_MS + 2000:
        dlg._tick()
        clock["ms"] += wd.TICK_MS
    assert dlg._round_i == 1 and dlg._found == 57
    assert dlg.results[0].held_ms >= wu.GOAL_MS
    assert dlg.best_s == pytest.approx(wu.GOAL_MS / 1000.0, abs=0.1)
    assert "Следующий" in dlg.go.text() and dlg.go.isEnabled()
    dlg.balloon.repaint()
    dlg.reject()
