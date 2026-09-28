"""Phrase practice in the window (2026-09-28): attempts loop, score, nothing saved.

Offscreen MainWindow, a synthetic singer through the FakeStream of
test_live (no microphone), the guide player replaced by a clock the test
moves by hand (no sound device).
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from singer import practice as pr  # noqa: E402
from singer.engine import PerformanceEngine  # noqa: E402
from singer.ui import output_mode as om  # noqa: E402
from tests.fixtures.singer import SyntheticSinger  # noqa: E402
from tests.test_live import FakeStream, _blocks_from_wav  # noqa: E402

NOTES = [(2500, 600, 60), (3200, 600, 64)]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(app, tmp_path, monkeypatch):
    from singer.ui.main_window import MainWindow

    chart, wav = SyntheticSinger.with_notes(NOTES).perfect().render(tmp_path, stem="p")
    blocks = _blocks_from_wav(wav)
    db = tmp_path / "takes.db"
    original = PerformanceEngine.start_live

    def fake_start_live(self, chart_, **kw):
        kw["stream_factory"] = lambda cb: FakeStream(blocks, cb)
        kw["db_path"] = db
        kw["trace_dir"] = tmp_path / "traces"
        return original(self, chart_, **kw)

    monkeypatch.setattr(PerformanceEngine, "start_live", fake_start_live)
    monkeypatch.setattr(MainWindow, "_offer_calibration_if_needed", lambda self: None)
    monkeypatch.setattr(MainWindow, "_confirm_output_before_take", lambda self: True)
    monkeypatch.setattr(MainWindow, "_current_audio_params", lambda self: (48000, 256, None, "fake"))
    monkeypatch.setattr(MainWindow, "_selected_input", lambda self: (None, "fake"))
    clock = {"ms": 0.0}
    monkeypatch.setattr(MainWindow, "_play_guide",
                        lambda self, buf, seek, tempo: pr.TempoClock(seek, tempo, lambda: clock["ms"]))
    w = MainWindow()
    w.timer.stop()
    w.chart = chart
    w.roll.set_chart(chart)
    w._output_mode = om.HEADPHONES
    w._test_clock = clock
    w._test_db = db
    yield w
    w._stop_practice(show_results=False)
    w.close()


def _run_attempt(w):
    """Move the guide clock past the phrase and tick: the attempt ends."""
    seek, stop = w._practice_window
    w._test_clock["ms"] = (stop - seek) / w._practice.tempo + 10.0
    assert w._practice_tick() is True


def test_slow_attempts_are_scored_and_speed_up_and_nothing_is_saved(win):
    win._start_practice(0, "flat")
    st = win._practice
    assert st.tempo == 0.75 and st.guide
    assert win._live_session is not None and win._practice_phase == "sing"
    assert win.practice_bar.isVisibleTo(win)
    _run_attempt(win)
    assert win._live_session is None and win._practice_phase == "pause"
    assert len(st.attempts) == 1 and st.attempts[0][1] > 80.0
    assert f"{st.attempts[0][1]:.0f}" in win.practice_attempts.text()
    win._practice_next_attempt()
    _run_attempt(win)
    assert st.tempo == 1.0 and "100%" in win.practice_tip.text()
    assert not win._test_db.exists(), "a practice attempt was saved"


def test_on_speakers_the_guide_is_heard_first_with_the_mic_off(win):
    win._output_mode = om.SPEAKERS
    win._start_practice(0, "sharp")
    assert win._practice_phase == "listen" and win._live_session is None
    seek, stop = win._practice_window
    win._test_clock["ms"] = (stop - seek) / win._practice.tempo + 10.0
    assert win._practice_tick() is True
    assert win._practice_phase == "sing" and win._live_session is not None


def test_changing_the_tempo_restarts_the_attempt_and_stop_hides_the_bar(win):
    win._start_practice(0, "short")
    assert win._practice.tempo == 1.0
    first = win._live_session
    win._practice_set_tempo(0.5)
    assert win._practice.tempo == 0.5
    assert win._live_session is not None and win._live_session is not first
    win._stop_practice(show_results=False)
    assert win._practice is None and win._live_session is None
    assert not win.practice_bar.isVisibleTo(win)
    assert not win._test_db.exists()


def test_no_start_hint_on_the_roll_while_practising(win):
    win.roll.set_idle(True)
    win._output_mode = om.SPEAKERS
    win._start_practice(0, "flat")          # listen phase: no take, no track
    assert win._practice_phase == "listen"
    assert win.roll._idle is False
