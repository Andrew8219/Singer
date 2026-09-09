"""Tests for MainWindow.on_live_frame without a QApplication (Req 23.1–23.9).

Covers:
    on_live_frame applies display-only smoothing and forwards frames
    to the piano roll.  Regression: main_window imported DISPLAY_DELAY_MS
    (unused) instead of smooth_f0, so any live frame raised NameError.
"""

from __future__ import annotations

import types

from singer.ui import main_window as mw
from singer.ui.smoothing import smooth_f0


def test_smooth_f0_imported_in_main_window():
    """smooth_f0 must resolve in main_window's namespace."""
    assert mw.smooth_f0 is smooth_f0


def _make_self_stub() -> tuple[types.SimpleNamespace, dict]:
    """A minimal stand-in for MainWindow state used by on_live_frame."""
    captured: dict = {}

    class _RollStub:
        def set_live_data(self, frames, k_phrase=0):
            captured["frames"] = frames
            captured["k_phrase"] = k_phrase

    return (
        types.SimpleNamespace(
            _live_k_phrase=0,
            _raw_live_frames=[],
            _display_live_frames=[],
            roll=_RollStub(),
        ),
        captured,
    )


def test_on_live_frame_forwards_smoothed_frames():
    """on_live_frame smooths for display only and forwards to the roll."""
    self_ns, captured = _make_self_stub()
    for i in range(6):
        mw.MainWindow.on_live_frame(self_ns, 1000.0 + i * 10.0, 440.0, True, 0)

    assert len(captured["frames"]) == 6
    assert captured["k_phrase"] == 0
    # Smoothed values are floats on the same timeline.
    assert [f.song_time_ms for f in captured["frames"]] == [
        1000.0 + i * 10.0 for i in range(6)
    ]


def test_on_live_frame_marks_unvoiced():
    """Unvoiced input is stored as (t, 0.0, False), never smoothed into song."""
    self_ns, captured = _make_self_stub()
    mw.MainWindow.on_live_frame(self_ns, 1000.0, 0.0, False, 0)
    assert len(captured["frames"]) == 1
    assert captured["frames"][0].voiced is False
    assert captured["frames"][0].f0_hz == 0.0
