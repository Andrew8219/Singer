"""Tests for singer.ui.smoothing — display-only median filter (Req 9.1–9.4).

Covers:
    Median filter removes single-frame spikes.
    Median filter preserves pitch step transitions (no smear).
    Display delay is exactly 20 ms (2 frames × 10 ms hop).
    Smoothing does NOT reach the scorer: boundary test.
    Module does not import singer.scoring.
"""

from __future__ import annotations

import numpy as np
import pytest

from singer.ui.smoothing import (
    DISPLAY_DELAY_MS,
    MedianFilter5,
    WINDOW_SIZE,
    smooth_f0,
)


# ---------------------------------------------------------------------------
# 1. Median filter removes spikes
# ---------------------------------------------------------------------------

def test_median_filter_removes_spike():
    """A single-frame outlier is suppressed."""
    f = MedianFilter5()
    values = [440.0, 440.0, 440.0, 880.0, 440.0, 440.0, 440.0]
    results = []
    for v in values:
        r = f.add(v)
        if r is not None:
            results.append(r)
    # Window of [440, 440, 880, 440, 440] → median 440
    assert len(results) == 3
    assert all(abs(r - 440.0) < 0.01 for r in results)


# ---------------------------------------------------------------------------
# 2. Median filter preserves steps
# ---------------------------------------------------------------------------

def test_median_filter_preserves_step():
    """A pitch step transition is preserved (median does not smear)."""
    f = MedianFilter5()
    values = [440.0] * 7 + [880.0] * 5
    results = []
    for v in values:
        r = f.add(v)
        if r is not None:
            results.append(r)
    # The step should eventually reach 880
    assert 880.0 in results
    assert results.count(440.0) > 0
    assert results.count(880.0) > 0


# ---------------------------------------------------------------------------
# 3. Display delay
# ---------------------------------------------------------------------------

def test_median_filter_delay():
    """The centred 5-frame window introduces exactly DISPLAY_DELAY_MS."""
    assert DISPLAY_DELAY_MS == 20.0
    assert WINDOW_SIZE == 5


# ---------------------------------------------------------------------------
# 4. smooth_f0 roundtrip
# ---------------------------------------------------------------------------

def test_smooth_f0_empty():
    """Empty array returns empty."""
    result = smooth_f0(np.array([]))
    assert len(result) == 0


def test_smooth_f0_length_preserved():
    """Output length equals input length."""
    values = np.array([440.0] * 10)
    result = smooth_f0(values)
    assert len(result) == len(values)


def test_smooth_f0_does_not_mutate_input():
    """smooth_f0 does not modify the input array."""
    values = np.array([440.0, 440.0, 880.0, 440.0, 440.0])
    original = values.copy()
    smooth_f0(values)
    np.testing.assert_array_equal(values, original)


# ---------------------------------------------------------------------------
# 5. Separation from scoring (Property: smoothing does not reach scorer)
# ---------------------------------------------------------------------------

def test_smoothing_does_not_import_scoring():
    """The smoothing module must not import anything from singer.scoring.

    Verified by checking the module's own source code does not contain
    the import string.
    """
    import inspect
    source = inspect.getsource(smooth_f0)
    assert "singer.scoring" not in source


def test_separation_boundary_no_scoring_in_smoothing():
    """The smoothing module does not import or depend on singer.scoring."""
    import inspect
    source = inspect.getsource(__import__('singer.ui.smoothing', fromlist=['']))
    # Check for actual import statements, not docstring mentions
    assert "from singer.scoring import" not in source
    assert "import singer.scoring" not in source
    # Verify MedianFilter5 produces smoothed output
    from singer.ui.smoothing import MedianFilter5
    f = MedianFilter5()
    for v in [440.0, 442.0, 438.0, 445.0, 435.0]:
        f.add(v)
    assert f.ready


# ---------------------------------------------------------------------------
# 6. Median filter ready state
# ---------------------------------------------------------------------------

def test_median_filter_not_ready_initially():
    """Filter returns None before window is full."""
    f = MedianFilter5()
    assert not f.ready
    f.add(440.0)
    f.add(440.0)
    f.add(440.0)
    assert not f.ready
    f.add(440.0)
    assert not f.ready  # need 5
    f.add(440.0)
    assert f.ready


def test_median_filter_reset():
    """reset() clears the filter."""
    f = MedianFilter5()
    for _ in range(5):
        f.add(440.0)
    assert f.ready
    f.reset()
    assert not f.ready
    assert f.add(440.0) is None

# ---------------------------------------------------------------------------
# Task 21A — paced release of live frames + voice->ball delay readout
# ---------------------------------------------------------------------------

from singer.ui.smoothing import LagMeter, LiveDrainPacer  # noqa: E402

_TICK = 1000.0 / 60.0


def _pacer(max_backlog_ms: float = 150.0) -> LiveDrainPacer:
    return LiveDrainPacer(hop_ms=10.0, tick_ms=_TICK, max_backlog_ms=max_backlog_ms)


def test_pacer_releases_at_frame_pace_not_all_at_once():
    """A burst is spread over ticks at ~1.67 frames/tick (16.7 ms / 10 ms)."""
    p = _pacer(max_backlog_ms=10_000.0)  # catch-up out of the way
    queued = 100
    released = []
    while queued:
        n = p.budget(queued)
        released.append(n)
        queued -= n
    assert max(released) <= 2, "a tick released more than its pace allows"
    # 100 frames = 1000 ms of voice shown over ~1000 ms of ticks.
    assert 58 <= len(released) <= 62, len(released)


def test_pacer_does_not_bank_idle_ticks():
    """Idle ticks must not turn the next burst into an instant dump."""
    p = _pacer()
    for _ in range(100):
        assert p.budget(0) == 0
    assert p.budget(6) <= 2


def test_pacer_catches_up_after_gui_stall():
    """2 s stall: backlog drops to the bound in one tick, then normal pace.

    Without catch-up the backlog would replay in real time and the ball
    would trail the voice by the stall for the rest of the take.
    """
    p = _pacer(max_backlog_ms=150.0)
    queued = 200  # 2 s of 10 ms frames piled up while the GUI was frozen
    queued -= p.budget(queued)
    assert queued <= p.max_backlog_frames == 15


def test_pacer_steady_state_with_default_superblock_never_catches_up():
    """2048-sample superblocks deliver 6 frames every 60 ms: pace keeps up.

    The backlog stays below the catch-up bound, so frames are always
    released at their own pace (no jumps) and the queue never grows.
    """
    p = _pacer(max_backlog_ms=150.0)
    queued, t_ms, next_burst, peak = 0, 0.0, 0.0, 0
    for _ in range(600):  # 10 s of ticks
        while next_burst <= t_ms:
            queued += 6
            next_burst += 60.0
        n = p.budget(queued)
        assert n <= 2, f"catch-up fired: released {n} in one tick"
        queued -= n
        peak = max(peak, queued)
        t_ms += _TICK
    assert peak < p.max_backlog_frames
    assert queued <= 6


def test_pacer_rejects_bad_arguments():
    with pytest.raises(ValueError):
        LiveDrainPacer(hop_ms=0.0, tick_ms=_TICK, max_backlog_ms=150.0)
    with pytest.raises(ValueError):
        LiveDrainPacer(hop_ms=10.0, tick_ms=_TICK, max_backlog_ms=-1.0)


def test_lag_meter_percentiles_and_pop():
    m = LagMeter(max_samples=1000)
    assert m.pop_summary() is None
    for v in range(1, 101):  # 1..100 ms
        m.add(float(v))
    p50, p95, p99, n = m.pop_summary()
    assert n == 100
    assert p50 == pytest.approx(50.5)
    assert p95 == pytest.approx(95.05)
    assert p99 == pytest.approx(99.01)
    assert m.pop_summary() is None, "pop must clear the window"


def test_lag_meter_keeps_only_recent_samples():
    m = LagMeter(max_samples=3)
    for v in (1000.0, 1000.0, 10.0, 10.0, 10.0):
        m.add(v)
    p50, _p95, _p99, n = m.pop_summary()
    assert n == 3 and p50 == 10.0


# ---- trail_runs: the voice-ball trail (2026-09-28) --------------------------

from singer.ui.smoothing import trail_runs  # noqa: E402


def _steady(t0, n, midi, hop=10.0):
    return [(t0 + i * hop, midi) for i in range(n)]


def test_trail_is_not_joined_across_a_pause():
    pts = _steady(0, 10, 60.0) + _steady(300, 10, 64.0)
    runs = trail_runs(pts)
    assert len(runs) == 2
    assert runs[0][-1][0] == 90.0 and runs[1][0][0] == 300.0


def test_short_blips_are_dropped():
    pts = _steady(0, 10, 60.0) + _steady(200, 3, 67.0) + _steady(400, 10, 62.0)
    runs = trail_runs(pts)
    assert [round(r[0][1]) for r in runs] == [60, 62]


def test_a_big_jump_splits_the_run():
    pts = _steady(0, 10, 60.0) + _steady(100, 10, 72.0)
    runs = trail_runs(pts)
    assert len(runs) == 2
    assert all(abs(m - 60.0) < 1e-9 for _t, m in runs[0])


def test_jitter_is_smoothed_and_the_end_is_averaged():
    pts = [(i * 10.0, 60.0 + (0.4 if i % 2 else -0.4)) for i in range(12)]
    runs = trail_runs(pts)
    assert len(runs) == 1
    raw_spread = 0.8
    smooth = [m for _t, m in runs[0]]
    assert max(smooth) - min(smooth) < raw_spread / 2
    assert abs(smooth[-1] - 60.0) < 0.2   # the ball's point is not left raw


def test_a_glide_stays_one_line_but_a_fold_blip_at_a_note_boundary_goes():
    glide = [(i * 10.0, 60.0 + 0.4 * i) for i in range(12)]          # 0.4 st / frame
    assert len(trail_runs(glide)) == 1
    # 20 ms of the old note folded an octave down, then the new note
    pts = _steady(0, 10, 72.0) + _steady(100, 3, 60.0) + _steady(130, 10, 64.0)
    runs = trail_runs(pts)
    assert [round(r[0][1]) for r in runs] == [72, 64]


def test_the_newest_short_run_is_kept_so_the_ball_follows_a_leap():
    pts = _steady(0, 10, 72.0) + _steady(100, 3, 64.0)    # just leapt: 30 ms so far
    runs = trail_runs(pts)
    assert round(runs[-1][-1][1]) == 64
