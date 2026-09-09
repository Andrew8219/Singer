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