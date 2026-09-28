"""singer.practice — phrase practice logic (Qt-free), 2026-09-28."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from singer import practice as pr


def _note(midi, start, end, pitched=True):
    return SimpleNamespace(midi=midi, start_ms=float(start), end_ms=float(end), is_pitched=pitched)


def test_pitch_problems_start_slow_with_the_guide_timing_problems_at_full_tempo():
    for kind in ("flat", "sharp", "off", "missed", "unstable"):
        ex = pr.exercise_for(kind)
        assert ex.tempo < 1.0 and ex.guide, kind
    assert pr.exercise_for("far").tempo == 0.5
    for kind in ("short", "long", "late", "rhythm"):
        ex = pr.exercise_for(kind)
        assert ex.tempo == 1.0 and not ex.guide, kind
    assert pr.exercise_for(None) == pr.DEFAULT_EXERCISE
    assert pr.exercise_for("mixed") == pr.DEFAULT_EXERCISE
    assert all(ex.tip for ex in pr.EXERCISES.values())


def test_tempo_steps():
    assert pr.slower(1.0) == 0.75 and pr.slower(0.75) == 0.5 and pr.slower(0.5) == 0.5
    assert pr.faster(0.5) == 0.75 and pr.faster(0.75) == 1.0 and pr.faster(1.0) == 1.0
    assert pr.tempo_label(0.75) == "75%"


def test_phrase_window():
    ph = SimpleNamespace(start_ms=5000.0, end_ms=8000.0)
    assert pr.phrase_window(ph, 200.0) == (3000.0, 8000.0 + 200.0 + pr.TAIL_MS)
    early = SimpleNamespace(start_ms=500.0, end_ms=900.0)
    assert pr.phrase_window(early, 200.0)[0] == 0.0


def test_two_good_slow_attempts_in_a_row_speed_up():
    st = pr.PracticeState.start(3, "flat")
    assert st.tempo == 0.75
    assert st.record(85.0) is None
    msg = st.record(90.0)
    assert st.tempo == 1.0 and "100%" in msg
    # the run is counted per tempo: one good attempt at the new tempo is not enough
    assert st.record(95.0) is None and st.tempo == 1.0


def test_a_bad_attempt_breaks_the_run():
    st = pr.PracticeState.start(0, "far")
    assert st.tempo == 0.5
    st.record(85.0)
    st.record(60.0)
    assert st.record(85.0) is None and st.tempo == 0.5
    st.record(None)
    assert st.tempo == 0.5


def test_full_tempo_says_done_after_three_good_ones():
    st = pr.PracticeState.start(0, "short")
    assert st.record(86.0) is None
    assert st.record(90.0) is None
    assert "готова" in st.record(88.0)
    assert st.record(40.0) is None
    assert st.history_text() == "86 → 90 → 88 → 40"


def test_guide_tone_timing_follows_the_tempo():
    sr = 8000
    notes = [_note(69, 3000, 3500), _note(60, 3600, 3700, pitched=False)]
    full = pr.guide_tone(notes, 1000.0, 4000.0, 1.0, sr)
    half = pr.guide_tone(notes, 1000.0, 4000.0, 0.5, sr)
    assert full.dtype == np.float32
    assert len(half) == 2 * len(full) == 2 * 3 * sr

    def active(buf, lo_s, hi_s):
        seg = buf[int(lo_s * sr):int(hi_s * sr)]
        return float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))

    # the note sounds from song 3000 ms: 2.0 s in at full tempo, 4.0 s at half
    assert active(full, 2.1, 2.4) > 0.02 and active(full, 1.6, 1.9) < 1e-6
    assert active(half, 4.1, 4.9) > 0.02 and active(half, 3.6, 3.9) < 1e-6
    # the unpitched note makes no tone
    assert active(full, 2.62, 2.68) < 1e-6
    assert np.max(np.abs(full)) < 0.5


def test_guide_tone_pitch_is_the_notes_pitch():
    sr = 16000
    buf = pr.guide_tone([_note(69, 0, 1000)], 0.0, 1000.0, 1.0, sr)
    spec = np.abs(np.fft.rfft(buf[2000:14000]))
    peak_hz = np.argmax(spec) * sr / 12000
    assert peak_hz == pytest.approx(440.0, abs=2.0)


def test_count_in_clicks_before_the_first_note():
    sr = 8000
    buf = pr.guide_tone([_note(69, 2500, 3000)], 0.0, 3200.0, 1.0, sr)
    for before in pr.COUNT_IN_S:
        i = int((2.5 - before) * sr)
        assert np.max(np.abs(buf[i:i + 100])) > 0.1, before


def test_tempo_clock_maps_real_time_to_song_time():
    t = {"ms": 0.0}
    clock = pr.TempoClock(3000.0, 0.5, lambda: t["ms"])
    assert clock() == 3000.0
    t["ms"] = 2000.0
    assert clock() == 4000.0


def test_count_in_only_has_clicks_and_no_tones():
    sr = 8000
    buf = pr.guide_tone([_note(69, 2500, 3000)], 0.0, 3200.0, 1.0, sr, tones=False)
    assert np.max(np.abs(buf[int(2.55 * sr):int(2.95 * sr)])) < 1e-6
    i = int((2.5 - pr.COUNT_IN_S[0]) * sr)
    assert np.max(np.abs(buf[i:i + 100])) > 0.1
