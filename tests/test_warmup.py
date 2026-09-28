"""singer.warmup — hold-the-note warm-up logic (2026-09-28)."""

from __future__ import annotations

import pytest

from singer import warmup as wu


def hz(midi: float) -> float:
    return 440.0 * 2.0 ** ((midi - 69.0) / 12.0)


def sing(rnd, t0, t1, midi, step=40.0, voiced=True):
    t = t0
    while t < t1:
        rnd.feed(t, hz(midi) if voiced else 0.0, voiced)
        t += step
    return t


def test_round_one_locks_the_note_you_start_on():
    r = wu.SustainRound(tolerance_cents=50.0)
    sing(r, 0, 400, 57.2)
    assert r.phase == "find"
    sing(r, 400, 700, 57.2)
    assert r.phase == "hold" and r.target_midi == 57


def test_an_unsteady_start_does_not_lock():
    r = wu.SustainRound(tolerance_cents=50.0)
    t = 0.0
    for i in range(30):
        r.feed(t, hz(57 + (2 if i % 2 else 0)), True)
        t += 40
    assert r.phase == "find"


def test_holding_fills_the_balloon_and_a_short_slip_is_forgiven():
    r = wu.SustainRound(tolerance_cents=50.0, target_midi=60)
    t = sing(r, 0, 3000, 60.1)
    held = r.held_ms
    assert 2800 <= held <= 3000
    t = sing(r, t, t + 200, 61.5)          # off for 200 ms < grace
    assert r.phase == "hold" and r.held_ms == held
    sing(r, t, t + 1000, 60.0)
    assert r.phase == "hold" and r.held_ms > held + 900


def test_a_long_slip_or_silence_ends_the_round():
    r = wu.SustainRound(tolerance_cents=50.0, target_midi=60)
    t = sing(r, 0, 2000, 60.0)
    sing(r, t, t + 600, 0, voiced=False)
    assert r.phase == "done"
    res = r.result()
    assert res.held_ms == pytest.approx(r.held_ms)
    assert 0 < res.score < 100


def test_given_target_starts_when_the_voice_reaches_it():
    r = wu.SustainRound(tolerance_cents=50.0, target_midi=62)
    sing(r, 0, 500, 60.0)
    assert r.phase == "find" and r.held_ms == 0
    sing(r, 500, 700, 62.1)
    assert r.phase == "hold"


def test_goal_ends_the_round_full():
    r = wu.SustainRound(tolerance_cents=50.0, target_midi=60)
    sing(r, 0, wu.GOAL_MS + 500, 60.0)
    assert r.phase == "done" and r.fill == 1.0 and r.result().score == 100.0


def test_steadiness_drops_with_wobble():
    steady = wu.SustainRound(tolerance_cents=80.0, target_midi=60)
    wobbly = wu.SustainRound(tolerance_cents=80.0, target_midi=60)
    t = 0.0
    for i in range(60):
        steady.feed(t, hz(60.0), True)
        wobbly.feed(t, hz(60.0 + (0.3 if i % 2 else -0.3)), True)
        t += 40
    assert steady.result().steadiness == pytest.approx(100.0)
    assert wobbly.result().steadiness < 60.0


def test_round_targets_and_summary():
    assert [wu.round_target(57, i) for i in range(3)] == [57, 59, 55]
    s = wu.summary([wu.RoundResult(4000, 10.0, 90.0), wu.RoundResult(2000, 20.0, 70.0)])
    assert s == "Удержано всего 6.0 с · ровность 80%."
    assert wu.summary([]) == ""


def test_a_round_gives_up_without_a_steady_note():
    r = wu.SustainRound(tolerance_cents=50.0)
    sing(r, 0, wu.FIND_TIMEOUT_MS + 200, 0, voiced=False)
    assert r.phase == "done" and r.target_midi is None and r.held_ms == 0
    g = wu.SustainRound(tolerance_cents=50.0, target_midi=62)
    sing(g, 0, wu.FIND_TIMEOUT_MS + 200, 55.0)          # never near the given note
    assert g.phase == "done"
