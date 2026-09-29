"""Task 21B — display-only octave fold toward the expected note.

Pins: cents inside the octave survive the fold (out-of-tune stays out of
tune), a whole-octave slip disappears, hysteresis near a tritone, the
reference rule (note / nearest note of the same phrase / none outside
phrases), and that the ball, its trail and the line colour all use it —
while the fold switched off gives exactly the old k_phrase behaviour.
"""

from __future__ import annotations

import math
import types

import pytest

from singer.chart.model import Chart, Note, NoteType, Phrase
from singer.ui.geometry import PianoRollGeometry
from singer.ui.octave_fold import (
    fold_to_reference,
    folded_error_cents,
    reference_midi_at,
)
from singer.ui.pianoroll import BallState, PianoRoll


def _note(midi, start, end, pitched=True):
    return Note(
        type=NoteType.NORMAL if pitched else NoteType.FREESTYLE,
        start_beat=0, length_beats=1, pitch=midi - 60, text="la",
        start_ms=start, end_ms=end, midi=midi,
        is_scored=pitched, is_pitched=pitched, weight=end - start,
    )


def _geo():
    """P1: A4 1000-1500, gap, C5 1700-2200, unpitched 2300-2400.
    P2: C4 3000-3500.  Nothing before 1000 or between 2400 and 3000."""
    p1 = Phrase(notes=[_note(69, 1000, 1500), _note(72, 1700, 2200),
                       _note(60, 2300, 2400, pitched=False)],
                start_ms=1000, end_ms=2400)
    p2 = Phrase(notes=[_note(60, 3000, 3500)], start_ms=3000, end_ms=3500)
    chart = Chart(title="F", artist="T", bpm=120.0, gap_ms=0.0,
                  audio_file="f.wav", phrases=[p1, p2])
    return PianoRollGeometry(chart)


def _hz(midi):
    return 440.0 * 2.0 ** ((midi - 69.0) / 12.0)


# ---- pure fold -------------------------------------------------------------

def test_fold_keeps_cents_inside_the_octave():
    folded, shift = fold_to_reference(81.5, 69)   # A5 + 50 c vs A4
    assert folded == pytest.approx(69.5) and shift == -1
    assert folded_error_cents(81.5, 69) == pytest.approx(50.0)
    assert folded_error_cents(57.0 - 0.3, 69) == pytest.approx(-30.0)


def test_fold_removes_whole_octaves_both_ways():
    assert fold_to_reference(45.0, 69)[0] == pytest.approx(69.0)  # two below
    assert fold_to_reference(93.0, 69)[0] == pytest.approx(69.0)  # two above


def test_out_of_tune_is_never_folded_into_in_tune():
    """A semitone off stays a semitone off (red), whatever the octave."""
    for sung in (70.0, 58.0, 82.0, 46.0):
        assert abs(folded_error_cents(sung, 69)) == pytest.approx(100.0)


def test_hysteresis_near_a_tritone():
    folded, shift = fold_to_reference(66.2, 60)          # nearest: one down
    assert shift == -1 and folded == pytest.approx(54.2)
    # Wobble to 65.8: raw nearest flips to shift 0 (5.8 vs 6.2 away),
    # but not by more than 1 semitone -> keep the previous octave.
    folded, shift = fold_to_reference(65.8, 60, prev_shift=-1, hysteresis_semitones=1.0)
    assert shift == -1 and folded == pytest.approx(53.8)
    # Clearly closer in the other octave -> switch.
    folded, shift = fold_to_reference(63.0, 60, prev_shift=-1, hysteresis_semitones=1.0)
    assert shift == 0 and folded == pytest.approx(63.0)


# ---- reference note --------------------------------------------------------

def test_reference_inside_a_note():
    assert reference_midi_at(_geo(), 1200) == 69
    assert reference_midi_at(_geo(), 1900) == 72


def test_reference_in_a_gap_uses_nearest_note_of_the_phrase():
    geo = _geo()
    assert reference_midi_at(geo, 1550) == 69   # closer to the A4 end
    assert reference_midi_at(geo, 1680) == 72   # closer to the C5 start


def test_reference_on_unpitched_note_uses_nearest_pitched():
    assert reference_midi_at(_geo(), 2350) == 72


def test_no_reference_outside_phrases():
    geo = _geo()
    assert reference_midi_at(geo, 500) is None    # intro: phrase_at gives the NEXT phrase
    assert reference_midi_at(geo, 2700) is None   # between phrases


# ---- the roll uses it: ball, trail, line colour ----------------------------

def _roll(fold: bool, k_phrase: int = 0):
    ns = types.SimpleNamespace(
        _ball=BallState(), _k_phrase=k_phrase, _fold=fold, _fold_hyst=1.0,
        _ball_shift=None,
    )
    ns._error_cents = lambda f, e: PianoRoll._error_cents(ns, f, e)
    ns._expected_hz_for_note = lambda m: PianoRoll._expected_hz_for_note(ns, m)
    return ns


def test_ball_octave_slip_is_folded_and_stays_green():
    """Tracker slips an octave down inside A4: ball stays on A4, green."""
    ns = _roll(fold=True)
    ns._ball.update(1200.0, _hz(57.0), True)
    midi, err = PianoRoll._ball_display(ns, _geo())
    assert midi == pytest.approx(69.0) and err == pytest.approx(0.0, abs=1e-6)


def test_ball_without_fold_is_the_old_k_phrase_path():
    ns = _roll(fold=False, k_phrase=0)
    ns._ball.update(1200.0, _hz(57.0), True)
    midi, err = PianoRoll._ball_display(ns, _geo())
    assert midi == pytest.approx(57.0)
    assert err == pytest.approx(-1200.0)


def test_ball_keeps_the_out_of_tune_error():
    ns = _roll(fold=True)
    ns._ball.update(1200.0, _hz(81.4), True)   # an octave up and 40 c sharp
    midi, err = PianoRoll._ball_display(ns, _geo())
    assert midi == pytest.approx(69.4) and err == pytest.approx(40.0)


def test_ball_in_gap_is_folded_but_not_judged():
    ns = _roll(fold=True)
    ns._ball.update(1550.0, _hz(57.2), True)
    midi, err = PianoRoll._ball_display(ns, _geo())
    assert midi == pytest.approx(69.2) and err is None


def test_ball_outside_phrases_falls_back_to_k_phrase():
    ns = _roll(fold=True, k_phrase=-12)
    ns._ball.update(2700.0, _hz(57.0), True)
    midi, err = PianoRoll._ball_display(ns, _geo())
    assert midi == pytest.approx(69.0) and err is None
    assert ns._ball_shift is None


def test_trail_is_folded_dot_by_dot():
    ns = _roll(fold=True)
    for t, m in ((1100.0, 69.0), (1110.0, 57.0), (1120.0, 69.0), (1800.0, 60.0)):
        ns._ball.update(t, _hz(m), True)
    trail = PianoRoll._tail_display(ns, _geo())
    assert [round(m, 6) for _t, m in trail] == [69.0, 69.0, 69.0, 72.0]


def test_line_colour_error_is_octave_blind_only_with_fold():
    on, off = _roll(fold=True), _roll(fold=False)
    assert PianoRoll._line_error_cents(on, _hz(57.0), 69) == pytest.approx(0.0, abs=1e-6)
    assert PianoRoll._line_error_cents(off, _hz(57.0), 69) == pytest.approx(-1200.0)
    assert PianoRoll._line_error_cents(on, _hz(69.5), 69) == pytest.approx(50.0)


def test_module_is_display_only():
    import singer.ui.octave_fold as mod
    src = open(mod.__file__, encoding="utf-8").read()
    assert "singer.scoring" not in src.replace("Must not import singer.scoring", "")


def test_configured_hysteresis_holds_a_note_a_tritone_off_with_vibrato():
    """User's video 2026-09-25: a held note ~6 semitones from a (wrong) chart
    note, ordinary +/-0.8 semitone vibrato -> the ball flipped an octave up
    and down.  The configured hysteresis must keep one octave."""
    import math
    from singer.config.store import ConfigStore

    hyst = float(ConfigStore().default["ui"]["display_fold_hysteresis_semitones"])
    shifts = set()
    prev = None
    for i in range(300):
        sung = 66.0 + 0.8 * math.sin(2 * math.pi * 5.5 * i / 100.0)
        _m, prev = fold_to_reference(sung, 60.0, prev, hyst)
        shifts.add(prev)
    assert len(shifts) == 1
    # and with the old 1.0 it did flip (the bug this guards against)
    prev, flips = None, set()
    for i in range(300):
        sung = 66.0 + 0.8 * math.sin(2 * math.pi * 5.5 * i / 100.0)
        _m, prev = fold_to_reference(sung, 60.0, prev, 1.0)
        flips.add(prev)
    assert len(flips) == 2


def test_readout_matches_the_ball():
    """Song screen card: the note under the ball, the pitch really sung (not
    the folded height: that read one octave too high against a tuner) and
    the cents the ball is coloured by."""
    ns = _roll(fold=True)
    ns._geometry = _geo()
    ns._now_ms = 1200.0
    ns._ball_display = lambda geo, commit=True: PianoRoll._ball_display(ns, geo, commit)
    assert PianoRoll.readout(ns) == (None, 69, None)       # nothing sung yet
    ns._ball.update(1200.0, _hz(57.3), True)                # an octave low, 30 c sharp
    sung, target, err = PianoRoll.readout(ns)
    # the card names the note really sung (A3, like a tuner), the error
    # ignores the octave (the ball is drawn folded, at A4)
    assert target == 69 and sung == pytest.approx(57.3) and err == pytest.approx(30.0)
    # the readout never moves the ball's octave choice (paint owns it):
    # it ran at 10 Hz between paints and made the ball's fold flicker
    assert ns._ball_shift is None
    ns._ball_shift = -1
    PianoRoll.readout(ns)
    assert ns._ball_shift == -1
    ns._ball.update(1700.0, 0.0, False)                     # silence long enough: at rest
    assert PianoRoll.readout(ns)[0] is None


def _line_geo():
    """A line around the video's F4: F4 G#4 D4 G#4 F4 — a held B is nearer
    to B4 on G#4 and to B3 on D4, so a note-by-note fold flips octaves."""
    notes = [_note(m, i * 500.0, i * 500.0 + 500.0) for i, m in enumerate((65, 68, 62, 68, 65))]
    chart = Chart(title="V", artist="T", bpm=120.0, gap_ms=0.0, audio_file="v.wav",
                  phrases=[Phrase(notes=notes, start_ms=0.0, end_ms=2500.0)])
    return PianoRollGeometry(chart)


def _hold_b2(ns, geo):
    """A steady B2 (+10 c, light vibrato) over the whole line; the ball is
    painted every 3 frames like the 60 Hz timer does."""
    shown = []
    for i in range(240):
        t = 10.0 * i + 5.0
        ns._ball.update(t, _hz(47.1 + 0.15 * math.sin(2 * math.pi * 5.5 * t / 1000.0)), True)
        if i % 3 == 0:
            midi, _err = PianoRoll._ball_display(ns, geo)
            shown.append(midi)
    return shown


def test_a_held_note_keeps_one_octave_while_the_melody_moves():
    """The ball jumped between B4 and B3 because the fold followed each new
    reference note (B is a tritone from F): a continuous voice keeps its octave."""
    ns = _roll(fold=True)
    ns._fold_hyst = 2.5
    geo = _line_geo()
    shown = _hold_b2(ns, geo)
    assert max(shown) - min(shown) < 1.0, (min(shown), max(shown))
    trail = PianoRoll._tail_display(ns, geo)
    assert max(m for _t, m in trail) - min(m for _t, m in trail) < 1.0
    assert trail[-1][1] == pytest.approx(shown[-1], abs=0.5)     # trail ends at the ball


def test_a_note_held_across_two_lines_keeps_its_octave():
    """The video's jump: the same B2 held from one line into the next —
    between the phrases there is no reference, the old path took k_phrase
    and the next phrase decided afresh."""
    ns = _roll(fold=True, k_phrase=-24)
    ns._fold_hyst = 2.5
    p1 = Phrase(notes=[_note(65, 0.0, 500.0), _note(62, 500.0, 1000.0)], start_ms=0.0, end_ms=1000.0)
    p2 = Phrase(notes=[_note(65, 1300.0, 1800.0)], start_ms=1300.0, end_ms=1800.0)
    geo = PianoRollGeometry(Chart(title="V", artist="T", bpm=120.0, gap_ms=0.0,
                                  audio_file="v.wav", phrases=[p1, p2]))
    shown = []
    for i in range(180):
        ns._ball.update(10.0 * i + 5.0, _hz(47.1), True)
        if i % 3 == 0:
            shown.append(PianoRoll._ball_display(ns, geo)[0])
    assert max(shown) - min(shown) < 1.0, sorted(set(round(m) for m in shown))


def test_a_tracker_octave_slip_inside_a_held_note_is_still_folded_back():
    ns = _roll(fold=True)
    geo = _line_geo()
    for i in range(30):
        ns._ball.update(10.0 * i, _hz(59.0), True)
        before, _ = PianoRoll._ball_display(ns, geo)
    ns._ball.update(310.0, _hz(71.0), True)      # the tracker jumps an octave up
    after, _ = PianoRoll._ball_display(ns, geo)
    assert after == pytest.approx(before)
