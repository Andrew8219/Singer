"""Display-only octave folding toward the reference note (Task 21B).

The ball, its trail and the live-line colour show the sung pitch shifted by
a whole number of octaves toward the note the chart expects at that moment.

Why this is safe to show:

* The shift is a multiple of 12 semitones, so the offset inside the octave
  is untouched: A4 + 50 cents sung as A5 + 50 cents is drawn at A4 + 50
  cents.  Singing out of tune can never be folded into looking in tune.
* Scoring never sees this module.  It works on the raw pitch and already
  forgives a consistent octave per phrase (PhraseOctaveNormalizer, one k
  per phrase).  What this removes is only the visible octave "teleports"
  (tracker octave slips, the one-phrase lag of the live k).
* The price, documented on purpose: a real octave jump by the singer in the
  middle of a phrase is hidden on screen.  Scoring already uses one k for
  the whole phrase, so that jump is not scored "correctly" either; the
  fold does not create a new limitation, it stops advertising an old one.

Qt-free: pure functions over midi numbers and the chart geometry, tested
without a window.  Must not import singer.scoring (display only).
"""

from __future__ import annotations

from typing import Protocol


class _Geometry(Protocol):  # the parts of PianoRollGeometry used here
    def active_note(self, now_ms: float): ...
    def phrase_at(self, now_ms: float): ...


def reference_midi_at(geo: _Geometry, t_ms: float) -> int | None:
    """Midi of the note the chart expects at ``t_ms``, for folding.

    * inside a pitched note -> that note;
    * in a gap between notes of the SAME phrase (breath, rest, unpitched
      syllable) -> the nearest pitched note of that phrase in time.  Not
      "skip the fold": the ball would then jump between folded and raw
      height at every note -> gap -> note boundary;
    * outside every phrase (intro, instrumental) -> None: no fold, the
      caller keeps the old k_phrase path.
    """
    note = geo.active_note(float(t_ms))
    if note is not None and getattr(note, "is_pitched", True):
        return int(note.midi)
    phrase = geo.phrase_at(float(t_ms))
    if phrase is None or not (phrase.start_ms <= t_ms <= phrase.end_ms):
        return None  # phrase_at may return the NEXT phrase; that is not "inside"
    best, best_d = None, None
    for n in phrase.notes:
        if not getattr(n, "is_pitched", True):
            continue
        if n.start_ms <= t_ms <= n.end_ms:
            d = 0.0
        else:
            d = min(abs(t_ms - n.start_ms), abs(t_ms - n.end_ms))
        if best_d is None or d < best_d:
            best, best_d = n, d
    return int(best.midi) if best is not None else None


def fold_to_reference(
    midi: float,
    ref_midi: float,
    prev_shift: int | None = None,
    hysteresis_semitones: float = 0.0,
) -> tuple[float, int]:
    """Shift ``midi`` by whole octaves toward ``ref_midi``.

    Returns ``(folded_midi, shift_octaves)``.  Without history the nearest
    octave wins.  With ``prev_shift`` the previous octave is kept unless
    the nearest one is closer by more than ``hysteresis_semitones`` — at a
    deviation near +/-6 semitones (a tritone off) the nearest octave flips
    back and forth frame to frame, which would make the ball jump a full
    octave on every wobble.
    """
    best = round((ref_midi - midi) / 12.0)
    if prev_shift is not None and prev_shift != best:
        d_best = abs(midi + 12 * best - ref_midi)
        d_prev = abs(midi + 12 * prev_shift - ref_midi)
        if d_best >= d_prev - hysteresis_semitones:
            best = prev_shift
    return midi + 12.0 * best, int(best)


def folded_error_cents(midi: float, ref_midi: float) -> float:
    """Error in cents after the nearest-octave fold, in [-600, 600]."""
    folded, _ = fold_to_reference(midi, ref_midi)
    return 100.0 * (folded - ref_midi)
