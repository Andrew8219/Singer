"""Note alignment on the absolute timeline (Req 11.1-11.6).

No global DTW.  Each note is measured where the chart says it is; a note sung
late is a note sung late, not a note the aligner slides over to meet.  That is
the whole point of Req 11.1 — rhythm errors must survive into the score.

Two ratios come out of this module:

``occupancy``
    How much of the note was actually sung *in tune and on time*: valid frames
    inside ``[t0, t1]`` over the note's expected frame count.

``coverage``
    Whether the singer produced anything around the note at all: voiced frames
    anywhere in the search window over the same expected frame count.

Both are clipped to ``[0, 1]`` (user decision, variant (a)).  The clip is not
cosmetic: the search window is wider than the note by ``tol_pre + tol_post``,
so for a short syllable the raw coverage ratio routinely exceeds 1 — a 100 ms
note has 10 expected frames while its 400 ms window holds up to 40 voiced ones,
giving a raw 4.0.  That number measures the window, not the singing, and handing
it downstream invites somebody to multiply a score by it.  The unclipped counts
stay on the result (``n_valid_in_span``, ``n_voiced_in_window``,
``expected_frame_count``) so the original ratio is always recoverable.

Clipping preserves Property 7: ``min`` is monotone, so ``occupancy <= coverage``
before clipping implies the same after.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from singer.chart.model import Note
from singer.pitch.base import PitchFrame


def expected_f0_hz(note_midi: int, k_phrase: int) -> float:
    """Expected fundamental for a note under the phrase's octave offset.

    Canonical conversion (Req 13.6): ``f = 440 * 2 ** ((midi - 69) / 12)``.
    """
    return 440.0 * (2.0 ** ((float(note_midi) + float(k_phrase) - 69.0) / 12.0))


def error_cents(f0_actual_hz: float, f0_expected_hz: float) -> float:
    """Signed pitch error in cents (Req 13.1)."""
    return 1200.0 * math.log2(f0_actual_hz / f0_expected_hz)


@dataclass
class NoteAlignment:
    """Geometry of one note's performance.  Carries no scores.

    Assigning the minimum score to a missed note is Req 11.6, but that is the
    note scorer's job (task 12): this module only raises the ``missed`` flag.
    """

    note_index: int
    note: Note

    frames: list[PitchFrame] = field(default_factory=list)
    """Voiced frames inside the search window, in time order."""

    valid_frames: list[PitchFrame] = field(default_factory=list)
    """Frames inside ``[t0, t1]`` whose pitch error is within tolerance."""

    expected_frame_count: int = 0
    n_voiced_in_window: int = 0
    n_valid_in_span: int = 0

    occupancy: float = 0.0
    coverage: float = 0.0
    missed: bool = True

    k_phrase: int = 0
    """The octave offset this alignment was computed under.  Recorded because
    every pitch error here is relative to it."""


class NoteAligner:
    """Compute :class:`NoteAlignment` for notes, one at a time.

    Stateless between notes on purpose: there is no cross-note optimisation to
    be had, and any state here would be the first step toward the warping that
    Req 11.1 forbids.
    """

    def __init__(
        self,
        *,
        tol_pre_ms: float,
        tol_post_ms: float,
        pitch_tolerance_cents: float,
        missed_note_coverage: float,
        hop_ms: float,
    ) -> None:
        if hop_ms <= 0:
            raise ValueError(f"hop_ms must be positive, got {hop_ms!r}")
        self._tol_pre_ms = float(tol_pre_ms)
        self._tol_post_ms = float(tol_post_ms)
        self._pitch_tol_cents = float(pitch_tolerance_cents)
        self._missed_coverage = float(missed_note_coverage)
        # Frame spacing of the pitch backend.  A parameter, never a constant:
        # yin runs at 10 ms and swiftf0_onnx at 16 ms, and a hard-coded 10 would
        # silently put the wrong denominator under every ratio here.
        self._hop_ms = float(hop_ms)

    # ---------------------------------------------------------------- helpers

    def expected_frame_count(self, note: Note) -> int:
        """Frames a correctly sung note should occupy.  At least one."""
        return max(1, int(round((note.end_ms - note.start_ms) / self._hop_ms)))

    # ----------------------------------------------------------------- public

    def align_note(
        self,
        note: Note,
        frames: list[PitchFrame],
        k_phrase: int,
        *,
        note_index: int = 0,
    ) -> NoteAlignment:
        """Align one note.

        ``k_phrase`` is positional and mandatory (Req 11, tasks.md): a default
        of 0 would silently break the octave chain established in task 10, and
        the damage shows up only as low scores for singers in another register.
        """
        expected = self.expected_frame_count(note)
        result = NoteAlignment(
            note_index=note_index,
            note=note,
            expected_frame_count=expected,
            k_phrase=int(k_phrase),
        )

        lo = note.start_ms - self._tol_pre_ms
        hi = note.end_ms + self._tol_post_ms
        target_hz = expected_f0_hz(note.midi, k_phrase)

        in_window: list[PitchFrame] = []
        valid: list[PitchFrame] = []
        for frame in frames:
            if not frame.voiced:
                continue
            if frame.f0_hz <= 0:
                continue
            t = frame.song_time_ms
            if not (lo <= t <= hi):
                continue
            in_window.append(frame)
            if note.is_pitched:
                if not (note.start_ms <= t <= note.end_ms):
                    continue
                if abs(error_cents(frame.f0_hz, target_hz)) <= self._pitch_tol_cents:
                    valid.append(frame)
            else:
                # Rap and other unpitched notes are scored on rhythm only
                # (Req 14.2), so presence inside the span is the whole test.
                if note.start_ms <= t <= note.end_ms:
                    valid.append(frame)

        result.frames = in_window
        result.valid_frames = valid
        result.n_voiced_in_window = len(in_window)
        result.n_valid_in_span = len(valid)

        # Denominator is the note's expected frame count for BOTH ratios.
        # Dividing by "frames that happened to land in the span" instead would
        # hand a half-sung note an occupancy of 1.0.
        result.occupancy = min(len(valid) / expected, 1.0)
        result.coverage = min(len(in_window) / expected, 1.0)

        # Clipping only bites from above and this threshold cuts from below, so
        # it can never change the missed verdict — stated here so nobody has to
        # re-derive it later.
        result.missed = result.coverage < self._missed_coverage
        return result

    def align_notes(
        self,
        notes: list[Note],
        frames: list[PitchFrame],
        k_phrase: int,
        *,
        first_index: int = 0,
    ) -> list[NoteAlignment]:
        """Align every scored note of a phrase under one octave offset.

        Freestyle notes (``is_scored=False``) are dropped entirely — they carry
        no score in any dimension, so aligning them would only invite them into
        later statistics.
        """
        out: list[NoteAlignment] = []
        for offset, note in enumerate(notes):
            if not note.is_scored:
                continue
            out.append(
                self.align_note(
                    note, frames, k_phrase, note_index=first_index + offset
                )
            )
        return out
