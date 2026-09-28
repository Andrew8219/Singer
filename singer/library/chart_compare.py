"""Compare our chart with a reference chart of the same song (2026-09-27).

A hand-made UltraStar chart (e.g. from USDB) is the closest thing to a
ground truth: notes placed by a person against the real recording.  This
finds how far ours is from it:

  * the time offset between the two (a reference timed to another rip of
    the song is simply shifted) — found by cross-correlating note onsets;
  * a key difference (the reference transposed as a whole), from the most
    common pitch-class difference;
  * per reference line: how many of its notes we have (time overlap), how
    many have the right note (octave ignored — scoring ignores it too),
    and the median onset difference.

Qt-free.  CLI: tools/compare_chart.py.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from singer.chart.model import Chart, Note

GRID_MS = 10.0
SEARCH_MS = 8000.0      # offset search range
SMOOTH_MS = 40.0        # onset tolerance of the correlation
MIN_OVERLAP = 0.3       # share of a reference note our note must cover


@dataclass
class LineCompare:
    index: int
    start_ms: float
    text: str
    n_ref: int
    found: int              # reference notes we have a note for
    right_note: int         # ... with the same note (octave ignored)
    onset_ms: float | None  # median (ours - reference) onset difference


@dataclass
class CompareReport:
    offset_ms: float        # add to the reference to line it up with ours
    key_shift: int          # semitones: reference pitch + key_shift == ours (mod 12)
    n_ref: int
    found: int
    right_note: int
    extra: int              # our notes with no reference note
    onset_ms: float | None
    lines: list[LineCompare] = field(default_factory=list)

    @property
    def found_share(self) -> float:
        return self.found / self.n_ref if self.n_ref else 0.0

    @property
    def note_share(self) -> float:
        return self.right_note / self.found if self.found else 0.0


def _notes(chart: Chart) -> list[Note]:
    return [n for p in chart.phrases for n in p.notes if n.is_scored and n.is_pitched]


def _onsets(notes: list[Note], t0: float, n: int) -> np.ndarray:
    x = np.zeros(n)
    for note in notes:
        i = int(round((note.start_ms - t0) / GRID_MS))
        if 0 <= i < n:
            x[i] += 1.0
    k = int(SMOOTH_MS / GRID_MS)
    ker = np.exp(-0.5 * (np.arange(-3 * k, 3 * k + 1) / max(k, 1)) ** 2)
    return np.convolve(x, ker, mode="same")


def find_offset(ours: Chart, ref: Chart) -> float:
    """Shift (ms) that best lines the reference onsets up with ours."""
    a, b = _notes(ours), _notes(ref)
    if not a or not b:
        return 0.0
    t0 = min(a[0].start_ms, b[0].start_ms) - SEARCH_MS
    t1 = max(a[-1].end_ms, b[-1].end_ms) + SEARCH_MS
    n = int((t1 - t0) / GRID_MS) + 1
    xa, xb = _onsets(a, t0, n), _onsets(b, t0, n)
    size = 1 << int(np.ceil(np.log2(2 * n)))
    corr = np.fft.irfft(np.fft.rfft(xa, size) * np.conj(np.fft.rfft(xb, size)), size)
    lags = np.concatenate([np.arange(0, size // 2), np.arange(-size // 2, 0)])
    keep = np.abs(lags) * GRID_MS <= SEARCH_MS
    best = lags[keep][int(np.argmax(corr[keep]))]
    return float(best * GRID_MS)


def compare(ours: Chart, ref: Chart, offset_ms: float | None = None) -> CompareReport:
    off = find_offset(ours, ref) if offset_ms is None else float(offset_ms)
    a = _notes(ours)
    starts = np.array([n.start_ms for n in a]) if a else np.zeros(0)
    ends = np.array([n.end_ms for n in a]) if a else np.zeros(0)
    used = np.zeros(len(a), dtype=bool)
    pairs: list[tuple[Note, Note | None]] = []
    for r in _notes(ref):
        rs, re_ = r.start_ms + off, r.end_ms + off
        ov = np.minimum(ends, re_) - np.maximum(starts, rs)
        j = int(np.argmax(ov)) if ov.size else -1
        if j >= 0 and ov[j] >= MIN_OVERLAP * max(1.0, re_ - rs):
            used[j] = True
            pairs.append((r, a[j]))
        else:
            pairs.append((r, None))
    diffs = Counter((o.midi - r.midi) % 12 for r, o in pairs if o is not None)
    key = diffs.most_common(1)[0][0] if diffs else 0
    key = key - 12 if key > 6 else key

    def right(r, o):
        return o is not None and (o.midi - r.midi - key) % 12 == 0

    lines: list[LineCompare] = []
    idx_of = {id(n): i for i, p in enumerate(ref.phrases) for n in p.notes}
    by_line: dict[int, list[tuple[Note, Note | None]]] = {}
    for r, o in pairs:
        by_line.setdefault(idx_of[id(r)], []).append((r, o))
    for i, prs in sorted(by_line.items()):
        ph = ref.phrases[i]
        on = [o.start_ms - (r.start_ms + off) for r, o in prs if o is not None]
        lines.append(LineCompare(
            i, ph.start_ms + off, " ".join("".join(n.text for n in ph.notes).replace("~", "").split()),
            len(prs), sum(o is not None for _r, o in prs), sum(right(r, o) for r, o in prs),
            float(np.median(on)) if on else None))
    on_all = [o.start_ms - (r.start_ms + off) for r, o in pairs if o is not None]
    return CompareReport(
        offset_ms=off, key_shift=int(key), n_ref=len(pairs),
        found=sum(o is not None for _r, o in pairs),
        right_note=sum(right(r, o) for r, o in pairs),
        extra=int((~used).sum()), onset_ms=float(np.median(on_all)) if on_all else None,
        lines=lines)
