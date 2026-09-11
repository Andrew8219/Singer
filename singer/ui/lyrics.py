"""Karaoke lyric lines for task 18.2 (Qt-free).

The piano roll used to draw every syllable as its own time-positioned
cell, which reads badly while singing.  This module answers three
questions for the widget, with no Qt dependency so the suite stays
display-free:

* which phrase is the *current* line and which is the *next* one
  (:func:`lyric_lines`),
* how much of the current line is already sung (:func:`phrase_fill`),
* how to fit a long line on screen (:func:`layout_lyric_lines`).

A "line" is a chart :class:`Phrase`; its :attr:`text` already
concatenates syllables with ``"".join`` because UltraStar stores the
word gap as a *leading* space on the following syllable (Req 1.5).
Joining with ``" "`` here would double every gap — the regression test
pins a real chart against that.

Syllable timing still comes from the notes (the scorer needs them);
only the presentation changes.  Everything here is O(phrases) setup
plus O(notes-in-phrase) per call — never O(history), so the 24-second
freeze fix stays fixed.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Sequence

from singer.chart.model import Phrase

# The upcoming line lights up this early so the singer can read ahead.
LEAD_IN_MS = 400.0

# Current line size range (pt).  Long lines shrink to the minimum, then
# wrap onto two visual lines instead of being clipped.
LINE_FONT_PT = 22
LINE_FONT_MIN_PT = 14
NEXT_FONT_PT = 16


def lyric_lines(
    phrases: Sequence[Phrase], now_ms: float
) -> tuple[Phrase | None, Phrase | None]:
    """Return ``(current, next)`` lyric lines for ``now_ms``.

    * Inside a phrase: it is the current line.
    * Up to ``LEAD_IN_MS`` before a phrase starts: it already becomes the
      current line (preview highlight), so the singer reads ahead.
    * In a gap past the lead window: the last ended phrase stays current
      (fully sung); before the first phrase: ``(None, first)``.
    * Phrases with empty/blank text are skipped — they carry no line.

    ``phrases`` must be sorted by ``start_ms`` (as
    :class:`PianoRollGeometry` keeps them).
    """
    scored = [p for p in phrases if p.text.strip()]
    if not scored:
        return None, None
    starts = [p.start_ms for p in scored]
    i = bisect_right(starts, now_ms) - 1
    nxt = i + 1
    if i >= 0 and scored[i].start_ms <= now_ms <= scored[i].end_ms:
        cur = i
    elif 0 <= nxt < len(scored) and scored[nxt].start_ms - now_ms <= LEAD_IN_MS:
        cur = nxt
    elif i >= 0:
        cur = i
    else:
        return None, scored[0]
    following = cur + 1
    return scored[cur], scored[following] if following < len(scored) else None


def phrase_fill(phrase: Phrase, now_ms: float) -> float:
    """Fraction of the line's characters already sung, in ``[0.0, 1.0]``.

    Whole notes ending before ``now_ms`` contribute all their characters;
    the note sounding at ``now_ms`` contributes a time-interpolated share;
    the rest contributes nothing.  Monotonic in ``now_ms`` by construction
    (each note's share only grows) and exactly ``1.0`` once the phrase has
    ended.  Notes without text (timing gaps) advance time but add no
    characters, so the fill can pause in a gap — still monotonic.
    """
    notes = [n for n in phrase.notes if n.text]
    if not notes:
        return 1.0 if now_ms >= phrase.end_ms else 0.0
    total = sum(len(n.text) for n in notes)
    if total <= 0:
        return 1.0 if now_ms >= phrase.end_ms else 0.0
    if now_ms <= notes[0].start_ms:
        return 0.0
    sung = 0.0
    for n in notes:
        if now_ms >= n.end_ms:
            sung += len(n.text)
        elif now_ms > n.start_ms:
            span = n.end_ms - n.start_ms
            frac = (now_ms - n.start_ms) / span if span > 0 else 1.0
            sung += frac * len(n.text)
            break
        else:
            break
    return min(1.0, max(0.0, sung / total))


def split_visual_lines(text: str) -> list[str]:
    """Split a too-wide line into two visual lines at a word boundary.

    Splits at the space nearest the middle so both halves are roughly
    equal; the split space itself is dropped (it was only a separator).
    A single word with no spaces cannot be split — it is returned as-is
    and may overflow rather than be clipped.
    """
    if " " not in text.strip():
        return [text]
    words = text.split(" ")
    total = sum(len(w) for w in words)
    best, best_cost, acc = 1, None, 0
    for k in range(1, len(words)):
        acc += len(words[k - 1])
        cost = abs(acc - (total - acc))
        if best_cost is None or cost < best_cost:
            best, best_cost = k, cost
    first = " ".join(words[:best]).rstrip()
    second = " ".join(words[best:]).lstrip()
    return [first, second] if second else [first]


def layout_lyric_lines(
    text: str,
    max_width_px: float,
    measure: Callable[[str, int], float],
    *,
    top_pt: int = LINE_FONT_PT,
    min_pt: int = LINE_FONT_MIN_PT,
) -> tuple[list[str], int]:
    """Fit ``text`` into ``max_width_px``: shrink, then wrap.

    Tries ``top_pt`` down to ``min_pt``; the first size where the whole
    line fits wins.  Otherwise splits into two visual lines (see
    :func:`split_visual_lines`) at ``min_pt`` — never clipped.
    ``measure`` maps ``(text, point_size)`` to pixels, so tests inject a
    fake and the widget passes real ``QFontMetrics``.
    """
    for pt in range(top_pt, min_pt - 1, -1):
        if measure(text, pt) <= max_width_px:
            return [text], pt
    return split_visual_lines(text), min_pt
