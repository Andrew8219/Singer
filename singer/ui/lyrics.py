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

import math

from bisect import bisect_right
from collections.abc import Callable, Sequence
from dataclasses import replace

from singer.chart.model import Phrase

# The upcoming line lights up this early so the singer can read ahead.
LEAD_IN_MS = 400.0

# Current line size range (pt).  Long lines shrink to the minimum, then
# wrap onto two visual lines instead of being clipped.
LINE_FONT_PT = 22
LINE_FONT_MIN_PT = 14
NEXT_FONT_PT = 16

# Display line splitting (2026-09-24).  Auto-generated charts (UltraSinger)
# put 20-60 syllables in one phrase — a whole verse — so the karaoke line
# stayed the same for 15-20 s.  A shown line now ends at a word start once
# it would pass this many characters, or after a pause this long.
DISPLAY_MAX_CHARS = 42
DISPLAY_BREAK_GAP_MS = 1200.0


def clean_syllable(text: str) -> str:
    """Syllable as shown: without the '~' melisma/continuation marker.

    UltraSinger writes '~' for a note that holds or bends the previous
    syllable ("Го~~ри" = "Го", "~", "~", "ри"); UltraStar itself also uses
    it that way.  It is timing, not text — the line should read "Гори".
    """
    return text.replace("~", "")


def display_phrases(
    phrases: Sequence[Phrase],
    max_chars: int = DISPLAY_MAX_CHARS,
    break_gap_ms: float = DISPLAY_BREAK_GAP_MS,
) -> list[Phrase]:
    """Lines to SHOW: '~' removed, over-long phrases cut at word starts.

    Display only — the chart phrases (and the scorer's phrase windows and
    octave normalizer) are untouched.  A cut happens only where a new word
    starts (a syllable with a leading space), so words are never split;
    lines never merge across chart phrases.  Notes keep their timing, so
    phrase_fill still follows the singing syllable by syllable.
    """
    out: list[Phrase] = []
    for p in phrases:
        cur: list = []
        chars = 0
        for n in p.notes:
            cn = replace(n, text=clean_syllable(n.text))
            # UltraStar marks the word gap as a LEADING space (Req 1.5);
            # UltraSinger writes it as a TRAILING space on the previous
            # syllable.  Either way a new word starts here.
            word_start = cn.text.startswith(" ") or bool(cur and cur[-1].text.endswith(" "))
            if cur and word_start:
                gap = n.start_ms - cur[-1].end_ms
                if chars + len(cn.text) > max_chars or gap >= break_gap_ms:
                    out.append(Phrase(notes=cur, start_ms=cur[0].start_ms,
                                      end_ms=cur[-1].end_ms))
                    cur, chars = [], 0
            if not cur and cn.text.startswith(" "):
                cn = replace(cn, text=cn.text.lstrip(" "))
            cur.append(cn)
            chars += len(cn.text)
        if cur:
            out.append(Phrase(notes=cur, start_ms=cur[0].start_ms, end_ms=cur[-1].end_ms))
    return out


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


#: A finished line stays in its slot this long, so the wipe is seen to end.
SLOT_HOLD_MS = 300.0
#: After a pause this long the next line gets a 3-2-1 countdown.
COUNTDOWN_GAP_MS = 3000.0
COUNTDOWN_MS = 3000.0


def karaoke_slots(
    phrases: Sequence[Phrase], now_ms: float, hold_ms: float = SLOT_HOLD_MS,
) -> tuple[Phrase | None, Phrase | None, int | None, int | None]:
    """Classic two-row karaoke (user 2026-09-27: "the text should be visible
    in two rows in advance, to follow it and get ready").

    Returns ``(top, bottom, active_slot, active_index)``.  Line ``i`` always
    lives in slot ``i % 2`` (0 = top, 1 = bottom), so a line never jumps
    between rows.  The *active* line is the first one not yet finished
    (end + ``hold_ms`` still ahead) — being sung, or the next to sing;
    the other slot shows the line after it.  When the active line ends,
    its row is refilled with the line after next: the upcoming line is
    readable a whole line ahead, and during an instrumental break both
    rows already show what comes next.  After the last line both slots
    keep the final two lines, nothing active.
    """
    scored = [p for p in phrases if p.text.strip()]
    if not scored:
        return None, None, None, None
    c = next((i for i, p in enumerate(scored) if p.end_ms + hold_ms > now_ms), None)
    if c is None:                       # song over: the last lines stay
        last = len(scored) - 1
        pair = {last % 2: scored[last]}
        if last >= 1:
            pair[(last - 1) % 2] = scored[last - 1]
        return pair.get(0), pair.get(1), None, None
    slots: dict[int, Phrase] = {c % 2: scored[c]}
    if c + 1 < len(scored):
        slots[(c + 1) % 2] = scored[c + 1]
    return slots.get(0), slots.get(1), c % 2, c


def countdown(phrases: Sequence[Phrase], index: int | None, now_ms: float,
              gap_ms: float = COUNTDOWN_GAP_MS, span_ms: float = COUNTDOWN_MS) -> int:
    """Dots of the 3-2-1 countdown before line ``index`` (0 = none).

    Only after a pause of ``gap_ms`` or more (or before the first line),
    during the last ``span_ms`` before the line starts."""
    scored = [p for p in phrases if p.text.strip()]
    if index is None or not 0 <= index < len(scored):
        return 0
    start = scored[index].start_ms
    prev_end = scored[index - 1].end_ms if index > 0 else float("-inf")
    left = start - now_ms
    if start - prev_end < gap_ms or left <= 0 or left > span_ms:
        return 0
    return min(3, int(math.ceil(left / (span_ms / 3.0))))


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



def phrase_words(phrase: Phrase) -> list[tuple[str, list]]:
    """The line as words: ``[(word text, its notes)]``, spaces stripped.

    A word starts at a syllable with a leading space (UltraStar, Req 1.5)
    or after one with a trailing space (UltraSinger); notes without text
    (pure timing) stay with the word they belong to.
    """
    words: list[tuple[str, list]] = []
    for n in phrase.notes:
        text = n.text
        starts = text.startswith(" ") or (words and words[-1][0].endswith(" "))
        if not words or (starts and text.strip()):
            words.append([text, [n]])
        else:
            words[-1][0] += text
            words[-1][1].append(n)
    return [(w.strip(), notes) for w, notes in words if w.strip()]


def word_progress(phrase: Phrase, now_ms: float) -> list[tuple[str, float]]:
    """``[(word, fill 0..1)]`` for the song screen's per-word underline.

    Same rule as :func:`phrase_fill`, applied inside each word: finished
    syllables count whole, the sounding one by elapsed time.  Monotonic in
    ``now_ms``; a word is 1.0 once its last syllable has ended.
    """
    out: list[tuple[str, float]] = []
    for word, notes in phrase_words(phrase):
        sub = Phrase(notes=notes, start_ms=notes[0].start_ms, end_ms=notes[-1].end_ms)
        out.append((word, phrase_fill(sub, now_ms)))
    return out


def sung_width_px(text: str, sung_chars: float, measure) -> float:
    """Pixel width of the sung part of ``text`` (karaoke wipe boundary).

    ``sung_chars`` counts characters (see :func:`phrase_fill`); the pixel
    boundary is the measured advance of the whole sung characters plus the
    interpolated share of the one being sung.  Proportional fonts make
    "fraction of characters x line width" wrong by up to a letter or two
    ("ш" vs "i"), so the wipe used to run ahead of or behind the voice.
    """
    n = len(text)
    if n == 0 or sung_chars <= 0.0:
        return 0.0
    if sung_chars >= n:
        return float(measure(text))
    k = int(math.floor(sung_chars))
    left = float(measure(text[:k])) if k else 0.0
    right = float(measure(text[:k + 1]))
    return left + (sung_chars - k) * (right - left)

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
