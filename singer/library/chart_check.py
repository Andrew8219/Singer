"""Does the chart's text match what is actually sung? (2026-09-27)

Every song imported by UltraSinger keeps its speech-recognition chart
("<name>.ultrasinger.bak") next to the lyrics-based one (tools/
lyrics_chart.py).  The recognizer does not know the lyrics — it writes
what it heard, with times.  Comparing, line by line, the chart's words
with the words heard during that line finds the places where the lyrics
file says something else than the recording (another version of the
song, a skipped or repeated line, an ad-lib), which is where the blocks
"do not match the words" (user, "Хватит").

Qt-free; the song screen's "Проверка чарта" dialog and the lyrics_chart
report both use it.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from pathlib import Path

from singer.chart.model import Chart

#: Heard words that count for a line: this much before/after it.
MARGIN_MS = 350.0
#: Line text vs heard words: below this share of matched words it differs.
DIFFERS_BELOW = 0.5
#: Two words match when their letters are this similar ("щас" ~ "сейчас" not).
WORD_MATCH = 0.72

OK, DIFFERS, UNHEARD = "ok", "differs", "unheard"


@dataclass(frozen=True)
class HeardWord:
    text: str
    start_ms: float


@dataclass(frozen=True)
class LineCheck:
    phrase_index: int
    start_ms: float
    end_ms: float
    text: str            # the chart's line
    heard: str           # what the recognizer wrote during it
    match: float         # share of the line's words found among the heard ones
    verdict: str         # OK | DIFFERS | UNHEARD


def norm_word(word: str) -> str:
    w = word.lower().replace("ё", "е")
    return re.sub(r"[^0-9a-zа-я]", "", w)


def words_of(text: str) -> list[str]:
    return [w for w in (norm_word(x) for x in text.replace("~", " ").split()) if w]


def heard_words(asr_chart_path: Path) -> list[HeardWord]:
    """Words of an UltraSinger chart with their start times.

    UltraSinger ends a word with a TRAILING space on its last syllable;
    UltraStar charts in general start a word with a LEADING space — both
    are handled.  '~' notes continue the previous syllable.
    """
    text = Path(asr_chart_path).read_text(encoding="utf-8-sig", errors="replace")
    bpm = gap = None
    out: list[HeardWord] = []
    cur, start = "", None

    def flush():
        nonlocal cur, start
        if norm_word(cur):
            out.append(HeardWord(cur.strip(), float(start)))
        cur, start = "", None

    for line in text.splitlines():
        if line.startswith("#"):
            key, _, val = line[1:].partition(":")
            key = key.strip().upper()
            if key == "BPM":
                bpm = float(val.strip().replace(",", "."))
            elif key == "GAP":
                gap = float(val.strip().replace(",", "."))
            continue
        if line[:1] in (":", "*", "F", "R", "G") and len(line) > 2:
            parts = line.split(" ", 4)
            if len(parts) < 4 or bpm is None:
                continue
            syl = parts[4] if len(parts) > 4 else ""
            t = (gap or 0.0) + int(parts[1]) * 60000.0 / (bpm * 4.0)
            if syl.startswith(" ") and cur:
                flush()
            if start is None:
                start = t
            if syl.strip() != "~":
                cur += syl.strip().lstrip("~")
            if syl.endswith(" "):
                flush()
        elif line.startswith(("-", "E")):
            flush()
    flush()
    return out


def _match_share(line_words: list[str], heard: list[str]) -> float:
    if not line_words:
        return 1.0
    pool = list(heard)
    hit = 0
    for w in line_words:
        m = difflib.get_close_matches(w, pool, n=1, cutoff=WORD_MATCH)
        if m:
            hit += 1
            pool.remove(m[0])
    return hit / len(line_words)


def check_lines(chart: Chart, heard: list[HeardWord]) -> list[LineCheck]:
    """One verdict per chart line (phrase with text)."""
    out: list[LineCheck] = []
    for i, ph in enumerate(chart.phrases):
        text = " ".join("".join(n.text for n in ph.notes).replace("~", "").split())
        lw = words_of(text)
        if not lw:
            continue
        near = [h for h in heard if ph.start_ms - MARGIN_MS <= h.start_ms <= ph.end_ms + MARGIN_MS]
        hw = [norm_word(h.text) for h in near]
        hw = [w for w in hw if w]
        share = _match_share(lw, hw)
        if not hw:
            verdict = UNHEARD
        elif share < DIFFERS_BELOW and len(hw) >= 2:
            verdict = DIFFERS
        else:
            verdict = OK
        out.append(LineCheck(i, ph.start_ms, ph.end_ms, text,
                             " ".join(h.text for h in near), round(share, 2), verdict))
    return out


def asr_chart_for(chart_path: Path) -> Path | None:
    """The recognizer's chart kept next to a lyrics-based one, if any."""
    p = Path(chart_path)
    base = re.sub(r"\s*\(плюс\)$", "", p.stem)
    for cand in (p.with_name(f"{base}.ultrasinger.bak"), p.with_name(f"{p.stem}.ultrasinger.bak")):
        if cand.is_file():
            return cand
    return None
