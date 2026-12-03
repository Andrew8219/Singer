#!/usr/bin/env python3
"""Rebuild a song's chart from the user's own lyrics (2026-09-24).

Why: UltraSinger (WhisperX) did not hear whole lines of many songs — e.g.
"Егор Натс - Мой друг" had sung vocals with no notes at 48-66, 76-89 and
136-158 s — and wrote garbled words, "~" fillers and verse-long lines.
With the real lyrics the words no longer have to be guessed, only placed
in time, which is a much easier and more reliable problem.

Pipeline for one song folder Songs/<Artist - Title>/:
  1. vocal = plus - minus   (the "(плюс, с вокалом)" original minus the
     Demucs instrumental; sample-aligned, checked by cross-correlation)
  2. CTC character posteriors of the vocal with the same wav2vec2 model
     WhisperX uses (tools/UltraSinger/ctc_emissions.py, UltraSinger venv)
  3. CTC Viterbi forced alignment of the WHOLE lyrics over the whole song
     (numpy, here) -> a time for every character
  4. words -> Russian syllables; each syllable starts at its first
     character's frame; the last one runs while the voice keeps sounding
  5. pitch of every syllable = median YIN pitch of the vocal inside it;
     syllables with little voicing become freestyle (F, not scored)
  6. lyric lines -> chart lines; octave outliers folded (clean_chart_pitches)
  7. write "<name>.txt" (minus) and "<name> (плюс).txt"; the previous
     charts are kept as "<name>.ultrasinger.bak" / "... (плюс).ultrasinger.bak"
     (--restore puts them back)

A quality report compares the old and new chart against the vocal: share
of sung time covered by notes, share of note time actually sung, words
that got a time from the audio, and lines whose alignment looks weak.

Lyrics: Songs/lyrics/<Artist - Title>.txt (UTF-8), one sung line per line;
[Куплет]/[Припев] labels and blank lines are skipped; repeats must be
written out as sung.  Backing vocals in parentheses ("Хватит (Хватит)")
are left out (--keep-backing keeps them); English words are aligned by
their sound spelled in Cyrillic and shown as written.  A lyric line that is not sung at all (lyrics sites
often list a chorus line more times than the recording has it) is found
by the aligner and left out of the chart; the report lists such lines.

Run from the repo root with Singer's venv:
    .venv\\Scripts\\python.exe tools\\lyrics_chart.py "Егор Натс - Мой друг"
    .venv\\Scripts\\python.exe tools\\lyrics_chart.py --all
    .venv\\Scripts\\python.exe tools\\lyrics_chart.py "Егор Натс - Мой друг" --restore
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

SR = 16000
BPM = 1500.0            # UltraStar beat = 60000 / (BPM * 4) = 10 ms
BEAT_MS = 60000.0 / (BPM * 4.0)
VOWELS = set("аеёиоуыэюяaeiouy")
SOFT = set("ьъй")
MIN_VOICED_SHARE = 0.25  # below this a syllable is freestyle (not scored)
TAIL_SILENCE_MS = 120.0  # a word's last syllable ends after this much silence
WEAK_LINE_LOGPROB = -4.0  # mean log posterior of a line's chars below this = weak
# Cost (log prob) of declaring a lyric line "not sung".  Skipping a line
# that IS sung costs far more (its ~100+ voiced frames must then be blank),
# so this only decides the near-ties; it keeps the aligner from dropping a
# line just because the model heard it poorly.
LINE_SKIP_PENALTY = -40.0
# A line the model could not hear is still charted when the vocal in its gap
# has at least this share of the voiced time such a line normally takes
# (quiet / breathy / echoed repeats: the voice is there, the letters are not).
VOICE_FILL_MIN_SHARE = 0.6
VOICE_MIN_SEGMENT_MS = 120.0


# ---------------------------------------------------------------------------
# Lyrics text
# ---------------------------------------------------------------------------

#: Backing vocals / echoes in parentheses ("Хватит (Хватит)"): the lead
#: does not sing them, karaoke charts leave them out (user 2026-09-27:
#: "the text does not match the blocks").  --keep-backing keeps them.
BACKING_RE = re.compile(r"\([^()]*\)")


def parse_lyrics(text: str, keep_backing: bool = False) -> list[list[str]]:
    """Sung lines as lists of words; labels, blank lines and '(x2)' dropped;
    backing vocals in parentheses dropped unless ``keep_backing``."""
    lines: list[list[str]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            continue
        if line.endswith(":") and len(line.split()) <= 3:  # "Припев:"
            continue
        line = re.sub(r"\((?:x|х|×)\s*\d+\)|(?:x|х|×)\s*\d+\s*$", "", line, flags=re.I).strip()
        if not keep_backing:
            line = BACKING_RE.sub(" ", line).strip()
        words = [w for w in line.split() if re.search(r"\w", w)]
        if words:
            lines.append(words)
    return lines


# ---- English words in Russian songs ("One, two, three, four") -------------
# The Russian wav2vec2 vocabulary has no Latin letters: a Latin word had no
# characters to align, got a time by interpolation only, and a Latin-only
# line was placed blind (user 2026-09-27, "Хватит").  For ALIGNMENT such a
# word is spelled the way it sounds in Cyrillic; the chart shows it as
# written.

LATIN_WORDS = {
    "one": "уан", "two": "ту", "three": "фри", "four": "фор", "five": "файв",
    "six": "сикс", "seven": "севен", "eight": "эйт", "nine": "найн", "ten": "тен",
    "yeah": "е", "yes": "ес", "no": "ноу", "oh": "оу", "ooh": "у", "hey": "хей",
    "baby": "бейби", "love": "лав", "luv": "лав", "you": "ю", "u": "ю", "i": "ай",
    "me": "ми", "my": "май", "go": "гоу", "ok": "окей", "okay": "окей",
    "the": "зе", "is": "из", "it": "ит", "and": "энд", "on": "он", "come": "кам",
    "girl": "гёрл", "boy": "бой", "party": "пати", "bye": "бай", "hello": "хелоу",
    "what": "уот", "why": "уай", "crazy": "крейзи", "money": "мани", "dance": "дэнс",
    "night": "найт", "fire": "файер", "all": "олл", "right": "райт", "stop": "стоп",
    "forever": "форевер", "never": "невер", "together": "тугезер", "alone": "элоун",
    "sorry": "сорри", "please": "плиз", "star": "стар", "feat": "фит", "lsd": "элэсди",
    "let's": "летс", "lets": "летс", "don't": "донт", "dont": "донт", "we": "уи",
    "be": "би", "so": "соу", "just": "джаст", "life": "лайф", "like": "лайк",
    "want": "уонт", "need": "нид", "feel": "фил", "time": "тайм", "your": "ёр",
}
_LATIN_DIGRAPHS = (("tion", "шн"), ("sh", "ш"), ("ch", "ч"), ("th", "з"), ("ph", "ф"),
                   ("oo", "у"), ("ee", "и"), ("ea", "и"), ("ou", "ау"), ("ow", "оу"),
                   ("ay", "ей"), ("ck", "к"), ("qu", "кв"), ("wh", "у"))
_LATIN_LETTERS = dict(zip("abcdefghijklmnopqrstuvwxyz",
                          ["а", "б", "к", "д", "е", "ф", "г", "х", "и", "дж", "к", "л", "м",
                           "н", "о", "п", "к", "р", "с", "т", "у", "в", "у", "кс", "и", "з"]))


def has_latin(word: str) -> bool:
    return re.search(r"[A-Za-z]", word) is not None


def latin_to_cyrillic(word: str) -> str:
    """How an English word sounds, in Cyrillic (alignment only; rough)."""
    w = re.sub(r"[^a-z']", "", word.lower())
    if w in LATIN_WORDS:
        return LATIN_WORDS[w]
    w = w.replace("'", "")
    if len(w) > 3 and w.endswith("e") and w[-2] not in "aeiouy":
        w = w[:-1]                      # silent final e: "come", "dance"
    out, i = [], 0
    while i < len(w):
        for dg, cy in _LATIN_DIGRAPHS:
            if w.startswith(dg, i):
                out.append(cy)
                i += len(dg)
                break
        else:
            out.append(_LATIN_LETTERS.get(w[i], ""))
            i += 1
    return "".join(out)


def latin_syllables(word: str) -> list[str]:
    """Split an English word at its vowel groups, keeping every char
    ("forever" -> fo|re|ver)."""
    low = word.lower()
    groups: list[tuple[int, int]] = []
    i = 0
    while i < len(low):
        if low[i] in "aeiouy" and not (low[i] == "y" and i == 0):
            j = i
            while j < len(low) and low[j] in "aeiouy":
                j += 1
            groups.append((i, j))
            i = j
        else:
            i += 1
    letters = [k for k, ch in enumerate(low) if ch.isalpha()]
    if (len(groups) > 1 and letters and groups[-1] == (letters[-1], letters[-1] + 1)
            and low[letters[-1]] == "e"):
        groups.pop()                     # silent final e
    if len(groups) <= 1:
        return [word]
    cuts = []
    for (_a0, a1), (b0, _b1) in zip(groups, groups[1:]):
        cons = [k for k in range(a1, b0) if low[k].isalpha()]
        cut = b0 if not cons else (cons[0] if len(cons) == 1 else cons[1])
        if cut > (cuts[-1] if cuts else 0):
            cuts.append(cut)
    parts, prev = [], 0
    for c in cuts:
        parts.append(word[prev:c])
        prev = c
    parts.append(word[prev:])
    return [p for p in parts if p]


def normalize_word(word: str, vocab: set[str]) -> str:
    """Characters of ``word`` the alignment model knows (lowercase); an
    English word is spelled as it sounds when the model has no Latin."""
    w = word.lower()
    if has_latin(w) and "a" not in vocab:
        w = latin_to_cyrillic(w)
    if "ё" not in vocab:
        w = w.replace("ё", "е")
    return "".join(ch for ch in w if ch in vocab and ch not in ("|", " "))


def syllables(word: str) -> list[str]:
    """Split a word into syllables (one vowel each), keeping every char.

    Between two vowels: no consonant -> split before the 2nd vowel; one
    consonant -> it starts the next syllable; two or more -> the first
    stays with the previous syllable.  ь/ъ/й always stay with the
    preceding syllable.  Punctuation rides along with its neighbours.
    """
    if has_latin(word):
        return latin_syllables(word)
    low = word.lower()
    vpos = [i for i, ch in enumerate(low) if ch in VOWELS]
    if len(vpos) <= 1:
        return [word]
    cuts = []
    for a, b in zip(vpos, vpos[1:]):
        cons = [i for i in range(a + 1, b) if low[i].isalpha()]
        if not cons:
            cut = b
        elif len(cons) == 1:
            cut = cons[0]
        else:
            cut = cons[1]
        while cut < b and low[cut] in SOFT:
            cut += 1
        if cut > (cuts[-1] if cuts else 0):
            cuts.append(cut)
    parts, prev = [], 0
    for c in cuts:
        parts.append(word[prev:c])
        prev = c
    parts.append(word[prev:])
    return [p for p in parts if p]


# ---------------------------------------------------------------------------
# CTC forced alignment (numpy)
# ---------------------------------------------------------------------------

def ctc_align(log_probs: np.ndarray, targets: list[int], blank: int,
              line_of: list[int] | None = None,
              skip_penalty: float = LINE_SKIP_PENALTY,
              keep_lines: set[int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Viterbi CTC alignment of ``targets`` over all frames.

    Returns (first_frame, last_frame) per target token; -1 for tokens of a
    skipped line.  States alternate blank / token (S = 2L + 1); a token may
    repeat over frames, blanks may be skipped between different tokens, as
    in standard CTC.

    ``line_of`` (line number per token, non-decreasing; separators between
    lines may carry either neighbour's number) enables LINE SKIPPING: from
    the blank after a line the path may jump straight to the blank before
    any later line, paying ``skip_penalty`` per skipped line.  Leading and
    trailing lines can be skipped too.  Without it a lyric line that is
    not in the recording gets squeezed between its neighbours and drags
    them out of place (seen on real lyrics, 2026-09-24).  Lines in
    ``keep_lines`` may not be skipped.
    """
    T, _V = log_probs.shape
    L = len(targets)
    if L == 0:
        return np.zeros(0, int), np.zeros(0, int)
    S = 2 * L + 1
    labels = np.full(S, blank, dtype=np.int64)
    labels[1::2] = targets
    allow_skip = np.zeros(S, dtype=bool)
    allow_skip[3::2] = np.asarray(targets[1:]) != np.asarray(targets[:-1])

    # Line blocks: maximal runs of equal ``line_of`` (the caller gives the
    # separator in front of a line that line's number).  Block k = tokens
    # [lo, hi): entered at blank 2*lo, left at blank 2*hi.
    blocks: list[tuple[int, int]] = []
    if line_of is not None:
        if len(line_of) != L:
            raise ValueError("line_of must have one entry per target")
        lo = 0
        for k in range(1, L + 1):
            if k == L or line_of[k] != line_of[k - 1]:
                blocks.append((lo, k))
                lo = k
    nb = len(blocks)
    if T < (L if nb == 0 else 1):
        raise ValueError(f"audio too short for the text: {T} frames < {L} characters")
    entry = np.array([2 * lo for lo, _hi in blocks], dtype=np.int64)       # blank before block
    can_skip = [keep_lines is None or line_of[lo] not in keep_lines for lo, _hi in blocks]
    # lead[j]: blocks 0..j-1 all skippable (start there); tail[j]: blocks j.. all skippable
    lead = [all(can_skip[:j]) for j in range(nb + 1)]
    tail = [all(can_skip[j:]) for j in range(nb + 1)]
    ramp = skip_penalty * np.arange(nb + 1)

    neg = -1e30
    score = np.full(S, neg)
    score[0] = log_probs[0, labels[0]]
    score[1] = log_probs[0, labels[1]]
    for j in range(1, nb):  # start by skipping the first j blocks
        if lead[j]:
            score[entry[j]] = max(score[entry[j]], ramp[j] + log_probs[0, blank])
    back = np.zeros((T, S), dtype=np.int8)
    jump_src = np.zeros((T, max(nb, 1)), dtype=np.int32) if nb > 1 else None
    for t in range(1, T):
        c1 = np.concatenate(([neg], score[:-1]))
        c2 = np.concatenate(([neg, neg], score[:-2]))
        c2 = np.where(allow_skip, c2, neg)
        stack = np.stack([score, c1, c2])
        arg = np.argmax(stack, axis=0)
        new = stack[arg, np.arange(S)]
        if nb > 1:
            # land on entry[j] from the state before block i (i < j), skipping
            # blocks i..j-1 (all must be skippable): score[entry[i]] +
            # penalty * (j - i).  Running best over the current skippable run.
            src = score[entry] - ramp[:nb]
            best_v, best_i = neg, -1
            for i in range(nb - 1):
                if can_skip[i]:
                    if best_i < 0 or src[i] >= best_v:
                        best_v, best_i = src[i], i
                else:
                    best_v, best_i = neg, -1
                if best_i < 0:
                    continue
                j = i + 1
                cand = best_v + ramp[j]
                if cand > new[entry[j]]:
                    new[entry[j]] = cand
                    arg[entry[j]] = 3
                    jump_src[t, j] = entry[best_i]
        score = new + log_probs[t, labels]
        back[t] = arg
    # end: last states, or the blank before block j with blocks j.. skipped
    finals = [(score[S - 1], S - 1), (score[S - 2], S - 2)]
    for j in range(1, nb):
        if tail[j]:
            finals.append((score[entry[j]] + skip_penalty * (nb - j), int(entry[j])))
    s = max(finals)[1]
    path = np.empty(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s
        b = int(back[t, s])
        if b == 3:
            j = int(np.searchsorted(entry, s))
            s = int(jump_src[t, j])
        elif t > 0:
            s -= b
    first = np.full(L, -1, dtype=np.int64)
    last = np.full(L, -1, dtype=np.int64)
    for t, st in enumerate(path):
        if st % 2 == 1:
            j = st // 2
            if first[j] < 0:
                first[j] = t
            last[j] = t
    return first, last


@dataclass
class AlignedWord:
    line: int
    text: str                 # as written in the lyrics (display)
    norm: str                 # characters used for alignment
    char_ms: list[float | None] = field(default_factory=list)  # start per norm char
    start_ms: float | None = None
    end_ms: float | None = None
    logprob: float | None = None
    skipped: bool = False     # its line is not in the recording


def align_words(lines: list[list[str]], log_probs: np.ndarray, t_ms: np.ndarray,
                vocab: list[str], blank: int) -> list[AlignedWord]:
    """Place every lyric word (and its characters) in time."""
    vocab_set = set(vocab)
    index = {ch: i for i, ch in enumerate(vocab) if ch}
    sep = index.get("|")
    words: list[AlignedWord] = []
    targets: list[int] = []
    owner: list[tuple[int, int]] = []  # (word index, char index) per target
    line_of: list[int] = []            # lyric line per target (separator: next word's)
    for li, line in enumerate(lines):
        for w in line:
            aw = AlignedWord(line=li, text=w, norm=normalize_word(w, vocab_set))
            aw.char_ms = [None] * len(aw.norm)
            if aw.norm:
                if sep is not None and targets:
                    targets.append(sep)
                    owner.append((-1, -1))
                    line_of.append(li)
                for ci, ch in enumerate(aw.norm):
                    targets.append(index[ch])
                    owner.append((len(words), ci))
                    line_of.append(li)
            words.append(aw)
    first, last = ctc_align(log_probs, targets, blank, line_of=line_of)
    # a line whose characters got no frames was skipped as "not sung"
    placed_lines = {line_of[k] for k in range(len(targets)) if first[k] >= 0}
    aligned_lines = set(line_of)
    for aw in words:
        aw.skipped = aw.line in aligned_lines and aw.line not in placed_lines
    frame_ms = float(np.median(np.diff(t_ms))) if t_ms.size > 1 else 20.0
    per_word_lp: dict[int, list[float]] = {}
    for k, (wi, ci) in enumerate(owner):
        if wi < 0 or first[k] < 0:
            continue
        aw = words[wi]
        aw.char_ms[ci] = float(t_ms[first[k]] - frame_ms / 2)
        end = float(t_ms[last[k]] + frame_ms / 2)
        aw.start_ms = aw.char_ms[0] if aw.start_ms is None else aw.start_ms
        aw.end_ms = end if aw.end_ms is None else max(aw.end_ms, end)
        per_word_lp.setdefault(wi, []).append(float(log_probs[first[k], targets[k]]))
    for wi, lps in per_word_lp.items():
        words[wi].logprob = float(np.mean(lps))
    _interpolate_unaligned([w for w in words if not w.skipped])
    return words


def _interpolate_unaligned(words: list[AlignedWord]) -> None:
    """Words with no alignable characters (latin, digits) share the gap
    between their aligned neighbours evenly."""
    i = 0
    n = len(words)
    while i < n:
        if words[i].start_ms is not None:
            i += 1
            continue
        j = i
        while j < n and words[j].start_ms is None:
            j += 1
        left = words[i - 1].end_ms if i > 0 else None
        right = words[j].start_ms if j < n else None
        if left is None and right is None:
            return
        if left is None:
            left = max(0.0, right - 300.0 * (j - i))
        if right is None:
            right = left + 300.0 * (j - i)
        step = max(1.0, (right - left) / (j - i))
        for k in range(i, j):
            words[k].start_ms = left + step * (k - i)
            words[k].end_ms = left + step * (k - i + 1)
        i = j


# ---------------------------------------------------------------------------
# Notes
# ---------------------------------------------------------------------------

@dataclass
class Syl:
    line: int
    text: str
    start_ms: float
    end_ms: float
    word_start: bool = False
    midi: int = 60
    freestyle: bool = False


def word_syllables(words: list[AlignedWord], vocab: set[str]) -> list[Syl]:
    """Syllables with start times from their first character's frame."""
    out: list[Syl] = []
    for wi, w in enumerate(words):
        parts = syllables(w.text)
        # each syllable starts at the time of its first alignable character
        starts: list[float | None] = []
        cursor = 0
        lens = [len(normalize_word(p, vocab)) for p in parts]
        if has_latin(w.text) and sum(lens) and sum(lens) != len(w.norm):
            # English: per-syllable spellings do not add up to the word's;
            # place syllables at proportional positions of its characters
            scale = len(w.norm) / sum(lens)
            lens = [int(round(sum(lens[:i + 1]) * scale)) - int(round(sum(lens[:i]) * scale))
                    for i in range(len(lens))]
        for p, n in zip(parts, lens):
            if n and cursor < len(w.char_ms) and w.char_ms[cursor] is not None:
                starts.append(w.char_ms[cursor])
            else:
                starts.append(None)
            cursor += n
        # fill syllables without a char time evenly inside the word
        ws, we = w.start_ms, w.end_ms
        k = len(parts)
        for i in range(k):
            if starts[i] is None:
                starts[i] = ws + (we - ws) * i / k
        for i in range(1, k):  # monotonic
            starts[i] = max(starts[i], starts[i - 1] + BEAT_MS)
        next_word_start = words[wi + 1].start_ms if wi + 1 < len(words) else None
        for i, p in enumerate(parts):
            end = starts[i + 1] if i + 1 < k else max(we, starts[i] + BEAT_MS)
            if i + 1 == k and next_word_start is not None:
                end = min(end, next_word_start)
            out.append(Syl(line=w.line, text=p, start_ms=starts[i],
                           end_ms=max(end, starts[i] + BEAT_MS), word_start=(i == 0)))
    return out


def _voiced_segments(vt: np.ndarray, voiced: np.ndarray, a: float, b: float,
                     hole_ms: float = 150.0) -> list[tuple[float, float]]:
    """Voiced stretches of the vocal inside (a, b); short holes bridged."""
    step = float(np.median(np.diff(vt))) if vt.size > 1 else 10.0
    idx = np.where((vt > a) & (vt < b) & voiced)[0]
    segs: list[list[float]] = []
    for k in idx:
        t0 = float(vt[k])
        if segs and t0 - segs[-1][1] <= hole_ms:
            segs[-1][1] = t0 + step
        else:
            segs.append([t0, t0 + step])
    return [(x, y) for x, y in segs if y - x >= VOICE_MIN_SEGMENT_MS]


def voiced_seconds_per_syllable(words: list[AlignedWord], vt: np.ndarray, voiced: np.ndarray) -> float:
    """How much voiced vocal one syllable takes in this song (aligned lines)."""
    rates = []
    for li in sorted({w.line for w in words if not w.skipped}):
        ws = [w for w in words if w.line == li and not w.skipped]
        n = sum(len(syllables(w.text)) for w in ws)
        if not n or ws[0].start_ms is None:
            continue
        m = (vt >= ws[0].start_ms) & (vt < ws[-1].end_ms) & voiced
        step = float(np.median(np.diff(vt))) if vt.size > 1 else 10.0
        rates.append(m.sum() * step / 1000.0 / n)
    return float(np.median(rates)) if rates else 0.2


def voice_fill(words: list[AlignedWord], vt: np.ndarray, voiced: np.ndarray,
               sec_per_syl: float, kept: list[Syl] | None = None) -> tuple[list[Syl], list[int]]:
    """Chart skipped lines that ARE sung, from the voicing alone.

    The line skip is right for lines the singer does not sing, but a line
    sung quietly or through an effect is also skipped: the model hears no
    letters, yet the vocal track is voiced there (real case: repeats of the
    chorus line after 75 s in "Мой друг").  For each run of skipped lines
    whose gap holds enough voiced vocal, its syllables are laid over the
    voiced stretches in order, each getting an equal share of voiced time.
    ``kept``: the charted syllables with their tails already extended;
    the gap starts after them (a held vowel is not the next line).
    Returns (syllables, 0-based lines filled).
    """
    lines = sorted({w.line for w in words})
    skipped = {w.line for w in words if w.skipped}
    out: list[Syl] = []
    filled: list[int] = []
    i = 0
    while i < len(lines):
        if lines[i] not in skipped:
            i += 1
            continue
        j = i
        while j < len(lines) and lines[j] in skipped:
            j += 1
        run = lines[i:j]
        if kept is not None:
            before = [x.end_ms for x in kept if x.line < run[0]]
            after = [x.start_ms for x in kept if x.line > run[-1]]
        else:
            before = [w.end_ms for w in words if w.line < run[0] and not w.skipped and w.end_ms is not None]
            after = [w.start_ms for w in words if w.line > run[-1] and not w.skipped and w.start_ms is not None]
        a = max(before) if before else float(vt[0]) - 1.0
        b = min(after) if after else float(vt[-1]) + 1.0
        segs = _voiced_segments(vt, voiced, a, b)
        total = sum(y - x for x, y in segs)
        parts = []  # (line, text, word_start)
        for w in words:
            if w.line in run:
                for k, sy in enumerate(syllables(w.text)):
                    parts.append((w.line, sy, k == 0))  # chart_text adds word gaps
        n = len(parts)
        if n and total / 1000.0 >= VOICE_FILL_MIN_SHARE * sec_per_syl * n and total / n >= 2 * BEAT_MS:
            bounds = np.cumsum([0.0] + [y - x for x, y in segs])

            def at(pos: float) -> tuple[int, float]:
                k = int(np.clip(np.searchsorted(bounds, pos, side="right") - 1, 0, len(segs) - 1))
                return k, segs[k][0] + (pos - bounds[k])

            share = total / n
            for k, (li, text, ws) in enumerate(parts):
                k0, t0 = at(k * share)
                k1, t1 = at((k + 1) * share - 1e-6)
                if k1 != k0:  # piece crosses a silence: keep its bigger side
                    if segs[k0][1] - t0 >= t1 - segs[k1][0]:
                        t1 = segs[k0][1]
                    else:
                        t0 = segs[k1][0]
                out.append(Syl(line=li, text=text, start_ms=t0,
                               end_ms=max(t1, t0 + BEAT_MS), word_start=ws))
            filled += run
        i = j
    return out, filled


def extend_tails(syls: list[Syl], vt: np.ndarray, voiced: np.ndarray) -> None:
    """Let the last syllable of each word run while the voice sounds.

    CTC marks where a character STARTS; a held vowel after it is mostly
    'blank'.  Extend up to the next syllable, stopping at the first
    TAIL_SILENCE_MS of unvoiced audio.
    """
    for i, s in enumerate(syls):
        limit = syls[i + 1].start_ms if i + 1 < len(syls) else s.end_ms + 3000.0
        if s.end_ms >= limit:
            s.end_ms = limit
            continue
        j = int(np.searchsorted(vt, s.end_ms))
        silent_since = None
        end = s.end_ms
        while j < vt.size and vt[j] < limit:
            if voiced[j]:
                end = vt[j]
                silent_since = None
            else:
                silent_since = vt[j] if silent_since is None else silent_since
                if vt[j] - silent_since >= TAIL_SILENCE_MS:
                    break
            j += 1
        s.end_ms = min(max(s.end_ms, end), limit)


def assign_pitch(syls: list[Syl], vt: np.ndarray, vmidi: np.ndarray, voiced: np.ndarray) -> None:
    prev = 60
    for s in syls:
        m = (vt >= s.start_ms) & (vt < s.end_ms)
        n = int(m.sum())
        good = m & voiced
        if n and good.sum() / n >= MIN_VOICED_SHARE:
            s.midi = int(round(float(np.median(vmidi[good]))))
            s.freestyle = False
        else:
            s.midi = prev
            s.freestyle = True
        prev = s.midi


#: Inside one lyric line a syllable farther than this from the line's median
#: pitch is taken for an octave slip and moved by whole octaves toward it.
#: On "Martin - Позову звёзды" the YIN chart had 42 jumps of >= 10 semitones
#: inside lines (18 of exactly +/-12, 17 of +/-10..11); with 8 -> 10 left.
#: Real leaps of more than a minor sixth from the line median are rare in
#: pop vocals; octave slips of the tracker are not.
LINE_FOLD_SEMITONES = 8


def reference_notes(chart_path: Path) -> list[tuple[float, float, int]]:
    """(start_ms, end_ms, midi) of the pitched notes of a chart."""
    from singer.chart.ultrastar import UltraStarParser

    chart = UltraStarParser.parse(chart_path)
    return [(n.start_ms, n.end_ms, n.midi) for p in chart.phrases for n in p.notes
            if n.is_pitched]


def smooth_octaves(syls: list[Syl], max_dev: int = LINE_FOLD_SEMITONES) -> int:
    """Fold octave slips inside each lyric line; returns how many moved.

    The ball folds the voice to the octave of the note under it; a chart
    that changes octave from note to note inside a line makes that fold
    jump too (user's video, 2026-09-25: a held note, the ball up and down).
    """
    moved = 0
    by_line: dict[int, list[Syl]] = {}
    for s in syls:
        by_line.setdefault(s.line, []).append(s)
    for items in by_line.values():
        voiced = [s.midi for s in items if not s.freestyle] or [s.midi for s in items]
        med = float(np.median(voiced))
        for s in items:
            if abs(s.midi - med) > max_dev:
                k = int(round((med - s.midi) / 12.0))
                if k:
                    s.midi += 12 * k
                    moved += 1
    return moved


def song_octave_from_reference(syls: list[Syl], ref: list[tuple[float, float, int]]) -> int:
    """Shift the whole song by octaves to UltraSinger's register; returns k.

    Only the register: scoring and the ball are octave-free per phrase, but
    the piano roll's note names and range should look like the singer's.
    YIN on the plus - minus residual reads this material an octave low
    (Martin: 74 % of notes exactly -12 vs SwiftF0; spectra of long notes
    peak at the SwiftF0 octave).  Per-note values are NOT taken from
    UltraSinger: its chart has octave jumps inside phrases itself (112 of
    445 intervals >= 10 semitones on the same song).
    """
    if not ref or not syls:
        return 0
    starts = np.array([r[0] for r in ref])
    diffs = []
    for s in syls:
        if s.freestyle:
            continue
        i = int(np.searchsorted(starts, s.end_ms))
        best, best_ov = None, 0.0
        for j in range(max(0, i - 8), min(len(ref), i + 1)):
            a, b, _m = ref[j]
            ov = min(b, s.end_ms) - max(a, s.start_ms)
            if ov > best_ov:
                best, best_ov = ref[j], ov
        if best is not None:
            diffs.append(best[2] - s.midi)
    if len(diffs) < 5:
        return 0
    k = int(round(float(np.median(diffs)) / 12.0))
    for s in syls:
        s.midi += 12 * k
    return k


def chart_text(syls: list[Syl], headers: dict[str, str]) -> list[str]:
    """UltraStar lines (LF-joined by the writer).  Word gaps are leading
    spaces (Req 1.5); a new lyric line becomes a chart line break."""
    out = [f"#{k}:{v}" for k, v in headers.items()]
    out.append(f"#BPM:{BPM:g}")
    out.append("#GAP:0")
    prev_line = None
    prev_end_beat = 0
    for s in syls:
        start = int(round(s.start_ms / BEAT_MS))
        start = max(start, prev_end_beat)
        length = max(1, int(round(s.end_ms / BEAT_MS)) - start)
        if prev_line is not None and s.line != prev_line:
            out.append(f"- {prev_end_beat}")
        text = s.text
        if s.word_start and prev_line == s.line:
            text = " " + text
        kind = "F" if s.freestyle else ":"
        out.append(f"{kind} {start} {length} {s.midi - 60} {text}")
        prev_line = s.line
        prev_end_beat = start + length
    out.append("E")
    return out


# ---------------------------------------------------------------------------
# Audio + quality
# ---------------------------------------------------------------------------

def load_16k(path: Path) -> np.ndarray:
    import soundfile as sf
    from singer.audio.player import resample_audio

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1, keepdims=True)
    if int(sr) != SR:
        mono = resample_audio(mono, int(sr), SR)
    return mono[:, 0].astype(np.float32)


def vocal_track(plus: np.ndarray, minus: np.ndarray) -> tuple[np.ndarray, int]:
    """plus - minus, after checking (and applying) their relative lag."""
    n = min(plus.size, minus.size)
    lag = 0
    if n > SR * 12:
        a = plus[SR * 5:SR * 5 + SR * 6]
        b = minus[SR * 5 - 800:SR * 5 + SR * 6 + 800]
        c = np.correlate(b, a, mode="valid")
        lag = int(np.argmax(c)) - 800
    m = np.roll(minus[:n], -lag) if lag else minus[:n]
    return (plus[:n] - m).astype(np.float32), lag


def pitch_track(vocal: np.ndarray):
    from singer.config.store import ConfigStore
    from singer.pitch.backend_yin import YinBackend

    cfg = ConfigStore().default
    frames = YinBackend(cfg).process_block(vocal, 0.0)
    vt = np.array([f.song_time_ms for f in frames])
    f0 = np.array([f.f0_hz for f in frames])
    conf = np.array([f.confidence for f in frames])
    rms = np.array([f.rms_db for f in frames])
    # Loudness floor for "voiced": the quietest 15 % of the vocal track.
    # It was the 40th percentile — on "Martin Luverance - Что со мной" the
    # soft bridge (114-125 s, -26 dB) fell under it entirely, every
    # syllable there became freestyle (drawn near-black) and the user saw a
    # stretch "without blocks".  Confidence >= 0.6 stays the real gate; the
    # instrumental intro stays unvoiced with either floor.
    floor = np.percentile(rms, 15) if rms.size else -60.0
    voiced = (f0 > 0) & (conf >= 0.6) & (rms > floor)
    vmidi = np.where(f0 > 0, 69.0 + 12.0 * np.log2(np.maximum(f0, 1e-6) / 440.0), 0.0)
    return vt, vmidi, voiced


def coverage(chart_path: Path, vt: np.ndarray, voiced: np.ndarray) -> tuple[float, float, int]:
    """(sung time covered by notes, note time that is sung, notes)."""
    from singer.chart.ultrastar import UltraStarParser

    chart = UltraStarParser.parse(chart_path)
    act = np.zeros(vt.size, dtype=bool)
    n = 0
    for p in chart.phrases:
        for note in p.notes:
            act |= (vt >= note.start_ms) & (vt <= note.end_ms)
            n += 1
    sung = voiced.sum()
    return (float((voiced & act).sum() / sung) if sung else 0.0,
            float((voiced & act).sum() / act.sum()) if act.sum() else 0.0, n)


# ---------------------------------------------------------------------------
# Song folder
# ---------------------------------------------------------------------------

@dataclass
class SongFiles:
    folder: Path
    minus_chart: Path
    plus_chart: Path | None
    minus_audio: Path
    plus_audio: Path
    lyrics: Path


def find_song(folder: Path, lyrics_dir: Path, plus_audio_override: Path | None = None) -> SongFiles:
    from singer.chart.ultrastar import UltraStarParser

    charts = [p for p in folder.glob("*.txt")]
    minus = [p for p in charts if "(плюс)" not in p.stem]
    plus = [p for p in charts if "(плюс)" in p.stem]
    if len(minus) != 1:
        raise SystemExit(f"{folder.name}: expected one minus chart, found {[p.name for p in minus]}")
    mchart = UltraStarParser.parse(minus[0])
    minus_audio = folder / mchart.audio_file
    plus_audio = None
    if plus:
        pchart = UltraStarParser.parse(plus[0])
        plus_audio = folder / pchart.audio_file
    else:
        cands = [p for p in folder.iterdir() if "с вокалом" in p.name]
        plus_audio = cands[0] if cands else None
    if plus_audio_override is not None:
        plus_audio = plus_audio_override
    if plus_audio is None or not plus_audio.exists():
        raise SystemExit(f"{folder.name}: no with-vocal audio (плюс) to extract the voice from; "
                         "pass --plus-audio <original mp3>")
    lyr = lyrics_dir / f"{folder.name}.txt"
    if not lyr.exists():
        raise SystemExit(f"{folder.name}: no lyrics file {lyr}")
    return SongFiles(folder, minus[0], plus[0] if plus else None, minus_audio, plus_audio, lyr)


def headers_of(chart_path: Path) -> dict[str, str]:
    from singer.chart.ultrastar import UltraStarParser
    from clean_chart_pitches import chart_lines

    content, _enc = UltraStarParser._read_file(chart_path)
    keep = ("ARTIST", "TITLE", "LANGUAGE", "MP3")
    out: dict[str, str] = {}
    for line in chart_lines(content):
        if line.startswith("#") and ":" in line:
            k, v = line[1:].split(":", 1)
            if k.upper() in keep:
                out[k.upper()] = v.strip()
    out["CREATOR"] = "Singer tools/lyrics_chart.py (user lyrics + CTC alignment)"
    return out


def emissions(vocal_wav: Path, out: Path, lang: str) -> None:
    from singer.library.importer import ImportPaths
    from singer.paths import app_root

    paths = ImportPaths.for_repo(app_root(), ultrasinger_root=os.environ.get("SINGER_ULTRASINGER_ROOT"))
    cmd = paths.ultrasinger_command("ctc_emissions.py")
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    r = subprocess.run(cmd + ["--audio", str(vocal_wav), "--out", str(out), "--lang", lang],
                       capture_output=True, encoding="utf-8", errors="replace", creationflags=flags)
    if r.returncode != 0:
        raise RuntimeError(f"ctc_emissions.py failed:\n{r.stdout}\n{r.stderr}")
    print("  " + r.stdout.strip().splitlines()[-1])


def backup_path(chart: Path) -> Path:
    return chart.with_name(chart.stem + ".ultrasinger.bak")


def build(song: SongFiles, lang: str = "ru", em_path: Path | None = None,
          cache_dir: Path | None = None, keep_backing: bool = False) -> dict:
    """Rebuild both charts of one song; returns the quality report dict."""
    import soundfile as sf
    from clean_chart_pitches import fold_pitches, write_chart

    print(f"== {song.folder.name}")
    plus = load_16k(song.plus_audio)
    minus = load_16k(song.minus_audio)
    vocal, lag = vocal_track(plus, minus)
    print(f"  vocal = plus - minus (lag {lag} samples)")
    vt, vmidi, voiced = pitch_track(vocal)
    lines = parse_lyrics(song.lyrics.read_text(encoding="utf-8-sig"), keep_backing=keep_backing)
    if em_path is None:
        # The wav2vec2 pass is the slow part: keep its result so a rerun
        # (another try, --all after a single song) skips it.  Invalidated
        # when either audio file is newer than the cache.
        em_path = (cache_dir or song.lyrics.parent / "_cache") / f"{song.folder.name}.npz"
        newest_audio = max(song.plus_audio.stat().st_mtime, song.minus_audio.stat().st_mtime)
        if em_path.exists() and em_path.stat().st_mtime >= newest_audio:
            print(f"  emissions: cached {em_path.name}")
        else:
            em_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory() as td:
                wav = Path(td) / "vocal.wav"
                sf.write(str(wav), vocal, SR, subtype="FLOAT")
                emissions(wav, em_path, lang)
    # Read everything and CLOSE the npz: on Windows an open NpzFile locks the
    # file (WinError 32 when the temp dir was removed, 2026-09-24).
    with np.load(em_path, allow_pickle=False) as em:
        vocab = [str(v) for v in em["vocab"]]
        log_probs, t_ms, blank = em["log_probs"], em["t_ms"], int(em["blank"])
    all_words = align_words(lines, log_probs, t_ms, vocab, blank)
    words = [w for w in all_words if not w.skipped]
    syls = word_syllables(words, set(vocab))
    extend_tails(syls, vt, voiced)
    filled_syls, filled = voice_fill(all_words, vt, voiced,
                                     voiced_seconds_per_syllable(all_words, vt, voiced), kept=syls)
    syls = sorted(syls + filled_syls, key=lambda x: x.start_ms)
    filled_lines = [li + 1 for li in filled]
    skipped_lines = sorted({w.line + 1 for w in all_words if w.skipped} - set(filled_lines))
    assign_pitch(syls, vt, vmidi, voiced)
    octave_slips = smooth_octaves(syls)
    ref_chart = (backup_path(song.minus_chart) if backup_path(song.minus_chart).exists()
                 else song.minus_chart)
    try:
        song_k = song_octave_from_reference(syls, reference_notes(ref_chart))
    except Exception as exc:  # no usable reference: keep the register as tracked
        print(f"  pitch register reference unusable ({exc})")
        song_k = 0

    # "old" = the UltraSinger chart, also on a rerun (then it is in the backup)
    old_cov = coverage(backup_path(song.minus_chart) if backup_path(song.minus_chart).exists()
                       else song.minus_chart, vt, voiced)
    for chart in (song.minus_chart, song.plus_chart):
        if chart is None:
            continue
        bak = backup_path(chart)
        if not bak.exists():  # never overwrite the original UltraSinger chart
            shutil.copy2(chart, bak)
        hdr = headers_of(chart)
        text_lines, _ = fold_pitches(chart_text(syls, hdr))
        write_chart(chart, text_lines, "utf-8")
    new_cov = coverage(song.minus_chart, vt, voiced)

    aligned = sum(1 for w in words if w.logprob is not None)
    weak = []
    for li, line in enumerate(lines):
        lps = [w.logprob for w in words if w.line == li and w.logprob is not None]
        if lps and float(np.mean(lps)) < WEAK_LINE_LOGPROB:
            weak.append(li + 1)
    report = {
        "song": song.folder.name,
        "words": len(words), "words_timed_from_audio": aligned,
        "syllables": len(syls), "freestyle": sum(s.freestyle for s in syls),
        "old": {"sung_covered": old_cov[0], "notes_sung": old_cov[1], "notes": old_cov[2]},
        "new": {"sung_covered": new_cov[0], "notes_sung": new_cov[1], "notes": new_cov[2]},
        "weak_lines": weak,
        "not_sung_lines": skipped_lines,
        "octave_slips_folded": octave_slips,
        "register_shift_octaves": song_k,
        "voice_only_lines": filled_lines,
        "text_differs": text_differs(song.minus_chart),
    }
    print(f"  words {aligned}/{len(words)} timed from audio; syllables {len(syls)} "
          f"({report['freestyle']} freestyle)")
    print(f"  sung time covered by notes: {old_cov[0]:.0%} -> {new_cov[0]:.0%}; "
          f"note time actually sung: {old_cov[1]:.0%} -> {new_cov[1]:.0%}; "
          f"notes {old_cov[2]} -> {new_cov[2]}")
    print(f"  pitch: {octave_slips} octave slips folded inside lines; register {song_k:+d} octave(s) "
          "to match UltraSinger")
    if filled_lines:
        print(f"  lines placed by the voice only (model did not hear the words; timing approximate): {filled_lines}")
    if skipped_lines:
        print(f"  lyric lines NOT found in the recording (left out of the chart): {skipped_lines}")
    if weak:
        print(f"  weak lines (check the lyrics there): {weak}")
    if report["text_differs"]:
        marks = ", ".join(f"{int(t // 60)}:{int(t % 60):02d}" for _i, t in report["text_differs"])
        print(f"  the lyrics differ from what is sung at: {marks} — check the lyrics file "
              "(or in the app: song screen -> gear -> «Проверка и правка чарта»)")
    return report


def text_differs(chart_path: Path) -> list[tuple[int, float]]:
    """(chart line, start s) where the chart's text differs from the words
    the recognizer heard (singer.library.chart_check)."""
    from singer.chart.ultrastar import UltraStarParser
    from singer.library import chart_check as cc

    asr = cc.asr_chart_for(chart_path)
    if asr is None or not Path(chart_path).is_file():
        return []
    checks = cc.check_lines(UltraStarParser.parse(chart_path), cc.heard_words(asr))
    return [(c.phrase_index, round(c.start_ms / 1000.0, 1)) for c in checks if c.verdict == cc.DIFFERS]


def restore(song_folder: Path) -> None:
    for bak in song_folder.glob("*.ultrasinger.bak"):
        chart = bak.with_name(bak.name.replace(".ultrasinger.bak", ".txt"))
        shutil.copy2(bak, chart)
        print(f"restored {chart.name}")


def song_folders(songs_dir: Path, lyrics_dir: Path) -> list[Path]:
    """Song folders that have a lyrics file, sorted by name."""
    return sorted(p for p in songs_dir.iterdir()
                  if p.is_dir() and (lyrics_dir / f"{p.name}.txt").exists())


def _is_subsequence(q: str, name: str) -> bool:
    it = iter(name)
    return all(ch in it for ch in q)


def resolve_song(query: str, songs_dir: Path, lyrics_dir: Path) -> tuple[Path | None, list[Path]]:
    """Folder for a user-typed song name -> (folder, candidates).

    Windows PowerShell often drops or mangles Cyrillic capitals typed on the
    command line ("Егор Натс - Мой друг" arrives as "гор атс - ой друг"), so
    besides the exact name this accepts: the number from --list, a case-
    insensitive substring ("мой друг"), and the mangled form (the query's
    letters appear in order in the folder name).  An ambiguous query returns
    no folder and the candidates to show.
    """
    exact = songs_dir / query
    if exact.is_dir():
        return exact, [exact]
    folders = song_folders(songs_dir, lyrics_dir)
    q = query.strip()
    if q.isdigit():
        i = int(q)
        return (folders[i - 1], [folders[i - 1]]) if 1 <= i <= len(folders) else (None, [])
    qc = q.casefold()
    for match in (lambda n: qc in n,
                  lambda n: _is_subsequence(qc.replace(" ", ""), n.replace(" ", ""))):
        hits = [f for f in folders if match(f.name.casefold())]
        if hits:
            return (hits[0] if len(hits) == 1 else None), hits
    return None, []


def main() -> int:
    ap = argparse.ArgumentParser(description="Rebuild charts from Songs/lyrics/*.txt")
    ap.add_argument("song", nargs="?",
                    help='song folder name, a part of it ("мой друг") or its number from --list')
    ap.add_argument("--list", action="store_true", help="print numbered songs that have lyrics")
    ap.add_argument("--all", action="store_true", help="every song that has a lyrics file")
    ap.add_argument("--songs-dir", type=Path, default=REPO / "Songs")
    ap.add_argument("--lyrics-dir", type=Path, default=None, help="default: <songs-dir>/lyrics")
    ap.add_argument("--lang", default="ru")
    ap.add_argument("--restore", action="store_true", help="put the UltraSinger charts back")
    ap.add_argument("--plus-audio", type=Path, default=None,
                    help="original (with vocal) audio when the folder has no плюс file")
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="where the wav2vec2 emissions are cached (default: <lyrics-dir>/_cache)")
    ap.add_argument("--report", type=Path, default=None,
                    help="write the JSON report here (default: <songs-dir>/lyrics/_report.json)")
    ap.add_argument("--keep-backing", action="store_true",
                    help="chart backing vocals written in parentheses too (default: left out)")
    ap.add_argument("--strict", action="store_true",
                    help="exit code 1 when any song was skipped or failed (used by the in-app importer)")
    args = ap.parse_args()
    lyrics_dir = args.lyrics_dir or args.songs_dir / "lyrics"
    if args.list:
        for i, f in enumerate(song_folders(args.songs_dir, lyrics_dir), 1):
            print(f"{i:3d}  {f.name}")
        return 0
    if args.all:
        folders = []
        for p in sorted(lyrics_dir.glob("*.txt")):
            if p.name.startswith("_"):
                continue
            if (args.songs_dir / p.stem).is_dir():
                folders.append(args.songs_dir / p.stem)
            else:
                print(f"skip {p.stem}: no song folder with this name")
    elif args.song:
        folder, cands = resolve_song(args.song, args.songs_dir, lyrics_dir)
        if folder is None:
            if cands:
                print(f"'{args.song}' matches several songs, give the number:")
                allf = song_folders(args.songs_dir, lyrics_dir)
                for f in cands:
                    print(f"{allf.index(f) + 1:3d}  {f.name}")
            else:
                print(f"no song matches '{args.song}'. Numbered list: --list")
            return 1
        print(f"song: {folder.name}")
        folders = [folder]
    else:
        ap.error("give a song name, its number from --list, or --all")
    reports = []
    failed = 0
    for folder in folders:
        name = folder.name
        if args.restore:
            restore(folder)
            continue
        try:
            reports.append(build(find_song(folder, lyrics_dir, args.plus_audio), args.lang,
                                 cache_dir=args.cache_dir, keep_backing=args.keep_backing))
        except SystemExit as exc:
            failed += 1
            print(f"skip: {exc}")
        except Exception as exc:  # one bad song must not stop --all
            failed += 1
            print(f"FAILED {name}: {exc}")
    if reports:
        out = args.report or args.songs_dir / "lyrics" / "_report.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nreport: {out}")
    return 1 if (args.strict and failed) else 0


if __name__ == "__main__":
    sys.exit(main())
