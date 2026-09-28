"""Phrase practice: sing one phrase again and again, slower if needed (2026-09-28).

The user's plan (ideas 1, 2 and 4 of the review): from a problem place on
the results page, loop that one phrase — each attempt scored at once,
attempts side by side — at 100 / 75 / 50 % tempo, with a guide tone when
slowed down, and the starting settings chosen from what went wrong there.

Qt-free: the window (singer/ui/window/practice.py) drives it.

Slow tempo cannot slow the backing track down (a pitch-keeping time
stretch is its own DSP project and scipy/soxr crash on this machine, see
README), so below 100 % the phrase plays as a synthesized guide tone: the
chart's own notes, stretched.  The take clock runs at the same rate, so
the frames land on the chart's own times and the scorer needs no change —
a slow attempt is simply scored with more real time per note.

On speakers the guide would leak into the microphone at exactly the right
pitch and score itself, so there it is played first (listen), and the
attempt is sung in silence; on headphones it plays while you sing.

Attempts are never saved (LiveSession.stop_unsaved): twenty tries of one
phrase must not enter the song's history or records.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

TEMPOS = (1.0, 0.75, 0.5)

#: Lead-in before the phrase, in song ms (3-2-1 clicks fit into it).
LEAD_MS = 2000.0
#: After the phrase's last window closes, wait this long before scoring.
TAIL_MS = 150.0
#: Pause between attempts (real seconds), long enough to read the score.
BETWEEN_S = 1.6

#: Adaptive tempo: this many attempts in a row at >= STEP_UP_SCORE move a
#: slowed phrase one step faster.
STEP_UP_SCORE = 80.0
STEP_UP_RUN = 2
#: At full tempo, this many in a row at >= DONE_SCORE: "the phrase is ready".
DONE_SCORE = 85.0
DONE_RUN = 3


@dataclass(frozen=True)
class Exercise:
    """How to start practising one problem place."""

    tempo: float
    guide: bool
    tip: str


#: Issue kind (singer.scoring.critique.Issue.kind) -> the exercise.
#: Pitch trouble: slower, with the melody to lean on.  Timing and length:
#: full tempo (slowing down changes exactly what is being practised).
EXERCISES: dict[str, Exercise] = {
    "flat": Exercise(0.75, True, "Тянись к ноте сверху — слушай опорный звук и попадай в него."),
    "sharp": Exercise(0.75, True, "Не пережимай — опускайся на ноту, слушай опорный звук."),
    "off": Exercise(0.75, True, "Сначала послушай мелодию медленно, потом пой вместе с ней."),
    "far": Exercise(0.5, True, "Мелодия далеко от твоей — медленно, нота за нотой, с опорным звуком."),
    "missed": Exercise(0.75, True, "Пой громче и ближе к микрофону, вместе с опорным звуком."),
    "unstable": Exercise(0.75, True, "Держи каждую ноту ровно, без качания, пока идёт полоска."),
    "short": Exercise(1.0, False, "Дотягивай каждую ноту до конца полоски."),
    "long": Exercise(1.0, False, "Отпускай ноту, когда кончается полоска."),
    "late": Exercise(1.0, False, "Вступай ровно на отсчёт 3-2-1 перед строкой."),
    "rhythm": Exercise(1.0, False, "Начинай и заканчивай ноты вместе с полосками."),
}
DEFAULT_EXERCISE = Exercise(1.0, False, "Спой фразу несколько раз подряд — смотри, как растёт балл.")


def exercise_for(kind: str | None) -> Exercise:
    return EXERCISES.get(kind or "", DEFAULT_EXERCISE)


def slower(tempo: float) -> float:
    i = TEMPOS.index(tempo) if tempo in TEMPOS else 0
    return TEMPOS[min(i + 1, len(TEMPOS) - 1)]


def faster(tempo: float) -> float:
    i = TEMPOS.index(tempo) if tempo in TEMPOS else 0
    return TEMPOS[max(i - 1, 0)]


def tempo_label(tempo: float) -> str:
    return f"{round(tempo * 100)}%"


def phrase_window(phrase, tol_post_ms: float, lead_ms: float = LEAD_MS,
                  tail_ms: float = TAIL_MS) -> tuple[float, float]:
    """(seek to, score at) in song ms for one attempt at ``phrase``."""
    return max(0.0, phrase.start_ms - lead_ms), phrase.end_ms + tol_post_ms + tail_ms


@dataclass
class PracticeState:
    """One practice session on one phrase."""

    phrase_index: int
    kind: str | None
    tempo: float
    guide: bool
    tip: str
    attempts: list[tuple[float, float | None]] = field(default_factory=list)  # (tempo, score)

    @classmethod
    def start(cls, phrase_index: int, kind: str | None) -> "PracticeState":
        ex = exercise_for(kind)
        return cls(phrase_index, kind, ex.tempo, ex.guide, ex.tip)

    def record(self, score: float | None) -> str | None:
        """Add one attempt; returns a message when the plan changes.

        Slowed down: STEP_UP_RUN attempts in a row at >= STEP_UP_SCORE at
        the current tempo move one step faster.  At full tempo, DONE_RUN in
        a row at >= DONE_SCORE: done (the loop goes on until stopped).
        """
        self.attempts.append((self.tempo, score))
        if self.tempo < 1.0:
            run = self._run_at(self.tempo, STEP_UP_SCORE)
            if run >= STEP_UP_RUN:
                self.tempo = faster(self.tempo)
                return f"Получается! Темп {tempo_label(self.tempo)}."
            return None
        if self._run_at(1.0, DONE_SCORE) == DONE_RUN:
            return "Фраза готова — можно петь песню целиком."
        return None

    def _run_at(self, tempo: float, threshold: float) -> int:
        n = 0
        for t, s in reversed(self.attempts):
            if t != tempo or s is None or s < threshold:
                break
            n += 1
        return n

    def history_text(self, last: int = 8) -> str:
        """"58 → 64 → 72" of the last attempts ("–" for nothing heard)."""
        parts = ["–" if s is None else f"{s:.0f}" for _t, s in self.attempts[-last:]]
        return " → ".join(parts)


# ---- the guide tone -----------------------------------------------------------

GUIDE_LEVEL = 0.16
GUIDE_HARMONICS = (1.0, 0.35, 0.12)
GUIDE_ATTACK_S = 0.015
GUIDE_RELEASE_S = 0.04
CLICK_LEVEL = 0.22
CLICK_HZ = 1600.0
CLICK_S = 0.025
#: Count-in: clicks this many real seconds before the phrase starts.
COUNT_IN_S = (1.5, 1.0, 0.5)


def guide_tone(notes, seek_ms: float, stop_ms: float, tempo: float,
               sample_rate: int = 48000, *, tones: bool = True) -> np.ndarray:
    """Mono float32: the notes of one phrase as soft tones, stretched to
    ``tempo``, with a 3-2-1 click count-in, from ``seek_ms`` to ``stop_ms``.
    ``tones=False``: the count-in only (singing on speakers after listening).

    Sample ``i`` is song time ``seek_ms + i / sample_rate * 1000 * tempo``
    — the same mapping as the practice take clock, so what you hear, what
    the roll shows and where the frames land agree.
    """
    tempo = float(tempo)
    total = max(1, int(math.ceil((stop_ms - seek_ms) / 1000.0 / tempo * sample_rate)))
    out = np.zeros(total, dtype=np.float64)
    attack = max(1, int(GUIDE_ATTACK_S * sample_rate))
    release = max(1, int(GUIDE_RELEASE_S * sample_rate))
    starts = []
    for n in notes:
        if not getattr(n, "is_pitched", True):
            continue
        a = int(round((n.start_ms - seek_ms) / 1000.0 / tempo * sample_rate))
        b = int(round((n.end_ms - seek_ms) / 1000.0 / tempo * sample_rate))
        a, b = max(0, a), min(total, b)
        if b - a < 4:
            continue
        starts.append(a)
        if not tones:
            continue
        t = np.arange(b - a) / sample_rate
        f0 = 440.0 * 2.0 ** ((n.midi - 69) / 12.0)
        tone = sum(amp * np.sin(2 * math.pi * f0 * (k + 1) * t)
                   for k, amp in enumerate(GUIDE_HARMONICS))
        env = np.ones(b - a)
        na, nr = min(attack, (b - a) // 2), min(release, (b - a) // 2)
        env[:na] = np.linspace(0.0, 1.0, na, endpoint=False)
        env[len(env) - nr:] = np.linspace(1.0, 0.0, nr)
        out[a:b] += GUIDE_LEVEL / sum(GUIDE_HARMONICS) * tone * env
    if starts:
        first = min(starts)
        n_click = int(CLICK_S * sample_rate)
        tc = np.arange(n_click) / sample_rate
        click = CLICK_LEVEL * np.sin(2 * math.pi * CLICK_HZ * tc) * np.linspace(1.0, 0.0, n_click)
        for before in COUNT_IN_S:
            c = first - int(before * sample_rate)
            if c >= 0 and c + n_click <= total:
                out[c:c + n_click] += click
    return out.astype(np.float32)


class TempoClock:
    """Song time for a slowed attempt: ``seek + elapsed * tempo``.

    ``elapsed_ms`` is a function returning real ms since the attempt
    started (the guide player's position when it plays, else a monotonic
    clock), so the roll, the frames and the guide share one time line.
    """

    def __init__(self, seek_ms: float, tempo: float, elapsed_ms) -> None:
        self.seek_ms = float(seek_ms)
        self.tempo = float(tempo)
        self._elapsed = elapsed_ms

    def __call__(self) -> float:
        return self.seek_ms + float(self._elapsed()) * self.tempo
