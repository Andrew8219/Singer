"""Plain-language critique of one take (UI stage 3, user 2026-09-27).

"Automatically after the song: the result with the score, and point at
the mistakes."  This module turns a finished :class:`PerformanceResult`
(its per-note rows, the scorer's own numbers) into words: a grade, what
went well, general habits to work on, and the concrete places that cost
the most points — each with the song time to jump back to.

Rules of the house:
  * nothing is re-scored here — every number comes from the scorer
    (NoteScore / NoteAlignment / PhraseScore); this only reads, ranks
    and phrases them;
  * None is "not measured", never zero: a missed note has no pitch error,
    a rap note has no pitch at all, short notes have no stability;
  * notes a take never reached (skipped by a seek, stopped early) are not
    in ``note_rows`` and are never criticised.

Qt-free; the results page (singer/ui/results_page.py) only lays it out.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from singer.chart.model import Chart, Note, Phrase
from singer.scoring.align import error_cents, expected_f0_hz

# ---- thresholds (display wording only; the score itself is untouched) ------

#: A phrase is a "problem place" below this phrase score.
PROBLEM_PHRASE_SCORE = 70.0
#: How many problem places to list (worst first).
MAX_ISSUES = 6
#: Median signed error (cents) that reads as "consistently flat/sharp".
BIAS_CENTS = 25.0
#: Whole-take bias worth a general tip.
GLOBAL_BIAS_CENTS = 15.0
#: Dimension mean below which it is named as a weakness / above: strength.
WEAK_DIM = 60.0
STRONG_DIM = 80.0
#: Share of missed notes that earns the "you were not heard" tip.
MISSED_SHARE_TIP = 0.25

DIM_WORDS = {
    "pitch": "попадание в ноты",
    "rhythm": "попадание во время нот",
    "duration": "длительность нот",
    "stability": "ровность звука",
}


@dataclass(frozen=True)
class Issue:
    """One concrete place in the song to look at again."""

    kind: str               # missed | late | flat | sharp | off | unstable | short | long | rhythm
    title: str              # "0:42 · занижаешь"
    detail: str             # line text + what exactly happened
    start_ms: float         # where to jump (phrase start)
    phrase_index: int
    score: float | None     # the phrase score
    lost: float             # weight of the lost points, for ranking


@dataclass(frozen=True)
class PhraseMark:
    """One phrase on the results timeline strip."""

    start_ms: float
    end_ms: float
    score: float | None     # None: not sung in this take / nothing to score


@dataclass
class Critique:
    grade: str
    headline: str
    strengths: list[str] = field(default_factory=list)
    tips: list[str] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    phrases: list[PhraseMark] = field(default_factory=list)
    notes_scored: int = 0
    notes_missed: int = 0


# ---- small helpers -------------------------------------------------------------

def grade_for(score: float | None) -> str:
    if score is None:
        return "Нет оценки"
    if score >= 90:
        return "Превосходно"
    if score >= 75:
        return "Отлично"
    if score >= 60:
        return "Хорошо"
    if score >= 40:
        return "Неплохо"
    return "Есть над чем поработать"


def mmss(ms: float) -> str:
    s = max(0, int(ms // 1000))
    return f"{s // 60}:{s % 60:02d}"


def cents_words(c: float) -> str:
    n = int(round(abs(c)))
    if n % 10 == 1 and n % 100 != 11:
        w = "цент"
    elif 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        w = "цента"
    else:
        w = "центов"
    return f"{n} {w}"


def line_text(phrase: Phrase, limit: int = 48) -> str:
    """The phrase's lyric line for display ('~' continuations removed)."""
    text = " ".join(phrase.text.replace("~", "").split())
    if len(text) > limit:
        cut = text[:limit].rsplit(" ", 1)[0] or text[:limit]
        text = cut + "…"
    return text


def word_of(phrase: Phrase, note: Note) -> str:
    """The whole word a syllable belongs to (UltraStar: a word starts with
    a leading space on its first syllable)."""
    notes = phrase.notes
    try:
        i = next(k for k, n in enumerate(notes) if n is note)
    except StopIteration:
        return note.text.strip(" ~")
    a = i
    while a > 0 and not notes[a].text.startswith(" "):
        a -= 1
    b = i + 1
    while b < len(notes) and not notes[b].text.startswith(" "):
        b += 1
    word = "".join(n.text for n in notes[a:b]).replace("~", "").strip()
    return word.strip(" ,.!?;:—-«»\"") or word


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


# ---- the critique ----------------------------------------------------------------

@dataclass
class _Row:
    index: int
    phrase: int
    note: Note
    missed: bool
    ns: object          # NoteScore
    k_phrase: int
    far_err: float | None = None   # voice present, none of it within tolerance


def _far_error(al, ns) -> float | None:
    """Median signed error of a note sung, but nowhere near it.

    The aligner only counts frames within ``pitch_tolerance_cents`` of the
    note; a note sung wholly outside it has voice (coverage) but no valid
    frame — the scorer gives it no pitch error and a 0 score, exactly like
    silence.  The critique measures the voiced frames it did get, so the
    singer hears "you were 70 cents flat", not "you did not sing".
    """
    if al.missed or not al.note.is_pitched or ns.signed_error_cents is not None:
        return None
    frames = [f for f in (al.frames or []) if f.f0_hz > 0
              and al.note.start_ms <= f.song_time_ms <= al.note.end_ms]
    if len(frames) < 3:
        return None
    exp = expected_f0_hz(al.note.midi, int(getattr(al, "k_phrase", 0) or 0))
    return float(statistics.median(error_cents(f.f0_hz, exp) for f in frames))


def _rows(chart: Chart, note_rows) -> list[_Row]:
    phrase_of: dict[int, int] = {}
    idx = 0
    for p_i, phrase in enumerate(chart.phrases):
        for _n in phrase.notes:
            phrase_of[idx] = p_i
            idx += 1
    out = []
    for index, al, ns in note_rows:
        if not al.note.is_scored or ns.final_score is None:
            continue
        out.append(_Row(int(index), phrase_of.get(int(index), 0), al.note,
                        bool(al.missed), ns, int(getattr(al, "k_phrase", 0) or 0),
                        _far_error(al, ns)))
    return out


def _lost(rows: list[_Row], golden_weight: float = 2.0) -> float:
    """Points lost in a set of notes, weighted like the aggregate (duration
    × golden), in "note-seconds of perfect singing" — for ranking only."""
    total = 0.0
    for r in rows:
        w = max(1.0, r.note.end_ms - r.note.start_ms) / 1000.0
        if r.note.type.name.startswith("GOLDEN"):
            w *= golden_weight
        total += w * (100.0 - float(r.ns.final_score)) / 100.0
    return total


def tolerance_words(cents: float) -> str:
    """"дальше, чем на …" for the aligner tolerance of a level."""
    if cents <= 50:
        return "четверть тона"
    if cents <= 100:
        return "полутон"
    if cents <= 150:
        return "полтора полутона"
    return cents_words(cents)


def _phrase_issue(p_i: int, phrase: Phrase, rows: list[_Row], score: float | None,
                  bias_cents: float = BIAS_CENTS, tolerance_cents: float = 50.0) -> Issue | None:
    """Name the main reason one phrase lost its points."""
    if not rows:
        return None
    when = mmss(phrase.start_ms)
    text = line_text(phrase)
    quoted = f"«{text}»" if text else f"Фраза {p_i + 1}"
    lost = _lost(rows)
    n = len(rows)
    missed = [r for r in rows if r.missed]
    sung = [r for r in rows if not r.missed]

    def mk(kind: str, what: str, detail: str) -> Issue:
        return Issue(kind, f"{when} · {what}", f"{quoted} — {detail}",
                     phrase.start_ms, p_i, score, lost)

    if len(missed) >= 0.5 * n:
        # Sung only after the start -> a late entry, else not heard at all.
        first_sung = next((k for k, r in enumerate(rows) if not r.missed), None)
        if first_sung is not None and first_sung >= 2 and all(r.missed for r in rows[:first_sung]):
            return mk("late", "поздно вступил",
                      f"первые {first_sung} {'слога' if 2 <= first_sung % 10 <= 4 and not 12 <= first_sung % 100 <= 14 else 'слогов'} "
                      "не прозвучали, голос появился позже. "
                      "Вдохни заранее и начинай фразу вместе с полоской нот.")
        return mk("missed", "не слышно голоса",
                  f"не спето {len(missed)} из {n} нот. Если ты пел — пой громче "
                  "или ближе к микрофону.")

    far = [r for r in sung if r.far_err is not None]
    if far and len(far) >= 0.5 * max(1, sum(1 for r in sung if r.note.is_pitched)):
        med = statistics.median(r.far_err for r in far)
        return mk("far", "далеко от нот",
                  f"голос звучит, но в среднем на {cents_words(med)} "
                  f"{'ниже' if med < 0 else 'выше'} нот — дальше, чем на {tolerance_words(tolerance_cents)}, "
                  "и такие ноты не засчитываются. Послушай это место в оригинале.")
    pitched = [r for r in sung if r.ns.signed_error_cents is not None]
    errs = [float(r.ns.signed_error_cents) for r in pitched]
    if len(errs) >= 2:
        med = statistics.median(errs)
        if abs(med) >= bias_cents:
            worst = max(pitched, key=lambda r: abs(float(r.ns.signed_error_cents)))
            w = word_of(phrase, worst.note)
            if med < 0:
                return mk("flat", "занижаешь",
                          f"в среднем на {cents_words(med)} ниже нот"
                          + (f", сильнее всего на слове «{w}»" if w else "")
                          + ". Тянись к ноте сверху, не «подъезжай» снизу.")
            return mk("sharp", "завышаешь",
                      f"в среднем на {cents_words(med)} выше нот"
                      + (f", сильнее всего на слове «{w}»" if w else "")
                      + ". Не пережимай голос, пой свободнее.")
    pitch_scores = [float(r.ns.pitch_score) for r in pitched if r.ns.pitch_score is not None]
    pm = _mean(pitch_scores)
    if pm is not None and pm < WEAK_DIM and errs:
        worst = max(pitched, key=lambda r: abs(float(r.ns.signed_error_cents)))
        e = float(worst.ns.signed_error_cents)
        w = word_of(phrase, worst.note)
        where = "ниже" if e < 0 else "выше"
        return mk("off", "мимо нот",
                  "мелодия гуляет то выше, то ниже нот"
                  + (f"; больше всего на «{w}» — на {cents_words(e)} {where}" if w else "")
                  + ". Послушай это место в оригинале и повтори медленно.")
    stab = [float(r.ns.stability_score) for r in sung if r.ns.stability_score is not None]
    sm = _mean(stab)
    if sm is not None and sm < WEAK_DIM:
        return mk("unstable", "голос плавает",
                  "на длинных нотах звук дрожит и уходит с ноты. "
                  "Держи ровный выдох, опирайся на дыхание.")
    dur = [r for r in sung if r.ns.duration_score is not None]
    dm = _mean([float(r.ns.duration_score) for r in dur])
    if dm is not None and dm < WEAK_DIM:
        ratios = [r.ns.actual_duration_ms / max(1.0, r.note.end_ms - r.note.start_ms)
                  for r in dur]
        if statistics.median(ratios) < 1.0:
            return mk("short", "обрываешь ноты",
                      "ноты заканчиваются раньше, чем в песне. Дотягивай их до конца полоски.")
        return mk("long", "тянешь дольше",
                  "ноты звучат дольше, чем в песне, наезжая на следующие.")
    rh = _mean([float(r.ns.rhythm_score) for r in sung])
    if rh is not None and rh < WEAK_DIM:
        return mk("rhythm", "мимо времени нот",
                  "голос звучит не там, где стоят ноты: то раньше, то позже. "
                  "Следи за курсором и начинай слоги вместе с полосками.")
    return mk("mixed", "по чуть-чуть всего",
              "немного неточно и по высоте, и по времени. Спой это место ещё раз.")


def build_critique(chart: Chart, score, note_rows, *, octave_semitones: int | None = None,
                   bias_cents: float = BIAS_CENTS, tolerance_cents: float = 50.0) -> Critique:
    """Critique of one take.

    ``score`` is the take's PerformanceScore, ``note_rows`` its
    ``(index, NoteAlignment, NoteScore)`` list — both straight from the
    engine.
    """
    rows = _rows(chart, note_rows)
    total = getattr(score, "score", None)
    dims = dict(getattr(score, "dimension_means", {}) or {})
    crit = Critique(grade=grade_for(total), headline="")
    crit.notes_scored = len(rows)
    crit.notes_missed = sum(1 for r in rows if r.missed)

    by_phrase: dict[int, list[_Row]] = {}
    for r in rows:
        by_phrase.setdefault(r.phrase, []).append(r)
    phrase_scores = list(getattr(score, "phrase_scores", []) or [])
    for p_i, phrase in enumerate(chart.phrases):
        ps = phrase_scores[p_i].score if p_i < len(phrase_scores) else None
        if p_i not in by_phrase:
            ps = None
        crit.phrases.append(PhraseMark(phrase.start_ms, phrase.end_ms, ps))

    if not rows:
        crit.headline = "В этом исполнении нечего оценить — ни одна нота не была спета до конца."
        crit.tips.append("Проверь, что выбран нужный микрофон и что шар двигается, когда ты поёшь.")
        return crit

    # ---- problem places ---------------------------------------------------
    issues = []
    for p_i, prs in by_phrase.items():
        mark = crit.phrases[p_i]
        if mark.score is None:
            continue
        # A phrase can keep a decent total on time and length while the
        # melody is off (pitch is 40 % of a note): weak pitch alone counts.
        pm = _mean([float(r.ns.pitch_score) for r in prs
                    if not r.missed and r.ns.pitch_score is not None])
        if mark.score >= PROBLEM_PHRASE_SCORE and (pm is None or pm >= WEAK_DIM):
            continue
        it = _phrase_issue(p_i, chart.phrases[p_i], prs, mark.score,
                           bias_cents=bias_cents, tolerance_cents=tolerance_cents)
        if it is not None:
            issues.append(it)
    issues.sort(key=lambda i: -i.lost)
    crit.issues = sorted(issues[:MAX_ISSUES], key=lambda i: i.start_ms)

    # ---- strengths -------------------------------------------------------------
    for key in ("pitch", "rhythm", "stability", "duration"):
        v = dims.get(key)
        if v is not None and v >= STRONG_DIM:
            crit.strengths.append(f"Сильная сторона — {DIM_WORDS[key]} ({v:.0f}%).")
    scored_marks = [(i, m) for i, m in enumerate(crit.phrases) if m.score is not None]
    if scored_marks:
        best_i, best = max(scored_marks, key=lambda im: im[1].score)
        if best.score >= 75:
            text = line_text(chart.phrases[best_i], 40)
            crit.strengths.append(
                f"Лучшее место — {mmss(best.start_ms)}"
                + (f" «{text}»" if text else "") + f": {best.score:.0f} баллов.")
        good = sum(1 for _i, m in scored_marks if m.score >= 80)
        if good >= 3:
            crit.strengths.append(f"Чисто спето фраз: {good} из {len(scored_marks)}.")
    vib = sum(1 for r in rows if getattr(r.ns, "vibrato_detected", False))
    if vib >= 3:
        crit.strengths.append(f"Есть вибрато на {vib} нотах — звучит живо.")

    # ---- general habits -------------------------------------------------------
    sung = [r for r in rows if not r.missed]
    miss_share = crit.notes_missed / len(rows)
    if miss_share >= MISSED_SHARE_TIP:
        crit.tips.append(
            f"Не прозвучало {crit.notes_missed} нот из {len(rows)}. Если ты их пел — "
            "микрофон тебя плохо слышит: пой громче, ближе, проверь выбранный вход.")
    far_n = sum(1 for r in rows if r.far_err is not None)
    if far_n >= 3 and far_n >= 0.15 * len(rows):
        crit.tips.append(
            f"{far_n} нот спето дальше, чем на {tolerance_words(tolerance_cents)} от нужной высоты — они "
            "засчитываются как неспетые. Сначала добейся попадания хотя бы примерно.")
    bias = getattr(score, "mean_signed_error", None)
    if bias is not None and abs(bias) >= GLOBAL_BIAS_CENTS * bias_cents / BIAS_CENTS:
        crit.tips.append(
            f"В целом поёшь {'ниже' if bias < 0 else 'выше'} нот на {cents_words(bias)}. "
            + ("Думай о звуке «сверху» и не опускай его в конце нот."
               if bias < 0 else "Не форсируй голос — чуть мягче и свободнее."))
    pitched = [r for r in sung if r.ns.signed_error_cents is not None]
    if len(pitched) >= 8:
        mids = sorted(r.note.midi for r in pitched)
        cut = mids[(len(mids) * 2) // 3]
        high = [float(r.ns.signed_error_cents) for r in pitched if r.note.midi >= cut and r.note.midi > mids[0]]
        low = [float(r.ns.signed_error_cents) for r in pitched if r.note.midi < cut]
        if len(high) >= 3 and len(low) >= 3:
            hm, lm = statistics.median(high), statistics.median(low)
            if hm <= -bias_cents and hm - lm <= -15:
                crit.tips.append(
                    f"На высоких нотах недотягиваешь (в среднем на {cents_words(hm)} ниже), "
                    "на остальных — точнее. Высокие ноты бери с опорой, не зажимаясь.")
            elif hm >= bias_cents and hm - lm >= 15:
                crit.tips.append(
                    f"Высокие ноты берёшь с запасом вверх (на {cents_words(hm)}). "
                    "Меньше напряжения на верхах.")
    ends, others = [], []
    for prs in by_phrase.values():
        with_dur = [r for r in prs if not r.missed and r.ns.duration_score is not None]
        if len(with_dur) >= 2:
            ends.append(float(with_dur[-1].ns.duration_score))
            others.extend(float(r.ns.duration_score) for r in with_dur[:-1])
    if len(ends) >= 3 and others:
        if statistics.mean(ends) < WEAK_DIM and statistics.mean(ends) + 20 <= statistics.mean(others):
            crit.tips.append("Обрываешь концы фраз: последняя нота звучит короче, чем нужно. "
                             "Оставляй воздух на конец строки.")
    starts = [prs[0] for prs in by_phrase.values() if len(prs) >= 3]
    if len(starts) >= 4:
        late = sum(1 for r in starts if r.missed)
        if late / len(starts) >= 0.3 and late / len(starts) > miss_share + 0.1:
            crit.tips.append(f"Часто опаздываешь со вступлением ({late} фраз из {len(starts)}). "
                             "Вдыхай заранее, до начала полоски.")
    weak = [k for k in ("pitch", "rhythm", "stability", "duration")
            if dims.get(k) is not None and dims[k] < WEAK_DIM]
    if weak and not crit.tips:
        crit.tips.append("Больше всего баллов теряется на: "
                         + ", ".join(DIM_WORDS[k] for k in weak) + ".")
    if octave_semitones:
        crit.tips.append(
            f"Ты пел на {abs(octave_semitones) // 12 or 1} октаву "
            f"{'ниже' if octave_semitones < 0 else 'выше'} оригинала — это нормально, "
            "оценка за это не снижается.")

    # ---- headline -------------------------------------------------------------
    if total is None:
        crit.headline = "Оценки нет — слишком мало спето."
    elif not crit.issues:
        crit.headline = "Без заметных ошибок — все фразы спеты уверенно."
    else:
        crit.headline = (f"Основные потери — в {len(crit.issues)} "
                         f"{'месте' if len(crit.issues) == 1 else 'местах'}; "
                         "нажми на место, чтобы перепеть его.")
    return crit


def take_octave(score) -> int | None:
    """Most common non-zero phrase octave shift (±12, ±24) of a take, or None."""
    shifts = [ps.octave_offset for ps in getattr(score, "phrase_scores", []) or []
              if ps.octave_offset and abs(ps.octave_offset) >= 12]
    if not shifts:
        return None
    return statistics.mode(shifts)


def take_should_finish(pos_ms: float, duration_ms: float, last_note_end_ms: float | None,
                       elapsed_s: float, *, outro_ms: float = 4000.0,
                       min_take_s: float = 3.0) -> bool:
    """Auto-finish of a take: the song reached its end, or the last scored
    note is ``outro_ms`` behind the cursor.  Never in the first seconds of
    a take (a take started inside the outro must not end at once)."""
    if elapsed_s < min_take_s:
        return False
    if duration_ms > 0 and pos_ms >= duration_ms - 100.0:
        return True
    return last_note_end_ms is not None and pos_ms >= last_note_end_ms + outro_ms
