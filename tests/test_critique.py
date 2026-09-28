"""Stage 3: the plain-language critique after a take (singer/scoring/critique.py)."""

from __future__ import annotations

import pytest

from singer.chart.ultrastar import UltraStarParser
from singer.scoring.aggregate import PerformanceScore, PhraseScore
from singer.scoring.align import NoteAlignment
from singer.scoring.critique import (
    build_critique, grade_for, line_text, take_octave, take_should_finish, word_of,
)
from singer.scoring.note_score import NoteScore
from tests.fixtures.singer import SyntheticSinger

# 10 ms beats; 4 phrases of 4 notes; words are made up.
CHART = """#TITLE:Test
#ARTIST:Nobody
#BPM:1500
#GAP:0
#MP3:x.mp3
: 0 40 0 Ла
: 50 40 2 ~ла
: 100 40 4  ми
: 150 40 5  соль
- 200
: 300 40 0 До
: 350 40 2  ре
: 400 40 4  ми
: 450 40 5  фа
- 500
: 600 40 7 Си
: 650 40 9 ~ни
: 700 40 11  ва
: 750 40 12  ря
- 800
: 900 40 0 Ку
: 950 40 2  ку
: 1000 40 4  ра
: 1050 40 5  за
E
"""


def _chart(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text(CHART, encoding="utf-8")
    return UltraStarParser.parse(p)


def _rows(chart, spec):
    """spec: phrase index -> list of (missed, signed_err, pitch, final, stab, dur, dur_ratio)."""
    rows = []
    idx = 0
    for p_i, phrase in enumerate(chart.phrases):
        for k, note in enumerate(phrase.notes):
            s = spec.get(p_i, [None] * 4)[k] or (False, 0.0, 100.0, 100.0, None, 100.0, 1.0)
            missed, err, pitch, final, stab, dur, ratio = s
            al = NoteAlignment(note_index=idx, note=note, missed=missed)
            ns = NoteScore(
                pitch_score=None if missed else pitch, rhythm_score=0.0 if missed else 100.0,
                duration_score=None if missed else dur, stability_score=stab,
                signed_error_cents=None if missed else err,
                actual_duration_ms=0.0 if missed else ratio * (note.end_ms - note.start_ms),
                final_score=final)
            rows.append((idx, al, ns))
            idx += 1
    return rows


def _score(chart, rows, dims=None, bias=None):
    phrase_scores = []
    idx = 0
    for phrase in chart.phrases:
        mine = [ns.final_score for i, _a, ns in rows if idx <= i < idx + len(phrase.notes)]
        phrase_scores.append(PhraseScore(score=sum(mine) / len(mine) if mine else None))
        idx += len(phrase.notes)
    vals = [p.score for p in phrase_scores if p.score is not None]
    return PerformanceScore(score=sum(vals) / len(vals), phrase_scores=phrase_scores,
                            mean_signed_error=bias, dimension_means=dims or {},
                            n_notes_total=len(rows), n_notes_scored=len(rows))


FLAT = (False, -60.0, 30.0, 40.0, None, 100.0, 1.0)
MISS = (True, None, None, 0.0, None, None, 0.0)
GOOD = (False, 3.0, 99.0, 98.0, None, 100.0, 1.0)


def test_flat_phrase_is_named_with_its_worst_word(tmp_path):
    chart = _chart(tmp_path)
    worst = (False, -90.0, 20.0, 30.0, None, 100.0, 1.0)
    rows = _rows(chart, {1: [FLAT, FLAT, worst, FLAT]})
    crit = build_critique(chart, _score(chart, rows), rows)
    assert len(crit.issues) == 1
    it = crit.issues[0]
    assert it.kind == "flat" and it.phrase_index == 1
    assert it.start_ms == pytest.approx(chart.phrases[1].start_ms)
    assert "занижаешь" in it.title and it.title.startswith("0:03")
    assert "60 центов ниже" in it.detail and "«ми»" in it.detail
    assert "«До ре ми фа»" in it.detail


def test_sharp_off_unstable_short_and_rhythm_reasons(tmp_path):
    chart = _chart(tmp_path)
    sharp = (False, 45.0, 40.0, 50.0, None, 100.0, 1.0)
    off_a = (False, -70.0, 30.0, 40.0, None, 100.0, 1.0)
    off_b = (False, 70.0, 30.0, 40.0, None, 100.0, 1.0)
    shaky = (False, 5.0, 95.0, 55.0, 30.0, 100.0, 1.0)
    short = (False, 5.0, 95.0, 55.0, None, 30.0, 0.4)
    rows = _rows(chart, {0: [sharp] * 4, 1: [off_a, off_b, off_a, off_b],
                         2: [shaky] * 4, 3: [short] * 4})
    kinds = {i.phrase_index: i.kind for i in build_critique(chart, _score(chart, rows), rows).issues}
    assert kinds == {0: "sharp", 1: "off", 2: "unstable", 3: "short"}


def test_missed_phrase_and_late_entry(tmp_path):
    chart = _chart(tmp_path)
    rows = _rows(chart, {0: [MISS] * 4, 2: [MISS, MISS, MISS, GOOD]})
    crit = build_critique(chart, _score(chart, rows), rows)
    kinds = {i.phrase_index: i.kind for i in crit.issues}
    assert kinds == {0: "missed", 2: "late"}
    assert crit.notes_missed == 7
    assert any("не прозвучало 7 нот" in t.lower() for t in crit.tips)


def test_clean_take_has_no_issues_and_names_strengths(tmp_path):
    chart = _chart(tmp_path)
    rows = _rows(chart, {p: [GOOD] * 4 for p in range(4)})
    crit = build_critique(chart, _score(chart, rows, dims={"pitch": 99.0, "rhythm": 100.0}),
                          rows)
    assert crit.issues == [] and crit.grade == "Превосходно"
    assert "Без заметных ошибок" in crit.headline
    assert any("попадание в ноты" in s for s in crit.strengths)
    assert any("Чисто спето фраз: 4 из 4" in s for s in crit.strengths)


def test_notes_not_reached_are_never_criticised(tmp_path):
    """A take stopped early / skipped by a seek: those notes are not in
    note_rows; their phrases get no mark and no issue."""
    chart = _chart(tmp_path)
    rows = [r for r in _rows(chart, {0: [FLAT] * 4}) if r[0] < 8]
    crit = build_critique(chart, _score(chart, rows), rows)
    assert [m.score is None for m in crit.phrases] == [False, False, True, True]
    assert {i.phrase_index for i in crit.issues} == {0}


def test_worst_places_first_but_listed_in_song_order(tmp_path):
    chart = _chart(tmp_path)
    bad = (False, -60.0, 30.0, 10.0, None, 100.0, 1.0)
    rows = _rows(chart, {3: [bad] * 4, 1: [FLAT] * 4})
    crit = build_critique(chart, _score(chart, rows), rows)
    assert [i.phrase_index for i in crit.issues] == [1, 3]
    assert crit.issues[1].lost > crit.issues[0].lost


def test_high_notes_flat_tip(tmp_path):
    chart = _chart(tmp_path)
    hi = (False, -45.0, 40.0, 60.0, None, 100.0, 1.0)
    # phrase 2 holds the highest notes (7..12 above C4)
    rows = _rows(chart, {2: [hi] * 4})
    crit = build_critique(chart, _score(chart, rows, bias=-11.0), rows)
    assert any("высоких нотах недотягиваешь" in t for t in crit.tips)


def test_octave_tip_and_take_octave(tmp_path):
    chart = _chart(tmp_path)
    rows = _rows(chart, {})
    score = _score(chart, rows)
    for ps in score.phrase_scores:
        ps.octave_offset = -12
    assert take_octave(score) == -12
    crit = build_critique(chart, score, rows, octave_semitones=take_octave(score))
    assert any("на 1 октаву ниже" in t for t in crit.tips)


def test_empty_take(tmp_path):
    chart = _chart(tmp_path)
    crit = build_critique(chart, PerformanceScore(score=None), [])
    assert crit.grade == "Нет оценки" and crit.issues == [] and crit.tips


def test_helpers(tmp_path):
    chart = _chart(tmp_path)
    assert grade_for(91) == "Превосходно" and grade_for(75) == "Отлично"
    assert grade_for(60) == "Хорошо" and grade_for(40) == "Неплохо"
    assert grade_for(39.9) == "Есть над чем поработать"
    p0 = chart.phrases[0]
    assert line_text(p0) == "Лала ми соль"
    assert word_of(p0, p0.notes[1]) == "Лала" and word_of(p0, p0.notes[3]) == "соль"
    assert line_text(p0, limit=6) == "Лала…"


def test_take_should_finish():
    assert not take_should_finish(200_000, 200_000, 150_000, elapsed_s=1.0)
    assert take_should_finish(199_950, 200_000, None, elapsed_s=30.0)
    assert take_should_finish(154_000, 200_000, 150_000, elapsed_s=30.0)
    assert not take_should_finish(153_900, 200_000, 150_000, elapsed_s=30.0)
    assert not take_should_finish(10_000, 0.0, None, elapsed_s=30.0)


def test_real_engine_far_off_singer_is_told_how_far(tmp_path):
    """70 cents off: beyond the aligner's 50-cent tolerance every note
    scores 0 like silence; the critique still says where the voice was."""
    notes = [(500 + 700 * i, 600, 60 + (i % 3) * 2) for i in range(6)]
    singer = SyntheticSinger.with_notes(notes).perfect().offset_pitch(-70.0)
    chart, wav = singer.render(tmp_path, stem="far")
    res = SyntheticSinger.run_offline(wav, chart)
    crit = build_critique(chart, res.score, res.note_rows)
    assert [i.kind for i in crit.issues] == ["far"]
    assert "ниже нот" in crit.issues[0].detail
    assert "7" in crit.issues[0].detail           # ~70 cents
    assert any("четверть тона" in t for t in crit.tips)


def test_real_engine_flat_singer_gets_a_flat_verdict(tmp_path):
    """45 cents flat: the phrase total stays ~77 (time and length are fine)
    but the melody is off — weak pitch alone makes it a problem place."""
    notes = [(500 + 700 * i, 600, 60 + (i % 3) * 2) for i in range(6)]
    singer = SyntheticSinger.with_notes(notes).perfect().offset_pitch(-45.0)
    chart, wav = singer.render(tmp_path, stem="flat")
    res = SyntheticSinger.run_offline(wav, chart)
    crit = build_critique(chart, res.score, res.note_rows)
    assert crit.notes_scored == 6 and crit.notes_missed == 0
    assert [i.kind for i in crit.issues] == ["flat"]
    assert any("ниже нот" in t for t in crit.tips)
