"""Chart accuracy tools (2026-09-27): text vs recognizer check, line edits."""

from __future__ import annotations

from pathlib import Path

import pytest

from singer.chart.ultrastar import UltraStarParser
from singer.library import chart_check as cc
from singer.library import chart_edit as ce

# 10 ms beats; three lines
CHART = ("#TITLE:Песня\n#ARTIST:Тест\n#MP3:x.mp3\n#BPM:1500\n#GAP:0\n#COMMENT:keep me\n"
         ": 100 40 0 Ла\n: 150 40 2 ~ла\n: 200 40 4  ми\n- 260\n"
         ": 300 40 5 До\n: 350 40 7  ре\n- 420\n"
         ": 500 40 0 Ку\n: 550 40 2  ку\nE\n")
# UltraSinger style: trailing space ends a word
ASR = ("#TITLE:Песня\n#ARTIST:Тест\n#BPM:1500\n#GAP:0\n"
       ": 100 40 0 Ла\n: 150 40 2 ла \n: 200 40 4 ми \n- 260\n"
       ": 300 40 5 совсем \n: 350 40 7 другое \n- 420\nE\n")


def _files(tmp_path):
    folder = tmp_path / "Тест - Песня"
    folder.mkdir()
    (folder / "Тест - Песня.txt").write_text(CHART, encoding="utf-8")
    (folder / "Тест - Песня (плюс).txt").write_text(
        CHART.replace("x.mp3", "x (плюс).mp3"), encoding="utf-8")
    (folder / "Тест - Песня.ultrasinger.bak").write_text(ASR, encoding="utf-8")
    return folder


def test_heard_words_and_line_verdicts(tmp_path):
    folder = _files(tmp_path)
    chart_path = folder / "Тест - Песня (плюс).txt"
    bak = cc.asr_chart_for(chart_path)
    assert bak == folder / "Тест - Песня.ultrasinger.bak"
    heard = cc.heard_words(bak)
    assert [h.text for h in heard] == ["Лала", "ми", "совсем", "другое"]
    assert heard[0].start_ms == pytest.approx(1000.0)
    res = cc.check_lines(UltraStarParser.parse(chart_path), heard)
    assert [(r.phrase_index, r.verdict) for r in res] == [(0, "ok"), (1, "differs"), (2, "unheard")]
    assert res[1].heard == "совсем другое" and res[1].match == 0.0
    assert res[0].match == 1.0


def test_line_edits_touch_only_their_lines_and_follow_the_variant(tmp_path):
    folder = _files(tmp_path)
    path = folder / "Тест - Песня.txt"
    cf = ce.ChartFile(path)
    assert [len(p) for p in cf.phrases] == [3, 2, 2] and cf.beat_ms == 10.0
    cf.set_text(1, 1, " рэ")
    cf.transpose_line(0, -12)
    beats = cf.shift_line(1, -800.0)            # would cross line 0: clamped at its end
    assert beats == -60                          # line 0 ends at beat 240
    written = ce.save_with_variant(cf)
    assert written == [path, folder / "Тест - Песня (плюс).txt"]
    assert (folder / "Тест - Песня.edit.bak").read_text(encoding="utf-8") == CHART
    for p in written:
        ch = UltraStarParser.parse(p)
        assert [n.midi for n in ch.phrases[0].notes] == [48, 50, 52]
        assert ch.phrases[1].notes[0].start_ms == pytest.approx(2400.0)
        assert ch.phrases[1].notes[1].text == " рэ"
    txt = path.read_text(encoding="utf-8")
    assert "#COMMENT:keep me" in txt and "- 240" in txt       # break follows the line
    assert "x (плюс).mp3" in written[1].read_text(encoding="utf-8")   # variant keeps its audio


def test_shift_later_is_clamped_by_the_next_line(tmp_path):
    folder = _files(tmp_path)
    cf = ce.ChartFile(folder / "Тест - Песня.txt")
    assert cf.shift_line(1, 5000.0) == 110       # next line starts at 500, this ends at 390
    assert cf.shift_line(0, -5000.0) == -100     # cannot go before 0


def _chart_text(notes, shift_beats=0, transpose=0):
    rows = ["#TITLE:T", "#ARTIST:A", "#MP3:x.mp3", "#BPM:1500", "#GAP:0"]
    for i, line in enumerate(notes):
        if i:
            rows.append(f"- {line[0][0] + shift_beats - 5}")
        for b, ln, p, t in line:
            rows.append(f": {b + shift_beats} {ln} {p + transpose} {t}")
    rows.append("E")
    return "\n".join(rows) + "\n"


def test_compare_with_a_reference_chart(tmp_path):
    from singer.library.chart_compare import compare

    rng = __import__("random").Random(4)
    lines, beat = [], 100
    for _ in range(8):                           # 8 lines x 5 notes, irregular onsets
        line = []
        for k in range(5):
            line.append((beat, 30, rng.randint(-5, 7), f" с{k}"))
            beat += 30 + rng.randint(5, 40)
        lines.append(line)
        beat += 150
    ours = [list(line) for line in lines]
    b, ln, p, t = ours[2][1]
    ours[2][1] = (b, ln, p + 3, t)               # one wrong note
    b, ln, p, t = ours[5][4]
    ours[5][4] = (b, ln, p - 12, t)              # an octave off: still the right note
    del ours[7][0]                               # a missing note
    (tmp_path / "ours.txt").write_text(_chart_text(ours), encoding="utf-8")
    # reference: 1.2 s later, two semitones up
    (tmp_path / "ref.txt").write_text(_chart_text(lines, shift_beats=120, transpose=2),
                                      encoding="utf-8")
    rep = compare(UltraStarParser.parse(tmp_path / "ours.txt"),
                  UltraStarParser.parse(tmp_path / "ref.txt"))
    assert rep.offset_ms == pytest.approx(-1200.0)
    assert rep.key_shift == -2
    assert rep.n_ref == 40 and rep.found == 39 and rep.right_note == 38
    assert rep.extra == 0 and rep.onset_ms == pytest.approx(0.0)
    assert rep.lines[2].right_note == 4 and rep.lines[7].found == 4
