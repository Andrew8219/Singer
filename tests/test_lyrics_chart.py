"""tools/lyrics_chart.py — chart from the user's lyrics (2026-09-24).

The wav2vec2 part runs in the UltraSinger venv on the user's machine; here
it is replaced by synthetic CTC emissions with KNOWN character times, so
everything that decides where notes land (lyrics parsing, the CTC Viterbi,
syllables, tails, pitch, chart writing, backups) is tested end to end.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parent.parent / "tools"


def _load(name):
    sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


lc = _load("lyrics_chart")

VOCAB = ["<pad>", "|"] + list("абвгдеёжзийклмнопрстуфхцчшщъыьэюя-")


def test_parse_lyrics_leaves_backing_vocals_out():
    """User 2026-09-27 ("Хватит"): echoes in parentheses got blocks the
    lead does not sing — the text did not match the blocks."""
    text = "Хватит (Хватит)\nГоворю себе «хватит» (Хватит, е)\n(Эй, эй)\nЭто было (x2)\n"
    assert lc.parse_lyrics(text) == [["Хватит"], ["Говорю", "себе", "«хватит»"], ["Это", "было"]]
    assert lc.parse_lyrics(text, keep_backing=True)[0] == ["Хватит", "(Хватит)"]


@pytest.mark.parametrize("word,cyr", [
    ("One,", "уан"), ("two", "ту"), ("THREE", "фри"), ("four", "фор"),
    ("LUV", "лав"), ("dance", "дэнс"), ("shake", "шак"), ("Kiss", "кисс"),
])
def test_english_words_are_spelled_by_sound_for_alignment(word, cyr):
    assert lc.normalize_word(word, set(VOCAB)) == cyr
    assert lc.normalize_word("Ёлка", set(VOCAB)) == "ёлка"


@pytest.mark.parametrize("word,parts", [
    ("One,", ["One,"]), ("three", ["three"]), ("baby", ["ba", "by"]),
    ("forever", ["fo", "re", "ver"]), ("dance", ["dance"]), ("together", ["to", "get", "her"]),
])
def test_english_syllables_keep_every_character(word, parts):
    assert lc.syllables(word) == parts
    assert "".join(parts) == word


def test_english_words_are_aligned_by_their_sound():
    """"One, two" sung at frames 10 and 40: both words get the audio's
    times (were interpolated blind before), the chart keeps the English."""
    frames = [("у", 10), ("а", 12), ("н", 14), ("|", 25), ("т", 40), ("у", 42)]
    lp, t = _emissions(frames, T=70)
    words = lc.align_words([["One,", "two"]], lp, t, VOCAB, blank=0)
    assert words[0].start_ms == pytest.approx(200.0) and words[0].logprob is not None
    assert words[1].start_ms == pytest.approx(800.0) and words[1].logprob is not None
    syls = lc.word_syllables(words, set(VOCAB))
    assert [s.text for s in syls] == ["One,", "two"]
    assert syls[1].start_ms == pytest.approx(800.0)


def test_parse_lyrics_skips_labels_and_repeats_markers():
    text = "[Текст песни]\n[Куплет 1]\nМой друг,\n\nПрипев:\nя не хочу (x2)\n[Припев]\n—\n"
    assert lc.parse_lyrics(text) == [["Мой", "друг,"], ["я", "не", "хочу"]]


@pytest.mark.parametrize("word,parts", [
    ("умирать", ["у", "ми", "рать"]),
    ("хочется", ["хо", "чет", "ся"]),
    ("остановиться", ["ос", "та", "но", "вить", "ся"]),
    ("друг,", ["друг,"]),
    ("война", ["вой", "на"]),
])
def test_syllables_keep_every_character(word, parts):
    assert lc.syllables(word) == parts
    assert "".join(lc.syllables(word)) == word


def _emissions(char_frames: list[tuple[str, int]], T: int, frame_ms: float = 20.0):
    """log-probs: each listed char dominates its frame, blank elsewhere."""
    V = len(VOCAB)
    lp = np.full((T, V), np.log(1e-4))
    lp[:, 0] = np.log(0.99)
    for ch, f in char_frames:
        lp[f, :] = np.log(1e-4)
        lp[f, VOCAB.index(ch)] = np.log(0.99)
    t_ms = frame_ms * np.arange(T) + frame_ms / 2
    return lp, t_ms


def test_ctc_viterbi_finds_known_character_frames():
    lp, _t = _emissions([("д", 5), ("а", 9), ("|", 20), ("д", 30), ("а", 31)], T=50)
    idx = {c: i for i, c in enumerate(VOCAB)}
    first, last = lc.ctc_align(lp, [idx["д"], idx["а"], idx["|"], idx["д"], idx["а"]], blank=0)
    assert list(first) == [5, 9, 20, 30, 31]


def test_repeated_letters_need_a_blank_between():
    lp, _t = _emissions([("а", 3), ("а", 7)], T=12)
    idx = VOCAB.index("а")
    first, _ = lc.ctc_align(lp, [idx, idx], blank=0)
    assert list(first) == [3, 7]
    # Adjacent evidence: "аа" cannot be two tokens without a blank between.
    lp, _t = _emissions([("а", 3), ("а", 4)], T=12)
    first, last = lc.ctc_align(lp, [idx, idx], blank=0)
    assert first[1] - last[0] >= 2


def test_align_words_times_and_unalignable_words_are_interpolated():
    # "да 2 да": a digit has no characters in the vocab.  (Until 2026-09-27
    # this test used "LUV" — English words are now aligned by their sound,
    # see test_english_words_are_aligned_by_their_sound.)
    frames = [("д", 10), ("а", 12), ("|", 30), ("д", 50), ("а", 52)]
    lp, t = _emissions(frames, T=80)
    words = lc.align_words([["да", "2", "да"]], lp, t, VOCAB, blank=0)
    assert words[0].start_ms == pytest.approx(200.0)       # frame 10 start
    assert words[2].start_ms == pytest.approx(1000.0)      # frame 50 start
    assert words[1].logprob is None
    assert words[0].end_ms <= words[1].start_ms < words[2].start_ms
    assert words[1].end_ms <= words[2].start_ms + 1e-6


# ---- end to end on synthetic audio --------------------------------------

def _tone(midi, n, sr=16000):
    f = 440.0 * 2 ** ((midi - 69) / 12)
    t = np.arange(n) / sr
    y = sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 5))
    return (0.3 * y / np.max(np.abs(y))).astype(np.float32)


def _song(tmp_path, quiet_line=False):
    """Folder with minus/plus audio + a bad old chart + lyrics.

    Vocal: "ма ма" at 1.0-1.6 s (A3 57) and 2.0-2.6 s (C4 60) — line 1;
    "да" at 4.0-4.8 s (E4 64) — line 2.  The OLD chart only has a note at
    6-7 s (nothing sung there), like UltraSinger missing whole lines.
    """
    import soundfile as sf

    sr = 16000
    n = sr * 8
    rng = np.random.default_rng(3)
    minus = (0.05 * rng.standard_normal(n)).astype(np.float32)
    vocal = np.zeros(n, np.float32)
    tones = [(1.0, 1.6, 57), (2.0, 2.6, 60), (4.0, 4.8, 64)]
    if quiet_line:  # a sung line the model hears nothing of (no emissions)
        tones.append((2.8, 3.8, 62))
    for (a, b, m) in tones:
        i0, i1 = int(a * sr), int(b * sr)
        vocal[i0:i1] = _tone(m, i1 - i0)
    plus = minus + vocal
    folder = tmp_path / "Songs" / "Тест - Песня"
    folder.mkdir(parents=True)
    sf.write(str(folder / "x [Karaoke].wav"), minus, sr, subtype="FLOAT")
    sf.write(str(folder / "x (плюс, с вокалом).wav"), plus, sr, subtype="FLOAT")
    old = ("#ARTIST:Тест\n#TITLE:Песня\n#LANGUAGE:Russian\n#MP3:x [Karaoke].wav\n"
           "#BPM:300\n#GAP:0\n: 1200 200 0 ~\nE\n")
    (folder / "Тест - Песня.txt").write_text(old, encoding="utf-8")
    (folder / "Тест - Песня (плюс).txt").write_text(
        old.replace("x [Karaoke].wav", "x (плюс, с вокалом).wav").replace("Песня\n", "Песня (плюс)\n", 1),
        encoding="utf-8")
    lyr = tmp_path / "Songs" / "lyrics"
    lyr.mkdir()
    text = "[Куплет]\nма ма\n\nла ла ла\n\nда\n" if quiet_line else "[Куплет]\nма ма\n\nда\n"
    (lyr / "Тест - Песня.txt").write_text(text, encoding="utf-8")
    # emissions consistent with that vocal: chars start where sung
    lp, t = _emissions([("м", 50), ("а", 52), ("|", 75), ("м", 100), ("а", 102),
                        ("|", 150), ("д", 200), ("а", 202)], T=400)
    em = tmp_path / "em.npz"
    np.savez(em, log_probs=lp.astype(np.float32), t_ms=t, vocab=np.array(VOCAB), blank=0)
    return folder, lyr, em


def test_build_end_to_end(tmp_path):
    from singer.chart.ultrastar import UltraStarParser

    folder, lyr, em = _song(tmp_path)
    song = lc.find_song(folder, lyr)
    rep = lc.build(song, em_path=em)
    chart = UltraStarParser.parse(folder / "Тест - Песня.txt")
    notes = [n for p in chart.phrases for n in p.notes]
    assert len(chart.phrases) == 2                          # two lyric lines
    assert [n.text for n in notes] == ["ма", " ма", "да"]   # real words, word gaps
    assert [n.midi for n in notes] == [57, 60, 64]          # pitch from the vocal
    for n, (a, b) in zip(notes, ((1000, 1600), (2000, 2600), (4000, 4800))):
        assert abs(n.start_ms - a) <= 30, (n.text, n.start_ms)
        assert abs(n.end_ms - b) <= 150, (n.text, n.end_ms)  # tail follows the voice
    assert chart.audio_file == "x [Karaoke].wav" and chart.title == "Песня"
    plus = UltraStarParser.parse(folder / "Тест - Песня (плюс).txt")
    assert plus.audio_file == "x (плюс, с вокалом).wav"
    assert [n.start_ms for p in plus.phrases for n in p.notes] == [n.start_ms for n in notes]
    # the old charts are kept, and the report shows the improvement
    assert (folder / "Тест - Песня.ultrasinger.bak").exists()
    assert (folder / "Тест - Песня (плюс).ultrasinger.bak").exists()
    assert rep["old"]["sung_covered"] < 0.1 < 0.8 < rep["new"]["sung_covered"]
    assert rep["words_timed_from_audio"] == 3 and rep["freestyle"] == 0


def test_rebuild_keeps_the_first_backup_and_restore_brings_it_back(tmp_path):
    folder, lyr, em = _song(tmp_path)
    original = (folder / "Тест - Песня.txt").read_text(encoding="utf-8")
    lc.build(lc.find_song(folder, lyr), em_path=em)
    lc.build(lc.find_song(folder, lyr), em_path=em)   # second run
    assert (folder / "Тест - Песня.ultrasinger.bak").read_text(encoding="utf-8") == original
    lc.restore(folder)
    assert (folder / "Тест - Песня.txt").read_text(encoding="utf-8") == original


def test_unvoiced_syllable_becomes_freestyle():
    syls = [lc.Syl(0, "ма", 0.0, 100.0), lc.Syl(0, "да", 100.0, 200.0)]
    vt = np.arange(0.0, 200.0, 10.0)
    vmidi = np.full(vt.size, 57.0)
    voiced = vt < 100.0
    lc.assign_pitch(syls, vt, vmidi, voiced)
    assert (syls[0].midi, syls[0].freestyle) == (57, False)
    assert syls[1].freestyle and syls[1].midi == 57


def test_ctc_viterbi_long_text_no_int8_overflow():
    """A real song has ~2600 CTC states; backtracking once overflowed int8."""
    rng = np.random.default_rng(1)
    letters = list("абвгдежзиклмнопрстуф")
    chars = [letters[i % len(letters)] for i in range(150)]
    frames = [(c, 3 + 4 * i) for i, c in enumerate(chars)]
    lp, _t = _emissions(frames, T=620)
    idx = [VOCAB.index(c) for c in chars]
    first, _ = lc.ctc_align(lp, idx, blank=0)
    assert list(first) == [f for _c, f in frames]


def test_clean_all_songs_never_touches_lyrics_files(tmp_path):
    cc = _load("clean_chart_pitches")
    lyr = tmp_path / "lyrics.txt"
    text = "[Куплет]\r\nраз\r\n\r\nдва\r\n"
    lyr.write_bytes(text.encode("utf-8"))
    assert cc.clean_file(lyr) == (0, False)
    assert lyr.read_bytes() == text.encode("utf-8")


def test_resolve_song_survives_powershell_mangled_cyrillic(tmp_path):
    songs = tmp_path / "Songs"
    lyr = songs / "lyrics"
    lyr.mkdir(parents=True)
    for n in ("Егор Натс - Мой друг", "Егор Натс - Хочу к тебе", "Martin - Временно"):
        (songs / n).mkdir()
        (lyr / f"{n}.txt").write_text("а\n", encoding="utf-8")
    (songs / "abc123").mkdir()  # no lyrics -> not a candidate
    want = songs / "Егор Натс - Мой друг"
    assert lc.resolve_song("Егор Натс - Мой друг", songs, lyr)[0] == want
    assert lc.resolve_song("гор атс - ой друг", songs, lyr)[0] == want   # what PS delivered
    assert lc.resolve_song("мой друг", songs, lyr)[0] == want
    assert lc.resolve_song("2", songs, lyr)[0] == want                   # sorted: Martin, Мой, Хочу
    folder, cands = lc.resolve_song("Егор", songs, lyr)
    assert folder is None and len(cands) == 2
    assert lc.resolve_song("zzz", songs, lyr) == (None, [])
    assert lc.resolve_song("99", songs, lyr) == (None, [])


def test_build_closes_the_emissions_file(tmp_path, monkeypatch):
    """Windows locks an open npz (WinError 32 seen on the user's machine)."""
    opened = []
    real_load = np.load

    def spy(*a, **k):
        f = real_load(*a, **k)
        opened.append(f)
        return f

    monkeypatch.setattr(lc.np, "load", spy)
    folder, lyr, em = _song(tmp_path)
    lc.build(lc.find_song(folder, lyr), em_path=em)
    assert opened and all(f.fid is None for f in opened)


def test_emissions_are_cached_per_song(tmp_path, monkeypatch):
    folder, lyr, em = _song(tmp_path)
    calls = []

    def fake_emissions(wav, out, lang):
        calls.append(out)
        import shutil
        shutil.copy(em, out)

    monkeypatch.setattr(lc, "emissions", fake_emissions)
    lc.build(lc.find_song(folder, lyr))
    lc.build(lc.find_song(folder, lyr))
    assert len(calls) == 1 and calls[0] == lyr / "_cache" / f"{folder.name}.npz"


def _line_frames(words_at):
    """[(word, first_frame)] -> char frames, 2 frames per char, '|' before words."""
    out = []
    for i, (w, f) in enumerate(words_at):
        if i:
            out.append(("|", f - 2))
        out += [(ch, f + 2 * k) for k, ch in enumerate(w)]
    return out


def test_lyric_line_not_in_the_recording_is_skipped_not_squeezed():
    """Lyrics list the chorus line 3 times, the singer sings it twice.

    Without line skipping the extra line is crammed between the others and
    drags the next line into the instrumental gap (real case: "Мой друг",
    lines 15-19, 2026-09-24)."""
    sung = [("мой", 10), ("друг", 20), ("да", 60), ("мой", 100), ("друг", 110),
            ("да", 150), ("вот", 300)]
    lp, t = _emissions(_line_frames(sung), T=360)
    lines = [["мой", "друг", "да"], ["мой", "друг", "да"], ["мой", "друг", "да"], ["вот"]]
    words = lc.align_words(lines, lp, t, VOCAB, blank=0)
    skipped = sorted({w.line for w in words if w.skipped})
    assert len(skipped) == 1 and skipped[0] in (0, 1, 2)
    kept = [w for w in words if not w.skipped]
    assert [w.start_ms for w in kept] == pytest.approx(
        [20 * f for _w, f in sung], abs=1e-6)
    assert all(w.start_ms is None for w in words if w.skipped)


@pytest.mark.parametrize("where", ["first", "last"])
def test_leading_or_trailing_unsung_line_is_skipped(where):
    sung = [("раз", 20), ("два", 80)]
    lp, t = _emissions(_line_frames(sung), T=200)
    extra = ["ещё", "строка"]
    lines = ([extra] if where == "first" else []) + [["раз", "два"]] + ([extra] if where == "last" else [])
    words = lc.align_words(lines, lp, t, VOCAB, blank=0)
    kept = [w for w in words if not w.skipped]
    assert [w.text for w in kept] == ["раз", "два"]
    assert [w.start_ms for w in kept] == pytest.approx([400.0, 1600.0])


def test_sung_but_poorly_heard_line_is_kept():
    """Low-confidence characters must not make the aligner drop a real line."""
    sung = [("мой", 10), ("друг", 20), ("да", 60)]
    lp, t = _emissions(_line_frames(sung), T=120)
    # the model hears "да" only weakly (blank dominates, letters still ahead of others)
    # (the line-break separator too: nothing about it is clear)
    for f, ch in ((58, "|"), (60, "д"), (62, "а")):
        lp[f, :] = np.log(1e-4)
        lp[f, 0] = np.log(0.6)
        lp[f, VOCAB.index(ch)] = np.log(0.3)
    words = lc.align_words([["мой", "друг"], ["да"]], lp, t, VOCAB, blank=0)
    assert not any(w.skipped for w in words)
    assert words[2].start_ms == pytest.approx(1200.0)


def _aw(line, text, a=None, b=None, skipped=False):
    return lc.AlignedWord(line=line, text=text, norm=text, start_ms=a, end_ms=b, skipped=skipped)


def test_skipped_line_with_voice_in_its_gap_is_charted_from_the_voice():
    """Model heard no letters (quiet repeat), but the vocal is voiced there."""
    vt = np.arange(0.0, 10000.0, 10.0)
    voiced = np.zeros(vt.size, bool)
    voiced[(vt >= 1000) & (vt < 1800)] = True            # line 0, aligned
    voiced[(vt >= 4000) & (vt < 4400)] = True            # line 1 sung, unheard
    voiced[(vt >= 5000) & (vt < 5400)] = True
    voiced[(vt >= 8000) & (vt < 8800)] = True            # line 2, aligned
    words = [_aw(0, "мама", 1000, 1800), _aw(1, "мой", skipped=True), _aw(1, "друг", skipped=True),
             _aw(2, "папа", 8000, 8800)]
    syls, filled = lc.voice_fill(words, vt, voiced, sec_per_syl=0.4)
    assert filled == [1]
    assert [s.text for s in syls] == ["мой", "друг"] and all(s.word_start for s in syls)
    # each syllable sits on voiced audio, in order, inside the gap
    assert syls[0].start_ms == pytest.approx(4000, abs=15) and syls[0].end_ms <= 4420
    assert syls[1].start_ms == pytest.approx(5000, abs=15) and syls[1].end_ms <= 5420


def test_skipped_line_without_voice_stays_out():
    vt = np.arange(0.0, 10000.0, 10.0)
    voiced = np.zeros(vt.size, bool)
    voiced[(vt >= 1000) & (vt < 1800)] = True
    voiced[(vt >= 4000) & (vt < 4200)] = True            # a breath, not a line
    voiced[(vt >= 8000) & (vt < 8800)] = True
    words = [_aw(0, "мама", 1000, 1800), _aw(1, "мой", skipped=True), _aw(1, "друг", skipped=True),
             _aw(2, "папа", 8000, 8800)]
    syls, filled = lc.voice_fill(words, vt, voiced, sec_per_syl=0.4)
    assert syls == [] and filled == []


def test_voice_fill_piece_never_spans_a_silence():
    vt = np.arange(0.0, 10000.0, 10.0)
    voiced = np.zeros(vt.size, bool)
    voiced[(vt >= 1000) & (vt < 1800)] = True
    voiced[(vt >= 4000) & (vt < 4300)] = True
    voiced[(vt >= 5000) & (vt < 5500)] = True
    voiced[(vt >= 8000) & (vt < 8800)] = True
    words = [_aw(0, "мама", 1000, 1800), _aw(1, "мой", skipped=True), _aw(1, "друг", skipped=True),
             _aw(2, "папа", 8000, 8800)]
    syls, _ = lc.voice_fill(words, vt, voiced, sec_per_syl=0.3)
    for s in syls:
        m = (vt >= s.start_ms) & (vt < s.end_ms)
        assert voiced[m].all(), (s.text, s.start_ms, s.end_ms)


def test_build_charts_a_quiet_line_from_the_voice(tmp_path):
    from singer.chart.ultrastar import UltraStarParser

    folder, lyr, em = _song(tmp_path, quiet_line=True)
    rep = lc.build(lc.find_song(folder, lyr), em_path=em)
    notes = [n for p in UltraStarParser.parse(folder / "Тест - Песня.txt").phrases for n in p.notes]
    assert [n.text for n in notes] == ["ма", " ма", "ла", " ла", " ла", "да"]
    assert [n.start_ms for n in notes[:2]] == pytest.approx([1000, 2000], abs=30)  # untouched
    for la in notes[2:5]:
        assert 2750 <= la.start_ms and la.end_ms <= 3850 and la.midi == 62
    assert rep["voice_only_lines"] == [2] and rep["not_sung_lines"] == []


def test_octave_slips_inside_a_line_are_folded_and_real_leaps_kept():
    syls = [lc.Syl(0, "а", 0, 100, midi=50), lc.Syl(0, "б", 100, 200, midi=62),   # slip +12
            lc.Syl(0, "в", 200, 300, midi=52), lc.Syl(0, "г", 300, 400, midi=39),  # slip -13
            lc.Syl(0, "д", 400, 500, midi=59),                                    # leap +7: kept
            lc.Syl(1, "е", 500, 600, midi=70), lc.Syl(1, "ж", 600, 700, midi=71),  # other line
            lc.Syl(1, "з", 700, 800, midi=40, freestyle=True),   # unvoiced: not in the median
            lc.Syl(1, "и", 800, 900, midi=40, freestyle=True)]
    assert lc.smooth_octaves(syls) == 4
    assert [s.midi for s in syls] == [50, 50, 52, 51, 59, 70, 71, 76, 76]


def test_register_follows_the_reference_by_whole_octaves():
    syls = [lc.Syl(0, str(i), i * 100.0, i * 100.0 + 90, midi=m)
            for i, m in enumerate([47, 49, 50, 52, 50, 49])]
    ref = [(i * 100.0, i * 100.0 + 90, m) for i, m in enumerate([59, 61, 74, 64, 62, 61])]
    assert lc.song_octave_from_reference(syls, ref) == 1
    assert [s.midi for s in syls] == [59, 61, 62, 64, 62, 61]    # detail from YIN, not ref
    few = [lc.Syl(0, "a", 0, 90, midi=47)]
    assert lc.song_octave_from_reference(few, ref) == 0 and few[0].midi == 47


def test_soft_sung_passage_counts_as_voiced():
    """A soft bridge (20 dB under the chorus) must not become freestyle."""
    sr = 16000
    rng = np.random.default_rng(0)
    loud = _tone(57, 6 * sr)                      # 6 s chorus
    soft = 0.1 * _tone(60, 2 * sr)                # 2 s bridge, -20 dB
    quiet = 0.003 * rng.standard_normal(2 * sr).astype(np.float32)   # 2 s pause
    vocal = np.concatenate([loud, soft, quiet]).astype(np.float32)
    vt, vmidi, voiced = lc.pitch_track(vocal)
    bridge = (vt > 6200) & (vt < 7800)
    pause = vt > 8200
    assert voiced[bridge].mean() > 0.8
    assert np.median(vmidi[bridge & voiced]) == pytest.approx(60, abs=0.5)
    assert voiced[pause].mean() < 0.1
