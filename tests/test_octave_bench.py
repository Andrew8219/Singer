"""Task 21C tooling: tools/octave_bench.py and tools/record_notes.py.

The benchmark answers one narrow question on real vocals — when YIN and
SwiftF0 disagree by ~1-2 octaves, who is right — so the tests pin the
labelling, the frame pairing, the conflict rule and the accounting, with a
fake second backend whose octave errors are known in advance.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from singer.config.store import ConfigStore
from singer.pitch.base import PitchFrame

TOOLS = Path(__file__).resolve().parent.parent / "tools"


def _load(name):
    sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve their module by name
    spec.loader.exec_module(mod)
    return mod


ob = _load("octave_bench")


@pytest.mark.parametrize("name,midi", [
    ("A4", 69), ("A3", 57), ("C4", 60), ("C#3", 49), ("Db3", 49),
    ("E2", 40), ("B-1", 11), ("a3", 57),
])
def test_note_names(name, midi):
    assert ob.note_to_midi(name) == midi


def test_bad_note_name_fails_loudly():
    with pytest.raises(ValueError):
        ob.note_to_midi("H3")


def test_stem_gives_truth_and_condition():
    assert ob.parse_stem("A3_minus_2") == (57, "minus")
    assert ob.parse_stem("C4") == (60, "unknown")


def test_match_frames_pairs_nearest_within_tolerance():
    a = np.array([0.0, 10.0, 20.0, 30.0])
    b = np.array([1.0, 17.0, 33.0, 100.0])
    assert ob.match_frames(a, b, 4.0) == [(0, 0), (2, 1), (3, 2)]


def _track(times, midis):
    t = np.asarray(times, float)
    m = np.asarray(midis, float)
    return ob.Track(t, m, 440.0 * 2 ** ((m - 69) / 12))


def test_conflict_rule_and_who_is_right():
    yin = _track([0, 10, 20, 30, 40], [57, 57, 45.0, 57.3, 57])
    swf = _track([0, 10, 20, 30, 40], [57, 69, 57.0, 69.0, 64])
    matched, rows = ob.find_conflicts(yin, swf, truth_midi=57, tol_cents=50, match_ms=5)
    assert matched == 5
    # t=10: swift an octave up (swift wrong); t=20: yin an octave down
    # (yin wrong); t=30: 1170 c apart, still a conflict (swift wrong);
    # t=40: a fifth apart -> not an octave conflict.
    assert [r["t_ms"] for r in rows] == [10.0, 20.0, 30.0]
    assert [(r["yin_right"], r["swift_right"]) for r in rows] == [
        (True, False), (False, True), (True, False)]


def test_backend_stats_octave_rate_mae_jitter():
    s = ob.BackendStats()
    s.add(_track([0, 10, 20, 30], [57.2, 57.2, 69.2, 57.2]), 57)
    r = s.row()
    assert r["voiced"] == 4
    assert r["octave_err_pct"] == pytest.approx(25.0)
    assert r["mae_cents"] == pytest.approx(20.0)      # in-octave error survives
    assert r["jitter_cents"] == pytest.approx(1200.0)  # median of 0, 1200, 1200


# ---- end to end with WAVs on disk ---------------------------------------

def _harmonic(midi, seconds=1.2, sr=48000):
    f0 = 440.0 * 2 ** ((midi - 69) / 12)
    t = np.arange(int(seconds * sr)) / sr
    y = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 6))
    return (0.3 * y / np.max(np.abs(y))).astype(np.float32)


class _FakeSwift:
    """Second backend with a known octave slip on every third frame."""
    name = "fake_swift"

    def __init__(self, yin):
        self._yin = yin

    def process_block(self, audio, t0):
        out = []
        for i, f in enumerate(self._yin.process_block(audio, t0)):
            hz = f.f0_hz * (2.0 if i % 3 == 0 else 1.0)
            out.append(PitchFrame(f.song_time_ms, hz, 0.99, f.rms_db))
        return out


def test_run_end_to_end_counts_and_saves_conflicts(tmp_path):
    import soundfile as sf
    from singer.pitch.backend_yin import YinBackend

    rec = tmp_path / "rec"
    rec.mkdir()
    sf.write(str(rec / "A3_tishina_1.wav"), _harmonic(57), 48000, subtype="FLOAT")
    sf.write(str(rec / "E3_minus_1.wav"), _harmonic(52), 48000, subtype="FLOAT")
    (rec / "notes.txt").write_text("ignored", encoding="utf-8")
    cfg = ConfigStore().default
    yin = YinBackend(cfg)
    out = tmp_path / "out"
    per = ob.run(rec, out, edge_ms=150, tol_cents=50, match_ms=5, config=cfg,
                 backends=(yin, _FakeSwift(yin)))
    assert set(per) == {"tishina", "minus"}
    for cond, c in per.items():
        y, s, cs = c["yin"].row(), c["swift"].row(), c["conf"]
        assert y["voiced"] > 50 and y["octave_err_pct"] == 0.0, cond
        assert s["octave_err_pct"] == pytest.approx(100.0 / 3, abs=3.0), cond
        assert cs.conflicts == c["swift"].octave_errors
        assert cs.yin_right == cs.conflicts and cs.swift_right == 0 and cs.both_wrong == 0
    saved = np.load(out / "octave_conflicts" / "tishina.npz")
    assert saved["audio"].shape == (per["tishina"]["conf"].conflicts, 1024)
    assert int(saved["sample_rate"]) == 16000
    report = ob.format_report(per, swift_available=True)
    assert "| tishina | yin |" in report and "YIN right" in report


def test_run_without_swift_reports_yin_only(tmp_path):
    import soundfile as sf
    from singer.pitch.backend_yin import YinBackend

    rec = tmp_path / "rec"
    rec.mkdir()
    sf.write(str(rec / "A3_tishina_1.wav"), _harmonic(57), 48000, subtype="FLOAT")
    cfg = ConfigStore().default
    per = ob.run(rec, tmp_path / "out", edge_ms=150, tol_cents=50, match_ms=5,
                 config=cfg, backends=(YinBackend(cfg), None))
    assert per["tishina"]["yin"].voiced > 50
    report = ob.format_report(per, swift_available=False)
    assert "SwiftF0 unavailable" in report
    assert not (tmp_path / "out" / "octave_conflicts").exists()


def test_labels_csv_splits_one_file_into_notes(tmp_path):
    import soundfile as sf
    from singer.pitch.backend_yin import YinBackend

    rec = tmp_path / "rec"
    rec.mkdir()
    audio = np.concatenate([_harmonic(57), _harmonic(64)])
    sf.write(str(rec / "scale_tishina.wav"), audio, 48000, subtype="FLOAT")
    (rec / "labels.csv").write_text(
        "file,start_ms,end_ms,note\n"
        "scale_tishina.wav,0,1200,A3\n"
        "scale_tishina.wav,1200,2400,E4\n", encoding="utf-8")
    cfg = ConfigStore().default
    per = ob.run(rec, tmp_path / "out", edge_ms=150, tol_cents=50, match_ms=5,
                 config=cfg, backends=(YinBackend(cfg), None))
    y = per["tishina"]["yin"]
    assert per["tishina"]["files"] == 2 and y.octave_errors == 0 and y.voiced > 100


# ---- recorder helpers (no audio device needed) ---------------------------

def test_recorder_names_and_reference_tone():
    rn = _load("record_notes")
    assert rn.out_name("A3", "minus", 2) == "A3_minus_2.wav"
    assert ob.parse_stem(Path(rn.out_name("C#4", "tishina", 1)).stem) == (61, "tishina")
    tone = rn.reference_tone(57, 1.0, rate=16000)
    assert tone.dtype == np.float32 and tone.size == 16000
    assert np.max(np.abs(tone)) <= 0.2 + 1e-6
    spec = np.abs(np.fft.rfft(tone))
    assert abs(np.argmax(spec) - 220) <= 1  # fundamental dominates: A3 = 220 Hz


def test_backing_is_found_by_a_latin_piece_of_the_name(tmp_path):
    rn = _load("record_notes")
    song = tmp_path / "Martin - Целый мир"
    song.mkdir()
    minus = song / "Unknown Artist - Martin_-_celyjj_mir_1 [Karaoke].mp3"
    plus = song / "Martin_-_celyjj_mir_1 (плюс, с вокалом).mp3"
    minus.write_bytes(b"x")
    plus.write_bytes(b"x")
    assert rn.find_backing("celyjj_mir", tmp_path) == minus      # minus preferred
    assert rn.find_backing(str(plus), tmp_path) == plus          # a real path wins
    with pytest.raises(SystemExit):
        rn.find_backing("no_such_song", tmp_path)
    other = tmp_path / "B"
    other.mkdir()
    (other / "celyjj_mir_2 [Karaoke].mp3").write_bytes(b"x")
    with pytest.raises(SystemExit, match="several"):
        rn.find_backing("celyjj_mir", tmp_path)
