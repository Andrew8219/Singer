"""singer.library.importer — in-app song import (no Qt, fake child processes)."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from singer.library import importer as im
from singer.library.catalog import read_headers

REPO = Path(__file__).resolve().parent.parent


# ---- a fake UltraSinger / lyrics_chart --------------------------------------

def _chart_text(artist, title, mp3):
    return (f"#ARTIST:{artist}\n#TITLE:{title}\n#MP3:{mp3}\n#BPM:300\n#GAP:0\n"
            ": 0 20 0 Мой\n: 25 20 2  друг\n- 60\n: 70 20 4 да\nE\n")


class FakeRunner:
    """Plays UltraSinger and lyrics_chart: prints their lines, writes their files."""

    def __init__(self, us_lines=None, us_rc=0, lyrics_rc=0, block_on=None):
        self.calls: list[list[str]] = []
        self.us_lines = us_lines if us_lines is not None else [
            "\x1b[92m[UltraSinger]\x1b[0m Full Automatic Mode",
            "[UltraSinger] Separating vocals from audio with demucs with model htdemucs and cuda as worker.",
            " 45%|████▌     | 10/22 [00:03<00:04]",
            "100%|██████████| 22/22 [00:07<00:00]",
            "[UltraSinger] Loading whisper with model large-v2 and cuda as worker",
            "[UltraSinger] Transcribing C:/x.wav",
            "[UltraSinger] Pitching with SwiftF0",
            "[UltraSinger] Creating UltraStar file",
        ]
        self.us_rc = us_rc
        self.lyrics_rc = lyrics_rc
        self.block_on = block_on      # line after which to wait for cancel

    def run(self, cmd, on_line, cancel, cwd=None):
        self.calls.append(list(cmd))
        script = Path(cmd[1]).name
        if script == "singer_import_runner.py":
            return self._ultrasinger(cmd, on_line, cancel)
        if script == "lyrics_chart.py":
            return self._lyrics(cmd, on_line)
        raise AssertionError(cmd)

    def _ultrasinger(self, cmd, on_line, cancel):
        cache = Path(cmd[cmd.index("--cache-dir") + 1])
        out = Path(cmd[cmd.index("-o") + 1])
        (cache / "separated" / "htdemucs" / "x").mkdir(parents=True, exist_ok=True)
        (cache / "separated" / "htdemucs" / "x" / "vocals.wav").write_bytes(b"partial")
        for line in self.us_lines:
            on_line(line)
            if self.block_on and self.block_on in line:
                for _ in range(200):
                    if cancel.is_set():
                        raise im.ImportCancelled()
                    time.sleep(0.01)
        if self.us_rc:
            return self.us_rc
        song = out / "Unknown Artist - x"
        song.mkdir(parents=True)
        (song / "Unknown Artist - x.txt").write_text(
            _chart_text("Unknown Artist", "x", "Unknown Artist - x.mp3"), encoding="utf-8")
        (song / "Unknown Artist - x.mp3").write_bytes(b"orig" * 5000)
        (song / "Unknown Artist - x [Karaoke].txt").write_text(
            _chart_text("Unknown Artist", "x [Karaoke]", "Unknown Artist - x [Karaoke].mp3"),
            encoding="utf-8")
        (song / "Unknown Artist - x [Karaoke].mp3").write_bytes(b"minus" * 5000)
        (cache / "whisper_large-v2.json").write_text("{}", encoding="utf-8")
        return 0

    def _lyrics(self, cmd, on_line):
        name = cmd[2]
        songs = Path(cmd[cmd.index("--songs-dir") + 1])
        lyr = Path(cmd[cmd.index("--lyrics-dir") + 1]) / f"{name}.txt"
        assert lyr.is_file(), "lyrics file must exist before lyrics_chart runs"
        on_line("  vocal = plus - minus (lag 0 samples)")
        on_line("  emissions: 900 frames x 39 chars (cuda); blank=0")
        if self.lyrics_rc:
            on_line("FAILED x: boom")
            return self.lyrics_rc
        chart = songs / name / f"{name}.txt"
        chart.write_text(chart.read_text(encoding="utf-8").replace(": 70 20 4 да", ": 70 20 4 ЛИРИКА"),
                         encoding="utf-8")
        report = Path(cmd[cmd.index("--report") + 1])
        report.write_text(json.dumps([{"song": name, "new": {"sung_covered": 0.96}}]),
                          encoding="utf-8")
        return 0


def _paths(tmp_path) -> im.ImportPaths:
    p = im.ImportPaths.for_repo(REPO, songs_dir=tmp_path / "Songs")
    us_py = tmp_path / "us_python"
    us_py.write_text("")
    p.ultrasinger_python = us_py
    us_root = tmp_path / "UltraSinger"
    us_root.mkdir(exist_ok=True)
    (us_root / "singer_import_runner.py").write_text("")
    p.ultrasinger_root = us_root
    p.ffmpeg_bin = _fake_ffmpeg(tmp_path / "ffmpeg_bin")
    return p


def _fake_ffmpeg(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    exe = ".exe" if sys.platform == "win32" else ""
    for n in ("ffmpeg", "ffprobe"):
        (folder / f"{n}{exe}").write_bytes(b"")
    return folder


def _audio(tmp_path, name="Egor_Nats_-_MOJJ_DRUG.mp3", data=b"ID3" + b"\x01" * 20000) -> Path:
    a = tmp_path / "in" / name
    a.parent.mkdir(parents=True, exist_ok=True)
    a.write_bytes(data)
    return a


def _job(tmp_path, runner, **req):
    req.setdefault("audio", _audio(tmp_path))
    req.setdefault("artist", "Егор Натс")
    req.setdefault("title", "Мой друг")
    updates = []
    job = im.ImportJob(im.ImportRequest(**req), _paths(tmp_path), runner=runner,
                       on_update=lambda p, msg: updates.append((p.overall(), dict(p.state), msg)))
    return job, updates


# ---- the job -------------------------------------------------------------

def test_import_builds_song_folder_with_minus_and_plus(tmp_path):
    runner = FakeRunner()
    job, updates = _job(tmp_path, runner)
    res = job.run()
    folder = tmp_path / "Songs" / "Егор Натс - Мой друг"
    assert res.folder == folder and not res.reused_cache
    minus = folder / "Егор Натс - Мой друг.txt"
    plus = folder / "Егор Натс - Мой друг (плюс).txt"
    h = read_headers(minus)
    assert (h["ARTIST"], h["TITLE"]) == ("Егор Натс", "Мой друг")
    assert h["MP3"] == "Unknown Artist - x [Karaoke].mp3"          # the karaoke chart was picked
    assert (folder / h["MP3"]).read_bytes().startswith(b"minus")
    hp = read_headers(plus)
    assert hp["MP3"] == "Egor_Nats_-_MOJJ_DRUG (плюс, с вокалом).mp3"
    assert (folder / hp["MP3"]).read_bytes().startswith(b"ID3")
    # nothing left behind
    assert list((tmp_path / "Songs" / ".staging").iterdir()) == []
    # steps and progress
    assert all(v == im.DONE for v in job.progress.state.values())
    overall = [u[0] for u in updates]
    assert overall == sorted(overall) and overall[-1] == pytest.approx(1.0)
    cmd = runner.calls[0]
    assert cmd[cmd.index("--demucs") + 1] == "htdemucs" and cmd[cmd.index("--language") + 1] == "ru"
    # Demucs' percentage moved the separation step inside the step
    assert any(st["separate"] == im.RUNNING and 0.2 < ov < 0.5 for ov, st, _ in updates)


def test_same_audio_again_reuses_the_cache_without_ultrasinger(tmp_path):
    audio = _audio(tmp_path)
    job, _ = _job(tmp_path, FakeRunner(), audio=audio)
    job.run()
    runner2 = FakeRunner()
    job2, _ = _job(tmp_path, runner2, audio=audio, title="Мой друг 2")
    res = job2.run()
    assert runner2.calls == [] and res.reused_cache
    assert {job2.progress.state[s] for s in ("separate", "transcribe", "pitch")} == {im.CACHED}
    assert (tmp_path / "Songs" / "Егор Натс - Мой друг 2" / "Егор Натс - Мой друг 2.txt").is_file()


def test_accurate_quality_uses_ft_model_and_its_own_cache(tmp_path):
    audio = _audio(tmp_path)
    _job(tmp_path, FakeRunner(), audio=audio)[0].run()
    runner = FakeRunner()
    job, _ = _job(tmp_path, runner, audio=audio, quality="accurate", replace_existing=True)
    job.run()
    cmd = runner.calls[0]
    assert cmd[cmd.index("--demucs") + 1] == "htdemucs_ft"
    keys = sorted(p.name for p in (tmp_path / "Songs" / ".import_cache").iterdir())
    assert [k.split("_")[1] for k in keys] == ["accurate", "fast"]


def test_lyrics_step_uses_import_cache_and_saves_the_text(tmp_path):
    runner = FakeRunner()
    job, _ = _job(tmp_path, runner, lyrics_text="[Припев]\nМой друг\nда\n")
    res = job.run()
    assert job.steps[-2:] == ["lyrics", "save"]
    lcmd = runner.calls[1]
    assert Path(lcmd[lcmd.index("--cache-dir") + 1]).parent.name == ".import_cache"
    assert "--strict" in lcmd
    assert res.lyrics_report["new"]["sung_covered"] == 0.96
    folder = tmp_path / "Songs" / "Егор Натс - Мой друг"
    assert "ЛИРИКА" in (folder / "Егор Натс - Мой друг.txt").read_text(encoding="utf-8")
    saved = tmp_path / "Songs" / "lyrics" / "Егор Натс - Мой друг.txt"
    assert saved.read_text(encoding="utf-8") == "[Припев]\nМой друг\nда\n"


def test_failed_lyrics_step_still_saves_the_song_with_a_warning(tmp_path):
    job, _ = _job(tmp_path, FakeRunner(lyrics_rc=1), lyrics_text="Мой друг\n")
    res = job.run()
    assert job.progress.state["lyrics"] == im.FAILED and job.progress.state["save"] == im.DONE
    assert res.warnings and "Текст не удалось выровнять" in res.warnings[0]
    assert (res.folder / "Егор Натс - Мой друг.txt").is_file()


def test_cancel_leaves_library_untouched_and_drops_partial_stems(tmp_path):
    runner = FakeRunner(block_on="45%")
    job, _ = _job(tmp_path, runner)
    threading.Timer(0.05, job.cancel).start()
    with pytest.raises(im.ImportCancelled):
        job.run()
    songs = tmp_path / "Songs"
    assert not (songs / "Егор Натс - Мой друг").exists()
    assert list((songs / ".staging").iterdir()) == []
    cache = next((songs / ".import_cache").iterdir())
    assert not (cache / "us_cache" / "separated").exists()    # cut-off stems not reused
    assert not (cache / "meta.json").exists()
    assert job.progress.state["separate"] == im.FAILED


def test_out_of_memory_is_explained_and_names_the_running_step(tmp_path):
    lines = ["[UltraSinger] Separating vocals from audio with demucs",
             "[UltraSinger] Loading whisper with model large-v2 and cuda as worker",
             "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB"]
    job, _ = _job(tmp_path, FakeRunner(us_lines=lines, us_rc=1))
    with pytest.raises(im.ImportFailure) as ei:
        job.run()
    assert "видеопамяти" in ei.value.message and ei.value.step == "transcribe"
    assert "CUDA out of memory" in ei.value.details
    assert job.progress.state["separate"] == im.DONE
    assert job.progress.state["transcribe"] == im.FAILED
    assert not (tmp_path / "Songs" / "Егор Натс - Мой друг").exists()


def test_existing_song_needs_replace_and_old_one_goes_to_trash(tmp_path):
    audio = _audio(tmp_path)
    _job(tmp_path, FakeRunner(), audio=audio)[0].run()
    job, _ = _job(tmp_path, FakeRunner(), audio=audio)
    with pytest.raises(im.ImportFailure) as ei:
        job.run()
    assert "уже есть" in ei.value.message and ei.value.step == "check"
    (tmp_path / "Songs" / "Егор Натс - Мой друг" / "marker").write_text("old")
    _job(tmp_path, FakeRunner(), audio=audio, replace_existing=True)[0].run()
    trash = list((tmp_path / "Songs" / ".trash").iterdir())
    assert len(trash) == 1 and (trash[0] / "marker").read_text() == "old"
    assert not (tmp_path / "Songs" / "Егор Натс - Мой друг" / "marker").exists()


@pytest.mark.parametrize("change,needle", [
    ({"artist": " "}, "исполнителя"),
    ({"title": "!!!"}, "ни одной буквы"),
    ({"audio": Path("/no/such.mp3")}, "не найден"),
    ({"lyrics_text": "[Куплет]\n\n"}, "нет ни одной строки"),
    ({"quality": "ultra"}, "Неизвестное качество"),
])
def test_bad_requests_fail_at_check_with_plain_words(tmp_path, change, needle):
    job, _ = _job(tmp_path, FakeRunner(), **change)
    with pytest.raises(im.ImportFailure) as ei:
        job.run()
    assert needle in ei.value.message and ei.value.step == "check"


def test_wrong_format_and_tiny_file_are_rejected(tmp_path):
    for name, data, needle in (("song.txt", b"x" * 20000, "не поддерживается"),
                               ("song.mp3", b"x" * 100, "слишком маленький")):
        job, _ = _job(tmp_path, FakeRunner(), audio=_audio(tmp_path, name, data))
        with pytest.raises(im.ImportFailure) as ei:
            job.run()
        assert needle in ei.value.message


def test_missing_ultrasinger_is_explained(tmp_path):
    job, _ = _job(tmp_path, FakeRunner())
    job.paths.ultrasinger_python = tmp_path / "nope"
    with pytest.raises(im.ImportFailure) as ei:
        job.run()
    assert "UltraSinger" in ei.value.message


def test_missing_singer_runner_in_ultrasinger_points_to_setup(tmp_path):
    runner = FakeRunner()
    job, _ = _job(tmp_path, runner)
    (job.paths.ultrasinger_root / "singer_import_runner.py").unlink()
    with pytest.raises(im.ImportFailure) as ei:
        job.run()
    assert ei.value.step == "check"
    assert "setup_ultrasinger.py" in ei.value.message
    assert runner.calls == []


def test_missing_ffmpeg_fails_at_check(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    runner = FakeRunner()
    job, _ = _job(tmp_path, runner)
    job.paths.ffmpeg_bin = tmp_path / "no_ffmpeg"
    with pytest.raises(im.ImportFailure) as ei:
        job.run()
    assert ei.value.step == "check"
    assert "FFmpeg" in ei.value.message
    assert runner.calls == []


def test_project_ffmpeg_goes_on_child_path_without_mutating_singer(tmp_path, monkeypatch):
    old_path = str(tmp_path / "system")
    monkeypatch.setenv("PATH", old_path)
    job, _ = _job(tmp_path, FakeRunner())
    assert im.ultrasinger_problem(job.paths) is None
    messages = []
    cmd = [sys.executable, "-c", "import os; print(os.environ['PATH'])"]
    assert im.SubprocessRunner(job.paths).run(cmd, messages.append, threading.Event()) == 0
    assert messages == [str(job.paths.ffmpeg_bin) + os.pathsep + old_path]
    assert os.environ["PATH"] == old_path


# ---- lyrics only ---------------------------------------------------------

def test_lyrics_update_runs_only_the_lyrics_step(tmp_path):
    _job(tmp_path, FakeRunner())[0].run()
    runner = FakeRunner()
    folder = tmp_path / "Songs" / "Егор Натс - Мой друг"
    job = im.LyricsUpdateJob(folder, "Мой друг\nда\n", _paths(tmp_path), runner=runner)
    job.run()
    assert [Path(c[1]).name for c in runner.calls] == ["lyrics_chart.py"]
    c = runner.calls[0]
    assert Path(c[c.index("--cache-dir") + 1]) == tmp_path / "Songs" / "lyrics" / "_cache"
    assert "ЛИРИКА" in (folder / "Егор Натс - Мой друг.txt").read_text(encoding="utf-8")


def test_failed_lyrics_update_restores_previous_text(tmp_path):
    _job(tmp_path, FakeRunner())[0].run()
    lyr = tmp_path / "Songs" / "lyrics" / "Егор Натс - Мой друг.txt"
    lyr.parent.mkdir(parents=True, exist_ok=True)
    lyr.write_text("старый\n", encoding="utf-8")
    folder = tmp_path / "Songs" / "Егор Натс - Мой друг"
    job = im.LyricsUpdateJob(folder, "новый\n", _paths(tmp_path), runner=FakeRunner(lyrics_rc=1))
    with pytest.raises(im.ImportFailure):
        job.run()
    assert lyr.read_text(encoding="utf-8") == "старый\n"


# ---- helpers ---------------------------------------------------------------

def test_log_parser_moves_forward_only_and_reads_percent():
    log = im.UltraSingerLog()
    assert log.feed("[UltraSinger] Separating vocals from audio with demucs") == ("separate", 0.0, False)
    assert log.feed(" 37%|███▋      | 8/22") == ("separate", 0.37, False)
    assert log.feed("[UltraSinger] Loading whisper with model large-v2") == ("transcribe", 0.05, False)
    assert log.feed("[UltraSinger] Separating vocals again?") is None      # never backwards
    assert log.feed("[UltraSinger] cache reusing cached pitch data") == ("pitch", 1.0, True)
    assert log.feed(" 50%|█████") is None                                  # no % for pitch
    assert log.feed("hello") is None


@pytest.mark.parametrize("line,needle", [
    ("torch.OutOfMemoryError: CUDA out of memory", "видеопамяти"),
    ("[UltraSinger] Error: FFmpeg is not available", "FFmpeg"),
    ("Invalid data found when processing input", "не читается как аудио"),
    ("urllib.error.URLError: <urlopen error [Errno 11001]>", "интернет"),
    ("ModuleNotFoundError: No module named 'whisperx'", "whisperx"),
    ("OSError: [Errno 28] No space left on device", "место"),
    ("some other traceback", "«Распознавание слов» (код 3)"),
])
def test_explain_failure(line, needle):
    assert needle in im.explain_failure(["ok", line], 3, "transcribe")


def test_names_guesses_and_counts():
    assert im.folder_name(" Егор  Натс ", "Мой друг!") == "Егор Натс - Мой друг"
    assert im.guess_artist_title(Path("Egor_Nats_-_MOJJ_DRUG.mp3")) == ("Egor Nats", "MOJJ DRUG")
    assert im.guess_artist_title(Path("Кино - Группа крови.flac")) == ("Кино", "Группа крови")
    assert im.guess_artist_title(Path("track01.mp3")) == ("", "track01")
    assert im.lyrics_line_count("[Куплет]\nраз\n\n  два  \n[Припев]\n") == 2
    assert im.lyrics_line_count(None) == 0


def test_demucs_ft_weights_detection(tmp_path):
    hub = tmp_path / "hub"
    hub.mkdir()
    assert not im.demucs_ft_downloaded(hub)
    for sig in im.DEMUCS_FT_SIGS[:3]:
        (hub / f"{sig}-aaaa.th").write_bytes(b"")
    assert not im.demucs_ft_downloaded(hub)
    (hub / f"{im.DEMUCS_FT_SIGS[3]}-bbbb.th").write_bytes(b"")
    assert im.demucs_ft_downloaded(hub)
    assert not im.demucs_ft_downloaded(tmp_path / "missing")


# ---- the real process runner ----------------------------------------------

def test_subprocess_runner_splits_carriage_returns():
    lines = []
    code = "import sys; sys.stdout.write('a\\r 10%|x\\r 20%|y\\nb\\n'); sys.stdout.flush(); sys.exit(3)"
    rc = im.SubprocessRunner().run([sys.executable, "-c", code], lines.append, threading.Event())
    assert rc == 3 and lines == ["a", " 10%|x", " 20%|y", "b"]


def test_subprocess_runner_cancel_kills_the_child_tree(tmp_path):
    marker = tmp_path / "grandchild_alive"
    grandchild = tmp_path / "grandchild.py"
    grandchild.write_text(f"import time\ntime.sleep(3)\nopen({str(marker)!r}, 'w').close()\n")
    parent = tmp_path / "parent.py"
    parent.write_text(
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, {str(grandchild)!r}])\n"
        "print('started', flush=True)\n"
        "time.sleep(30)\n")
    cancel = threading.Event()
    lines = []

    def on_line(line):
        lines.append(line)
        cancel.set()

    t0 = time.monotonic()
    with pytest.raises(im.ImportCancelled):
        im.SubprocessRunner().run([sys.executable, str(parent)], on_line, cancel)
    assert time.monotonic() - t0 < 10 and lines == ["started"]
    time.sleep(3.5)
    assert not marker.exists()          # the grandchild died with its parent


def test_picks_the_chart_that_plays_the_instrumental(tmp_path):
    out = tmp_path / "out" / "song"
    out.mkdir(parents=True)
    # the with-vocal chart sorts FIRST: file order must not decide
    (out / "A song.txt").write_text(_chart_text("a", "a", "A song.mp3"), encoding="utf-8")
    (out / "A song.mp3").write_bytes(b"x")
    (out / "B song [Karaoke].txt").write_text(_chart_text("a", "a", "B song [Karaoke].mp3"),
                                              encoding="utf-8")
    (out / "B song [Karaoke].mp3").write_bytes(b"x")
    chart, minus = im._pick_ultrasinger_chart(tmp_path / "out")
    assert chart.name == "B song [Karaoke].txt" and minus.name == "B song [Karaoke].mp3"
    (tmp_path / "empty").mkdir()
    with pytest.raises(im.ImportFailure) as ei:
        im._pick_ultrasinger_chart(tmp_path / "empty")
    assert "не создал чарт" in ei.value.message
