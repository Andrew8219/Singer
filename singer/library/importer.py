"""Import a song into the library from inside the app.

One job turns an audio file (+ optionally the user's lyrics) into a song
folder under Songs/ — the same result tools/make_chart.py and
tools/lyrics_chart.py produce from the console, with what the console
could not give:

* **steps with progress** — each step reports a fraction; UltraSinger's own
  log lines and Demucs' percentage bar are mapped onto the steps;
* **cancel** — the running child process tree is killed, nothing reaches
  the library (the song is built in Songs/.staging and moved in only at the
  end, atomically);
* **plain errors** — known failures (out of GPU memory, no FFmpeg, not an
  audio file, no network for a first model download…) become one Russian
  sentence; the raw log stays available under "Подробнее";
* **quality** — "fast" = Demucs htdemucs, "accurate" = htdemucs_ft;
* **cache** — stems, transcription and pitch are kept per (audio hash,
  quality) in Songs/.import_cache/<key>/; the finished UltraSinger chart
  too.  Re-importing the same file (new title, new lyrics, a retry after a
  failed later step) skips separation and recognition entirely, and the
  wav2vec2 emissions for the lyrics step are cached next to them.
  Changing only the lyrics of a library song is :class:`LyricsUpdateJob`:
  no separation, no ASR.

No Qt here: the window runs a job on a worker thread and listens to the
callbacks.  Tests drive jobs with a fake process runner.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from singer.paths import app_root

REPO = app_root()

AUDIO_SUFFIXES = (".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".wma")

QUALITIES = {
    # key: (Demucs model, label, hint)
    "fast": ("htdemucs", "Быстро", "Demucs htdemucs — обычно 2–5 минут на песню"),
    "accurate": ("htdemucs_ft", "Точно",
                 "Demucs htdemucs_ft — чище голос и минус, примерно в 4 раза дольше"),
}

#: Weights (relative time) of the steps, per quality.
_WEIGHTS = {
    "fast": {"check": 1, "separate": 20, "transcribe": 35, "pitch": 12, "chart": 4,
             "lyrics": 20, "save": 1},
    "accurate": {"check": 1, "separate": 70, "transcribe": 35, "pitch": 12, "chart": 4,
                 "lyrics": 20, "save": 1},
}

STEP_TITLES = {
    "check": "Проверка файла",
    "separate": "Отделение голоса от музыки",
    "transcribe": "Распознавание слов",
    "pitch": "Ноты из голоса",
    "chart": "Сборка чарта",
    "lyrics": "Выравнивание по твоему тексту",
    "save": "Сохранение в библиотеку",
}

PENDING, RUNNING, DONE, CACHED, SKIPPED, FAILED = (
    "pending", "running", "done", "cached", "skipped", "failed")

#: htdemucs_ft = four fine-tuned models; torch hub stores them under these
#: names.  Used only to decide whether to ask before a first download.
DEMUCS_FT_SIGS = ("f7e0c4bc", "d12395a8", "92cfc3b6", "04573f0d")


class ImportFailure(Exception):
    """A step failed; ``message`` is for the user, ``details`` is the log."""

    def __init__(self, message: str, step: str, details: str = ""):
        super().__init__(message)
        self.message = message
        self.step = step
        self.details = details


class ImportCancelled(Exception):
    pass


# ---------------------------------------------------------------------------
# Requests, paths, state
# ---------------------------------------------------------------------------

@dataclass
class ImportRequest:
    audio: Path
    artist: str
    title: str
    lyrics_text: str | None = None
    quality: str = "fast"
    language: str = "ru"
    replace_existing: bool = False


@dataclass
class ImportPaths:
    songs_dir: Path
    lyrics_dir: Path
    cache_root: Path
    staging_root: Path
    trash_root: Path
    tools_dir: Path
    ultrasinger_python: Path
    ultrasinger_root: Path
    singer_python: Path
    ffmpeg_bin: Path | None = None
    bundled: bool = False

    @classmethod
    def for_repo(cls, repo: Path = REPO, songs_dir: Path | None = None,
                 ultrasinger_root: Path | None = None) -> "ImportPaths":
        songs = Path(songs_dir) if songs_dir else repo / "Songs"
        default = repo / "tools" / "UltraSinger"
        us_root = Path(ultrasinger_root) if ultrasinger_root else default
        embedded = us_root / "python" / "python.exe"
        windows_app = os.name == "nt" and getattr(sys, "frozen", False)
        custom = us_root / ".venv" / "Scripts" / "python.exe"
        if windows_app and not embedded.is_file() and not custom.is_file():
            us_root = default
            embedded = us_root / "python" / "python.exe"
        bundled = os.name == "nt" and (embedded.is_file() or (windows_app and us_root == default))
        if bundled:
            py = embedded
            ffmpeg = repo / "ffmpeg" / "bin"
        else:
            py = us_root / ".venv" / "Scripts" / "python.exe"
            if not py.exists():
                py = us_root / ".venv" / "bin" / "python"
            ffmpeg = repo / "ffmpeg-7.1-shared" / "ffmpeg-7.1-full_build-shared" / "bin"
        return cls(
            songs_dir=songs, lyrics_dir=songs / "lyrics",
            cache_root=songs / ".import_cache", staging_root=songs / ".staging",
            trash_root=songs / ".trash", tools_dir=repo / "tools",
            ultrasinger_python=py, ultrasinger_root=us_root,
            singer_python=Path(sys.executable),
            ffmpeg_bin=ffmpeg, bundled=bundled,
        )

    def ultrasinger_command(self, name: str) -> list[str]:
        if self.bundled:
            return [str(self.ultrasinger_python), "-B", "-X", "utf8", "-u",
                    str(self.ultrasinger_root / "runtime_windows.py"), name]
        return [str(self.ultrasinger_python), str(self.ultrasinger_root / name)]


def _has_ffmpeg(folder: Path | None) -> bool:
    exe = ".exe" if os.name == "nt" else ""
    return folder is not None and all((folder / f"{n}{exe}").is_file() for n in ("ffmpeg", "ffprobe"))


def ultrasinger_problem(paths: ImportPaths) -> str | None:
    """Check the import executable and FFmpeg before starting the job."""
    if paths.bundled:
        if (not paths.ultrasinger_python.is_file()
                or not (paths.ultrasinger_root / "runtime_windows.py").is_file()
                or not (paths.ultrasinger_root / "singer_import_runner.py").is_file()
                or not _has_ffmpeg(paths.ffmpeg_bin)
                or not all((paths.ffmpeg_bin / dll).is_file() for dll in (
                    "avcodec-61.dll", "avformat-61.dll", "avutil-59.dll", "swresample-5.dll"))):
            return "Файлы импорта Singer повреждены. Переустанови Singer или распакуй архив целиком."
        return None
    if not paths.ultrasinger_python.exists():
        return ("Не найден модуль импорта (tools/UltraSinger/.venv). "
                "Установи UltraSinger по docs/song_import_howto.md.")
    if not (paths.ultrasinger_root / "singer_import_runner.py").is_file():
        return ("В папке tools/UltraSinger нет файлов Singer для импорта. "
                "Запусти: .venv\\Scripts\\python.exe tools\\setup_ultrasinger.py --apply")
    if not _has_ffmpeg(paths.ffmpeg_bin) and not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        return ("Не найден FFmpeg — без него аудио не читается. Установи FFmpeg "
                "или распакуй его в папку ffmpeg-7.1-shared в проекте.")
    return None


@dataclass
class ImportResult:
    folder: Path
    reused_cache: bool
    lyrics_report: dict | None = None
    warnings: list[str] = field(default_factory=list)


def folder_name(artist: str, title: str) -> str:
    """Song folder / file stem — the same rule as tools/make_chart.py."""
    safe_artist = "".join(c for c in artist.strip() if c.isalnum() or c in " -_")
    safe_title = "".join(c for c in title.strip() if c.isalnum() or c in " -_")
    return re.sub(r"\s+", " ", f"{safe_artist.strip()} - {safe_title.strip()}").strip()


def guess_artist_title(audio: Path) -> tuple[str, str]:
    """"Artist - Title.mp3" -> (Artist, Title); underscores read as spaces."""
    stem = audio.stem.replace("_", " ")
    stem = re.sub(r"\s+", " ", stem).strip()
    if " - " in stem:
        a, t = stem.split(" - ", 1)
        return a.strip(), t.strip()
    return "", stem


def lyrics_line_count(text: str | None) -> int:
    """Sung lines in pasted lyrics ([Куплет] labels and blank lines don't count)."""
    if not text:
        return 0
    n = 0
    for line in text.splitlines():
        s = line.strip()
        if not s or (s.startswith("[") and s.endswith("]")):
            continue
        n += 1
    return n


def audio_cache_key(audio: Path, quality: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(audio, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return f"{h.hexdigest()[:16]}_{quality}"


def demucs_ft_downloaded(hub_dir: Path | None = None) -> bool:
    """Are the htdemucs_ft weights already in the torch hub cache?"""
    if hub_dir is None:
        base = os.environ.get("TORCH_HOME") or os.path.join(Path.home(), ".cache", "torch")
        hub_dir = Path(base) / "hub" / "checkpoints"
    try:
        names = [p.name for p in Path(hub_dir).iterdir()]
    except OSError:
        return False
    return all(any(n.startswith(sig) for n in names) for sig in DEMUCS_FT_SIGS)


class Progress:
    """Step states + overall fraction (weighted), for the window."""

    def __init__(self, steps: list[str], quality: str):
        self.steps = list(steps)
        self.state = {s: PENDING for s in steps}
        self.fraction = {s: 0.0 for s in steps}
        w = _WEIGHTS.get(quality, _WEIGHTS["fast"])
        self.weight = {s: float(w.get(s, 1)) for s in steps}

    def overall(self) -> float:
        total = sum(self.weight.values()) or 1.0
        got = 0.0
        for s in self.steps:
            if self.state[s] in (DONE, CACHED, SKIPPED):
                got += self.weight[s]
            elif self.state[s] == RUNNING:
                got += self.weight[s] * min(1.0, max(0.0, self.fraction[s]))
        return got / total

    def current(self) -> str | None:
        return next((s for s in self.steps if self.state[s] == RUNNING), None)


# ---------------------------------------------------------------------------
# Reading UltraSinger's log
# ---------------------------------------------------------------------------

_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_PERCENT = re.compile(r"(\d{1,3})%\|")


def strip_ansi(line: str) -> str:
    return _ANSI.sub("", line)


class UltraSingerLog:
    """Maps UltraSinger/Demucs output lines onto separate / transcribe / pitch.

    Stages only move forward.  Returns (step, fraction or None, cached) for
    lines that mean something, else None.
    """

    ORDER = ("separate", "transcribe", "pitch")

    def __init__(self) -> None:
        self.stage: str | None = None

    def _go(self, stage: str) -> bool:
        if self.stage is None or self.ORDER.index(stage) >= self.ORDER.index(self.stage):
            self.stage = stage
            return True
        return False

    def feed(self, line: str) -> tuple[str, float | None, bool] | None:
        low = strip_ansi(line).lower()
        if "reusing cached separated vocals" in low:
            return ("separate", 1.0, True) if self._go("separate") else None
        if "reusing cached transcribed data" in low:
            return ("transcribe", 1.0, True) if self._go("transcribe") else None
        if "reusing cached pitch data" in low:
            return ("pitch", 1.0, True) if self._go("pitch") else None
        if "separating vocals" in low:
            return ("separate", 0.0, False) if self._go("separate") else None
        if "loading whisper" in low:
            return ("transcribe", 0.05, False) if self._go("transcribe") else None
        if "transcribing" in low:
            return ("transcribe", 0.3, False) if self._go("transcribe") else None
        if "pitching with" in low:
            return ("pitch", 0.1, False) if self._go("pitch") else None
        m = _PERCENT.search(low)
        if m and self.stage in ("separate", "transcribe"):
            return (self.stage, min(1.0, int(m.group(1)) / 100.0), False)
        return None


def explain_failure(lines: list[str], returncode: int | None, step: str) -> str:
    """One plain sentence for a failed UltraSinger / lyrics run."""
    text = "\n".join(strip_ansi(x) for x in lines[-200:]).lower()
    if "out of memory" in text or "outofmemoryerror" in text:
        return ("Не хватило видеопамяти. Закрой другие программы (игры, браузер с видео) "
                "и попробуй ещё раз или выбери качество «Быстро».")
    if "failed to allocate memory" in text:
        return "Не хватило оперативной памяти. Закрой другие программы или выбери качество «Быстро»."
    if "ffmpeg" in text and ("not available" in text or "not found" in text):
        return "Не найден FFmpeg — без него аудио не читается. Проверь папку ffmpeg-7.1-shared в проекте."
    if ("invalid data found" in text or "failed to load audio" in text
            or "could not open" in text or "error opening input" in text):
        return "Файл не читается как аудио. Проверь, что это целая песня в mp3/wav/flac."
    if ("urlopen error" in text or "connectionerror" in text or "name resolution" in text
            or "max retries exceeded" in text or "http error" in text or "timed out" in text
            or "localentrynotfounderror" in text or "sslerror" in text):
        return ("Нужен интернет, чтобы один раз скачать модель для этого шага. "
                "Подключись к сети и повтори — потом модель будет работать без сети.")
    m = re.search(r"no module named ['\"]([\w.]+)", text)
    if m:
        return (f"В окружении UltraSinger не хватает пакета «{m.group(1)}». "
                "Переустанови UltraSinger по docs/song_import_howto.md.")
    if "no space left on device" in text:
        return "На диске закончилось место. Освободи несколько гигабайт и повтори."
    title = STEP_TITLES.get(step, step)
    code = f" (код {returncode})" if returncode not in (None, 0) else ""
    return f"Импорт остановился на шаге «{title}»{code}. Подробности — в журнале ниже."


# ---------------------------------------------------------------------------
# Running child processes (cancellable)
# ---------------------------------------------------------------------------

class Runner(Protocol):
    def run(self, cmd: list[str], on_line: Callable[[str], None],
            cancel: threading.Event, cwd: Path | None = None) -> int: ...


def _kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           capture_output=True, timeout=15)
        else:
            import signal
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        proc.kill()


class SubprocessRunner:
    """Popen with merged output read line by line (``\\r`` too: tqdm bars)."""

    def __init__(self, paths: ImportPaths | None = None):
        self.paths = paths

    def run(self, cmd, on_line, cancel, cwd=None) -> int:
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        if self.paths:
            env["SINGER_ULTRASINGER_ROOT"] = str(self.paths.ultrasinger_root)
            if _has_ffmpeg(self.paths.ffmpeg_bin):
                env["PATH"] = str(self.paths.ffmpeg_bin) + os.pathsep + env.get("PATH", "")
        kwargs: dict = {}
        if os.name == "nt":
            kwargs["creationflags"] = (subprocess.CREATE_NEW_PROCESS_GROUP
                                       | getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            kwargs["start_new_session"] = True
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, cwd=str(cwd) if cwd else None,
                                env=env, **kwargs)

        def pump():
            buf = b""
            while True:
                chunk = proc.stdout.read1(4096) if hasattr(proc.stdout, "read1") else proc.stdout.read(4096)
                if not chunk:
                    break
                buf += chunk
                parts = re.split(rb"\r\n|\r|\n", buf)
                buf = parts.pop()
                for p in parts:
                    if p.strip():
                        on_line(p.decode("utf-8", errors="replace"))
            if buf.strip():
                on_line(buf.decode("utf-8", errors="replace"))

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()
        while proc.poll() is None:
            if cancel.is_set():
                _kill_tree(proc)
                reader.join(timeout=5)
                raise ImportCancelled()
            time.sleep(0.1)
        reader.join(timeout=5)
        return proc.returncode


# ---------------------------------------------------------------------------
# The jobs
# ---------------------------------------------------------------------------

def tool_command(paths: ImportPaths, name: str) -> list[str]:
    """Command line that runs ``tools/<name>.py`` with Singer's Python.

    From source: ``python tools/<name>.py``.  In the packaged app
    sys.executable is Singer.exe itself, which runs a script handed to it
    with ``--run-tool`` (tools/build_exe.py puts the scripts next to it).
    """
    script = str(paths.tools_dir / f"{name}.py")
    if getattr(sys, "frozen", False):
        return [str(paths.singer_python), "--run-tool", script]
    return [str(paths.singer_python), script]


def _load_tool(name: str, tools_dir: Path):
    """Import tools/<name>.py as a module (make_chart: metadata/pitch helpers)."""
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    spec = importlib.util.spec_from_file_location(f"_singer_tool_{name}", tools_dir / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _pick_ultrasinger_chart(out_dir: Path) -> tuple[Path, Path]:
    """(chart, minus audio) from UltraSinger's output folder.

    UltraSinger writes the normal chart and a "[Karaoke]" one; the one to
    sing to is the chart whose #MP3 is the instrumental.  Falling back to
    "the first .txt" is what made old imports depend on file order.
    """
    from singer.library.catalog import read_headers

    charts = [p for p in sorted(out_dir.rglob("*.txt"))
              if "cache" not in p.relative_to(out_dir).parts]
    good = []
    for p in charts:
        h = read_headers(p)
        mp3 = h.get("MP3") or h.get("AUDIO")
        if "TITLE" in h and mp3 and (p.parent / mp3).is_file():
            good.append((p, p.parent / mp3))
    if not good:
        raise ImportFailure(
            "UltraSinger не создал чарт — возможно, в записи не нашлось вокала. "
            "Проверь, что это песня с голосом (плюс), а не минус.", "chart")
    for p, a in good:
        if "[karaoke]" in a.name.lower():
            return p, a
    return good[0]


def _drop_step_cache(us_cache: Path, step: str) -> None:
    """Remove UltraSinger cache files a cut-off ``step`` may have left."""
    patterns = {
        "separate": ["separated", "*_denoised.wav"],
        "transcribe": ["whisper_*.json"],
        "pitch": ["swiftf0_*.json"],
    }.get(step, [])
    for pat in patterns:
        for f in us_cache.glob(pat):
            if f.is_dir():
                shutil.rmtree(f, ignore_errors=True)
            else:
                f.unlink(missing_ok=True)


class _JobBase:
    steps: list[str]

    def __init__(self, paths: ImportPaths, runner: Runner | None = None,
                 on_update: Callable[[Progress, str], None] | None = None,
                 on_log: Callable[[str], None] | None = None):
        self.paths = paths
        self.runner = runner or SubprocessRunner(paths)
        self.on_update = on_update or (lambda p, msg: None)
        self.on_log = on_log or (lambda line: None)
        self.cancel_event = threading.Event()
        self.log: list[str] = []
        self.progress: Progress | None = None

    def cancel(self) -> None:
        self.cancel_event.set()

    def _check_cancel(self) -> None:
        if self.cancel_event.is_set():
            raise ImportCancelled()

    def _log(self, line: str) -> None:
        line = strip_ansi(line).rstrip()
        self.log.append(line)
        if len(self.log) > 5000:
            del self.log[:1000]
        self.on_log(line)

    def _set(self, step: str, state: str, fraction: float | None = None, msg: str = "") -> None:
        p = self.progress
        p.state[step] = state
        if fraction is not None:
            p.fraction[step] = fraction
        self.on_update(p, msg)

    def _run_child(self, cmd: list[str], step: str, on_line=None, cwd=None) -> None:
        start = len(self.log)

        def handle(line: str) -> None:
            self._log(line)
            if on_line:
                on_line(line)

        rc = self.runner.run(cmd, handle, self.cancel_event, cwd=cwd)
        if rc != 0:
            raise ImportFailure(explain_failure(self.log[start:], rc, step), step,
                                "\n".join(self.log[start:][-80:]))

    def _lyrics_step(self, work_songs: Path, name: str, lyrics_dir: Path, cache_dir: Path,
                     language: str, report_path: Path) -> dict | None:
        self._set("lyrics", RUNNING, 0.0, STEP_TITLES["lyrics"])
        marks = (("vocal =", 0.15), ("emissions:", 0.7), ("words ", 0.9))

        def on_line(line: str) -> None:
            for key, frac in marks:
                if key in line:
                    self._set("lyrics", RUNNING, frac)

        cmd = tool_command(self.paths, "lyrics_chart") + [name,
               "--songs-dir", str(work_songs), "--lyrics-dir", str(lyrics_dir),
               "--cache-dir", str(cache_dir), "--report", str(report_path),
               "--lang", language, "--strict"]
        self._run_child(cmd, "lyrics", on_line)
        try:
            reports = json.loads(report_path.read_text(encoding="utf-8"))
            report = reports[0] if reports else None
        except (OSError, ValueError, IndexError):
            report = None
        self._set("lyrics", DONE, 1.0)
        return report


class ImportJob(_JobBase):
    """Audio (+ lyrics) -> new song folder in the library."""

    def __init__(self, request: ImportRequest, paths: ImportPaths, **kw):
        super().__init__(paths, **kw)
        self.request = request
        steps = ["check", "separate", "transcribe", "pitch", "chart"]
        if lyrics_line_count(request.lyrics_text):
            steps.append("lyrics")
        steps.append("save")
        self.steps = steps
        self.progress = Progress(steps, request.quality)
        self.name = folder_name(request.artist, request.title)

    # -- steps ---------------------------------------------------------------

    def _check(self) -> str:
        r, p = self.request, self.paths
        self._set("check", RUNNING, 0.0, STEP_TITLES["check"])
        if not r.artist.strip() or not r.title.strip():
            raise ImportFailure("Укажи исполнителя и название песни.", "check")
        if self.name.endswith(" -") or self.name.startswith("- "):
            raise ImportFailure("В исполнителе или названии нет ни одной буквы или цифры.", "check")
        audio = Path(r.audio)
        if not audio.is_file():
            raise ImportFailure(f"Файл не найден: {audio}", "check")
        if audio.suffix.lower() not in AUDIO_SUFFIXES:
            raise ImportFailure(
                f"Формат «{audio.suffix or 'без расширения'}» не поддерживается. "
                "Подойдут mp3, wav, flac, ogg, m4a.", "check")
        if audio.stat().st_size < 10_000:
            raise ImportFailure("Файл слишком маленький для песни — похоже, он повреждён.", "check")
        if r.quality not in QUALITIES:
            raise ImportFailure(f"Неизвестное качество «{r.quality}».", "check")
        target = p.songs_dir / self.name
        if target.exists() and not r.replace_existing:
            raise ImportFailure(f"Песня «{self.name}» уже есть в библиотеке.", "check")
        problem = ultrasinger_problem(p)
        if problem:
            raise ImportFailure(problem, "check")
        if r.lyrics_text is not None and r.lyrics_text.strip() and not lyrics_line_count(r.lyrics_text):
            raise ImportFailure("В тексте песни нет ни одной строки со словами.", "check")
        self._check_cancel()
        key = audio_cache_key(audio, r.quality)
        self._set("check", DONE, 1.0)
        return key

    def _ultrasinger(self, cache_dir: Path, work: Path) -> bool:
        """Chart + minus into cache_dir/result.  True when taken from the cache."""
        r, p = self.request, self.paths
        result = cache_dir / "result"
        meta_path = cache_dir / "meta.json"
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (result / meta["chart"]).is_file() and (result / meta["minus"]).is_file():
                for s in ("separate", "transcribe", "pitch"):
                    self._set(s, CACHED, 1.0, "Из кэша: голос, слова и ноты уже готовы")
                return True
        except (OSError, ValueError, KeyError, TypeError):
            pass

        inp = work / "input" / f"{self.name}{Path(r.audio).suffix.lower()}"
        inp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(r.audio, inp)
        out = work / "us_out"
        out.mkdir(parents=True, exist_ok=True)
        model = QUALITIES[r.quality][0]
        cmd = p.ultrasinger_command("singer_import_runner.py") + [
               "--cache-dir", str(cache_dir / "us_cache"), "--",
               "-i", str(inp), "-o", str(out), "--format_version", "0.3.0",
               "--demucs", model]
        if r.language:
            cmd += ["--language", r.language]
        if p.bundled:
            cmd += ["--whisper", "small" if r.quality == "fast" else "large-v2",
                    "--whisper_batch_size", "4"]
        parser = UltraSingerLog()
        order = ["separate", "transcribe", "pitch"]
        self._set("separate", RUNNING, 0.0, STEP_TITLES["separate"])

        def on_line(line: str) -> None:
            if line.startswith("Singer: первая загрузка пакетов NVIDIA"):
                self._set("separate", RUNNING, 0.0, "Загрузка пакетов NVIDIA (около 3,5 ГБ)")
            ev = parser.feed(line)
            if ev is None:
                return
            step, frac, cached = ev
            for s in order[:order.index(step)]:   # earlier steps are finished
                if self.progress.state[s] in (PENDING, RUNNING):
                    self._set(s, DONE, 1.0)
            if cached:
                self._set(step, CACHED, 1.0, f"{STEP_TITLES[step]}: из кэша")
            elif self.progress.state[step] not in (DONE, CACHED):
                self._set(step, RUNNING, frac, STEP_TITLES[step])

        try:
            self._run_child(cmd, "separate", on_line)
        except (ImportFailure, ImportCancelled) as exc:
            # UltraSinger trusts any file it finds in its cache.  A step cut
            # off mid-write would be "reused" broken next time: drop the
            # cache of the step that was running.
            running = self.progress.current() or "separate"
            _drop_step_cache(cache_dir / "us_cache", running)
            if isinstance(exc, ImportFailure) and exc.step != running:
                exc.step = running
                exc.message = explain_failure(self.log, None, running) if exc.message.startswith(
                    "Импорт остановился") else exc.message
            raise
        for s in order:
            if self.progress.state[s] in (PENDING, RUNNING):
                self._set(s, DONE, 1.0)
        chart, minus = _pick_ultrasinger_chart(out)
        result.mkdir(parents=True, exist_ok=True)
        shutil.copy2(chart, result / chart.name)
        shutil.copy2(minus, result / minus.name)
        meta_path.write_text(json.dumps({
            "chart": chart.name, "minus": minus.name, "quality": r.quality,
            "model": model, "source": Path(r.audio).name,
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False, indent=2),
            encoding="utf-8")
        return False

    def _build_chart(self, cache_dir: Path, stage: Path) -> None:
        r = self.request
        self._set("chart", RUNNING, 0.1, STEP_TITLES["chart"])
        mc = _load_tool("make_chart", self.paths.tools_dir)
        meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
        stage.mkdir(parents=True, exist_ok=True)
        minus_dst = stage / meta["minus"]
        shutil.copy2(cache_dir / "result" / meta["minus"], minus_dst)
        chart = stage / f"{self.name}.txt"
        shutil.copy2(cache_dir / "result" / meta["chart"], chart)
        try:
            mc.override_chart_metadata(chart, r.artist.strip(), r.title.strip())
            mc.clean_chart_pitches(chart)
            mc.validate_chart(chart)
        except RuntimeError as exc:
            raise ImportFailure(f"Чарт получился неправильным: {exc}", "chart",
                                "\n".join(self.log[-80:])) from exc

        class _Args:
            audio = Path(r.audio)
        mc.write_plus_variant(chart, stage, _Args)
        self._set("chart", DONE, 1.0)

    def _save(self, stage: Path, lyrics_file: Path | None) -> Path:
        p = self.paths
        self._set("save", RUNNING, 0.2, STEP_TITLES["save"])
        target = p.songs_dir / self.name
        stamp = time.strftime("%Y%m%d-%H%M%S")
        if target.exists():
            # Never delete: the replaced song goes to Songs/.trash.
            p.trash_root.mkdir(parents=True, exist_ok=True)
            os.replace(target, p.trash_root / f"{self.name}-{stamp}")
        os.replace(stage, target)
        if lyrics_file is not None:
            p.lyrics_dir.mkdir(parents=True, exist_ok=True)
            dst = p.lyrics_dir / lyrics_file.name
            if dst.exists() and dst.read_bytes() != lyrics_file.read_bytes():
                p.trash_root.mkdir(parents=True, exist_ok=True)
                os.replace(dst, p.trash_root / f"{dst.stem}-{stamp}.txt")
            shutil.copy2(lyrics_file, dst)
        self._set("save", DONE, 1.0, "Готово")
        return target

    # -- run -----------------------------------------------------------------

    def run(self) -> ImportResult:
        p = self.paths
        work = p.staging_root / f"job-{uuid.uuid4().hex[:8]}"
        warnings: list[str] = []
        step = "check"
        try:
            key = self._check()
            cache_dir = p.cache_root / key
            cache_dir.mkdir(parents=True, exist_ok=True)
            work.mkdir(parents=True, exist_ok=True)
            step = "separate"
            reused = self._ultrasinger(cache_dir, work)
            self._check_cancel()
            step = "chart"
            stage = work / "songs" / self.name
            self._build_chart(cache_dir, stage)
            self._check_cancel()
            report = None
            lyrics_file = None
            if "lyrics" in self.steps:
                step = "lyrics"
                lyr_dir = work / "lyrics"
                lyr_dir.mkdir(parents=True, exist_ok=True)
                lyrics_file = lyr_dir / f"{self.name}.txt"
                lyrics_file.write_text(self.request.lyrics_text.strip() + "\n", encoding="utf-8")
                try:
                    report = self._lyrics_step(work / "songs", self.name, lyr_dir,
                                               cache_dir, self.request.language,
                                               work / "lyrics_report.json")
                except ImportFailure as exc:
                    # The song is still usable with UltraSinger's words.
                    self._set("lyrics", FAILED, None, exc.message)
                    warnings.append("Текст не удалось выровнять — песня сохранена с "
                                    f"автоматически распознанными словами. {exc.message}")
                self._check_cancel()
            step = "save"
            folder = self._save(stage, lyrics_file)
            return ImportResult(folder=folder, reused_cache=reused, lyrics_report=report,
                                warnings=warnings)
        except ImportCancelled:
            cur = self.progress.current()
            if cur:
                self._set(cur, FAILED, None, "Отменено")
            raise
        except ImportFailure as exc:
            if self.progress.state.get(exc.step) != FAILED:
                self._set(exc.step if exc.step in self.progress.state else step, FAILED, None,
                          exc.message)
            raise
        except Exception as exc:  # unexpected: still a plain message + details
            import traceback
            cur = self.progress.current() or step
            self._set(cur, FAILED, None, str(exc))
            raise ImportFailure(
                f"Неожиданная ошибка на шаге «{STEP_TITLES.get(cur, cur)}»: {exc}", cur,
                traceback.format_exc() + "\n" + "\n".join(self.log[-60:])) from exc
        finally:
            shutil.rmtree(work, ignore_errors=True)


class LyricsUpdateJob(_JobBase):
    """New lyrics for a song already in the library: only the lyrics step.

    Stems, transcription and pitch are not touched; the emissions cache in
    Songs/lyrics/_cache makes a repeat run take seconds.
    """

    def __init__(self, folder: Path, lyrics_text: str, paths: ImportPaths,
                 language: str = "ru", **kw):
        super().__init__(paths, **kw)
        self.folder = Path(folder)
        self.lyrics_text = lyrics_text
        self.language = language
        self.steps = ["check", "lyrics", "save"]
        self.progress = Progress(self.steps, "fast")

    def run(self) -> ImportResult:
        p = self.paths
        self._set("check", RUNNING, 0.0, STEP_TITLES["check"])
        if not lyrics_line_count(self.lyrics_text):
            self._set("check", FAILED, None, "Пустой текст")
            raise ImportFailure("В тексте песни нет ни одной строки со словами.", "check")
        if not self.folder.is_dir():
            self._set("check", FAILED, None, "Нет папки песни")
            raise ImportFailure(f"Папка песни не найдена: {self.folder}", "check")
        self._set("check", DONE, 1.0)
        lyr = p.lyrics_dir / f"{self.folder.name}.txt"
        p.lyrics_dir.mkdir(parents=True, exist_ok=True)
        old = lyr.read_bytes() if lyr.exists() else None
        lyr.write_text(self.lyrics_text.strip() + "\n", encoding="utf-8")
        report_path = p.staging_root / f"lyrics-{uuid.uuid4().hex[:8]}.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            report = self._lyrics_step(self.folder.parent, self.folder.name, p.lyrics_dir,
                                       p.lyrics_dir / "_cache", self.language, report_path)
        except (ImportFailure, ImportCancelled) as exc:
            if old is None:
                lyr.unlink(missing_ok=True)
            else:
                lyr.write_bytes(old)  # the song keeps its previous text
            if isinstance(exc, ImportFailure):
                self._set("lyrics", FAILED, None, exc.message)
            raise
        finally:
            report_path.unlink(missing_ok=True)
        self._set("save", DONE, 1.0, "Готово")
        return ImportResult(folder=self.folder, reused_cache=True, lyrics_report=report)
