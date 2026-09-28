"""tools/tidy.py: the project tidy-up moves, never deletes (2026-09-27)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent.parent / "tools"
spec = importlib.util.spec_from_file_location("tidy", TOOLS / "tidy.py")
tidy = importlib.util.module_from_spec(spec)
sys.modules["tidy"] = tidy
spec.loader.exec_module(tidy)


def _tree(root: Path, files: dict[str, bytes]) -> None:
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


def test_plan_and_apply(tmp_path):
    song_mp3 = b"ID3 song audio" * 100
    _tree(tmp_path, {
        "singer_mvp_prompt.md": b"spec",
        "docs/task11_prompt.md": b"p",
        "docs/song_import_howto.md": b"keep",
        "check_hostapi.py": b"old",
        "ffmpeg-7.1-shared.zip": b"z" * 1000,
        "ffmpeg-7.1-shared/bin/ffmpeg.exe": b"exe",
        "singer/incoming/a.mp3": song_mp3,           # imported: duplicate
        "singer/incoming/new.mp3": b"not imported",
        "Songs/A - B/a (плюс, с вокалом).mp3": song_mp3,
        "Songs/A - B/A - B.txt": b"#TITLE:B",
        "Songs/A - B/A - B.ultrasinger.bak": b"#TITLE:B",
        "singer/__pycache__/x.pyc": b"c",
        "tests/__pycache__/y.pyc": b"c",
        ".venv/Lib/__pycache__/z.pyc": b"c",          # protected
        "tools/UltraSinger/src/__pycache__/u.pyc": b"c",  # protected
        "recordings/me.wav": b"voice",
        "benchmarks/20260908-031629/summary.json": b"{}",
        "benchmarks/20260910-035057/summary.json": b"{}",
        "benchmarks/20260924-175003-octave/report.md": b"r",
        "tools/batch_import.py": b"old tool",
        "tools/lyrics_chart.py": b"keep",
    })
    steps = tidy.plan(tmp_path)
    by_src = {s.src.relative_to(tmp_path).as_posix(): s for s in steps}
    assert by_src["singer_mvp_prompt.md"].dst == tmp_path / "docs/history/singer_mvp_prompt.md"
    assert by_src["docs/task11_prompt.md"].kind == "move"
    assert by_src["singer/incoming/a.mp3"].kind == "trash"          # duplicate of the song's
    assert by_src["singer/incoming/new.mp3"].dst == tmp_path / "incoming/new.mp3"
    assert by_src["benchmarks/20260908-031629"].kind == "trash"
    for kept in ("docs/song_import_howto.md", "Songs/A - B/A - B.txt", "recordings/me.wav",
                 "ffmpeg-7.1-shared", "benchmarks/20260910-035057",
                 "benchmarks/20260924-175003-octave", "tools/lyrics_chart.py",
                 ".venv/Lib/__pycache__", "tools/UltraSinger/src/__pycache__"):
        assert kept not in by_src, kept
    assert {"singer/__pycache__", "tests/__pycache__", "check_hostapi.py",
            "ffmpeg-7.1-shared.zip", "tools/batch_import.py"} <= set(by_src)

    tidy.apply(steps, tmp_path)
    assert not (tmp_path / "singer/incoming").exists()               # emptied, removed
    assert (tmp_path / "_to_delete/singer/incoming/a.mp3").read_bytes() == song_mp3
    assert (tmp_path / "incoming/new.mp3").exists()
    assert (tmp_path / "docs/history/prompts/task11_prompt.md").exists()
    assert (tmp_path / "_to_delete/ffmpeg-7.1-shared.zip").exists()
    assert (tmp_path / ".venv/Lib/__pycache__/z.pyc").exists()
    assert (tmp_path / "Songs/A - B/A - B.ultrasinger.bak").exists()
    assert tidy.plan(tmp_path) == []                                   # idempotent


def test_dry_run_changes_nothing(tmp_path, capsys):
    _tree(tmp_path, {"pytest_task8.log": b"log"})
    assert tidy.main(["--repo", str(tmp_path)]) == 0
    assert (tmp_path / "pytest_task8.log").exists()
    assert "только план" in capsys.readouterr().out

