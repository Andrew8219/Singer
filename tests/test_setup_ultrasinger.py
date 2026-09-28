"""tools/setup_ultrasinger.py: Singer's files into the UltraSinger checkout (2026-09-28)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent.parent / "tools"
spec = importlib.util.spec_from_file_location("setup_ultrasinger", TOOLS / "setup_ultrasinger.py")
su = importlib.util.module_from_spec(spec)
sys.modules["setup_ultrasinger"] = su
spec.loader.exec_module(su)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True,
                          capture_output=True, text=True).stdout


def _setup(tmp_path: Path) -> tuple[Path, Path]:
    """A tiny 'upstream' checkout and an overlay with one file, one package marker, one patch."""
    checkout = tmp_path / "UltraSinger"
    (checkout / "src").mkdir(parents=True)
    (checkout / "src" / "helper.py").write_text("a = 1\n", encoding="utf-8")
    _git(checkout, "init", "-q")
    _git(checkout, "add", ".")
    _git(checkout, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base")
    (checkout / "src" / "helper.py").write_text("a = 2\n", encoding="utf-8")
    diff = _git(checkout, "diff")
    _git(checkout, "checkout", "--", ".")

    overlay = tmp_path / "overlay"
    (overlay / "patches").mkdir(parents=True)
    (overlay / "patches" / "helper.patch").write_text(diff, encoding="utf-8", newline="\n")
    (overlay / "runner.py").write_text("print('run')\n", encoding="utf-8")
    (overlay / "src" / "pkg").mkdir(parents=True)
    (overlay / "src" / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (overlay / "src" / "pkg" / "__pycache__").mkdir()
    (overlay / "src" / "pkg" / "__pycache__" / "x.pyc").write_bytes(b"cache")  # never copied
    return checkout, overlay


def test_plan_apply_and_nothing_left(tmp_path):
    checkout, overlay = _setup(tmp_path)
    todo = su.plan(checkout, overlay)
    assert sorted((a, r.as_posix()) for a, r in todo) == [
        ("copy", "runner.py"), ("copy", "src/pkg/__init__.py"), ("patch", "patches/helper.patch")]
    su.apply(checkout, overlay)
    assert (checkout / "runner.py").read_text(encoding="utf-8") == "print('run')\n"
    assert (checkout / "src" / "pkg" / "__init__.py").is_file()
    assert (checkout / "src" / "helper.py").read_text(encoding="utf-8").strip() == "a = 2"
    assert su.plan(checkout, overlay) == []
    su.apply(checkout, overlay)  # second run changes nothing (patch not applied twice)
    assert (checkout / "src" / "helper.py").read_text(encoding="utf-8").strip() == "a = 2"


def test_changed_file_is_updated_and_conflicting_patch_is_reported(tmp_path):
    checkout, overlay = _setup(tmp_path)
    su.apply(checkout, overlay)
    (checkout / "runner.py").write_text("old\n", encoding="utf-8")
    _git(checkout, "checkout", "--", ".")
    (checkout / "src" / "helper.py").write_text("something else\n", encoding="utf-8")
    todo = {(a, r.as_posix()) for a, r in su.plan(checkout, overlay)}
    assert todo == {("update", "runner.py"), ("conflict", "patches/helper.patch")}


def test_real_overlay_has_what_singer_calls():
    names = {p.as_posix() for p in su.overlay_files()}
    assert {"singer_import_runner.py", "run_ultrasinger.py", "ctc_emissions.py"} <= names
    assert [p.name for p in su.patches()] == ["ffmpeg_helper.patch"]
