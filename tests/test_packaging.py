"""Packaged app (2026-09-28): writable places, tools inside Singer.exe, log, icon."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

from singer import app, paths
from singer.library import importer as im

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def as_exe(monkeypatch, tmp_path):
    """Pretend to run as dist/Singer/Singer.exe with a fake home."""
    exe = tmp_path / "Program Files" / "Singer" / "Singer.exe"
    exe.parent.mkdir(parents=True)
    home = tmp_path / "home"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    return exe, home


def test_portable_copy_uses_the_songs_folder_next_to_the_program(as_exe, tmp_path):
    """tools/make_portable.py puts Songs/ next to Singer.exe: that wins over
    the settings, so the copied folder works on any computer as is."""
    exe, home = as_exe
    assert paths.portable_songs_dir() is None                  # plain install
    (exe.parent / "Songs").mkdir()
    assert paths.portable_songs_dir() == exe.parent / "Songs"
    assert paths.songs_dir() == exe.parent / "Songs"
    assert paths.songs_dir({"songs_dir": str(tmp_path / "elsewhere")}) == exe.parent / "Songs"


def test_from_source_everything_stays_in_the_repository():
    assert not paths.frozen()
    assert paths.app_root() == REPO
    assert paths.songs_dir() == REPO / "Songs"
    assert paths.devices_path() == REPO / "config" / "devices.yaml"
    assert paths.ultrasinger_dir() == REPO / "tools" / "UltraSinger"


def test_packaged_app_writes_only_to_the_users_folders(as_exe):
    exe, home = as_exe
    assert paths.app_root() == exe.parent
    assert paths.config_path() == exe.parent / "config" / "default.yaml"     # read only
    assert paths.songs_dir() == home / "Documents" / "Singer" / "Songs"
    assert paths.devices_path() == home / ".singer" / "devices.yaml"
    assert paths.log_path() == home / ".singer" / "singer.log"
    assert paths.ultrasinger_dir() == exe.parent / "tools" / "UltraSinger"


def test_settings_choose_the_library_and_ultrasinger(tmp_path):
    s = {"songs_dir": str(tmp_path / "lib"), "ultrasinger_dir": str(tmp_path / "us")}
    assert paths.songs_dir(s) == tmp_path / "lib"
    assert paths.ultrasinger_dir(s) == tmp_path / "us"
    p = im.ImportPaths.for_repo(REPO, songs_dir=paths.songs_dir(s),
                                ultrasinger_root=paths.ultrasinger_dir(s))
    assert p.songs_dir == tmp_path / "lib" and p.lyrics_dir == tmp_path / "lib" / "lyrics"
    assert p.ultrasinger_root == tmp_path / "us"
    assert p.ultrasinger_python.parent.parent == tmp_path / "us" / ".venv"


def test_tools_run_through_singer_exe_when_packaged(monkeypatch):
    p = im.ImportPaths.for_repo(REPO)
    assert im.tool_command(p, "lyrics_chart") == [str(p.singer_python),
                                                   str(REPO / "tools" / "lyrics_chart.py")]
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    cmd = im.tool_command(p, "lyrics_chart")
    assert cmd[1] == "--run-tool" and cmd[2].endswith("lyrics_chart.py")


def test_run_tool_runs_a_script_with_its_args_and_exit_code(tmp_path, monkeypatch, capsys):
    helper = tmp_path / "helper_mod.py"
    helper.write_text("VALUE = 'from-the-tools-folder'\n", encoding="utf-8")
    script = tmp_path / "tool.py"
    script.write_text(
        "import sys\nfrom helper_mod import VALUE\n"
        "print(VALUE, sys.argv[1:])\nraise SystemExit(int(sys.argv[1]))\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["Singer.exe"])
    assert app.main(["--run-tool", str(script), "3", "x"]) == 3
    assert "from-the-tools-folder ['3', 'x']" in capsys.readouterr().out
    ok = tmp_path / "ok.py"
    ok.write_text("x = 1\n", encoding="utf-8")
    assert app.run_tool([str(ok)]) == 0
    assert app.run_tool([]) == 2


def test_windowed_exe_without_std_streams_does_not_crash(monkeypatch):
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    app._ensure_std_streams()
    assert sys.stdout is not None and sys.stderr is not None
    print("still fine")


def test_redirected_cp1252_output_prints_russian_as_utf8(tmp_path, monkeypatch):
    """Singer.exe --run-tool with output in a pipe/file (song import, CI).

    A frozen Python ignores PYTHONIOENCODING, so Windows handed it cp1252
    and Russian --help text raised UnicodeEncodeError.  Mutation guard:
    without the reconfigure in _ensure_std_streams this test fails.
    """
    import io

    raw = io.BytesIO()
    cp1252 = io.TextIOWrapper(raw, encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", cp1252)
    monkeypatch.setattr(sys, "stderr", cp1252)
    script = tmp_path / "ru_tool.py"
    script.write_text("print('Пересобрать чарт по тексту песни')\n", encoding="utf-8")
    assert app.run_tool([str(script)]) == 0
    sys.stdout.flush()
    assert "Пересобрать чарт" in raw.getvalue().decode("utf-8")


def test_log_goes_to_a_file_and_the_error_text_points_to_it(tmp_path):
    root = logging.getLogger()
    before = list(root.handlers)
    try:
        path = app.setup_logging(tmp_path / "logs" / "singer.log")
        logging.getLogger("singer.test").warning("hello log")
        for h in root.handlers:
            h.flush()
        assert "hello log" in path.read_text(encoding="utf-8")
    finally:
        for h in list(root.handlers):
            if h not in before:
                root.removeHandler(h)
                h.close()
    text = app.error_text(ValueError("boom"), path)
    assert "boom" in text and str(path) in text


def test_icon_files_exist():
    assets = REPO / "singer" / "assets"
    for name in ("icon_1024.png", "singer.ico", "singer.icns"):
        assert (assets / name).stat().st_size > 1000, name
    ico = (assets / "singer.ico").read_bytes()
    assert ico[:4] == b"\x00\x00\x01\x00" and int.from_bytes(ico[4:6], "little") == 7
    assert (assets / "singer.icns").read_bytes()[:4] == b"icns"


def test_mac_app_keeps_its_files_in_resources(monkeypatch, tmp_path):
    exe = tmp_path / "Singer.app" / "Contents" / "MacOS" / "Singer"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe))
    monkeypatch.setattr(sys, "platform", "darwin")
    assert paths.app_root() == tmp_path / "Singer.app" / "Contents" / "Resources"
    assert paths.config_path() == tmp_path / "Singer.app" / "Contents" / "Resources" / "config" / "default.yaml"
