"""tools/build_exe.py and singer/paths.py: the packaged app (2026-09-27)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent.parent / "tools"

def test_build_exe_arguments_and_frozen_paths(tmp_path, monkeypatch):
    """tools/build_exe.py: a windowed one-folder build of the launcher, and
    in a frozen app the root (config/, Songs/) is the exe's folder."""
    spec = importlib.util.spec_from_file_location("build_exe", TOOLS / "build_exe.py")
    be = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(be)
    args = be.pyinstaller_args(tmp_path / "l.py", tmp_path / "dist", tmp_path / "w")
    assert args[0].endswith("l.py") and "--windowed" in args and "--onedir" in args
    assert args[args.index("--name") + 1] == "Singer"
    assert "freeze_support()" in be.LAUNCHER and 'if __name__ == "__main__"' in be.LAUNCHER
    assert be.version()

    from singer import paths

    assert paths.app_root() == Path(__file__).resolve().parent.parent
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "Singer" / "Singer.exe"))
    assert paths.app_root() == tmp_path / "Singer"
    assert paths.config_path() == tmp_path / "Singer" / "config" / "default.yaml"


def test_build_carries_icon_assets_import_tools_and_no_calibration(tmp_path):
    """2026-09-28: icon + assets in the bundle, heavy optional stacks left
    out, the scripts song import runs next to the exe, and no copy of this
    computer's latency calibration (config/devices.yaml)."""
    spec = importlib.util.spec_from_file_location("build_exe2", TOOLS / "build_exe.py")
    be = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(be)
    args = be.pyinstaller_args(tmp_path / "l.py", tmp_path / "dist", tmp_path / "w")
    assert Path(args[args.index("--icon") + 1]).is_file()
    assert any(a.endswith("singer/assets") for a in args)
    excluded = {args[i + 1] for i, a in enumerate(args) if a == "--exclude-module"}
    assert {"librosa", "onnxruntime", "scipy", "torch"} <= excluded
    folder = tmp_path / "Singer"
    be.add_files(folder)
    assert (folder / "config" / "default.yaml").is_file()
    assert not (folder / "config" / "devices.yaml").exists()
    for name in be.IMPORT_TOOLS:
        assert (folder / "tools" / name).is_file()
    assert be.platform_tag() in ("windows", "macos", "linux")
