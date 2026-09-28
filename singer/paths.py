"""Where Singer's files are: the project folder, or next to Singer.exe.

One answer for the whole app (2026-09-27).  From source the root is the
repository (config/, Songs/, tools/ ...).  In a packaged build
(tools/build_exe.py, PyInstaller) the code lives inside the bundle, so the
root is the folder of the executable, where the build puts config/ and
where the library (Songs/) is kept.
"""

from __future__ import annotations

import sys
from pathlib import Path


def app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def config_path(name: str = "default.yaml") -> Path:
    return app_root() / "config" / name
