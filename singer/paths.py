"""Where Singer's files are: the project folder, or next to Singer.exe.

One answer for the whole app (2026-09-27).  From source the root is the
repository (config/, Songs/, tools/ ...).  In a packaged build
(tools/build_exe.py, PyInstaller) the code lives inside the bundle, so the
root is the folder of the executable, where the build puts config/.

2026-09-28 (packaged app on any computer): the install folder may be
read-only (Program Files), so nothing the app WRITES lives there when
frozen — the library defaults to Documents/Singer/Songs, the latency
calibration and the log go to ~/.singer next to the settings, the takes
database, favourites and playlists that were already there.  From source
everything stays where it was (repository Songs/, config/devices.yaml).
The library folder and the UltraSinger folder can be chosen in the
settings (keys ``songs_dir`` and ``ultrasinger_dir``).
"""

from __future__ import annotations

import sys
from pathlib import Path


def frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def app_root() -> Path:
    if frozen():
        exe_dir = Path(sys.executable).resolve().parent
        # macOS: Singer.app/Contents/MacOS/Singer — data files belong in
        # Contents/Resources (code signing treats MacOS/ as code only).
        if sys.platform == "darwin" and exe_dir.name == "MacOS":
            return exe_dir.parent / "Resources"
        return exe_dir
    return Path(__file__).resolve().parent.parent


def config_path(name: str = "default.yaml") -> Path:
    return app_root() / "config" / name


def user_dir() -> Path:
    """Per-user data (settings, takes, calibration, log): ~/.singer."""
    return Path.home() / ".singer"


def devices_path() -> Path:
    """Latency calibration (written by the calibration wizard)."""
    if frozen():
        return user_dir() / "devices.yaml"
    return config_path("devices.yaml")


def portable_songs_dir() -> Path | None:
    """``Songs`` next to Singer.exe: a portable copy (tools/make_portable.py).

    The folder with the program and its songs is copied as a whole to a
    flash drive or another computer and just works — no setup, no install.
    """
    if not frozen():
        return None
    exe_dir = Path(sys.executable).resolve().parent
    if sys.platform == "darwin" and exe_dir.name == "MacOS":
        exe_dir = exe_dir.parent.parent.parent          # the folder holding Singer.app
    candidate = exe_dir / "Songs"
    return candidate if candidate.is_dir() else None


def songs_dir(settings: dict | None = None) -> Path:
    """The song library: a portable Songs/ next to the program, else the
    settings' choice, else the default place."""
    portable = portable_songs_dir()
    if portable is not None:
        return portable
    custom = (settings or {}).get("songs_dir")
    if custom:
        return Path(str(custom)).expanduser()
    if frozen():
        return Path.home() / "Documents" / "Singer" / "Songs"
    return app_root() / "Songs"


def ultrasinger_dir(settings: dict | None = None) -> Path:
    """The UltraSinger checkout used by song import (own venv inside)."""
    custom = (settings or {}).get("ultrasinger_dir")
    if custom:
        return Path(str(custom)).expanduser()
    return app_root() / "tools" / "UltraSinger"


def log_path() -> Path:
    return user_dir() / "singer.log"
