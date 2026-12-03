"""Assemble the relocatable Windows x64 UltraSinger runtime."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import sysconfig
import urllib.request
import zipfile
from pathlib import Path

import setup_ultrasinger as overlay

TOOLS = Path(__file__).resolve().parent
PYTHON = "python-3.12.10-embed-amd64.zip"
FFMPEG = "ffmpeg-7.1.1-full_build-shared.zip"
SOURCES = {
    PYTHON: (f"https://www.python.org/ftp/python/3.12.10/{PYTHON}",
             "4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3"),
    FFMPEG: (f"https://github.com/GyanD/codexffmpeg/releases/download/7.1.1/{FFMPEG}",
             "9f28727e8b472a04c1d2e520aaa425dca82721b995139b35710091130ea6e699"),
    "ultrasinger.zip": (
        f"https://codeload.github.com/rakuri255/UltraSinger/zip/{overlay.PINNED}",
        "022b8765b8b0aad452493598d71a0add0e1ba674ae04e512b35f2458a9eb518c"),
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(name: str, downloads: Path) -> Path:
    url, digest = SOURCES[name]
    cached = downloads / name
    if cached.is_file() and sha256(cached) == digest:
        return cached
    temp = cached.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as response, temp.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    if sha256(temp) != digest:
        raise RuntimeError(f"Invalid SHA-256 for {url}")
    temp.replace(cached)
    return cached


def prepare_site_packages(work: Path) -> Path:
    requirements = TOOLS / "ultrasinger-windows.txt"
    site = work / "ultrasinger-site"
    marker = work / "ultrasinger-site.sha256"
    digest = sha256(requirements)
    if site.is_dir() and marker.is_file() and marker.read_text() == digest:
        return site
    marker.unlink(missing_ok=True)
    if site.exists():
        shutil.rmtree(site)
    subprocess.run([sys.executable, "-m", "pip", "--isolated", "install", "--no-compile",
                    "--no-deps", "--no-cache-dir", "--target", str(site),
                    "-r", str(requirements)], check=True)
    marker.write_text(digest)
    return site


def add_windows_import(folder: Path, work: Path) -> None:
    if sys.version_info[:2] != (3, 12) or sysconfig.get_platform() != "win-amd64":
        raise RuntimeError("The Windows package must be built with Python 3.12 x64.")
    downloads = work / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    python_archive = fetch(PYTHON, downloads)
    ffmpeg_archive = fetch(FFMPEG, downloads)
    upstream_archive = fetch("ultrasinger.zip", downloads)
    site = prepare_site_packages(work)

    root = folder / "tools" / "UltraSinger"
    with zipfile.ZipFile(upstream_archive) as archive:
        prefix = f"UltraSinger-{overlay.PINNED}/"
        for item in archive.infolist():
            if not item.filename.startswith(prefix) or item.is_dir():
                continue
            name = item.filename.removeprefix(prefix)
            if name in {"LICENSE", "pyproject.toml"} or name.startswith(("src/", "assets/")):
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(item))
    if any(action == "conflict" for action, _ in overlay.apply(root)):
        raise RuntimeError("The UltraSinger overlay does not match the pinned source.")

    python = root / "python"
    with zipfile.ZipFile(python_archive) as archive:
        archive.extractall(python)
    (python / "python312._pth").write_text(
        "python312.zip\n.\nLib/site-packages\nimport site\n", encoding="ascii")
    shutil.copytree(site, python / "Lib" / "site-packages")

    ffmpeg = folder / "ffmpeg"
    with zipfile.ZipFile(ffmpeg_archive) as archive:
        for item in archive.infolist():
            if item.is_dir():
                continue
            _, name = item.filename.split("/", 1)
            if name.startswith("bin/") or name.lower() in {"license", "license.txt", "readme.txt"}:
                target = ffmpeg / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(item))
    (ffmpeg / "Source.txt").write_text(
        "FFmpeg 7.1.1 shared build by Gyan (GPL), including separate FFmpeg DLLs.\n"
        "Build and configuration: https://github.com/GyanD/codexffmpeg/releases/tag/7.1.1\n"
        "FFmpeg source: https://ffmpeg.org/releases/ffmpeg-7.1.1.tar.xz\n",
        encoding="utf-8")
    subprocess.run([str(python / "python.exe"), "-m", "pip", "check"], check=True,
                   env={**os.environ, "PIP_DISABLE_PIP_VERSION_CHECK": "1"})
