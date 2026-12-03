"""Run packaged UltraSinger with shared FFmpeg and the best available device."""

from __future__ import annotations

import ctypes
import msvcrt
import os
import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FFMPEG = ROOT.parents[1] / "ffmpeg" / "bin"
WHEELS = ROOT / "cuda-windows.txt"
# Keep the CPU installation read-only and use separate, versioned GPU packages.
CUDA_NAME = "torch-2.8.0-cu128-py312"
ENTRIES = {"singer_import_runner.py", "ctc_emissions.py", "run_ultrasinger.py"}


def compatible_driver() -> bool:
    if (os.environ.get("SINGER_IMPORT_DEVICE") == "cpu"
            or os.environ.get("CUDA_VISIBLE_DEVICES") in {"", "-1"}):
        return False
    try:
        driver = ctypes.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32" / "nvcuda.dll"))
        version = ctypes.c_int()
        count = ctypes.c_int()
        return (driver.cuInit(0) == 0 and driver.cuDriverGetVersion(ctypes.byref(version)) == 0
                and version.value >= 12080 and driver.cuDeviceGetCount(ctypes.byref(count)) == 0
                and count.value > 0)
    except (OSError, KeyError, AttributeError):
        return False


def worker_args(mode: str, *args: str) -> list[str]:
    return [sys.executable, "-B", "-X", "utf8", "-u", str(Path(__file__).resolve()), mode, *args]


def gpu_site() -> Path | None:
    if not compatible_driver():
        return None
    local = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    parent = local / "Singer" / "Import"
    site = parent / CUDA_NAME
    parent.mkdir(parents=True, exist_ok=True)
    failed = parent / f"{CUDA_NAME}.retry"
    with (parent / f"{CUDA_NAME}.lock").open("a+b") as lock:
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return None
        if failed.is_file() and time.time() - failed.stat().st_mtime < 3600:
            return None
        if not site.is_dir():
            temp = parent / f"{CUDA_NAME}.partial"
            if temp.exists():
                shutil.rmtree(temp)
            # pip temporarily holds both the wheel and the extracted files.
            if shutil.disk_usage(parent).free < 8 * 1024**3:
                print("Singer: для ускорения NVIDIA нужно 8 ГБ свободного места.")
                return None
            temp.mkdir()
            target = temp / "site"
            try:
                print("Singer: первая загрузка пакетов NVIDIA (около 3,5 ГБ).")
                result = subprocess.run(
                    [sys.executable, "-X", "utf8", "-u", "-m", "pip", "--isolated",
                     "--disable-pip-version-check", "install", "--no-deps", "--no-compile",
                     "--no-cache-dir", "--no-input", "--target", str(target), "-r", str(WHEELS)],
                    env={**os.environ, "TEMP": str(temp), "TMP": str(temp)},
                )
                if result.returncode or not probe(target):
                    failed.touch()
                    return None
                target.rename(site)
                return site
            finally:
                shutil.rmtree(temp, ignore_errors=True)
        if probe(site):
            return site
        failed.touch()
        return None


def probe(site: Path) -> bool:
    try:
        return subprocess.run(worker_args("probe", str(site)), timeout=90).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def configure(site: str) -> list:
    dll_dirs = [FFMPEG]
    if site:
        sys.path.insert(0, site)
        dll_dirs.append(Path(site) / "torch" / "lib")
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["SINGER_FFMPEG_BIN"] = str(FFMPEG)
    os.environ["PATH"] = os.pathsep.join([*(str(p) for p in dll_dirs), os.environ.get("PATH", "")])
    return [os.add_dll_directory(str(path)) for path in dll_dirs]


def main(args: list[str]) -> int:
    if args[0] in {"probe", "worker"}:
        mode, site, *rest = args
        dll_handles = configure(site)
        try:
            if mode == "probe":
                import ctranslate2
                import torch
                import torchaudio  # verifies the wheel uses the same Torch ABI

                if not torch.cuda.is_available():
                    return 1
                torch.ones(8, device="cuda").sum().item()
                return int("float16" not in ctranslate2.get_supported_compute_types("cuda"))
            entry, *argv = rest
            if entry not in ENTRIES:
                raise ValueError(f"Unknown UltraSinger entry point: {entry}")
            sys.path.insert(0, str(ROOT))
            sys.argv = [str(ROOT / entry), *argv]
            runpy.run_path(sys.argv[0], run_name="__main__")
            return 0
        finally:
            for handle in dll_handles:
                handle.close()

    entry, *argv = args
    try:
        site = gpu_site()
    except OSError as exc:
        print(f"Singer: ускорение NVIDIA недоступно ({exc}).")
        site = None
    print(f"Singer: импорт на {'NVIDIA' if site else 'CPU'}.")
    return subprocess.run(worker_args("worker", str(site) if site else "", entry, *argv),
                          cwd=ROOT).returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
