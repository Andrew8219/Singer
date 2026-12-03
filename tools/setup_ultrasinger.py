"""Put Singer's own files into the UltraSinger checkout (2026-09-28).

tools/UltraSinger/ is a separate git checkout of
https://github.com/rakuri255/UltraSinger (own .venv, ignored by Singer's
git).  Singer needs a few files inside it that upstream does not have;
their master copies live in tools/ultrasinger_overlay/ (in Singer's git):

  * singer_import_runner.py — the in-app importer's entry point
    (singer/library/importer.py);
  * run_ultrasinger.py — the same for tools/make_chart.py;
  * ctc_emissions.py — character posteriors for tools/lyrics_chart.py;
  * src/modules/**/__init__.py — package markers upstream lacks;
  * patches/ffmpeg_helper.patch — in-place extract fix and video probe
    (applied with git apply).

Run from the repo root with Singer's venv:
    .venv\\Scripts\\python.exe tools\\setup_ultrasinger.py           # show what is missing
    .venv\\Scripts\\python.exe tools\\setup_ultrasinger.py --apply   # copy + patch

A fresh checkout first:
    git clone https://github.com/rakuri255/UltraSinger tools/UltraSinger
    git -C tools/UltraSinger checkout e94d94246042e48214286a0e144a4bd25832e60e
then the UltraSinger venv as in docs/song_import_howto.md.
"""

from __future__ import annotations

import argparse
import filecmp
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OVERLAY = REPO / "tools" / "ultrasinger_overlay"
CHECKOUT = REPO / "tools" / "UltraSinger"
PINNED = "e94d94246042e48214286a0e144a4bd25832e60e"   # upstream commit the patch is made against


def overlay_files(overlay: Path = OVERLAY) -> list[Path]:
    """Overlay files to copy, relative to the overlay root (patches excluded)."""
    return sorted(p.relative_to(overlay) for p in overlay.rglob("*")
                  if p.is_file() and p.relative_to(overlay).parts[0] != "patches"
                  and "__pycache__" not in p.parts)


def patches(overlay: Path = OVERLAY) -> list[Path]:
    return sorted((overlay / "patches").glob("*.patch"))


def _git_apply(checkout: Path, patch: Path, *flags: str) -> bool:
    # A release stages a source archive inside Singer's own checkout.
    env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(checkout.parent.resolve())}
    r = subprocess.run(["git", "-C", str(checkout), "apply", *flags, str(patch)],
                       capture_output=True, text=True, env=env)
    return r.returncode == 0


def patch_state(checkout: Path, patch: Path) -> str:
    """'applied', 'missing' (applies cleanly) or 'conflict'."""
    if _git_apply(checkout, patch, "--check", "--reverse"):
        return "applied"
    if _git_apply(checkout, patch, "--check"):
        return "missing"
    return "conflict"


def plan(checkout: Path = CHECKOUT, overlay: Path = OVERLAY) -> list[tuple[str, Path]]:
    """[(action, path)] still to do: 'copy' / 'update' a file, 'patch' / 'conflict' a patch."""
    todo: list[tuple[str, Path]] = []
    for rel in overlay_files(overlay):
        dst = checkout / rel
        if not dst.exists():
            todo.append(("copy", rel))
        elif not filecmp.cmp(overlay / rel, dst, shallow=False):
            todo.append(("update", rel))
    for p in patches(overlay):
        state = patch_state(checkout, p)
        if state != "applied":
            todo.append(("patch" if state == "missing" else "conflict", p.relative_to(overlay)))
    return todo


def apply(checkout: Path = CHECKOUT, overlay: Path = OVERLAY) -> list[tuple[str, Path]]:
    todo = plan(checkout, overlay)
    for action, rel in todo:
        if action in ("copy", "update"):
            (checkout / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(overlay / rel, checkout / rel)
        elif action == "patch":
            if not _git_apply(checkout, overlay / rel):
                raise SystemExit(f"git apply failed: {rel}")
    return todo


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--apply", action="store_true", help="copy the files and apply the patches")
    args = ap.parse_args(argv)
    if not (CHECKOUT / ".git").exists():
        print(f"Нет {CHECKOUT} — сначала клонируй UltraSinger (команды в начале этого файла).")
        return 1
    head = subprocess.run(["git", "-C", str(CHECKOUT), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    if head != PINNED:
        print(f"Внимание: UltraSinger на {head[:10]}, патч сделан для {PINNED[:10]}.")
    todo = apply() if args.apply else plan()
    if not todo:
        print("UltraSinger готов: все файлы Singer на месте.")
        return 0
    for action, rel in todo:
        print(f"  {action:8s} {rel}")
    conflicts = [r for a, r in todo if a == "conflict"]
    if conflicts:
        print("Патч не накладывается — файл в UltraSinger изменён по-другому, разберись вручную.")
        return 1
    print("Готово." if args.apply else "Запусти с --apply, чтобы сделать это.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
