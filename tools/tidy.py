"""Tidy the project folder: one place for everything, no leftovers (2026-09-27).

Run from the repo root with Singer's venv:
    .venv\\Scripts\\python.exe tools\\tidy.py            # show the plan, change nothing
    .venv\\Scripts\\python.exe tools\\tidy.py --apply    # do it
    .venv\\Scripts\\python.exe tools\\tidy.py --purge    # later: delete _to_delete/ for good

Nothing is deleted by --apply: files that are not needed any more are MOVED
into _to_delete/ (same relative paths), so a mistake is undone by moving a
file back.  Check that Singer and the tests work, then --purge (or delete
the folder by hand).

Never touched: song folders and their charts/backups, recordings/, the
lyrics, .venv/, .git/, tools/UltraSinger/, config/.

The plan (see PLAN below):
  * documents in their places: task prompts and old reports -> docs/history/,
    the presentation -> docs/presentation/, screenshots of the old UI ->
    docs/history/img/;
  * singer/incoming/ (source mp3s inside the Python package) -> incoming/;
    an mp3 already imported (the same file sits in a song folder) is a
    duplicate and goes to _to_delete/;
  * obsolete one-off tools (replaced by the in-app import / the new song
    screen / finished investigations) -> _to_delete/;
  * ffmpeg archives (the unpacked ffmpeg-7.1-shared/ is what is used), the
    empty ffmpeg-7.1/, old test logs, build and cache folders, older
    benchmark runs (the newest of each kind stays) -> _to_delete/.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TRASH = "_to_delete"

#: Folders tidy never walks into or moves anything out of.
PROTECTED = (".git", ".venv", "tools/UltraSinger", "recordings", "config", TRASH)

MOVES: tuple[tuple[str, str], ...] = (
    ("singer_mvp_prompt.md", "docs/history/singer_mvp_prompt.md"),
    ("singer_spec_patch.md", "docs/history/singer_spec_patch.md"),
    ("TASK_1_REPORT.md", "docs/history/TASK_1_REPORT.md"),
    ("docs/fix_13_14_prompt.md", "docs/history/prompts/fix_13_14_prompt.md"),
    ("docs/task11_prompt.md", "docs/history/prompts/task11_prompt.md"),
    ("docs/task12_prompt.md", "docs/history/prompts/task12_prompt.md"),
    ("docs/task13_prompt.md", "docs/history/prompts/task13_prompt.md"),
    ("docs/task14_prompt.md", "docs/history/prompts/task14_prompt.md"),
    ("docs/task15_prompt.md", "docs/history/prompts/task15_prompt.md"),
    ("docs/task16_17_prompt.md", "docs/history/prompts/task16_17_prompt.md"),
    ("docs/task18_ui_prompt.md", "docs/history/prompts/task18_ui_prompt.md"),
    ("docs/task19_live_kphrase_prompt.md", "docs/history/prompts/task19_live_kphrase_prompt.md"),
    ("docs/task20_chart_import_prompt.md", "docs/history/prompts/task20_chart_import_prompt.md"),
    ("docs/task20_followup.md", "docs/history/prompts/task20_followup.md"),
    ("docs/task21_live_octave_hybrid_prompt.md",
     "docs/history/prompts/task21_live_octave_hybrid_prompt.md"),
    ("docs/task21_realtime_ball_prompt.md", "docs/history/prompts/task21_realtime_ball_prompt.md"),
    ("docs/ball.png", "docs/history/img/ball.png"),
    ("docs/ball_lag.png", "docs/history/img/ball_lag.png"),
    ("docs/live_f0_line.png", "docs/history/img/live_f0_line.png"),
    ("docs/live_panels.png", "docs/history/img/live_panels.png"),
    ("docs/lyric_lines.png", "docs/history/img/lyric_lines.png"),
    ("docs/results.png", "docs/history/img/results.png"),
    ("docs/results_detail.png", "docs/history/img/results_detail.png"),
    ("Singer — описание проекта и презентация.md", "docs/presentation/Singer — описание проекта и презентация.md"),
    ("Singer — описание проекта и презентация.docx", "docs/presentation/Singer — описание проекта и презентация.docx"),
    ("Singer — описание проекта и презентация.pdf", "docs/presentation/Singer — описание проекта и презентация.pdf"),
)

#: Not needed any more -> _to_delete/.
REMOVE: tuple[str, ...] = (
    # the root script now lives in tools/diag_hostapi.py
    "check_hostapi.py",
    # ffmpeg: the unpacked ffmpeg-7.1-shared/ is the one in use
    "ffmpeg-7.1-full_build.7z", "ffmpeg-7.1-full_build.zip",
    "ffmpeg-7.1-shared.7z", "ffmpeg-7.1-shared.zip", "ffmpeg-7.1",
    # logs, build output
    "pytest_task8.log", "pytest_task10.log", "singer_mvp.egg-info",
    # one-off / replaced tools
    "tools/batch_import.py",            # replaced by the in-app import
    "tools/add_plus_variants.py",       # one-off, done
    "tools/capture_live_screenshot.py",  # task-14 screenshot of the old window
    "tools/shot_lyric_lines.py",        # old one-line lyrics (now two rows)
    "tools/shot_live_panels.py",        # old score tiles (now the song screen)
    "tools/diag_swiftf0.py", "tools/diag_timbre.py",  # backend choice, settled (task 8)
    "tools/diag_latency.py",            # item 9, settled
    # empty import staging (recreated on demand)
    "Songs/.staging",
)

#: Cache folders anywhere (outside PROTECTED).
CACHE_NAMES = ("__pycache__", ".pytest_cache", ".hypothesis")

#: Benchmark runs: keep the newest of each kind (by the name suffix).
BENCH_DIR = "benchmarks"


@dataclass(frozen=True)
class Step:
    kind: str       # "move" | "trash"
    src: Path
    dst: Path
    why: str


def _protected(rel: Path) -> bool:
    s = rel.as_posix()
    return any(s == p or s.startswith(p + "/") for p in PROTECTED)


def _cache_dirs(repo: Path) -> list[Path]:
    """CACHE_NAMES folders, not descending into PROTECTED trees or caches."""
    out: list[Path] = []
    for root, dirs, _files in os.walk(repo):
        rel_root = Path(root).relative_to(repo)
        keep = []
        for d in sorted(dirs):
            rel = rel_root / d
            if _protected(rel):
                continue
            if d in CACHE_NAMES:
                out.append(rel)
            else:
                keep.append(d)
        dirs[:] = keep
    return out


def _sha(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _bench_kind(name: str) -> str:
    parts = name.split("-", 2)
    return parts[2] if len(parts) == 3 else ""


def plan(repo: Path = REPO) -> list[Step]:
    steps: list[Step] = []
    trash = repo / TRASH

    def to_trash(rel: str | Path, why: str) -> None:
        src = repo / rel
        if src.exists():
            steps.append(Step("trash", src, trash / rel, why))

    for src, dst in MOVES:
        if (repo / src).exists() and not (repo / dst).exists():
            steps.append(Step("move", repo / src, repo / dst, "в свою папку"))
    for rel in REMOVE:
        to_trash(rel, "больше не нужен")

    # singer/incoming -> incoming/, duplicates of imported songs to the trash
    incoming = repo / "singer" / "incoming"
    if incoming.is_dir():
        imported: dict[tuple[int, str], Path] = {}
        songs = repo / "Songs"
        if songs.is_dir():
            sizes = {p.stat().st_size for p in incoming.iterdir() if p.is_file()}
            for p in songs.rglob("*"):
                if p.is_file() and p.suffix.lower() in (".mp3", ".wav", ".flac", ".m4a", ".ogg") \
                        and p.stat().st_size in sizes:
                    imported[(p.stat().st_size, _sha(p))] = p
        for p in sorted(incoming.iterdir()):
            if not p.is_file():
                continue
            key = (p.stat().st_size, _sha(p)) if p.stat().st_size in {k[0] for k in imported} else None
            if key is not None and key in imported:
                to_trash(p.relative_to(repo), f"копия {imported[key].relative_to(repo)}")
            else:
                steps.append(Step("move", p, repo / "incoming" / p.name, "ещё не импортирован"))

    # caches (outside protected trees)
    taken = [s.src.relative_to(repo).as_posix() for s in steps]
    for rel in _cache_dirs(repo):
        if not any(rel.as_posix() == t or rel.as_posix().startswith(t + "/") for t in taken):
            to_trash(rel, "кэш, создаётся заново")

    # older benchmark runs
    bench = repo / BENCH_DIR
    if bench.is_dir():
        newest: dict[str, str] = {}
        for d in bench.iterdir():
            if d.is_dir():
                k = _bench_kind(d.name)
                newest[k] = max(newest.get(k, ""), d.name)
        for d in sorted(bench.iterdir()):
            if d.is_dir() and d.name != newest[_bench_kind(d.name)]:
                to_trash(d.relative_to(repo), f"старый прогон, новее: {newest[_bench_kind(d.name)]}")

    return steps


def _size(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def apply(steps: list[Step], repo: Path = REPO) -> None:
    for s in steps:
        s.dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(s.src), str(s.dst))
    incoming = repo / "singer" / "incoming"
    if incoming.is_dir() and not any(incoming.iterdir()):
        incoming.rmdir()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--apply", action="store_true", help="выполнить план")
    ap.add_argument("--purge", action="store_true", help=f"удалить {TRASH}/ навсегда")
    ap.add_argument("--repo", type=Path, default=REPO)
    args = ap.parse_args(argv)
    repo = args.repo.resolve()
    if args.purge:
        t = repo / TRASH
        if not t.exists():
            print(f"{TRASH}/ нет — удалять нечего")
            return 0
        mb = _size(t) / 1e6
        if input(f"Удалить {TRASH}/ ({mb:.0f} МБ) навсегда? [y/N] ").strip().lower() != "y":
            print("отменено")
            return 1
        shutil.rmtree(t)
        print("удалено")
        return 0
    steps = plan(repo)
    if not steps:
        print("Всё уже на своих местах.")
        return 0
    freed = 0
    for s in steps:
        rel_src = s.src.relative_to(repo)
        if s.kind == "move":
            print(f"  переместить  {rel_src}  ->  {s.dst.relative_to(repo)}   ({s.why})")
        else:
            freed += _size(s.src)
            print(f"  в {TRASH}/   {rel_src}   ({s.why})")
    print(f"\nшагов: {len(steps)}, в {TRASH}/ уйдёт {freed / 1e6:.0f} МБ")
    if not args.apply:
        print("Это только план. Выполнить: tools\\tidy.py --apply")
        return 0
    apply(steps, repo)
    print("Готово. Проверь приложение и тесты, потом: tools\\tidy.py --purge")
    return 0


if __name__ == "__main__":
    sys.exit(main())
