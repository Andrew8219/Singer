"""Compare a song's chart with a reference UltraStar chart (e.g. from USDB).

Run from the repo root with Singer's venv:
    .venv\\Scripts\\python.exe tools\\compare_chart.py "Хватит" "C:\\path\\reference.txt"
    .venv\\Scripts\\python.exe tools\\compare_chart.py Songs\\X\\X.txt reference.txt

The first argument is a chart file or part of a song name from the library.
Prints how much of the reference we have, how much of it on the right note
(octave ignored, like the scoring), the time offset and key difference
between the two, and the lines that differ most — the places to fix
(song screen -> ⚙ -> «Проверка и правка чарта»).
See singer/library/chart_compare.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from singer.chart.ultrastar import UltraStarParser  # noqa: E402
from singer.library.catalog import filter_entries, scan_library  # noqa: E402
from singer.library.chart_compare import compare  # noqa: E402


def find_chart(arg: str, songs_dir: Path) -> Path | None:
    p = Path(arg)
    if p.is_file():
        return p
    entries = filter_entries(scan_library(songs_dir), arg)
    if len(entries) == 1:
        return entries[0].default_chart
    if entries:
        print("Подходит несколько песен:", ", ".join(e.folder.name for e in entries))
    else:
        print(f"Песня «{arg}» не найдена")
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Сравнить чарт песни с эталонным чартом")
    ap.add_argument("song", help="чарт (.txt) или часть названия песни")
    ap.add_argument("reference", type=Path, help="эталонный чарт UltraStar (.txt)")
    ap.add_argument("--songs-dir", type=Path, default=REPO / "Songs")
    ap.add_argument("--worst", type=int, default=10, help="сколько худших строк показать")
    args = ap.parse_args(argv)
    ours_path = find_chart(args.song, args.songs_dir)
    if ours_path is None:
        return 1
    ours = UltraStarParser.parse(ours_path)
    ref = UltraStarParser.parse(args.reference)
    rep = compare(ours, ref)
    print(f"Наш чарт: {ours_path.name}\nЭталон:   {args.reference.name}\n")
    print(f"Сдвиг эталона по времени: {rep.offset_ms:+.0f} мс"
          + ("" if rep.key_shift == 0 else f"; эталон в другой тональности: {rep.key_shift:+d} полутона"))
    print(f"Нот эталона: {rep.n_ref}; есть у нас: {rep.found} ({100 * rep.found_share:.0f}%)")
    print(f"Из них на той же ноте (октава не важна): {rep.right_note} ({100 * rep.note_share:.0f}%)")
    if rep.onset_ms is not None:
        print(f"Начала нот: у нас в среднем {rep.onset_ms:+.0f} мс от эталона")
    print(f"Лишних нот у нас: {rep.extra}\n")

    def badness(line):
        miss = line.n_ref - line.found
        wrong = line.found - line.right_note
        late = abs(line.onset_ms or 0.0) / 100.0
        return miss + wrong + late

    worst = sorted((ln for ln in rep.lines if badness(ln) >= 1.0), key=badness, reverse=True)
    if not worst:
        print("Сильных расхождений по строкам нет.")
        return 0
    print("Строки с наибольшими расхождениями:")
    for ln in worst[: args.worst]:
        s = int(max(0.0, ln.start_ms) // 1000)
        onset = "" if ln.onset_ms is None else f", сдвиг {ln.onset_ms:+.0f} мс"
        print(f"  {s // 60}:{s % 60:02d}  нот {ln.found}/{ln.n_ref}, верных {ln.right_note}{onset}"
              f"   «{ln.text[:50]}»")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
