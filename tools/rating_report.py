"""How well does the app's score match your own stars?  (2026-09-28)

Run from the repo root with Singer's venv:
    .venv\\Scripts\\python.exe tools\\rating_report.py [path\\to\\performances.db]

Reads the takes you rated on the results page ("А как тебе самому?") and
prints the rank agreement, the app's mean score per star and the takes
where the two disagree most.  Changes nothing.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from singer.config.store import ConfigStore  # noqa: E402
from singer.rating_report import build_report  # noqa: E402
from singer.storage.db import PerformanceDB  # noqa: E402


def main(argv: list[str]) -> int:
    if argv:
        db_path = Path(argv[0])
    else:
        db_path = Path(str(ConfigStore().get("storage.db_path"))).expanduser()
    if not db_path.exists():
        print(f"Нет базы исполнений: {db_path}")
        return 1
    with PerformanceDB(db_path) as db:
        rep = build_report(db.rated_takes())
    print(rep.verdict)
    if rep.n:
        print()
        print("Звёзды  средний балл приложения  попыток")
        for stars, (mean, count) in rep.mean_by_stars.items():
            print(f"  {'★' * stars:<5}  {mean:>6.1f}                   {count}")
    if rep.disagreements:
        print()
        print("Самые большие расхождения:")
        for g in rep.disagreements:
            print(f"  #{g['id']}  {g.get('artist', '')} — {g.get('song_title', '')}  "
                  f"({g.get('level', '')}): приложение {g['total_score']:.0f}, "
                  f"ты {'★' * int(g['self_rating'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
