"""18.4 evidence: results widget on a real take, offscreen.

Runs a 2-note synthetic take offline, opens ResultsScreenWidget on the
result, grabs the summary tab and the detail tab.  Asserts the big total
matches the scored total (not a placeholder) and both tabs exist.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QLabel, QTabWidget

from singer.config.store import ConfigStore
from singer.engine import PerformanceEngine
from singer.ui.results import ResultsScreenWidget, format_score
from tests.fixtures.singer import SyntheticSinger


def main(out_path: str, tmp_dir: str) -> None:
    import tempfile
    from pathlib import Path

    app = QApplication([])
    singer = SyntheticSinger.with_notes(
        [(500, 1500, 69), (2000, 1500, 72)]
    ).perfect()
    with tempfile.TemporaryDirectory(dir=tmp_dir) as td:
        tmp = Path(td)
        chart, wav = singer.render(tmp, stem="results")
        engine = PerformanceEngine(ConfigStore())
        result = engine.run_offline(
            chart, wav, db_path=tmp / "takes.db",
            trace_dir=tmp / "traces", keep_audio=False,
        )
        print(f"take total: {result.score.score:.1f}")
        widget = ResultsScreenWidget(result.score, result.note_rows)
        widget.resize(560, 420)
        widget.show()
        app.processEvents()
        pixmap = widget.grab()
        if not pixmap.save(out_path):
            raise SystemExit(f"failed to save {out_path}")
        print(f"saved {out_path} ({pixmap.width()}x{pixmap.height()})")

        tabs = widget.findChild(QTabWidget)
        assert tabs is not None and tabs.count() == 2, "two tabs: summary + detail"
        big = widget.findChildren(QLabel)
        assert any(format_score(result.score.score) in lab.text() for lab in big), (
            "big total not rendered"
        )

        tabs.setCurrentIndex(1)
        app.processEvents()
        detail_path = str(Path(out_path).with_name("results_detail.png"))
        pixmap2 = widget.grab()
        if not pixmap2.save(detail_path):
            raise SystemExit(f"failed to save {detail_path}")
        print(f"saved {detail_path}")


if __name__ == "__main__":
    main(
        sys.argv[1] if len(sys.argv) > 1 else "docs/results.png",
        sys.argv[2] if len(sys.argv) > 2 else ".",
    )
