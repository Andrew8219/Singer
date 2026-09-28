"""Entry point: python -m singer [chart.txt [audio]]"""

from __future__ import annotations

import logging
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    argv = sys.argv[1:] if argv is None else argv

    from PySide6.QtWidgets import QApplication
    from singer.ui.main_window import MainWindow

    from singer.ui import theme

    app = QApplication(sys.argv)
    app.setStyleSheet(theme.stylesheet())
    window = MainWindow()
    if argv:
        window.load_chart(Path(argv[0]))
        if len(argv) > 1:
            window.load_audio(Path(argv[1]))
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
