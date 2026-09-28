"""python -m singer

Guarded: the live-score worker process (spawn) re-imports this module as
``__mp_main__`` and must not start a second window.  freeze_support()
makes the same work in a packaged build (tools/build_exe.py).
"""

import multiprocessing

from singer.app import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
