#!/bin/bash
# macOS: launch Singer from the source folder with a double click in Finder
# (docs/mac_setup.md).  The Terminal window stays open for the log.
cd "$(dirname "$0")"
exec .venv/bin/python -m singer
