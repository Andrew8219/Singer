"""First-start helpers (singer/ui/first_run.py): mic level meter, heard note."""

from __future__ import annotations

import numpy as np

from singer.config.store import ConfigStore
from singer.pitch.backend_yin import YinBackend
from singer.ui.first_run import heard_note, level_percent, to_16k


def test_level_percent():
    assert level_percent(np.zeros(100)) == (0.0, -120.0)
    pct, db = level_percent(np.full(100, 0.1))
    assert round(db) == -20 and round(pct) == 67
    assert level_percent(np.ones(10))[0] == 100.0
    assert level_percent(np.array([]))[0] == 0.0


def test_heard_note_from_a_48k_tone():
    t = np.arange(int(0.3 * 48000)) / 48000.0
    tone = 0.3 * np.sin(2 * np.pi * 220.0 * t)                  # A3
    x = to_16k(tone, 48000)
    assert x.size == int(tone.size / 3)
    assert heard_note(x, YinBackend(ConfigStore().default)) == "A3"
    assert heard_note(np.zeros(8000, np.float32), YinBackend(ConfigStore().default)) is None
