"""Left pitch gutter (Qt-free logic): note names + row styles."""

from __future__ import annotations

from singer.ui.geometry import midi_name
from singer.ui.pianoroll import gutter_style


def test_midi_name_scientific_pitch():
    """MIDI 60 is C4; sharps only."""
    assert midi_name(60) == "C4"
    assert midi_name(69) == "A4"
    assert midi_name(61) == "C#4"
    assert midi_name(72) == "C5"
    assert midi_name(59) == "B3"


def test_gutter_style_active_used_idle():
    """Active row wins over used; used over idle."""
    used = frozenset({69, 72})
    assert gutter_style(69, used, 69) == "active"
    assert gutter_style(72, used, 69) == "used"
    assert gutter_style(70, used, 69) == "idle"
    assert gutter_style(69, used, None) == "used"
    assert gutter_style(70, frozenset(), None) == "idle"
