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


def test_gutter_label_stays_inside_the_gutter():
    """Right-aligned names end inside the gutter; the widest one too.

    Mutation guard: drawing at the old fixed ``GUTTER_W_PX - 4`` start
    puts every label's right edge past the gutter onto the roll.
    """
    from singer.ui.pianoroll import GUTTER_W_PX, gutter_text_x

    for width in (14.0, 22.0, 31.0, 40.0):
        x = gutter_text_x(width)
        assert x >= 0.0
        assert x + width <= GUTTER_W_PX - 4
    assert gutter_text_x(14.0) > gutter_text_x(31.0)       # really right-aligned
    assert gutter_text_x(500.0) == 0.0
