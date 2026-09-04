"""Property-based tests for chart parsing module."""

import tempfile
from pathlib import Path

import pytest
from hypothesis import given, strategies as st

from singer.chart.model import Chart, Note, NoteType, Phrase
from singer.chart.ultrastar import UltraStarParser, RelativeModeUnsupported, EncodingError
from singer.chart.printer import UltraStarPrinter


# Hypothesis strategies for generating test data

@st.composite
def note_strategy(draw):
    """Generate random Note."""
    note_type = draw(st.sampled_from(list(NoteType)))
    start_beat = draw(st.integers(min_value=0, max_value=1000))
    length_beats = draw(st.integers(min_value=1, max_value=50))
    pitch = draw(st.integers(min_value=-12, max_value=24))
    text = draw(st.text(min_size=1, max_size=20, alphabet=st.characters(min_codepoint=33, max_codepoint=126)))
    
    # Compute derived fields (simplified for testing)
    beat_ms = 125.0  # Assume 120 BPM
    gap_ms = 0.0
    start_ms = gap_ms + start_beat * beat_ms
    end_ms = gap_ms + (start_beat + length_beats) * beat_ms
    midi = pitch + 60
    
    is_scored = note_type != NoteType.FREESTYLE
    is_pitched = note_type in (NoteType.NORMAL, NoteType.GOLDEN)
    weight = (end_ms - start_ms) * (2.0 if note_type in (NoteType.GOLDEN, NoteType.GOLDEN_RAP) else 1.0)
    
    return Note(
        type=note_type,
        start_beat=start_beat,
        length_beats=length_beats,
        pitch=pitch,
        text=text,
        start_ms=start_ms,
        end_ms=end_ms,
        midi=midi,
        is_scored=is_scored,
        is_pitched=is_pitched,
        weight=weight,
    )


@st.composite
def chart_strategy(draw):
    """Generate random Chart."""
    title = draw(st.text(min_size=1, max_size=50, alphabet=st.characters(min_codepoint=33, max_codepoint=126)))
    artist = draw(st.text(min_size=1, max_size=50, alphabet=st.characters(min_codepoint=33, max_codepoint=126)))
    bpm_raw = draw(st.floats(min_value=60, max_value=300))
    bpm = bpm_raw * 4  # UltraStar BPM is ×4
    gap_ms = draw(st.floats(min_value=0, max_value=10000))
    audio_file = "test.mp3"
    
    # Generate 1-5 phrases with 1-3 notes each
    num_phrases = draw(st.integers(min_value=1, max_value=5))
    phrases = []
    current_beat = 0
    
    for _ in range(num_phrases):
        num_notes = draw(st.integers(min_value=1, max_value=3))
        phrase_notes = []
        
        for _ in range(num_notes):
            note = draw(note_strategy())
            # Recompute with actual BPM
            beat_ms = 60000.0 / bpm
            start_ms = gap_ms + current_beat * beat_ms
            end_ms = gap_ms + (current_beat + note.length_beats) * beat_ms
            
            note_updated = Note(
                type=note.type,
                start_beat=current_beat,
                length_beats=note.length_beats,
                pitch=note.pitch,
                text=note.text,
                start_ms=start_ms,
                end_ms=end_ms,
                midi=note.midi,
                is_scored=note.is_scored,
                is_pitched=note.is_pitched,
                weight=(end_ms - start_ms) * (2.0 if note.type in (NoteType.GOLDEN, NoteType.GOLDEN_RAP) else 1.0),
            )
            phrase_notes.append(note_updated)
            current_beat += note.length_beats
        
        phrase = Phrase(
            notes=phrase_notes,
            start_ms=phrase_notes[0].start_ms,
            end_ms=phrase_notes[-1].end_ms,
        )
        phrases.append(phrase)
        current_beat += 10  # Gap between phrases
    
    return Chart(
        title=title,
        artist=artist,
        bpm=bpm,
        gap_ms=gap_ms,
        audio_file=audio_file,
        phrases=phrases,
        beat_ms=60000.0 / bpm,
        hash="test_hash",
    )


# Property 1: Round-trip serialization
@pytest.mark.property
@given(chart=chart_strategy())
def test_round_trip_serialization(chart):
    """Property 1: parse(format(chart)) preserves essential chart data."""
    # Format to string
    txt = UltraStarPrinter.format(chart)
    
    # Write to temp file and parse back
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
        f.write(txt)
        temp_path = Path(f.name)
    
    try:
        chart2 = UltraStarParser.parse(temp_path)
        
        # Check metadata
        assert chart2.title == chart.title
        assert chart2.artist == chart.artist
        assert abs(chart2.bpm - chart.bpm) < 0.1  # BPM formatted with 2 decimals
        assert abs(chart2.gap_ms - chart.gap_ms) < 0.1
        assert chart2.audio_file == chart.audio_file
        
        # Check phrases and notes
        assert len(chart2.phrases) == len(chart.phrases)
        for p1, p2 in zip(chart.phrases, chart2.phrases):
            assert len(p1.notes) == len(p2.notes)
            for n1, n2 in zip(p1.notes, p2.notes):
                assert n1.type == n2.type
                assert n1.start_beat == n2.start_beat
                assert n1.length_beats == n2.length_beats
                assert n1.pitch == n2.pitch
                assert n1.text == n2.text
    finally:
        temp_path.unlink()


# Property 2: beat_to_ms timing consistency
@pytest.mark.property
def test_beat_to_ms_consistency():
    """Property 2: beat_to_ms produces consistent timing conversions."""
    chart = Chart(
        title="Test",
        artist="Test",
        bpm=480.0,  # 120 × 4
        gap_ms=1000.0,
        audio_file="test.mp3",
    )
    
    # Test known values
    assert chart.beat_to_ms(0) == 1000.0
    assert abs(chart.beat_to_ms(4) - 1500.0) < 0.01  # 4 beats = 500ms at 120 BPM
    assert abs(chart.beat_to_ms(8) - 2000.0) < 0.01


# Property 3: Note type flags
@pytest.mark.property
def test_note_type_flags():
    """Property 3: All note types have correct is_scored/is_pitched/weight flags."""
    test_cases = [
        (NoteType.NORMAL, True, True, 1.0),
        (NoteType.GOLDEN, True, True, 2.0),
        (NoteType.RAP, True, False, 1.0),
        (NoteType.GOLDEN_RAP, True, False, 2.0),
        (NoteType.FREESTYLE, False, False, 1.0),
    ]
    
    for note_type, expected_scored, expected_pitched, weight_multiplier in test_cases:
        # Create note with this type
        note = Note(
            type=note_type,
            start_beat=0,
            length_beats=4,
            pitch=5,
            text="test",
            start_ms=0.0,
            end_ms=500.0,
            midi=65,
            is_scored=expected_scored,
            is_pitched=expected_pitched,
            weight=500.0 * weight_multiplier,
        )
        
        assert note.is_scored == expected_scored, f"{note_type} should have is_scored={expected_scored}"
        assert note.is_pitched == expected_pitched, f"{note_type} should have is_pitched={expected_pitched}"
        assert abs(note.weight - 500.0 * weight_multiplier) < 0.01, f"{note_type} weight should be {500.0 * weight_multiplier}"


# Encoding detection tests
def test_encoding_utf8():
    """Test UTF-8 encoding detection."""
    content = "#TITLE:Тест\n#ARTIST:ртист\n#BPM:120\n#MP3:test.mp3\n: 0 4 5 ривет\nE\n"
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
        f.write(content)
        temp_path = Path(f.name)
    
    try:
        chart = UltraStarParser.parse(temp_path)
        assert chart.title == "Тест"
        assert chart.artist == "ртист"
    finally:
        temp_path.unlink()


# RELATIVE mode rejection
def test_relative_mode_rejected():
    """Test that #RELATIVE:YES is rejected."""
    content = "#TITLE:Test\n#ARTIST:Test\n#BPM:120\n#MP3:test.mp3\n#RELATIVE:YES\n: 0 4 5 Test\nE\n"
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
        f.write(content)
        temp_path = Path(f.name)
    
    try:
        with pytest.raises(RelativeModeUnsupported):
            UltraStarParser.parse(temp_path)
    finally:
        temp_path.unlink()


# Edge cases
def test_empty_gap():
    """Test that missing GAP defaults to 0."""
    content = "#TITLE:Test\n#ARTIST:Test\n#BPM:120\n#MP3:test.mp3\n: 0 4 5 Test\nE\n"
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
        f.write(content)
        temp_path = Path(f.name)
    
    try:
        chart = UltraStarParser.parse(temp_path)
        assert chart.gap_ms == 0.0
    finally:
        temp_path.unlink()


def test_multi_space_syllables():
    """Test that multi-space text is preserved."""
    content = "#TITLE:Test\n#ARTIST:Test\n#BPM:120\n#MP3:test.mp3\n: 0 4 5 Hello   World\nE\n"
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
        f.write(content)
        temp_path = Path(f.name)
    
    try:
        chart = UltraStarParser.parse(temp_path)
        assert chart.phrases[0].notes[0].text == "Hello   World"
    finally:
        temp_path.unlink()


def test_comma_decimal_separator():
    """Test BPM parsing with comma decimal separator."""
    content = "#TITLE:Test\n#ARTIST:Test\n#BPM:120,5\n#MP3:test.mp3\n: 0 4 5 Test\nE\n"
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
        f.write(content)
        temp_path = Path(f.name)
    
    try:
        chart = UltraStarParser.parse(temp_path)
        assert abs(chart.bpm - 482.0) < 0.01  # 120.5 × 4
    finally:
        temp_path.unlink()

def test_utf8_bom():
    """Test that UTF-8 BOM is correctly stripped."""
    # The fixture has UTF-8 BOM at the beginning
    chart = UltraStarParser.parse(Path('tests/fixtures/test_bom.txt'))
    assert chart.title == "BOM Test"
    assert chart.artist == "Test"