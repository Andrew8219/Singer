"""UltraStar format pretty printer.

Implements Chart serialization back to valid .txt format for round-trip testing (Req 1.19).
"""

from singer.chart.model import Chart, NoteType


class UltraStarPrinter:
    """Format Chart objects back to UltraStar .txt format."""
    
    @staticmethod
    def format(chart: Chart) -> str:
        """
        Format Chart to UltraStar .txt format.
        
        Args:
            chart: Chart object to serialize
            
        Returns:
            Valid UltraStar .txt file content
        """
        lines = []

        # Required headers.
        # The format cannot carry edge whitespace in header values: the
        # parser strips them (ultrastar.py), so a value of " " would come
        # back as "".  Normalise explicitly here so that
        # parse(format(x)) == normalised(x) holds by construction.
        lines.append(f"#TITLE:{chart.title.strip()}")
        lines.append(f"#ARTIST:{chart.artist.strip()}")
        
        # chart.bpm already holds the raw #BPM value -- write it verbatim.
        # repr() of a float round-trips exactly; comma is the format's separator.
        lines.append(f"#BPM:{chart.bpm!r}".replace('.', ','))

        if chart.gap_ms != 0:
            lines.append(f"#GAP:{chart.gap_ms!r}")
        
        lines.append(f"#MP3:{chart.audio_file}")
        
        # Optional headers
        if chart.video_file:
            lines.append(f"#VIDEO:{chart.video_file}")
        if chart.cover_file:
            lines.append(f"#COVER:{chart.cover_file}")
        if chart.background_file:
            lines.append(f"#BACKGROUND:{chart.background_file}")
        if chart.language:
            lines.append(f"#LANGUAGE:{chart.language}")
        if chart.edition:
            lines.append(f"#EDITION:{chart.edition}")
        if chart.genre:
            lines.append(f"#GENRE:{chart.genre}")
        if chart.year:
            lines.append(f"#YEAR:{chart.year}")
        if chart.creator:
            lines.append(f"#CREATOR:{chart.creator}")
        if chart.start_ms is not None:
            lines.append(f"#START:{chart.start_ms / 1000:.2f}")
        if chart.end_ms is not None:
            lines.append(f"#END:{chart.end_ms:.0f}")
        
        # Notes
        for i, phrase in enumerate(chart.phrases):
            for note in phrase.notes:
                # Format: <type> <start_beat> <length_beats> <pitch> <text>
                note_line = f"{note.type.value} {note.start_beat} {note.length_beats} {note.pitch} {note.text}"
                lines.append(note_line)
            
            # Line break after phrase (except last)
            if i < len(chart.phrases) - 1:
                # Use beat of next phrase start
                next_phrase = chart.phrases[i + 1]
                line_break_beat = next_phrase.notes[0].start_beat
                lines.append(f"- {line_break_beat}")
        
        # End marker
        lines.append("E")
        
        return '\n'.join(lines) + '\n'