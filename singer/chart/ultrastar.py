"""UltraStar format parser.

Implements encoding detection, header parsing, note parsing with timing conversions,
and comprehensive error handling per Requirements 1.1-1.22.
"""

import hashlib
import logging
from pathlib import Path
from typing import Optional

from singer.chart.model import Chart, Note, NoteType, Phrase

logger = logging.getLogger(__name__)


class RelativeModeUnsupported(Exception):
    """Raised when #RELATIVE:YES is encountered (Req 1.14)."""
    pass


class EncodingError(Exception):
    """Raised when file cannot be decoded (Req 1.17)."""
    
    def __init__(self, tried_encodings: list[str]):
        self.tried_encodings = tried_encodings
        super().__init__(f"Failed to decode file with encodings: {', '.join(tried_encodings)}")


class UltraStarParser:
    """Parse UltraStar .txt files into Chart objects."""
    
    # Encoding detection order (Req 1.16)
    FALLBACK_ENCODINGS = ['utf-8-sig', 'utf-8', 'cp1252', 'cp1251']
    
    @staticmethod
    def parse(path: Path, golden_weight: float = 2.0) -> Chart:
        """
        Parse UltraStar file.
        
        Args:
            path: Path to .txt file
            golden_weight: Weight multiplier for golden notes (from config)
            
        Returns:
            Parsed Chart object
            
        Raises:
            RelativeModeUnsupported: If #RELATIVE:YES (Req 1.14)
            EncodingError: If all encoding attempts fail (Req 1.17)
            ValueError: If required headers missing or malformed
        """
        # Read file with encoding detection
        content, encoding_used = UltraStarParser._read_file(path)
        logger.debug(f"Decoded {path.name} as {encoding_used}")
        
        lines = content.splitlines()
        
        # Parse headers
        headers = {}
        note_lines = []
        i = 0
        
        while i < len(lines):
            raw_line = lines[i].rstrip('\r\n')
            line = raw_line.strip()
            i += 1
            
            if not line:
                continue
            
            if line.startswith('#'):
                # Header line
                if ':' not in line:
                    continue
                key, _, value = line[1:].partition(':')
                key = key.upper().strip()
                value = value.strip()
                
                # Check for RELATIVE mode (Req 1.14)
                if key == 'RELATIVE' and value.upper() in ('YES', '1', 'TRUE'):
                    raise RelativeModeUnsupported(f"RELATIVE mode is not supported (found in {path.name})")
                
                # Warn on multiple BPM headers (Req 1.21)
                if key == 'BPM' and 'BPM' in headers:
                    logger.warning(f"{path.name}: Multiple #BPM headers (tempo maps) are not supported; using first value")
                    continue
                
                headers[key] = value
            else:
                # Note or control line.
                # Keep trailing spaces: they belong to the syllable text (Req 1.5).
                note_lines.append(raw_line.lstrip(' \t'))
        
        # Validate required headers (Req 1.1)
        required = ['TITLE', 'ARTIST', 'BPM']
        if 'MP3' not in headers and 'AUDIO' not in headers:
            raise ValueError(f"Missing required header: MP3 or AUDIO")
        for req in required:
            if req not in headers:
                raise ValueError(f"Missing required header: #{req}")
        
        # Extract metadata
        title = headers['TITLE']
        artist = headers['ARTIST']
        # Chart.bpm stores the RAW #BPM value from the file.
        # The format's implicit ×4 lives in the beat_ms formula, not in this field.
        bpm = UltraStarParser._parse_bpm(headers['BPM'])
        gap_ms = float(UltraStarParser._normalize_number(headers.get('GAP', '0')))  # Req 1.2
        audio_file = headers.get('MP3') or headers.get('AUDIO')
        
        # Optional metadata
        video_file = headers.get('VIDEO')
        cover_file = headers.get('COVER')
        background_file = headers.get('BACKGROUND')
        language = headers.get('LANGUAGE') or None
        edition = headers.get('EDITION') or None
        genre = headers.get('GENRE') or None
        year = int(headers['YEAR']) if 'YEAR' in headers and headers['YEAR'].isdigit() else None
        creator = headers.get('CREATOR') or None
        
        # Timing boundaries (Req 1.20)
        start_ms = float(UltraStarParser._normalize_number(headers['START'])) * 1000 if 'START' in headers and headers['START'] else None
        end_ms = float(UltraStarParser._normalize_number(headers['END'])) if 'END' in headers and headers['END'] else None
        
        # Compute beat_ms
        beat_ms = 60000.0 / (bpm * 4)   # Req 1.4: #BPM is implicitly quadrupled
        
        # Parse notes
        phrases = UltraStarParser._parse_notes(
            note_lines, 
            beat_ms, 
            gap_ms, 
            golden_weight,
            path.name
        )
        
        # Compute content hash
        content_hash = UltraStarParser._compute_hash(title, artist, phrases)
        
        return Chart(
            title=title,
            artist=artist,
            bpm=bpm,
            gap_ms=gap_ms,
            audio_file=audio_file,
            video_file=video_file,
            cover_file=cover_file,
            background_file=background_file,
            language=language,
            edition=edition,
            genre=genre,
            year=year,
            creator=creator,
            start_ms=start_ms,
            end_ms=end_ms,
            phrases=phrases,
            beat_ms=beat_ms,
            hash=content_hash,
        )
    
    @staticmethod
    def _read_file(path: Path) -> tuple[str, str]:
        """
        Read file with encoding detection.
        
        Returns:
            (content, encoding_used)
            
        Raises:
            EncodingError: If all attempts fail
        """
        # Try reading to detect #ENCODING header
        encoding_header = None
        try:
            with open(path, 'rb') as f:
                first_lines = f.read(1024).decode('utf-8', errors='ignore')
                for line in first_lines.splitlines():
                    if line.startswith('#ENCODING:'):
                        encoding_header = line.split(':', 1)[1].strip().lower()
                        break
        except Exception:
            pass
        
        # Build encoding list (Req 1.16)
        encodings = []
        if encoding_header:
            encodings.append(encoding_header)
        encodings.extend(UltraStarParser.FALLBACK_ENCODINGS)
        
        # Try each encoding.
        #
        # Careful: single-byte codecs such as cp1252 decode ALMOST ANY byte
        # without raising, so a CP1251 (Cyrillic) file silently turns into
        # mojibake ('Тест' -> 'Òåñò') instead of failing. Exceptions alone
        # cannot separate cp1251 from cp1252 -- we must score the result.
        raw = path.read_bytes()
        tried = []
        candidates = []
        for enc in encodings:
            try:
                text = raw.decode(enc)
            except (UnicodeDecodeError, LookupError):
                tried.append(enc)
                continue
            # Strict Unicode codecs are self-validating: trust them immediately.
            if enc.replace('_', '-').lower() in ('utf-8', 'utf-8-sig', 'utf-16',
                                                 'utf-16-le', 'utf-16-be', 'utf-32'):
                return text, enc
            candidates.append((enc, text))

        if candidates:
            # Prefer a decoding whose letters form a coherent Cyrillic text.
            best_enc, best_text = candidates[0]
            best_share = UltraStarParser._cyrillic_share(best_text)
            for enc, text in candidates[1:]:
                share = UltraStarParser._cyrillic_share(text)
                if share > best_share + 0.10:
                    best_enc, best_text, best_share = enc, text, share
            return best_text, best_enc

        raise EncodingError(tried)

    @staticmethod
    def _cyrillic_share(text: str) -> float:
        """Fraction of alphabetic characters that are Cyrillic.

        Genuine Russian text scores near 1.0; a Western-European text
        mis-decoded as CP1251 scores near 0.0, because its umlauts are a
        handful of characters among mostly ASCII letters.
        """
        letters = [c for c in text if c.isalpha()]
        if not letters:
            return 0.0
        cyr = sum(1 for c in letters if '\u0400' <= c <= '\u04FF')
        return cyr / len(letters)
    
    
    @staticmethod
    def _normalize_number(value: str) -> str:
        """Normalize number format: replace comma with period."""
        return value.replace(',', '.')

    @staticmethod
    def _parse_bpm(value: str) -> float:
        """Parse BPM, normalizing comma to period (Req 1.3)."""
        return float(value.replace(',', '.'))
    
    @staticmethod
    def _parse_notes(
        lines: list[str], 
        beat_ms: float, 
        gap_ms: float, 
        golden_weight: float,
        filename: str
    ) -> list[Phrase]:
        """
        Parse note lines into phrases.
        
        Args:
            lines: Note/control lines
            beat_ms: Milliseconds per beat
            gap_ms: GAP offset
            golden_weight: Multiplier for golden notes
            filename: For warning messages
            
        Returns:
            List of Phrase objects
        """
        phrases = []
        current_phrase_notes = []
        
        for line in lines:
            if not line:
                continue
            
            # End marker (Req 1.13)
            if line.startswith('E'):
                break
            
            # Line break marker (Req 1.12)
            if line.startswith('-'):
                if current_phrase_notes:
                    phrase = UltraStarParser._create_phrase(current_phrase_notes)
                    phrases.append(phrase)
                    current_phrase_notes = []
                continue
            
            # Check for multiplayer markers (Req 1.15)
            if line.startswith('P2') or line.startswith('P3') or line.startswith('P '):
                logger.warning(f"{filename}: Multiplayer notes (P2/P3) are not supported; ignoring")
                continue
            
            # Parse note
            note_type_char = line[0]
            if note_type_char not in [':', '*', 'F', 'R', 'G']:
                continue
            
            # Parse note fields: <type> <start> <length> <pitch> <text>
            # Text may contain spaces and LEADING spaces are significant (Req 1.5)
            # Parse first 4 tokens manually to preserve leading spaces in text
            parts = line.split(None, 4)
            if len(parts) < 4:
                logger.debug(f"{filename}: Malformed note line (missing fields): {line}")
                continue
            
            try:
                type_char = parts[0]
                start_beat = int(parts[1])
                length_beats = int(parts[2])
                pitch = int(parts[3])
                
                # Extract text: find where pitch token ends, take rest of line
                # Find positions of first 4 tokens
                pos = 0
                for i in range(4):
                    # Skip whitespace
                    while pos < len(line) and line[pos] in ' \t':
                        pos += 1
                    # Skip token
                    while pos < len(line) and line[pos] not in ' \t':
                        pos += 1
                
                # Now pos is after 4th token, rest is text (with leading spaces)
                text = line[pos+1:] if pos < len(line) else ""
                
                note = UltraStarParser._create_note(
                    type_char,
                    start_beat,
                    length_beats,
                    pitch,
                    text,
                    beat_ms,
                    gap_ms,
                    golden_weight
                )
                current_phrase_notes.append(note)
                
            except (ValueError, IndexError) as e:
                logger.warning(f"{filename}: Failed to parse note line: {line} ({e})")
                continue
        
        # Add final phrase
        if current_phrase_notes:
            phrase = UltraStarParser._create_phrase(current_phrase_notes)
            phrases.append(phrase)
        
        return phrases
    
    @staticmethod
    def _create_note(
        type_char: str,
        start_beat: int,
        length_beats: int,
        pitch: int,
        text: str,
        beat_ms: float,
        gap_ms: float,
        golden_weight: float
    ) -> Note:
        """
        Create Note object with computed fields.
        
        Args:
            type_char: Note type character from file
            start_beat, length_beats, pitch, text: Raw note fields
            beat_ms: Milliseconds per beat
            gap_ms: GAP offset
            golden_weight: Multiplier for golden notes
            
        Returns:
            Note object with all computed fields
        """
        # Map type character to enum (Req 1.7-1.11)
        type_map = {
            ':': NoteType.NORMAL,
            '*': NoteType.GOLDEN,
            'F': NoteType.FREESTYLE,
            'R': NoteType.RAP,
            'G': NoteType.GOLDEN_RAP,
        }
        note_type = type_map[type_char]
        
        # Compute timing (Req 1.4)
        start_ms = gap_ms + start_beat * beat_ms
        end_ms = gap_ms + (start_beat + length_beats) * beat_ms
        duration_ms = end_ms - start_ms
        
        # Compute MIDI (Req 1.6)
        midi = pitch + 60
        
        # Compute flags (Req 1.7-1.11)
        is_scored = note_type != NoteType.FREESTYLE
        is_pitched = note_type in (NoteType.NORMAL, NoteType.GOLDEN)
        
        # Compute weight (Req 1.8, 1.11)
        base_weight = duration_ms
        if note_type in (NoteType.GOLDEN, NoteType.GOLDEN_RAP):
            weight = base_weight * golden_weight
        else:
            weight = base_weight
        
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
    
    @staticmethod
    def _create_phrase(notes: list[Note]) -> Phrase:
        """Create Phrase from notes list."""
        start_ms = min(n.start_ms for n in notes)
        end_ms = max(n.end_ms for n in notes)
        return Phrase(notes=notes, start_ms=start_ms, end_ms=end_ms)
    
    @staticmethod
    def _compute_hash(title: str, artist: str, phrases: list[Phrase]) -> str:
        """
        Compute content hash for deduplication.
        
        Hash includes title, artist, and all note timings/pitches.
        """
        h = hashlib.sha256()
        h.update(title.encode('utf-8'))
        h.update(artist.encode('utf-8'))
        
        for phrase in phrases:
            for note in phrase.notes:
                h.update(f"{note.start_beat}:{note.length_beats}:{note.pitch}".encode('utf-8'))
        
        return h.hexdigest()[:16]