"""Chart data models for UltraStar format.

This module defines immutable data structures representing parsed karaoke charts.
All timing conversions and note classifications are computed during parsing.
"""

from dataclasses import dataclass
from enum import Enum


class NoteType(Enum):
    """Note type enumeration matching UltraStar format."""
    NORMAL = ":"       # Pitched, scored
    GOLDEN = "*"       # Pitched, scored, 2× weight
    RAP = "R"          # Rhythm-only, scored
    GOLDEN_RAP = "G"   # Rhythm-only, scored, 2× weight
    FREESTYLE = "F"    # Not scored


@dataclass(frozen=True)
class Note:
    """
    Immutable note representation.
    
    All computed fields (start_ms, end_ms, midi, is_scored, is_pitched, weight)
    are set during parsing and remain constant thereafter.
    """
    type: NoteType
    start_beat: int         # Raw beat value from file
    length_beats: int       # Raw beat length from file
    pitch: int              # Semitones relative to C4 (as in file)
    text: str               # Syllable text with preserved spacing
    
    # Computed fields (set during parsing)
    start_ms: float
    end_ms: float
    midi: int               # pitch + 60
    
    # Scoring flags
    is_scored: bool         # False only for FREESTYLE
    is_pitched: bool        # False for RAP/GOLDEN_RAP/FREESTYLE
    weight: float           # duration_ms × type_weight


@dataclass
class Phrase:
    """
    A sequence of notes terminated by line break.
    
    Represents a logical grouping of notes separated by `-` markers in the chart.
    """
    notes: list[Note]
    start_ms: float
    end_ms: float
    
    @property
    def text(self) -> str:
        """Full lyric line of this phrase.

        Syllables are concatenated, not joined with spaces: UltraStar stores the
        gap between two words as a LEADING space on the following syllable
        (Req 1.5), so joining with " " would double every gap.
        """
        return "".join(note.text for note in self.notes)


@dataclass
class Chart:
    """
    Complete song chart with metadata and note content.
    
    All timing computations are performed during parsing using the beat_to_ms method.
    The hash field is used for deduplication in the performance database.
    """
    # Metadata
    title: str
    artist: str
    bpm: float              # Raw #BPM value from file (the format's ×4 is applied in beat_ms)
    gap_ms: float
    audio_file: str
    
    # Optional metadata
    video_file: str | None = None
    cover_file: str | None = None
    background_file: str | None = None
    language: str | None = None
    edition: str | None = None
    genre: str | None = None
    year: int | None = None
    creator: str | None = None
    
    # Timing
    start_ms: float | None = None    # Playback start (from #START header)
    end_ms: float | None = None      # Playback end (from #END header)
    
    # Content
    phrases: list[Phrase] = None
    
    # Computed
    beat_ms: float = None           # 60000 / (bpm × 4)
    hash: str = None                # Content hash for deduplication
    
    def __post_init__(self):
        """Initialize default values for mutable fields."""
        if self.phrases is None:
            object.__setattr__(self, 'phrases', [])
        if self.beat_ms is None:
            object.__setattr__(self, 'beat_ms', 60000.0 / (self.bpm * 4))
    
    def beat_to_ms(self, beat: int) -> float:
        """
        Convert beat to milliseconds.
        
        Formula: time_ms = GAP + beat × beat_ms, where beat_ms = 60000 / (BPM × 4)
        
        Args:
            beat: Beat value from chart file
            
        Returns:
            Absolute time in milliseconds from song start
        """
        return self.gap_ms + beat * self.beat_ms