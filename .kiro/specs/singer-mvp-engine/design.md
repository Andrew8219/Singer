# Singer MVP Engine Design Document

## Overview

Singer is a desktop application for real-time vocal performance evaluation. It loads songs in UltraStar format, captures live microphone input, tracks pitch in real-time, and provides detailed multi-dimensional scoring (pitch accuracy, rhythm, duration, stability). All processing occurs locally without network dependencies.

### Design Goals

1. **Real-time Performance**: End-to-end latency (microphone → screen) < 60 ms (p50), < 90 ms (p99)
2. **Accuracy**: Multi-dimensional scoring with ground-truth validation on synthetic data
3. **Determinism**: Identical input produces identical scores for regression testing
4. **Extensibility**: Pluggable pitch backends, configurable scoring parameters
5. **Data Collection**: Comprehensive logging for future algorithm improvement

### Key Constraints

- No global Dynamic Time Warping (timing errors must be measured, not forgiven)
- No processing in audio callback (copy-only to prevent xruns)
- No smoothing of scoring signal (only UI display)
- All thresholds in configuration files (no magic numbers)
- Deterministic scoring pipeline (reproducible results)

## Architecture

### System Architecture Diagram

```mermaid
graph TB
    subgraph "UI Layer (PySide6)"
        MW[Main Window]
        PR[Piano Roll Widget]
        RS[Results Screen]
        CAL[Calibration Dialog]
    end
    
    subgraph "Audio Layer"
        INPUT[Audio Input<br/>sounddevice]
        RB[Ring Buffer]
        WORKER[Worker Thread]
        PLAYER[Audio Player]
    end
    
    subgraph "Processing Layer"
        PITCH[Pitch Engine]
        GATE[Voicing Gate]
        OCT[Octave Correction]
    end
    
    subgraph "Analysis Layer"
        ALIGN[Note Alignment]
        TRANS[Octave Normalization]
        VIB[Vibrato Detector]
        SCORE[Scoring Engine]
    end
    
    subgraph "Data Layer"
        CHART[Chart Parser]
        CONFIG[Config Store]
        DB[(SQLite)]
        TRACES[(NPZ Traces)]
    end
    
    MW --> PR
    MW --> RS
    MW --> CAL
    MW --> PLAYER
    MW --> INPUT
    
    INPUT -->|audio callback| RB
    RB -->|lock-free read| WORKER
    WORKER -->|16kHz blocks| PITCH
    
    PITCH --> GATE
    GATE --> OCT
    OCT --> ALIGN
    
    CHART -->|Note timing| ALIGN
    ALIGN --> TRANS
    TRANS --> VIB
    VIB --> SCORE
    
    SCORE --> DB
    SCORE --> TRACES
    OCT -.->|display only| PR
    
    CONFIG -.-> PITCH
    CONFIG -.-> GATE
    CONFIG -.-> SCORE
    
    PLAYER -->|song_time| WORKER
    PLAYER -->|sync| PR
```

### Module Structure

```
singer/
├── chart/              # UltraStar parsing and data models
│   ├── ultrastar.py    # Parser implementation
│   ├── model.py        # Chart, Note, Phrase dataclasses
│   ├── printer.py      # Serialization (round-trip testing)
│   └── errors.py       # Custom exceptions
│
├── audio/              # Audio I/O and synchronization
│   ├── input.py        # InputStream, callback management
│   ├── ringbuffer.py   # Lock-free ring buffer
│   ├── player.py       # Backing track playback + song_time
│   └── calibration.py  # Loopback latency measurement
│
├── pitch/              # Pitch detection backends
│   ├── base.py         # PitchBackend protocol, PitchFrame
│   ├── backend_aubio.py      # Real-time YIN/YINFFT
│   ├── backend_pyin.py       # Offline librosa pYIN
│   ├── backend_swiftf0.py    # ONNX SwiftF0
│   ├── backend_rmvpe.py      # ONNX RMVPE
│   ├── postprocess.py        # Voicing gate, octave correction
│   └── benchmark.py          # RPA/RCA/VDE/latency metrics
│
├── scoring/            # Performance analysis and scoring
│   ├── align.py        # Note-level alignment, occupancy
│   ├── transpose.py    # Phrase-level octave normalization
│   ├── vibrato.py      # Vibrato detection and extraction
│   ├── note_score.py   # Per-note scoring logic
│   └── aggregate.py    # Note→phrase→song aggregation
│
├── storage/            # Persistence
│   ├── db.py           # SQLite schema and operations
│   └── traces.py       # NPZ trace file I/O
│
├── ui/                 # User interface
│   ├── main_window.py  # Application window
│   ├── pianoroll.py    # Real-time visualization
│   ├── results.py      # Post-performance results
│   └── smoothing.py    # Display-only filtering
│
├── config/             # Configuration management
│   └── store.py        # YAML loading and validation
│
└── app.py              # Application entry point
```

## Components and Interfaces

### Chart Module

#### Chart Data Model

```python
from dataclasses import dataclass
from enum import Enum

class NoteType(Enum):
    NORMAL = ":"       # Pitched, scored
    GOLDEN = "*"       # Pitched, scored, 2× weight
    RAP = "R"          # Rhythm-only, scored
    GOLDEN_RAP = "G"   # Rhythm-only, scored, 2× weight
    FREESTYLE = "F"    # Not scored

@dataclass(frozen=True)
class Note:
    """Immutable note representation."""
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
    """A sequence of notes terminated by line break."""
    notes: list[Note]
    start_ms: float
    end_ms: float
    
    @property
    def text(self) -> str:
        return " ".join(note.text for note in self.notes)

@dataclass
class Chart:
    """Complete song chart."""
    # Metadata
    title: str
    artist: str
    bpm: float              # Raw #BPM value from file (the format's implicit ×4 is applied in beat_ms)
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
    start_ms: float | None = None    # Playback start
    end_ms: float | None = None      # Playback end
    
    # Content
    phrases: list[Phrase]
    
    # Computed
    beat_ms: float           # 60000 / (bpm × 4) — bpm is the raw #BPM value
    hash: str                # Content hash for deduplication
    
    def beat_to_ms(self, beat: int) -> float:
        """Convert beat to milliseconds."""
        return self.gap_ms + beat * self.beat_ms
```

#### UltraStar Parser Interface

```python
class RelativeModeUnsupported(Exception):
    """Raised when #RELATIVE:YES is encountered."""
    pass

class EncodingError(Exception):
    """Raised when file cannot be decoded."""
    def __init__(self, tried_encodings: list[str]):
        self.tried_encodings = tried_encodings

class UltraStarParser:
    """Parse UltraStar .txt files into Chart objects."""
    
    @staticmethod
    def parse(path: Path) -> Chart:
        """
        Parse UltraStar file.
        
        Encoding detection order:
        1. #ENCODING header value
        2. UTF-8
        3. CP1252
        4. CP1251
        
        Raises:
            RelativeModeUnsupported: If #RELATIVE:YES
            EncodingError: If all encoding attempts fail
            ValueError: If required headers missing or malformed
        """
        ...
    
    @staticmethod
    def _parse_bpm(value: str) -> float:
        """Parse BPM, normalizing comma to period."""
        return float(value.replace(',', '.'))
    
    @staticmethod
    def _parse_note_line(line: str, beat_ms: float, gap_ms: float, 
                         golden_weight: float) -> Note:
        """
        Parse note line.
        
        Format: <type> <start> <length> <pitch> <text>
        Text may contain spaces; do NOT split entire line.
        """
        ...
```

#### Pretty Printer Interface

```python
class UltraStarPrinter:
    """Format Chart objects back to UltraStar .txt format."""
    
    @staticmethod
    def format(chart: Chart) -> str:
        """
        Serialize Chart to UltraStar format.
        
        Round-trip property: parse(format(chart)) == chart
        """
        ...
```

### Audio Module

#### Ring Buffer Interface

```python
import numpy as np
from threading import Lock

class RingBuffer:
    """Lock-free ring buffer for audio transfer."""
    
    def __init__(self, capacity_samples: int, dtype=np.float32):
        """
        Pre-allocate buffer.
        
        Args:
            capacity_samples: Buffer size (≥ 2 seconds of audio)
            dtype: Sample data type
        """
        self._buffer = np.zeros(capacity_samples, dtype=dtype)
        self._write_pos = 0
        self._read_pos = 0
        self._capacity = capacity_samples
    
    def write(self, samples: np.ndarray) -> None:
        """
        Write samples (called from audio callback).
        
        Must be:
        - Lock-free
        - Memory-allocation-free
        - No logging or I/O
        """
        ...
    
    def read(self, n_samples: int) -> np.ndarray | None:
        """
        Read samples (called from worker thread).
        
        Returns:
            Samples if available, None if insufficient data
        """
        ...
    
    @property
    def available(self) -> int:
        """Number of samples available to read."""
        ...
```

#### Audio Input Interface

```python
import sounddevice as sd
from dataclasses import dataclass

@dataclass
class AudioConfig:
    """Audio stream configuration."""
    device: int | str | None
    sample_rate: int        # Native device rate (e.g., 48000  # example sample rate)
    blocksize: int          # 256 or 512
    channels: int = 1
    dtype: str = 'float32'
    latency: str = 'low'

class InputStream:
    """Microphone input with ring buffer."""
    
    def __init__(self, config: AudioConfig, 
                 ring_buffer: RingBuffer,
                 on_xrun: Callable[[str], None]):
        self.config = config
        self.ring_buffer = ring_buffer
        self.on_xrun = on_xrun
        self._stream: sd.InputStream | None = None
        self._sample_count = 0
    
    def start(self) -> None:
        """Start audio capture."""
        self._stream = sd.InputStream(
            device=self.config.device,
            samplerate=self.config.sample_rate,
            blocksize=self.config.blocksize,
            channels=self.config.channels,
            dtype=self.config.dtype,
            latency=self.config.latency,
            callback=self._callback
        )
        self._stream.start()
    
    def _callback(self, indata: np.ndarray, frames: int, 
                  time_info, status) -> None:
        """
        Audio callback - MUST BE MINIMAL.
        
        Allowed operations:
        - Copy to ring buffer
        - Increment counter
        
        Forbidden:
        - Memory allocation
        - Logging/printing
        - Locks (except lock-free ring buffer)
        - Pitch detection
        - Qt operations
        """
        if status:
            self.on_xrun(str(status))
        
        self.ring_buffer.write(indata[:, 0])  # Mono
        self._sample_count += frames
    
    def stop(self) -> None:
        """Stop audio capture."""
        if self._stream:
            self._stream.stop()
            self._stream.close()
    
    @property
    def sample_count(self) -> int:
        """Total samples captured."""
        return self._sample_count
```

#### Audio Player Interface

```python
class AudioPlayer:
    """Backing track playback with unified timing."""
    
    def __init__(self, audio_path: Path, config: AudioConfig):
        self.audio_path = audio_path
        self.config = config
        self._stream: sd.OutputStream | None = None
        self._audio_data: np.ndarray | None = None
        self._playback_pos = 0
        self._start_time: float | None = None
    
    def load(self) -> None:
        """Load audio file."""
        import soundfile as sf
        self._audio_data, sr = sf.read(self.audio_path)
        if sr != self.config.sample_rate:
            # Resample if needed
            ...
    
    def play(self, start_ms: float = 0.0) -> None:
        """Start playback from position."""
        self._playback_pos = int(start_ms * self.config.sample_rate / 1000)
        self._start_time = time.perf_counter()
        # Start OutputStream with callback
        ...
    
    def pause(self) -> None:
        """Pause playback."""
        ...
    
    def stop(self) -> None:
        """Stop playback."""
        ...
    
    @property
    def position_ms(self) -> float:
        """
        Current song position in milliseconds.
        
        This is the MASTER CLOCK for all synchronization.
        """
        if self._start_time is None:
            return 0.0
        elapsed_s = time.perf_counter() - self._start_time
        return elapsed_s * 1000.0  # math constant: seconds to milliseconds
```

#### Calibration Interface

```python
@dataclass
class CalibrationResult:
    """Latency measurement result."""
    input_latency_ms: float
    measurements: list[float]  # Individual click delays
    p50_ms: float
    p99_ms: float
    std_ms: float

class LatencyCalibrator:
    """Measure input latency via loopback."""
    
    def __init__(self, input_stream: InputStream, 
                 player: AudioPlayer):
        self.input_stream = input_stream
        self.player = player
    
    def measure(self, n_clicks: int = 20) -> CalibrationResult:
        """
        Measure input latency.
        
        Process:
        1. Generate click sequence (1000 Hz tone, 20 ms duration)
        2. Play clicks with known timestamps
        3. Record microphone input
        4. Detect clicks via cross-correlation
        5. Compute delays = detected_time - sent_time
        6. Return median as input_latency_ms
        
        Returns:
            CalibrationResult with statistics
        """
        ...
    
    def _generate_click(self, duration_ms: float, 
                        sample_rate: int) -> np.ndarray:
        """Generate calibration click."""
        ...
    
    def _detect_clicks(self, audio: np.ndarray, 
                       click_template: np.ndarray,
                       expected_times_ms: list[float]) -> list[float]:
        """Detect clicks via cross-correlation."""
        from scipy import signal
        correlation = signal.correlate(audio, click_template, mode='valid')
        # Find peaks near expected times
        ...
```

#### Leakage Detector Interface

```python
class LeakageDetector:
    """Detect backing track bleeding into microphone."""
    
    def __init__(self, input_stream: InputStream, 
                 player: AudioPlayer,
                 threshold_db: float):
        self.input_stream = input_stream
        self.player = player
        self.threshold_db = threshold_db
    
    def test(self) -> tuple[bool, float]:
        """
        Test for audio leakage.
        
        Process:
        1. Play 1-second test tone (440 Hz, -20 dB)
        2. Measure RMS on microphone during playback
        3. Compare to threshold
        
        Returns:
            (leakage_detected, measured_rms_db)
        """
        ...
```

### Pitch Module

#### Pitch Backend Protocol

```python
from typing import Protocol
from dataclasses import dataclass

@dataclass(frozen=True)
class PitchFrame:
    """Single pitch detection result."""
    song_time_ms: float    # Position on song timeline
    f0_hz: float           # 0.0 if unvoiced
    confidence: float      # 0.0 to 1.0
    rms_db: float          # Signal level
    voiced: bool           # After voicing gate

class PitchBackend(Protocol):
    """Pitch detection backend interface."""
    
    name: str
    sample_rate: int           # Required input sample rate
    hop_ms: float              # Frame advance time
    context_ms: float          # Audio needed per frame
    realtime_capable: bool     # Can process incrementally
    
    def reset(self) -> None:
        """Reset internal state."""
        ...
    
    def process(self, block: np.ndarray, 
                t0_ms: float) -> list[PitchFrame]:
        """
        Process audio block.
        
        Args:
            block: Audio samples (mono, float32, self.sample_rate)
            t0_ms: Song time of first sample
        
        Returns:
            List of PitchFrame (may be empty if buffering)
        """
        ...
```

#### Aubio Backend

```python
import aubio

class AubioPitchBackend:
    """Real-time pitch detection using aubio YIN/YINFFT."""
    
    name = "aubio_yinfft"
    sample_rate = 16000  # math constant: standard DSP rate
    hop_ms = 10.0  # math constant: 10ms hop
    context_ms = 46.0  # math constant: ~2 periods at 80 Hz (minimum for YIN)
    realtime_capable = True
    
    def __init__(self, method: str = 'yinfft', 
                 buffer_size: int = 2048,   # math constant: power of 2 for FFT
                 hop_size: int = 160):      # math constant: 10 ms at 16 kHz
        self.method = method
        self.buffer_size = buffer_size
        self.hop_size = hop_size
        self._pitch = aubio.pitch(method, buffer_size, hop_size, self.sample_rate)
        self._pitch.set_unit("Hz")
        self._pitch.set_silence(-50)  # math constant: aubio internal silence threshold
    
    def reset(self) -> None:
        self._pitch = aubio.pitch(
            self.method, self.buffer_size, 
            self.hop_size, self.sample_rate
        )
        self._pitch.set_unit("Hz")
    
    def process(self, block: np.ndarray, t0_ms: float) -> list[PitchFrame]:
        results = []
        n_hops = len(block) // self.hop_size
        
        for i in range(n_hops):
            start = i * self.hop_size
            end = start + self.buffer_size
            if end > len(block):
                break
            
            frame = block[start:end]
            f0 = self._pitch(frame)[0]
            confidence = self._pitch.get_confidence()
            rms = np.sqrt(np.mean(frame ** 2))
            rms_db = 20 * np.log10(rms + 1e-10)
            
            frame_time_ms = t0_ms + (start / self.sample_rate) * 1000
            
            results.append(PitchFrame(
                song_time_ms=frame_time_ms,
                f0_hz=float(f0),
                confidence=float(confidence),
                rms_db=float(rms_db),
                voiced=(f0 > 0)  # Final voiced decision delegated to VoicingGate
            ))
        
        return results
```

#### ONNX Backend Base

```python
import onnxruntime as ort

class ONNXPitchBackend:
    """Base class for ONNX-based pitch detectors."""
    
    sample_rate = 16000  # math constant: standard DSP rate
    realtime_capable = True
    
    def __init__(self, model_path: Path):
        self.model_path = model_path
        self._session = ort.InferenceSession(
            str(model_path),
            providers=['CPUExecutionProvider']
        )
        self._buffer = []
    
    def _ensure_model(self) -> None:
        """Download model if missing."""
        if not self.model_path.exists():
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            self._download_model()
    
    def _download_model(self) -> None:
        """Override in subclass."""
        raise NotImplementedError
```

#### Postprocessing

```python
@dataclass
class VoicingGateConfig:
    """Voicing gate parameters."""
    min_confidence: float = 0.5  # threshold: 50% confidence
    min_snr_db: float = 15.0  # threshold: 15dB SNR
    attack_skip_ms: float = 30.0  # threshold: 30ms attack skip
    f0_min_hz: float = 65.0  # threshold: lowest male voice (C2)
    f0_max_hz: float = 1200.0
    noise_floor_percentile: float = 10.0  # threshold: 10th percentile
    noise_floor_window_s: float = 3.0     # threshold: 3s analysis window

class VoicingGate:
    """Filter invalid pitch frames."""
    
    def __init__(self, config: VoicingGateConfig):
        self.config = config
        self._rms_history: deque[float] = deque(maxlen=1000)  # math constant: ~3s history at 300Hz
        self._noise_floor_db: float = -60.0  # math constant: initial noise floor estimate
        self._last_onset_ms: float | None = None
    
    def process(self, frames: list[PitchFrame]) -> list[PitchFrame]:
        """
        Apply voicing gate.
        
        A frame is marked voiced=False if:
        - confidence < min_confidence
        - rms_db < noise_floor_db + min_snr_db
        - f0_hz outside [f0_min_hz, f0_max_hz]
        - within attack_skip_ms of onset
        """
        # Update noise floor
        for frame in frames:
            self._rms_history.append(frame.rms_db)
        
        if len(self._rms_history) >= 100:
            self._noise_floor_db = np.percentile(
                self._rms_history, 
                self.config.noise_floor_percentile
            )
        
        # Filter frames
        filtered = []
        for frame in frames:
            voiced = self._is_voiced(frame)
            
            if voiced and self._last_onset_ms is None:
                self._last_onset_ms = frame.song_time_ms
            elif not voiced:
                self._last_onset_ms = None
            
            # Skip attack transient
            if (self._last_onset_ms is not None and 
                frame.song_time_ms - self._last_onset_ms < self.config.attack_skip_ms):
                voiced = False
            
            filtered.append(PitchFrame(
                song_time_ms=frame.song_time_ms,
                f0_hz=frame.f0_hz if voiced else 0.0,
                confidence=frame.confidence,
                rms_db=frame.rms_db,
                voiced=voiced
            ))
        
        return filtered
    
    def _is_voiced(self, frame: PitchFrame) -> bool:
        """Check voicing criteria."""
        if frame.confidence < self.config.min_confidence:
            return False
        if frame.rms_db < self._noise_floor_db + self.config.min_snr_db:
            return False
        if not (self.config.f0_min_hz <= frame.f0_hz <= self.config.f0_max_hz):
            return False
        return True

```python
@dataclass
class OctaveCorrectionConfig:
    """Octave jump correction parameters."""
    max_jump_duration_ms: float = 60.0
    error_min_semitones: float = 11.0
    error_max_semitones: float = 13.0
    max_lookahead_frames: int = 2

class OctaveCorrector:
    """Fix single-frame octave jumps."""
    
    def __init__(self, config: OctaveCorrectionConfig):
        self.config = config
        self.corrections_count = 0
    
    def process(self, frames: list[PitchFrame]) -> list[PitchFrame]:
        """
        Correct octave errors.
        
        A frame is an octave error if:
        - |midi[i] - median(midi[i-2:i+3])| ∈ [11.0, 13.0]
        - deviation duration < max_jump_duration_ms
        
        Correction: adjust by ±12 semitones
        """
        if len(frames) < 5:
            return frames
        
        # Convert to MIDI
        midi = []
        for f in frames:
            if f.voiced and f.f0_hz > 0:
                m = 69 + 12 * np.log2(f.f0_hz / 440.0)
                midi.append(m)
            else:
                midi.append(None)
        
        # Detect and correct
        corrected_frames = []
        for i, frame in enumerate(frames):
            if midi[i] is None:
                corrected_frames.append(frame)
                continue
            
            # Get context
            context = []
            # math constant: 5-frame centered median window
            for j in range(max(0, i-2), min(len(midi), i+3)):
                if midi[j] is not None and j != i:
                    context.append(midi[j])
            
            if len(context) < 2:
                corrected_frames.append(frame)
                continue
            
            median_midi = np.median(context)
            error = abs(midi[i] - median_midi)
            
            # Check octave error
            if self.config.error_min_semitones <= error <= self.config.error_max_semitones:
                # Correct
                correction = 12 if midi[i] < median_midi else -12
                corrected_midi = midi[i] + correction
                corrected_f0 = 440.0 * (2 ** ((corrected_midi - 69) / 12))
                
                corrected_frames.append(PitchFrame(
                    song_time_ms=frame.song_time_ms,
                    f0_hz=corrected_f0,
                    confidence=frame.confidence,
                    rms_db=frame.rms_db,
                    voiced=frame.voiced
                ))
                self.corrections_count += 1
            else:
                corrected_frames.append(frame)
        
        return corrected_frames
```

### Scoring Module

#### Note Alignment

```python
from dataclasses import dataclass, field

@dataclass
class WindowConfig:
    """Shared time window parameters for alignment and transpose."""
    tol_pre_ms: float = 150.0
    tol_post_ms: float = 150.0

@dataclass
class AlignmentConfig:
    """Note alignment parameters."""
    window: WindowConfig = field(default_factory=WindowConfig)
    pitch_tolerance_cents: float = 50.0
    missed_note_coverage: float = 0.3  # threshold: 30% coverage marks note as missed

@dataclass
class NoteAlignment:
    """Alignment result for a single note."""
    note_index: int
    frames: list[PitchFrame]        # All frames in window
    valid_frames: list[PitchFrame]  # Frames with pitch error ≤ tolerance
    coverage: float                  # voiced frames / expected frames
    occupancy: float                 # valid frames in note span / expected frames

class NoteAligner:
    """Align pitch frames to notes without global DTW."""
    
    def __init__(self, config: AlignmentConfig, hop_ms: float):
        self.config = config
        self.hop_ms = hop_ms
    
    def align(self, note: Note, 
              all_frames: list[PitchFrame],
              octave_offset: int) -> NoteAlignment:
        """
        Align frames to note.
        
        Process:
        1. Define window [t0 - tol_pre, t1 + tol_post]
        2. Collect all voiced frames in window
        3. Compute pitch error for each frame
        4. Count valid frames (error ≤ tolerance)
        5. Compute occupancy over note span [t0, t1]
        """
        # Expected F0
        expected_midi = note.midi + octave_offset
        expected_f0_hz = 440.0 * (2 ** ((expected_midi - 69) / 12))
        
        # Time window
        window_start = note.start_ms - self.config.window.tol_pre_ms
        window_end = note.end_ms + self.config.window.tol_post_ms
        
        # Filter frames
        frames_in_window = [
            f for f in all_frames
            if window_start <= f.song_time_ms <= window_end and f.voiced
        ]
        
        # Compute pitch errors
        valid_frames = []
        for frame in frames_in_window:
            error_cents = 1200 * np.log2(frame.f0_hz / expected_f0_hz)
            if abs(error_cents) <= self.config.pitch_tolerance_cents:
                valid_frames.append(frame)
        
        # Expected frame count
        expected_frames = (note.end_ms - note.start_ms) / self.hop_ms
        
        # Coverage (any voiced frames in window)
        coverage = len(frames_in_window) / max(1, expected_frames)
        
        # Occupancy (valid frames in note span)
        frames_in_note_span = [
            f for f in valid_frames
            if note.start_ms <= f.song_time_ms <= note.end_ms
        ]
        occupancy = len(frames_in_note_span) / max(1, expected_frames)
        
        return NoteAlignment(
            note_index=0,  # Set by caller
            frames=frames_in_window,
            valid_frames=frames_in_note_span,
            coverage=min(1.0, coverage),
            occupancy=min(1.0, occupancy)
        )
```

#### Octave Normalization

```python
@dataclass
class TransposeConfig:
    """Octave normalization parameters."""
    candidates: list[int] = None  # [-24, -12, 0, 12, 24]
    hysteresis_semitones: float = 0.35  # threshold: 0.35 semitone hysteresis
    window: WindowConfig = field(default_factory=WindowConfig)

class OctaveNormalizer:
    """Phrase-level octave offset detection."""
    
    def __init__(self, config: TransposeConfig):
        self.config = config
        if self.config.candidates is None:
            self.config.candidates = [-24, -12, 0, 12, 24]
        self._last_offset = 0
    
    def compute_offset(self, phrase: Phrase, 
                       frames: list[PitchFrame]) -> int:
        """
        Compute best octave offset for phrase.
        
        Process:
        1. For each candidate k ∈ {-24, -12, 0, +12, +24}:
           - Compute median pitch error after applying k
        2. Select k_best = argmin(cost)
        3. Apply hysteresis: keep previous k unless 
           cost[k_new] < cost[k_prev] - hysteresis
        
        Note: cost is expressed in semitones.
        
        Returns:
            Best octave offset (multiple of 12)
        """
        costs = {}
        
        for k in self.config.candidates:
            errors = []
            for note in phrase.notes:
                if not note.is_pitched:
                    continue
                
                expected_midi = note.midi + k
                expected_f0 = 440.0 * (2 ** ((expected_midi - 69) / 12))
                
                # Find frames for this note
                note_frames = [
                    f for f in frames
                    if (note.start_ms - self.config.window.tol_pre_ms
                        <= f.song_time_ms
                        <= note.end_ms + self.config.window.tol_post_ms)
                    and f.voiced
                ]
                
                for frame in note_frames:
                    error = abs(1200 * np.log2(frame.f0_hz / expected_f0))
                    errors.append(error)
            
            if errors:
                costs[k] = np.median(errors) / 100.0   # cents -> semitones
            else:
                costs[k] = float('inf')
        
        # Select best
        k_best = min(costs, key=costs.get)
        
        # Apply hysteresis
        if costs[k_best] >= costs[self._last_offset] - self.config.hysteresis_semitones:
            k_best = self._last_offset
        
        self._last_offset = k_best
        return k_best
```

### Scoring Pipeline Order

The scoring system operates in two distinct passes that MUST NOT be merged:

**Pass 1 — Octave Estimation (per phrase):**
- **Input:** Raw post-gated PitchFrame list, chart phrases
- **Output:** k_phrase for each phrase
- **Note:** Operates on RAW voiced frames, NOT on alignment output. No pitch tolerance is applied at this stage.

**Pass 2 — Alignment and Scoring (per note):**
- **Input:** Raw post-gated PitchFrame list, note, k_phrase of its phrase
- **Output:** NoteAlignment (coverage, occupancy) and NoteScore

**Critical Constraints:**
- The two passes MUST NOT be merged
- Alignment depends on k_phrase; k_phrase must never depend on alignment output
- Any implementation where `align()` is called with the default `octave_offset=0` during scoring is incorrect
- The `octave_offset` parameter in `NoteAligner.align()` is mandatory (no default value)

#### Vibrato Detection

```python
@dataclass
class VibratoConfig:
    """Vibrato detection parameters."""
    min_note_ms: float = 300.0          # threshold: 300 ms minimum for vibrato detection
    detrend_window_ms: float = 150.0    # threshold: 150 ms rolling-median detrend window
    rate_min_hz: float = 4.0            # threshold: 4 Hz minimum vibrato rate
    rate_max_hz: float = 8.0            # threshold: 8 Hz maximum vibrato rate
    extent_min_cents: float = 20.0      # threshold: 20 cents minimum vibrato extent
    extent_max_cents: float = 150.0     # threshold: 150 cents maximum vibrato extent
    min_periods: int = 2
    prominence_threshold: float = 0.6  # threshold: 60% prominence

@dataclass
class VibratoResult:
    """Vibrato detection result."""
    detected: bool
    rate_hz: float | None
    extent_cents: float | None
    component: np.ndarray | None  # Extracted vibrato signal

class VibratoDetector:
    """Detect and extract vibrato from F0 trace."""
    
    def __init__(self, config: VibratoConfig, hop_ms: float):
        self.config = config
        self.hop_ms = hop_ms
    
    def detect(self, frames: list[PitchFrame], 
               expected_f0_hz: float) -> VibratoResult:
        """
        Detect vibrato.
        
        Process:
        1. Convert F0 to cents relative to expected pitch
        2. Detrend: subtract rolling median (150 ms window)
        3. Compute power spectrum of residual
        4. Find peak in [4.0, 8.0] Hz range
        5. Check prominence ≥ 0.6 × total energy
        6. Check extent (peak-to-peak) ∈ [20, 150] cents
        7. Check ≥ 2 complete periods
        
        Returns:
            VibratoResult with detection flag and parameters
        """
        if len(frames) < 20:  # math constant: minimum samples for FFT
            return VibratoResult(False, None, None, None)
        
        # Convert to cents
        cents = []
        for f in frames:
            if f.voiced and f.f0_hz > 0:
                c = 1200 * np.log2(f.f0_hz / expected_f0_hz)
                cents.append(c)
            else:
                cents.append(np.nan)
        
        cents = np.array(cents)
        
        # Detrend
        window_samples = int(self.config.detrend_window_ms / self.hop_ms)
        detrended = cents - self._rolling_median(cents, window_samples)
        detrended = detrended[~np.isnan(detrended)]
        
        if len(detrended) < 20:  # math constant: minimum samples for FFT
            return VibratoResult(False, None, None, None)
        
        # FFT
        from scipy import signal
        window = signal.windows.hann(len(detrended))
        spectrum = np.abs(np.fft.rfft(detrended * window))
        # math constant: 1000.0 converts milliseconds to seconds
        freqs = np.fft.rfftfreq(len(detrended), d=self.hop_ms / 1000.0)
        
        # Find peak in vibrato range
        mask = (freqs >= self.config.rate_min_hz) & (freqs <= self.config.rate_max_hz)
        if not np.any(mask):
            return VibratoResult(False, None, None, None)
        
        peak_idx = np.argmax(spectrum[mask])
        peak_freq = freqs[mask][peak_idx]
        peak_power = spectrum[mask][peak_idx]
        total_power = np.sum(spectrum)
        
        prominence = peak_power / (total_power + 1e-10)
        
        # Check prominence
        if prominence < self.config.prominence_threshold:
            return VibratoResult(False, None, None, None)
        
        # Check extent
        extent = np.ptp(detrended)  # peak-to-peak
        if not (self.config.extent_min_cents <= extent <= self.config.extent_max_cents):
            return VibratoResult(False, None, None, None)
        
        # Check periods
        duration_s = len(detrended) * self.hop_ms / 1000.0  # math constant: milliseconds to seconds
        n_periods = duration_s * peak_freq
        if n_periods < self.config.min_periods:
            return VibratoResult(False, None, None, None)
        
        return VibratoResult(
            detected=True,
            rate_hz=float(peak_freq),
            extent_cents=float(extent),
            component=detrended  # For subtraction
        )
    
    def _rolling_median(self, data: np.ndarray, window: int) -> np.ndarray:
        """Compute rolling median."""
        from scipy.ndimage import median_filter
        return median_filter(data, size=window, mode='nearest')
```

#### Note Scoring

```python
@dataclass
class ScoringConfig:
    """Scoring parameters."""
    pitch_c50_cents: float = 40.0        # threshold: 40 cents pitch half-score point
    rhythm_gamma: float = 1.0            # threshold: occupancy exponent
    duration_tolerance: float = 0.15     # threshold: 15% duration dead zone
    duration_d50: float = 0.5            # threshold: duration half-score point
    stability_s50_cents: float = 35.0    # threshold: 35 cents stability half-score point
    stability_min_note_ms: float = 250.0 # threshold: 250 ms minimum for stability scoring
    golden_weight: float = 2.0           # threshold: golden note weight multiplier
    
    # Dimension weights
    weight_pitch: float = 0.40      # weight: pitch dimension
    weight_rhythm: float = 0.25     # weight: rhythm dimension
    weight_duration: float = 0.15   # weight: duration dimension
    weight_stability: float = 0.20  # weight: stability dimension

@dataclass
class NoteScore:
    """Complete scoring result for a note."""
    note_index: int
    
    # Dimension scores
    pitch_score: float | None       # None for rap
    rhythm_score: float
    duration_score: float
    stability_score: float | None   # None for short notes
    
    # Metrics
    coverage: float
    occupancy: float
    median_error_cents: float | None
    signed_error_cents: float | None
    onset_error_ms: float | None
    octave_offset: int
    
    # Vibrato
    vibrato: bool
    vibrato_rate_hz: float | None
    vibrato_extent_cents: float | None
    
    # Diagnostics
    valid_frame_count: int
    note_score: float  # Weighted combination
    weight: float

class NoteScorer:
    """Compute per-note scores."""
    
    def __init__(self, config: ScoringConfig, hop_ms: float):
        self.config = config
        self.hop_ms = hop_ms
    
    def score_note(self, note: Note, 
                   alignment: NoteAlignment,
                   octave_offset: int,
                   vibrato: VibratoResult) -> NoteScore:
        """
        Score a single note.
        
        Dimensions:
        - Pitch: median error → score via c50 curve
        - Rhythm: occupancy → score via gamma exponent
        - Duration: actual vs expected with dead zone
        - Stability: std of detrended/de-vibrato residual
        """
        # Pitch score
        if note.is_pitched and len(alignment.valid_frames) > 0:
            expected_midi = note.midi + octave_offset
            expected_f0 = 440.0 * (2 ** ((expected_midi - 69) / 12))
            
            errors_cents = []
            for frame in alignment.valid_frames:
                err = 1200 * np.log2(frame.f0_hz / expected_f0)
                errors_cents.append(err)
            
            median_error = np.median(np.abs(errors_cents))
            signed_error = np.median(errors_cents)
            
            pitch_score = 100.0 / (1.0 + (median_error / self.config.pitch_c50_cents) ** 2)
        else:
            pitch_score = None
            median_error = None
            signed_error = None
        
        # Rhythm score
        rhythm_score = 100.0 * (alignment.occupancy ** self.config.rhythm_gamma)
        
        # Duration score
        if len(alignment.valid_frames) > 1:
            actual_duration_ms = (
                alignment.valid_frames[-1].song_time_ms - 
                alignment.valid_frames[0].song_time_ms
            )
        else:
            actual_duration_ms = 0.0
        
        expected_duration_ms = note.end_ms - note.start_ms
        duration_ratio = actual_duration_ms / max(1.0, expected_duration_ms)
        
        # Dead zone
        if abs(duration_ratio - 1.0) < self.config.duration_tolerance:
            duration_error = 0.0
        else:
            duration_error = abs(duration_ratio - 1.0) - self.config.duration_tolerance
        
        duration_score = 100.0 / (
            1.0 + (duration_error / self.config.duration_d50) ** 2
        )
        
        # Stability score
        stability_score = None
        if (note.end_ms - note.start_ms) >= self.config.stability_min_note_ms and len(alignment.valid_frames) >= 2:
            if vibrato.detected and vibrato.component is not None:
                # Remove vibrato component
                residual_cents = self._compute_residual_without_vibrato(
                    alignment.valid_frames, note, octave_offset, vibrato
                )
            else:
                # Just detrend
                residual_cents = self._compute_residual(
                    alignment.valid_frames, note, octave_offset
                )
            
            if len(residual_cents) > 5:
                instability = np.std(residual_cents)
                stability_score = 100.0 / (
                    1.0 + (instability / self.config.stability_s50_cents) ** 2
                )
        
        # Combined score
        dimensions = []
        weights = []
        
        if pitch_score is not None:
            dimensions.append(pitch_score)
            weights.append(self.config.weight_pitch)
        
        dimensions.append(rhythm_score)
        weights.append(self.config.weight_rhythm)
        
        dimensions.append(duration_score)
        weights.append(self.config.weight_duration)
        
        if stability_score is not None:
            dimensions.append(stability_score)
            weights.append(self.config.weight_stability)
        
        # Renormalize weights
        weight_sum = sum(weights)
        note_score = sum(d * w for d, w in zip(dimensions, weights)) / weight_sum
        
        return NoteScore(
            note_index=0,  # Set by caller
            pitch_score=pitch_score,
            rhythm_score=rhythm_score,
            duration_score=duration_score,
            stability_score=stability_score,
            coverage=alignment.coverage,
            occupancy=alignment.occupancy,
            median_error_cents=median_error,
            signed_error_cents=signed_error,
            onset_error_ms=None,  # deferred to post-MVP; see Deferred Features
            octave_offset=octave_offset,
            vibrato=vibrato.detected,
            vibrato_rate_hz=vibrato.rate_hz,
            vibrato_extent_cents=vibrato.extent_cents,
            valid_frame_count=len(alignment.valid_frames),
            note_score=note_score,
            weight=note.weight
        )
    
    def _compute_residual(self, frames: list[PitchFrame], 
                          note: Note, octave_offset: int) -> np.ndarray:
        """Compute detrended pitch residual."""
        expected_midi = note.midi + octave_offset
        expected_f0 = 440.0 * (2 ** ((expected_midi - 69) / 12))
        
        cents = []
        for f in frames:
            if f.voiced and f.f0_hz > 0:
                c = 1200 * np.log2(f.f0_hz / expected_f0)
                cents.append(c)
        
        if len(cents) < 2:
            return np.array([])
        
        cents = np.array(cents)
        
        # Remove trend (rolling median)
        window = int(self.config.detrend_window_ms / self.hop_ms)
        from scipy.ndimage import median_filter
        trend = median_filter(cents, size=min(window, len(cents)), mode='nearest')
        
        return cents - trend
    
    def _compute_residual_without_vibrato(
        self, frames: list[PitchFrame], note: Note, 
        octave_offset: int, vibrato: VibratoResult
    ) -> np.ndarray:
        """Compute residual with vibrato removed."""
        residual = self._compute_residual(frames, note, octave_offset)
        
        if vibrato.component is not None and len(vibrato.component) == len(residual):
            return residual - vibrato.component
        
        return residual
```

#### Aggregation

```python
@dataclass
class PhraseScore:
    """Aggregated phrase score."""
    phrase_index: int
    note_scores: list[NoteScore]
    octave_offset: int
    
    pitch: float
    rhythm: float
    duration: float
    stability: float
    total: float

@dataclass
class PerformanceScore:
    """Complete performance score."""
    take_id: int | None
    
    # Aggregates
    pitch: float
    rhythm: float
    duration: float
    stability: float
    total: float
    
    # Details
    phrase_scores: list[PhraseScore]
    note_scores: list[NoteScore]

class ScoreAggregator:
    """Aggregate note → phrase → song scores."""
    
    def aggregate_phrase(self, note_scores: list[NoteScore]) -> PhraseScore:
        """Aggregate notes to phrase with weight renormalization."""
        # Weighted average per dimension
        pitch_scores = [(ns.pitch_score, ns.weight) 
                       for ns in note_scores if ns.pitch_score is not None]
        rhythm_scores = [(ns.rhythm_score, ns.weight) for ns in note_scores]
        duration_scores = [(ns.duration_score, ns.weight) for ns in note_scores]
        stability_scores = [(ns.stability_score, ns.weight) 
                           for ns in note_scores if ns.stability_score is not None]
        
        phrase_pitch = self._weighted_mean(pitch_scores) if pitch_scores else 0.0
        phrase_rhythm = self._weighted_mean(rhythm_scores)
        phrase_duration = self._weighted_mean(duration_scores)
        phrase_stability = self._weighted_mean(stability_scores) if stability_scores else 0.0
        
        # Combined (with renormalization if dimensions missing)
        config = note_scores[0].config if hasattr(note_scores[0], 'config') else None
        # Use global weights
        ...
        
        return PhraseScore(...)
    
    def aggregate_performance(self, phrase_scores: list[PhraseScore],
                             note_scores: list[NoteScore],
                             config: ScoringConfig) -> PerformanceScore:
        """Aggregate phrases to performance."""
        # Weighted by total note weights in each phrase
        ...
    
    def _weighted_mean(self, values: list[tuple[float, float]]) -> float:
        """Compute weighted mean."""
        if not values:
            return 0.0
        total_weight = sum(w for _, w in values)
        if total_weight == 0:
            return 0.0
        return sum(v * w for v, w in values) / total_weight
```

## Data Models

### Storage Schema

#### SQLite Schema

```sql
-- Performance metadata and aggregate scores
CREATE TABLE takes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    
    -- Chart identification
    chart_hash TEXT NOT NULL,
    song_title TEXT NOT NULL,
    artist TEXT NOT NULL,
    
    -- Session metadata
    started_at TEXT NOT NULL,  -- ISO 8601
    backend TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    engine_version TEXT NOT NULL,
    
    -- Audio configuration
    input_device TEXT NOT NULL,
    measured_latency_ms REAL NOT NULL,
    
    -- Aggregate scores
    total_score REAL NOT NULL,
    pitch REAL NOT NULL,
    rhythm REAL NOT NULL,
    duration REAL NOT NULL,
    stability REAL NOT NULL,
    
    -- File references
    trace_path TEXT NOT NULL,
    audio_path TEXT
);

CREATE INDEX idx_takes_chart ON takes(chart_hash);
CREATE INDEX idx_takes_started ON takes(started_at);
CREATE INDEX idx_takes_score ON takes(total_score);

-- Per-note scoring details
CREATE TABLE note_scores (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    take_id INTEGER NOT NULL,
    note_index INTEGER NOT NULL,
    
    -- Note identity
    expected_midi INTEGER NOT NULL,
    note_type TEXT NOT NULL,
    syllable TEXT NOT NULL,
    start_ms REAL NOT NULL,
    end_ms REAL NOT NULL,
    
    -- Dimension scores
    pitch_score REAL,
    rhythm_score REAL NOT NULL,
    duration_score REAL NOT NULL,
    stability_score REAL,
    
    -- Metrics
    coverage REAL NOT NULL,
    occupancy REAL NOT NULL,
    median_error_cents REAL,
    signed_error_cents REAL,
    onset_error_ms REAL,
    octave_offset INTEGER NOT NULL,
    
    -- Vibrato
    vibrato INTEGER NOT NULL,  -- 0 or 1
    vibrato_rate_hz REAL,
    vibrato_extent_cents REAL,
    
    -- Diagnostics
    valid_frame_count INTEGER NOT NULL,
    note_score REAL NOT NULL,
    
    FOREIGN KEY(take_id) REFERENCES takes(id) ON DELETE CASCADE
);

CREATE INDEX idx_note_scores_take ON note_scores(take_id);
CREATE INDEX idx_note_scores_note ON note_scores(take_id, note_index);
```

#### Trace File Format

```python
# .npz file structure
{
    'f0_hz': np.ndarray,         # float16, shape (N,)
    'confidence': np.ndarray,     # uint8, shape (N,), 0-255
    'rms_db': np.ndarray,         # float16, shape (N,)
    'voiced': np.ndarray,         # bool, shape (N,)
    'timestamps_ms': np.ndarray,  # float32, shape (N,)
    'backend': str,
    'hop_ms': float,
    'sample_rate': int,
    'chart_hash': str,
    'config_hash': str
}
```

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Chart Serialization Round-Trip

*For any* valid Chart object with arbitrary metadata, note types, timing values, and text content, serializing to UltraStar format and then parsing the result SHALL produce an equivalent Chart object.

**Validates: Requirements 1.19**

**Implementation notes:** This is a classic round-trip property. Test by generating Charts with various combinations of note types (`:`, `*`, `F`, `R`, `G`), edge-case timings (negative beats, zero duration), special characters in text (spaces, Unicode), and all metadata fields. Equivalence means structural equality after parsing, not string equality of serialized form.

### Property 2: Beat-to-Millisecond Conversion Consistency

*For any* BPM value (represented with comma or period decimal separator), GAP value, and beat value, converting beat→ms→beat SHALL return the original beat value within floating-point tolerance.

**Validates: Requirements 1.3, 1.4**

**Implementation notes:** Tests bidirectionality of timing conversion. Generate random BPM ∈ [60, 300], GAP ∈ [0, 10000], beat ∈ [-1000, 10000]. Verify: `beat_to_ms(ms_to_beat(x)) ≈ x` and parser accepts both "120.5" and "120,5" as identical BPM.

### Property 3: Note Type Mapping Preservation

*For any* note type symbol (`-`, `:`, `*`, `F`, `R`, `G`), parsing a note line with that symbol SHALL set the correct is_scored, is_pitched, and weight fields according to the specification.

**Validates: Requirements 1.7, 1.8, 1.9, 1.10, 1.11**

**Implementation notes:** Generate notes with each type and verify: normal (`:`) → is_scored=True, is_pitched=True, weight=1.0; golden (`*`) → weight=golden_weight; freestyle (`F`) → is_scored=False; rap (`R`) → is_pitched=False. Verify weight multipliers apply correctly.

### Property 4: Timeline Synchronization Monotonicity

*For any* sequence of captured audio frames processed through the audio pipeline, the song_time_ms values SHALL be strictly monotonically increasing after latency compensation.

**Validates: Requirements 3.10**

**Implementation notes:** Process simulated audio blocks with various sample rates and buffer sizes. Verify `frames[i].song_time_ms < frames[i+1].song_time_ms` for all adjacent frames. Verify latency subtraction produces correct alignment with backing track timeline.

### Property 5: Backend-Agnostic Postprocessing

*For any* pitch backend and audio input, after applying identical voicing gate and octave correction postprocessing, the PitchFrame structure (fields and value ranges) SHALL be consistent across backends.

**Validates: Requirements 6.10**

**Implementation notes:** Feed same test audio to all backends (aubio, pyin, SwiftF0, RMVPE). Verify postprocessing produces PitchFrame objects with: f0_hz ∈ [0, ∞), confidence ∈ [0, 1], rms_db ∈ [-∞, 0], voiced ∈ {True, False}. Verify voicing gate and octave correction apply identically regardless of backend.

### Property 6: Octave Correction Preserves Valid Data

*For any* MIDI pitch sequence without octave errors (all deviations < 11 semitones from local median), octave correction SHALL make no changes to the sequence.

**Validates: Requirements 8.1, 8.2, 8.3**

**Implementation notes:** Generate smooth pitch sequences (vibrato, glissandi, stepwise motion ≤ 7 semitones) and verify octave corrector leaves them unchanged. Generate sequences with single-frame ±12 jumps and verify correction to local median. Verify corrections count is logged.

### Property 7: Occupancy and Coverage Bounds

*For any* note with defined time boundaries and any set of pitch frames, the computed occupancy and coverage values SHALL be in the range [0.0, 1.0] and SHALL satisfy: occupancy ≤ coverage.

**Validates: Requirements 11.4, 11.5**

**Implementation notes:** Generate notes with various durations and frame distributions (no frames, partial coverage, full coverage, frames outside window). Verify mathematical constraints hold. Occupancy counts frames in note span [t0, t1]; coverage counts frames in search window [t0-tol_pre, t1+tol_post], so occupancy ≤ coverage always.

### Property 8: Octave Offset Selection Minimizes Error

*For any* phrase with pitched notes, the selected octave offset SHALL produce a median pitch error less than or equal to all other candidate offsets (modulo hysteresis).

**Validates: Requirements 12.1, 12.2, 12.3, 12.4**

**Implementation notes:** Generate phrases sung at various octave shifts (-24, -12, +12, +24 semitones from written). Verify selected offset matches actual shift. Test hysteresis: when two offsets have similar cost, previous offset is retained unless cost difference exceeds threshold. Verify non-octave transpositions (e.g., +5, +7 semitones) are NOT normalized.

### Property 9: Weight Renormalization Fairness

*For any* collection of note scores where some dimension scores are None, aggregating to phrase or performance score SHALL renormalize dimension weights over only available dimensions and SHALL never treat None as zero.

**Validates: Requirements 18.3, 18.4, 18.5**

**Implementation notes:** Generate note scores with patterns: all dimensions present, pitch_score=None (rap notes), stability_score=None (short notes), multiple Nones. Verify weighted average uses only non-None values and sum of renormalized weights equals 1.0. Verify aggregated score never decreases when None dimension becomes available with score ≥ 0.

### Property 10: Trace File Round-Trip Fidelity

*For any* performance trace with F0, confidence, RMS, voicing, and timestamp arrays, saving to NPZ format and reloading SHALL preserve all values within data type precision limits.

**Validates: Requirements 20.1, 20.2, 20.3, 20.4**

**Implementation notes:** Generate traces with edge cases: f0=0 (unvoiced), confidence=0 or 255 (uint8 bounds), rms_db=-∞ (silence). Save with metadata (backend, hop_ms, config_hash). Reload and verify: arrays equal within float16/uint8 precision, metadata strings match exactly. Verify config_hash changes when any scoring parameter changes.

### Property 11: Deterministic Scoring Reproducibility

*For any* WAV file and configuration, processing the file multiple times in offline mode SHALL produce bitwise-identical scores (total, pitch, rhythm, duration, stability) and note-level metrics.

**Validates: Requirements 22.1, 22.2**

**Implementation notes:** Generate test WAVs with various characteristics (sustained tones, vibrato, rhythm variations). Process each 3 times with identical config. Verify all floating-point scores are bitwise identical (using `struct.pack` to compare binary representations). Verify no use of `time.time()`, thread scheduling, or unseeded random generators in scoring path.

### Property 12: Voicing Gate Threshold Consistency

*For any* PitchFrame with confidence below min_confidence OR rms_db below noise_floor + min_snr_db OR f0_hz outside [f0_min, f0_max], the voicing gate SHALL set voiced=False and exclude the frame from scoring.

**Validates: Requirements 7.2, 7.3, 7.4, 7.6**

**Implementation notes:** Generate PitchFrames at threshold boundaries: confidence = min_confidence ± ε, rms_db = noise_floor + min_snr_db ± ε, f0_hz = [64.9, 65.0, 65.1] and [1199.9, 1200.0, 1200.1] Hz. Verify voicing decisions match thresholds exactly. Generate frames during attack period (<30ms from onset), verify marked invalid even if other criteria pass.

### Property 13: Vibrato Detection Sensitivity Bounds

*For any* note longer than min_note_ms, if the detrended F0 contains a spectral peak in [4.0, 8.0] Hz with prominence ≥ 0.6, extent in [20, 150] cents, and ≥ 2 periods, then vibrato SHALL be detected.

**Validates: Requirements 16.3, 16.4**

**Implementation notes:** Synthesize notes with known vibrato characteristics: 5 Hz × 50 cents (should detect), 3 Hz × 50 cents (too slow, reject), 6 Hz × 15 cents (too narrow, reject), 6 Hz × 50 cents for 200ms (< 2 periods, reject). Verify detection boundaries. Verify vibrato component is subtracted before stability computation.

### Property 14: Configuration Hash Provenance

*For any* two Config objects that differ in any numerical parameter (voicing, alignment, scoring, etc.), their computed config_hash values SHALL be different.

**Validates: Requirements 20.3, 20.4**

**Implementation notes:** Generate configs with single-parameter changes: min_confidence ± 0.01, pitch_c50_cents ± 1.0, etc. Verify each change produces unique hash. Verify changing non-scoring metadata (paths, device names) does NOT change hash. This ensures trace provenance: identical hash guarantees identical scoring logic.

### Property 15: Golden Note Weight Multiplication

*For any* chart containing golden notes (`*`, `G`), the note weight SHALL equal duration_ms × golden_weight, where golden_weight > 1.0 from config.

**Validates: Requirements 1.8, 1.11, 18.1**

**Implementation notes:** Generate charts with mixed normal and golden notes of various durations. Verify weight = duration_ms × 1.0 for normal, weight = duration_ms × golden_weight for golden. Verify aggregation correctly applies these weights in weighted averages. Verify changing golden_weight in config changes final aggregated scores proportionally.

## Error Handling

### Exception Hierarchy

```python
class SingerError(Exception):
    """Base exception for Singer application."""
    pass

class ChartError(SingerError):
    """Chart parsing or validation error."""
    pass

class RelativeModeUnsupported(ChartError):
    """#RELATIVE:YES is not supported."""
    pass

class EncodingError(ChartError):
    """Could not decode file."""
    def __init__(self, tried_encodings: list[str]):
        self.tried_encodings = tried_encodings
        super().__init__(f"Could not decode file with encodings: {tried_encodings}")

class AudioError(SingerError):
    """Audio I/O error."""
    pass

class XrunError(AudioError):
    """Buffer overrun/underrun detected."""
    pass

class LeakageDetectedError(AudioError):
    """Backing track bleeding into microphone."""
    pass

class PitchError(SingerError):
    """Pitch detection error."""
    pass

class ModelNotFoundError(PitchError):
    """ONNX model file not found."""
    def __init__(self, model_path: Path, download_url: str):
        self.model_path = model_path
        self.download_url = download_url
        super().__init__(
            f"Model not found: {model_path}\n"
            f"Download from: {download_url}\n"
            f"Place in: {model_path.parent}"
        )

class ConfigError(SingerError):
    """Configuration error."""
    pass

class StorageError(SingerError):
    """Database or file storage error."""
    pass
```

### Error Recovery Strategies

| Error Type | Strategy | User Action |
|---|---|---|
| `EncodingError` | Show tried encodings | Provide file in UTF-8 |
| `RelativeModeUnsupported` | Reject file | Convert chart to absolute mode |
| `XrunError` | Log and continue | Check CPU load, increase buffer |
| `LeakageDetectedError` | Block performance start | Use headphones |
| `ModelNotFoundError` | Show download instructions | Download model manually |
| Audio device failure | Prompt device selection | Select different device |
| Config missing parameter | Use default + log warning | Review config file |

## Testing Strategy

### Dual Testing Approach

Singer MVP uses a **hybrid testing strategy** combining property-based tests for pure logic and example-based tests for system integration:

**Property-Based Tests (for pure functions and data transformations):**
- Chart parsing and serialization (Properties 1, 2, 3, 15)
- Mathematical computations (occupancy, coverage, aggregation - Properties 7, 9)
- Deterministic algorithms (octave correction, offset selection - Properties 6, 8)
- Data integrity (trace storage, config hashing - Properties 10, 14)
- Threshold logic (voicing gate, vibrato detection - Properties 12, 13)

**Example-Based Tests (for integration and system behavior):**
- Real-time audio pipeline with hardware I/O
- UI rendering and visual feedback
- End-to-end latency measurement
- External model file handling (ONNX)
- Synthetic performance scenarios with known scores

### Property-Based Testing Implementation

**Test Configuration:**
- Library: `hypothesis` (Python property-based testing)
- Minimum iterations: 100 per property
- Each test references its design property: `# Feature: singer-mvp-engine, Property N`

**Test Tags Format:**
```python
@pytest.mark.property
@given(st.chart_objects())
def test_chart_roundtrip(chart):
    """Feature: singer-mvp-engine, Property 1: Chart Serialization Round-Trip"""
    assert parse(format(chart)) == chart
```

**Generated Data Strategies:**
- Charts: random note types, timings, BPM values, text with special characters
- Audio frames: various f0_hz, confidence, rms_db, voiced combinations
- Note scores: all dimension combinations including None values
- Config objects: parameter variations for hash testing

### Unit Tests

**Chart Module:**
- Property 1: Round-trip serialization (property-based)
- Property 2: Beat/ms conversion bidirectionality (property-based)
- Property 3: Note type mapping (property-based)
- Encoding detection (UTF-8, CP1252, CP1251) - example-based
- #RELATIVE:YES rejection - example-based
- Edge cases: empty text, multi-space syllables, missing headers - example-based

**Audio Module:**
- Property 4: Timeline monotonicity (property-based with simulated frames)
- Ring buffer overflow handling - example-based
- Worker thread non-blocking reads - example-based
- Latency calibration click detection - example-based
- Leakage detection threshold - example-based

**Pitch Module:**
- Property 5: Backend-agnostic postprocessing (property-based)
- Property 6: Octave correction preserves valid data (property-based)
- Property 12: Voicing gate thresholds (property-based)
- Property 13: Vibrato detection boundaries (property-based)
- Backend interface compliance - example-based
- Deterministic postprocessing verification - example-based

**Scoring Module:**
- Property 7: Occupancy/coverage bounds (property-based)
- Property 8: Octave offset minimizes error (property-based)
- Property 9: Weight renormalization (property-based)
- Property 11: Deterministic scoring (property-based with WAV fixtures)
- Pitch score curve shape (0 cents → 100, 40 cents → 50) - example-based
- Vibrato component subtraction - example-based

**Storage Module:**
- Property 10: Trace file round-trip (property-based)
- Property 14: Config hash uniqueness (property-based)
- Property 15: Golden note weights (property-based)
- Database schema integrity - example-based
- Query functionality - example-based

### Why Some Components Are NOT Property-Based Tested

**Real-time Audio I/O:**
- Depends on hardware timing and OS scheduling
- Cannot generate arbitrary valid audio device configurations
- Integration tests with loopback more valuable than properties about hardware behavior

**UI Rendering:**
- PySide6 piano-roll is visual output without verifiable properties
- Snapshot tests and manual inspection more appropriate
- Display smoothing is explicitly separated from scoring logic

**External Dependencies:**
- ONNX model behavior is fixed (not parameterizable)
- sounddevice/PortAudio behavior is third-party
- Properties would test libraries, not our code

**End-to-End System Integration:**
- Combines all components with non-deterministic timing
- Latency measurement requires physical hardware setup
- Example-based integration tests cover these scenarios

### Integration Tests

**End-to-End Flow:**
1. Load chart + audio
2. Simulate microphone with pre-recorded audio
3. Process through full pipeline
4. Verify scores match expected ranges
5. Verify database records created
6. Verify trace files saved

**Calibration:**
- Physical loopback test (manual, documented in README)
- Simulated click sequence detection

**Leakage Detection:**
- Headphones → no leakage
- Speakers → leakage detected

### Synthetic Test Fixtures

**Purpose:** Validate scoring logic with perfect and imperfect performances.

**Generator Capabilities:**
```python
class SyntheticSinger:
    """Generate audio from chart with controlled imperfections."""
    
    def perfect(self, chart: Chart) -> np.ndarray:
        """Perfect pitch and timing."""
        ...
    
    def offset_pitch(self, chart: Chart, cents: float) -> np.ndarray:
        """Systematic pitch offset."""
        ...
    
    def transpose(self, chart: Chart, semitones: int) -> np.ndarray:
        """Octave shift."""
        ...
    
    def delayed(self, chart: Chart, delay_ms: float) -> np.ndarray:
        """Constant timing delay."""
        ...
    
    def vibrato(self, chart: Chart, rate_hz: float, 
                extent_cents: float) -> np.ndarray:
        """Add vibrato."""
        ...
    
    def unstable(self, chart: Chart, drift_cents: float) -> np.ndarray:
        """Aperiodic pitch drift."""
        ...
    
    def with_noise(self, audio: np.ndarray, snr_db: float) -> np.ndarray:
        """Add calibrated noise."""
        ...
```

**Test Cases:**

| Scenario | Expected Result |
|---|---|
| Perfect performance | total ≥ 95 |
| +30 cents offset | pitch 55-75, rhythm ≥ 95 |
| +12 semitones (octave up) | total ≥ 95, octave_offset=+12 |
| -24 semitones (2 octaves down) | total ≥ 95, octave_offset=-24 |
| +5 semitones (perfect fourth) | pitch < 40 |
| +300 ms delay | rhythm significantly < pitch |
| 6 Hz vibrato, 60 cents | vibrato=True, stability ≥ 90 |
| Aperiodic ±60 cent drift | vibrato=False, stability < 50 |
| Silence | total ≈ 0, coverage ≈ 0 |
| White noise | voicing gate rejects, total ≈ 0 |
| Freestyle notes (`F`) | Not scored, not in database |
| Rap notes (`R`) | pitch_score=None, rhythm scored |
| Golden notes (`*`) | Weight doubled vs. normal notes |

### Regression Tests

**Fixed Reference Tuples:**
- 5 (chart, WAV, expected_scores.json) tuples
- Covers different scenarios (perfect, offset, transposed, delayed, vibrato)
- Tests fail if scores change after code modification
- Requires deterministic scoring pipeline

**Version Control:**
- `engine_version` bumped when scoring changes intentionally
- Old reference tuples updated with new expectations
- Git tracks all changes to reference data

### Benchmark Tests

**Datasets:**
- MIR-1K: vocal pitch annotations
- MDB-stem-synth: synthesized music
- PTDB-TUG: pitch tracking database

**Metrics:**
- RPA (Raw Pitch Accuracy): frames with <50 cent error
- RCA (Raw Chroma Accuracy): frames with <50 cent error mod 1200
- VDE (Voicing Decision Error): voiced/unvoiced misclassification rate
- Octave error rate: frames with 1100-1300 cent error
- Latency: p50 and p99 inference time

**Output:**
- Tables comparing backends
- F0 trace plots
- Saved to `benchmarks/<timestamp>/`

**Execution:**
```bash
pytest tests/test_pitch.py::test_benchmark_backends --run-benchmarks
```

## Implementation Notes

### Critical Design Decisions

#### 1. No Global DTW
**Rationale:** Timing errors are part of performance quality. DTW forgives late entries and exits, which defeats rhythm scoring. Local alignment with fixed time windows preserves timing measurement while allowing slight imprecision.

#### 2. Copy-Only Audio Callback
**Rationale:** Audio callbacks run at interrupt priority. Any blocking operation (memory allocation, logging, locking) causes xruns (glitches). Ring buffer enables safe data transfer to worker thread.

#### 3. Deterministic Scoring
**Rationale:** Regression tests require reproducibility. Non-determinism (thread timing, `time.time()`, uncontrolled randomness) makes tests flaky. Offline mode with fixed input must produce identical output.

#### 4. Phrase-Level Octave Normalization
**Rationale:** Singers switch registers between sections (chest voice → falsetto). Song-level normalization misses these transitions. Phrase-level with hysteresis prevents oscillation.

#### 5. Vibrato Detection Before Stability
**Rationale:** Vibrato causes high F0 variance but is desirable. Penalizing it as instability is incorrect. Detection and removal ensures stability measures control, not modulation.

#### 6. Weight Renormalization
**Rationale:** Short notes don't have stability scores. Rap notes don't have pitch scores. Substituting zero unfairly penalizes these notes. Renormalizing weights over available dimensions maintains fairness.

#### 7. Configuration Externalization
**Rationale:** Hardcoded thresholds require recompilation to tune. YAML configs enable rapid experimentation. Config hashing ensures score provenance.

#### 8. UI Smoothing Separation
**Rationale:** Users perceive jittery lines as errors even when scoring is correct. Display smoothing provides visual polish without corrupting data. Strict module separation prevents accidental misuse.

### Performance Optimizations

**Audio Pipeline:**
- Pre-allocated ring buffer (no GC pressure)
- Lock-free write (atomic counter only)
- Worker thread sleeps when buffer empty (not busy-wait)
- Resample only once (16 kHz for pitch backends)

**Pitch Detection:**
- Aubio native code (C++)
- ONNX CPU execution provider (optimized)
- Batch processing in worker thread (not per-sample)

**UI Rendering:**
- 60 Hz QTimer (not per-frame update)
- Dirty rectangle optimization
- Pre-computed note rectangles (not recalculated every frame)
- Display smoothing reduces line segment count

**Database:**
- Batch inserts for note_scores (not per-note)
- Indexed queries (chart_hash, started_at, total_score)
- Separate trace files (not BLOB in database)

### Calibration Methodology

**Loopback Measurement:**
1. **Setup:** Microphone near speaker or physical cable loopback
2. **Signal:** 20 × 20ms clicks at 1000 Hz, 1-second spacing
3. **Detection:** Cross-correlation with template
4. **Delay:** detected_time - sent_time for each click
5. **Result:** median(delays) → input_latency_ms
6. **Storage:** config/devices.yaml per device

**Physical Validation:**
1. External camera recording screen and audio
2. Clap hands
3. Count frames from waveform onset to screen response
4. Latency = frame_count / fps × 1000 ms
5. Document in README

### Configuration Management

**File Structure:**
```yaml
# config/default.yaml
audio:
  sample_rate: 48000  # example sample rate
  blocksize: 256  # math constant: power of 2
  buffer_size_s: 2.0
  channels: 1

leakage:
  threshold_db: -40.0
  test_tone_hz: 440.0
  test_tone_duration_s: 1.0
  test_tone_level_db: -20.0

pitch:
  backend: aubio_yinfft
  aubio_buffer_size: 2048  # math constant: power of 2 for FFT
  aubio_hop_size: 160  # math constant: 10ms at 16kHz
  
voicing:
  min_confidence: 0.5
  min_snr_db: 15.0
  attack_skip_ms: 30.0
  f0_min_hz: 65.0
  f0_max_hz: 1200.0
  noise_floor_percentile: 10.0
  noise_floor_window_s: 3.0

octave:
  max_jump_duration_ms: 60.0
  error_min_semitones: 11.0
  error_max_semitones: 13.0
  max_lookahead_frames: 2

window:
  tol_pre_ms: 150.0
  tol_post_ms: 150.0

alignment:
  pitch_tolerance_cents: 50.0
  missed_note_coverage: 0.3

transpose:
  hysteresis_semitones: 0.35

vibrato:
  min_note_ms: 300.0
  detrend_window_ms: 150.0
  rate_min_hz: 4.0
  rate_max_hz: 8.0
  extent_min_cents: 20.0
  extent_max_cents: 150.0
  min_periods: 2
  prominence_threshold: 0.6

scoring:
  pitch_c50_cents: 40.0
  rhythm_gamma: 1.0
  duration_tolerance: 0.15
  duration_d50: 0.5
  stability_s50_cents: 35.0
  stability_min_note_ms: 250.0
  golden_weight: 2.0
  
  weights:
    pitch: 0.40
    rhythm: 0.25
    duration: 0.15
    stability: 0.20

storage:
  keep_audio: true
  db_path: ~/.singer/performances.db
  trace_dir: ~/.singer/traces/

engine:
  version: "0.1.0"

```yaml
# config/devices.yaml
devices:
  - name: "Microphone (USB Audio)"
    id: 3
    measured_latency_ms: 47.3
    calibrated_at: "2024-01-15T10:30:00Z"
```

**Loading:**
```python
from pathlib import Path
import yaml
import hashlib

class ConfigStore:
    def __init__(self, default_path: Path, devices_path: Path):
        with open(default_path) as f:
            self.default = yaml.safe_load(f)
        
        with open(devices_path) as f:
            self.devices = yaml.safe_load(f)
        
        self.hash = self._compute_hash()
    
    def _compute_hash(self) -> str:
        """Hash all config values for provenance."""
        content = yaml.dump(self.default, sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()[:16]
    
    def get_device_latency(self, device_id: int | str) -> float | None:
        """Get calibrated latency for device."""
        for dev in self.devices['devices']:
            if dev['id'] == device_id or dev['name'] == device_id:
                return dev.get('measured_latency_ms')
        return None
```

## Deployment Considerations

### Platform Support

**Target Platform:** Windows 10/11

**Dependencies:**
- Python 3.11+
- PortAudio (via sounddevice)
- Qt6 (via PySide6)
- ONNX Runtime

**Installation:**
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download ONNX models
python -m singer.pitch.download_models
```

**Packaging:**
- PyInstaller for standalone executable
- Include config templates
- Bundle PortAudio DLLs
- ONNX models downloaded on first run

### Resource Requirements

**Minimum:**
- CPU: Dual-core 2.0 GHz
- RAM: 4 GB
- Storage: 500 MB (app) + 1 GB (performance data)
- Audio: 48 kHz capable input device

**Recommended:**
- CPU: Quad-core 3.0 GHz (for ONNX backends)
- RAM: 8 GB
- Storage: 10 GB (extensive performance history)
- Audio: Low-latency ASIO interface

**GPU:** Not required (CPU-only ONNX execution)

### Monitoring and Diagnostics

**Runtime Metrics:**
- Xrun count (displayed in debug panel)
- Pitch backend inference latency (logged per frame)
- Frame processing queue depth
- UI rendering FPS

**Log Files:**
- `~/.singer/logs/singer.log` (rotating, 10 MB max)
- Log levels: DEBUG, INFO, WARNING, ERROR
- Includes config hash and engine version

**Health Checks:**
- Audio device connectivity
- Calibration data validity
- ONNX model file integrity
- Database schema version

## Future Enhancements (Post-MVP)

**Not in MVP, documented for reference:**

1. **Source Separation (Demucs)**
   - Remove backing vocals from input
   - Train with leaky microphone data

2. **Speech Recognition (Whisper)**
   - Lyric accuracy scoring
   - Pronunciation feedback

3. **Custom Model Training**
   - Collect performances for dataset
   - Train personalized pitch correction
   - Adaptive scoring curves

4. **Advanced Analytics**
   - Progress tracking over time
   - Weak note identification
   - Personalized practice recommendations

5. **Online Features**
   - Leaderboards
   - Song library sync
   - Social sharing

6. **Mobile Support**
   - iOS/Android clients
   - Cloud processing backend

---

## Appendix: Formulae Reference

### Timing Conversion

```
beat_ms = 60000 / (BPM × 4)      # 60000 = ms per minute; BPM is implicitly quadrupled
time_ms = GAP + beat × beat_ms
```

### Pitch Conversion

```
midi = ultrastar_pitch + 60
f0_hz = 440 × 2^((midi - 69) / 12)
cents = 1200 × log₂(f0_actual / f0_expected)
```

### Scoring Functions

**Pitch Score:**
```
E = median(|error_cents|)
pitch_score = 100 / (1 + (E / c50)²)
```
where c50 = 40 cents (default)

**Rhythm Score:**
```
rhythm_score = 100 × occupancy^γ
```
where γ = 1.0 (default)

**Stability Score:**
```
instability = std(detrended_cents)
stability_score = 100 / (1 + (instability / s50)²)
```
where s50 = 35 cents (default)

### Signal Processing

**RMS to dB:**
```
rms = √(mean(samples²))
rms_db = 20 × log₁₀(rms + ε)
```
where ε = 1e-10

**Rolling Median (Vibrato Detrend):**
```
detrended[i] = f0_cents[i] - median(f0_cents[i-w:i+w])
```
where w = 150 ms / hop_ms

**Cross-Correlation (Click Detection):**
```
corr[n] = Σ signal[n+m] × template[m]
```
Peak locations indicate click times.

---

## Design Document Metadata

- **Feature Name:** singer-mvp-engine
- **Workflow Type:** requirements-first
- **Spec Type:** feature
- **Created:** 2024
- **Version:** 1.0
- **Target Python:** 3.11+
- **Primary Platform:** Windows 10/11
- **License:** TBD

---

*This design document follows the requirements specified in requirements.md and implements the architecture outlined in singer_mvp_prompt.md.*

---

## Deferred Features (post-MVP)

### Onset error measurement (`onset_error_ms`)

**Status:** deferred. `NoteScore.onset_error_ms` is always `None` in the MVP and
the `note_scores.onset_error_ms` column stays nullable so a later backfill needs
no schema migration.

**Why deferred:** `onset_error_ms` feeds no score — rhythm scoring uses
`occupancy` alone — so it carries zero MVP value. It is also fully recomputable
offline from the stored raw WAV (`storage.keep_audio`) plus the chart, so
deferring it loses no data permanently.

**Accepted architecture when it is implemented:** a separate `OnsetDetector`
module operating on the audio buffer, run as its own pass after alignment and
before scoring, returning `dict[note_index, onset_error_ms]` that the scorer
consumes. The audio buffer MUST NOT be passed into `NoteScorer`: the scorer
operates on features (`PitchFrame`), not on raw audio.

**Known trap for that implementation:** the vowel test must be applied to
`note.text.strip()`. UltraStar preserves leading spaces in syllables, so
`note.text[0]` is a space for most notes and a naive test returns `None`
for nearly every note.
