# Requirements Document

## Introduction

Singer is a desktop application for evaluating vocal performance against reference melodies in UltraStar format. The system provides real-time pitch tracking, synchronous visualization, and detailed scoring across multiple dimensions (pitch accuracy, rhythm, duration, stability). All processing occurs locally without network dependencies.

## Glossary

- **Chart**: A reference melody specification in UltraStar `.txt` format containing notes, timings, lyrics, and metadata
- **Note**: A single musical event with defined start time, duration, pitch, and syllable text
- **Phrase**: A sequence of notes terminated by a line break marker, representing a lyrical/musical unit
- **Beat**: The timing unit used in UltraStar files; time_ms = GAP + beat × beat_ms, where beat_ms = 60000 / (BPM × 4)
- **F0**: Fundamental frequency in Hz, representing vocal pitch
- **Voiced_Frame**: An audio frame where the pitch detector determined that vocal sound is present
- **Occupancy**: The fraction of a note's expected duration covered by valid voiced frames with pitch error within tolerance
- **Voicing_Gate**: A filter that rejects pitch frames below confidence, SNR, or validity thresholds
- **Octave_Offset**: A shift of ±12, ±24 semitones applied per phrase to normalize register differences
- **Property_Based_Test**: A test that verifies behavioral properties across generated input spaces rather than fixed examples
- **Round_Trip_Property**: A correctness property where operation composition returns to the original value (e.g., parse → serialize → parse)
- **Parser**: A component that reads UltraStar `.txt` files and produces Chart objects
- **Pretty_Printer**: A component that formats Chart objects back into valid UltraStar `.txt` format
- **Pitch_Backend**: An algorithm that extracts F0 from audio frames (e.g., YIN, pYIN, SwiftF0, RMVPE)
- **Audio_Callback**: A real-time function invoked by the audio driver when new input samples arrive
- **Ring_Buffer**: A pre-allocated circular buffer for lock-free audio transfer between callback and worker thread
- **Worker_Thread**: A separate thread that processes audio from the ring buffer without blocking the callback
- **Config_Store**: YAML files in `config/` directory containing all numerical thresholds and parameters
- **Trace_File**: An `.npz` archive storing raw F0, confidence, RMS, timestamps for one performance
- **Song_Time**: The timeline position in milliseconds relative to the song start, used for all synchronization
- **Input_Latency**: The measured delay in milliseconds from microphone capture to pitch detection output
- **Loopback_Calibration**: A procedure that measures input latency by playing clicks and detecting them in the microphone
- **Leakage_Detector**: A component that identifies when backing track audio is bleeding into the microphone
- **Synthetic_Singer**: A test fixture that generates audio following a chart with known perfect or imperfect characteristics
- **Deterministic_Scoring**: The requirement that identical input audio produces identical scores across runs
- **UI_Smoothing**: Filtering applied only for display purposes, never affecting score calculation
- **System**: The Singer application as a whole
- **Chart_Parser**: The subsystem responsible for reading UltraStar files
- **Audio_Input**: The subsystem managing microphone capture
- **Pitch_Engine**: The subsystem detecting fundamental frequency
- **Scoring_Engine**: The subsystem calculating performance metrics
- **Storage_Module**: The subsystem persisting results and traces
- **UI_Display**: The subsystem rendering the user interface

## Requirements

### Requirement 1: UltraStar Chart Parsing

**User Story:** As a user, I want to load songs in UltraStar format, so that I can practice with community-created content.

#### Acceptance Criteria

1. WHEN a valid UltraStar `.txt` file is provided, THE Chart_Parser SHALL parse all required headers (#TITLE, #ARTIST, #BPM, #MP3 or #AUDIO)
2. WHEN the #GAP header is absent, THE Chart_Parser SHALL treat GAP as 0 milliseconds
3. WHEN the #BPM header contains a decimal separator, THE Chart_Parser SHALL accept both comma and period (normalizing comma to period before parsing)
4. FOR ALL beat values in note lines, THE Chart_Parser SHALL convert to milliseconds using the formula: time_ms = GAP + beat × (60000 / (BPM × 4))
5. WHEN a note line is encountered, THE Chart_Parser SHALL parse type, start_beat, length_beats, pitch, and preserve all text including leading and internal spaces
6. WHEN the pitch field is parsed, THE Chart_Parser SHALL interpret it as semitones relative to C4 (MIDI 60), computing midi = pitch + 60
7. WHEN note type is `:`, THE Chart_Parser SHALL create a normal note with is_scored=True and is_pitched=True
8. WHEN note type is `*`, THE Chart_Parser SHALL create a golden note with is_scored=True, is_pitched=True, and weight multiplied by golden_weight from config
9. WHEN note type is `F`, THE Chart_Parser SHALL create a freestyle note with is_scored=False and is_pitched=False
10. WHEN note type is `R`, THE Chart_Parser SHALL create a rap note with is_scored=True and is_pitched=False
11. WHEN note type is `G`, THE Chart_Parser SHALL create a golden rap note with is_scored=True, is_pitched=False, and weight multiplied by golden_weight from config
12. WHEN note type is `-`, THE Chart_Parser SHALL terminate the current phrase and start a new phrase at the specified beat
13. WHEN a line starts with `E`, THE Chart_Parser SHALL stop parsing and treat the file as complete
14. WHEN the #RELATIVE:YES header is present, THE Chart_Parser SHALL reject the file with a RelativeModeUnsupported exception
15. WHEN player markers P2, P3, etc. are encountered, THE Chart_Parser SHALL log a warning and ignore those notes
16. WHEN file encoding detection is needed, THE Chart_Parser SHALL attempt in order: #ENCODING header value, UTF-8, CP1252, CP1251
17. IF encoding detection fails for all attempts, THEN THE Chart_Parser SHALL raise a ReadableEncodingError with detected encoding names
18. THE Pretty_Printer SHALL format Chart objects into valid UltraStar `.txt` format
19. FOR ALL valid Chart objects, parsing then printing then parsing SHALL produce an equivalent Chart object (round-trip property)
20. WHEN #START or #END headers are present, THE Chart_Parser SHALL store them as playback region boundaries and SHALL NOT shift any note timings
21. WHEN more than one #BPM header is present (tempo map), THE Chart_Parser SHALL log a warning naming the unsupported feature and use the first #BPM value
22. FOR a corpus of at least 50 real community UltraStar charts, THE Chart_Parser SHALL complete parsing without any unhandled exception, and SHALL produce a warning report listing every non-fatal issue encountered

### Requirement 2: Chart Validation and Visualization

**User Story:** As a user, I want to verify that charts are synchronized with audio before performing, so that I can trust the scoring system.

#### Acceptance Criteria

1. WHEN a chart and audio file are loaded, THE UI_Display SHALL render a piano-roll showing all notes with correct vertical positioning by MIDI pitch
2. WHILE audio playback is active, THE UI_Display SHALL advance a vertical cursor synchronized to song_time with visual accuracy within 16 milliseconds
3. WHILE a note's time window is active, THE UI_Display SHALL highlight the corresponding syllable text
4. THE System SHALL provide a documented manual verification procedure in which an operator confirms, by sight and hearing on at least three charts with differing BPM and GAP values, that rendered note boundaries align with audio events; this criterion is verified manually and SHALL NOT be automated

### Requirement 3: Audio Input Capture

**User Story:** As a user, I want the system to capture my voice in real-time without dropouts, so that my performance is evaluated accurately.

#### Acceptance Criteria

1. WHEN audio input is initialized, THE Audio_Input SHALL query the device's native sample rate and use it directly without resampling in the callback
2. WHEN a sample rate other than 16000 Hz is used for capture, THE Worker_Thread SHALL resample to 16000 Hz for pitch backends that require it
3. THE Audio_Input SHALL configure the audio stream with blocksize=256 samples, dtype=float32, channels=1, latency='low'
4. IF xruns (buffer overruns/underruns) are detected with blocksize=256, THEN THE Audio_Input SHALL increase blocksize to 512 and log the change
5. WHEN the audio callback is invoked, THE Audio_Callback SHALL copy samples to the Ring_Buffer without allocating memory, logging, taking locks, or calling pitch detectors
6. THE Ring_Buffer SHALL be pre-allocated with capacity for at least 2 seconds of audio at the configured sample rate
7. WHEN new samples are written to the Ring_Buffer, THE Audio_Callback SHALL atomically increment a write counter
8. THE Worker_Thread SHALL read from the Ring_Buffer when sufficient samples are available for pitch analysis
9. WHEN computing the song-time of a captured frame, THE Worker_Thread SHALL subtract the measured input_latency_ms from the current playback position
10. FOR ALL captured audio frames, THE System SHALL maintain synchronization to a single song_time timeline

### Requirement 4: Backing Track Leakage Detection

**User Story:** As a user, I want to be prevented from scoring with speakers instead of headphones, so that the system evaluates my voice and not the backing track.

#### Acceptance Criteria

1. WHEN audio input is started, THE Leakage_Detector SHALL play a 1-second test tone through the audio output
2. WHILE the test tone is playing, THE Leakage_Detector SHALL measure RMS level on the microphone input
3. IF the measured RMS exceeds the leakage_threshold_db from config, THEN THE System SHALL display a blocking warning: "Sound leakage detected. Use headphones or the system will score the original singer, not you."
4. WHEN the warning is displayed, THE System SHALL prevent performance start until the test passes or the user explicitly overrides

### Requirement 5: Input Latency Calibration

**User Story:** As a developer, I want to measure actual system latency, so that pitch frames are synchronized to the correct song time.

#### Acceptance Criteria

1. WHEN the calibration procedure is started, THE System SHALL play a sequence of at least 10 short clicks with known timestamps
2. WHILE clicks are playing, THE System SHALL record microphone input and detect click arrivals using cross-correlation
3. WHEN all clicks are detected, THE System SHALL compute input_latency_ms as the median of (detected_time - sent_time) across all clicks
4. THE System SHALL save the measured input_latency_ms to config/devices.yaml associated with the selected input device
5. WHEN a device has no calibration data, THE System SHALL prompt the user to run calibration before allowing performance

### Requirement 6: Pitch Detection Abstraction

**User Story:** As a developer, I want a unified interface for pitch backends, so that I can benchmark and swap algorithms without changing downstream code.

#### Acceptance Criteria

1. THE Pitch_Backend protocol SHALL define methods: reset(), process(block, t0_ms) -> list[PitchFrame]
2. THE Pitch_Backend protocol SHALL define properties: name, sample_rate, hop_ms, context_ms, realtime_capable
3. WHEN process() is called, THE Pitch_Backend SHALL return a list of PitchFrame objects each containing: song_time_ms, f0_hz, confidence, rms_db, voiced
4. THE Pitch_Engine SHALL provide implementations for: swiftf0_onnx, librosa_yin, librosa_pyin, rmvpe_onnx, and aubio_yinfft when aubio is installed
5. WHEN the swiftf0_onnx or rmvpe_onnx backend is initialized for the first time, THE Pitch_Engine SHALL check if model files exist in ~/.cache/singer/models/
6. IF a neural backend model file is missing, THEN THE Pitch_Engine SHALL read its download URL from models.<backend>.url in Config_Store, present the URL and target path to the user, and download it ONLY after explicit user confirmation; THE Pitch_Engine SHALL NOT download any file automatically without confirmation
7. IF model download fails, THEN THE Pitch_Engine SHALL display an error message with manual download instructions and the expected file path
9. WHEN the librosa_pyin backend is selected, THE System SHALL reject it for real-time use and only allow offline mode
10. FOR ALL pitch backends, THE Pitch_Engine SHALL apply identical postprocessing (voicing gate, octave correction) before returning results
11. THE Pitch_Engine SHALL provide librosa_yin as a real-time capable backend that requires no model download, and THE System SHALL fall back to it when the default backend's model is unavailable and the user has declined or not yet confirmed the download; THE System SHALL display which backend is active

### Requirement 7: Voicing Gate

**User Story:** As a user, I want consonants and breaths to be ignored, so that only sung vowels affect my score.

#### Acceptance Criteria

1. WHEN a PitchFrame is received, THE Pitch_Engine SHALL compute the adaptive noise_floor_db as the 10th percentile of RMS over the last 3 seconds
2. WHEN evaluating a PitchFrame, THE Pitch_Engine SHALL mark it invalid if confidence < voicing.min_confidence from Config_Store
3. WHEN evaluating a PitchFrame, THE Pitch_Engine SHALL mark it invalid if rms_db < noise_floor_db + voicing.min_snr_db from Config_Store
4. WHEN evaluating a PitchFrame, THE Pitch_Engine SHALL mark it invalid if f0_hz is outside the range [65, 1200] Hz
5. WHEN a voiced segment begins after a period of silence or unvoiced frames, THE Pitch_Engine SHALL mark all frames within the first voicing.attack_skip_ms of that segment as invalid
6. FOR ALL invalid frames, THE Pitch_Engine SHALL set voiced=False and exclude them from scoring

### Requirement 8: Octave Jump Correction

**User Story:** As a developer, I want to fix single-frame octave errors, so that pitch tracker artifacts don't destroy scores.

#### Acceptance Criteria

1. WHEN analyzing a MIDI pitch sequence, THE Pitch_Engine SHALL detect frames where |midi[i] - median(midi[i-2 : i+3])| is between 11.0 and 13.0 semitones
2. WHEN an octave jump is detected, THE Pitch_Engine SHALL verify the deviation duration is less than 60 milliseconds
3. IF both conditions hold, THEN THE Pitch_Engine SHALL correct midi[i] by adding or subtracting 12 semitones to minimize the deviation
4. THE Pitch_Engine SHALL log the count of corrected octave jumps per backend for diagnostic purposes
5. WHEN operating in real-time mode, THE Pitch_Engine SHALL use a causal variant of octave jump correction with a maximum lookahead of octave.max_lookahead_frames from Config_Store, and THE System SHALL include this lookahead in the latency budget of Requirement 26; in offline mode THE Pitch_Engine SHALL use the centered window

### Requirement 9: Display-Only Smoothing Separation

**User Story:** As a user, I want smooth visual feedback, but as a developer, I want raw data for accurate scoring.

#### Acceptance Criteria

1. THE UI_Smoothing module SHALL apply a 5-frame median filter to F0 traces before rendering in the piano-roll
2. THE Scoring_Engine SHALL receive unsmoothed F0 traces with only voicing gate and octave correction applied
3. FOR ALL F0 frames, the smoothed path SHALL NOT be accessible to scoring code (enforced by module boundaries)
4. THE System SHALL include a test verifying that synthetic input with intentional rapid pitch changes receives appropriate scoring penalties

### Requirement 10: Pitch Backend Benchmarking

**User Story:** As a developer, I want to compare pitch trackers on ground truth data, so that I can select the most accurate backend.

#### Acceptance Criteria

1. THE Synthetic_Singer SHALL generate audio signals with known F0 for: sustained tones (80-800 Hz), linear sweeps, exponential sweeps, vibrato (4-7 Hz rate, 20-150 cents extent), glissandi, and formant-synthesized voices
2. THE Synthetic_Singer SHALL generate test signals at SNR levels of 30, 20, 10, and 5 dB by adding calibrated noise
3. THE Pitch_Engine benchmark mode SHALL compute Raw Pitch Accuracy (RPA): fraction of voiced frames with error < 50 cents
4. THE Pitch_Engine benchmark mode SHALL compute Raw Chroma Accuracy (RCA): fraction of voiced frames with error < 50 cents modulo 1200 cents
5. THE Pitch_Engine benchmark mode SHALL compute Voicing Decision Error (VDE): fraction of frames with incorrect voiced/unvoiced classification
6. THE Pitch_Engine benchmark mode SHALL compute octave error rate: fraction of voiced frames with error in range [1100, 1300] cents
7. THE Pitch_Engine benchmark mode SHALL measure inference latency: p50 and p99 of processing time per frame, separate from context_ms
8. THE Pitch_Engine benchmark mode SHALL save results as tables and F0 trace plots to benchmarks/<timestamp>/
9. THE Pitch_Engine benchmark mode SHALL support evaluation on public datasets (MIR-1K, MDB-stem-synth, PTDB-TUG) when they are present at the path configured in Config_Store, and SHALL run on synthetic signals alone when they are absent

### Requirement 11: Note Alignment Without Global DTW

**User Story:** As a user, I want rhythm errors to be measured, not forgiven, so that timing feedback is accurate.

#### Acceptance Criteria

1. THE Scoring_Engine SHALL NOT apply global Dynamic Time Warping to align performed F0 with expected notes
2. FOR EACH scored note with boundaries [t0, t1], THE Scoring_Engine SHALL define a search window [t0 - tol_pre, t1 + tol_post] using tolerances from Config_Store
3. WHEN computing note alignment, THE Scoring_Engine SHALL collect all valid voiced frames within the search window
4. THE Scoring_Engine SHALL compute occupancy as: (count of valid frames with pitch error ≤ tolerance within [t0, t1]) / (expected frame count for note duration)
5. THE Scoring_Engine SHALL compute coverage as: (count of voiced frames within search window) / (expected frame count for note duration)
6. WHEN a note's coverage is below alignment.missed_note_coverage from Config_Store, THE Scoring_Engine SHALL mark the note as missed, assign it the minimum score for every dimension, and exclude its pitch error from intonation statistics so that unsung notes do not distort systematic-bias reporting

### Requirement 12: Phrase-Level Octave Normalization

**User Story:** As a user singing in a different register, I want octave shifts to be forgiven, but other intervals to be penalized.

#### Acceptance Criteria

1. FOR EACH phrase in the chart, THE Scoring_Engine SHALL evaluate candidate octave offsets k ∈ {-24, -12, 0, +12, +24} semitones
2. FOR EACH candidate k, THE Scoring_Engine SHALL compute cost[k] = median(|midi_actual - (midi_expected + k)|) over all valid frames in the phrase
3. THE Scoring_Engine SHALL select k_best = argmin(cost)
4. WHEN transitioning between phrases, THE Scoring_Engine SHALL apply hysteresis: only change k if cost[k_new] < cost[k_prev] - hysteresis_semitones from Config_Store
5. THE Scoring_Engine SHALL record both melodic_accuracy (error after applying k) and absolute_offset (the selected k value) for each phrase
6. THE Scoring_Engine SHALL NOT forgive transpositions by non-octave intervals (e.g., perfect fourth, perfect fifth)

### Requirement 13: Note Pitch Scoring

**User Story:** As a user, I want precise feedback on my pitch accuracy, so that I can improve intonation.

#### Acceptance Criteria

1. FOR EACH note with is_pitched=True, THE Scoring_Engine SHALL compute per-frame pitch error against the phrase-normalized expected pitch: expected_midi = note.midi + k_phrase, where k_phrase is the octave offset selected for the containing phrase per Requirement 12; expected_f0_hz = 440 × 2^((expected_midi − 69) / 12); err_cents[i] = 1200 × log2(f0_actual[i] / expected_f0_hz)
2. WHEN aggregating pitch error for a note, THE Scoring_Engine SHALL use median(|err_cents|) not mean to reduce sensitivity to outliers
3. THE Scoring_Engine SHALL compute pitch_score = 100 / (1 + (median_error / c50)^2) where c50 is from Config_Store
4. THE Scoring_Engine SHALL record signed_error_cents = median(err_cents) to identify systematic sharp/flat bias
5. FOR notes with is_pitched=False (rap, freestyle), THE Scoring_Engine SHALL set pitch_score=None
6. THE System SHALL use a single canonical Hz-to-MIDI conversion in all modules: midi = 69 + 12 × log2(f_hz / 440), and its inverse f_hz = 440 × 2^((midi − 69) / 12)

### Requirement 14: Note Rhythm Scoring

**User Story:** As a user, I want timing feedback, so that I can improve my rhythm.

#### Acceptance Criteria

1. THE Scoring_Engine SHALL compute rhythm_score = 100 × occupancy^rhythm_gamma where rhythm_gamma is from Config_Store
2. THE Scoring_Engine SHALL include rhythm_score for all notes with is_scored=True including rap notes
3. THE Scoring_Engine SHALL set onset_error_ms=None for all notes in the MVP; onset measurement is deferred (see Non-Goals) and contributes to no score
4. THE Storage_Module SHALL keep the note_scores.onset_error_ms column nullable so that onset values can be backfilled later without a schema migration

### Requirement 15: Note Duration Scoring

**User Story:** As a user, I want feedback on whether I hold notes too long or cut them short.

#### Acceptance Criteria

1. THE Scoring_Engine SHALL compute actual_duration_ms as the span from first to last valid frame in the note window
2. THE Scoring_Engine SHALL compute duration_ratio = actual_duration_ms / expected_duration_ms
3. THE Scoring_Engine SHALL apply a dead zone: if |duration_ratio - 1.0| < duration_tolerance from Config_Store, set duration_error = 0
4. THE Scoring_Engine SHALL compute duration_score using a symmetric penalty function from Config_Store for deviations outside the dead zone

### Requirement 16: Vibrato Detection

**User Story:** As a user with natural vibrato, I want it recognized and not penalized as instability.

#### Acceptance Criteria

1. FOR notes with duration ≥ vibrato.min_note_ms from Config_Store, THE Scoring_Engine SHALL analyze F0 for vibrato
2. WHEN analyzing vibrato, THE Scoring_Engine SHALL detrend F0 by subtracting a 150 ms rolling median

> **SUPERSEDED by user decision 2026-09-09:** the sliding-median subtraction is replaced by a joint least-squares fit of trend + sinusoid, model [1, t, t², sin(2πft), cos(2πft)], on the raw cents. Reason: the 150 ms median window is comparable to the vibrato period and subtracts part of the vibrato itself, distorting the measured extent from −71% at 4 Hz to +26% at 8 Hz (at 4 Hz a 60-cent vibrato read as ~18 cents, below the extent gate, so vibrato was missed entirely). Criterion 2 above is kept verbatim so that this replacement is never mistaken for a refactoring loss; `vibrato.detrend_window_ms` was removed from the config accordingly.
3. THE Scoring_Engine SHALL compute the power spectrum of the detrended residual in the range [4.0, 8.0] Hz
4. IF the spectral peak has prominence ≥ 0.6 × total residual energy, extent ∈ [20, 150] cents, and spans ≥ 2 complete periods, THEN THE Scoring_Engine SHALL set vibrato=True
5. WHEN vibrato=True, THE Scoring_Engine SHALL subtract the vibrato component before computing stability_score
6. THE Scoring_Engine SHALL record vibrato_rate_hz and vibrato_extent_cents for detected vibrato

### Requirement 17: Note Stability Scoring

**User Story:** As a user, I want feedback on pitch steadiness, so that I can improve sustain control.

#### Acceptance Criteria

1. FOR notes with duration ≥ stability.min_note_ms from Config_Store, THE Scoring_Engine SHALL compute stability_score
2. WHEN computing stability, THE Scoring_Engine SHALL detrend F0, remove vibrato if detected, and calculate instability = std(residual_cents)
3. THE Scoring_Engine SHALL compute stability_score = 100 / (1 + (instability / s50)^2) where s50 is from Config_Store
4. FOR notes shorter than stability.min_note_ms, THE Scoring_Engine SHALL set stability_score=None

### Requirement 18: Score Aggregation with Weight Renormalization

**User Story:** As a user, I want a fair overall score that accounts for different note types and lengths.

#### Acceptance Criteria

1. THE Scoring_Engine SHALL compute note weight as: duration_ms × type_weight, where type_weight=1.0 for normal notes and golden_weight from Config_Store for golden notes
2. THE Scoring_Engine SHALL aggregate note scores to phrase scores using weighted mean
3. THE Scoring_Engine SHALL compute total_score = Σ(w_dimension × dimension_score) where w_dimension values are from Config_Store
4. WHEN a score dimension is None for a note (e.g., stability_score for short notes, pitch_score for rap), THE Scoring_Engine SHALL renormalize dimension weights over available dimensions
5. THE Scoring_Engine SHALL NOT substitute 0 for None values during aggregation

### Requirement 19: Configuration Externalization

**User Story:** As a developer, I want all thresholds in configuration files, so that I can tune the system without code changes.

#### Acceptance Criteria

1. THE Config_Store SHALL load all numerical thresholds from config/default.yaml
2. THE System SHALL reject any hardcoded numerical threshold in scoring, alignment, or pitch processing code (verified by code review and grep)
3. THE Config_Store SHALL include parameters for: voicing gate (min_confidence, min_snr_db, attack_skip_ms), octave correction, alignment (tol_pre, tol_post), scoring (c50, s50, rhythm_gamma, dimension weights, golden_weight), vibrato detection, and stability analysis
4. WHEN a configuration parameter is missing, THE System SHALL use a documented default value and log a warning

### Requirement 20: Performance Trace Storage

**User Story:** As a developer, I want to store raw performance data, so that I can retrain models or adjust scoring algorithms later.

#### Acceptance Criteria

1. FOR EACH performance, THE Storage_Module SHALL save a Trace_File in `.npz` format containing: f0_hz (float16), confidence (uint8), rms_db (float16), voiced (bool), timestamps_ms (float32), backend name, hop_ms
2. WHEN storage.keep_audio is true in Config_Store, THE Storage_Module SHALL save the raw mono input audio as 16 kHz float32 WAV
3. THE Storage_Module SHALL compute a config_hash covering all Config_Store parameters used during the performance
4. THE Storage_Module SHALL save config_hash and engine_version with each performance record for reproducibility

### Requirement 21: Results Database

**User Story:** As a user, I want to review my performance history, so that I can track improvement over time.

#### Acceptance Criteria

1. THE Storage_Module SHALL use SQLite to store aggregate results in tables: takes (performance metadata and totals) and note_scores (per-note details)
2. THE takes table SHALL include: chart_hash, song_title, artist, started_at, backend, config_hash, engine_version, input_device, measured_latency_ms, dimension scores, trace_path, audio_path
3. THE note_scores table SHALL include: note_index, expected_midi, note_type, syllable, timing (start_ms, end_ms), all dimension scores, error metrics (median_error_cents, signed_error_cents, onset_error_ms), octave_offset, vibrato metrics, valid_frame_count
4. FOR ALL stored performances, THE System SHALL enable querying by song, date range, score threshold, or backend

### Requirement 22: Deterministic Scoring

**User Story:** As a developer, I want reproducible scores, so that I can write regression tests.

#### Acceptance Criteria

1. WHEN the same input WAV is processed multiple times in offline mode, THE Scoring_Engine SHALL produce bitwise-identical scores
2. THE System SHALL NOT use non-deterministic sources (time.time(), thread scheduling, random number generators without fixed seed) in the scoring pipeline
3. THE System SHALL include regression tests with 5 reference (chart, WAV, expected JSON) tuples that fail if scores change

### Requirement 23: Real-Time Piano Roll Display

**User Story:** As a user, I want to see my pitch in real-time overlaid on the reference melody, so that I have immediate feedback.

#### Acceptance Criteria

1. THE UI_Display SHALL render a custom QWidget with paintEvent updated at 60 Hz via QTimer
2. THE UI_Display SHALL show a horizontal time window of approximately 4 seconds with the current time marker at 1/3 width from the left edge
3. THE UI_Display SHALL render reference notes as rectangles positioned vertically by MIDI pitch
4. THE UI_Display SHALL render performed F0 as a continuous line overlaid on the reference
5. WHEN pitch error is < 20 cents, THE UI_Display SHALL color the F0 line green
6. WHEN pitch error is ≥ 20 and < 50 cents, THE UI_Display SHALL color the F0 line yellow
7. WHEN pitch error is ≥ 50 cents, THE UI_Display SHALL color the F0 line red
8. THE UI_Display SHALL apply smoothing from the UI_Smoothing module for rendering only
9. THE UI_Display SHALL display the current score with temporal smoothing to prevent jarring jumps

### Requirement 24: Synthetic Test Fixtures

**User Story:** As a developer, I want to validate scoring logic with perfect and imperfect synthetic performances.

#### Acceptance Criteria

1. THE Synthetic_Singer SHALL generate audio that follows a chart exactly (perfect pitch, perfect timing)
2. WHEN Synthetic_Singer generates perfect audio for a chart, THE Scoring_Engine SHALL produce total_score ≥ 95
3. THE Synthetic_Singer SHALL generate audio with systematic pitch offset of +30 cents
4. WHEN Synthetic_Singer generates +30 cent offset audio, THE Scoring_Engine SHALL produce pitch_score between 55 and 75, and rhythm_score ≥ 95
5. THE Synthetic_Singer SHALL generate audio transposed by +12 semitones (one octave up)
6. WHEN Synthetic_Singer generates +12 semitone audio, THE Scoring_Engine SHALL produce total_score ≥ 95 and record octave_offset=+12
7. THE Synthetic_Singer SHALL generate audio transposed by +5 semitones (perfect fourth)
8. WHEN Synthetic_Singer generates +5 semitone audio, THE Scoring_Engine SHALL produce pitch_score < 40
9. THE Synthetic_Singer SHALL generate audio delayed by +300 milliseconds
10. WHEN Synthetic_Singer generates audio delayed by +300 ms, THE Scoring_Engine SHALL produce rhythm_score < 60 AND pitch_score ≥ 90
11. THE Synthetic_Singer SHALL generate audio with 6 Hz vibrato at 60 cents extent
12. WHEN Synthetic_Singer generates vibrato audio, THE Scoring_Engine SHALL set vibrato=True and produce stability_score ≥ 90
13. THE Synthetic_Singer SHALL generate audio with aperiodic ±60 cent drift
14. WHEN Synthetic_Singer generates drift audio, THE Scoring_Engine SHALL set vibrato=False and produce stability_score < 50
15. FOR ALL chart note types (`:`, `*`, `F`, `R`, `G`), THE System SHALL apply correct scoring rules in synthetic tests
16. WHEN the input is silence, THE Scoring_Engine SHALL produce total_score ≈ 0 and coverage ≈ 0 without raising an exception
17. WHEN the input is white noise, THE Voicing_Gate SHALL reject substantially all frames and THE Scoring_Engine SHALL produce total_score ≈ 0 without raising an exception

### Requirement 25: Technology Stack

**User Story:** As a developer, I want a consistent, well-supported technology stack for maintainability.

#### Acceptance Criteria

1. THE System SHALL run on Python 3.11–3.13. Python 3.13 is the verified reference version; newer versions are excluded because the audio and ML dependency stack has not been validated on them
2. THE System SHALL use PySide6 for all user interface components
3. THE System SHALL use sounddevice (PortAudio) for audio I/O
4. THE System SHALL use soundfile for audio file reading
5. THE System SHALL use numpy and scipy for numerical processing
6. THE System SHALL use swiftf0_onnx as the default real-time pitch backend and librosa (pyin) for offline analysis. THE System SHALL treat aubio as an OPTIONAL benchmark-only backend: when aubio is not installed, THE Pitch_Engine SHALL log its absence and exclude it from benchmark runs without failing
7. THE System SHALL use librosa for offline pitch analysis
8. THE System SHALL use onnxruntime for neural network pitch backends
9. THE System SHALL use pyyaml for configuration file parsing
10. THE System SHALL use sqlite3 (standard library) for results storage
11. THE System SHALL use pytest for all test execution

### Requirement 26: Latency Budget

**User Story:** As a user, I want imperceptible delay between singing and visual feedback, so that I can perform naturally.

#### Acceptance Criteria

1. THE System SHALL achieve end-to-end latency (microphone capture to pixel on screen) with p50 < 60 milliseconds
2. THE System SHALL achieve end-to-end latency with p99 < 90 milliseconds
3. THE System SHALL measure latency using physical recording (external camera capturing both audio onset and screen response) not paper calculations
4. THE System SHALL document measured latency in README with measurement methodology

### Requirement 27: Xrun Prevention

**User Story:** As a user, I want glitch-free recording, so that scoring is not affected by technical dropouts.

#### Acceptance Criteria

1. THE System SHALL complete a 4-minute performance with zero xruns (buffer overruns or underruns) on the target hardware configuration
2. IF an xrun is detected, THEN THE System SHALL log it with timestamp and continue without crashing
3. THE System SHALL display xrun count in a debug panel when enabled

## Non-Goals (out of scope for MVP)

The following are explicitly out of scope. Do not implement, design for, or add tasks for them:

- Source separation (Demucs or any equivalent)
- Speech recognition / lyric alignment (Whisper, WhisperX)
- Automatic singing transcription or chart generation (SOME, ROSVOT)
- Any LLM in the scoring path
- Training any machine learning model
- Network features, accounts, leaderboards, cloud sync
- Onset error measurement (`onset_error_ms`): deferred. It feeds no score, and it
  is fully recomputable offline from the stored raw WAV plus the chart, so nothing
  is lost by deferring it. When implemented it MUST be a separate OnsetDetector
  pass over the audio buffer, never raw audio passed into the Scoring_Engine.
