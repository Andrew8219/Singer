# Implementation Plan: Singer MVP Engine

## Overview

Singer is a desktop application for real-time vocal performance evaluation. This plan implements a complete karaoke scoring system with multi-dimensional feedback (pitch accuracy, rhythm, duration, stability). All processing occurs locally using Python 3.11+, PySide6 for UI, and various audio/DSP libraries.

The implementation follows a strict order where each module is built with tests before proceeding to dependent modules. Critical checkpoints ensure synchronization accuracy before proceeding to real-time components.

## Tasks

- [x] 1. Project scaffold and configuration infrastructure
  - Create project structure: singer/ with subpackages (chart/, audio/, pitch/, scoring/, storage/, ui/, config/)
  - Write pyproject.toml with dependencies: PySide6, sounddevice, soundfile, numpy, scipy, aubio, librosa, onnxruntime, pyyaml, pytest, hypothesis
  - Create config/default.yaml with all parameters from design (voicing, alignment, scoring weights, etc.)
  - Create config/devices.yaml template for device calibration storage
  - Set up pytest configuration with property-based test markers
  - Create .gitignore for __pycache__, *.pyc, .pytest_cache, venv/, *.npz traces
  - _Requirements: 25 (Technology Stack), 19 (Configuration Externalization)_

- [x] 2. Chart parsing module with UltraStar format support
  - [x] 2.1 Implement core data models in chart/model.py
    - Create NoteType enum (NORMAL, GOLDEN, RAP, GOLDEN_RAP, FREESTYLE)
    - Create Note dataclass with all fields: type, start_beat, length_beats, pitch, text, computed fields (start_ms, end_ms, midi, is_scored, is_pitched, weight)
    - Create Phrase dataclass with notes list and time boundaries
    - Create Chart dataclass with metadata, phrases, timing parameters, and beat_to_ms method
    - _Requirements: 1.1, 1.2, 1.7-1.11_
  
  - [x] 2.2 Implement UltraStar parser in chart/ultrastar.py
    - Implement encoding detection: try #ENCODING header, then UTF-8, CP1252, CP1251
    - Parse BPM with comma normalization (replace ',' with '.')
    - Compute beat_ms = 60000 / (BPM × 4) accounting for implicit ×4 multiplier
    - Parse note lines: extract type, start_beat, length_beats, pitch (preserve text with spaces)
    - Convert pitch to MIDI: midi = pitch + 60
    - Convert beats to milliseconds using GAP and beat_ms
    - Handle all note types with correct flags: is_scored, is_pitched, weight
    - Detect and reject #RELATIVE:YES with RelativeModeUnsupported exception
    - Log warnings for P2/P3 player markers and ignore those notes
    - Parse all optional headers: #VIDEO, #COVER, #LANGUAGE, #YEAR, etc.
    - When #START or #END headers are present, store them as playback region boundaries without shifting note timings (Req 1.20)
    - When more than one #BPM header is present, log a warning naming the unsupported feature and use the first #BPM value (Req 1.21)
    - Compute chart content hash for deduplication
    - _Requirements: 1.1-1.22_
  
  - [x]* 2.3 Implement UltraStar pretty printer in chart/printer.py
    - Format Chart back to valid .txt format
    - Preserve all headers and note formatting
    - **Property 1: Round-trip serialization**
    - **Validates: Requirements 1.19**
  
  - [x] 2.4 Write property-based tests for chart module
    - **Property 1**: parse(format(chart)) == chart for arbitrary charts
    - **Property 2**: beat_to_ms(ms_to_beat(x)) ≈ x within floating-point tolerance
    - **Property 3**: All note type symbols map to correct is_scored/is_pitched/weight
    - Generate test data: random BPM (60-300), GAP (0-10000), note types, special characters in text
    - Test encoding detection with files in UTF-8, CP1252, CP1251
    - Test #RELATIVE:YES rejection
    - Test edge cases: empty text, multi-space syllables, missing optional headers
    - Validate against ≥50 real UltraStar charts from community
    - _Requirements: 1.1-1.19_

- [x] 3. Chart visualizer without microphone (CHECKPOINT)
  - [x] 3.1 Implement audio player in audio/player.py
    - Create AudioPlayer class with soundfile loading and sounddevice output
    - Implement unified song_time timeline (position_ms property as master clock)
    - Support play/pause/stop with position seeking
    - Handle audio resampling if file sample rate ≠ device sample rate
    - _Requirements: 2.1, 2.4, 3.10_
  
  - [x] 3.2 Implement piano roll widget in ui/pianoroll.py
    - Create custom QWidget with paintEvent override
    - Render horizontal time axis (4-second window, current position at 1/3 width)
    - Render reference notes as rectangles positioned by MIDI pitch
    - Draw vertical cursor synchronized to song_time
    - Highlight current syllable text
    - Update at 60 Hz via QTimer
    - _Requirements: 2.1-2.4_
  
  - [x] 3.3 Create main window in ui/main_window.py
    - File menu: Open Chart, Open Audio
    - Load chart using UltraStar parser
    - Load audio using AudioPlayer
    - Embed PianoRoll widget
    - Playback controls: play, pause, stop, seek
    - _Requirements: 2.1-2.4_
  
  - [x] 3.4 Verify synchronization accuracy
    - Visual test: notes align with audio events within 50ms human perception threshold
    - Test with multiple songs of varying BPM and GAP values
    - Fix any timing drift or offset issues NOW (before microphone complexity)
    - Document synchronization validation in test report
    - **CRITICAL: Do not proceed until synchronization is perfect on sight and hearing**
    - _Requirements: 2.4_

- [x] 4. Checkpoint - Ensure synchronization is verified, ask user to confirm

- [x] 5. Audio input capture with ring buffer
  - [x] 5.1 Implement lock-free ring buffer in audio/ringbuffer.py
    - Pre-allocate numpy buffer (capacity ≥ 2 seconds at sample rate)
    - Implement lock-free write (audio callback thread)
    - Implement non-blocking read (worker thread)
    - Track available samples with atomic counter
    - **Zero memory allocation in write path**
    - _Requirements: 3.1-3.10_
  
  - [x] 5.2 Implement audio input stream in audio/input.py
    - Create InputStream class with sounddevice configuration
    - Configure: native device sample rate, blocksize=256, channels=1, dtype=float32, latency='low'
    - Implement minimal audio callback: copy to ring buffer ONLY (no logging, no allocation, no locks except ring buffer)
    - Create worker thread that reads from ring buffer
    - Implement xrun detection and logging
    - Handle blocksize escalation to 512 if xruns detected
    - Worker thread resamples to 16kHz for pitch backends (not in callback)
    - _Requirements: 3.1-3.9_
  
  - [x] 5.3 Implement leakage detector in audio/calibration.py
    - Generate 1-second test tone (440 Hz, -20 dB)
    - Play tone through output while recording microphone
    - Measure RMS level on input during playback
    - Compare to leakage_threshold_db from config
    - Display blocking warning if threshold exceeded: "Sound leakage detected. Use headphones or the system will score the original singer, not you."
    - _Requirements: 4.1-4.4_
  
  - [x]* 5.4 Write tests for audio input module
    - Test ring buffer: write/read cycles, overflow handling, available counter
    - Test worker thread reads without blocking
    - Test xrun detection triggers blocksize change
    - Simulate leakage detection threshold crossing
    - **Property 4**: Verify song_time_ms monotonically increases after latency compensation
    - _Requirements: 3.1-3.10, 4.1-4.4_

- [x] 6. Input latency calibration
  - [x] 6.1 Implement loopback calibration in audio/calibration.py
    - Generate sequence of 20 short clicks (1000 Hz tone, 20ms duration)
    - Play clicks with known timestamps (1-second spacing)
    - Record microphone input throughout playback
    - Detect clicks in recording using cross-correlation with template
    - Compute delays: detected_time - sent_time for each click
    - Calculate input_latency_ms = median(delays)
    - Save to config/devices.yaml with device ID, timestamp
    - Return CalibrationResult with p50, p99, std statistics
    - _Requirements: 5.1-5.5_
  
  - [x] 6.2 Add calibration dialog to UI
    - Create calibration wizard in ui/main_window.py
    - Prompt on first run or when device uncalibrated
    - Instructions: "Place microphone near speaker or use loopback cable"
    - Show progress during click sequence
    - Display measured latency and save to config
    - _Requirements: 5.1-5.5_
  
  - [x]* 6.3 Write calibration tests
    - Test click generation produces correct frequency and duration
    - Test cross-correlation detects clicks at known positions
    - Test median delay computation
    - Document physical validation procedure in README: use external camera to measure screen response latency
    - _Requirements: 5.1-5.5, 26.1-26.4_

- [x] 7. Pitch detection engine with unified backend interface
  - [x] 7.1 Define pitch backend protocol in pitch/base.py
    - Create PitchFrame dataclass: song_time_ms, f0_hz, confidence, rms_db, voiced
    - Create PitchBackend Protocol with properties: name, sample_rate, hop_ms, context_ms, realtime_capable
    - Define methods: reset(), process(block, t0_ms) -> list[PitchFrame]
    - _Requirements: 6.1-6.3_
  
  - [x] 7.2 Implement pitch backend  **(ОТКЛОНЕНИЕ ОТ СПЕКИ, решение пользователя)**
    - Спека требовала `pitch/backend_aubio.py`. aubio не собирается на Windows /
      Python 3.13-3.14, поэтому вместо него написан собственный YIN:
      `pitch/backend_yin.py` (`name = "yin"`, без внешних зависимостей).
    - aubio сохранён как один из бэкендов бенчмарка (`backend_extra.AubioBackend`,
      `name = "aubio_yinfft"`) и вынесен в optional-dependencies `benchmark`.
    - Initialize aubio.pitch with yinfft method, buffer_size and hop_size from config (pitch.aubio_buffer_size, pitch.aubio_hop_size)
    - Set sample_rate, hop_ms, context_ms from config
    - Implement process() to extract f0_hz, confidence, compute rms_db
    - Mark realtime_capable=True
    - _Requirements: 6.4_
  
  - [x] 7.3 Implement voicing gate in pitch/postprocess.py
    - Create VoicingGate class with adaptive noise floor (voicing.noise_floor_percentile over voicing.noise_floor_window_s from config)
    - Mark frame invalid if: confidence < voicing.min_confidence, rms_db < noise_floor + voicing.min_snr_db, f0_hz outside [voicing.f0_min_hz, voicing.f0_max_hz]
    - Skip first voicing.attack_skip_ms after onset
    - Set voiced=False for invalid frames
    - **Property 12**: Verify all threshold conditions correctly reject frames
    - **Validates: Requirements 7.1-7.6**
    - _Requirements: 7.1-7.6_
  
  - [x] 7.4 Implement octave corrector in pitch/postprocess.py
    - Detect frames where |midi[i] - median(midi[i-2:i+3])| ∈ [11.0, 13.0] semitones
    - Verify deviation duration < 60ms
    - Correct by ±12 semitones to minimize deviation
    - Log correction count per backend for diagnostics
    - **Property 6**: Verify smooth sequences remain unchanged, octave jumps are corrected
    - **Validates: Requirements 8.1-8.4**
    - _Requirements: 8.1-8.4_
  
  - [x]* 7.5 Write pitch engine tests
    - Test PitchBackend protocol compliance for Aubio
    - Test voicing gate at threshold boundaries (confidence, SNR, f0 range)
    - Test octave correction on synthetic sequences with jumps
    - Test attack skip period exclusion
    - **Property 5**: Verify backend-agnostic postprocessing produces consistent PitchFrame structure
    - **Property 6**: Verify octave correction preserves valid data
    - **Property 12**: Verify voicing gate threshold consistency
    - _Requirements: 6.1-6.10, 7.1-7.6, 8.1-8.4_

- [x] 8. Synthetic test data generation and pitch backend benchmarking
  - [x] 8.1 Implement synthetic audio generator in tests/fixtures/synth/
    - Generate formant-synthesized tones at specified f0 (not pure sine waves)
    - Generate sustained tones (80-800 Hz range)
    - Generate linear and exponential frequency sweeps
    - Generate vibrato signals (4-7 Hz rate, 20-150 cents extent)
    - Generate glissandi between notes
    - Add calibrated noise at SNR levels: 30, 20, 10, 5 dB
    - Create SyntheticSinger class that generates audio from Chart with controllable imperfections
    - _Requirements: 10.1-10.2, 24.1-24.15_
  
  - [x] 8.2 Implement additional pitch backends
    - Implement pYIN backend in pitch/backend_pyin.py using librosa.pyin (offline only, realtime_capable=False)
    - Implement ONNX base class in pitch/backend_onnx.py with model download logic
    - Implement SwiftF0 backend in pitch/backend_swiftf0.py with ONNX Runtime
    - Implement RMVPE backend in pitch/backend_rmvpe.py with download from URL in config and only after explicit user confirmation (Req 6.6)
    - _Requirements: 6.4-6.9_
  
  - [x] 8.3 Implement pitch benchmark suite in pitch/benchmark.py
    - Compute Raw Pitch Accuracy (RPA): fraction of voiced frames with <50 cent error
    - Compute Raw Chroma Accuracy (RCA): frames with <50 cent error mod 1200 cents
    - Compute Voicing Decision Error (VDE): voiced/unvoiced misclassification rate
    - Compute octave error rate: frames with error ∈ [1100, 1300] cents
    - Measure inference latency: p50 and p99 per frame (separate from context_ms)
    - Test on synthetic data; additionally on public datasets (MIR-1K, MDB-stem-synth, PTDB-TUG) when present at the configured path (Req 10.9)
    - Generate comparison tables and F0 trace plots
    - Save results to benchmarks/<timestamp>/
    - Backends that are not installed are marked as skipped in benchmark report; run does not abort
    - _Requirements: 10.3-10.9_
  
  - [x] 8.4 Select primary pitch backend based on benchmark results
    - **РЕШЕНИЕ: `pitch.backend = yin`** (подтверждено пользователем 2026-09-08).
      Запасной — `swiftf0_onnx`.
    - Решение принято НЕ по weighted_score бенчмарка. Первые два прогона были
      негодны, и оба это признано явно:
      1. `20260908-031629` — в эталоне 31000 voiced и 0 unvoiced кадров, то
         есть VDE (вес 10, самый большой член score) не мог штрафовать ложные
         срабатывания. Исправлено семейством `note_phrases` в synth.py.
      2. `20260908-033318` — набор почти целиком из ЧИСТЫХ СИНУСОИД, а это
         сигнал вне обучающего распределения нейросетевых бэкендов. Он
         систематически льстит DSP-методу и штрафует swiftf0.
    - Опорный замер: `tools/diag_timbre.py`, 33 замера (80..1000 Гц x
      {синус, пила, гласная}), порог тот же, что у RPA — 50 центов:
      | тембр | swiftf0_onnx | yin |
      |---|---|---|
      | синус | 7/11 | 11/11 |
      | пила | 10/11 | 11/11 |
      | гласная | 10/11 | 11/11 |
      У yin ошибка <= 5 центов во всех 33 замерах.
    - Решающий довод против swiftf0_onnx — не счёт, а ХАРАКТЕР отказа:
      уверенные октавные срывы, меняющие направление с тембром (120 Гц синус —
      октава вниз при confidence 0.887; 800 Гц пила — октава вверх, +1171
      цент). Октава с confidence ~1.0 проходит VoicingGate и не чинится
      OctaveCorrector: его окно `max_lookahead_frames = 2`, а срыв держится
      всю ноту.
    - Что у swiftf0_onnx честно лучше и почему он остаётся в коде: устойчивость
      к шуму (5.1% октавных при SNR 5 дБ против 47.6% у yin) и латентность
      (p99 5.11 против 8.31 мс/с). Кандидат на будущий гибрид.
    - Известная слабость выбранного yin: октавные срывы при SNR 5 дБ (47.6%
      кадров). Предсказуема и локализована; адресуется задачей 10.
    - _Requirements: 10.3-10.9_

- [x] 9. Checkpoint - Review pitch backend benchmark results with user
    - Пройден: результаты разобраны с пользователем, решение 8.4 принято им.
    - ОСТАЁТСЯ ДОЛГ (не блокирует задачу 10, но должен быть закрыт до
      финальных замеров задачи 17): набор фикстур всё ещё почти целиком из
      чистых синусоид. Нужны гармонически богатые семейства (пила + форманты),
      и перепрогон бенчмарка одной командой в venv, где установлен librosa —
      в прогоне 033318 он пропущен с `No module named 'librosa'`, то есть
      прогоны сделаны разными интерпретаторами и несравнимы между собой.

- [x] 10. Phrase-level octave normalization
  - [x] 10.1 Implement octave normalizer in scoring/transpose.py
    - For each phrase, evaluate candidate offsets k ∈ {-24, -12, 0, +12, +24}
    - Compute cost[k] = median(|midi_actual - (midi_expected + k)|) over phrase frames
    - Select k_best = argmin(cost)
    - Apply hysteresis: only change k if cost[k_new] < cost[k_prev] - hysteresis_semitones
    - Record melodic_accuracy (after k) and absolute_offset (k value)
    - **Do NOT normalize non-octave intervals** (e.g., +5, +7 semitones)
    - **Property 8**: Verify selected offset minimizes error
    - **Validates: Requirements 12.1-12.6**
    - _Requirements: 12.1-12.6_
  
  - [x]* 10.2 Write octave normalization tests
    - Test with phrases sung at various octave shifts (-24, -12, +12, +24)
    - Verify hysteresis prevents oscillation between adjacent phrases
    - Verify non-octave transpositions (perfect fourth +5, perfect fifth +7) are NOT forgiven
    - **Property 8**: Verify offset selection minimizes median error
    - _Requirements: 12.1-12.6_
    - ДОПОЛНЕНИЕ К СПЕКЕ по решению пользователя: введён порог
      transpose.accept_max_semitones = 1.5. k != 0 принимается, только если
      cost[k] <= порога. Без него argmin на квинте (+7) выбирает +12, потому что
      |7-12| = 5 меньше |7-0| = 7, и Req 12.6 нарушается по смыслу при формально
      выполненном Req 12.3. Значение 1.5, а не 1.0: остаток после лучшей октавы
      равен расстоянию интервала до ближайшего кратного 12, поэтому 1.5 режет
      кварту, квинту, тритон и малую септиму, но не наказывает певца, который
      честно поёт октавой ниже с неряшливостью до 150 центов. Цена ошибок
      несимметрична: ложно отвергнутая октава даёт ~1200 центов на каждой ноте и
      ноль за песню. Значение выбрано рассуждением, не замером — ОТКРЫТЫЙ ПУНКТ
      до задачи 15.
    - Пустая фраза (нет валидных кадров): k = None и melodic_accuracy = None в
      результате, но состояние гистерезиса НЕ трогается — k_prev переносится от
      последней фразы с кадрами. Пустые фразы прозрачны для состояния.
    - Найдено и исправлено при ревью: ворота accept_max обходились гистерезисом.
      После фразы с честной октавой фраза, спетая квинтой, удерживала k = +12 с
      остатком 5 полутонов — ровно то, что ворота должны предотвращать. Ворота
      теперь применяются и к удержанному k. Причина, по которой тесты этого не
      видели: все многофразовые тесты отключали ворота (accept_max = 100), а все
      тесты ворот были однофразовыми, поэтому взаимодействие не проверял никто.
    - Поля провенанса k_argmin и octave_rejected добавлены, чтобы по данным
      различать "спел ровно, k=0" и "спел квинту, октава отклонена".


- [x] 11. Note alignment without global DTW
  - [x] 11.1 Implement note aligner in scoring/align.py
    - For each note, define search window [t0 - tol_pre, t1 + tol_post]
    - Collect all voiced frames in window
    - Compute pitch error in cents for each frame relative to expected f0
    - Count valid frames (error ≤ tolerance) within note span [t0, t1]
    - Calculate occupancy = valid_frames_in_note_span / expected_frames
    - Calculate coverage = voiced_frames_in_window / expected_frames
    - Return NoteAlignment with frames, valid_frames, occupancy, coverage
    - When coverage < alignment.missed_note_coverage from Config_Store, mark the note as missed (assign minimum scores for all dimensions, exclude pitch error from intonation statistics) per Req 11.6
    - **NO global DTW** - respect absolute timeline
    - Accept k_phrase as mandatory parameter; calling with octave_offset=0 by default is forbidden
    - **Property 7**: Verify occupancy ≤ coverage and both ∈ [0.0, 1.0]
    - **Validates: Requirements 11.1-11.5**
    - _Requirements: 11.1-11.6_
  
  - [x]* 11.2 Write alignment tests
    - Test occupancy/coverage with no frames, partial coverage, full coverage, frames outside window
    - Verify no global DTW is applied
    - Test search window boundaries
    - **Property 7**: Verify occupancy/coverage bounds and relationship
    - _Requirements: 11.1-11.5_
    - Property 7 разрешена по решению пользователя: обе величины зажимаются в
      [0, 1], сырые счётчики (n_valid_in_span, n_voiced_in_window,
      expected_frame_count) сохраняются рядом. Причина: числитель coverage
      считается по ОКНУ, а знаменатель по длительности ноты, поэтому у слога в
      100 мс сырое отношение доходит до 4.0 — это свойство окна, не пения.
    - k_phrase сделан обязательным параметром без значения по умолчанию;
      hop_ms тоже параметр, а не константа 10.0 (у yin 10 мс, у swiftf0 16 мс).
    - Отсутствие DTW проверяется следствием: сдвиг исполнения на 200 мс обязан
      УРОНИТЬ occupancy.


- [x] 12. Multi-dimensional note scoring system
  - [x] 12.1 Implement vibrato detector in scoring/vibrato.py
    - Detrend F0 by subtracting 150ms rolling median
    - Compute power spectrum of residual in [4.0, 8.0] Hz range
    - Detect vibrato if: peak prominence ≥ 0.6 × total energy, extent ∈ [20, 150] cents, ≥2 periods
    - Extract vibrato component for subtraction before stability calculation
    - Return VibratoResult with detected flag, rate_hz, extent_cents, component
    - **Property 13**: Verify detection at threshold boundaries
    - **Validates: Requirements 16.1-16.6**
    - _Requirements: 16.1-16.6_
    - ОТКЛОНЕНИЕ ОТ Req 16.2, одобрено пользователем 2026-09-09: отдельный этап
      детренда скользящей медианой убран — медиана 150 мс вычитала часть
      самого вибрато (ошибка от −71% на 4 Гц до +26% на 8 Гц; на 4 Гц
      60 центов читались как ~18 и проваливались ниже extent_min).
      Вместо этого тренд подгоняется вместе с синусоидой одной МНК-системой
      [1, t, t², sin, cos] на сырых центах; компонента для вычитания —
      только синусоида, без тренда. На чистом синтетическом вибрато ошибка
      0.00% на 4.0–8.0 Гц. Ключ `vibrato.detrend_window_ms` удалён из
      конфига (Req 16.2 в requirements.md помечен как замещённое).
    - ТРЕТЬЕ УТОЧНЕНИЕ К ТРЕБОВАНИЮ 16 (метрика ворот Req 16.4 — частный R²,
      а не полный; видно на приёмке): R² = 1 − SSE(тренд + синусоида) /
      SSE(только тренд); частота выбирается по его максимуму, порог 0.6
      без изменений. Полный R² засчитывал тренду работу вибрато (ступенька
      ±35 центов давала 0.78 и ложно детектировалась); вариант «синусоида
      против дисперсии сырых» карал дрейф (вибрато на уводе 80 центов/с
      давало −1.45 и пропускалось). Восемь эталонных сигналов с ожидаемыми
      вердиктами — в test_partial_r2_gate_verdicts (оба случая «вибрато +
      дрейф» обязательны: их нет ни в одном другом тесте).
  
  - [x] 12.2 Implement note scorer in scoring/note_score.py
    - **Pitch score**: median_error via c50 curve from config: 100 / (1 + (E/scoring.pitch_c50_cents)²)
    - Record signed_error for sharp/flat bias detection
    - **Rhythm score**: 100 × occupancy^scoring.rhythm_gamma from config
    - Set onset_error_ms=None for all notes (deferred post-MVP, Req 14.3; column stays nullable)
    - **Duration score**: actual vs expected with dead zone ±scoring.duration_tolerance from config, penalty via scoring.duration_d50
    - **Stability score**: std(detrended residual after vibrato removal) via s50 curve from config (scoring.stability_s50_cents)
    - Set pitch_score=None for rap notes, stability_score=None for notes shorter than scoring.stability_min_note_ms from config
    - Combine dimensions with weighted average from config (scoring.weights) and weight renormalization
    - **Property 9**: Verify renormalization when dimensions are None
    - **Validates: Requirements 13.1-18.5**
    - _Requirements: 13.1-18.5_
  
  - [x] 12.3 Implement score aggregator in scoring/aggregate.py
    - Aggregate note scores to phrase scores using weighted mean
    - Compute note weights: duration_ms × type_weight (golden_weight for GOLDEN/GOLDEN_RAP)
    - Aggregate phrases to performance score
    - Renormalize dimension weights when dimensions unavailable
    - Never substitute 0 for None values
    - Return PerformanceScore with all aggregates and details
    - **Property 9**: Verify weight renormalization fairness
    - **Property 15**: Verify golden note weights
    - **Validates: Requirements 18.1-18.5**
    - _Requirements: 18.1-18.5_
  
  - [x]* 12.4 Write scoring module tests
    - Test each dimension score function at reference points (0 cents → 100, 40 cents → 50, etc.)
    - Test vibrato detection with synthetic signals at boundary conditions
    - Test weight renormalization with various None patterns
    - Test golden note weight multiplication
    - **Property 9**: Weight renormalization fairness
    - **Property 13**: Vibrato detection sensitivity
    - **Property 15**: Golden note weights
    - _Requirements: 13.1-18.5_
    - Вопрос A (частотное разрешение вибрато) и вопрос B (что такое
      выраженность пика) решены одним приёмом: подгон синусоиды по МНК на
      сетке 4.0-8.0 Гц. Частота не квантуется бинами БПФ, выраженность — доля
      объяснённой энергии R^2 в [0, 1], а сама подогнанная синусоида и есть
      компонента для вычитания по Req 16.5. vibrato.min_note_ms оставлен 300:
      критерий "не менее min_periods периодов" сам отсекает низкие частоты на
      коротких нотах.
    - Замер: LSQ даёт rate 4.95 при истинных 5.0 и R^2 около 0.89 на 300, 500 и
      800 мс; шум даёт 0.035, плавный увод 0.05-0.19. Отвергнутый вариант
      "энергия полосы / полная" давал 0.285 на настоящем вибрато в 300 мс, то
      есть порог 0.6 пропустил бы его.
    - ОТКЛОНЕНИЕ ОТ Req 16.2, одобрено пользователем 2026-09-09: этап
      вычитания скользящей медианы 150 мс убран из detect_vibrato — окно
      сопоставимо с периодом вибрато и вычитало часть самого вибрато
      (ошибка размаха от −71% на 4 Гц до +26% на 8 Гц). Тренд подгоняется
      вместе с синусоидой одной МНК-системой [1, t, t², sin, cos] на сырых
      центах; R² меряет вклад только синусоиды относительно дисперсии сырых
      центов; компонента для вычитания — только синусоида. На чистом
      синтетическом вибрато ошибка 0.00% на 4.0–8.0 Гц. Ключ
      `vibrato.detrend_window_ms` удалён из конфига (Req 16.2 в
      requirements.md помечен как замещённое).
    - Req 11.6 уточнён при ревью: пропущенная нота получает минимальную оценку
      только по ПРИМЕНИМЫМ измерениям. У рэпа pitch_score остаётся None, у ноты
      короче stability_min_note_ms stability_score остаётся None, а
      median_err_cents у пропущенной ноты None, а не 0.0 — ноль там читался бы
      как безупречная интонация и тянул бы вниз любое последующее усреднение.


- [x] 13. Data persistence and trace storage
   - [x] 13.1 Implement SQLite schema in storage/db.py
    - Create takes table: id, chart_hash, song_title, artist, started_at, backend, config_hash, engine_version, input_device, measured_latency_ms, aggregate scores, trace_path, audio_path
    - Create note_scores table: take_id, note_index, note identity, dimension scores, metrics, vibrato info, diagnostics
    - Create indices: chart_hash, started_at, total_score
    - Implement insert/query methods
    - _Requirements: 21.1-21.4_
  
  - [x] 13.2 Implement trace file storage in storage/traces.py
    - Save NPZ with arrays: f0_hz (float16), confidence (uint8), rms_db (float16), voiced (bool), timestamps_ms (float32)
    - Include metadata: backend, hop_ms, sample_rate, chart_hash, config_hash
    - Save raw mono WAV (16kHz float32) when storage.keep_audio=true
    - Implement load methods for reprocessing
    - **Property 10**: Verify round-trip preserves all values within precision
    - **Validates: Requirements 20.1-20.4**
    - _Requirements: 20.1-20.4_
  
  - [x] 13.3 Implement config hash computation in config/store.py
    - Hash all scoring parameters for provenance
    - SHA256 of YAML dump, truncate to 16 chars
    - Ensure identical configs produce identical hashes
    - Ensure any parameter change produces different hash
    - **Property 14**: Verify hash uniqueness for config variations
    - **Validates: Requirements 20.3-20.4**
    - _Requirements: 19.1-19.4, 20.3-20.4_
  
  - [x]* 13.4 Write storage tests
    - Test database insert/query operations
    - Test trace file save/load with edge cases (f0=0, confidence extremes, rms=-∞)
    - Test config hash changes on parameter modifications
    - **Property 10**: Trace file round-trip fidelity
    - **Property 14**: Config hash provenance
    - _Requirements: 20.1-20.4, 21.1-21.4_

- [x] 14. Real-time visualization and results display
  - [x] 14.1 Implement display-only smoothing in ui/smoothing.py
    - Apply 5-frame median filter to F0 for rendering ONLY
    - Create strict module boundary: scoring code cannot access smoothed data
    - Add test verifying separation: synthetic rapid pitch changes receive appropriate scoring penalties
    - _Requirements: 9.1-9.4_
  
  - [x] 14.2 Enhance piano roll with live F0 overlay
    - Render performed F0 as continuous line over reference notes
    - Color by pitch error: green (<20 cents), yellow (20-50 cents), red (≥50 cents)
    - Apply UI smoothing for display only
    - Update real-time at 60 Hz
    - Display current score with temporal smoothing to prevent jumps
    - _Requirements: 23.1-23.9_
  
  - [x] 14.3 Create results screen in ui/results.py
    - Display total score and dimension breakdown (pitch, rhythm, duration, stability)
    - Show per-phrase scores
    - Show per-note details: errors, vibrato detection, occupancy/coverage
    - Highlight systematic bias (signed_error trends)
    - Show octave offset per phrase
    - _Requirements: 21.1-21.4_
  
  - [x]* 14.4 Write UI tests
    - Test smoothing module separation from scoring
    - Test piano roll rendering with synthetic data
    - Test color coding at error thresholds
    - Verify 60 Hz update rate
    - _Requirements: 9.1-9.4, 23.1-23.9_

- [ ] 15. Integrate all components and comprehensive testing
  - [ ] 15.1 Implement end-to-end performance flow
    - Load chart and audio
    - Run leakage detection
    - Start audio input with latency compensation
    - Process pitch in worker thread with selected backend
    - Apply voicing gate and octave correction
    - Align frames to notes
    - Compute octave offset per phrase
    - Score each note (pitch, rhythm, duration, stability)
    - Detect vibrato where applicable
    - Aggregate to phrase and performance scores
    - Save to database and trace files
    - Display results
    - _Requirements: All_
  
  - [ ] 15.2 Implement SyntheticSinger test fixture
    - perfect(): generates audio matching chart exactly
    - offset_pitch(): systematic +N cents offset
    - transpose(): octave shifts (-24, -12, +12, +24 semitones)
    - delayed(): timing offset
    - vibrato(): controlled vibrato parameters
    - unstable(): aperiodic drift
    - with_noise(): calibrated SNR reduction
    - _Requirements: 24.1-24.15_
  
  - [ ] 15.3 Write synthetic performance tests
    - Perfect performance → total ≥ 95
    - +30 cents offset → pitch 55-75, rhythm ≥ 95
    - +12 semitones → total ≥ 95, octave_offset=+12
    - -24 semitones → total ≥ 95, octave_offset=-24
    - +5 semitones (perfect fourth) → pitch < 40 (not forgiven)
    - +300ms delay → rhythm < 60 AND pitch ≥ 90
    - 6Hz vibrato 60 cents → vibrato=True, stability ≥ 90
    - Aperiodic ±60 cent drift → vibrato=False, stability < 50
    - Silence → total ≈ 0, coverage ≈ 0
    - White noise → voicing gate rejects, total ≈ 0
    - Freestyle notes (F) → not scored, not in database
    - Rap notes (R) → pitch_score=None, rhythm scored
    - Golden notes (*) → weight doubled
    - _Requirements: 24.1-24.17_
  
  - [ ] 15.4 Write deterministic scoring regression tests
    - Create 5 reference tuples: (chart, WAV, expected_scores.json)
    - Process each WAV 3 times in offline mode
    - Verify bitwise-identical scores across runs
    - Use struct.pack to compare floating-point binary representations
    - **Property 11**: Deterministic scoring reproducibility
    - **Validates: Requirements 22.1-22.2**
    - _Requirements: 22.1-22.3_
  
  - [x]* 15.5 Write property-based integration tests (closed 2026-09-10)
    - **Property 4**: Timeline synchronization monotonicity — covered end-to-end
      in tests/test_properties.py on TWO backends with different hop
      (yin 10 ms, librosa_pyin reconfigured to 16 ms).
    - **Property 5**: Backend-agnostic postprocessing — same file: identical
      VoicingGate + OctaveCorrector over both backends, structure/range
      assertions.  Found a real gap: LibrosaPyinBackend lacked the protocol's
      hop_ms (fixed; ONNX base + Aubio completed too).  Guarded by
      test_all_registry_backends_satisfy_pitch_backend_protocol.
    - **Property 11**: Deterministic scoring reproducibility — 3-run AND 10-run
      (17.3 criterion) bitwise tests via struct.pack in tests/test_properties.py.
      NaN explicitly forbidden.  10/10 identical (measured 2026-09-10).
    - Other properties remain covered by their unit suites (1-3 chart, 6/12
      postprocess, 7 align, 8 transpose, 9/15 aggregate+note_score, 10 traces,
      13 vibrato, 14 config).
    - Mutations: phase-swap kills transpose test (-98.1); delayed-shifts-markup
      simulacrum gives rhythm 94.4 (test demands < baseline-10); sort-removal
      SURVIVES offline by construction — engine sorts post-corrector frames
      while gate/corrector are order-sensitive stateful filters, so reversed
      delivery yields total 0.0 and end-to-end order-invariance is a FALSE
      property (documented in test file; sort guards the future live fan-in,
      test lands with 15.1-commit-4); sine-instead-of-harmonic is VACUOUS on
      yin/pyin (both track ±2c) — 15.2 debt refined: harmonic-rich synthesis
      is needed specifically for NEURAL backends (swiftf0: 55% RPA on sines
      vs 99% on harmonic), otherwise benchmarks flatter DSP methods.
    - _Requirements: All relevant properties_

- [ ] 16. Final checkpoint - Ensure all tests pass, ask the user if questions arise

- [ ] 17. Performance validation and acceptance criteria
  - [ ] 17.1 Measure end-to-end latency
    - Physical measurement: external camera recording screen + audio onset
    - Count frames from audio to screen response: latency = frame_count/fps × 1000
    - Verify p50 < 60ms, p99 < 90ms
    - Document methodology and results in README
    - _Requirements: 26.1-26.4_
  
  - [ ] 17.2 Validate xrun-free operation
    - Run 4-minute continuous performance
    - Verify zero xruns on target hardware (Intel i7-14700KF, RTX 4070 Ti Super, 32GB RAM)
    - If xruns occur, diagnose and fix (buffer size, worker thread priority, etc.)
    - _Requirements: 27.1-27.3_
  
  - [ ] 17.3 Verify all acceptance criteria
    - Chart parser handles ≥50 real charts without exceptions
    - Chart visualizer synchronizes within 50ms perception threshold
    - Pitch backend benchmark report saved with all metrics
    - Measured latency < 90ms documented in README
    - All synthetic scenarios pass with expected scores
    - Same WAV produces identical scores across 10 runs
    - Zero xruns in 4-minute test
    - Database record + note_scores + .npz trace after performance
    - All thresholds in config/default.yaml: run grep on singer/scoring/, singer/pitch/, singer/audio/ for numeric literals other than 0, 1, 2, 100, 1200, 440, 60, 69, 12; each finding must either be moved to config or annotated with "# math constant: <explanation>"
    - _Requirements: All MVP acceptance criteria from §11.3_
  
  - [ ] 17.4 Create acceptance test report
    - Document all acceptance criteria results
    - Include benchmark comparison tables
    - Include latency measurement video/screenshots
    - Include sample performance traces
    - List any known limitations or edge cases
    - _Requirements: All MVP acceptance criteria_

## Notes

- Tasks marked with `*` are optional test tasks that may be deferred. Tasks 2.4, 15.3 and 15.4 are NOT optional: they constitute the MVP acceptance criteria referenced by task 17.3 and must pass before the MVP is considered complete.
- Session log 2026-09-28, part 6 — packaged app (exe / app), user's icon:
  * singer/paths.py: frozen app writes nothing next to the program —
    library Documents/Singer/Songs, calibration + log in ~/.singer;
    settings keys songs_dir / ultrasinger_dir (Настройки: «Папка с
    песнями», «Импорт песен (UltraSinger)»).  From source nothing moved.
    macOS bundle: config/ and tools/ in Contents/Resources.
  * singer/app.py: rotating log ~/.singer/singer.log, uncaught errors ->
    log + message box, window/taskbar icon, `--run-tool script.py` so
    Singer.exe runs tools/lyrics_chart.py for song import
    (importer.tool_command); windowed stdout/stderr reattached to pipes.
  * tools/build_exe.py: icon, assets, import tools next to the exe, no
    copy of this computer's devices.yaml, optional stacks excluded
    (librosa, onnxruntime, scipy, torch...) -> 157 MB; macOS: Info.plist
    microphone text + ad-hoc re-sign.  Built and run here: --run-tool
    (exit code, stderr, numpy, lyrics_chart --help), app start with an
    isolated profile (log, library folder), a real song and the settings
    page rendered inside Singer.exe.
  * tools/make_icon.py: user's picture -> singer/assets (png, ico, icns;
    backdrop and corners cut out).  tools/singer.iss: per-user installer
    (Inno Setup, compiled in CI).  .github/workflows/build.yml: Windows
    exe + installer + zip, macOS app zip, release on a v* tag.
    Not verified here: the CI run itself and the Mac build (no Mac).
- Session log 2026-09-28, part 5 — warm-up and self rating:
  * Warm-up (review idea 6, 7236478): Инструменты / ⚙ -> «Разминка: держи
    ноту…».  singer/warmup.py (Qt-free): round 1 locks the first steady
    note (500 ms within 60 c), rounds 2-3 a tone up / down (played first,
    mic closed); balloon fills while within the level's yellow band, slips
    < 350 ms forgiven, full at 10 s, gives up after 8 s; best time in
    settings (warmup_best_s).  Window listens like the first-start check.
  * Self rating (top-5 item 3, 8da5715): results page «А как тебе самому?»
    1-5 stars -> takes.self_rating (migrated in place);
    singer/rating_report.py + tools/rating_report.py: Spearman, mean app
    score per star, takes >= 2 bands apart, verdict.  Needs >= 8 rated
    takes; nothing is adjusted automatically — thresholds get changed
    with the user once the report has data.
- Session log 2026-09-28, part 4 — phrase practice (user: "add the ideas
  you consider good and important": review ideas 1, 4, 2):
  * results page -> «🔁 Отработать» on a problem place loops that phrase
    (singer/practice.py Qt-free, singer/ui/window/practice.py): each
    attempt from 2 s before the phrase, ends by itself after the last
    window closes (+150 ms), scored with LiveSession.stop_unsaved (76f8393;
    nothing saved), the next starts after 1.6 s; bar on the song screen:
    attempts "58 → 64 → 72", last score + critique reason, tip, tempo
    100/75/50 %, «Опорный звук», «Закончить».
  * < 100 %: the backing track cannot be slowed (scipy/soxr crash here);
    the phrase's notes play as a soft guide tone + 3-2-1 count-in from a
    second AudioPlayer (load_array), the take runs on TempoClock(seek,
    tempo, guide position) so frames land on the chart's own times —
    the scorer is unchanged.  Speakers + guide: listen first (mic off),
    then sing over the count-in only (the tone would score itself).
  * Rules (idea 2): pitch issues start at 75 % with the guide ("far" 50 %),
    timing/length issues at 100 %; 2 attempts in a row >= 80 at a slowed
    tempo -> one step faster; 3 in a row >= 85 at 100 % -> "phrase ready".
  * Tests: test_practice (11), test_practice_window (4, offscreen window +
    FakeStream + hand-moved clock).  Mutations: attempt saved, no listen
    on speakers, no adaptive tempo, tempo change without restart -> fail.
  * Not done: warm-up sustain game (idea 6), history insights (idea 3,
    waits for score calibration against the user's own ratings),
    challenges (7), interval ear training (5, deliberately left out).
- Session log 2026-09-28, part 3 — user's song-screen review: see commit
  7488455 (BPM 1500 = lyrics_chart 10 ms grid, removed from the status
  line; trail_runs; ball on its line end; 3-colour palette; idle preview;
  REC pill; phrase-end flash; ring animation; card fade-in).
- Session log 2026-09-28, part 2 — housekeeping without behaviour change:
  * All work of 09-24..09-28 committed (558a804, acc2224, 8f326f5; each
    verified green in a clean worktree: 701 / 776 passed).
  * tools/tidy.py --apply (e81394d): prompts/old images -> docs/history/,
    presentation -> docs/presentation/, obsolete tools and duplicates of
    imported mp3s -> _to_delete/ (not purged).  shot_ball/shot_live_session
    default to shots/.  Note: shot_ball's own "ball disc visible" check
    fails before and after this change (stale after the ball redesign).
  * UltraSinger (bc3304e): Singer's files for the separate checkout
    (import runner, run_ultrasinger, ctc_emissions, package markers,
    ffmpeg_helper patch) kept in tools/ultrasinger_overlay/;
    tools/setup_ultrasinger.py shows / --apply copies + git-applies
    (idempotent, conflicts reported; pinned upstream e94d942).
    run_ultrasinger.py: FFmpeg path relative, not C:\Users\Lord.
    .gitattributes: *.patch -text.
  * Import check (5dc8188): importer.ultrasinger_problem() — venv, runner
    file, ffmpeg/ffprobe (PATH or project ffmpeg-7.1-shared, prepended to
    PATH) fail at the check step with one sentence.  Mutations: each
    check removed / PATH not extended -> 1 test fails each.
  * singer/live.py: LiveSession, LiveScoreInputs, frames_to/from_array,
    score_live_inputs and the resume/drift constants moved VERBATIM out of
    engine.py (1170 -> ~690 lines; every deleted line present in live.py).
    engine.start_live imports LiveSession lazily (live imports engine).
    Callers: ui/window/live_take.py, tests/test_live_score.py.  Tests:
    782 passed.
- Session log 2026-09-28 — home screen per the user's new mockup: sidebar
  (Песни / Исполнители / Плейлисты / Избранное / Настройки, songs counter,
  «Тёмная тема» switch), header pills (headphones/speakers, output device,
  microphone, level) + «Импорт песни», search with a waveform decoration,
  tabs Все / Избранное / Недавние / Плейлисты, sorting (title, artist,
  best, recent), one row per song: cover (or a gradient with initials),
  title/artist, Минус/Плюс/Текст pills, best score, length, «▶ Минус ▾»
  (variants in the drop-down), «⋮» (favourite, playlists, lyrics, open
  folder).  Artists page (click = filter chip), playlists page (create,
  delete, click = filter), settings page (twins of the header pills, first
  setup, latency calibration).  Rows are built once per refresh and re-
  shown on filters; covers load in batches; lengths are read in a
  background thread and cached (~/.singer/durations.json).  Favourites and
  playlists: singer/library/prefs.py (~/.singer/library.json, keyed by the
  folder under Songs/).  catalog: last_played, sort_entries, artists,
  audio_of, DurationCache.  theme: DARK/LIGHT palettes, set_dark(); the
  song screen and results stay dark (fixed palette in QSS, song widgets on
  theme.DARK); accent to the mockup's aqua-green.  singer/ui/icons.py:
  painted line icons.  Tests: test_library_view (5), theme switch.
  tools/shot_home.py: songs, artists, settings, light theme.
- Session log 2026-09-27, part 5 — improvements 1, 5, 6, 7, 8 and a tidy-up
  (user: "no extra files or duplicates, strict order and harmony").
  * Tidy: tools/tidy.py — plan by default, --apply MOVES (never deletes)
    leftovers into _to_delete/, --purge deletes that folder.  Plan: task
    prompts/old reports -> docs/history/, presentation -> docs/presentation/,
    old UI screenshots -> docs/history/img/, singer/incoming/ -> incoming/
    (an mp3 already imported — same bytes in a song folder — is a
    duplicate), ffmpeg archives + empty ffmpeg-7.1/ (ffmpeg-7.1-shared/ is
    used), old logs, egg-info, caches, older benchmark runs, obsolete tools
    (batch_import, add_plus_variants, capture_live_screenshot,
    shot_lyric_lines, shot_live_panels, diag_swiftf0/timbre/latency).
    Protected: .git, .venv, tools/UltraSinger, recordings, config, song
    folders.  check_hostapi.py -> tools/diag_hostapi.py.  README: structure
    and tools tables; .gitignore: _to_delete/, incoming/, caches, archives.
  * 7: main_window.py (1977 lines) split without behaviour change into
    mixins singer/ui/window/{song_screen,devices,library,transport,
    live_take,results_flow}.py + window/support.py (helpers) +
    ui/calibration_wizard.py; MainWindow keeps __init__, menu, tick and
    re-exports the old names.  One test now patches window.support.
  * 6: live score in a separate process (engine.score_live_inputs over a
    picklable snapshot, LiveSession.live_score_inputs; the window's
    ProcessPoolExecutor, spawn; config live.score_in_process) — bitwise
    the same as in-thread (test); singer/__main__.py guarded +
    freeze_support (a spawned worker must not open a second window).
    Clock drift: the take clock follows the song clock by the MEDIAN error
    over 4 s, 25 ms deadband, <= 2 ms per 250 ms (stalls do not move it;
    tests: 0.2 % fast clock followed within the deadband, stalls -> no
    correction; mean instead of median -> stall test fails).  Pitch
    backend check on real vocals: existing record_notes.py + octave_bench.py.
  * 1: singer/library/chart_check.py (chart line text vs the words the
    recognizer heard, from "<name>.ultrasinger.bak"; ok / differs /
    unheard; on "Хватит" it flags exactly the misplaced first line and the
    English part), chart_edit.py (line edits touching only their lines:
    words, pitch, octave, move a line — clamped between neighbours, line
    breaks follow; the other variant gets the same edits; first save
    keeps .edit.bak), chart_compare.py + tools/compare_chart.py (reference
    chart, e.g. USDB: offset by onset cross-correlation, key shift,
    per-line found / right note octave-free / onset).  UI: song screen ->
    gear -> «Проверка и правка чарта» (ui/chart_tools.py: table, listen,
    line editor).  lyrics_chart report: "text_differs" with times.
  * 5: singer/audio/echo.py — two-path partitioned-block frequency-domain
    adaptive filter (16 kHz, 256-sample blocks, 256 ms tail, reference
    64 ms ahead); on "Колонки" takes the played track is removed from the
    mic before pitch.  Synthetic room: >12 dB less track, also while
    singing, voice level within 2.5 dB.  Output delay = one block rounded
    to the pitch hop; the session shifts its clock by exactly that
    (frames identical to a take without it).  config echo.*.
  * 8: first-start wizard (ui/first_run.py: level, headphones/speakers,
    mic check with level meter and heard note by the app's YIN; menu
    Инструменты -> Первая настройка…), progress line on the results page
    (catalog.take_history per song and level; song_widgets.ProgressChart),
    tools/build_exe.py (PyInstaller one-folder Singer.exe + zip;
    singer/paths.py: root = exe folder when frozen; import is not
    packaged — it needs the UltraSinger environment).
  Tests: test_tidy, test_build_exe, test_chart_tools, test_echo,
  test_first_run, + live-score process, __main__ guard, drift, history,
  progress points.  Mutation checks listed above per item.
- Session log 2026-09-27, part 4 — (1) two-row karaoke lyrics (user: "text
  visible in two rows in advance, to follow and get ready"):
  lyrics.karaoke_slots — line i lives in row i % 2, the active line is the
  first not finished (+300 ms hold), the other row shows the line after
  it; a finished line's row is refilled with the line after next, so the
  next line is readable a whole line ahead and the intro / breaks already
  show both lines.  lyrics.countdown: 3-2-1 dots before a line that
  follows a pause >= 3 s (and the first line).  PianoRoll draws both rows
  at 24 pt, one row each (shrinks, never wraps), upcoming row dimmed;
  LYRIC_STRIP_PX 140 -> 150.  lyric_lines() kept (tests) but no longer
  drawn.  (2) "Егор Натс - Хватит": the text did not match the blocks.
  Analysis against UltraSinger's ASR words: the song structure of the
  lyrics file matches the recording; the mismatches were (a) the English
  line ("One, two, three, four"): the Russian wav2vec2 vocabulary has no
  Latin letters, so those words had nothing to align and were placed by
  interpolation, blind; (b) echoes / backing vocals written in
  parentheses were charted as lead blocks.  lyrics_chart: English words
  are aligned by their sound spelled in Cyrillic (LATIN_WORDS + letter
  rules; shown as written, English syllable split), and parenthesized
  backing vocals are left out (--keep-backing keeps them).  Tests: backing
  parse, 8 spellings, 6 English syllable splits, English alignment from
  emissions; the old "LUV is unalignable" test now uses a digit.  Mutation
  checks: translit off (9 fail), backing kept (1), slot hold removed (2),
  countdown gap rule removed (2).  The user must rebuild the chart
  (lyrics_chart.py "Хватит", or --all: backing is now left out everywhere).
- Session log 2026-09-27, part 3 — difficulty levels (user-approved):
  Любитель / Хорошо пою / Профессионал, chosen on the home screen and in
  the song screen's gear menu, remembered in settings.json (new user:
  Любитель).  Professional = the base config, UNCHANGED (all older tests
  pin it; PerformanceEngine(store) without a level is Professional).  A
  level lays config/default.yaml `levels.<id>` over the base
  (singer/scoring/levels.py): amateur — pitch tolerance 150 c, pitch_curve
  0/5/10/25/50/75/100/150 c -> 100/99/95/85/67/38/13/0, duration dead zone
  35 %, stability s50 60, windows +-250 ms; good — 100 c, curve ->
  100/99/95/80/55/25/0 (to 100 c), 25 %, s50 45, +-200 ms.  Weights and
  octave forgiveness identical on all levels.  New score_note(pitch_curve=)
  (piecewise linear; None keeps the Lorentzian).  Why: at 50 c a note held
  60-70 c off scored 0 in every dimension, like silence (user); on amateur
  it now keeps time and length and loses pitch (70 c off: pro 0, good ~70,
  amateur ~77).  The take's level is stored (takes.level; old databases
  get the column, their takes = pro); records per level (best_scores(db,
  level)); engine config_hash covers the effective config.  Roll colour
  bands per level (display only): green/yellow/ball 30/100/30,
  25/75/25, 20/50/20.  Critique wording per level (bias 35/25/15 c,
  tolerance words).  Tests: test_levels.py (8), level switch UI test.
  Mutation checks: overlay no-op, level not stored, records ignoring level,
  bands ignored, engine ignoring level -> tests fail.
- Session log 2026-09-27, part 2 — UI stage 3: results after the song.
  The take finishes by itself (critique.take_should_finish: track end, or
  4 s after the last scored note; never in the first 3 s of a take) and
  the new ResultsPage (singer/ui/results_page.py, stack index 2) opens
  instead of the old message box: score ring, grade, the four dimensions,
  best score / "new record", speakers note, a phrase strip coloured by
  phrase score (click = sing from there), "what went well", "what to work
  on", and up to 6 problem places with the reason and a "Перепеть" button
  (seek 3 s before the phrase and start a take; notes before it are not
  traversed, so they are not scored).  The old tables stay behind
  "Таблица нот".  Words come from singer/scoring/critique.py (Qt-free):
  nothing re-scored, only NoteScore/NoteAlignment/PhraseScore read and
  ranked by lost weighted points.  Reasons per phrase, in order: not heard
  / late entry, far off (voice present but beyond the aligner's 50-cent
  tolerance — the scorer gives those 0 like silence; the critique measures
  the voiced frames to say how far), flat / sharp (median >= 25 c, worst
  word named), melody wandering, unstable, short / long notes, off the
  note times.  A phrase is a problem below 70 OR with pitch < 60 (a
  45-cent-flat phrase keeps ~77 on time and length).  General tips: many
  missed notes, far-off notes, overall bias, flat high notes, cut phrase
  endings, late entries, octave shift (not penalised).  Tests:
  test_critique.py (13, incl. real-engine flat and far-off singers),
  test_results_page.py (2).  Mutation checks: far rule off, pitch-weak
  qualification off, missed threshold 0.9 -> tests fail.
  tools/shot_results.py: offscreen PNG with an invented take.
  Observation for the user (not changed, a scoring decision): a note sung
  > 50 c off for its whole length scores 0, exactly like silence.
- Session log 2026-09-27 — "Текущая нота" read one octave too high against
  an online tuner (G#2 sung, card said G#3; F#2/F#3, A2/A3, B4/B5).  The
  card showed the ball's FOLDED pitch (display fold 21B moves an
  octave-low voice up to the chart's octave).  PianoRoll.readout() now
  returns the real sung midi; the cents stay the ball's (folded — an
  octave is not an error; scoring forgives it per phrase too).  Test
  test_readout_matches_the_ball: sung 57.3 for a raw A3+30c under an A4
  note (was 69.3).
- Session log 2026-09-26, part 2 — audit after stage 2 (user: "scores
  wrong, the ball sometimes strange").  Root cause was not the design but
  the seek support of 2026-09-25: LiveSession.push_block GUESSED a seek
  whenever the song position and the sample clock disagreed by > 250 ms.
  That also fired (a) on a worker stall — a GUI paint or live score holding
  the GIL lets mic blocks pile up, they are read in a burst and all stamped
  with the read-time position, first late, then early — and (b) on pause
  (the new big button pauses mid-take; the song clock freezes, the guess
  re-anchored every 250 ms).  Each false seek made frames jump ahead, then
  back; the stretch after the jump became practice (neither painted nor
  scored) and the ball was reset.  Fix: no guessing.  The take clock is the
  sample count, anchored once; the window calls LiveSession.hold() before
  the song stops (pause, seek, output change) — mic blocks are dropped —
  and release() when it moves again; the take re-anchors at the first
  block where the song clock has started moving (a restarted output
  reports its start position for one output latency).  A resume at the
  same place continues the coverage segment (frames not re-emitted,
  phrase buffer kept).  The window no longer drops queued frames on seek,
  so its TakeCoverage sees exactly the engine's frame sequence.  Also:
  PianoRoll.readout() (10 Hz note card) mutated the ball's octave
  hysteresis between paints; now side-effect-free (commit=False).
  Tests: test_worker_stall_is_not_a_seek, test_pause_mid_take_changes_nothing,
  test_seek_and_pause_tell_the_take_instead_of_guessing, readout no-mutation
  assert; seek tests call hold/release.  Mutation checks: old heuristic back
  -> stall test fails; hold not dropping -> pause test fails; readout
  committing -> octave test fails.
- Session log 2026-09-26, part 1 — UI stage 2: the song screen as in the
  user's mockup + microphone choice.
  Song screen (main_window._build_song_screen): header (round back button,
  "Artist — Title", "Минус • Наушники", green SeekBar with click/drag seek,
  time, "★ score / 100" pill, headphones/speakers pill, gear menu:
  listen without singing, stop, last results, latency calibration); roll;
  bottom panel card (ScoreRing, current note + target + cents, hit % and
  stability % with bars, big round ▶/❚❚ — starts the take, then pauses /
  resumes the music —, ■ finish and score, microphone menu); speakers
  warning pill; status line.  The old buttons/slider/tiles stay as hidden
  objects (transport and tests drive them); the panel mirrors them
  (_show_panel_numbers from _apply_live_score, _update_song_header per
  tick, note card at ~10 Hz).  Roll look: navy gradient, grid and labels on
  natural notes (sharps only if active / room), rounded neon notes with a
  glow (blue normal, gold golden, orange rap/freestyle), thin cursor at
  45 %, 6 s window, 18-semitone minimum span, glowing ball (radial
  gradients) with a smooth trail line, lyrics word by word with a
  progress underline per word (lyrics.phrase_words / word_progress, sung
  words green, the sounding one wiped).
  Microphone: audio.input.list_input_devices (default host API — the one
  takes always used, so 48 kHz opens on every choice) and
  resolve_input_device (by name; MME's 31-char cut; unplugged -> default);
  remembered in settings.json "input_device"; menu on the song screen,
  combo on the home screen; passed to start_live(audio_config={"device"})
  and to the calibration lookup (which now reads the device name from the
  dict sounddevice returns).
  tools/shot_song.py renders the song screen offscreen for review.
  Tests: test_input_devices (3), test_song_widgets (3), word_progress (1),
  roll readout (1).
- Session log 2026-09-25, part 3 — user video ("Martin Luverance - Что со
  мной"): a stretch without blocks; seeking during a take froze or spun
  the ball.  User's rule: score by the notes already painted; a rewind
  may re-sing (nothing breaks) but neither repaints nor re-scores.
  (1) Seek: LiveSession timed frames by its own sample count from the
  first block, so after a seek frames kept the old clock, and the
  duplicate filter (time > last emitted) dropped every frame after a
  rewind.  Now push_block re-anchors when the song position disagrees
  with the sample clock by > 250 ms (partial superblock dropped, live k
  continues from the phrase at the new position).  singer/take_coverage.py
  (Qt-free, used by the engine AND the window over the same frames):
  segments of continuous song time; a frame inside an earlier segment is
  practice (ball only, not stored, not painted); a note counts if half of
  it lies in an earlier pass, or in the traversed time with its window
  closed (preview) — notes skipped by a forward seek leave the score
  instead of counting as missed.  stop()/live_score()/closed_count use
  it (new note_filter in _run_scoring_pipeline; offline unchanged; live ==
  offline bitwise tests still pass).  Window: practice frames move only
  the ball; the painted line is kept sorted (truncate_after on a rewind
  into unsung time); display filters and the ball restart at the jump;
  queued pre-seek frames are dropped on slider release.
  (2) Blank stretch: lyrics_chart's "voiced" floor was the 40th RMS
  percentile of the vocal track; the soft bridge (114-125 s, -26 dB)
  fell under it, all syllables became freestyle, drawn (70,76,92) —
  invisible on the dark roll.  Floor -> 15th percentile (intro still
  unvoiced), freestyle colour (92,112,148).  Charts need a rebuild.
  Tests: test_take_coverage (6, incl. engine: wrong re-singing changes no
  score, skipped note 4 excluded, preview keeps painted notes after a
  rewind, frame times resync), test_main_window_live (+1), lyrics soft
  passage (+1).  Mutations (no resync, store practice, no stop filter, no
  dedupe reset, count all, no closed rule, p40 floor) each kill a test.
- Session log 2026-09-25, part 2 — user video ("Martin - Позову звёзды",
  score ~13/100): a held note, the ball jumping up and down; crackles.
  (1) Chart, not the tracker: the lyrics rebuild took pitch from YIN on
  plus - minus.  Against UltraSinger's SwiftF0 notes: 74 % exactly -12,
  5 % -24, the rest scattered; inside lyric lines 42 intervals >= 10
  semitones (18 of +/-12).  UltraSinger's own chart is no better (112/445
  intervals >= 10: SwiftF0 octave-up slips), so per-note values are not
  copied from it.  Fix in tools/lyrics_chart.py: smooth_octaves folds a
  syllable farther than 8 semitones from its line median by whole
  octaves (42 -> 10 big jumps on this song); song_octave_from_reference
  moves the whole song by octaves to UltraSinger's register (median
  difference; cosmetic: scoring and the ball are octave-free per phrase).
  Charts must be rebuilt (lyrics_chart.py --all; emissions are cached).
  (2) Ball flip: with the chart note ~a tritone off, +/-0.8 semitone
  vibrato crossed the fold boundary; ui.display_fold_hysteresis_semitones
  1.0 -> 2.5 (test: 1.0 flips, the configured value holds one octave).
  (3) Crackles: 4 step discontinuities in the recorded output (20.2, 22.7,
  34.4, 35.0 s).  Suspect: part 12 drew the lyric outline with
  QPainterPath.strokePath on every frame (two passes per line at 60 fps)
  while holding the GIL; output blocks are 5.3 ms.  Lyrics now render from
  cached sprites (outline + fill drawn once per text/colour, then blitted;
  the wipe is a clip rect).  To be confirmed by the user by ear.
- Session log 2026-09-25, part 1 — UI redesign stage 1 (user-approved
  plan: 1 home + in-app import, 2 song screen, 3 automatic results):
  singer/library/catalog.py — library scan (importer and pack layouts,
  minus/plus into one entry, cover, lyrics, best score per artist+title
  read-only from the take DB, "(плюс)" merged; service dirs .*/_*/lyrics
  skipped); search case- and ё-insensitive.
  singer/library/importer.py — ImportJob: steps check / separate /
  transcribe / pitch / chart / lyrics / save with weighted progress
  (Demucs % bar parsed); cancel kills the child process tree (taskkill /T
  on Windows, process group elsewhere); song built in Songs/.staging and
  moved in atomically; replaced songs go to Songs/.trash (never deleted);
  plain Russian errors (GPU memory, FFmpeg, not audio, network, missing
  package, disk) + raw log as details; quality fast=htdemucs,
  accurate=htdemucs_ft (asks before the first ~300 MB weight download).
  Cache per (audio sha256, quality) in Songs/.import_cache: UltraSinger's
  own cache is redirected there by tools/UltraSinger/singer_import_runner.py
  (settings.cache_override_path + --keep_cache; before, it lived in a
  fresh output dir and was deleted every run), the finished chart + minus
  are kept in result/, wav2vec2 emissions for the lyrics step too.  A
  step cut off mid-write drops its own cache files (UltraSinger reuses any
  file it finds).  Karaoke chart picked by its #MP3 being the
  instrumental, not by file order.  LyricsUpdateJob: lyrics only, old
  text restored on failure.  lyrics_chart.py: --cache-dir, --report,
  --strict (exit 1 on skip/fail).
  UI: singer/ui/theme.py (mockup palette + app stylesheet), home.py
  (library cards: Минус/Плюс/Текст…, best score, search, headphones /
  speakers + output device), import_dialog.py (drop zone, names from the
  file name, lyrics paste/.txt, quality, language; steps + bar + elapsed,
  cancel, error banner + log, "Спеть сейчас"); MainWindow = stacked home /
  song screen, "← Библиотека", Файл → Библиотека (Ctrl+L) / Импорт
  песни (Ctrl+I).  tools/shot_home.py renders offscreen PNGs to shots/
  (Qt is not installable in the sandbox — Qt code linted with pyflakes,
  checked by the user's screenshots).
  Tests: test_library_catalog (5), test_importer (30, incl. the real
  runner: \r splitting, cancel kills a grandchild), test_theme (3).
  Mutations (skip dirs, plus title, take merge, ё, cache reuse, drop cache,
  trash, cancel poll, tree kill, lyrics non-fatal, OOM text, running
  fraction, exists check, lyrics restore, model, parser order, step
  rename, karaoke pick) each kill a test.
- Session log 2026-09-24, part 12 — lyrics look (user: "clearer text, blue
  wipe along the song"):  the sung colour was white over light grey (the
  wipe was nearly invisible) and the wipe edge was chars/total x width
  (wrong by up to a letter in a proportional font).  Now: text drawn as a
  cached QPainterPath (antialiased, Segoe UI/Arial, bold) with a 3 px dark
  outline; unsung (240,243,250), sung wiped in blue (80,170,255, the note
  colour family), next line (150,156,172); current line 24 pt (was 22).
  Wipe edge = lyrics.sung_width_px: measured advance of the sung chars +
  interpolated share of the sounding one (test with a fake proportional
  font, monotonic).  Timing source unchanged (phrase_fill).  Paint code
  not runnable in the sandbox (no Qt wheel) — checked by the user.
- Session log 2026-09-24, part 11 — user: "no bars on some 'мой друг'".
  Found: the line skip of part 10 also dropped lines that ARE sung, just
  quietly / through an effect (model hears no letters): voiced vocal with
  no notes at 42.9-43.6 s (line 9) and 76.5-94 s (lines 18-19, blips at
  the chorus melody's pitches, 3.75 s voiced = what 2 such lines take).
  Added voice_fill: for each run of skipped lines, if the uncovered voiced
  vocal in its gap (after the neighbours' extended tails) is >= 0.6 x the
  song's voiced seconds per syllable x syllables, the syllables are laid
  in order over the voiced stretches (equal voiced share each, a piece
  never spans a silence) and pitched from the vocal; reported as
  "voice_only_lines" (timing approximate).  Lines with no such voice stay
  out ("not_sung_lines").  ctc_align gained keep_lines (tried: forcing
  line 9 into the CTC just displaced line 10 — the model never hears it).
  Real song: lines 9, 18, 19 voice-filled, coverage 58 % -> 96 %.
  Tests 25 (voice fill, silence never spanned, breath stays out, end to
  end quiet line); mutations (min share 0, no silence clip, fill unused,
  gap from words instead of tails) each kill a test.
- Session log 2026-09-24, part 10 — lyrics_chart on the real song
  ("Егор Натс - Мой друг"):
  (a) PowerShell dropped Cyrillic capitals from the argument ("гор атс -
  ой друг"): songs are now found by exact name, case-insensitive part,
  number from --list, or the mangled form (letters in order).
  (b) WinError 32: the npz was left open while its temp dir was removed
  (Windows locks it) -> read with `with np.load(...)`; emissions are
  cached in Songs/lyrics/_cache/<song>.npz (redone if an audio file is
  newer).
  (c) Rerun report compared the new chart with itself -> "old" now reads
  the *.ultrasinger.bak when it exists.
  (d) Lyrics list a chorus line more often than it is sung: the extra
  lines were squeezed into 65-73 s and the next one stretched over the
  74-90 s instrumental (weak lines 15-18).  CTC Viterbi now allows
  LINE SKIPPING (jump from the blank before a line to the blank before
  any later line, -40 log-prob per skipped line; leading/trailing too);
  skipped lines are left out of the chart and listed in the report
  ("not_sung_lines").  On the real song: lines 9, 18, 19 skipped, all
  others aligned with mean char log-prob >= -3.1 (no weak lines),
  coverage vs the UltraSinger chart 58 % -> 93 %, note time actually sung
  55 % -> 70 %, freestyle syllables 52 -> 37.
  Tests: 21 in test_lyrics_chart.py (+song lookup, npz closed, cache,
  unsung middle/leading/trailing line, poorly heard line kept).
  Mutations (no line_of, penalty 0, no end skip, subsequence off, npz not
  closed) each kill a test.
- Session log 2026-09-24, part 9 — charts from the user's lyrics (tool
  ready, first real run pending on the user's machine):
  User put 25 lyrics files in Songs/lyrics/<song folder>.txt.
  tools/lyrics_chart.py: vocal = plus - minus (lag by xcorr); CTC char
  posteriors from the WhisperX Russian wav2vec2 model
  (tools/UltraSinger/ctc_emissions.py, UltraSinger venv, 20 s chunks, exact
  per-frame times); CTC Viterbi forced alignment of the WHOLE lyrics in
  numpy (0.7 s for 9000 frames x 1300 chars); words -> Russian syllables
  (one vowel each, ь/ъ/й stay left, every char kept); syllable start =
  its first char's frame, word tail extended while the vocal stays voiced
  (stop after 120 ms silence); pitch = median YIN of the vocal, < 25 %
  voiced -> F (freestyle); lyric lines -> chart lines; BPM 1500 (10 ms
  beats), GAP 0; octave outliers folded; minus + plus charts written, the
  UltraSinger originals kept once as *.ultrasinger.bak (--restore).
  Latin/digit words (not in the model vocab) share their neighbours' gap.
  Report per song: sung time covered by notes and note time actually
  sung, old vs new; words timed from audio; weak lines (mean char log
  posterior < -4).  clean_chart_pitches now skips any .txt without a
  #TITLE header (Songs/lyrics would otherwise have been rewritten).
  Tests tests/test_lyrics_chart.py (14): lyrics parsing, syllables, CTC
  (known frames, repeated letters need a blank, 150-char overflow
  regression), unalignable words, end to end on synthetic plus/minus
  audio with synthetic emissions (right words/pitches/times, 2 lines,
  coverage < 10 % -> > 80 %), backup kept + restore, freestyle, lyrics
  files untouched by clean.  Mutations (int8 backtrack, blank-skip on
  repeats, no tails, backup overwritten) each kill a test.
- Session log 2026-09-24, part 8 — "blue blocks late or missing" (user
  video, Егор Натс - Мой друг):
  Measured against the vocal (plus - minus, sample-aligned: xcorr lag 0):
  no global offset (best shift 0 ms over +/-1 s), per-phrase shifts
  noisy and barely improve coverage -> not a timing bug.  MISSING notes:
  voiced vocal with no chart note at 51-53, 59-60, 64, 128-131, 139, 147,
  152, 156 s and whole gaps 48-66 / 76-89 / 136-158 s — UltraSinger
  (WhisperX) did not transcribe those lines, so it made no notes.  Fix
  path: rebuild charts from the user's own lyrics (forced alignment),
  not a code change in the roll.  Also only 11 line breaks for 291
  notes: a karaoke line stayed on screen ~16 s.
  Fixed now: (1) singer/ui/lyrics.display_phrases — shown lines cut at
  word starts (leading OR UltraSinger's trailing-space word gaps) at 42
  chars or after a 1.2 s pause, never across chart phrases, '~' melisma
  markers hidden; display only (12 phrases -> 26 shown lines on this
  song).  (2) A bug of the reviewer's tools: charts were read keeping
  CRLF and written with Path.write_text, which on Windows made
  "\r\r\n" and, after a second pass, an empty line after every line
  (found in this song's files).  clean_chart_pitches.chart_lines /
  write_chart (split on any newline, drop blank lines, write LF with
  newline=""), used by make_chart (header override, pitch clean, plus
  variant); `clean_chart_pitches.py --all-songs Songs` now also repairs.
  Verified on copies of both damaged charts: same notes/timing/headers
  after repair, 0 CR, 0 blank lines, second pass no-op.  Tests
  tests/test_lyrics_display.py (6).  Sandbox suite passes except the
  same env-only failures.
- Session log 2026-09-24, part 7 — headphones / speakers choice (user):
  Menu "Звук": "Слушаю в наушниках" / "Слушаю через колонки" (exclusive)
  and "Устройство вывода" (outputs of the lowest-latency host API, rebuilt
  on open; chosen by NAME, indices change on hot-plug).  Remembered in
  ~/.singer/settings.json (singer/ui/output_mode.py, Qt-free).  First take
  with no choice yet asks once.  Speakers mode, before a take: graded
  warning by track kind from the file name — "плюс"/"с вокалом"/pack
  "текст" = with vocal (strong: the mic hears the original singer singing
  the right notes, the score can be inflated), "минус"/"[Karaoke]" =
  minus (mild: instruments still leak), otherwise unknown; for a
  "X (плюс).txt" chart an "Открыть минус" button loads "X.txt".  Result
  dialog on speakers adds "оценка приблизительная" / "недостоверна".
  Headphones: no warnings (nothing leaks; plus and minus score alike).
  AudioPlayer.preferred_output_name + list_output_devices +
  _pick_output_device (missing device -> default, logged); switching
  device mid-song re-checks the device rate and keeps the position.
  Scoring unchanged.  Tests tests/test_output_mode.py (16): track
  classes incl. the pack's "текст минус", minus sibling, graded warnings,
  settings round trip + corrupt file, Qt-free, device listing (fast API,
  outputs only), chosen / missing / default device opened.  Mutations
  (plus checked before minus, choice ignored, plus warning dropped) each
  kill a test.  Sandbox suite 598 passed, same 5 env-only failures + 1
  collection error.  Not verified here: the Qt dialogs/menus themselves.
- Session log 2026-09-24, part 6 — 21C result on the user's voice; 21D
  NOT started (its gate failed):
  benchmarks/20260924-175003-octave, 6 notes A2..E4 x {tishina, minus}.
  tishina: YIN and SwiftF0 agree — octave errors 2.8 % for BOTH, conflicts
  4 of 477 matched frames (0.84 %: YIN right 1, SwiftF0 right 3).  The
  identical 2.8 % and the identical in-octave MAE (134.5 / 134.7 c) point
  at the labels, not the trackers: reviewer's check of the WAVs (YIN
  median per file) shows C3 sung as C#3 (+115 c), C4 as A#3 (-159 c),
  E4 as A4 (+456 c); the voice also lasts only 0.5-1.25 s of each 3 s
  take.  minus (backing from the speakers): octave errors 86.6 % YIN,
  91.0 % SwiftF0, conflicts 21/323 (YIN 7, SwiftF0 4, both wrong 10).
  The mic hears mostly the MUSIC: rms flat ~-40 dBFS for the whole take
  with no voice envelope (tishina: -23..-27 dBFS voice, -72 silence), peaks
  0.02-0.06 vs 0.10-0.21, and for C3/C4 the recording's YIN median
  (84.2 / 84.7) equals the backing segment's own (84.4 / 84.5, a C6
  line in the arrangement).  No tracker, hybrid or arbiter can pick the
  singer out of that signal.
  Decision per the 21D gate (docs/task21_realtime_ball_prompt.md): gate
  condition 3 cannot hold and condition 2 fails on clean voice (<1 %
  conflicts), so 21D (HPS/SHS + OctaveResolver) is not built.  The real
  lever for singing with speakers is acoustic: headphones, or cancelling
  the known playback signal from the mic input (the app has the exact
  reference) — a separate task if the user wants it.  pitch.backend = yin
  stays for scoring and display.
- Session log 2026-09-24, part 5 — 21C tooling (measurement not run yet:
  needs the user's recordings):
  tools/record_notes.py: per note a 1 s harmonic reference tone, then
  sd.rec (condition "tishina") or sd.playrec with the backing track from
  the speakers (condition "minus": real karaoke noise = pitched music
  leaking into the mic, not white noise); saves <note>_<cond>_<take>.wav
  at 48 kHz float; the intended note is the ground truth.
  tools/octave_bench.py: labels from file names or labels.csv (several
  notes per file); audio -> 16 kHz via StreamResampler; YIN and SwiftF0
  (skipped with a message if onnxruntime/model are missing — nothing is
  downloaded, Req 6.6); frames within each note minus 150 ms edges,
  voiced = f0>0 and confidence >= voicing.min_confidence.  Per condition
  x backend: voiced, octave-error %, in-octave MAE (cents after removing
  whole octaves), jitter (median |frame-to-frame| cents).  Conflict
  table: YIN/SwiftF0 frames paired within 8 ms, |diff| within 50 c of
  1200/2400 -> YIN right / SwiftF0 right / both wrong (right = nearest
  octave to the truth is 0).  Conflict frames + 1024 samples (64 ms) of
  audio saved to benchmarks/<ts>-octave/octave_conflicts/<cond>.npz for
  21D.  The reference-octave fold (21B) is not a column: with the
  intended note as truth it is right by construction, so it would prove
  nothing.  Sandbox smoke on synthetic harmonic tones: YIN 0 % octave
  errors clean, 50 % at white-noise SNR 5 dB (cf. 47.6 % in task 8.4).
  Tests tests/test_octave_bench.py (17): note names, labels, pairing,
  conflict rule, stats, end to end with a fake second backend (known
  slip every 3rd frame), YIN-only path, labels.csv, recorder helpers.
  Mutations (fifth counted as conflict, credit swapped, MAE not folded)
  each kill a test.  recordings/ added to .gitignore (personal audio).
- Session log 2026-09-24, part 4 — field check of 21A/3, then 21B:
  User's take (Gradusy - Rezhiser, 230 s, 44.1 kHz): "Resampled song
  44100 -> 48000 Hz (0.94 s)", "Output via Windows WASAPI (device 21)",
  output latency 22.0 ms (was 104.5 via fallback).  lag_ms p50 ~126 at
  the start, 107-117 mid-song, 82-100 at the end, p95 <= 160 throughout;
  no linear growth (the 0.39 % drift is gone).  Residual ~-0.2 ms/s is
  consistent with the mic and output clocks differing by ~200 ppm (two
  devices); ~40 ms over a song, left as is.  queued 0..9, no catch-up.
  21B done (docs/task21_realtime_ball_prompt.md): singer/ui/octave_fold.py
  (Qt-free, no singer.scoring): reference = note at the frame's own time;
  in a gap / unpitched syllable inside a phrase the nearest pitched note
  of that phrase; outside phrases None (old k_phrase path).  Fold =
  whole octaves toward the reference, hysteresis
  ui.display_fold_hysteresis_semitones (1.0) against tritone flip-flop.
  PianoRoll: _ball_display (height + colour from the folded pitch),
  _tail_display (dot by dot, same hysteresis along the trail),
  _line_error_cents (live-line colour octave-blind); flag
  ui.display_octave_fold (true; false = previous view exactly).  Scoring,
  raw f0, engine untouched.  Tests tests/test_octave_fold.py (16): cents
  kept, octaves removed both ways, a semitone off stays 100 c, tritone
  hysteresis, reference rules, ball/trail/line with fold on and off.
  Mutations: no hysteresis -> 1 fails; phrase_at "next phrase" leak -> 2;
  no fold in gaps -> 3; unfolded colour -> 2.  Sandbox suite 564 passed,
  same 5 env-only failures + 1 collection error.
- Session log 2026-09-24, part 3 — output at the device rate (live item 3):
  Field log: 44.1 kHz MP3, WASAPI refused ("Invalid sample rate
  [PaErrorCode -9997]"), fallback to the PortAudio default device, output
  latency 104.5 ms.  AudioPlayer now converts the decoded song once to the
  device mix rate (sd.query_devices(dev)["default_samplerate"]) at load
  (re-checked in play(), no-op when equal), so the preferred host API
  opens first try.  resample_audio: numpy FFT (band-limited), one pass,
  exact ratio, output length round(n * out/in), 7-smooth padded sizes
  (147 s stereo ~1.6 s, 5 min ~2.8 s in the sandbox); no scipy (CPython
  3.13.0 import crash, see input.py).  Clock rebuilt at the new rate and
  reset to the same ms.  source_samplerate kept for the status label.
  Tests (tests/test_player_rate.py): exact length on a 147 s song, sine
  error < 1e-4, channels independent, WASAPI opened as [(9, 48000)] with
  no fallback (and the fake reproduces the field fallback without the
  conversion), seek position kept (frame_index 30*48000), and end to end
  through the real output callback in 256-frame blocks: 59 one-sample
  clicks, one per song second, each at k*48000 +/- 1 device frames after
  60 s; frames_written exact.  Mutation (per-block rounding resampler)
  -> 3 fail.  Sandbox suite: 548 passed, same 5 env-only failures + 1
  collection error.  Not verified here: real WASAPI on the user's device
  (expect "Output via Windows WASAPI" and a lower latency in the log).
  PROJECT RULE (user, 2026-09-24): no independent per-block rounding of
  sample counts in streaming resampling; the timeline must stay
  continuous for the whole take (docs/AGENT_ONBOARDING.md, traps).
- Session log 2026-09-24, part 2 — live drift (found in the user's 21A run):
  Real take log: lag_ms p50 grew linearly 44 -> ~360 ms over ~80 s
  (~3.95 ms/s) with queued 0..6 — not the queue.  Cause:
  InputStream._resample rounded n_out per block: blocksize 256 at 48 kHz
  -> 85 instead of 85.33 samples, so 0.39 % of the 16 kHz stream was lost.
  Engine frame times come from the sample count, so they fell 3.9 ms/s
  behind the song (~0.7 s by the end of a 3-min song, far past the
  150 ms alignment window — this also hurt SCORING late in every live
  take, not just the ball), and pitch read ~+7 cents sharp (a skipped
  input sample every block shortens the period).  Blocksize 512 (xrun
  escalation) had the opposite error (+2 ms/s, -3 c).  All older tests
  used blocksize 480, a multiple of 3, which hid it.  Fix: StreamResampler
  (input.py) — one global output grid since reset, one sample of history
  across blocks.  Repro (10 s, 440 Hz): 256 -> -39.1 ms, +7.39 c before;
  0.0 ms, +0.42 c after (0.42 = YIN itself, same as blocksize 480).
  Tests (test_input.py): exact length for 256/480/512/333, blockwise ==
  one-shot, YIN <= 1 c at 256/512, reset.  Mutation (old per-block
  rounding) -> 6 fail.  Sandbox suite: 540 passed, same 5 env-only
  failures + 1 collection error as before.
- Session log 2026-09-24 — task 21A voice->ball delay (docs/task21_realtime_ball_prompt.md;
  done by the reviewer directly at the user's request, tests run in a
  sandbox — see "Not verified here" below):
  Cause: LiveSession pitched audio in superblocks of max(16000, 4*1024)
  samples = 1 s @ 16 kHz, so frames left the engine ~0.93 s after being
  sung; the ball (drawn at the cursor x) showed pitch from ~1 s ago.  The
  reason for 16000 was not found in tasks.md/design.md (git history not
  checked — no shell on the device from the reviewer's side).  Fix: new
  config section `live`: superblock_samples 2048 (floor frame_len+hop).
  Frame grid is chunk-independent (hop-aligned overlap + exact-time
  dedupe), so frames, k and scores do not move.  Engine delivery lag
  (audio pushed -> newest frame forwarded, 5 ms blocks, perfect take):
  16000 p50 438 / p95 798 / max 838 ms; 4096 128/216/223; 2048 63/93/93;
  1184 (floor) 38/43/43; total 98.3266 identical for all.  YIN cost
  measured 0.75 ms per 2048-sample call (~16 calls/s).
  Also fixed a defect introduced 2026-09-16 (reviewer's paced drain): no
  catch-up, so after a GUI stall the backlog replayed in real time and
  the ball trailed by the stall forever.  Now LiveDrainPacer
  (singer/ui/smoothing.py, Qt-free): 16.7 ms / 10 ms per tick with
  fractional carry, no credit banking, excess over
  live.max_display_backlog_ms (150) pushed through the normal path in one
  tick.  _drain_live_queue(flush=True) for offscreen tools (4 tools
  updated).  Readout: LagMeter p50/p95/p99 of (song clock - ball's newest
  shown frame) appended to the per-second "live flow" log line.
  Tests: test_live.py (live==offline per size x4, identical sink across
  sizes, default delivery <= 120 ms, 16000 >= 700 ms documents the bug),
  test_smoothing.py (pace, no banking, stall catch-up, steady state never
  catches up, LagMeter), test_main_window_live.py (drain pace, stall,
  flush, newest-frame tracking, lag in log line).  Mutations: revert to
  16000 -> delivery test fails; drop catch-up -> stall test fails; bank
  credit -> 3 pacer tests fail.  Sandbox suite (PySide6 import-only stub,
  soundfile via scipy): 531 passed; the same 5 env-only failures + 1
  collection error as before the change (Qt colours, removed chart
  fixtures, hypothesis/backends missing).
  Not verified here: the real-Qt tests and the live readout on the
  user's machine — run pytest on Windows and read `lag_ms p95` in the
  Singer-debug.bat console while singing.  Acceptance target: p95 <= 250.
- Session log 2026-09-11, part 13 — task 19 live k_phrase:
  LiveSession tracks phrases with the same PhraseOctaveNormalizer the
  scorer uses (single factory _make_phrase_normalizer, chart order, so
  the hysteresis chain matches): each frame finalizes past phrases at
  their window end, commits k (empty buffer carries), buffers into the
  current window, forwards 4-arg on_frame.  Displayed k lags one phrase
  by information theory (documented in start_live, old paragraph
  replaced).  Ripple: main_window queue/drain, 2 test lambdas, 4 tool
  scripts.  Tests in test_live.py: lag sets {0}/{0}/{-12}, offline
  [0, None, -12, -12] incl. silent transparency, P4 shows committed k.
  Mutations: severed commits kill both; </> and tol_post-drop are
  vacuous here (float-exact boundary, silent tails) — reported, not
  hidden.  Suite: 529 passed.
- Session log 2026-09-11, part 12 — 18.4 results screen:
  First tab: big total, 4 dims (shared TILE_DEFS, moved to results.py),
  bias, counts.  Second tab: phrase table (recorded k, rejected flag) +
  note table (real alignment missed marks).  Engine attaches k/rejected
  per phrase and hands note_rows on the result; placeholder phrase-table
  garbage (score<80 heuristic, weight-as-score columns) deleted.
  Mutations (dropped attach, parroting tiles) kill.  Evidence:
  docs/results.png + docs/results_detail.png.  Suite: 527 passed.
- Session log 2026-09-11, part 11 — jerky ball + flat hearing:
  Lab repro (tools/diag_octaves.py): YIN clean to SNR 10 dB, 15.1% slipped
  frames at SNR 5 dB (runs 1-4) — intermittent octave locks pull the pitch
  median down (user oversings sharp) and jerk the ball.  Display-only fix:
  StreamingOctaveCorrector on the on_live_frame path (median first, then
  corrector with 2-frame backdating; scoring untouched): 5.8% -> 2.4%
  residual.  Plus an input rate-mismatch guard (44100-behind-48000 reads
  ~147 c flat) and a resample->YIN no-bias pin (<=5 c).  Mutations (bypass
  corrector, silent guard, +500 Hz ratio) kill.  Suite: 520 passed.
- Session log 2026-09-11, part 10 — ball pinned down in real takes:
  real flow log showed drop=1.00 with healthy voiced: frames reach the UI
  ~1 s late by construction (pitch superblock), so cursor-relative age
  was 1.0 in every real take while fake tests deliver instantly.  Age is
  now stream-relative (last seen minus last voiced); the hit is judged
  against the note at the ball's own time, not the cursor's (already the
  next one mid-phrase).  Mutations (always-down, cursor-time note) kill —
  the latter via a lag screenshot (cursor past song end, ball stays
  green).  Evidence: docs/ball.png + docs/ball_lag.png.  Suite: 516.
- Session log 2026-09-11, part 9 — ball redesign (user verdict) + cursor
  clock fix: take clock drives the window when the player is idle
  (a cappella froze the window at 0 while frames sailed past:
  arrived>0/in_window=0 on a real take).  Ball always visible: hit green
  / miss red (binary, 20 c boundary), no-note grey, silence falls to a
  black rest in 300 ms (drop_fraction, tail dissolves with it).  Cursor
  line first removed, then RESTORED per mock (ball rides on it).
  Flow log gained ball span/drop (pop_span) to catch a frozen ball with
  numbers.  Mutations (50 c band, stale seq, frozen EMA, player-only
  cursor, span never resets) kill.  Evidence: docs/ball.png (16 px disc,
  red vertical present).  Suite: 515 passed.
- Session log 2026-09-11, part 8 — live-score freeze fix (18.3 follow-up):
  _update_live_score ran the full pipeline on the GUI thread: ~200 ms on
  a 60 s take, ~1 s on a dense real song, every time a note closed — the
  reported 2 s-period microfreeze.  Now one background worker at a time
  (inbox + take-generation guard against stale paints), panels applied on
  the tick; live_score snapshots frames by deep copy under the session
  lock so a preview re-derives verdicts hermetically.  Shallow-copy
  mutation does NOT kill single-threaded (deterministic recompute) —
  reported honestly; kept as race insurance, guarantee pinned end-to-end
  (two previews then stop == fresh offline).  Suite: 510 passed.
- Session log 2026-09-11, part 7 — 18.3 live score + tiles:
  LiveSession.live_score(now) runs _run_scoring_pipeline (extracted from
  _score_raw_frames, behavior-neutral) with skip_open_after_ms: same
  gate/corrector/transpose/align/score/aggregate, open notes absent.
  Tail peek keeps end-equality bitwise (read-only backend call, same grid,
  time-filtered; stop() still sees every window once).  Recompute fires
  only when closed_count grows (1 Hz slot).  Panels: score label + 4 tiles
  reading PerformanceScore.dimension_means (new field, same weights),
  EMA tau 0.5 s.  60 s take: live_score ~200 ms.  Mutations (open notes
  in, frozen EMA) kill.  Evidence: docs/live_panels.png (99.5 mid-take).
  Suite: 507 passed.
- Session log 2026-09-11, part 6 — output latency (item 9):
  392 ms in the status bar came from the host API, not the latency hint:
  PortAudio defaults to MME on Windows (hundreds of ms whatever
  latency="low" asks).  AudioPlayer now opens the default output device
  of WASAPI else WDM-KS else DirectSound (10-30 ms for the same request),
  falling back to the PortAudio default when the preferred device refuses
  (e.g. WASAPI vs mismatched mix rate — a silent song is worse than a
  laggy one).  Also wired: audio.output_latency + blocksize from config
  into AudioPlayer (was: 512 default vs 256 in config), status-bar value
  is the negotiated stream latency.  Tests: test_player_latency (fake
  sounddevice pins the kwarg), test_player_hostapi (order + fallback);
  both mutations (drop latency kwarg, prefer MME) kill.  Suite 487.
- Session log 2026-09-10, part 5 — karaoke lyric line (item 8):
  geometry.phrase_at (containing phrase else next, bisect), lyric strip
  44 → 68 px, phrase syllables 15 pt, active syllable white bold 20 pt,
  neighbours dim; baseline at the strip top under the notes.  Tests:
  phrase_at containing/next/empty + font constants.  Eyes: real phrase
  screenshot through the window path.
- Session log 2026-09-10, part 5 — 15.4 deterministic regression (e74ec7a):
  5 reference tuples (perfect / +30c offset / +12 semitones / +300ms delay /
  6Hz-60c vibrato), 3 run_offline runs each, bitwise comparison via
  struct.pack '<dN d' — all identical (15.3 behavioral assertions also
  embedded: pitch 55-75 for +30c, rhythm<70+pitch≥90 for delay, vibrato
  detected+stability≥90, transpose accepted). 15.1 closed; 15.2/15.3
  partial remains.
- Session log 2026-09-10, part 4 — live perf fix (freeze at ~24 s, O(N²)):
  on_live_frame re-smoothed the whole history per frame (100 Hz × N +
  2400 LiveFrame allocs + full-history repaint each time).  Fixed:
  incremental MedianFilter5.add (output identical to batch smooth_f0,
  pinned by test), numpy ring LiveTrace (30 s + batch trim, amortized O(1)
  append), no update() from the data path (60 Hz timer repaints),
  bisect window slicing + index-range segments in paint (O(visible)),
  bisect _find_active_live_frame.  Guard: 1000-vs-10000 ratio < 30
  (old pattern measured 3.95× per doubling = quadratic; new 0.016 s →
  0.070 s).  Real song check (190 s, 331 notes, 2111 blocks): live session
  1.00 s, 9917 sung frames forwarded, 10 paints 17 ms total, trace 3691 ≤
  4024 bound; line verified on screenshot through the real window path.
- Session log 2026-09-10, part 3 — 15.1 commit 4 (live mode + UI hook):
  PerformanceEngine.start_live(chart, on_frame/song-clock/stream-factory) →
  LiveSession (worker-thread pitch per block, gated frames to the sink,
  superblock accumulator with hop-aligned overlap + exact timestamp dedupe
  so yin live == offline bitwise). stop() scores the collected frames through
  the SAME phases, persists, returns PerformanceResult; double stop raises.
  MainWindow: "● Петь" button, worker→GUI queue drained in _tick,
  wall-clock fallback when no backing track, stop dialog with total/xruns.
  k_phrase live = 0 (UI holds one global k; per-phrase k only exists after
  the phrase — documented limitation, results screen is truth). Evidence:
  tests/test_live.py (stream/score/equivalence/double-stop; severed-sink
  mutation kills) + docs/live_f0_line.png regenerated through the real
  window path offscreen (live total 96.48, 3126 green pixels).  15.1 closed;
  15.2/15.3/15.4 partial remains (see part 1 + checkpoint notes).
- Session log 2026-09-10, part 2 — 15.1 commit 3 (persistence):
  run_offline always persists: NPZ trace of the SCORED frames (post-gate,
  post-corrector), optional WAV sibling, one DB take row + note rows in a
  single transaction (insert_take_simple).  Offline provenance:
  input_device="offline", measured_latency_ms=None (no calibration offline —
  None, never 0).  Storage paths overridable per call (db_path/trace_dir/
  keep_audio); run_in_memory auto-isolates into <wav-dir>/engine_storage so
  tests never touch ~/.singer (verified: no ~/.singer after full suite).
  Tests: persist+read-back, keep_audio=False branch.  Mutation (skip insert)
  kills the read-back test.  test_determinism excludes run-specific
  trace_path/db_id (like chart_hash).  Commit 4 (live + UI) still open:
  start_live raises NotImplementedError.
- Session log 2026-09-10, part 1 (user-approved deviations, all verified by failing-then-passing tests):
  - 15.3 vibrato row rewritten to the spec line (6 Hz / 60 cents peak-to-trough =
    amplitude 30): vibrato_detected True, rate ±0.5 Hz, extent ±10 cents,
    stability ≥ 90, rhythm ≥ 90.  The old depth-80 test failed per geometry
    ((2/pi)*arcsin(50/80) ≈ 0.43 in-tolerance), not per code bug.
  - 15.3 aperiodic row split in two, both kept: ±45 Hz... (sic: ±45 cents,
    2 Hz square) → vibrato False, stability < 50 (measured 40.6–43.8);
    ±60 cents → vibrato False, rhythm < 50 (≈8–10), pitch < 90 (≈65–73),
    stability > 40 (measured 53.8–61.9), final < 60 (≈48.7–52.7).
    Rationale: ±60 steady states leave valid_frames (tolerance 50c), so
    stability measures transitions only; punishment arrives via occupancy
    and pitch.  Spec intent ("large aperiodic drift is punished") preserved,
    punishing dimension honestly recorded.
  - Config honesty (17.3 grep item): engine now threads scoring.weights and
    the vibrato.* section into score_note/detect_vibrato (previously
    hardcoded defaults shadowed the config while config_hash claimed
    provenance).  Behavior-neutral on default.yaml (values identical);
    proven by test_config_weights_move_total_score (82.94 vs 66.75).
  - Corpus/benchmark console fixes (Windows cp1251): emoji prints in
    test_corpus.py and U+00B7/U+2212 in benchmark recommendation replaced
    with ASCII.  Test-only/display-only, no behavior change.
  - Corpus acceptance fact (17.3): 462/465 charts parse, 0 unhandled
    exceptions.  The 3 rejections are all handled ValidationError "Missing
    required header: MP3 or AUDIO" — lyric .txt files without chart headers,
    correctly rejected (exact names from tests/fixtures/charts):
    "Если у вас нету тёти-С.Никитин_Новый текстовый документ.txt",
    "Мот feat. Бьянка - Абсолютно Всё_текст.txt",
    "Спасибо родная-М. Боярский_Михаил боярский Спасибо родная текст.txt".
- Each task references specific requirements from requirements.md for traceability
- Property-based tests use hypothesis library and validate design correctness properties
- Checkpoint tasks (4, 9, 16) ensure user feedback at critical milestones
- All numerical thresholds must go in config/default.yaml (enforced by grep check)
- Deterministic scoring is critical: no time.time(), thread scheduling, or unseeded random in scoring pipeline
- Audio callback must be minimal: copy-only, no allocation, no logging, no locks (except ring buffer)
- Display smoothing is strictly separated from scoring pipeline
- No global DTW - timing errors must be measured, not forgiven
- Phrase-level octave normalization allows register changes (chest voice → falsetto)
- VDE (voicing decision error) is more important than RPA for karaoke use case

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1", "2.1"] },
    { "id": 1, "tasks": ["2.2"] },
    { "id": 2, "tasks": ["2.3", "2.4", "3.1"] },
    { "id": 3, "tasks": ["3.2", "3.3"] },
    { "id": 4, "tasks": ["3.4"] },
    { "id": 5, "tasks": ["4"], "barrier": true },
    { "id": 6, "tasks": ["5.1"] },
    { "id": 7, "tasks": ["5.2", "5.3"] },
    { "id": 8, "tasks": ["5.4", "6.1"] },
    { "id": 9, "tasks": ["6.2", "6.3", "7.1"] },
    { "id": 10, "tasks": ["7.2", "7.3", "7.4"] },
    { "id": 11, "tasks": ["7.5", "8.1"] },
    { "id": 12, "tasks": ["8.2"] },
    { "id": 13, "tasks": ["8.3"] },
    { "id": 14, "tasks": ["8.4"] },
    { "id": 15, "tasks": ["9"], "barrier": true },
    { "id": 16, "tasks": ["10.1"] },
    { "id": 17, "tasks": ["10.2", "11.1"] },
    { "id": 18, "tasks": ["11.2", "12.1"] },
    { "id": 19, "tasks": ["12.2"] },
    { "id": 20, "tasks": ["12.3"] },
    { "id": 21, "tasks": ["12.4", "13.1", "13.2", "13.3"] },
    { "id": 22, "tasks": ["13.4", "14.1"] },
    { "id": 23, "tasks": ["14.2", "14.3"] },
    { "id": 24, "tasks": ["14.4", "15.1"] },
    { "id": 25, "tasks": ["15.2"] },
    { "id": 26, "tasks": ["15.3", "15.4", "15.5"] },
    { "id": 27, "tasks": ["16"], "barrier": true },
    { "id": 28, "tasks": ["17.1", "17.2"] },
    { "id": 29, "tasks": ["17.3"] },
    { "id": 30, "tasks": ["17.4"] }
  ]
}
```
