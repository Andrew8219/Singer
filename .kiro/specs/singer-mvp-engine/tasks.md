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
