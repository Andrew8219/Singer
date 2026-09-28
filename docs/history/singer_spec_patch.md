# Патч спецификации Singer — исправление 16 дефектов

> Скопируй всё ниже разделителя в кодинг-агента одним сообщением.

---

## ЗАДАЧА

Ты исправляешь три файла спецификации: `requirements.md`, `design.md`, `tasks.md`.

**НЕ ЗАПУСКАЙ задачи реализации.** Только правки документов. После правок — отчёт по форме в конце.

### Контекст, который нужно понимать

Внешний ревьюер прошёл все три файла построчно и нашёл 16 дефектов. Часть из них — расхождения между документами: `requirements.md` не был обновлён после предыдущего ревью, а `design.md` и `tasks.md` частично учли те правки. Сейчас три документа противоречат друг другу.

`requirements.md` — источник истины. Приводи остальные к нему, а не наоборот.

### Запреты на время работы

1. Не «упрощай» формулы и не заменяй их на приблизительные.
2. Не удаляй требования, чтобы устранить противоречие. Противоречие устраняется приведением к правильной версии.
3. Не считай задачу выполненной, пока не проверил grep-ом, что старый текст исчез из **всех трёх** файлов.
4. Не запускай subagent-детализацию требований заново — файлы уже детализированы.
5. Не добавляй новых требований сверх перечисленных здесь.

---

# ЧАСТЬ 1 — requirements.md

## 1.1. Req 13.1 — разорвана цепочка октавной нормализации (БЛОКИРУЮЩИЙ)

Req 12 вычисляет `k_best` для фразы, а Req 13.1 считает ошибку без него. Октавное смещение вычисляется и выбрасывается. Из-за этого сценарий 24.6 (+12 полутонов → total ≥ 95) не может пройти в принципе.

**Было:**
> 1. FOR EACH note with is_pitched=True, THE Scoring_Engine SHALL compute per-frame pitch error: err_cents[i] = 1200 × log2(f0_actual[i] / f0_expected_hz)

**Стало:**
> 1. FOR EACH note with is_pitched=True, THE Scoring_Engine SHALL compute per-frame pitch error against the phrase-normalized expected pitch: expected_midi = note.midi + k_phrase, where k_phrase is the octave offset selected for the containing phrase per Requirement 12; expected_f0_hz = 440 × 2^((expected_midi − 69) / 12); err_cents[i] = 1200 × log2(f0_actual[i] / expected_f0_hz)

**Добавь новый пункт Req 13.6:**
> 6. THE System SHALL use a single canonical Hz-to-MIDI conversion in all modules: midi = 69 + 12 × log2(f_hz / 440), and its inverse f_hz = 440 × 2^((midi − 69) / 12)

## 1.2. Req 7.5 — нарушение слоёв

`Pitch_Engine` находится ниже уровня выравнивания и ничего не знает о нотах. Требование, как написано, невыполнимо без обратной зависимости модулей.

**Было:**
> 5. WHEN a note onset is detected, THE Pitch_Engine SHALL mark all frames within the first voicing.attack_skip_ms as invalid

**Стало:**
> 5. WHEN a voiced segment begins after a period of silence or unvoiced frames, THE Pitch_Engine SHALL mark all frames within the first voicing.attack_skip_ms of that segment as invalid

## 1.3. Req 8 — незаявленная задержка lookahead

Центрированная медиана `midi[i-2 : i+3]` требует двух будущих кадров, то есть добавляет ~20 мс к сквозной задержке, не учтённых в Req 26.

**Добавь Req 8.5:**
> 5. WHEN operating in real-time mode, THE Pitch_Engine SHALL use a causal variant of octave jump correction with a maximum lookahead of octave.max_lookahead_frames from Config_Store, and THE System SHALL include this lookahead in the latency budget of Requirement 26; in offline mode THE Pitch_Engine SHALL use the centered window

## 1.4. Req 10.9 — практически невыполнимое требование

Публичные датасеты требуют регистрации и весят десятки гигабайт; делать их обязательными в каждом прогоне нельзя.

**Было:**
> 9. FOR ALL benchmark runs, THE System SHALL use public datasets (MIR-1K, MDB-stem-synth, PTDB-TUG) in addition to synthetic signals

**Стало:**
> 9. THE Pitch_Engine benchmark mode SHALL support evaluation on public datasets (MIR-1K, MDB-stem-synth, PTDB-TUG) when they are present at the path configured in Config_Store, and SHALL run on synthetic signals alone when they are absent

## 1.5. Req 24.10 и Req 2.4 — непроверяемые формулировки

**Было (24.10):**
> 10. WHEN Synthetic_Singer generates delayed audio, THE Scoring_Engine SHALL produce rhythm_score significantly lower than pitch_score

**Стало:**
> 10. WHEN Synthetic_Singer generates audio delayed by +300 ms, THE Scoring_Engine SHALL produce rhythm_score < 60 AND pitch_score ≥ 90

**Было (2.4):**
> 4. FOR ALL notes in the chart, THE UI_Display SHALL render note boundaries aligned to audio events within human perception threshold (50 milliseconds)

**Стало:**
> 4. THE System SHALL provide a documented manual verification procedure in which an operator confirms, by sight and hearing on at least three charts with differing BPM and GAP values, that rendered note boundaries align with audio events; this criterion is verified manually and SHALL NOT be automated

## 1.6. Req 6.6 — захардкоженный внешний URL и молчаливое скачивание

**Было:**
> 6. IF the rmvpe.onnx model is missing, THEN THE Pitch_Engine SHALL download it from https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.onnx to ~/.cache/singer/models/rmvpe.onnx

**Стало:**
> 6. IF a neural backend model file is missing, THEN THE Pitch_Engine SHALL read its download URL from models.<backend>.url in Config_Store, present the URL and target path to the user, and download it ONLY after explicit user confirmation; THE Pitch_Engine SHALL NOT download any file automatically without confirmation

## 1.7. Новые требования — то, чего в документе нет

**Req 1.20:**
> 20. WHEN #START or #END headers are present, THE Chart_Parser SHALL store them as playback region boundaries and SHALL NOT shift any note timings

**Req 1.21:**
> 21. WHEN more than one #BPM header is present (tempo map), THE Chart_Parser SHALL log a warning naming the unsupported feature and use the first #BPM value

**Req 1.22:**
> 22. FOR a corpus of at least 50 real community UltraStar charts, THE Chart_Parser SHALL complete parsing without any unhandled exception, and SHALL produce a warning report listing every non-fatal issue encountered

**Req 11.6 — задать роль метрики `coverage`, которая сейчас определена и нигде не используется:**
> 6. WHEN a note's coverage is below alignment.missed_note_coverage from Config_Store, THE Scoring_Engine SHALL mark the note as missed, assign it the minimum score for every dimension, and exclude its pitch error from intonation statistics so that unsung notes do not distort systematic-bias reporting

**Req 24.16 и 24.17 — недостающие сценарии:**
> 16. WHEN the input is silence, THE Scoring_Engine SHALL produce total_score ≈ 0 and coverage ≈ 0 without raising an exception
> 17. WHEN the input is white noise, THE Voicing_Gate SHALL reject substantially all frames and THE Scoring_Engine SHALL produce total_score ≈ 0 without raising an exception

**Новый раздел в конце документа, перед разделом Requirements или после него:**

```markdown
## Non-Goals (out of scope for MVP)

The following are explicitly out of scope. Do not implement, design for, or add
tasks for them:

- Source separation (Demucs or any equivalent)
- Speech recognition / lyric alignment (Whisper, WhisperX)
- Automatic singing transcription or chart generation (SOME, ROSVOT)
- Any LLM in the scoring path
- Training any machine learning model
- Network features, accounts, leaderboards, cloud sync
```

---

# ЧАСТЬ 2 — design.md

## 2.1. Единицы измерения в гистерезисе (БЛОКИРУЮЩИЙ, строки ~963–978)

`costs[k]` вычисляется в **центах** через `1200 × log2(...)`, а `hysteresis_semitones = 0.35` задан в **полутонах**. Сравнение вычитает 0.35 цента вместо 35. Гистерезис фактически не работает, и ни один существующий тест этого не поймает.

Исправь так, чтобы единицы совпадали. Приведи стоимость к полутонам:

```python
            if errors:
                costs[k] = np.median(errors) / 100.0   # cents -> semitones
            else:
                costs[k] = float('inf')
```

и оставь сравнение с `hysteresis_semitones` как есть. Либо, если предпочитаешь работать в центах, переименуй параметр в `hysteresis_cents` со значением `35.0` и обнови `config/default.yaml` и Req 12.4. **Выбери один вариант и примени его согласованно во всех трёх файлах.**

Добавь в докстринг `compute_offset` явную строку о единицах: `cost is expressed in semitones`.

## 2.2. Захардкоженный делитель в duration_score (строка ~1207)

**Было:**
```python
        duration_score = 100.0 / (1.0 + (duration_error / 0.5) ** 2)
```

**Стало:**
```python
        duration_score = 100.0 / (
            1.0 + (duration_error / self.config.duration_d50) ** 2
        )
```

Добавь в `config/default.yaml` в секцию `scoring`: `duration_d50: 0.5`.

## 2.3. TODO вместо реализации onset (строка ~1261)

`onset_error_ms=None,  # TODO: spectral flux detection` — Req 14.3 и задача 12.2 требуют реального вычисления.

Реализуй метод `_compute_onset_error` со следующим контрактом и вызывай его вместо `None`:

- принимает кадры окна, ноту и аудиобуфер ноты;
- если первый символ слога — согласная (по таблице гласных для латиницы и кириллицы, вынесенной в конфиг), возвращает `None`;
- иначе находит пик спектрального потока в окне `[t0 − tol_pre, t0 + tol_post]` и возвращает `peak_time_ms − note.start_ms`;
- если пик не найден, возвращает `None`.

Ни при каких условиях не оставляй TODO в коде дизайна.

## 2.4. Duration и stability считаются по неверному набору кадров (строки ~1190, 1215, 1220)

Сейчас используется `alignment.frames` — все озвученные кадры окна, включая спетые совершенно не той высотой. Req 15.1 требует `valid frame`. Как написано сейчас, нота, спетая мимо на полтона, получает полный `duration_score`.

Замени `alignment.frames` на `alignment.valid_frames` в трёх местах: вычисление `actual_duration_ms`, вызов `_compute_residual_without_vibrato`, вызов `_compute_residual`.

Добавь защиту: если `len(alignment.valid_frames) < 2`, то `actual_duration_ms = 0.0`, а `stability_score = None`.

## 2.5. Отсутствующий ключ конфигурации

`leakage_threshold_db` используется детектором просачивания и упомянут в Req 4.3, но отсутствует в `config/default.yaml`. Добавь секцию:

```yaml
leakage:
  threshold_db: -40.0
  test_tone_hz: 440.0
  test_tone_duration_s: 1.0
  test_tone_level_db: -20.0
```

Проверь заодно, что каждый `self.config.<...>`, встречающийся в коде дизайна, имеет соответствующий ключ в `config/default.yaml`. Составь этот список и приложи к отчёту.

## 2.6. Рассогласование временных окон между модулями

`compute_offset` собирает кадры строго в `[note.start_ms, note.end_ms]`, а `NoteAligner.align` использует окно `[t0 − tol_pre, t1 + tol_post]`. При исполнении с задержкой 300 мс (сценарий 24.10) оценщик октавы получит почти пустые выборки и выберет произвольное `k`.

Приведи `compute_offset` к тому же окну, что и alignment:

```python
                note_frames = [
                    f for f in frames
                    if (note.start_ms - self.config.tol_pre_ms
                        <= f.song_time_ms
                        <= note.end_ms + self.config.tol_post_ms)
                    and f.voiced
                ]
```

`TransposeConfig` должен получить доступ к тем же допускам, что и `AlignmentConfig` — либо через общий объект, либо через явные поля с теми же значениями из конфига.

## 2.7. Двухпроходный порядок скоринга — зафиксировать явно

В дизайне нет описанной последовательности, из-за чего в tasks.md порядок получился неверным (см. 3.1). Добавь в design.md раздел «Scoring Pipeline Order» с этим текстом:

```
Pass 1 — octave estimation (per phrase):
    input:  raw post-gated PitchFrame list, chart phrases
    output: k_phrase for each phrase
    note:   operates on RAW voiced frames, NOT on alignment output.
            No pitch tolerance is applied at this stage.

Pass 2 — alignment and scoring (per note):
    input:  raw post-gated PitchFrame list, note, k_phrase of its phrase
    output: NoteAlignment (coverage, occupancy) and NoteScore

The two passes MUST NOT be merged. Alignment depends on k_phrase; k_phrase
must never depend on alignment output. Any implementation where align() is
called with the default octave_offset=0 during scoring is incorrect.
```

Убери значение по умолчанию `octave_offset: int = 0` из сигнатуры `NoteAligner.align` — сделай параметр обязательным, чтобы забыть его стало невозможно.

---

# ЧАСТЬ 3 — tasks.md

## 3.1. Неверный порядок задач (БЛОКИРУЮЩИЙ)

Задача 10 (alignment) стоит раньше задачи 11 (октавная нормализация), волны 14 и 15. Но occupancy в 10.1 считается через «pitch error ≤ tolerance», а корректная ошибка требует `k_phrase`. Следствие: при исполнении на октаву ниже `occupancy ≈ 0` → `rhythm_score ≈ 0` → сценарий 24.6 провалится даже при полностью верной формуле высоты.

Поменяй задачи местами: **сначала октавная нормализация, затем выравнивание.**

- Задача 10 → «Phrase-level octave normalization» (бывшая 11)
- Задача 11 → «Note alignment without global DTW» (бывшая 10)
- В графе `waves`: `{"id": 14, "tasks": ["10.1"]}` теперь означает нормализацию, `{"id": 15, ...}` — выравнивание. Проверь, что зависимости не перепутаны после перенумерации.
- В новой задаче выравнивания добавь строку: «Принимает `k_phrase` как обязательный аргумент; вызов с `octave_offset=0` по умолчанию запрещён».

## 3.2. Захардкоженные числа в формулировках задач

Задачи 7.2, 7.3 и 12.2 содержат конкретные значения (`c50=40 cents`, `gamma=1.0`, `s50=35 cents`, `±15%`, `<250ms`, `default 30ms`, `buffer_size=2048`, `hop_size=160`). Задача, сформулированная так, порождает константы в коде, а задача 17.3 требует «zero hardcoded values».

Замени все такие вхождения на ссылки вида «из `config/default.yaml`, ключ `scoring.pitch_c50_cents`». Значения остаются только в самом YAML.

Добавь в задачу 17.3 конкретную проверку:

> Запустить grep по `singer/scoring/`, `singer/pitch/`, `singer/audio/` на числовые литералы, отличные от 0, 1, 2, 100, 1200, 440, 60, 69, 12. Каждое найденное вхождение либо вынести в конфиг, либо снабдить комментарием `# math constant: <объяснение>`. Отчёт приложить.

## 3.3. Приёмочные тесты помечены как опциональные

Все задачи с `*` объявлены пропускаемыми «for faster MVP delivery». Под это попали 2.4 (≥50 реальных чартов), 15.3 (все синтетические сценарии) и 15.4 (детерминированность) — то есть вся приёмка. При этом неопциональная задача 17.3 требует, чтобы всё это было проверено. Документ противоречит сам себе.

Сними пометку `*` с задач **2.4, 15.3, 15.4**. Они обязательны.

Исправь текст в Notes:

> Tasks marked with `*` are optional test tasks that may be deferred. Tasks 2.4, 15.3 and 15.4 are NOT optional: they constitute the MVP acceptance criteria referenced by task 17.3 and must pass before the MVP is considered complete.

## 3.4. Чекпойнты отсутствуют в графе зависимостей

Задачи 4, 9 и 16 — чекпойнты, но их нет в `waves`. Раннер, исполняющий волны, пройдёт мимо задачи 3.4 с пометкой «CRITICAL: Do not proceed until synchronization is perfect».

Внеси чекпойнты в граф как отдельные волны-барьеры между соответствующими группами:

```json
{ "id": 5,  "tasks": ["4"],  "barrier": true },
{ "id": 14, "tasks": ["9"],  "barrier": true },
{ "id": 25, "tasks": ["16"], "barrier": true }
```

Перенумеруй остальные волны так, чтобы барьер стоял строго между задачей 3.4 и задачей 5.1, между 8.4 и первой задачей скоринга, и между последним тестом и задачей 17.1. Каждый барьер обязан требовать явного подтверждения пользователя.

## 3.5. Остатки неприменённых правок

- Задача 8.2: «RMVPE backend ... with model auto-download from HuggingFace» → заменить на «с загрузкой по URL из конфига и только после явного подтверждения пользователя (Req 6.6)».
- Задача 8.3: «Test on synthetic data and public datasets (MIR-1K, MDB-stem-synth, PTDB-TUG)» → «Test on synthetic data; additionally on public datasets when present at the configured path (Req 10.9)».
- Добавить в задачу 2.2 подпункты: обработка `#START`/`#END` без сдвига нот (Req 1.20) и предупреждение при нескольких `#BPM` (Req 1.21).
- Добавить в задачу 12.2 вычисление `onset_error_ms` через спектральный поток вместо TODO (Req 14.3).
- Добавить в задачу 10/11 (выравнивание) обработку `missed note` по порогу `coverage` (Req 11.6).
- Добавить в задачу 15.3 сценарии «тишина» и «белый шум» со ссылками на Req 24.16 и 24.17.

---

# ЧАСТЬ 4 — ПРОВЕРКА ПОСЛЕ ПРАВОК

Выполни каждую проверку и приложи вывод.

## 4.1. Grep: старый текст исчез

```
grep -n "significantly lower"                requirements.md design.md tasks.md
grep -n "WHEN a note onset is detected"      requirements.md design.md tasks.md
grep -n "huggingface.co"                     requirements.md design.md tasks.md
grep -n "FOR ALL benchmark runs"             requirements.md design.md tasks.md
grep -n "TODO"                               design.md
grep -n "duration_error / 0.5"               design.md
grep -n "octave_offset: int = 0"             design.md
grep -n "alignment.frames"                   design.md
```

Все восемь команд должны вернуть пустой результат.

## 4.2. Grep: новый текст на месте

```
grep -n "k_phrase"                    requirements.md design.md
grep -n "69 + 12"                     requirements.md design.md
grep -n "leakage"                      design.md | grep -i "threshold_db"
grep -n "Non-Goals"                    requirements.md
grep -n "Scoring Pipeline Order"       design.md
grep -c "valid_frames"                 design.md
```

Каждая команда должна вернуть непустой результат.

## 4.3. Согласованность трёх документов

Составь таблицу: для каждого из 27+ требований — номер требования, раздел design.md, который его реализует, и номер задачи в tasks.md. Явно перечисли:

- требования без задачи;
- требования без раздела в дизайне;
- задачи, не ссылающиеся ни на одно требование;
- значения, встречающиеся более чем в одном файле, и подтверждение, что они совпадают (`c50`, `s50`, гистерезис, допуски окна, `golden_weight`, веса измерений).

## 4.4. Проверка сквозной логики октавы

Пройди по документам и подтверди письменно, что цепочка замкнута:

1. `compute_offset` использует сырые кадры и то же временное окно, что и alignment;
2. `k_phrase` передаётся в `align()` обязательным аргументом;
3. `k_phrase` применяется в вычислении `err_cents` для pitch score;
4. `k_phrase` применяется в `_compute_residual` для stability;
5. `k_phrase` записывается в `NoteScore.octave_offset` и в таблицу `note_scores`;
6. единицы `cost` и `hysteresis` совпадают;
7. в tasks.md нормализация стоит раньше выравнивания.

Если хотя бы один пункт не выполняется — цепочка разорвана, и сценарий 24.6 провалится. Исправь до отчёта.

---

# ОТЧЁТ

По завершении верни строго такую структуру, без похвал и без «Отлично»:

1. **Применено:** список из 16 пунктов с отметкой «да / нет / частично» и, для частичных, причина.
2. **Вывод grep-проверок** 4.1 и 4.2, дословно.
3. **Таблица трассируемости** из 4.3 с явным перечнем расхождений.
4. **Ответ по семи пунктам** из 4.4.
5. **Расхождения, которые ты не смог устранить**, и почему.
6. **Вопросы,** если правка противоречит чему-то, чего я не учёл. Не решай такие случаи сам — спроси.

Не переходи к реализации. После отчёта остановись и жди подтверждения.
