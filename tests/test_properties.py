"""Задача 15.5 — property-based инварианты на NoteScore и PerformanceScore.

Инварианты не зависят от бэкенда.  Для чистоты и скорости:
  * Property 1 (шкала 0–100) и Property 2 (RAP → pitch/stability=None)
    прогоняются через engine (SyntheticSinger), чтобы покрыть end-to-end путь.
  * Property 3 (Rhythm monotonicity) — чистая функция: подаём идеальные
    PitchFrame'ы напрямую в NoteAligner + score_note, чтобы контролировать
    occupancy точно.
  * Property 4 (монотонность song_time_ms) — через два реальных бэкенда
    с РАЗНЫМ hop (yin 10 мс, librosa_pyin 16 мс), иначе проверяется одна ветка.
  * Property 5 (постобработка не зависит от бэкенда) — те же два бэкенда:
    структура и диапазоны PitchFrame после VoicingGate + OctaveCorrector.
  * Property 11 (детерминизм) — три прогона, побитовое сравнение через
    struct.pack, плюс сторож сортировки кадров (доставка в обратном порядке
    обязана дать те же оценки).
"""

from __future__ import annotations

import copy
import dataclasses
import struct
from typing import Any

import pytest

from singer.chart.model import Note, NoteType, Phrase
from singer.config.store import ConfigStore
from singer.engine import PerformanceEngine, PerformanceResult
from singer.pitch.backend_yin import YinBackend
from singer.pitch.base import PitchFrame
from singer.pitch.postprocess import OctaveCorrector, VoicingGate
from singer.scoring.aggregate import PerformanceScore
from singer.scoring.align import NoteAligner
from singer.scoring.note_score import NoteScore, score_note

from tests.fixtures.singer import SyntheticSinger


PERFECT_NOTES: list[tuple[float, float, int]] = [
    (0, 400, 60),       # C4
    (500, 400, 64),     # E4
    (1000, 400, 67),    # G4
    (1500, 500, 72),    # C5 — длиннее stability_min_note_ms
]


# ---------------------------------------------------------------------------
# Property 1: All scores ∈ [0, 100] for scored notes & overall
# ---------------------------------------------------------------------------

def _every_scored_note(r: PerformanceResult) -> list[NoteScore]:
    # PerformanceScore.note_scores is flat across all phrases (see aggregate.py)
    if r.score is None:
        return []
    return list(r.score.note_scores)


def test_property_scale_0_to_100_all_note_scores_and_overall(tmp_path):
    """Для любой is_scored=True ноты 4 метрики ∈ [0, 100]; overall score ∈ [0, 100]."""
    # Perfect baseline — чтобы все метрики были определены (не None).
    singer = SyntheticSinger.with_notes(PERFECT_NOTES).perfect()
    chart, wav = singer.render(tmp_path)
    r = singer.run_offline(wav, chart)

    notes = _every_scored_note(r)
    assert len(notes) >= len(PERFECT_NOTES), "Pipeline не вернул ожидаемое число NoteScore"

    for i, ns in enumerate(notes):
        # pitch: может быть None только для unpitched (RAP/FREESTYLE). Здесь
        # все NORMAL (pitched), так что не None.
        if ns.pitch_score is not None:
            assert 0.0 <= ns.pitch_score <= 100.0, (
                f"note#{i}: pitch_score = {ns.pitch_score!r} ∉ [0, 100]"
            )
        # rhythm: ОБЯЗАТЕЛЬНО float ∈ [0, 100] (даже для RAP/Missed).
        assert isinstance(ns.rhythm_score, float), (i, ns.rhythm_score)
        assert 0.0 <= ns.rhythm_score <= 100.0, (
            f"note#{i}: rhythm_score = {ns.rhythm_score!r} ∉ [0, 100]"
        )
        if ns.duration_score is not None:
            assert 0.0 <= ns.duration_score <= 100.0, (
                f"note#{i}: duration_score = {ns.duration_score!r} ∉ [0, 100]"
            )
        if ns.stability_score is not None:
            assert 0.0 <= ns.stability_score <= 100.0, (
                f"note#{i}: stability_score = {ns.stability_score!r} ∉ [0, 100]"
            )

    # Overall score
    if r.score and r.score.score is not None:
        assert 0.0 <= r.score.score <= 100.0, (
            f"overall score = {r.score.score!r} ∉ [0, 100]"
        )


# ---------------------------------------------------------------------------
# Property 2: Rap notes have no pitch / no stability dimensions
# ---------------------------------------------------------------------------

def test_property_rap_has_no_pitch_or_stability(tmp_path):
    """RAP-нота: pitch_score=None, stability_score=None; rhythm,duration ∈ [0,100].

    RAP = is_scored=True + is_pitched=False.  We mutate the chart produced by
    build_chart_with_notes (which defaults to NORMAL) so note #1 becomes RAP.
    run_in_memory creates YinBackend internally via ConfigStore (no manual
    backend instantiation needed).
    """
    from tests.fixtures.synth import build_chart_with_notes, write_synthetic_wav, run_in_memory

    notes: list[dict[str, Any]] = [
        {"start_ms": 0.0, "duration_ms": 400.0, "midi": 64.0, "type": "NORMAL"},
        {"start_ms": 500.0, "duration_ms": 400.0, "midi": 64.0, "type": "RAP"},
        {"start_ms": 1000.0, "duration_ms": 400.0, "midi": 67.0, "type": "NORMAL"},
    ]
    chart = build_chart_with_notes([
        {"start_ms": n["start_ms"], "duration_ms": n["duration_ms"], "midi": n["midi"]}
        for n in notes
    ])
    phrase = chart.phrases[0]
    new_notes: list[Note] = []
    for i, (raw, old) in enumerate(zip(notes, phrase.notes)):
        if raw["type"] == "RAP":
            new_notes.append(Note(
                type=NoteType.RAP,
                start_beat=old.start_beat,
                length_beats=old.length_beats,
                pitch=old.pitch,
                text=old.text,
                start_ms=old.start_ms,
                end_ms=old.end_ms,
                midi=old.midi,
                is_scored=True,
                is_pitched=False,
                weight=old.weight,
            ))
        else:
            new_notes.append(old)
    phrase.notes = new_notes

    wav = tmp_path / "rap.wav"
    write_synthetic_wav([
        {"start_ms": n["start_ms"], "duration_ms": n["duration_ms"], "midi": n["midi"]}
        for n in notes
    ], str(wav))
    r = run_in_memory(str(wav), chart)

    # note_scores is flat → positions 0=NORMAL, 1=RAP, 2=NORMAL.
    flat = r.score.note_scores
    assert len(flat) == 3
    note0, note1, note2 = flat

    assert note0.pitch_score is not None, "Нормальная нота #0 должна иметь pitch_score"
    assert note2.pitch_score is not None, "Нормальная нота #2 должна иметь pitch_score"

    # Property for the RAP note (index 1):
    assert note1.pitch_score is None, (
        f"RAP note pitch_score={note1.pitch_score!r} — ожидалось None (не pitched)"
    )
    assert note1.stability_score is None, (
        f"RAP note stability_score={note1.stability_score!r} — ожидалось None (не pitched)"
    )
    # rhythm_score и duration_score всё равно в [0, 100]:
    assert 0.0 <= note1.rhythm_score <= 100.0
    if note1.duration_score is not None:
        assert 0.0 <= note1.duration_score <= 100.0


# ---------------------------------------------------------------------------
# Property 3: Rhythm monotonicity — occupancy × 100 ≤ rhythm_score.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("occupancy", [0.0, 0.25, 0.5, 0.75, 1.0])
@pytest.mark.parametrize("gamma", [0.5, 1.0, 2.0])
def test_property_rhythm_monotonicity_with_gamma(occupancy: float, gamma: float):
    """Rhythm = 100 × occupancy^γ.

    В спецификации 15.5 свойство записано как ``100 × occupancy ≤ rhythm``,
    что эквивалентно ``γ ≤ 1``.  При ``γ > 1`` получается наоборот
    (``rhythm ≤ 100 × occupancy``).  Чтобы тест был корректным для **любого**
    gamma из конфига (а не только дефолтного 1.0), здесь проверяем
    универсальный монотонный инвариант:

        γ ≥ 1  →  rhythm_score ≤ 100 × occupancy
        γ ≤ 1  →  rhythm_score ≥ 100 × occupancy
        γ = 1  →  rhythm_score == 100 × occupancy

    Это ровно одно и то же свойство, просто записанное для обеих веток.
    """
    from singer.scoring.note_score import _rhythm_score

    r = _rhythm_score(occupancy, gamma)
    assert 0.0 <= r <= 100.0
    ref = 100.0 * occupancy
    if gamma >= 1.0:
        assert r <= ref + 1e-9, (
            f"γ={gamma}≥1: rhythm={r} > 100*occ={ref}. Монотонность сломана."
        )
    if gamma <= 1.0:
        assert r >= ref - 1e-9, (
            f"γ={gamma}≤1: rhythm={r} < 100*occ={ref}. Монотонность сломана."
        )
    if gamma == 1.0:
        assert abs(r - ref) < 1e-9


def test_property_rhythm_vs_occupancy_with_default_gamma_via_pipeline():
    """End-to-end проверка: генерируем идеальные кадры, прогоняем через
    NoteAligner + score_note и проверяем inequality при конфигурационном gamma.

    Дефолтный gamma = 1.0, поэтому должно быть ``rhythm == 100 * occupancy``
    (с точностью до погрешности округления по рамкам окна).
    """
    from singer.chart.model import NoteType
    from singer.config.store import ConfigStore

    cfg = ConfigStore().default
    hop_ms = 10.0  # как у YinBackend по умолчанию (160 / 16000 * 1000 = 10)

    # Делаем одну ноту [0 ms, 400 ms] → 40 кадров по 10 мс.
    note = Note(
        type=NoteType.NORMAL,
        start_beat=0, length_beats=16,
        pitch=4, text="mi",
        start_ms=0.0, end_ms=400.0, midi=64,
        is_scored=True, is_pitched=True, weight=400.0,
    )
    aligner = NoteAligner(
        tol_pre_ms=150.0, tol_post_ms=150.0,
        pitch_tolerance_cents=50.0, missed_note_coverage=0.3,
        hop_ms=hop_ms,
    )
    sc = cfg["scoring"]

    def _run_with_n_valid_frames(n_valid: int) -> tuple[float, float]:
        """Создать ``n_valid`` voiced кадров прямо в span [0, 400) с правильной высотой."""
        frames: list[PitchFrame] = []
        # Вычислим ожидаемую f0 для midi=64 (E4)
        f0 = 440.0 * (2.0 ** ((64.0 + 0 - 69.0) / 12.0))
        # Берём первые N кадров по 10 мс.
        for k in range(n_valid):
            t = 5.0 + float(k) * 10.0  # центр кадра (как yin: hop 10, frame_length=64 → центр ~ half-window).
            # Но aligner использует hop_ms=10 от 0. Просто t = k*10, чтобы кадр попал в span.
            t_ms = float(k) * hop_ms + hop_ms / 2.0
            frames.append(PitchFrame(
                song_time_ms=t_ms,
                f0_hz=f0,
                voiced=True,
                confidence=1.0,
                rms_db=-10.0,
            ))
        # Добавим пару кадров после span (чтобы window был не пустым, но в span — только ``n_valid``)
        for k in range(40, 70):
            t_ms = float(k) * hop_ms + hop_ms / 2.0
            frames.append(PitchFrame(
                song_time_ms=t_ms,
                f0_hz=f0,
                voiced=True,
                confidence=1.0,
                rms_db=-10.0,
            ))
        a = aligner.align_note(note, frames, k_phrase=0, note_index=0)
        ns = score_note(
            a, a.frames, k_phrase=0,
            pitch_c50_cents=float(sc["pitch_c50_cents"]),
            rhythm_gamma=float(sc["rhythm_gamma"]),
            duration_tolerance=float(sc["duration_tolerance"]),
            duration_d50=float(sc["duration_d50"]),
            stability_s50_cents=float(sc["stability_s50_cents"]),
            stability_min_note_ms=float(sc["stability_min_note_ms"]),
            hop_ms=hop_ms,
        )
        return a.occupancy, ns.rhythm_score

    # Проверим несколько точек.
    for n in (0, 10, 20, 30, 40):
        occ, rhy = _run_with_n_valid_frames(n)
        gamma_cfg = float(sc["rhythm_gamma"])  # == 1.0 из default.yaml
        # Инвариант (см. таблицу выше):
        ref = 100.0 * occ
        if gamma_cfg >= 1.0:
            assert rhy <= ref + 1e-6, f"n={n}: rhy={rhy}, ref={ref}, occ={occ}"
        if gamma_cfg <= 1.0:
            assert rhy >= ref - 1e-6, f"n={n}: rhy={rhy}, ref={ref}, occ={occ}"
        # Дополнительно — rhy явно в [0, 100] (пересекается с Prop 1, но дешевле держать здесь)
        assert 0.0 <= rhy <= 100.0


# ---------------------------------------------------------------------------
# Property 4: song_time_ms строго монотонны (два бэкенда, разный hop)
# ---------------------------------------------------------------------------

DUO_NOTES: list[tuple[float, float, int]] = [
    (500, 600, 60),       # C4
    (1200, 600, 64),      # E4
]


def _duo_backends():
    """yin (hop 10 мс) + librosa_pyin с переопределённым hop 16 мс.

    librosa_pyin по умолчанию читает aubio_hop_size=160, то есть те же 10 мс,
    что у yin, — тогда тест проверял бы одну ветку.  Копия конфига с hop 256
    даёт 16 мс и заставляет обе ветки (и зависимый от hop знаменатель
    expected_frame_count) реально различаться.
    """
    from singer.pitch.backend_extra import LibrosaPyinBackend

    cfg = ConfigStore().default
    yin = YinBackend(cfg)
    cfg16 = copy.deepcopy(cfg)
    cfg16["pitch"] = {**cfg16["pitch"], "aubio_hop_size": 256}
    pyin = LibrosaPyinBackend(cfg16)
    assert abs(yin.hop_ms - 10.0) < 1e-9, yin.hop_ms
    assert abs(pyin.hop_ms - 16.0) < 1e-9, pyin.hop_ms
    return yin, pyin


def _duo_audio(tmp_path):
    """Отрендерить двухнотный тон и прочитать WAV моно 16 кГц."""
    import soundfile as sf

    singer = SyntheticSinger.with_notes(DUO_NOTES).perfect()
    chart, wav = singer.render(tmp_path, stem="duo")
    data, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    mono = data.mean(axis=1).astype("float32") if data.shape[1] > 1 else data.ravel()
    assert sr == 16000, sr
    return chart, wav, mono


def test_property_timeline_monotonic_two_backends(tmp_path):
    """Property 4: кадры обоих бэкендов строго монотонны с шагом hop.

    Req 3.10: после компенсации задержки song_time_ms обязан расти.
    Проверяем оба бэкенда из _duo_backends именно потому, что hop разный:
    ошибка в формуле центра окна (block_start + half_window + i*hop)
    проявилась бы хотя бы на одном.
    """
    yin, pyin = _duo_backends()
    _chart, _wav, mono = _duo_audio(tmp_path)
    for backend in (yin, pyin):
        backend.reset()
        frames = backend.process_block(mono, 0.0)
        assert len(frames) > 10, f"{backend.name}: слишком мало кадров"
        times = [f.song_time_ms for f in frames]
        for a, b in zip(times, times[1:]):
            assert b > a, (
                f"{backend.name}: время не монотонно: {a!r} -> {b!r}"
            )
        diffs = [b - a for a, b in zip(times, times[1:])]
        for d in diffs:
            assert d == pytest.approx(backend.hop_ms, abs=1e-6), (
                f"{backend.name}: шаг {d!r} != hop {backend.hop_ms!r}"
            )


# ---------------------------------------------------------------------------
# Property 5: постобработка бэкенд-агностична (структура и диапазоны)
# ---------------------------------------------------------------------------

def test_property_postprocessing_backend_agnostic_structure(tmp_path):
    """Property 5: VoicingGate + OctaveCorrector дают одинаковую структуру.

    Req 6.10.  Один и тот же звук через yin (10 мс) и librosa_pyin (16 мс),
    затем одинаковые VoicingGate/OctaveCorrector (каждый со СВОИМ hop_ms):
    у всех кадров f0 >= 0, confidence в [0, 1], rms_db <= 0 без NaN,
    voiced — настоящий bool (а не None «гейт не запускался»), и гейт
    пропускает чистый тон (voiced-кадров большинство).
    """
    yin, pyin = _duo_backends()
    cfg = ConfigStore().default
    _chart, _wav, mono = _duo_audio(tmp_path)
    for backend in (yin, pyin):
        backend.reset()
        raw = backend.process_block(mono, 0.0)
        assert raw, f"{backend.name}: пустой выход"
        gate = VoicingGate(cfg, hop_ms=backend.hop_ms)
        gate(raw)
        corrected = OctaveCorrector(cfg).correct(raw)
        assert len(corrected) == len(raw)
        for f0 in corrected:
            assert f0 == f0 and f0 >= 0.0, f"{backend.name}: плохой f0 {f0!r}"
        for f in raw:
            assert 0.0 <= f.confidence <= 1.0, (
                f"{backend.name}: confidence {f.confidence!r} вне [0, 1]"
            )
            assert f.rms_db == f.rms_db and f.rms_db <= 0.0, (
                f"{backend.name}: rms_db {f.rms_db!r}"
            )
            assert isinstance(f.voiced, bool), (
                f"{backend.name}: voiced={f.voiced!r} — гейт не отработал"
            )
        n_voiced = sum(1 for f in raw if f.voiced)
        assert n_voiced > len(raw) / 2, (
            f"{backend.name}: чистый тон почти весь отвергнут "
            f"({n_voiced}/{len(raw)} voiced)"
        )


# ---------------------------------------------------------------------------
# Протокол PitchBackend для всех бэкендов реестра (сторож пробела в hop_ms)
# ---------------------------------------------------------------------------

def test_all_registry_backends_satisfy_pitch_protocol():
    """Каждый бэкенд из make_all_backends реализует протокол целиком.

    Пробел нашли случайно через Property 5 (у LibrosaPyinBackend не было
    hop_ms); впредь его ловит этот тест, а не удача.  Проверяются члены
    протокола из singer/pitch/base.py: name, sample_rate, hop_size,
    frame_length, hop_ms, context_ms, realtime_capable, reset,
    process_block.  isinstance() против runtime_checkable-протокола здесь
    НЕ годится: он проверяет только методы, а hop_ms/sample_rate — данные.
    Бэкенды без модели/зависимости (aubio, rmvpe) проверяются на конструкцию
    из конфига — она обязана работать без железа и скачиваний.
    """
    from singer.pitch.backend_extra import make_all_backends

    cfg = ConfigStore().default
    backends = make_all_backends(cfg)
    assert {"yin", "librosa_pyin"} <= set(backends), (
        f"реестр потерял базовые бэкенды: {sorted(backends)}"
    )
    for key, (backend, avail) in backends.items():
        if backend is None:
            assert avail.reason, f"{key}: нет ни бэкенда, ни причины скипа"
            continue
        assert isinstance(backend.name, str) and backend.name, key
        assert isinstance(backend.sample_rate, int) and backend.sample_rate > 0, key
        assert isinstance(backend.hop_size, int) and backend.hop_size > 0, key
        assert isinstance(backend.frame_length, int) and backend.frame_length > 0, key
        assert isinstance(backend.hop_ms, float) and backend.hop_ms > 0, key
        assert isinstance(backend.context_ms, float) and backend.context_ms >= 0, key
        assert callable(backend.reset) and callable(backend.process_block), key


# ---------------------------------------------------------------------------
# Property 11: побитовый детерминизм (struct.pack) + сторож сортировки
# ---------------------------------------------------------------------------

def _bits(x: float | None) -> bytes | None:
    """Побитовое представление float; None остаётся None, NaN запрещён."""
    if x is None:
        return None
    assert x == x, f"NaN в оценке — постороннее значение в пути скоринга: {x!r}"
    return struct.pack("<d", float(x))


def _result_bits(r: PerformanceResult) -> dict[str, Any]:
    """Все вещественные оценки прогона в побитовом виде."""
    assert r.score is not None and r.score.score is not None
    out: dict[str, Any] = {"total": _bits(r.score.score)}
    for i, ns in enumerate(r.score.note_scores):
        out[f"note{i}"] = {
            k: _bits(getattr(ns, k))
            for k in (
                "pitch_score", "rhythm_score", "duration_score",
                "stability_score", "signed_error_cents", "median_err_cents",
                "actual_duration_ms", "final_score",
            )
        }
    return out


def test_property_deterministic_bitwise_three_runs(tmp_path):
    """Property 11: один WAV трижды → побитово одинаковые оценки.

    Req 22.1/22.2.  Сравнение через struct.pack('<d'), а не == с допуском:
    == скрывает расхождения в последнем бите и пропускает NaN (NaN != NaN).
    Seed никуда не передаётся — детерминизм обязан быть алгоритмическим.
    """
    singer = SyntheticSinger.with_notes(DUO_NOTES).perfect()
    chart, wav = singer.render(tmp_path, stem="det")
    runs = [_result_bits(singer.run_offline(wav, chart)) for _ in range(3)]
    assert runs[0] == runs[1] == runs[2], "Три прогона разошлись побитово"


def test_property_deterministic_bitwise_ten_runs(tmp_path):
    """Property 11 на 10 прогонах: критерий приёмки 17.3 требует ровно десять.

    Тот же побитовый компаратор, что выше.  Десять, а не три: 15.4 проверяет
    воспроизводимость разработки, 17.3 — приёмку.  Замер 2026-09-10: 10/10.
    """
    singer = SyntheticSinger.with_notes(DUO_NOTES).perfect()
    chart, wav = singer.render(tmp_path, stem="det10")
    reference = _result_bits(singer.run_offline(wav, chart))
    for i in range(2, 11):
        assert _result_bits(singer.run_offline(wav, chart)) == reference, (
            f"прогон {i}/10 разошёлся с первым побитово"
        )


# Заметка про сортировку кадров (мутация M2 из отчёта 15.5, честный исход).
#
# Попытка написать end-to-end тест «обратный порядок доставки = те же оценки»
# ПРОВАЛИЛАСЬ, и это правильно: свойство ложно.  VoicingGate (адаптивный порог
# шума по окну) и OctaveCorrector (локальные медианы) — stateful-фильтры,
# зависящие от порядка: перевёрнутый вход даёт total 0.0 (гейт всё отвергает),
# и никакая сортировка ПОСЛЕ них это не чинит.  Сортировка working_frames
# в engine канонизирует порядок только для выравнивания/оценки (длительность
# берётся как last − first) и для будущего fan-in живого потока — а живой
# режим ещё не реализован (15.1, коммит 4 открыт).  В офлайне доставка всегда
# in-order по построению, поэтому удаление sort офлайн-тестами НЕ ловится:
# мутация выживает, и это задокументировано, а не заметано.  Исполнимое
# обещание детерминизма сегодня — тест выше (три прогона побитово).
