"""Задача 15.4 — детерминизм.

Req 22.1 + task 15.4: **два идентичных запуска на одном и том же WAV →
абсолютно идентичный** PerformanceResult.  Никаких seed'ов не передаём —
детерминизм должен быть алгоритмическим.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any

import pytest

from singer.engine import PerformanceResult
from singer.pitch import YinBackend

from tests.fixtures.singer import SyntheticSinger


NOTES: list[tuple[float, float, int]] = [
    (0, 400, 60),
    (500, 400, 64),
    (1000, 400, 67),
    (1500, 400, 72),
]


def _flatten(r: PerformanceResult) -> dict[str, Any]:
    """Сериализовать PerformanceResult в JSON-пригодный dict без объектов.

    Используем dataclasses.asdict, потому что он рекурсивно разворачивает
    вложенные датаклассы (PerformanceScore → list[list[NoteScore]]).
    Неподходящие поля (chart_hash, engine_config) выкидываем — они могут
    отличаться из-за случайных имён файлов.
    """
    d: dict[str, Any] = {}
    for f in dataclasses.fields(r):
        val = getattr(r, f.name)
        if f.name in {"chart_hash", "engine_config", "backend_name",
                      "duration_ms", "n_16k_blocks", "n_pitch_frames",
                      "n_xruns", "pitch_ms_per_block", "trace",
                      # Run-specific provenance, not scores: started_at changes
                      # the trace filename and trace_path/db_id with it, by
                      # design (commit 15.1.3).  Score determinism compares
                      # the score payload only.
                      "trace_path", "db_id"}:
            continue
        if f.name == "score" and val is not None:
            # score — тоже датакласс
            d[f.name] = dataclasses.asdict(val)
        else:
            # Остальные поля (transposes, backend_diagnostics) — примитивы или
            # списки простых типов, deepcopy на всякий случай.
            d[f.name] = copy.deepcopy(val)
    return d


def test_same_input_same_output_identical(tmp_path):
    """Два идентичных рендера из одного SyntheticSinger + два независимых запуска
    run_offline → результат идентичен byte-for-byte.

    **Замечание Req 22.1 — почему не фиксируем seed:**
    В scoring/pitch/audio не должно быть никаких rand()/shuffle(), поэтому
    ``seed`` НЕ передаётся в бэкенд, в engine, в SyntheticSinger. Если тест
    провалится — значит, где-то появился не детерминированный вызов и это
    реальный баг, который нужно чинить, а не маскировать ``np.random.seed``.
    """
    singer = SyntheticSinger.with_notes(NOTES).perfect()

    chart_a, wav_a = singer.render(tmp_path, stem="a")
    chart_b, wav_b = singer.render(tmp_path, stem="b")

    r_a = singer.run_offline(wav_a, chart_a)
    r_b = singer.run_offline(wav_b, chart_b)

    flat_a = _flatten(r_a)
    flat_b = _flatten(r_b)

    # Grab score sub-dicts before the strict assert, for granular failure messages.
    score_a = flat_a["score"]
    score_b = flat_b["score"]
    # Top-level keys check before full equality assert
    for k in ("score", "n_notes_total", "n_notes_scored", "total_weight",
              "mean_signed_error"):
        assert score_a.get(k) == score_b.get(k), f"score.{k} differs: {score_a.get(k)!r} vs {score_b.get(k)!r}"

    # Самый строгий assert — сравниваем сериализованный dict как есть.
    # Если упадёт, следующие 4 более гранулярных assert'а помогут понять где.
    assert flat_a == flat_b, "Два идентичных запуска дали разный PerformanceResult (см. след. asserts)"

    # Granular per-note checks (note_scores is a FLAT list: aggregate.py)
    ns_a = score_a["note_scores"]
    ns_b = score_b["note_scores"]
    # n_notes_total already checked above; now check the flat list length matches
    assert len(ns_a) == len(ns_b), f"Different note count: {len(ns_a)} vs {len(ns_b)}"
    for ni, (note_a, note_b) in enumerate(zip(ns_a, ns_b)):
        for field_name in ("pitch_score", "rhythm_score", "duration_score",
                           "stability_score", "signed_error_cents",
                           "median_err_cents",
                           "actual_duration_ms", "onset_error_ms",
                           "final_score",
                           "vibrato_detected", "vibrato_rate_hz",
                           "vibrato_extent_cents"):
            assert note_a.get(field_name) == note_b.get(field_name), (
                f"Note {ni}: {field_name} differs "
                f"→ {note_a.get(field_name)!r} vs {note_b.get(field_name)!r}"
            )


def test_same_wav_file_run_twice_identical(tmp_path):
    """Run the SAME wav file twice through independent engine runs.

    No backend is passed — run_in_memory creates a fresh YinBackend via the
    standard ConfigStore path each time (matches production).
    """
    singer = SyntheticSinger.with_notes(NOTES).perfect()
    chart, wav = singer.render(tmp_path, stem="once")

    r1 = singer.run_offline(wav, chart)
    r2 = singer.run_offline(wav, chart)

    assert _flatten(r1) == _flatten(r2), "Same wav run twice produced different results"
