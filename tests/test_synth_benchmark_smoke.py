"""Smoke-тесты benchmark: missing backends skipped, приводка к общей сетке, отчёт записан."""

from __future__ import annotations

import json

import numpy as np

from singer.config import ConfigStore
from singer.pitch.backend_extra import make_all_backends
from singer.pitch.benchmark import (
    AggregatedPerBackend,
    BenchmarkRunner,
    COMMON_HOP_MS,
    VDE_GUARD_FACTOR,
    resample_trace_to_common_grid,
)
from tests.fixtures.synth import FixtureFactory

def _cfg():
    """Реальный config/default.yaml через ConfigStore.

    Никакого локального yaml.safe_load: тест обязан читать конфиг тем же
    способом, что и продакшн-код, иначе test_config_completeness.py
    перестаёт сторожить то, что читает бенчмарк.
    """
    return ConfigStore().default


class TestResampleCommonGrid:
    def test_nearest_neighbour_identity_when_already_aligned(self):
        hop = COMMON_HOP_MS
        t_orig = np.arange(100.0) * hop
        f0 = 440.0 + np.arange(100.0) * 0.1
        v = np.ones(100, dtype=bool)
        t_common = np.arange(100.0) * hop
        f0_c, v_c = resample_trace_to_common_grid(t_orig, f0, v, t_common)
        np.testing.assert_allclose(f0_c, f0, atol=1e-6)
        np.testing.assert_array_equal(v_c, v)

    def test_denser_grid_produces_same_shapes(self):
        # Исходные 50 кадров по 20 мс -> общая 10 мс = 99 кадров.  Ближайший.
        t_orig = np.arange(50.0) * 20.0
        f0 = np.linspace(100, 200, 50)
        v = np.ones(50, dtype=bool)
        t_common = np.arange(100.0) * COMMON_HOP_MS
        f0_c, v_c = resample_trace_to_common_grid(t_orig, f0, v, t_common)
        assert f0_c.size == t_common.size == v_c.size == 100

class TestMissingBackendsSkipped:
    def test_backends_skip_without_crash(self):
        """make_all_backends не падает, отсутствующие бэкенды помечаются available=False."""
        cfg = _cfg()
        be_map = make_all_backends(cfg)

        # Собственный YIN не требует ни модели, ни сети -- он ВСЕГДА доступен,
        # иначе офлайн-режим невозможен.
        assert "yin" in be_map, sorted(be_map)
        assert be_map["yin"][1].available is True

        # librosa.pyin идёт в зависимостях, поэтому тоже обязан быть доступен.
        assert "librosa_pyin" in be_map, sorted(be_map)
        assert be_map["librosa_pyin"][1].available is True

        # Главный инвариант: ОСНОВНОЙ бэкенд из конфига обязан существовать и
        # быть доступен без скачанной модели — иначе на чистой машине
        # приложение стартует в нерабочем состоянии. Запасной обязан хотя бы
        # существовать: опечатка в default.yaml иначе всплывёт только тогда,
        # когда до него дойдёт очередь.
        primary = cfg["pitch"]["backend"]
        assert primary in be_map, (
            f"pitch.backend={primary!r} отсутствует среди бэкендов: {sorted(be_map)}"
        )
        assert be_map[primary][1].available is True, be_map[primary][1].reason
        fallback = cfg["pitch"]["fallback_backend"]
        assert fallback in be_map, (
            f"pitch.fallback_backend={fallback!r} отсутствует среди бэкендов: "
            f"{sorted(be_map)}"
        )
        # Для каждого backend: (backend_obj is None) XOR (available False, reason!="") —
        # мы не знаем, что установлено на машине пользователя (aubio), но прогон не падает.
        for name, (obj, avail) in be_map.items():
            if avail.available:
                assert obj is not None, f"{name}: available=True, но backend=None"
            # И наоборот: либо доступен, либо есть reason.

class TestBenchmarkSmoke:
    # Никакого skipif: ConfigStore резолвит config/ от корня репозитория,
    # а не от рабочего каталога, поэтому тест не имеет права молча
    # пропускаться при запуске pytest из другой папки.
    def test_runner_writes_report_to_disk(self, tmp_path):
        """Бенчмарк сохраняет отчёт: per_fixture.csv, aggregated.csv, summary.json, README.md, SVGs."""
        cfg = _cfg()
        factory = FixtureFactory(sample_rate=16000, duration_s=0.5)
        # Маленький набор: только 2 устойчивых тона (без SNR, без формантов) — чтобы быстро.
        fixes = factory.steady_tones([220.0, 660.0])
        runner = BenchmarkRunner(config=cfg, benchmark_root=tmp_path, fixtures=fixes)
        per_fix, aggs, out_dir = runner.run()
        # Выходные файлы существуют.
        required = ["per_fixture.csv", "aggregated.csv", "summary.json", "README.md"]
        for name in required:
            p = out_dir / name
            assert p.exists(), f"missing report file {name} in {out_dir}"
        # README.md содержит слово «Рекомендация» и «сетка» (доказывает, что не пустой).
        readme = (out_dir / "README.md").read_text(encoding="utf-8")
        assert "Рекомендация" in readme
        assert "%.3g мс" % COMMON_HOP_MS in readme
        # Aggregated имеет строки с собственным YIN.
        names = [a.backend for a in aggs]
        assert "yin" in names, names

        # Провенанс: отчёт обязан нести хеш конфига, и он обязан совпадать с
        # хешем того конфига, которым прогоняли. Без этого цифры отчёта нечем
        # привязать к порогам, по которым задача 8.4 выбирает бэкенд.
        summary = json.loads(
            (out_dir / "summary.json").read_text(encoding="utf-8")
        )
        assert summary["config_hash"] == ConfigStore.hash_of(cfg)
        assert f"`{summary['config_hash']}`" in readme


class TestReq256Guard:
    """Req 25.6 должен ВЫЧИСЛЯТЬСЯ, а не быть строкой в отчёте.

    Раньше _recommend просто дописывал в обоснование фразу «выбран
    swiftf0_onnx ... только если он не хуже VDE >2×», не проверяя условие.
    Отчёт утверждал то, чего код не делал, — а на этом отчёте задача 8.4
    выбирает основной бэкенд.
    """

    @staticmethod
    def _agg(name: str, vde: float, score: float) -> AggregatedPerBackend:
        return AggregatedPerBackend(
            backend=name,
            available=True,
            skip_reason="",
            n_fixtures_ran=1,
            avg_RPA=0.9,
            avg_RCA=0.9,
            avg_VDE=vde,
            avg_gross_octave=0.0,
            avg_p50_ms=1.0,
            avg_p99_ms=2.0,
            context_ms=64.0,
            weighted_score=score,
        )

    def _runner(self, tmp_path):
        return BenchmarkRunner(benchmark_root=tmp_path, fixtures=[])

    def test_guard_passes_network_backend_keeps_default(self, tmp_path):
        # VDE ровно на границе: 2× офлайнового — это ещё «не хуже».
        aggs = [
            self._agg("swiftf0_onnx", vde=0.10, score=1.0),
            self._agg("yin", vde=0.05, score=2.0),
        ]
        rec = self._runner(tmp_path)._recommend(aggs)
        assert rec["backend"] == "swiftf0_onnx"
        assert "пройден" in rec["guard_req_25_6"]
        assert "ПРОВАЛЕН" not in rec["guard_req_25_6"]

    def test_guard_fails_and_actually_changes_recommendation(self, tmp_path):
        # Чуть за границей — сетевой бэкенд обязан ПОТЕРЯТЬ статус дефолта,
        # несмотря на лучший weighted_score.
        aggs = [
            self._agg("swiftf0_onnx", vde=0.05 * VDE_GUARD_FACTOR + 0.001, score=1.0),
            self._agg("yin", vde=0.05, score=2.0),
        ]
        rec = self._runner(tmp_path)._recommend(aggs)
        assert rec["backend"] == "yin", rec
        assert "ПРОВАЛЕН" in rec["guard_req_25_6"]
        assert "нет (все зависимости есть в pyproject)" == \
            rec["требует ли подтверждения пользователя?"]

    def test_offline_winner_gets_no_guard_line(self, tmp_path):
        aggs = [
            self._agg("yin", vde=0.03, score=1.0),
            self._agg("swiftf0_onnx", vde=0.02, score=2.0),
        ]
        rec = self._runner(tmp_path)._recommend(aggs)
        assert rec["backend"] == "yin"
        assert "guard_req_25_6" not in rec


class TestOneBadBackendDoesNotKillTheRun:
    """Неверный контракт одной модели не должен уносить весь бенчмарк.

    Реальный случай: скачанный swiftf0.onnx потребовал вход ранга 3, sess.run
    бросил InvalidArgument — и прогон умер целиком, не измерив ни yin, ни
    librosa_pyin.
    """

    def test_raising_backend_is_recorded_as_unavailable(self, tmp_path):
        class Exploding:
            name = "exploding"
            realtime_capable = True
            sample_rate = 16000
            context_ms = 10.0

            def reset(self):
                pass

            def process_block(self, audio, t0):
                raise RuntimeError("контракт модели не сверён")

        factory = FixtureFactory(sample_rate=16000, duration_s=0.5)
        fixes = factory.steady_tones([220.0])
        runner = BenchmarkRunner(
            config=_cfg(), benchmark_root=tmp_path, fixtures=fixes
        )
        from singer.pitch.backend_extra import BackendAvailability

        runner.backends_with_avail = {
            "exploding": (Exploding(), BackendAvailability.ok()),
            **{
                k: v
                for k, v in runner.backends_with_avail.items()
                if k == "yin"
            },
        }
        _per_fix, aggs, out_dir = runner.run()

        by_name = {a.backend: a for a in aggs}
        assert by_name["exploding"].available is False
        assert "контракт модели не сверён" in by_name["exploding"].skip_reason
        # Исправный бэкенд всё равно измерен.
        assert by_name["yin"].available is True
        assert by_name["yin"].n_fixtures_ran > 0
        assert (out_dir / "summary.json").exists()


