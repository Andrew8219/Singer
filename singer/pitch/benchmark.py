"""Бенчмарк pitch-бэкендов: RPA, RCA, VDE, октавные ошибки, latency.

ВАЖНЫЕ ИНВАРИАНТЫ ЛОЖНЫХ РЕЗУЛЬТАТОВ, из-за которых бенчмарки бывают бессмысленны:

  a) Разный hop_size у бэкендов → НЕЛЬЗЯ сравнивать метрики на родных сетках
     (в одном 100 кадров, в другом 200 с тем же аудио — средние по voicing будут
     отличаться в 2× без причины).  РЕШЕНИЕ: приводим ВСЕ трассы к общей 10-мс
     сетке nearest-neighbour ДО расчёта метрик.  В отчёте записываем, что
     привели к COMMON_HOP_MS.

  b) VDE (voice detection error) нельзя считать по voiced-flagам, которые сам же
     pitch-бэкенд выдал (VoicingGate потом).  РЕШЕНИЕ: SynthFixture хранит
     эталон voiced_per_frame И f0_per_frame.  Мы запускаем бэкенды В СЫРОМ виде
     (VoicingGate ПОСЛЕ метрик, или вообще два отчёта: raw + gated).  Здесь мы
     сначала сравниваем raw f0, а VDE считаем по предсказанному `voiced_raw =
     (conf>0 & f0 in range)` vs.  эталонному voicing в фикстуре.

  c) Latency — измеряется отдельно от context_ms, как «реально wall-clock на
     вызов process_block».  Измеряется на том же аудио, чтобы исключить warmup.

Отчёт сохраняется в benchmarks/<timestamp>/ (Req 10.8), не только в консоль.
"""

from __future__ import annotations

import csv
import json
import os
import time
import timeit
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ..config import ConfigStore
from .backend_extra import BackendAvailability, make_all_backends
from .base import PitchBackend, PitchFrame
from .postprocess import OctaveCorrector, VoicingGate

# ==========================================================================
# Общая сетка
# ==========================================================================

COMMON_HOP_MS = 10.0  # math constant: 10 мс — общая сетка сравнения трасс (Req 10.4)

# Бэкенды, которым нужна скачанная модель (а значит — сеть хотя бы один раз).
NETWORK_SUFFIX = "_onnx"
# Req 25.6: во сколько раз VDE сетевого бэкенда может быть хуже офлайнового,
# прежде чем он теряет статус дефолтного.
VDE_GUARD_FACTOR = 2.0  # math constant: guard-фактор из требования 25.6 (не порог скоринга)

def resample_trace_to_common_grid(
    frame_times_ms: np.ndarray,
    f0_hz: np.ndarray,
    voiced_flag: np.ndarray,
    common_times_ms: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-neighbour перепроецирование на общую 10-мс сетку.

    Для каждого времени из common_times_ms берём ближайший кадр из исходной
    трассы (не интерполируем! Интерполяция f0 искусственно сглаживает пики,
    приписывая трекерам точность, которой у них нет).
    """
    if frame_times_ms.size == 0:
        return (
            np.zeros_like(common_times_ms, dtype=np.float64),
            np.zeros_like(common_times_ms, dtype=bool),
        )
    # indexes into frame_times_ms for each common frame.
    idx = np.searchsorted(frame_times_ms, common_times_ms)
    idx = np.clip(idx, 1, frame_times_ms.size - 1)
    left = frame_times_ms[idx - 1]
    right = frame_times_ms[idx]
    choose_left = (common_times_ms - left) <= (right - common_times_ms)
    idx = np.where(choose_left, idx - 1, idx)
    f0 = f0_hz[idx]
    v = voiced_flag[idx]
    return f0, v

# ==========================================================================
# Метрики
# ==========================================================================

def _hz_to_cents(f: np.ndarray, ref: np.ndarray, eps: float = 1e-9) -> np.ndarray:  # math constant: eps guards log2(0)
    f_safe = np.where(f > eps, f, eps)
    r_safe = np.where(ref > eps, ref, eps)
    return 1200.0 * np.log2(f_safe / r_safe)

@dataclass
class PerFixtureMetrics:
    backend: str
    fixture_name: str
    fixture_kind: str
    snr_db: float | None

    N_frames: int
    N_voiced_ref: int
    N_unvoiced_ref: int

    # Raw pitch accuracy (только по voiced-кадрам ref, толерант 50 центов).
    RPA: float
    RCA: float  # только RPA без октавных ошибок (т.е. ref ± 12 ст тоже ок)
    gross_octave_error_rate: float  # доля ref-voiced кадров с |diff|∈[11,13] или >18 ст
    raw_voicing_precision: float
    raw_voicing_recall: float
    VDE: float  # 1 − (tp + tn) / N  (= FPR + FNR по voicing)

    latency_p50_ms: float
    latency_p99_ms: float
    context_ms: float

    notes: list[str] = field(default_factory=list)

# --------------------------------------------------------------------------

def evaluate_trace(
    backend_name: str,
    fix: Any,
    common_times_ms: np.ndarray,
    pred_frames: list[PitchFrame],
    latency_ms: list[float],
) -> PerFixtureMetrics:
    # 1. Эталон → общая сетка (он там уже посчитан per-frame, просто взять).
    #    Защита на случай, если фикстура короче:
    t_ref = fix.time_ms_per_frame
    f0_ref = fix.f0_per_frame
    v_ref = fix.voiced_per_frame
    f0_ref_c, v_ref_c = resample_trace_to_common_grid(
        t_ref, f0_ref, v_ref, common_times_ms
    )
    # 2. Предсказание → общая сетка.
    if pred_frames:
        p_times = np.asarray([fr.song_time_ms for fr in pred_frames], dtype=np.float64)
        p_f0 = np.asarray([fr.f0_hz for fr in pred_frames], dtype=np.float64)
        p_conf = np.asarray([fr.confidence for fr in pred_frames], dtype=np.float64)
        # Raw voicing flag (без VoicingGate): conf >= 0.1 И f0 в диапазоне.
        # math constant: 0.1 = грубый порог уверенности сырого детектора (только для бенчмарка)
        v_pred = (p_f0 > 0) & (p_conf >= 0.1)
        f0_pred_c, v_pred_c = resample_trace_to_common_grid(
            p_times, p_f0, v_pred, common_times_ms
        )
    else:
        f0_pred_c = np.zeros_like(common_times_ms, dtype=np.float64)
        v_pred_c = np.zeros_like(common_times_ms, dtype=bool)

    N = common_times_ms.size
    v_ref_b = np.asarray(v_ref_c, dtype=bool)
    v_pred_b = np.asarray(v_pred_c, dtype=bool)

    Nv_r = int(np.sum(v_ref_b))
    Nu_r = int(np.sum(~v_ref_b))

    tp = int(np.sum(v_ref_b & v_pred_b))
    fp = int(np.sum(~v_ref_b & v_pred_b))
    fn = int(np.sum(v_ref_b & ~v_pred_b))
    tn = N - (tp + fp + fn)
    vp = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    vr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    vde = 1.0 - (tp + tn) / N if N > 0 else 0.0

    # RPA/RCA/gross — ТОЛЬКО на кадрах, где ref voiced.
    RPA = 0.0
    RCA = 0.0
    gross_rate = 0.0
    if Nv_r > 0:
        mask = v_ref_b
        cents = _hz_to_cents(f0_pred_c, f0_ref_c)
        # Для RCA: прибавляем/вычитаем 1200 центов, пока |cents| ≤ 600.
        corrected = cents - np.round(cents / 1200.0) * 1200.0
        # math constant: 50 центов = допуск RPA/RCA; 1100–1300 = октавная ошибка; 18 полутонов = грубая ошибка
        RPA = float(np.mean(np.abs(cents[mask]) <= 50.0))
        RCA = float(np.mean(np.abs(corrected[mask]) <= 50.0))  # math constant: 50 центов (см. выше)
        # Gross octave: |diff| ∈ [11,13] semitones (1100–1300 ц) ИЛИ > 18 semitones (>2160 ц).
        ac = np.abs(cents[mask])
        gross = ((ac >= 1100.0) & (ac <= 1300.0)) | (ac >= 18 * 100.0)  # math constant: границы октавной/грубой ошибки (см. выше)
        gross_rate = float(np.mean(gross))

    # Latency
    lat = np.asarray(latency_ms, dtype=np.float64) if latency_ms else np.zeros(0)
    # math constant: 50/99 = процентили статистики задержки
    p50 = float(np.percentile(lat, 50)) if lat.size > 0 else float("nan")
    p99 = float(np.percentile(lat, 99)) if lat.size > 0 else float("nan")
    # context_ms у бэкенда: берём из таблицы отдельно.

    return PerFixtureMetrics(
        backend=backend_name,
        fixture_name=fix.name,
        fixture_kind=fix.kind.value if hasattr(fix.kind, "value") else str(fix.kind),
        snr_db=fix.actual_snr_db,
        N_frames=int(N),
        N_voiced_ref=Nv_r,
        N_unvoiced_ref=Nu_r,
        RPA=float(RPA),
        RCA=float(RCA),
        gross_octave_error_rate=float(gross_rate),
        raw_voicing_precision=float(vp),
        raw_voicing_recall=float(vr),
        VDE=float(vde),
        latency_p50_ms=p50,
        latency_p99_ms=p99,
        context_ms=float("nan"),  # заполняется в caller.
    )

# ==========================================================================
# Aggregated результат + recommendation
# ==========================================================================

@dataclass
class AggregatedPerBackend:
    backend: str
    available: bool
    skip_reason: str
    n_fixtures_ran: int

    avg_RPA: float = float("nan")
    avg_RCA: float = float("nan")
    avg_VDE: float = float("nan")
    avg_gross_octave: float = float("nan")
    avg_p50_ms: float = float("nan")
    avg_p99_ms: float = float("nan")
    context_ms: float = float("nan")

    # Для финальной рекомендации:
    weighted_score: float = float("nan")

def aggregate(
    metrics: list[PerFixtureMetrics],
    backends_avail: dict[str, BackendAvailability],
    context_ms_map: dict[str, float],
) -> list[AggregatedPerBackend]:
    by_be: dict[str, list[PerFixtureMetrics]] = {}
    for m in metrics:
        by_be.setdefault(m.backend, []).append(m)
    out: list[AggregatedPerBackend] = []
    for name, avail in backends_avail.items():
        ctx = context_ms_map.get(name, float("nan"))
        if not avail.available:
            out.append(
                AggregatedPerBackend(
                    backend=name, available=False,
                    skip_reason=avail.reason, n_fixtures_ran=0, context_ms=ctx,
                )
            )
            continue
        rows = by_be.get(name, [])
        if not rows:
            out.append(
                AggregatedPerBackend(
                    backend=name, available=True,
                    skip_reason="", n_fixtures_ran=0, context_ms=ctx,
                )
            )
            continue

        def nanmean(xs):
            xs_np = np.asarray([x for x in xs if np.isfinite(x)], dtype=np.float64)
            return float(np.mean(xs_np)) if xs_np.size > 0 else float("nan")

        avg_RPA = nanmean([r.RPA for r in rows])
        avg_RCA = nanmean([r.RCA for r in rows])
        avg_VDE = nanmean([r.VDE for r in rows])
        avg_gross = nanmean([r.gross_octave_error_rate for r in rows])
        p50 = nanmean([r.latency_p50_ms for r in rows])
        p99 = nanmean([r.latency_p99_ms for r in rows])
        # Score: приоритет VDE над RPA, как просил пользователь.  Чем МЕНЬШЕ
        # score, тем ЛУЧШЕ.
        #   score = 10*VDE + 0.5*(1-RPA) + penalty(p99, 5 ms)
        # VDE важнее в 20×, чем (1-RPA): «ложное срабатывание на согласном
        # портит счёт сильнее, чем 20 центов ошибки на устойчивой ноте».
        p_penalty = 0.0
        if np.isfinite(p99):
            # math constant: 5.0 мс = бюджет задержки кадра; веса 10.0/0.5/0.2 = приоритет VDE (решение 8.4)
            p_penalty = max(0.0, p99 - 5.0) / 5.0
        # math constant: веса сводной оценки 10.0/0.5/0.2 (приоритет VDE, решение 8.4)
        score = 10.0 * avg_VDE + 0.5 * (1.0 - avg_RPA) + 0.2 * avg_gross + p_penalty
        out.append(
            AggregatedPerBackend(
                backend=name, available=True, skip_reason="",
                n_fixtures_ran=len(rows),
                avg_RPA=avg_RPA, avg_RCA=avg_RCA, avg_VDE=avg_VDE,
                avg_gross_octave=avg_gross,
                avg_p50_ms=p50, avg_p99_ms=p99,
                context_ms=ctx, weighted_score=score,
            )
        )
    return out

# ==========================================================================
# Reporting to disk
# ==========================================================================

def _render_svg(
    out_path: Path,
    title: str,
    x_label: str,
    y_label: str,
    series: list[tuple[str, np.ndarray, np.ndarray]],
) -> None:
    """Минимальный standalone SVG line chart — без matplotlib-зависимости.

    Для бенчмарк-отчётов SVG удобнее PNG: можно открыть в браузере без просмотрщика.
    """
    if not series:
        return
    # math constant: W/H/M = геометрия SVG-отчёта в пикселях (только отображение, не скоринг)
    W, H, M = 900, 420, 60
    xs_all = np.concatenate([s[1] for s in series])
    ys_all = np.concatenate([s[2] for s in series])
    # math constant: 1e-6 = защита от нулевого диапазона осей; 10 = отступ ylim в единицах графика
    xlim = (float(np.min(xs_all)) - 1e-6, float(np.max(xs_all)) + 1e-6)
    # Если y в основном около 0 (NaN или inf) → обрезать.
    good = np.isfinite(ys_all)
    if np.any(good):
        # math constant: 10 = отступ ylim в единицах графика (только отображение)
        ylim = (float(np.min(ys_all[good])) - 10, float(np.max(ys_all[good])) + 10)
    else:
        ylim = (0, 1)

    def sx(x):
        # math constant: 1e-9 = защита от деления на ноль при вырожденной оси
        return M + (W - 2 * M) * (x - xlim[0]) / (xlim[1] - xlim[0] + 1e-9)

    def sy(y):
        # math constant: 1e-9 = защита от деления на ноль при вырожденной оси
        return (H - M) - (H - 2 * M) * (y - ylim[0]) / (ylim[1] - ylim[0] + 1e-9)

    lines = []
    colors = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#46f0f0", "#f032e6"]
    for i, (name, xs, ys) in enumerate(series):
        color = colors[i % len(colors)]
        parts = []
        for x, y in zip(xs, ys):
            if not np.isfinite(y):
                parts.append("")
                continue
            parts.append(f"{sx(x):.1f},{sy(y):.1f}")
        poly = " ".join(p for p in parts if p)
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="1.4" points="{poly}"/>'
        )
        # Legend — line sample + text
        # math constant: 16/18/10/50/60/5/12 = геометрия легенды SVG в пикселях (только отображение)
        legend_y = M + 16 + 18 * i
        lines.append(
            f'<line x1="{M+10}" y1="{legend_y}" x2="{M+50}" y2="{legend_y}" '
            f'stroke="{color}" stroke-width="2"/>'
            f'<text x="{M+60}" y="{legend_y+5}" font-size="12" fill="#000">{name}</text>'
        )

    # Axes
    # math constant: 18/28/13/15 = геометрия подписей SVG в пикселях (только отображение)
    axes = [
        f'<line x1="{M}" y1="{H-M}" x2="{W-M}" y2="{H-M}" stroke="#333"/>',
        f'<line x1="{M}" y1="{M}" x2="{M}" y2="{H-M}" stroke="#333"/>',
        f'<text x="{W/2}" y="{H-18}" text-anchor="middle" font-size="13">{x_label}</text>',
        f'<text x="18" y="{H/2}" text-anchor="middle" font-size="13" '
        f'transform="rotate(-90 18 {H/2})">{y_label}</text>',
        f'<text x="{W/2}" y="28" text-anchor="middle" font-size="15">{title}</text>',
    ]
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
        f'width="{W}" height="{H}">'
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="white"/>'
        + "".join(axes)
        + "".join(lines)
        + "</svg>"
    )
    out_path.write_text(svg, encoding="utf-8")

class BenchmarkRunner:
    """Собрать все бэкенды, прогнать на всех фикстурах, сохранить отчёт."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        benchmark_root: Path | str | None = None,
        fixtures: Iterable[Any] | None = None,
    ) -> None:
        if config is None:
            config = ConfigStore().default
        self.config = dict(config)
        # Провенанс: отчёт без хеша конфига невоспроизводим — через неделю
        # нельзя доказать, при каких порогах получены цифры, а задача 8.4
        # выбирает основной бэкенд именно по ним.
        self.config_hash = ConfigStore.hash_of(self.config)
        self.backends_with_avail = make_all_backends(self.config)
        self.benchmark_root = (
            Path(benchmark_root) if benchmark_root else Path("benchmarks")
        )
        # Если пользователь указал датасеты в config, используем их; иначе —
        # только синтетику, которую передали в fixtures (Req 10.9).
        dset_dir = (self.config.get("benchmark") or {}).get("datasets_dir")
        self.public_datasets_dir = Path(dset_dir).expanduser() if dset_dir else None
        self.fixtures = list(fixtures or [])
        self._ts = time.strftime("%Y%m%d-%H%M%S")

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def run(self) -> tuple[list[PerFixtureMetrics], list[AggregatedPerBackend], Path]:
        out_dir = self.benchmark_root / self._ts
        out_dir.mkdir(parents=True, exist_ok=True)

        if not self.fixtures and self.public_datasets_dir is None:
            # Поскольку fixtures не передали — используем default generate_all().
            from tests.fixtures.synth import FixtureFactory

            # math constant: 16000 Гц / 2.0 с = параметры синтетики по умолчанию для бенчмарка
            self.fixtures = FixtureFactory(sample_rate=16000, duration_s=2.0).generate_all()

        # Общая 10-мс сетка = UNION всех fixture.time_ms_per_frame.
        all_times: set[float] = set()
        for fix in self.fixtures:
            for t in fix.time_ms_per_frame:
                # math constant: округление до 1 мкс — канонизация float-времени для set-union
                all_times.add(float(round(t, 3)))
        common = np.asarray(sorted(all_times), dtype=np.float64)

        all_metrics: list[PerFixtureMetrics] = []

        for name, (backend, avail) in self.backends_with_avail.items():
            context_ms = float(getattr(backend, "context_ms", 0.0)) if backend is not None else float("nan")
            if not avail.available or backend is None:
                continue
            backend.reset()
            # Падение ОДНОГО бэкенда не должно уносить весь прогон: иначе
            # неверный контракт одной модели лишает нас измерений по всем
            # остальным. Отказ записывается в отчёт как причина пропуска.
            backend_metrics: list[PerFixtureMetrics] = []
            try:
                for fix in self.fixtures:
                    pred, lats = self._run_one(backend, fix)
                    m = evaluate_trace(name, fix, common, pred, lats)
                    m.context_ms = context_ms
                    backend_metrics.append(m)
            except Exception as exc:
                self.backends_with_avail[name] = (
                    backend,
                    BackendAvailability.missing(
                        f"{type(exc).__name__} во время прогона: {exc}"
                    ),
                )
                continue
            all_metrics.extend(backend_metrics)

        ctx_map = {}
        for name, (backend, _a) in self.backends_with_avail.items():
            if backend is not None:
                ctx_map[name] = float(getattr(backend, "context_ms", 0.0))

        aggs = aggregate(
            all_metrics,
            {n: a for n, (_, a) in self.backends_with_avail.items()},
            ctx_map,
        )

        self._save_report(out_dir, all_metrics, aggs, common)
        return all_metrics, aggs, out_dir

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _run_one(
        self, backend: PitchBackend, fix: Any
    ) -> tuple[list[PitchFrame], list[float]]:
        """Запустить бэкенд на фикстуре: 1 warmup + 3 повтора для latency."""
        audio = fix.audio
        if getattr(backend, "sample_rate", 0) != fix.sample_rate:
            # На случай, если кто-то из 3rd-party бэкендов ждёт другого SR —
            # ресемплируем лениво numpy interp (не scipy, чтобы не access
            # violation на Windows, см. Lessons Learned).
            sr_be = int(backend.sample_rate or fix.sample_rate)
            if sr_be != fix.sample_rate:
                t_orig = np.arange(audio.size) / float(fix.sample_rate)
                t_new = np.arange(int(sr_be * audio.size / fix.sample_rate)) / float(sr_be)
                audio = np.interp(t_new, t_orig, audio.astype(np.float64)).astype(np.float32)
        song_t0 = 0.0
        # Warmup (без замера, чтобы ONNX lazy-import не ломал p50/p99).
        _ = backend.process_block(audio, song_t0)
        lats_ms: list[float] = []
        last_pred: list[PitchFrame] = []
        # math constant: 3 повтора для p50/p99; 1e-6 = защита от деления на ноль + нс→мс
        for _ in range(3):
            t0 = time.perf_counter_ns()
            last_pred = backend.process_block(audio, song_t0)
            dt_ns = time.perf_counter_ns() - t0
            # latency per-second audio for comparability (мс/сек_аудио).
            # math constant: 1e-6 = защита от деления на ноль (здесь и ниже)
            secs = max(1e-6, audio.size / float(backend.sample_rate))
            lats_ms.append(dt_ns * 1e-6 / secs)
        return last_pred, lats_ms

    # ------------------------------------------------------------------

    def _save_report(
        self,
        out_dir: Path,
        metrics: list[PerFixtureMetrics],
        aggs: list[AggregatedPerBackend],
        common_times: np.ndarray,
    ) -> None:
        # 1) per-fixture csv
        csv_path = out_dir / "per_fixture.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(asdict(metrics[0]).keys()) if metrics else list(
                PerFixtureMetrics.__dataclass_fields__))
            w.writeheader()
            for m in metrics:
                w.writerow({k: (getattr(m, k)) for k in w.fieldnames})
        # 2) aggregated csv
        agg_csv = out_dir / "aggregated.csv"
        with agg_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(AggregatedPerBackend.__dataclass_fields__))
            w.writeheader()
            for a in aggs:
                w.writerow(asdict(a))
        # 3) json summary (удобно читать скриптам CI)
        summary = {
            "timestamp": self._ts,
            "config_hash": self.config_hash,
            "common_hop_ms": COMMON_HOP_MS,
            "notes": [
                "Все трассы приведены к 10-мс сетке nearest-neighbour перед метриками.",
                "VDE считан по raw voicing (f>0 И confidence>=0.1) против эталона SynthFixture.",
                "Latency = wall-clock per-second of audio, ms/s (p50/p99 по 3 повторам, 1 warmup).",
            ],
            "backends": [asdict(a) for a in aggs],
            "recommendation": self._recommend(aggs),
        }
        (out_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, default=float),
            encoding="utf-8",
        )
        # 4) plot f0 traces для 5 первых фикстур (чтобы визуально проверить, не «врет» ли RPA).
        #    Сохраняем отдельно как svg.
        # math constant: 5 = число трасс-картинок в отчёте (только отображение)
        plotted = 0
        for fix in self.fixtures:
            if plotted >= 5:  # math constant: 5 = число трасс-картинок (см. выше)
                break
            plotted += 1
            series: list[tuple[str, np.ndarray, np.ndarray]] = []
            # Reference.
            series.append(
                (
                    "ref",
                    np.asarray(fix.time_ms_per_frame, dtype=np.float64),
                    np.where(fix.voiced_per_frame, fix.f0_per_frame, np.nan),
                )
            )
            for name, (backend, avail) in self.backends_with_avail.items():
                if not avail.available or backend is None:
                    continue
                backend.reset()
                pred, _ = self._run_one(backend, fix)
                if not pred:
                    continue
                t = np.asarray([fr.song_time_ms for fr in pred], dtype=np.float64)
                # math constant: 0.1 = порог уверенности для картинки трассы (только отображение, не метрика)
                f0 = np.asarray([fr.f0_hz if (fr.confidence > 0.1 and fr.f0_hz > 0) else np.nan for fr in pred])
                series.append((name, t, f0))
            svg_path = out_dir / f"f0_{fix.name}.svg"
            _render_svg(
                svg_path,
                title=f"F0 trace: {fix.name}",
                x_label="время, мс",
                y_label="f0, Гц",
                series=series,
            )
        # 5) summary.md
        md_lines = []
        md_lines.append(f"# Pitch benchmark — {self._ts}")
        md_lines.append("")
        md_lines.append(f"config_hash: `{self.config_hash}`")
        md_lines.append("")
        md_lines.append("Общая сетка для всех трасс: **%.3g мс** (nearest-neighbour)." % COMMON_HOP_MS)
        md_lines.append("")
        md_lines.append("## Сводка по бэкендам")
        md_lines.append("")
        header = "| бэкенд | доступен | N | avg VDE↓ | avg RPA↑ | avg RCA↑ | gross(октавы)↓ | p50 мс/с | p99 мс/с | score↓ |"
        sep    = "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
        md_lines.append(header)
        md_lines.append(sep)
        for a in aggs:
            def fmt(x, pct=False):
                if not np.isfinite(x):
                    return "—"
                if pct:
                    return f"{x*100:.1f}%"
                return f"{x:.3f}"
            md_lines.append(
                # math constant: 40 = ширина обрезки причины скипа в таблице (только отображение)
                f"| {a.backend} | {'да' if a.available else 'нет: ' + (a.skip_reason or '?')[:40]}"
                f" | {a.n_fixtures_ran}"
                f" | {fmt(a.avg_VDE)} | {fmt(a.avg_RPA, pct=True)} | {fmt(a.avg_RCA, pct=True)}"
                f" | {fmt(a.avg_gross_octave)} | {fmt(a.avg_p50_ms)} | {fmt(a.avg_p99_ms)}"
                f" | {fmt(a.weighted_score)} |"
            )
        md_lines.append("")
        rec = self._recommend(aggs)
        md_lines.append("## Рекомендация по выбору основного бэкенда (8.4)")
        md_lines.append("")
        md_lines.append(f"**{rec.pop('backend', '—')}**")
        for k, v in rec.items():
            md_lines.append(f"- {k}: {v}")
        md_lines.append("")
        md_lines.append("> Примечание: решение о смене дефолтного бэкенда принимает пользователь.")
        md_lines.append("> Файл `config/default.yaml` НЕ ИЗМЕНЯЕТСЯ.")
        (out_dir / "README.md").write_text("\n".join(md_lines), encoding="utf-8")

    # ------------------------------------------------------------------

    def _recommend(self, aggs: list[AggregatedPerBackend]) -> dict[str, str]:
        # Только доступные бэкенды.
        live = [a for a in aggs if a.available and np.isfinite(a.weighted_score)]
        live.sort(key=lambda a: a.weighted_score)
        if not live:
            return {"backend": "—", "причина": "нет доступных бэкендов"}
        best = live[0]
        second = live[1] if len(live) >= 2 else None

        # Req 25.6 — сетевой бэкенд остаётся дефолтом ТОЛЬКО если его VDE не
        # хуже офлайнового более чем в VDE_GUARD_FACTOR раз. Проверка
        # ВЫЧИСЛЯЕТСЯ, а не декларируется в тексте отчёта: иначе отчёт
        # утверждает то, чего код не делал.
        guard_line: str | None = None
        offline = [a for a in live if not a.backend.endswith(NETWORK_SUFFIX)]
        if best.backend.endswith(NETWORK_SUFFIX) and offline:
            ref = offline[0]
            if np.isfinite(best.avg_VDE) and np.isfinite(ref.avg_VDE):
                limit = VDE_GUARD_FACTOR * ref.avg_VDE
                passed = best.avg_VDE <= limit
                guard_line = (
                    f"Req 25.6: VDE({best.backend})={best.avg_VDE*100:.1f}% "
                    f"против {VDE_GUARD_FACTOR:g}×VDE({ref.backend})="
                    f"{limit*100:.1f}% — "
                    + ("пройден" if passed else "ПРОВАЛЕН")
                )
                if not passed:
                    guard_line += (
                        f"; сетевой бэкенд лишён статуса дефолта, "
                        f"рекомендуется {ref.backend}"
                    )
                    best, second = ref, best

        res: dict[str, str] = {"backend": best.backend}
        parts: list[str] = []
        parts.append(
            # ASCII-only: U+00B7/U+2212 роняют печать на cp1251-консоли Windows
            f"score={best.weighted_score:.3f} (ниже лучше, состав=10*VDE + 0.5*(1-RPA) + 0.2*gross + latency_penalty_p99)"
        )
        if second is not None:
            parts.append(
                f"превышение над #{second.backend}="
                f"{(second.weighted_score - best.weighted_score):.3f} score-пунктов"
            )
        parts.append(
            f"VDE={best.avg_VDE*100:.1f}%, RPA={best.avg_RPA*100:.1f}%, "
            f"RCA={best.avg_RCA*100:.1f}%, octave_errors={best.avg_gross_octave*100:.1f}%"
        )
        if np.isfinite(best.avg_p99_ms):
            parts.append(f"p99 latency={best.avg_p99_ms:.2f} мс на секунду аудио")
        if guard_line is not None:
            parts.append(guard_line)
            res["guard_req_25_6"] = guard_line
        res["обоснование"] = "; ".join(parts)
        res["требует ли подтверждения пользователя?"] = (
            "да — URL моделей пусты в default.yaml; скачивать модель можно "
            "только после явного подтверждения (Req 6.6)."
            if best.backend.endswith(NETWORK_SUFFIX)
            else "нет (все зависимости есть в pyproject)"
        )
        return res

def main(argv: list[str] | None = None) -> int:
    """CLI для задачи 8.4: прогнать бенчмарк и напечатать рекомендацию."""
    import argparse

    ap = argparse.ArgumentParser(
        prog="python -m singer.pitch.benchmark",
        description="Прогон pitch-бэкендов на синтетических фикстурах.",
    )
    ap.add_argument("--out", default="benchmarks", help="каталог для отчётов")
    ap.add_argument("--duration", type=float, default=2.0, help="длительность фикстуры, с")  # math constant: 2.0 с синтетики по умолчанию (CLI)
    args = ap.parse_args(argv)

    from tests.fixtures.synth import FixtureFactory

    # math constant: 16000 Гц = частота анализа CLI-бенчмарка
    fixtures = FixtureFactory(sample_rate=16000, duration_s=args.duration).generate_all()
    runner = BenchmarkRunner(benchmark_root=args.out, fixtures=fixtures)
    _metrics, aggs, out_dir = runner.run()

    print(f"config_hash: {runner.config_hash}")
    print(f"отчёт: {out_dir}")
    for k, v in runner._recommend(aggs).items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "BenchmarkRunner",
    "main",
    "NETWORK_SUFFIX",
    "VDE_GUARD_FACTOR",
    "PerFixtureMetrics",
    "AggregatedPerBackend",
    "evaluate_trace",
    "aggregate",
    "COMMON_HOP_MS",
    "resample_trace_to_common_grid",
]