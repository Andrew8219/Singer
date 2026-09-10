"""Генератор синтетических аудио-трасс с ТОЧНО известной F0 и voicing-разметкой.

ГЛАВНЫЙ ИНВАРИАНТ, из-за которого все прошлые бенчмарки в мире лгали:
  ВРЕМЕННО-ИЗМЕНЯЮЩАЯСЯ ЧАСТОТА = sin( PHASE(t) ), где
    PHASE(t) = 2π · Σ_{k=0..t-1}  f(k) / sr

  НИКОГДА не делайте sin( 2π·f(t)·t ).  Это производная не f(t), а f(t)+f’(t)·t —
  мгновенная частота смещается, и «эталон» перестаёт быть эталоном.

Также:
  * SNR — измеряется после смешивания (не «подобрали коэффициент и считаем, что
    угадал SNR») с проверкой |actual - requested| ≤ 0.5 дБ.
  * Voiced/unvoiced маркируется ПРИ ГЕНЕРАЦИИ, выводить потом детектором нельзя.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

# ==========================================================================
# Helpers: phase-accurate synthesis
# ==========================================================================

def phase_accurate_sine(
    f_hz: np.ndarray,
    sr: int,
    *,
    amp: np.ndarray | float = 1.0,
    initial_phase: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Синтезировать sin(phase(t)) с корректной мгновенной частотой.

    Args:
        f_hz: желаемая мгновенная частота в КАЖДЫЙ семпл.  shape=(N,).
        sr: частота дискретизации, Гц.
        amp: амплитуда (скаляр или shape=(N,)).
        initial_phase: начальная фаза в радианах (для непрерывной склейки сегментов).

    Returns:
        signal: np.float32 [N]
        phase:  np.float64 [N] — фактическая фаза (распакованная, >2π welcome)
    """
    f = np.asarray(f_hz, dtype=np.float64)
    N = f.size
    if N == 0:
        return (np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float64))

    # Σ  f(k) / sr  →  куммулятивная фаза (в циклах, не радианах).
    cycles = np.cumsum(f / float(sr), dtype=np.float64)
    # cycles[0] = f[0]/sr, а мы хотим initial_phase + 2π * ∫ от 0 до 1/sr f →
    # вычитаем 0-й семпл из kum-суммы, тогда phase[0]=initial_phase + 2π·f[0]/(2·sr)?
    # Нет, стандартная формула: phase[n] = initial_phase + 2π·Σ_{0..n-1} f(k)/sr
    # — тогда мгновенная производная = 2π·f(n-1)/sr, и dφ/dt между n-1 и n = f(n-1).
    # Если мы хотим, чтобы мгн. частота между n и n+1 ровно f(n), то:
    phase = np.empty(N, dtype=np.float64)
    phase[0] = initial_phase
    phase[1:] = initial_phase + 2.0 * np.pi * cycles[:-1]
    # Уточняем: phase[0] это фаза в семпле 0.  phase[1] = phase[0] + 2π·f(0)/sr.
    increments = 2.0 * np.pi * f[:-1] / float(sr)
    phase[1:] = phase[0] + np.cumsum(increments, dtype=np.float64)

    amp_arr = np.asarray(amp, dtype=np.float64)
    if amp_arr.ndim == 0:
        amp_arr = np.full(N, float(amp), dtype=np.float64)
    signal = (amp_arr * np.sin(phase)).astype(np.float32)
    return signal, phase

def instantaneous_frequency(signal: np.ndarray, sr: int) -> np.ndarray:
    """Оценка мгновенной частоты через арктангенс/распаковку.

    Возвращает shape=(N-1,).  Используется только в тестах, чтобы доказать, что
    phase_accurate_sine() вернула именно ту f(t), которую попросили.
    """
    x = np.asarray(signal, dtype=np.float64)
    if x.size < 3:
        return np.zeros(0)
    # Гильберт → аналитический сигнал → arg → unwrap → diff → sr/(2π).
    # Специфично для чистого тона (как у нас в тесте вибрато без шума):
    # чтобы не тянуть scipy.signal.hilbert (у нас numpy-only есть scipy в
    # зависимостях, но в тестах без шума достаточно atan2( hilbert-free ).
    # Лучший numpy-only способ для чистой синусоиды: взять дискретные значения
    # s_k = A·sin(φ_k), оцениваем φ_k = atan2(s_k, H{s}_k).  Без гильберта
    # — это неточно.  Потому применяем готовый scipy.hilbert (он в deps).
    from scipy.signal import hilbert

    z = hilbert(x)
    phi = np.unwrap(np.angle(z))
    dphi = np.diff(phi)
    freq = dphi * (sr / (2.0 * np.pi))
    return freq

# ==========================================================================
# Форманты (для реалистичного «как голос», а не чистая синусоида)
# ==========================================================================

def apply_formants(
    source: np.ndarray,
    sr: int,
    formants: Sequence[tuple[float, float, float]],
) -> np.ndarray:
    """Пропустить source через каскад биквадратичных резонаторов — форманты.

    formants: список (f_Hz, bandwidth_Hz, gain_dB)
    Реализовано через scipy.signal.iirpeak + SOS-каскад (не добавляет фазовые
    сдвиги линейно с частотой, но делает спектральную форму похожей на гласную).
    Для бенчмарка pitch-трекеров это важнее чистоты фазы: форманты создают
    гармоники, на которых YIN и CREPE часто срываются на октавы.
    """
    from scipy.signal import sosfilt, iirpeak

    y = np.asarray(source, dtype=np.float64)
    sos_chain = []
    gain = 0.0  # dB
    for f_hz, bw_hz, g_db in formants:
        b, a = iirpeak(w0=f_hz / (sr / 2.0), Q=f_hz / bw_hz)
        # Перенумеруем b,a → SOS (biquad: [b0,b1,b2,1,a1,a2])
        sos_chain.append([b[0], b[1], b[2], 1.0, a[1], a[2]])
        gain += g_db
    if sos_chain:
        y = sosfilt(np.asarray(sos_chain, dtype=np.float64), y)
    if gain != 0.0:
        y *= 10.0 ** (gain / 20.0)
    # Нормализуем, чтобы не клипповать.
    peak = float(np.max(np.abs(y)))
    if peak > 0:
        y *= 0.95 / peak
    return y.astype(np.float32)

# ==========================================================================
# SNR
# ==========================================================================

def measure_snr_db(signal_clean: np.ndarray, noise: np.ndarray) -> float:
    """Фактическое отношение signal/noise в дБ после смешивания.

    По определению: SNR = 10 log10( <s^2> / <n^2> ), где <> mean по всей длине.
    """
    s = np.asarray(signal_clean, dtype=np.float64)
    n = np.asarray(noise, dtype=np.float64)
    ps = float(np.mean(s * s))
    pn = float(np.mean(n * n))
    if pn <= 0:
        return 200.0  # бесшумно
    return float(10.0 * np.log10(ps / pn + 1e-20))

def mix_noise(
    signal: np.ndarray,
    target_snr_db: float,
    *,
    seed: int = 0,
    noise: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Смешать signal с белым шумом до ЗАДАННОГО SNR в дБ с ТОЧНОЙ проверкой.

    Возвращает (mixture, actual_snr_db).  actual_snr_db обязана отличаться от
    target_snr_db не более чем на 0.5 дБ (проверяется в тестах).
    """
    s = np.asarray(signal, dtype=np.float64)
    N = s.size
    if noise is None:
        rng = np.random.default_rng(seed)
        noise64 = rng.standard_normal(N).astype(np.float64)
    else:
        noise64 = np.asarray(noise, dtype=np.float64)
    # Нормализуем шум по RMS, подбираем масштаб factor.
    ps = float(np.mean(s * s))
    target_pn = ps / (10.0 ** (target_snr_db / 10.0) + 1e-20)
    current_pn = float(np.mean(noise64 * noise64))
    if current_pn <= 0:
        # Без шума → SNR бесконечность.
        return s.astype(np.float32), 200.0
    factor = float(np.sqrt(target_pn / current_pn))
    mixture = (s + factor * noise64).astype(np.float32)
    actual = measure_snr_db(s, factor * noise64)
    return mixture, actual

# ==========================================================================
# Типы сигналов — FixtureType и SynthFixture
# ==========================================================================

class FixtureType(str, Enum):
    STEADY = "steady"            # постоянный тон (80..800 Гц, в том числе границы pitch)
    LIN_SWEEP = "lin_sweep"      # линейный свип f(t) = f0 + k·t
    EXP_SWEEP = "exp_sweep"      # экспоненциальный f(t) = f0·exp(k·t)
    VIBRATO = "vibrato"          # синусоидальное вибрато f(t)=f0 + ±extent_cents·sin(2π·rate·t)
    GLISSANDO = "glissando"      # сегмент постоянный → быстрый плавный переход → постоянный
    FORMANT_VOWEL = "formant"    # формантовая «гласная» синусоида на фоне
    PHRASE = "phrase"            # ноты, разделённые ПАУЗАМИ — единственный источник unvoiced-кадров

@dataclass
class SynthFixture:
    """Одна синтетическая трасса с эталоном."""

    kind: FixtureType
    name: str

    sample_rate: int
    audio: np.ndarray        # shape=(N,) float32 — mixture или чистый сигнал
    clean_audio: np.ndarray  # shape=(N,) float32 — без шума (для доп. анализа)
    noise: np.ndarray        # shape=(N,) float32 — добавленный шум (0.0 без шума)

    f0_per_sample: np.ndarray   # shape=(N,) float64 — ИСТИННАЯ f(t) в КАЖДЫЙ семпл.
    f0_per_frame: np.ndarray    # shape=(M,) float64 — эталон на 10-мс сетке.
    voiced_per_frame: np.ndarray  # shape=(M,) bool — ETHALON voicing на 10-мс сетке.
    time_ms_per_frame: np.ndarray  # shape=(M,) float64 — центры кадров.

    requested_snr_db: float | None
    actual_snr_db: float | None

    description: str

    HOP_MS = 10.0

    @property
    def num_frames(self) -> int:
        return self.f0_per_frame.size

    @property
    def frame_hop(self) -> int:
        """Количество семплов на 10 мс."""
        return max(1, int(round(self.sample_rate * self.HOP_MS / 1000.0)))

# ==========================================================================
# Фабрика фикстур
# ==========================================================================

def _frame_grid(
    sample_rate: int, num_samples: int, hop_ms: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Вернуть (frame_centers_idx, frame_centers_ms, frame_counts) — 10мс сетка.

    Индексы frame_centers_idx ∈ [0; num_samples) — СЕМПЛ-ЦЕНТРЫ каждого 10-мс кадра.
    """
    hop_s = max(1, int(round(sample_rate * hop_ms / 1000.0)))
    start = hop_s // 2
    centers = np.arange(start, num_samples, hop_s, dtype=np.int64)
    ms = centers.astype(np.float64) * 1000.0 / sample_rate
    return centers, ms, hop_s * np.ones_like(centers)

def _per_sample_to_per_frame(
    f0_per_sample: np.ndarray,
    voiced_mask_per_sample: np.ndarray,
    centers_idx: np.ndarray,
    half_window: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Усреднить per-sample f0 на окне ±half_window вокруг каждого центра кадра.

    Voiced = (доля voiced-семплов в окне) ≥ 50%.  Это честный способ получить
    10-мс разметку из per-sample — не «разметка потом детектором».
    """
    N = f0_per_sample.size
    M = centers_idx.size
    f0_frame = np.zeros(M, dtype=np.float64)
    v_frame = np.zeros(M, dtype=bool)
    for i, c in enumerate(centers_idx):
        lo = max(0, int(c) - half_window)
        hi = min(N, int(c) + half_window + 1)
        if hi <= lo:
            continue
        seg_f = f0_per_sample[lo:hi]
        seg_v = voiced_mask_per_sample[lo:hi]
        # Средняя частота только по voiced-точкам (НЕ по тишине! Иначе уйдёт в 0).
        if np.any(seg_v):
            f0_frame[i] = float(np.mean(seg_f[seg_v]))
        else:
            f0_frame[i] = 0.0
        # 50%+ voiced → кадр voiced.
        v_frame[i] = bool(float(np.mean(seg_v.astype(np.float64))) >= 0.5)
    return f0_frame, v_frame

class FixtureFactory:
    """Все фикстуры, описанные в Req 10.1–10.2.

    Все методы возвращают список SynthFixture.  Без внешних датасетов — только
    то, что можно сгенерировать прямо здесь.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        duration_s: float = 2.0,
        frame_hop_ms: float = 10.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.sr = int(sample_rate)
        self.dur_s = float(duration_s)
        self.hop_ms = float(frame_hop_ms)
        self.rng = rng or np.random.default_rng(42)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _N(self) -> int:
        return int(round(self.sr * self.dur_s))

    def _postprocess(
        self,
        kind: FixtureType,
        name: str,
        f_per_sample: np.ndarray,
        voiced_mask: np.ndarray,
        *,
        add_snr_db: float | None = None,
        formants: Sequence[tuple[float, float, float]] | None = None,
        description: str = "",
        amp: float = 0.3,
        noise_seed: int = 123,
    ) -> SynthFixture:
        N = self._N()
        if f_per_sample.size != N or voiced_mask.size != N:
            raise ValueError("per-sample arrays must match duration_s")
        # 1) чистый синтез с правильной фазой.
        voiced_f = f_per_sample.copy()
        # В неозвученных местах f0=0, sin(phase) там тоже даёт не-ноль? Нет — мы
        # обнуляем amp для неозвученных сегментов, чтобы там была амплитуда 0.
        amps = np.where(voiced_mask, float(amp), 1e-9).astype(np.float64)
        clean, _ph = phase_accurate_sine(voiced_f, self.sr, amp=amps)
        if formants:
            clean = apply_formants(clean, self.sr, formants)
        # 2) шум, если попросили SNR.
        if add_snr_db is None:
            noise_arr = np.zeros(N, dtype=np.float32)
            mixture = clean.copy()
            actual_snr = None
        else:
            mixture, actual_snr = mix_noise(
                clean, add_snr_db, seed=noise_seed,
                noise=self.rng.standard_normal(N).astype(np.float32),
            )
            noise_arr = (mixture.astype(np.float64) - clean.astype(np.float64)).astype(np.float32)
        # 3) per-frame grid 10 ms.
        centers_idx, centers_ms, _ = _frame_grid(self.sr, N, self.hop_ms)
        half_window = max(1, centers_idx[1] - centers_idx[0]) if len(centers_idx) > 1 else 1
        f0_frame, v_frame = _per_sample_to_per_frame(
            f_per_sample, voiced_mask, centers_idx, half_window=half_window,
        )
        return SynthFixture(
            kind=kind,
            name=name,
            sample_rate=self.sr,
            audio=mixture,
            clean_audio=clean,
            noise=noise_arr,
            f0_per_sample=f_per_sample,
            f0_per_frame=f0_frame,
            voiced_per_frame=v_frame,
            time_ms_per_frame=centers_ms,
            requested_snr_db=add_snr_db,
            actual_snr_db=actual_snr,
            description=description,
        )

    # ------------------------------------------------------------------
    # Генераторы сигналов
    # ------------------------------------------------------------------

    def steady_tones(self, freqs_hz: Sequence[float] = (80, 120, 220, 440, 660, 800)) -> list[SynthFixture]:
        """Устойчивые тоны: каждая частота freqs_hz = 2 с voiced целиком."""
        out: list[SynthFixture] = []
        N = self._N()
        for f in freqs_hz:
            f_sam = np.full(N, float(f), dtype=np.float64)
            v = np.ones(N, dtype=bool)
            out.append(
                self._postprocess(
                    FixtureType.STEADY,
                    f"steady_{int(f)}Hz",
                    f_sam, v,
                    description=f"Синусоидальный тон {f:g} Гц, 100% duty.",
                )
            )
        return out

    def lin_sweeps(
        self, pairs: Sequence[tuple[float, float]] = ((80, 800), (800, 80), (100, 500))
    ) -> list[SynthFixture]:
        """Линейные свипы: f(t) = f0 + (f1-f0)*t/dur."""
        out: list[SynthFixture] = []
        N = self._N()
        t = np.arange(N, dtype=np.float64) / self.sr
        for f0, f1 in pairs:
            f_sam = f0 + (f1 - f0) * (t / self.dur_s)
            v = np.ones(N, dtype=bool)
            out.append(
                self._postprocess(
                    FixtureType.LIN_SWEEP,
                    f"lin_{int(f0)}_{int(f1)}",
                    f_sam, v,
                    description=f"Линейный свип {f0:g}→{f1:g} Гц за {self.dur_s:g} с.",
                )
            )
        return out

    def exp_sweeps(
        self, pairs: Sequence[tuple[float, float]] = ((80, 800), (800, 80))
    ) -> list[SynthFixture]:
        """Экспоненциальные свипы: f(t) = f0 · (f1/f0)^(t/dur)."""
        out: list[SynthFixture] = []
        N = self._N()
        t = np.arange(N, dtype=np.float64) / self.sr
        for f0, f1 in pairs:
            if f0 <= 0 or f1 <= 0:
                continue
            f_sam = f0 * np.power(f1 / f0, t / self.dur_s)
            v = np.ones(N, dtype=bool)
            out.append(
                self._postprocess(
                    FixtureType.EXP_SWEEP,
                    f"exp_{int(f0)}_{int(f1)}",
                    f_sam, v,
                    description=f"Экспоненциальный свип {f0:g}→{f1:g} Гц.",
                )
            )
        return out

    def vibrato(
        self,
        rates_hz: Sequence[float] = (4.0, 5.0, 6.0, 7.0),
        extents_cents: Sequence[float] = (20.0, 50.0, 100.0, 150.0),
        f0: float = 440.0,
    ) -> list[SynthFixture]:
        """Вибрато: f(t) = f0 · 2^( Δ/1200 · sin(2π·rate·t) ), Δ в центах."""
        out: list[SynthFixture] = []
        N = self._N()
        t = np.arange(N, dtype=np.float64) / self.sr
        # Фаза low-frequency (вибрато) — её нужно ТАКЖЕ накопить, чтобы d/dt была rate.
        # sin(2π·rate·t) корректно, потому что rate константа.
        for rate in rates_hz:
            for cents in extents_cents:
                mod = np.sin(2.0 * np.pi * rate * t)
                f_sam = f0 * np.power(2.0, (cents / 1200.0) * mod)
                v = np.ones(N, dtype=bool)
                out.append(
                    self._postprocess(
                        FixtureType.VIBRATO,
                        f"vibrato_f0{int(f0)}_{rate:.0f}Hz_{int(cents)}c",
                        f_sam, v,
                        description=f"Вибрато rate={rate:g} Гц, размах={cents:g} центов.",
                    )
                )
        return out

    def glissando_pairs(
        self,
        segs: Sequence[tuple[float, float, float]] = (
            (220.0, 440.0, 0.15),  # A3→A4 за 150 мс плавно
            (440.0, 880.0, 0.30),  # А4→А5 за 300 мс
        ),
        pad_s: float = 0.3,
    ) -> list[SynthFixture]:
        """Глиссандо: f0 устойчиво → плавный переход → f1 устойчиво.

        segs = (f0, f1, glissando_duration_s).  Крайние сегменты = pad_s каждый.
        """
        out: list[SynthFixture] = []
        N = self._N()
        t = np.arange(N, dtype=np.float64) / self.sr
        for f0, f1, gl_s in segs:
            # total = pad + gl + pad.  Если больше dur_s — сжимаем gl_s.
            if 2 * pad_s + gl_s > self.dur_s:
                gl_s = self.dur_s - 2 * pad_s
                pad_s = max(0.0, (self.dur_s - gl_s) / 2.0)
            t1, t2 = pad_s, pad_s + gl_s
            # Коэффициент перехода — Hanning-окно (сглаженное, без скачков).
            mask = np.clip((t - t1) / max(1e-6, t2 - t1), 0.0, 1.0)
            # smoothstep вместо линейного для непрерывности 1й производной.
            mask = 3 * mask**2 - 2 * mask**3
            f_sam = (1.0 - mask) * f0 + mask * f1
            v = np.ones(N, dtype=bool)
            out.append(
                self._postprocess(
                    FixtureType.GLISSANDO,
                    f"gliss_{int(f0)}_{int(f1)}_{int(gl_s*1000)}ms",
                    f_sam, v,
                    description=f"Глиссандо {f0:g}→{f1:g} за {gl_s*1000:g} мс.",
                )
            )
        return out

    def formant_vowels(
        self,
        vowels: Sequence[tuple[str, Sequence[tuple[float, float, float]]]] = (
            # /a/: F1=800, F2=1200, F3=2500.  bandwidth 100, 120, 180.  gain 0 dB.
            ("a", ((800.0, 100.0, 0.0), (1200.0, 120.0, 0.0), (2500.0, 180.0, 0.0))),
            # /i/: F1=270, F2=2290, F3=3010
            ("i", ((270.0, 60.0, 0.0), (2290.0, 150.0, 0.0), (3010.0, 180.0, 0.0))),
        ),
        f0_hz: float = 220.0,
    ) -> list[SynthFixture]:
        """Формантовые гласные: имитация вокализации 220 Гц с формантами."""
        out: list[SynthFixture] = []
        N = self._N()
        f_sam = np.full(N, float(f0_hz), dtype=np.float64)
        # Лёгкая амплитудная атака, чтобы не было скачка в 0.
        fade = min(self.sr, N)
        attack = np.linspace(0.0, 1.0, fade, dtype=np.float64)
        v = np.ones(N, dtype=bool)
        for name, formants in vowels:
            fx = self._postprocess(
                FixtureType.FORMANT_VOWEL,
                f"formant_{name}_f{int(f0_hz)}",
                f_sam, v,
                formants=formants,
                description=f"Гласная /{name}/ f0={f0_hz:g} Гц с 3 формантами.",
            )
            # Применить амплитудную атаку (форманты сдали фазу, но это ок).
            a = fx.clean_audio.astype(np.float64)
            a[:fade] *= attack
            a[-fade:] *= attack[::-1]
            # Перестроить SynthFixture, обновив clean/mixture.
            fx.clean_audio = a.astype(np.float32)
            if fx.actual_snr_db is None:
                fx.audio = fx.clean_audio.copy()
            else:
                # Пересмешать шум с атакованным clean.
                n = fx.noise.astype(np.float64)
                mx = fx.clean_audio.astype(np.float64) + n
                # Нормализовать на 0.95.
                mx_peak = float(np.max(np.abs(mx)))
                if mx_peak > 0:
                    mx = mx * (0.95 / mx_peak)
                fx.audio = mx.astype(np.float32)
            out.append(fx)
        return out

    # ------------------------------------------------------------------
    # Придыхание + SNR-degraded: ко всем вышеперечисленным можно добавить шум
    # ------------------------------------------------------------------

    def note_phrases(
        self,
        freqs_hz: Sequence[float] = (110.0, 196.0, 330.0, 494.0),
        note_ms: float = 300.0,
        gap_ms: float = 200.0,
    ) -> list[SynthFixture]:
        """Ноты, разделённые паузами.

        ЕДИНСТВЕННОЕ семейство, дающее unvoiced-кадры в эталоне.  Без него
        VDE не измеряет ничего: в эталоне нет отрицательного класса, поэтому
        бэкенд, объявляющий «звук есть» всегда, получает VDE = 0 автоматически.
        А VDE входит в итоговый score с весом 10 — самым большим.

        В паре с ``with_noise`` паузы заполняются шумом, и это тот самый
        случай, ради которого метрика существует: шум без голоса не должен
        считаться вокализованным.
        """
        N = self._N()
        note_n = max(1, int(round(self.sr * note_ms / 1000.0)))
        gap_n = max(1, int(round(self.sr * gap_ms / 1000.0)))
        out: list[SynthFixture] = []
        for base in freqs_hz:
            f = np.full(N, float(base), dtype=np.float64)
            voiced = np.zeros(N, dtype=bool)
            pos = 0
            step = 0
            while pos < N:
                end = min(N, pos + note_n)
                # Каждая следующая нота на малую терцию выше — чтобы фикстура
                # проверяла ещё и переходы, а не один и тот же тон.
                f[pos:end] = float(base) * (2.0 ** (step * 3.0 / 12.0))
                voiced[pos:end] = True
                pos = end + gap_n
                step += 1
            if not voiced.any() or voiced.all():
                raise ValueError(
                    "note_phrases должна давать И вокализованные, И пустые кадры; "
                    f"проверь duration_s={self.dur_s}, note_ms={note_ms}, gap_ms={gap_ms}"
                )
            out.append(
                self._postprocess(
                    FixtureType.PHRASE,
                    f"phrase_{int(round(base))}Hz",
                    f,
                    voiced,
                    description=(
                        f"ноты по {note_ms:g} мс через паузы {gap_ms:g} мс, "
                        f"от {base:g} Гц вверх малыми терциями"
                    ),
                )
            )
        return out

    def with_noise(
        self, base_fixtures: Iterable[SynthFixture], snr_list: Sequence[float] = (30.0, 20.0, 10.0, 5.0)
    ) -> list[SynthFixture]:
        """Вернуть копии base_fixtures, ко всем подмешан шум с каждым SNR из списка."""
        out: list[SynthFixture] = []
        for fix in base_fixtures:
            if fix.requested_snr_db is not None:
                continue  # уже с шумом — не стекируем.
            for snr in snr_list:
                mixture, actual = mix_noise(
                    fix.clean_audio, snr,
                    noise=self.rng.standard_normal(fix.clean_audio.size).astype(np.float32),
                )
                n_arr = (mixture.astype(np.float64) - fix.clean_audio.astype(np.float64)).astype(np.float32)
                noisy = SynthFixture(
                    kind=fix.kind,
                    name=f"{fix.name}_snr{int(snr)}",
                    sample_rate=fix.sample_rate,
                    audio=mixture,
                    clean_audio=fix.clean_audio,
                    noise=n_arr,
                    f0_per_sample=fix.f0_per_sample,
                    f0_per_frame=fix.f0_per_frame,
                    voiced_per_frame=fix.voiced_per_frame,
                    time_ms_per_frame=fix.time_ms_per_frame,
                    requested_snr_db=float(snr),
                    actual_snr_db=float(actual),
                    description=f"{fix.description} + белый шум, запрос SNR={snr:g} дБ.",
                )
                out.append(noisy)
        return out

    # ------------------------------------------------------------------
    # Фасад: generate_all
    # ------------------------------------------------------------------

    def generate_all(
        self,
        *,
        with_snr: bool = True,
        with_formants: bool = True,
    ) -> list[SynthFixture]:
        """Сгенерировать все фикстуры, описанные в Req 10.1–10.2."""
        sets: list[list[SynthFixture]] = []
        sets.append(self.steady_tones())
        sets.append(self.lin_sweeps())
        sets.append(self.exp_sweeps())
        sets.append(self.vibrato())
        sets.append(self.glissando_pairs())
        if with_formants:
            sets.append(self.formant_vowels())
        # Паузы обязаны быть в наборе всегда: без unvoiced-кадров VDE пуст.
        sets.append(self.note_phrases())
        out: list[SynthFixture] = []
        for s in sets:
            out.extend(s)
            if with_snr:
                out.extend(self.with_noise(s))
        return out

__all__ = [
    "FixtureFactory",
    "SynthFixture",
    "FixtureType",
    "phase_accurate_sine",
    "instantaneous_frequency",
    "measure_snr_db",
    "mix_noise",
    "apply_formants",
    # --- Chart / end-to-end helpers (added for task 15.2) ---
    "build_chart_with_notes",
    "write_synthetic_wav",
    "run_in_memory",
]


# ==========================================================================
# Chart synthesis (task 15.2)
# ==========================================================================

def build_chart_with_notes(
    notes: list[dict[str, float]],
    *,
    bpm: float = 120.0,
    gap_ms: float = 0.0,
    title: str = "synthetic",
    artist: str = "benchmark",
    audio_file: str = "",
) -> Chart:
    """Собрать минимальный валидный Chart из плоского списка нот.

    Каждая нота — ``dict(start_ms=..., duration_ms=..., midi=...)``.
    Все ноты помещаются в **одну** фразу (phrase), так что этот helper удобен
    для простых сцен.  Для multi-phrase сцен собирайте Chart руками — он
    обычный dataclass.

    Returns:
        Готовый Chart с заполненными ``phrases``, ``hash``, ``beat_ms``.
    """
    from singer.chart.model import Chart, Note, NoteType, Phrase

    beat_ms = 60000.0 / (float(bpm) * 4.0)

    # Превращаем ms → beat (обратная формула к Chart.beat_to_ms).
    def _ms_to_beat(ms: float) -> int:
        return max(0, int(round((float(ms) - gap_ms) / beat_ms)))

    note_objs: list[Note] = []
    for i, raw in enumerate(notes):
        start_ms = float(raw["start_ms"])
        duration_ms = float(raw["duration_ms"])
        midi = int(round(float(raw["midi"])))
        end_ms = start_ms + duration_ms
        start_beat = _ms_to_beat(start_ms)
        end_beat = _ms_to_beat(end_ms)
        length_beats = max(1, end_beat - start_beat)
        pitch = max(0, midi - 60)
        # Вес = длительность × type_weight(=1 для нормальной ноты)
        weight = duration_ms

        note_objs.append(Note(
            type=NoteType.NORMAL,
            start_beat=start_beat,
            length_beats=length_beats,
            pitch=pitch,
            text=f"ла-{i}",
            start_ms=start_ms,
            end_ms=end_ms,
            midi=midi,
            is_scored=True,
            is_pitched=True,
            weight=float(weight),
        ))

    if note_objs:
        phrase_start = min(n.start_ms for n in note_objs)
        phrase_end = max(n.end_ms for n in note_objs)
    else:
        phrase_start = 0.0
        phrase_end = 0.0
    phrase = Phrase(notes=note_objs, start_ms=phrase_start, end_ms=phrase_end)

    chart = Chart(
        title=title,
        artist=artist,
        bpm=float(bpm),
        gap_ms=float(gap_ms),
        audio_file=audio_file,
        phrases=[phrase],
    )

    # Вычисляем content-hash так же, как делает ConfigStore — yaml.dump().
    # Здесь достаточно хеша нот, чтобы одинаковые списки давали одинаковые хеши.
    from singer.config.store import ConfigStore

    payload: dict[str, Any] = {
        "bpm": float(bpm),
        "gap_ms": float(gap_ms),
        "notes": [
            {k: n.get(k) for k in ("start_ms", "duration_ms", "midi")}
            for n in notes
        ],
    }
    object.__setattr__(chart, "hash", ConfigStore.hash_of(payload))
    return chart


def write_synthetic_wav(
    notes: list[dict[str, float]],
    output_path: Path | str,
    *,
    sample_rate: int = 16000,
    amp: float = 0.5,
    f_cents_offset: float = 0.0,
    delay_ms: float = 0.0,
    f_noise_sigma_cents: float = 0.0,
    f_vibrato_depth_cents: float = 0.0,
    f_vibrato_rate_hz: float = 5.0,
    f_semitone_transpose: float = 0.0,
    snr_db: float | None = None,
    midi_to_hz_ref: float = 440.0,
) -> None:
    """Отрендерить список нот в WAV-файл с применением всех искажений.

    Мгновенная частота строится через :func:`phase_accurate_sine`, поэтому
    сдвиги, вибрато и транспонирование непрерывны по фазе на стыках нот.
    Тишина между нотами = 0.0 (без шума, если ``snr_db`` не задано).

    Args:
        notes: ``dict(start_ms, duration_ms, midi)``.
        output_path: куда писать WAV.
        sample_rate: частота дискретизации.
        amp: амплитуда чистого тона (0..1).
        f_cents_offset: глобальный сдвиг высоты в центах **в дополнение** к транспонированию.
        delay_ms: все ноты начинаются на ``delay_ms`` позже, чем указано в ``start_ms``.
        f_noise_sigma_cents: σ гауссового шума по частоте (в центах), без задержки по времени.
        f_vibrato_depth_cents: амплитуда вибрато в центах.
        f_vibrato_rate_hz: частота вибрато в Гц.
        f_semitone_transpose: глобальное транспонирование в полутонах.
        snr_db: если задан — добавить белый шум до этого SNR (см. :func:`mix_noise`).
        midi_to_hz_ref: эталон Ля 440 Гц.
    """
    import soundfile as sf

    sr = int(sample_rate)
    if not notes:
        silence = np.zeros(0, dtype=np.float32)
        sf.write(str(output_path), silence, sr)
        return

    # Определим общую длительность (с запасом на delay и последнюю ноту)
    dly = float(delay_ms) / 1000.0
    total_end_s = max(
        (float(n["start_ms"]) / 1000.0 + dly + float(n["duration_ms"]) / 1000.0)
        for n in notes
    )
    N = max(1, int(round(total_end_s * sr)))

    # Per-sample frequency array
    f_per_sample = np.zeros(N, dtype=np.float64)
    voiced_per_sample = np.zeros(N, dtype=bool)
    rng = np.random.default_rng(0)  # Детерминированный шум по высоте.

    for n in notes:
        start_ms = float(n["start_ms"])
        duration_ms = float(n["duration_ms"])
        midi = float(n["midi"]) + float(f_semitone_transpose)
        base_hz = float(midi_to_hz_ref) * (2.0 ** ((midi - 69.0) / 12.0))
        # cents offset (включая rap offset):
        base_hz *= 2.0 ** (float(f_cents_offset) / 1200.0)

        s0 = int(round((start_ms / 1000.0 + dly) * sr))
        s1 = int(round(((start_ms + duration_ms) / 1000.0 + dly) * sr))
        s0 = max(0, min(N, s0))
        s1 = max(s0, min(N, s1))
        if s1 - s0 <= 0:
            continue

        seg_len = s1 - s0
        t = np.arange(seg_len, dtype=np.float64) / float(sr)

        # Вибрато: синусоида в центах.
        vib = (
            float(f_vibrato_depth_cents)
            * np.sin(2.0 * np.pi * float(f_vibrato_rate_hz) * t)
        )
        # Шум по высоте.
        if float(f_noise_sigma_cents) > 0.0:
            noise_c = rng.normal(0.0, float(f_noise_sigma_cents), size=seg_len)
        else:
            noise_c = 0.0
        total_cents = vib + noise_c
        seg_hz = base_hz * (2.0 ** (total_cents / 1200.0))

        f_per_sample[s0:s1] = seg_hz
        voiced_per_sample[s0:s1] = True

    # Синтез по phase-accurate формуле.  Амплитуда = amp только на voiced сегментах.
    amp_mask = np.where(voiced_per_sample, float(amp), 0.0).astype(np.float32)
    signal, _phase = phase_accurate_sine(f_per_sample, sr, amp=amp_mask)

    if snr_db is not None:
        mixture, _actual_snr = mix_noise(signal, float(snr_db), seed=1)
        sf.write(str(output_path), mixture.astype(np.float32), sr)
    else:
        sf.write(str(output_path), signal.astype(np.float32), sr)


def run_in_memory(
    wav_path: Path | str,
    chart: Chart,
    *,
    backend: Any = None,
    engine_config: dict[str, Any] | None = None,
    keep_audio: bool = False,
) -> PerformanceResult:
    """Запустить ``PerformanceEngine.run_offline`` с временным ConfigStore.

    Args:
        wav_path: путь к WAV.
        chart: :class:`Chart` с фразами/нотами.
        backend: если ``None`` — стандартный путь engine (YinBackend из
            конфига); иначе этот бэкенд передаётся в engine **в обход**
            factory (удобно для MockPitchBackend).
        engine_config: если передан — переопределяет ключи поверх ``default.yaml``
            (удобно для переопределения tolerances).
        keep_audio: писать ли WAV-копию рядом с трассой (по умолчанию нет —
            быстрее и меньше мусора; ветку ``True`` покрывает тест коммита 3).

    Хранилище изолируется автоматически: если ``engine_config`` не задаёт
    ``storage`` явно, БД и трассы уходят в ``<wav-dir>/engine_storage``,
    а не в ``~/.singer`` (правило задачи 13: тесты пишут только в tmp).

    **Замечание по Determinism (15.4):**
    Хэлпер не передаёт seed.  Весь пайплайн обязан быть детерминированным
    без ручного посева; если это не так — тест должен упасть, чтобы баг
    чинили, а не маскировали ``np.random.seed``.
    """
    from singer.config.store import ConfigStore
    from singer.engine import PerformanceEngine

    cfg_store = ConfigStore()
    merged_config = dict(engine_config) if engine_config else {}
    if "storage" not in merged_config:
        store_dir = Path(wav_path).parent / "engine_storage"
        merged_config["storage"] = {
            "db_path": str(store_dir / "takes.db"),
            "trace_dir": str(store_dir / "traces"),
            "keep_audio": bool(keep_audio),
        }
    if merged_config:
        # Поверхностный merge для верхних ключей (window/alignment/scoring/transpose/...)
        merged = {**cfg_store.default}
        for k, v in dict(merged_config).items():
            if isinstance(merged.get(k), dict) and isinstance(v, dict):
                merged[k] = {**merged[k], **v}
            else:
                merged[k] = v
        cfg_store.default = merged
        object.__setattr__(cfg_store, "hash", ConfigStore.hash_of(merged))
    engine = PerformanceEngine(cfg_store)

    if backend is None:
        # Стандартный путь — engine сам создаёт бэкенд.
        return engine.run_offline(chart, str(wav_path))

    # Custom backend path: monkey-patch engine's ``_make_backend`` to return
    # the user-provided backend.  This is how tests inject MockPitchBackend
    # without duplicating engine internals.
    original_make = engine.__dict__.pop("_patched_make", None)
    # Нативный engine вызывает локальный _make_backend(cfg).  Переопределим
    # через временный bind на экземпляре.
    def _stub_make(cfg):
        return backend
    # Используем временное подмену в locals функции run_offline? Сложнее.
    # Простейший надёжный способ: вручную запустить весь run_offline код,
    # но заменив backend construction.  Реализация: запускаем engine.run_offline
    # с патчнутым globals[′_make_backend′] → слишком хрупко.
    # Вместо этого сделаем _make_backend как атрибут инстанса: переопределим
    # через локальный import singer.engine._make_backend и используем мок.
    import singer.engine as engine_mod
    original = engine_mod._make_backend
    try:
        engine_mod._make_backend = lambda cfg: backend  # type: ignore[attr-defined]
        return engine.run_offline(chart, str(wav_path))
    finally:
        engine_mod._make_backend = original  # type: ignore[attr-defined]
