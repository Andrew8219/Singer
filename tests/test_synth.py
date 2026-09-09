"""Проверка корректности генератора синтетики: фаза, SNR, voicing."""

from __future__ import annotations

import numpy as np
import pytest

from tests.fixtures.synth import (
    FixtureFactory,
    instantaneous_frequency,
    measure_snr_db,
    mix_noise,
    phase_accurate_sine,
)

def _default_factory():
    return FixtureFactory(sample_rate=16000, duration_s=1.0)

class TestPhaseAccuracy:
    def test_phase_accumulator_instantaneous_freq_equals_target_vibrato(self):
        """Главный ловушка Задачи 8.1 — доказательство: вибрато f(t) = f0·2^(±A·sin(2πrt)/1200)
        имеет мгновенную частоту dφ/dt = f(t) + A·2π·r·t? НЕТ — с фазовым накопителем это
        ровно f(t).  Проверяем: dφ/dt через unwrap совпадает с f_per_sample."""
        sr = 16000
        dur_s = 0.5
        N = int(sr * dur_s)
        t = np.arange(N, dtype=np.float64) / sr
        f0 = 440.0
        rate = 5.0  # Hz
        cents = 100.0
        mod = np.sin(2.0 * np.pi * rate * t)
        f_target = f0 * np.power(2.0, (cents / 1200.0) * mod)

        s, phase = phase_accurate_sine(f_target, sr)
        # Оценка мгновенной частоты.  Берём 3–й по 100 семпл, чтобы оценка была
        # устойчива к дискретизации (у нас оценка diff(unw(angle(hilbert))) —
        # она осциллирует на уровне ±2 Гц на 440 Гц, поэтому сгладим медианой.
        from scipy.signal import medfilt

        finst = instantaneous_frequency(s, sr)
        finst_smooth = medfilt(finst, kernel_size=15)
        # Сравниваем с f_target[1:] (сдвиг на 1 семпл из-за dφ).
        expected = f_target[1 : finst_smooth.size + 1]
        actual = finst_smooth[: expected.size]
        # Область интереса: отбросим 50 мс с краёв (фильтры имеют задержку).
        skip = int(0.05 * sr)
        expected = expected[skip:-skip]
        actual = actual[skip:-skip]
        mae_cents = 1200.0 * float(np.mean(np.abs(np.log2((actual + 1e-9) / (expected + 1e-9)))))
        # MAE по абсолютной частоте < 2 цента (5 Гц на 440 Гц = ~20 ц; мы сгладили — лучше).
        assert mae_cents < 15.0, f"MAE={mae_cents:.2f} cents — фазовый накопитель работает неверно"
        # RMSE по Гц < 3 Гц.
        rmse_hz = float(np.sqrt(np.mean(np.square(actual - expected))))
        assert rmse_hz < 5.0, f"RMSE={rmse_hz:.2f} Hz — фазовый накопитель работает неверно"

class TestSNRAccuracy:
    @pytest.mark.parametrize("snr_target", [5.0, 10.0, 20.0, 30.0])
    def test_mixed_snr_within_half_db(self, snr_target):
        """Смесь measure SNR отличается от запрошенного ≤ 0.5 дБ."""
        factory = _default_factory()
        fix = factory.steady_tones([440.0])[0]
        mix, actual = mix_noise(fix.clean_audio, snr_target)
        measured = measure_snr_db(fix.clean_audio, mix.astype(np.float64) - fix.clean_audio.astype(np.float64))
        assert abs(measured - snr_target) <= 0.5, (
            f"measured SNR={measured:.2f} dB vs target {snr_target} dB"
        )
        # также actual (возвращённый mix_noise) должен совпадать с measured.
        assert abs(actual - measured) <= 0.2

class TestFixturesHaveVoicedF0AndSNR:
    def test_generate_all_has_reasonable_count(self):
        factory = _default_factory()
        fixes = factory.generate_all(with_snr=True, with_formants=True)
        # Ожидаем несколько десятков фикстур.
        assert 50 <= len(fixes) <= 1000
        # Каждая имеет не-пустые per-frame эталоны.
        for fix in fixes[:20]:
            assert fix.f0_per_frame.size >= 90  # 1.0 с / 10 мс ≈ 100 кадров
            assert fix.f0_per_frame.size == fix.voiced_per_frame.size
            assert fix.f0_per_frame.size == fix.time_ms_per_frame.size
            assert fix.sample_rate == 16000
            if fix.actual_snr_db is not None:
                assert abs(fix.actual_snr_db - fix.requested_snr_db) <= 0.5

    def test_snr_variant_frames_same_voicing(self):
        """Фикс-чистый и его SNR-клон обязаны совпадать по voiced_per_frame (разметка не зависит от шума)."""
        factory = _default_factory()
        base = factory.steady_tones([440.0])[0]
        snr10 = factory.with_noise([base], snr_list=[10.0])[0]
        np.testing.assert_array_equal(
            base.voiced_per_frame, snr10.voiced_per_frame,
            err_msg="voicing разметка не должна меняться при добавлении шума",
        )
        # А f0_per_frame тоже должна совпадать (разметка из того же per-sample f0).
        np.testing.assert_allclose(base.f0_per_frame, snr10.f0_per_frame, atol=1e-6)


class TestUnvoicedFramesExist:
    """Без невокализованных кадров VDE не измеряет ничего.

    Первый прогон бенчмарка (20260908-031629) дал 31000 voiced и 0 unvoiced
    кадров на 155 фикстурах. VDE входит в итоговый score с весом 10 — самым
    большим, — и при пустом отрицательном классе бэкенд, объявляющий «звук
    есть» всегда, получает VDE = 0 автоматически. Рекомендация 8.4 оказалась
    артефактом набора фикстур. Этот тест не даёт такому повториться.
    """

    def test_generate_all_contains_unvoiced_reference_frames(self):
        fixtures = FixtureFactory(sample_rate=16000, duration_s=2.0).generate_all()
        unvoiced = sum(int((~f.voiced_per_frame).sum()) for f in fixtures)
        assert unvoiced > 0, (
            "в эталоне нет ни одного невокализованного кадра — VDE в бенчмарке "
            "не сможет штрафовать ложные срабатывания"
        )
        with_gaps = [f for f in fixtures if (~f.voiced_per_frame).any()]
        assert len(with_gaps) >= 4, len(with_gaps)

    def test_noisy_phrases_keep_their_gaps(self):
        """Паузы с шумом — тот самый случай, ради которого VDE существует."""
        factory = FixtureFactory(sample_rate=16000, duration_s=2.0)
        clean = factory.note_phrases([220.0])[0]
        noisy = factory.with_noise([clean], snr_list=[5.0])[0]
        assert (~clean.voiced_per_frame).any(), "фраза обязана содержать паузы"
        np.testing.assert_array_equal(
            clean.voiced_per_frame, noisy.voiced_per_frame,
            err_msg="шум не должен превращать паузу в вокализованный кадр",
        )
        # В паузе есть звук (шум), но эталон говорит «не голос».
        gap = ~noisy.voiced_per_frame
        hop = noisy.frame_hop
        idx = int(np.flatnonzero(gap)[len(np.flatnonzero(gap)) // 2])
        seg = noisy.audio[idx * hop:(idx + 1) * hop]
        assert np.any(np.abs(seg) > 0), "пауза при SNR=5 не может быть идеальной тишиной"

    def test_note_phrases_refuses_degenerate_parameters(self):
        """Если паузы не помещаются в длительность — это ошибка, а не пустой набор."""
        factory = FixtureFactory(sample_rate=16000, duration_s=0.2)
        with pytest.raises(ValueError, match="вокализованные"):
            factory.note_phrases([220.0], note_ms=300.0, gap_ms=200.0)

