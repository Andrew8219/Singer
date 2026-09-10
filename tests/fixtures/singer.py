"""SyntheticSinger — fluent-API фасад над синтезатором из tests.fixtures.synth.

Позволяет описывать сцены вида::

    singer = (SyntheticSinger.with_notes([(0, 400, 69), (500, 400, 72)])
              .offset_pitch(cents=25)
              .delayed(ms=30))
    chart, wav_path = singer.render(tmp_path)
    result = singer.run_offline(result, wav_path, chart)

**Дизайн-компромисс (15.2):**
``SyntheticSinger`` НЕ собирает AudioTrack и НЕ вызывает бэкенд сам.  Вместо этого
он возвращает ``(Chart, Path)`` и имеет отдельный метод ``run_offline``, потому
что:

1. ``tests.fixtures.synth.write_synthetic_wav`` уже принимает ту же
   ``notes: list[dict]`` структуру, что и ``build_chart_with_notes``.  Повторно
   сериализовывать структуру нет смысла.
2. Выбор бэкенда (``YinBackend`` vs ``MockPitchBackend``) — это решение теста,
   а не певца.  ``SyntheticSinger`` не должен привязываться к импорту реального
   pitch-бэкенда; он лишь знает, что ``result_from_pipeline`` (теперь
   ``run_offline``) умеет принимать ``backend``.
3. Существующие smoke-тесты уже проверяют, что YinBackend запускается на
   синтезированном WAV.  15.2 хочет именно fluent-API поверх этого.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from singer.chart.model import Chart
from singer.engine import PerformanceResult

from tests.fixtures.synth import (
    build_chart_with_notes,
    run_in_memory,
    write_synthetic_wav,
)


@dataclass(frozen=True)
class _SingerMods:
    """Все настройки искажений «певца».  frozen — чтобы можно было safely клонировать."""

    notes: tuple[dict[str, float], ...]
    sample_rate: int = 16000
    amp: float = 0.5
    f_cents_offset: float = 0.0
    delay_ms: float = 0.0
    f_noise_sigma_cents: float = 0.0
    f_vibrato_depth_cents: float = 0.0
    f_vibrato_rate_hz: float = 5.0
    f_semitone_transpose: float = 0.0
    snr_db: float | None = None


class SyntheticSinger:
    """Fluent-API фасад.  Каждый метод возвращает НОВЫЙ экземпляр (immutable)."""

    def __init__(self, mods: _SingerMods) -> None:
        self._m = mods

    # ------------------------------------------------------------------
    # Конструкторы
    # ------------------------------------------------------------------
    @classmethod
    def with_notes(cls, notes: Sequence[tuple[float, float, int] | dict[str, Any]]) -> "SyntheticSinger":
        """Создать певца по списку нот.

        Args:
            notes: каждый элемент либо ``(start_ms, duration_ms, midi)``, либо
                   ``dict`` с теми же ключами, что ожидает
                   :func:`tests.fixtures.synth.build_chart_with_notes`.
        """
        normalised: list[dict[str, float]] = []
        for raw in notes:
            if isinstance(raw, dict):
                normalised.append({**raw})
            else:
                start_ms, duration_ms, midi = raw
                normalised.append(
                    {
                        "start_ms": float(start_ms),
                        "duration_ms": float(duration_ms),
                        "midi": float(midi),
                    }
                )
        return cls(_SingerMods(notes=tuple(normalised)))

    # ------------------------------------------------------------------
    # Fluent-модификаторы (каждый возвращает НОВЫЙ экземпляр)
    # ------------------------------------------------------------------
    def perfect(self) -> "SyntheticSinger":
        """Вернуть певца БЕЗ искажений.  Используется как baseline."""
        return SyntheticSinger(dataclasses.replace(self._m, f_cents_offset=0.0,
                                                    delay_ms=0.0,
                                                    f_noise_sigma_cents=0.0,
                                                    f_vibrato_depth_cents=0.0,
                                                    f_semitone_transpose=0.0,
                                                    snr_db=None))

    def offset_pitch(self, cents: float) -> "SyntheticSinger":
        """Певец поёт все ноты на ``cents`` центов выше/ниже чарта."""
        return SyntheticSinger(dataclasses.replace(self._m, f_cents_offset=float(cents)))

    def transpose(self, semitones: int) -> "SyntheticSinger":
        """Певец транспонирует ВСЮ мелодию на ``semitones`` полутона."""
        return SyntheticSinger(dataclasses.replace(self._m, f_semitone_transpose=float(semitones)))

    def delayed(self, ms: float) -> "SyntheticSinger":
        """Певец опаздывает на ``ms`` миллисекунд относительно ритма чарта."""
        return SyntheticSinger(dataclasses.replace(self._m, delay_ms=float(ms)))

    def vibrato(self, depth_cents: float = 40.0, rate_hz: float = 5.0) -> "SyntheticSinger":
        """Певец добавляет вибрато ``depth_cents`` × ``rate_hz`` Гц."""
        return SyntheticSinger(dataclasses.replace(
            self._m,
            f_vibrato_depth_cents=float(depth_cents),
            f_vibrato_rate_hz=float(rate_hz),
        ))

    def unstable(self, sigma_cents: float) -> "SyntheticSinger":
        """Певец фальшивит, добавляя гауссов шум ``sigma_cents`` по высоте."""
        return SyntheticSinger(dataclasses.replace(self._m, f_noise_sigma_cents=float(sigma_cents)))

    def with_noise(self, snr_db: float) -> "SyntheticSinger":
        """Певец поёт на фоне белого шума с заданным SNR."""
        return SyntheticSinger(dataclasses.replace(self._m, snr_db=float(snr_db)))

    # ------------------------------------------------------------------
    # Рендеринг + запуск пайплайна
    # ------------------------------------------------------------------
    def render(self, tmp_dir: Path, *, stem: str = "singer") -> tuple[Chart, Path]:
        """Отрендерить ``(chart, wav_path)`` во временную директорию."""
        notes_list = list(self._m.notes)
        chart: Chart = build_chart_with_notes(notes_list)
        wav_path = Path(tmp_dir) / f"{stem}.wav"

        kwargs: dict[str, Any] = dict(
            notes=notes_list,
            output_path=str(wav_path),
            sample_rate=self._m.sample_rate,
            amp=self._m.amp,
            f_cents_offset=self._m.f_cents_offset,
            delay_ms=self._m.delay_ms,
            f_noise_sigma_cents=self._m.f_noise_sigma_cents,
            f_vibrato_depth_cents=self._m.f_vibrato_depth_cents,
            f_vibrato_rate_hz=self._m.f_vibrato_rate_hz,
            f_semitone_transpose=self._m.f_semitone_transpose,
        )
        if self._m.snr_db is not None:
            kwargs["snr_db"] = self._m.snr_db

        write_synthetic_wav(**kwargs)
        return chart, wav_path

    @staticmethod
    def run_offline(
        wav_path: Path,
        chart: Chart,
        *,
        backend: Any = None,
        engine_config: dict[str, Any] | None = None,
    ) -> PerformanceResult:
        """Обёртка над :func:`tests.fixtures.synth.run_in_memory`.

        Вынесен сюда, чтобы у тестов была единая точка входа и не нужно было
        дважды импортировать fixtures.
        """
        return run_in_memory(str(wav_path), chart, backend=backend,
                              engine_config=engine_config)


__all__ = ["SyntheticSinger"]
