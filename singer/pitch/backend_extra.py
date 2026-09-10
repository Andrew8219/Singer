"""Дополнительные pitch-бэкенды Задачи 8.

Отделены от backend_librosa_yin.py, потому что здесь много «если нет того или
инного бэкенда — скип, прогон не падает» (Req 25.6 / Req 10.8).

Правила автоскачивания (Req 6.6):
  * URL берём ТОЛЬКО из config['models'][name]['url'].
  * Никогда не качаем автоматически: если модели нет по пути
    expanduser(cache_dir + filename), бэкенд помечается download_required=True
    и BenchmarkRunner отводит ему статус SKIPPED.  Решение качать — UI + user.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .base import PitchBackend, PitchFrame

# ==========================================================================
# Shared helpers
# ==========================================================================

def _frame_rms(y: np.ndarray, start: int, length: int, eps: float = 1e-12) -> float:  # math constant: eps guards log10(0)
    seg = y[start : start + length]
    if seg.size == 0:
        return -120.0  # math constant: dBFS silence floor
    rms2 = float(np.mean(np.square(seg.astype(np.float64))))
    if rms2 <= eps:
        return -120.0  # math constant: dBFS silence floor
    return float(10.0 * np.log10(rms2 + eps))  # math constant: 10*log10 = power-to-dB

@dataclass
class BackendAvailability:
    available: bool
    reason: str
    download_url: str | None = None

    @classmethod
    def ok(cls) -> "BackendAvailability":
        return cls(True, "")

    @classmethod
    def missing(cls, reason: str, url: str | None = None) -> "BackendAvailability":
        return cls(False, reason, download_url=url)

# ==========================================================================
# Librosa PYIN (offline, HMM = Viterbi over full signal)
# ==========================================================================

class LibrosaPyinBackend:
    """librosa.pyin — офлайн Viterbi-трекер.  realtime_capable=False.

    ПО ВСЕМУ сигналу строится Viterbi, поэтому использовать в реальном времени
    нельзя (Req 6.9).  В бенчмарке прогоняется на тех же фикстурах, но latency
    считается только на per-block вызове (один большой — «процесс всю песню»).
    """

    realtime_capable: bool = False

    def __init__(self, config: dict[str, Any]) -> None:
        p = config["pitch"]
        v = config["voicing"]
        self._frame_length = int(p["aubio_buffer_size"])
        self._hop_size = int(p["aubio_hop_size"])
        self._sample_rate = 16000  # math constant: pipeline-wide 16 kHz analysis rate
        self._fmin = float(v["f0_min_hz"])
        self._fmax = float(v["f0_max_hz"])

    # protocol -----------------------------------------------------------
    @property
    def name(self) -> str:
        return "librosa_pyin"

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def hop_size(self) -> int:
        return self._hop_size

    @property
    def frame_length(self) -> int:
        return self._frame_length

    @property
    def hop_ms(self) -> float:
        # Требует PitchBackend (base.py): шаг кадров в мс.  Раньше свойства
        # не было — тот же локальный расчёт, что в process_block.
        # math constant: samples → ms
        return 1000.0 * self._hop_size / self._sample_rate

    @property
    def context_ms(self) -> float:
        # pyin смотрит на всю трассу сразу — честно указать frame_length,
        # как у YIN, плюс ВЕСЬ сигнал как контекст.  Для бенчмарка latency мы
        # всё равно измеряем end-to-end — это поле влияет только на отчёт.
        # math constant: samples → ms
        return 1000.0 * self._frame_length / self._sample_rate

    def reset(self) -> None:
        pass

    def availability(self) -> BackendAvailability:
        try:
            import librosa  # noqa: F401
            return BackendAvailability.ok()
        except Exception as exc:  # pragma: no cover
            return BackendAvailability.missing(f"librosa unavailable: {exc}")

    def process_block(
        self, audio_16k: np.ndarray, song_time_first_ms: float
    ) -> list[PitchFrame]:
        import librosa

        y = np.asarray(audio_16k, dtype=np.float32)
        if y.size < self._frame_length:
            return []
        f0, vflag, vprob = librosa.pyin(
            y=y,
            sr=self._sample_rate,
            frame_length=self._frame_length,
            hop_length=self._hop_size,
            fmin=self._fmin,
            fmax=self._fmax,
        )
        hop_ms = 1000.0 * self._hop_size / self._sample_rate  # math constant: samples → ms
        frames: list[PitchFrame] = []
        for i in range(f0.size):
            start = i * self._hop_size
            rms_db = _frame_rms(y, start, self._frame_length)
            raw_f0 = float(f0[i]) if np.isfinite(f0[i]) and f0[i] > 0 else 0.0
            conf = float(vprob[i]) if vflag[i] else 0.0
            conf = 0.0 if not np.isfinite(conf) else max(0.0, min(1.0, conf))
            frames.append(
                PitchFrame(
                    song_time_ms=song_time_first_ms + i * hop_ms,
                    f0_hz=raw_f0,
                    confidence=conf,
                    rms_db=rms_db,
                    voiced=None,
                )
            )
        return frames

# ==========================================================================
# Shared ONNX backend skeleton
# ==========================================================================

class _OnnxPitchBackendBase:
    """Обёртка над onnxruntime.InferenceSession, скипы если модели нет."""

    name: str = ""
    realtime_capable: bool = True
    # Переопределить в потомках: ожидаемая размерность входа и имена тензоров.
    _input_name: str = "audio"
    _output_f0_idx: int = 0
    _output_conf_idx: int | None = None

    def __init__(self, config: dict[str, Any]) -> None:
        self._config = dict(config)
        p = config["pitch"]
        v = config["voicing"]
        self._hop_size = int(p["aubio_hop_size"])
        # Длину окна берём у модели, если она известна из её исходников.
        # Запасной вариант — aubio_buffer_size, но это ЧУЖОЙ параметр: пока
        # он используется, context_ms бэкенда читать как факт нельзя.
        self._frame_length = int(
            getattr(self, "_MODEL_FRAME_LENGTH", 0) or p["aubio_buffer_size"]
        )
        self._sample_rate = 16000  # math constant: pipeline-wide 16 kHz analysis rate
        self._fmin = float(v["f0_min_hz"])
        self._fmax = float(v["f0_max_hz"])

        mcfg: dict[str, Any] = config["models"].get(self.name, {})
        cache_dir = Path(config["models"].get("cache_dir", "~/.cache/singer/models")).expanduser()
        self._model_path: Path = cache_dir / mcfg.get("filename", f"{self.name}.onnx")
        self._download_url: str = str(mcfg.get("url", "") or "")

        self._sess = None  # lazy load

    # protocol stubs
    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def hop_size(self) -> int:
        return self._hop_size

    @property
    def frame_length(self) -> int:
        return self._frame_length

    @property
    def hop_ms(self) -> float:
        # math constant: samples → ms (шаг берёт модель, см. process_block)
        return 1000.0 * self._hop_size / self._sample_rate

    @property
    def context_ms(self) -> float:
        # ONNX-модели обычно работают frame-by-frame — frame_length контекста.
        # math constant: 1000.0 переводит семплы в мс (samples → ms)
        return 1000.0 * self._frame_length / self._sample_rate

    def reset(self) -> None:
        # Some stateful models need a reset; stateless ones ignore this.
        pass

    def availability(self) -> BackendAvailability:
        # 1. onnxruntime
        try:
            import onnxruntime  # noqa: F401
        except Exception as exc:  # pragma: no cover
            return BackendAvailability.missing(f"onnxruntime missing: {exc}")
        # 2. model file
        if not self._model_path.exists():
            return BackendAvailability.missing(
                reason=(
                    f"ONNX model not found at {self._model_path}. "
                    "Download explicitly (Req 6.6). URL from config["
                    f"'models']['{self.name}']['url'])."
                ),
                url=self._download_url or None,
            )
        return BackendAvailability.ok()

    # inference ----------------------------------------------------------
    def _ensure_session(self) -> Any:
        if self._sess is not None:
            return self._sess
        import onnxruntime as ort

        avail = self.availability()
        if not avail.available:
            raise RuntimeError(avail.reason)
        # Используем CPU EP по умолчанию; на Task 17.1 можно CUDA.
        self._sess = ort.InferenceSession(
            str(self._model_path),
            providers=["CPUExecutionProvider"],
        )
        # Имя входа берём У МОДЕЛИ, а не угадываем: с захардкоженным "audio"
        # sess.run() падает на любой модели, назвавшей вход иначе.
        inputs = self._sess.get_inputs()
        if not inputs:
            raise RuntimeError(f"{self._model_path} не имеет входов")
        self._input_name = inputs[0].name
        return self._sess

    @staticmethod
    def _validate_looks_like_hz(f0: np.ndarray) -> None:
        """Убедиться, что выход модели — это герцы, а не логиты/номера бинов.

        Контракт ONNX-моделей здесь выведен по документации, а не проверен на
        реальном файле. Если модель отдаёт логиты по питч-бинам (частый способ
        экспорта), молчаливая интерпретация их как герцов даст правдоподобные,
        но полностью неверные метрики — и на них будет выбран основной бэкенд.
        Поэтому падаем громко.
        """
        pos = f0[np.isfinite(f0) & (f0 > 0)]
        if pos.size == 0:
            return
        med = float(np.median(pos))
        # math constant: 10–5000 Hz = sanity-диапазон «похоже на частоту голоса», а не на логиты
        if not (10.0 <= med <= 5000.0):
            raise RuntimeError(
                "выход ONNX-модели не похож на частоту в герцах "
                f"(медиана положительных значений = {med:.3g}). Скорее всего это "
                "логиты или номера питч-бинов: контракт _run_model нужно "
                "сверить с реальной моделью, а не угадывать."
            )

    def _run_model(self, audio_16k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Потомок переопределяет этот метод.

        Возвращает (f0_hz, confidence) с shape=(M,) float64, где M — количество
        кадров, выданных моделью (заранее неизвестно).
        """
        raise NotImplementedError

    def _shape_input(self, y: np.ndarray) -> np.ndarray:
        """Привести аудио к рангу, которого требует САМА модель.

        Ранг берём из ``sess.get_inputs()[0].shape``, а не из наших
        предположений: в python-обёртке swift-f0 вход ранга 2
        (``audio[None, :]``), а выложенный .onnx требует ранг 3 — и
        захардкоженный вариант падает с InvalidArgument.
        """
        sess = self._ensure_session()
        shape = list(sess.get_inputs()[0].shape)
        rank = len(shape)
        # math constant: 1/2/3 = ранги входа ONNX-модели (вектор, батч, батч+канал)
        if rank == 1:
            return y
        if rank == 2:
            return y[None, :]
        if rank == 3:  # math constant: 3 = ранг входа с батч-осью (см. выше)
            # Какая ось канальная, решаем по статическим размерностям;
            # динамическую (строку) считаем осью времени.
            if isinstance(shape[2], int) and shape[2] == 1:
                return y[None, :, None]
            return y[None, None, :]
        raise RuntimeError(
            f"{self.name}: не умею подавать аудио на вход ранга {rank} "
            f"(shape={shape}); контракт модели нужно сверить вручную."
        )

    @property
    def center_offset_samples(self) -> float:
        """Смещение центра первого кадра от начала блока, в семплах.

        Ноль по умолчанию; переопределяется там, где реальное значение взято
        из исходников модели. Без него все кадры уезжают во времени на
        постоянную величину, и RPA падает без видимой причины.
        """
        return 0.0

    def process_block(
        self, audio_16k: np.ndarray, song_time_first_ms: float
    ) -> list[PitchFrame]:
        y = np.asarray(audio_16k, dtype=np.float32)
        if y.size < 64:  # math constant: 64 семпла = минимум для одного окна любой ONNX-модели здесь
            return []
        f0, conf = self._run_model(y)
        if f0.size == 0:
            return []
        self._validate_looks_like_hz(f0)
        # Шаг кадров берём ИЗ САМОЙ МОДЕЛИ: сколько кадров она выдала на этот
        # кусок аудио. Брать сюда pitch.aubio_hop_size нельзя — это параметр
        # другого бэкенда, и при несовпадении каждый кадр встанет не на своё
        # место во времени, а метрики окажутся правдоподобными и неверными.
        # math constant: 1000.0 переводит семплы в мс (samples → ms), шаг берётся из самой модели
        hop_ms = 1000.0 * (y.size / f0.size) / self._sample_rate
        offset_ms = 1000.0 * self.center_offset_samples / self._sample_rate
        frames: list[PitchFrame] = []
        hop_samples = max(1, int(round(y.size / f0.size)))
        for i in range(f0.size):
            start = i * hop_samples
            length = self._frame_length
            if start + length > y.size:
                length = max(1, y.size - start)
            rms_db = _frame_rms(y, start, length)
            raw_f0 = float(f0[i]) if np.isfinite(f0[i]) and f0[i] > 0 else 0.0
            c = float(conf[i]) if i < conf.size and np.isfinite(conf[i]) else 0.0
            c = max(0.0, min(1.0, c))
            frames.append(
                PitchFrame(
                    song_time_ms=song_time_first_ms + offset_ms + i * hop_ms,
                    f0_hz=raw_f0,
                    confidence=c,
                    rms_db=rms_db,
                    voiced=None,
                )
            )
        return frames

# ==========================================================================
# SwiftF0 (ONNX)
# ==========================================================================

class Swiftf0OnnxBackend(_OnnxPitchBackendBase):
    """SwiftF0 — сверхлёгкий pitch-трекер с ONNX-экспортом.

    Предполагаемый контракт входа/выхода (подгоним, если реальная модель будет
    другой — сейчас это Best-effort, потому что URL моделей в default.yaml
    пустой; пользователь их скачает сам).  SwiftF0 обычно:
      * input shape = [1, T] или [T]   (аудио 16кГц)
      * outputs = f0[M], conf[M], или кортеж тензоров.

    Мы делаем наиболее общий вариант: пытаемся взять f0 из output 0, conf из output 1.
    """

    name = "swiftf0_onnx"
    realtime_capable = True

    # Сверено с исходниками lars76/swift-f0 (swift_f0/core.py):
    #   TARGET_SAMPLE_RATE = 16000, FRAME_LENGTH = 1024, HOP_LENGTH = 256,
    #   CENTER_OFFSET = (FRAME_LENGTH - 1) / 2 - STFT_PADDING = 127.5,
    #   outputs = (pitch_hz, confidence), диапазон 46.875 .. 2093.75 Гц.
    # math constant: константы архитектуры swift-f0 из её исходников (см. комментарий выше)
    _CENTER_OFFSET_SAMPLES = 127.5
    _MODEL_FRAME_LENGTH = 1024  # → context_ms = 64.0, а не 128.0 от aubio

    @property
    def center_offset_samples(self) -> float:
        return self._CENTER_OFFSET_SAMPLES

    def _run_model(self, audio_16k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sess = self._ensure_session()
        inp = {self._input_name: self._shape_input(audio_16k.astype(np.float32))}
        outs = sess.run(None, inp)
        f0 = np.asarray(outs[0], dtype=np.float64).reshape(-1)
        if len(outs) >= 2:
            conf = np.asarray(outs[1], dtype=np.float64).reshape(-1)
        else:
            conf = np.ones_like(f0)
        # Отсекаем нефизические значения (критично, чтобы не сломать octave-gate).
        f0 = np.where((f0 >= self._fmin) & (f0 <= self._fmax), f0, 0.0)
        conf = np.clip(conf, 0.0, 1.0)
        return f0, conf

# ==========================================================================
# RMVPE (ONNX) — типичное API 16000 Гц, hop 10 мс, 21 класс на мел-фичах
# ==========================================================================

class RmvpeOnnxBackend(_OnnxPitchBackendBase):
    """RMVPE через ONNX.

    RMVPE обычно принимает [1, 1, mels, frames] или [batch=1, T]; здесь — та
    же обобщённая обёртка.  Важно только, чтобы Hop 10 мс совпадал с нашей сеткой.
    """

    name = "rmvpe_onnx"
    realtime_capable = True

    def _run_model(self, audio_16k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sess = self._ensure_session()
        inp = {self._input_name: self._shape_input(audio_16k.astype(np.float32))}
        outs = sess.run(None, inp)
        # 0-й выход: распределение [M, n_classes] или [1, M, n_classes]
        logits = np.asarray(outs[0], dtype=np.float64)
        if logits.ndim == 3:  # math constant: 3 = ранг выхода с батч-осью [1, M, n_classes]
            logits = logits[0]
        # softmax, weighted sum -> f0.
        if logits.ndim == 2:
            p = np.exp(logits - np.max(logits, axis=1, keepdims=True))
            p /= np.sum(p, axis=1, keepdims=True)
            conf = np.max(p, axis=1)
            # Сетка классов RMVPE: ФИКСИРОВАННЫЙ шаг 20 центов от 32.7 Гц
            # (cents = 20·i + 1997.3794...).  Раньше здесь был linspace до
            # выдуманного fmax, из-за чего шаг зависел от числа классов и не
            # совпадал с реальным.
            n_classes = logits.shape[1]
            # math constant: сетка классов RMVPE — шаг 20 центов от C1 (32.7 Гц = 1997.38 центов ниже A4)
            cents = 20.0 * np.arange(n_classes, dtype=np.float64) + 1997.3794084376191
            # Локальное среднее вокруг argmax (±4 бина), как в оригинальном
            # RMVPE.  Мат.ожидание по ВСЕМУ распределению смещает f0 к центру
            # диапазона и даёт систематически неверную частоту.
            best = np.argmax(p, axis=1)
            # math constant: ±4/+5 бинов = локальное окно среднего вокруг argmax (оригинальный RMVPE)
            lo = np.clip(best - 4, 0, n_classes)
            hi = np.clip(best + 5, 0, n_classes)
            cents_hat = np.empty(p.shape[0], dtype=np.float64)
            for i in range(p.shape[0]):
                w = p[i, lo[i]:hi[i]]
                c = cents[lo[i]:hi[i]]
                wsum = float(w.sum())
                cents_hat[i] = float((w @ c) / wsum) if wsum > 0 else 0.0
            f0 = 10.0 * np.power(2.0, cents_hat / 1200.0)  # math constant: сетка RMVPE задана в центах от 10 Гц
        else:
            # Уже выдали непрерывное f0 напрямую.
            f0 = logits.reshape(-1)
            conf = np.ones_like(f0)
        f0 = np.where((f0 >= self._fmin) & (f0 <= self._fmax), f0, 0.0)
        conf = np.clip(conf, 0.0, 1.0)
        return f0, conf

# ==========================================================================
# Aubio (optional benchmark-only, per Req 25.6)
# ==========================================================================

class AubioBackend:
    """Aubio's yinfft (или yaapt) — опциональный benchmark-only бэкенд.

    Если aubio не установлен (вероятней всего, на Python 3.13 win64),
    availability().available == False, бенчмарк скипает без падения.
    """

    realtime_capable = True
    name = "aubio_yinfft"

    def __init__(self, config: dict[str, Any]) -> None:
        p = config["pitch"]
        v = config["voicing"]
        self._frame_length = int(p["aubio_buffer_size"])
        self._hop_size = int(p["aubio_hop_size"])
        self._sample_rate = 16000  # math constant: pipeline-wide 16 kHz analysis rate
        self._fmin = float(v["f0_min_hz"])
        self._fmax = float(v["f0_max_hz"])

    # protocol -----------------------------------------------------------
    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def hop_size(self) -> int:
        return self._hop_size

    @property
    def frame_length(self) -> int:
        return self._frame_length

    @property
    def hop_ms(self) -> float:
        # math constant: samples → ms (тот же расчёт, что в process_block ниже)
        return 1000.0 * self._hop_size / self._sample_rate

    @property
    def context_ms(self) -> float:
        return 1000.0 * self._frame_length / self._sample_rate  # math constant: samples → ms

    def reset(self) -> None:
        pass

    def availability(self) -> BackendAvailability:
        try:
            import aubio  # noqa: F401
            return BackendAvailability.ok()
        except Exception as exc:
            return BackendAvailability.missing(f"aubio not installed: {exc}")

    def process_block(
        self, audio_16k: np.ndarray, song_time_first_ms: float
    ) -> list[PitchFrame]:
        import aubio

        y = np.asarray(audio_16k, dtype=np.float32)
        if y.size < self._frame_length:
            return []
        pitch_o = aubio.pitch(
            "yinfft", self._frame_length, self._hop_size, self._sample_rate
        )
        pitch_o.set_unit("Hz")
        pitch_o.set_tolerance(0.85)  # math constant: порог уверенности aubio yinfft (рекомендация upstream)

        hop_ms = 1000.0 * self._hop_size / self._sample_rate  # math constant: samples → ms
        frames: list[PitchFrame] = []
        i = 0
        total_read = 0
        while total_read + self._frame_length <= y.size:
            chunk = y[total_read : total_read + self._hop_size]
            f = float(pitch_o(chunk)[0])
            conf = float(pitch_o.get_confidence())
            rms_db = _frame_rms(y, total_read, self._frame_length)
            raw_f0 = f if (self._fmin <= f <= self._fmax) else 0.0
            conf = 0.0 if not np.isfinite(conf) else max(0.0, min(1.0, conf))
            frames.append(
                PitchFrame(
                    song_time_ms=song_time_first_ms + i * hop_ms,
                    f0_hz=float(raw_f0),
                    confidence=float(conf),
                    rms_db=float(rms_db),
                    voiced=None,
                )
            )
            total_read += self._hop_size
            i += 1
        return frames

# ==========================================================================
# Registry — чтобы benchmark собирал все бэкенды, включая LibrosaYin из
# другого модуля.
# ==========================================================================

def make_all_backends(
    config: dict[str, Any],
) -> dict[str, tuple[PitchBackend, BackendAvailability]]:
    """Построить все доступные бэкенды с их статусом доступности.

    Возвращает {name: (backend, availability)}.
    """
    from .backend_yin import YinBackend

    backends: dict[str, tuple[Any, BackendAvailability]] = {}

    yin = YinBackend(config)
    backends[yin.name] = (yin, BackendAvailability.ok())

    pyin = LibrosaPyinBackend(config)
    backends[pyin.name] = (pyin, pyin.availability())

    for cls in (Swiftf0OnnxBackend, RmvpeOnnxBackend, AubioBackend):
        try:
            b = cls(config)
        except Exception as exc:  # pragma: no cover
            backends[cls.name] = (None, BackendAvailability.missing(str(exc)))
            continue
        backends[b.name] = (b, b.availability())
    return backends

__all__ = [
    "LibrosaPyinBackend",
    "Swiftf0OnnxBackend",
    "RmvpeOnnxBackend",
    "AubioBackend",
    "BackendAvailability",
    "make_all_backends",
]