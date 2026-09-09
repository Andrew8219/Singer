"""Проверка гипотезы: swiftf0 плох на ЧИСТЫХ синусоидах, а не на низких частотах.

Диагностика тембра. Одни и те же частоты подаются тремя способами:
  sine  — чистая синусоида (то, из чего почти целиком состоят наши фикстуры),
  saw   — полосно-ограниченная пила: богатый гармонический спектр,
  vowel — синус, пропущенный через форманты гласной «а».

Нейросетевые питч-трекеры учат на голосе, где гармоники есть всегда. Чистый
синус для них — сигнал вне обучающего распределения. Если ошибка схлопывается
при переходе sine → saw, то низкий RPA swiftf0 в бенчмарке говорит о наборе
фикстур, а не о качестве модели, и набор надо чинить до выбора бэкенда (8.4).

Запуск:
    .venv\\Scripts\\python.exe tools\\diag_timbre.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

from singer.config import ConfigStore
from singer.pitch.backend_yin import YinBackend

MODEL = Path.home() / ".cache" / "singer" / "models" / "swiftf0.onnx"
SR = 16000
DUR_S = 2.0
FREQS = [80, 100, 120, 150, 180, 220, 300, 440, 660, 800, 1000]
RPA_TOL_CENTS = 50.0


def _sine(f: float, t: np.ndarray) -> np.ndarray:
    return np.sin(2 * np.pi * f * t)


def _saw(f: float, t: np.ndarray) -> np.ndarray:
    """Полосно-ограниченная пила: гармоники до Найквиста, амплитуда 1/n."""
    y = np.zeros_like(t)
    n = 1
    while f * n < SR / 2:
        y += np.sin(2 * np.pi * f * n * t) / n
        n += 1
    return y / np.max(np.abs(y))


def _vowel(f: float, t: np.ndarray) -> np.ndarray:
    """Пила через три резонанса гласной «а» (F1 700, F2 1220, F3 2600 Гц)."""
    y = _saw(f, t)
    out = np.zeros_like(y)
    for fc, bw, gain in ((700.0, 130.0, 1.0), (1220.0, 70.0, 0.5), (2600.0, 160.0, 0.25)):
        r = np.exp(-np.pi * bw / SR)
        theta = 2 * np.pi * fc / SR
        a1, a2 = -2 * r * np.cos(theta), r * r
        v = np.zeros_like(y)
        for i in range(2, y.size):
            v[i] = y[i] - a1 * v[i - 1] - a2 * v[i - 2]
        out += gain * v / (np.max(np.abs(v)) + 1e-12)
    return (out / np.max(np.abs(out))).astype(np.float64)


TIMBRES = {"sine": _sine, "saw": _saw, "vowel": _vowel}


def _swiftf0_median(sess, name: str, rank: int, y: np.ndarray) -> float:
    # Модель объявляет tensor(float): приводим ЗДЕСЬ, а не полагаемся на тип,
    # с которым сюда пришёл массив.
    y = np.asarray(y, dtype=np.float32)
    x = y[None, :] if rank == 2 else y[None, None, :]
    f0 = np.asarray(sess.run(None, {name: x})[0]).reshape(-1).astype(np.float64)
    pos = f0[f0 > 0]
    return float(np.median(pos)) if pos.size else 0.0


def _yin_median(backend, y: np.ndarray) -> float:
    frames = backend.process_block(y.astype(np.float32), 0.0)
    pos = [fr.f0_hz for fr in frames if fr.f0_hz > 0 and fr.confidence >= 0.1]
    return float(np.median(pos)) if pos else 0.0


def _cents(got: float, want: float) -> float:
    return 1200.0 * np.log2(got / want) if got > 0 else float("nan")


def main() -> int:
    if not MODEL.exists():
        print(f"нет файла {MODEL}")
        return 1
    sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    rank = len(sess.get_inputs()[0].shape)
    yin = YinBackend(ConfigStore().default)

    t = np.arange(int(SR * DUR_S)) / SR
    hits = {(be, tb): 0 for be in ("swiftf0", "yin") for tb in TIMBRES}

    header = f"{'f':>6s} {'тембр':>6s} | {'swiftf0':>9s} {'ош.':>7s} | {'yin':>9s} {'ош.':>7s}"
    print(header)
    print("-" * len(header))
    for f in FREQS:
        for tb, gen in TIMBRES.items():
            y = (0.3 * gen(float(f), t)).astype(np.float32)
            s_f0 = _swiftf0_median(sess, in_name, rank, y)
            y_f0 = _yin_median(yin, y)
            yin.reset()
            s_c, y_c = _cents(s_f0, f), _cents(y_f0, f)
            if abs(s_c) <= RPA_TOL_CENTS:
                hits[("swiftf0", tb)] += 1
            if abs(y_c) <= RPA_TOL_CENTS:
                hits[("yin", tb)] += 1
            print(f"{f:6d} {tb:>6s} | {s_f0:9.2f} {s_c:+6.0f}ц | {y_f0:9.2f} {y_c:+6.0f}ц")
        print()

    n = len(FREQS)
    print(f"попаданий в ±{RPA_TOL_CENTS:g} центов (из {n} частот):")
    for tb in TIMBRES:
        print(f"  {tb:>6s}:  swiftf0 {hits[('swiftf0', tb)]:2d}/{n}"
              f"   yin {hits[('yin', tb)]:2d}/{n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
