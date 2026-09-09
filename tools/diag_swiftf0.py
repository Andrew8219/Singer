"""Диагностика контракта swiftf0.onnx.

Зачем: в прогоне 20260908-033318 swiftf0_onnx дал 100% RPA на 220/440/660 Гц
и 2-4% на 80/120/800 Гц. Такого распределения ошибок у настоящего
питч-детектора не бывает — это признак неверного декодирования выхода, а не
качества модели. Скрипт печатает фактические метаданные модели и её ответ на
чистых синусоидах, чтобы решить вопрос замером, а не догадкой.

Запуск:
    .venv\\Scripts\\python.exe tools\\diag_swiftf0.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

MODEL = Path.home() / ".cache" / "singer" / "models" / "swiftf0.onnx"
SR = 16000
DUR_S = 2.0
FREQS = [80, 100, 120, 150, 180, 220, 260, 300, 350, 440, 500, 550, 660, 700, 800, 1000]


def main() -> int:
    if not MODEL.exists():
        print(f"нет файла {MODEL}")
        return 1

    sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    print("МЕТАДАННЫЕ МОДЕЛИ")
    for i in sess.get_inputs():
        print(f"  in  {i.name!r:12s} shape={i.shape} type={i.type}")
    for o in sess.get_outputs():
        print(f"  out {o.name!r:12s} shape={o.shape} type={o.type}")
    name = sess.get_inputs()[0].name
    rank = len(sess.get_inputs()[0].shape)
    print()

    n = int(SR * DUR_S)
    t = np.arange(n) / SR

    print(f"{'истина':>8s} {'медиана f0':>11s} {'ошибка':>9s} "
          f"{'мед.conf':>9s} {'кадров':>7s}")
    for f_true in FREQS:
        y = (0.3 * np.sin(2 * np.pi * f_true * t)).astype(np.float32)
        x = y[None, :] if rank == 2 else y[None, None, :]
        outs = sess.run(None, {name: x})
        f0 = np.asarray(outs[0]).reshape(-1).astype(np.float64)
        conf = np.asarray(outs[1]).reshape(-1).astype(np.float64) if len(outs) > 1 \
            else np.ones_like(f0)
        pos = f0[f0 > 0]
        if pos.size == 0:
            print(f"{f_true:8d} {'—':>11s} {'—':>9s} "
                  f"{float(np.median(conf)):9.3f} {f0.size:7d}")
            continue
        med = float(np.median(pos))
        cents = 1200.0 * np.log2(med / f_true)
        print(f"{f_true:8d} {med:11.2f} {cents:+8.0f}ц "
              f"{float(np.median(conf)):9.3f} {f0.size:7d}")

    # Шаг кадров, выведенный из длины выхода — сверяем с HOP_LENGTH = 256.
    y = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    x = y[None, :] if rank == 2 else y[None, None, :]
    f0 = np.asarray(sess.run(None, {name: x})[0]).reshape(-1)
    print(f"\nкадров на {n} семплов: {f0.size} → hop ≈ {n / f0.size:.1f} семплов "
          f"({1000.0 * n / f0.size / SR:.2f} мс); ожидалось 256 (16.00 мс)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
