"""Что именно слышит Singer с твоего микрофона.

Записывает несколько секунд, прогоняет тем же самым YIN, которым пользуется
приложение, и печатает найденную высоту нотами. Ощущение «определяет не ту
ноту» превращается в цифры: что спел, что услышал, на сколько центов мимо.

Запуск (из корня проекта):
    .venv\\Scripts\\python.exe tools\\diag_mic_pitch.py
    .venv\\Scripts\\python.exe tools\\diag_mic_pitch.py --seconds 8 --device 3
    .venv\\Scripts\\python.exe tools\\diag_mic_pitch.py --list

ВАЖНО: пой БЕЗ минусовки. Если фонограмма играет через колонки, микрофон
слышит и её, и детектор может вести аккомпанемент, а не голос.
"""

from __future__ import annotations

import argparse
import math
import sys

import numpy as np

from singer.config import ConfigStore
from singer.pitch.backend_yin import YinBackend

TARGET_SR = 16000
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def hz_to_midi(f_hz: float) -> float:
    return 69.0 + 12.0 * math.log2(f_hz / 440.0)


def note_name(f_hz: float) -> tuple[str, float]:
    """Ближайшая нота и отклонение от неё в центах."""
    midi = hz_to_midi(f_hz)
    nearest = round(midi)
    cents = (midi - nearest) * 100.0
    return f"{NOTE_NAMES[int(nearest) % 12]}{int(nearest) // 12 - 1}", cents


def list_devices(sd) -> None:
    print("Устройства ВВОДА:\n")
    default_in = sd.default.device[0]
    for i, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] <= 0:
            continue
        api = sd.query_hostapis(dev["hostapi"])["name"]
        mark = "  <- по умолчанию" if i == default_in else ""
        print(f"  [{i:3d}] {dev['name'][:44]:44s} {api:22s} "
              f"{int(dev['default_samplerate'])} Гц{mark}")


def record(sd, seconds: float, device):
    """Записать моно. Просим 16 кГц; если устройство не умеет — берём его
    частоту и прореживаем, как это делает InputStream."""
    for sr in (TARGET_SR, None):
        try:
            rate = sr or int(sd.query_devices(
                device if device is not None else sd.default.device[0]
            )["default_samplerate"])
            print(f"Запись {seconds:g} с на {rate} Гц... ПОЙ ОДНУ РОВНУЮ НОТУ.")
            data = sd.rec(int(seconds * rate), samplerate=rate,
                          channels=1, dtype="float32", device=device)
            sd.wait()
            audio = data[:, 0]
            if rate != TARGET_SR:
                n_out = int(round(audio.size * TARGET_SR / rate))
                audio = np.interp(
                    np.linspace(0, audio.size - 1, n_out),
                    np.arange(audio.size), audio,
                ).astype(np.float32)
            return audio
        except Exception as exc:
            if sr is None:
                raise
            print(f"  {rate} Гц не принято ({exc}); пробую частоту устройства")
    raise RuntimeError("не удалось записать")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--device", type=int, default=None)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)

    import sounddevice as sd

    if args.list:
        list_devices(sd)
        return 0

    dev = args.device if args.device is not None else sd.default.device[0]
    info = sd.query_devices(dev)
    api = sd.query_hostapis(info["hostapi"])["name"]
    print(f"Вход: [{dev}] {info['name']} ({api})\n")

    audio = record(sd, args.seconds, args.device)

    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0
    rms_db = 20 * math.log10(rms) if rms > 0 else float("-inf")
    print(f"\nУровень: пик {peak:.3f}, RMS {rms_db:.1f} dBFS")
    if peak < 0.01:
        print("  !! Сигнала почти нет. Проверь, тот ли это микрофон и не выключен ли он.")
    elif peak > 0.99:
        print("  !! Клиппинг. Убавь усиление, иначе высота определяется по искажениям.")

    backend = YinBackend(ConfigStore().default)
    frames = backend.process_block(audio.astype(np.float32), 0.0)
    voiced = [f for f in frames if f.f0_hz > 0 and f.confidence >= 0.5]

    print(f"\nКадров всего {len(frames)}, уверенных {len(voiced)} "
          f"({100 * len(voiced) / max(1, len(frames)):.0f}%)")
    if not voiced:
        print("  Высота не определилась ни на одном кадре.")
        print("  Обычные причины: слишком тихо; шум сильнее голоса; поёшь шёпотом.")
        return 1

    f0 = np.array([f.f0_hz for f in voiced])
    conf = np.array([f.confidence for f in voiced])
    med = float(np.median(f0))
    name, cents = note_name(med)
    print(f"\nМЕДИАНА: {med:.1f} Гц  =  {name} ({cents:+.0f} центов)")
    print(f"Уверенность: медиана {float(np.median(conf)):.2f}, "
          f"минимум {float(conf.min()):.2f}")

    # Разброс в полутонах: если он около 12 — детектор прыгает через октаву.
    midi = np.array([hz_to_midi(x) for x in f0])
    spread = float(np.percentile(midi, 95) - np.percentile(midi, 5))
    print(f"Разброс высоты: {spread:.1f} полутона "
          f"({'ровно' if spread < 1.0 else 'гуляет'})")
    if spread > 9.0:
        print("  !! Похоже на октавные прыжки: детектор то ловит основной тон,")
        print("     то его половину или удвоение. Обычно это шум или фонограмма в микрофоне.")

    print("\nПо секундам (что слышал детектор):")
    hop_ms = 1000.0 * backend.hop_size / backend.sample_rate
    for sec in range(int(args.seconds)):
        lo, hi = sec * 1000.0, (sec + 1) * 1000.0
        chunk = [f for f in voiced if lo <= f.song_time_ms < hi]
        if not chunk:
            print(f"  {sec:2d} с  —  тишина / не определилось")
            continue
        m = float(np.median([f.f0_hz for f in chunk]))
        nm, ct = note_name(m)
        c = float(np.median([f.confidence for f in chunk]))
        print(f"  {sec:2d} с  {m:7.1f} Гц  {nm:4s} {ct:+4.0f}ц  "
              f"уверенность {c:.2f}  кадров {len(chunk)}")

    print("\nСравни последнюю колонку с тем, что ты пел.")
    print("Если ноты совпадают — детектор в порядке, и дело в отрисовке или в октаве фразы.")
    print("Если стабильно на октаву ниже/выше — октавная ошибка YIN.")
    print("Если скачет — в микрофон попадает фонограмма или слишком много шума.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
