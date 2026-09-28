"""Показать, какие host API видит PortAudio и какой выберет Singer.

Запуск из корня проекта:
    .venv\\Scripts\\python.exe tools\\diag_hostapi.py
(до 2026-09-27 лежал в корне как check_hostapi.py)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sounddevice as sd  # noqa: E402

from singer.audio.player import AudioPlayer  # noqa: E402

print("Host API, доступные PortAudio:\n")
for i, api in enumerate(sd.query_hostapis()):
    dev = api.get("default_output_device", -1)
    name = sd.query_devices(dev)["name"] if dev is not None and dev >= 0 else "—"
    mark = ""
    if "wasapi" in api["name"].lower():
        mark = "  <- предпочтительный"
    elif api["name"].strip().upper() == "MME":
        mark = "  <- источник задержки 392 мс"
    print(f"  [{i}] {api['name']:24s} устройство вывода: {dev:>3} {name}{mark}")

device, api_name = AudioPlayer._low_latency_output_device(sd)
print(f"\nSinger выберет: {api_name}, устройство {device}")

if device is not None:
    info = sd.query_devices(device)
    print(f"  имя: {info['name']}")
    print(f"  заявленная задержка вывода: "
          f"{float(info['default_low_output_latency']) * 1000:.1f} мс (low) / "
          f"{float(info['default_high_output_latency']) * 1000:.1f} мс (high)")
