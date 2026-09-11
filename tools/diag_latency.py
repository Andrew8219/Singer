"""Item 9: reported output latency, default params vs latency='low'."""
import sounddevice as sd

print("default output device:", sd.default.device)
for label, kwargs in (
    ("player-current (no latency arg)", {}),
    ("player-fixed (latency='low')", {"latency": "low"}),
    ("low + block 256", {"latency": "low", "blocksize": 256}),
    ("low + block 128", {"latency": "low", "blocksize": 128}),
    ("explicit 0.03s", {"latency": 0.03}),
    ("explicit 0.01s", {"latency": 0.01}),
):
    try:
        kw = {"blocksize": 512}
        kw.update(kwargs)
        s = sd.OutputStream(samplerate=48000, channels=2, dtype="float32", **kw)
        s.start()
        lat = s.latency
        s.stop()
        s.close()
        print(f"{label}: latency={lat} s")
    except Exception as e:  # noqa: BLE001
        print(f"{label}: FAILED: {type(e).__name__}: {e}")
