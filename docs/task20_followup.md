# Task 20 follow-up: real test audio + torchcodec DLL

## Real test audio now available

`tools/UltraSinger/test_audio/martin_-_vremenno.mp3` — full track (206 s,
44.1 kHz stereo, 320 kbps), supplied directly by the user for exactly this
purpose (smoke-testing the pipeline before trusting it on other songs).
This replaces the 2 s 440 Hz tone that hit `IndexError` in
`ultrastar_writer.py` — a bare sine has no vocal onsets for Whisper/segmentation
to lock onto, so an empty note list was the correct (if unhelpful) response
to that input, not a pipeline bug in itself.

Re-run once the DLL issue below is fixed:

```
<ultrasinger-venv>\Scripts\python.exe tools\make_chart.py ^
    --audio tools\UltraSinger\test_audio\martin_-_vremenno.mp3 ^
    --artist Martin --title "Временно" ^
    --ultrasinger-venv tools\UltraSinger\.venv ^
    --ultrasinger-root tools\UltraSinger ^
    --language ru
```

(Run through Singer's own venv, per `make_chart.py`'s own imports of
`singer.chart.ultrastar` — not UltraSinger's venv; `make_chart.py` shells
out to the UltraSinger venv's python internally via `--ultrasinger-venv`.)

If it parses and copies cleanly, that's not just a smoke test passing —
it's an actual usable chart for one of the three songs the user originally
asked about, so check the resulting `Songs/Martin - Временно/*.txt` by eye
(lyrics roughly line up, notes aren't all crammed at pitch 0, BPM looks
sane) before telling the user it's ready to sing.

## torchcodec DLL: likely cause and fix to try first

"missing `libtorchcodec_core*.dll`" on Windows is a known torchcodec
failure mode, not something specific to this repo: torchcodec's native
extension dynamically loads FFmpeg's shared libraries (`avcodec`,
`avformat`, `avutil`, `swresample`, `swscale`) at import time, and it needs
a **major version it was built against** (FFmpeg 4, 5, 6, or 7 — check
which `torchcodec` version pip installed and what FFmpeg majors it
declares support for) actually present and on `PATH` as DLLs — a Python-only
`ffmpeg-python` or `imageio-ffmpeg` install does NOT provide this; those
just shell out to a separate `ffmpeg.exe`, they don't expose the shared
libs torchcodec's extension links against.

Before doing anything more invasive:

1. Confirm a real FFmpeg is installed system-wide, not just Python-wrapped:
   `ffmpeg -version` and `where ffmpeg` should both resolve. If `ffmpeg`
   isn't on PATH at all, that's very likely the whole problem — install a
   full FFmpeg build (the README's own prerequisite, step already listed
   in the Task 20 setup) and make sure its `bin\` (containing the DLLs, not
   just `ffmpeg.exe`) is on `PATH`.
2. If FFmpeg IS on PATH already, check its major version (`ffmpeg -version`
   first line) against what the installed `torchcodec` supports — pip show
   torchcodec, then its own docs/release notes for the supported FFmpeg
   range. A too-new or too-old FFmpeg (e.g. FFmpeg 8 against a torchcodec
   built for ≤7) is a common mismatch; installing a supported major
   alongside (they can coexist on PATH order) usually resolves it without
   pinning torchcodec down.
3. Only if both of those check out and it still fails: report back the
   exact `ffmpeg -version` output and the full traceback rather than
   guessing further — this is generic upstream Windows packaging friction,
   worth getting right rather than working around with a version pin that
   might just move the failure.

Don't disable/skip the audio-decoding step to route around this — that's
the part of the pipeline doing the actual work; a fix here unblocks every
future import, not just this one file.
