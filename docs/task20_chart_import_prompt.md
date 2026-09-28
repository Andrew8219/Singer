# Task 20: song-import pipeline (audio -> Singer-compatible UltraStar chart)

## Why this exists

The user wants to add songs by specific artists (not covered by any public
UltraStar database) to `Songs/`. There is no manual chart-authoring tool in
this repo, and hand-timing notes/pitch by ear does not scale. The plan is to
use **UltraSinger** (github.com/rakuri255/UltraSinger, MIT-licensed,
actively maintained), an existing open-source tool that takes an audio file
and auto-generates a full UltraStar `.txt` (vocal separation via Demucs,
lyric+timing alignment via WhisperX, pitch via its own pitcher), then wrap
it so its output is validated against **our own parser** before it ever
reaches the app.

I could not set this up myself: my cloud sandbox can reach GitHub (cloned
the repo fine) but its network policy blocks pypi.org/files.pythonhosted.org
entirely, so I can't install UltraSinger's dependencies (torch, whisperx,
demucs — several GB) there. This needs to run on the user's own machine,
which already has normal internet access for `pip`/`git` (Task 8's
swiftf0/rmvpe model downloads and every other dependency install so far
went through that machine, not through me).

## Hard constraint — do not skip

**Never use UltraSinger's built-in YouTube-download input mode** (`-i
<url>`), and never fetch copyrighted audio from any source on the user's
behalf. `-i` only ever takes a **local audio file path the user already
has** (their own legally-obtained file). This is a standing rule for this
task, not a suggestion — if the user asks for a specific song and hasn't
supplied the audio file, stop and ask for the file; don't reach for
`yt-dlp` (a dependency UltraSinger pulls in for its own URL mode) to get it
for them.

## Setup

1. Confirm Python 3.12 is available (`py -3.12 --version` on Windows;
   UltraSinger's `pyproject.toml` pins `requires-python = ">=3.12,<3.14"`
   and pins `torch==2.8.0` — a different Python minor version will not
   resolve those pins). Install Python 3.12 first if it's missing; don't
   try to force it onto 3.11 or 3.13-only by relaxing the pin, that's
   UltraSinger's own upstream compatibility statement, not ours to
   second-guess.
2. Install ffmpeg with PATH (README's own prerequisite) if not already
   present — check with `ffmpeg -version` first (the project likely
   already needed it for something; don't reinstall blind).
3. Clone `https://github.com/rakuri255/UltraSinger` into a sibling location
   OUTSIDE the `Singer` package proper — e.g.
   `C:\Users\Lord\Projects\Singer\tools\UltraSinger\` is fine (it's a
   separate tool invoked as a subprocess, not a Singer dependency; don't
   add its packages to Singer's own `pyproject.toml`/venv).
4. Create a **separate** Python 3.12 venv for it (`tools\UltraSinger\.venv`)
   — do not install its dependencies into Singer's own venv; the two
   projects pin different, unrelated dependency sets (Singer has no PyTorch
   dependency at all today and shouldn't acquire one just for this).
   Run the repo's own `install/` script for the OS (CPU variant unless the
   machine actually has an NVIDIA CUDA GPU — check `nvidia-smi` first
   rather than assuming).
5. Smoke-test with any short, freely-licensed audio clip (not one of the
   target songs) before trusting it on real material — e.g. a Creative
   Commons sample, or a few seconds of synthesized audio. Confirm it
   produces a `.txt` + separated vocal/instrumental output before moving on.

## The wrapper: `tools/make_chart.py` (in the Singer repo, Singer's own venv)

A script that takes an audio file path plus artist/title, drives
UltraSinger as a subprocess (its own venv's python, not Singer's), and
validates the result through Singer's **actual** parser — not a
re-implementation of what "should" be valid UltraStar syntax:

```
python tools/make_chart.py --audio "C:\path\to\song.mp3" \
    --artist "Егор Натс" --title "..." \
    --ultrasinger-venv "C:\Users\Lord\Projects\Singer\tools\UltraSinger\.venv" \
    --ultrasinger-root "C:\Users\Lord\Projects\Singer\tools\UltraSinger"
```

Behavior:

1. Run UltraSinger via `subprocess.run([venv_python, "src/UltraSinger.py",
   "-i", audio_path, "-o", tmp_out_dir, "--format_version", "0.3.0"], ...)`.
   Use **format version 0.3.0** explicitly (UltraSinger defaults to 1.2.0,
   a newer UltraStar dialect) — pick the version whose note/header syntax
   `singer/chart/ultrastar.py` was actually written against (classic
   `: start length pitch text` / `-` / `E`, `#MP3`/`#AUDIO`,
   `#TITLE`/`#ARTIST`/`#BPM`/`#GAP`), rather than assuming 1.2.0 round-trips
   cleanly — verify against step 2, don't guess.
   Leave vocal separation ENABLED (default) — the whole point is clean
   vocal-only pitch detection; disabling it would make the auto-generated
   pitch curve worse, not faster.
2. Find the produced `.txt` in `tmp_out_dir`. Parse it with the project's
   own `UltraStarParser.parse(path, golden_weight=...)`
   (`singer/chart/ultrastar.py` — import it, don't hand-roll a second
   parser or a regex check of "does this look like UltraStar syntax"). If
   parsing raises, print the exception, the offending line if one is
   identifiable (`RelativeModeUnsupported`/`ValueError`/`EncodingError` all
   carry enough to point at a line or missing header), and stop — do not
   attempt to autocorrect chart syntax speculatively. If a real,
   reproducible incompatibility turns up (e.g. a header format_version
   0.3.0 doesn't actually cover, or an encoding UltraSinger writes that
   `FALLBACK_ENCODINGS` doesn't try), report it back rather than papering
   over it with a silent text transform — that's a genuine gap in either
   tool worth knowing about, not a thing to hide.
3. On successful parse, additionally sanity-check the loaded `Chart`
   against what a human would expect before calling it done: non-empty
   `phrases`, at least one pitched (`is_pitched=True`) note, `bpm > 0`,
   `audio_file` pointing at a file that actually exists relative to the
   chart. These are cheap assertions, not a scoring run — the point is
   catching an UltraSinger failure mode (e.g. a fully-instrumental
   detection with zero notes) before it reaches `Songs/`.
4. Copy the validated `.txt` and UltraSinger's separated/converted audio
   (whatever it names the final mixed-down file — check its own output
   folder layout rather than assuming a filename) into
   `Songs/<Artist> - <Title>/`, matching the folder-naming convention
   already used by the existing content in that directory (check what's
   there now; match it rather than inventing a new convention).
5. Print a short report: parsed OK / note count / phrase count / detected
   language / any warnings the parser logged (`logger.warning` calls in
   `ultrastar.py` — e.g. multiplayer markers ignored, multiple `#BPM`
   headers). This is the operator's signal that the chart is usable, not
   just that a file was written.

## What NOT to do

- Don't write a second UltraStar syntax validator from scratch — the whole
  point of routing through `UltraStarParser.parse()` is that "does this
  chart work in Singer" and "does this pass validation" are the same
  question, checked by the same code the app actually runs.
- Don't fetch audio from YouTube or any other source on the user's behalf,
  even via UltraSinger's own built-in support for it. Local files the user
  supplies, always.
- Don't merge UltraSinger's dependencies into Singer's `pyproject.toml` or
  venv — keep them fully separate processes/environments; Singer's own
  runtime has no business depending on PyTorch.
- Don't silently rewrite UltraSinger's chart output to "fix" format
  mismatches you haven't actually diagnosed — if `--format_version 0.3.0`
  doesn't parse cleanly, say exactly what `UltraStarParser.parse()` raised
  and on which line, rather than guessing at a transform.

## Tests

`tools/` scripts in this repo haven't needed pytest coverage before (they're
operator scripts, not library code — `tools/diag_mic_pitch.py`,
`check_hostapi.py` have none either), so a full test suite isn't required
here. But `make_chart.py`'s validation step (2-3 above) IS worth a small
unit test with a hand-written minimal valid/invalid UltraStar fixture
string, run directly against `UltraStarParser.parse` through whatever
thin function `make_chart.py` exposes for it (extract the
validate-and-report logic into an importable function rather than burying
it in `if __name__ == "__main__":`, so it's testable without invoking the
real UltraSinger subprocess).
