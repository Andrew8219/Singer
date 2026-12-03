"""UltraSinger for Singer's in-app importer (runs in the UltraSinger venv).

Same DLL setup as run_ultrasinger.py, plus one thing the command line
cannot do: point UltraSinger's cache (separated stems, Whisper
transcription, pitch data) at a folder that SURVIVES the run.  UltraSinger
already reuses whatever it finds in its cache folder; by default that
folder lives inside a fresh output folder and is deleted at the end, so
nothing was ever reused.  Singer keys the folder by the audio's hash and
the separation model (Songs/.import_cache/<sha>_<quality>/us_cache), so:

* importing the same file again (other title, other lyrics, after an
  error in a later step) skips separation, transcription and pitch;
* "fast" and "accurate" never share stems — UltraSinger's transcription and
  pitch caches are not keyed by the Demucs model, so a shared folder would
  silently mix them.

Usage (called by singer/library/importer.py, not by hand):
    <ultrasinger venv python> singer_import_runner.py --cache-dir DIR -- <UltraSinger args>
"""

import os
import sys

if os.name == "nt":
    import sysconfig
    _tc = os.path.join(sysconfig.get_paths()["purelib"], "torchcodec")
    if os.path.isdir(_tc):
        os.add_dll_directory(_tc)
    _ff = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                       "ffmpeg-7.1-shared", "ffmpeg-7.1-full_build-shared", "bin")
    if os.path.isdir(_ff):
        os.add_dll_directory(os.path.abspath(_ff))

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))


def split_args(argv):
    """(cache_dir, UltraSinger argv) from ``--cache-dir DIR -- ...``."""
    if "--" not in argv:
        raise SystemExit("usage: singer_import_runner.py --cache-dir DIR -- <UltraSinger args>")
    i = argv.index("--")
    own, rest = argv[:i], argv[i + 1:]
    if len(own) != 2 or own[0] != "--cache-dir":
        raise SystemExit("usage: singer_import_runner.py --cache-dir DIR -- <UltraSinger args>")
    return own[1], rest


def main(argv):
    cache_dir, us_args = split_args(argv)
    os.makedirs(cache_dir, exist_ok=True)
    import UltraSinger  # noqa: E402  (after the DLL directories)
    if os.environ.get("SINGER_FFMPEG_BIN"):
        # Singer already supplies the title and artist. A metadata server
        # should never delay a local import or receive the user's filenames.
        from modules.musicbrainz_client import SongInfo

        UltraSinger.search_musicbrainz = lambda title, artist: SongInfo(title, artist or "Unknown Artist")

    UltraSinger.settings.cache_override_path = os.path.abspath(cache_dir)
    if "--keep_cache" not in us_args:  # never let UltraSinger delete it
        us_args = us_args + ["--keep_cache"]
    UltraSinger.main(us_args)


if __name__ == "__main__":
    main(sys.argv[1:])
