"""Generate Singer's demo songs: original melody, lyrics and synthesized audio.

Run from the repo root:
    python tools/make_demo_songs.py                 # the bundled demo song
    python tools/make_demo_songs.py --gallery DIR   # + extra songs for screenshots

Everything here is original material made for Singer (melody, words,
arrangement), so the demo can ship with the app and live in a public
repository.  The bundled song goes to singer/assets/demo/<folder>/ and is
copied into an empty library on first start (singer/library/demo.py):

    <folder>/<folder>.txt              UltraStar chart for the instrumental
    <folder>/<folder> (плюс).txt       the same notes, audio with a guide voice
    <folder>/<folder> [minus].ogg      instrumental (bass, chords, drums)
    <folder>/<folder> [vocal].ogg      instrumental + synthesized guide voice
    <folder>/cover.png                 cover art (drawn here)
    lyrics/<folder>.txt                the sung lines (library «Текст» badge)

Deterministic: the same script makes the same notes and the same samples
(noise comes from a seeded generator); the .ogg bytes still differ between
runs because the Vorbis encoder picks a random stream serial number.  Only numpy, soundfile and, for the
cover, PySide6 are needed — all of them are Singer's own dependencies.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DEMO_DIR = REPO / "singer" / "assets" / "demo"
SR = 44100

# ---- the song ------------------------------------------------------------------

#: (syllable, length in UltraStar beats, MIDI note, golden).  One beat is a
#: sixteenth note; every line starts on a 2-bar (32-beat) grid.
Line = list[tuple[str, int, int, bool]]


@dataclass(frozen=True)
class Song:
    artist: str
    title: str
    bpm: float                 # quarter notes per minute (#BPM in the chart)
    chords: list[list[str]]    # per line: one chord per bar (2 bars)
    lines: list[Line]
    hue: int                   # cover colour, 0..359
    intro_bars: int = 2
    outro_bars: int = 2

    @property
    def folder(self) -> str:
        return f"{self.artist} - {self.title}"


def L(*notes) -> Line:  # noqa: N802 - reads like the chart
    out = []
    for n in notes:
        syl, dur, midi = n[:3]
        out.append((syl, dur, midi, len(n) > 3 and bool(n[3])))
    return out


FIRST_SONG = Song(
    artist="Singer Demo",
    title="Первая песня",
    bpm=96.0,
    hue=192,
    chords=[["C", "Am"], ["F", "G"], ["C", "Am"], ["F", "G"],
            ["F", "G"], ["Em", "Am"], ["F", "G"], ["C", "C"]],
    lines=[
        L(("У", 2, 64), ("тро ", 2, 64), ("ти", 2, 67), ("хо ", 2, 67),
          ("вхо", 2, 69), ("дит ", 2, 67), ("в дом,", 8, 64)),
        L(("Солн", 2, 65), ("це ", 2, 69), ("пи", 2, 69), ("шет ", 2, 67),
          ("за ", 2, 65), ("ок", 2, 64), ("ном,", 8, 62)),
        L(("Я ", 2, 64), ("по", 2, 67), ("ю, ", 4, 72), ("и ", 2, 72),
          ("мне ", 2, 71), ("лег", 2, 69), ("ко —", 6, 69)),
        L(("Го", 2, 69), ("лос ", 2, 67), ("мой ", 2, 65), ("ле", 2, 64),
          ("тит ", 2, 62), ("да", 2, 64), ("ле", 2, 62), ("ко.", 10, 60, True)),
        L(("Ла-", 2, 69), ("ла-", 2, 69), ("лей, ", 4, 72, True), ("зву", 2, 71),
          ("чи ", 2, 69), ("силь", 2, 67), ("ней,", 6, 67)),
        L(("Пой ", 2, 67), ("со ", 2, 67), ("мной, ", 4, 71), ("пой ", 2, 69),
          ("сме", 2, 67), ("лей,", 8, 64)),
        L(("Каж", 2, 65), ("дой ", 2, 65), ("но", 2, 69), ("той, ", 2, 69),
          ("каж", 2, 67), ("дым ", 2, 67), ("днём", 8, 71)),
        L(("Мы ", 2, 72), ("ме", 2, 71), ("ло", 2, 69), ("ди", 2, 67),
          ("ю ", 2, 64), ("най", 2, 62), ("дём.", 12, 60, True)),
    ],
)

# Extra songs for the screenshot gallery only (not bundled): a seeded walk
# over the major pentatonic, words from a small pool of invented lines.
GALLERY = [
    ("Singer Demo", "Лестница", 104, 28),
    ("Северный ветер", "Огни на воде", 88, 220),
    ("Северный ветер", "Дорога домой", 112, 260),
    ("Мира Лето", "Утренний чай", 92, 32),
    ("Мира Лето", "Бумажный город", 100, 300),
    ("Квартет «Октава»", "Лунный вальс", 84, 140),
    ("Квартет «Октава»", "Тёплый дождь", 96, 350),
]
_POOL = [
    "Ветер тихо шепчет мне", "Свет горит в моём окне", "Мы идём сквозь этот день",
    "Город спит, и тает тень", "Нота за нотой вверх", "Голос звенит для всех",
    "Небо в ладонях держу", "Песню тебе подарю", "Снова начнётся рассвет",
    "Всё, что нужно, — этот свет",
]
_CHORDS = [["C", "Am"], ["F", "G"], ["Em", "Am"], ["F", "G"]]
_PENTA = [60, 62, 64, 67, 69, 72, 74]


def gallery_song(artist: str, title: str, bpm: float, hue: int, seed: int) -> Song:
    rng = np.random.default_rng(seed)
    lines = []
    for i in range(6):
        words = _POOL[(seed + i * 3) % len(_POOL)].split()
        notes, idx = [], int(rng.integers(1, 4))
        for wi, w in enumerate(words):
            parts = _split_syllables(w)
            for pi, syl in enumerate(parts):
                idx = int(np.clip(idx + rng.integers(-2, 3), 0, len(_PENTA) - 1))
                last = wi == len(words) - 1 and pi == len(parts) - 1
                syl = syl + (" " if pi == len(parts) - 1 and not last else "")
                notes.append((syl, 6 if last else int(rng.choice([2, 2, 4])), _PENTA[idx],
                              last and i % 2 == 1))
        while sum(n[1] for n in notes) > 28:
            notes = notes[:-1]
        lines.append(notes)
    return Song(artist=artist, title=title, bpm=float(bpm), hue=hue,
                chords=[_CHORDS[i % 4] for i in range(len(lines))], lines=lines)


_VOWELS = set("аеёиоуыэюяАЕЁИОУЫЭЮЯ")


def _split_syllables(word: str) -> list[str]:
    """Rough Russian syllables (one vowel each) — enough for gallery words."""
    out, cur = [], ""
    for i, ch in enumerate(word):
        cur += ch
        if ch in _VOWELS:
            rest = word[i + 1:]
            if any(c in _VOWELS for c in rest):
                out.append(cur)
                cur = ""
    if cur:
        if out and not any(c in _VOWELS for c in cur):
            out[-1] += cur
        else:
            out.append(cur)
    return out or [word]


# ---- chart -----------------------------------------------------------------------

def beat_ms(song: Song) -> float:
    return 60000.0 / (song.bpm * 4)


def chart_text(song: Song, audio_name: str, title_suffix: str = "") -> str:
    gap = song.intro_bars * 16 * beat_ms(song)
    head = [f"#TITLE:{song.title}{title_suffix}", f"#ARTIST:{song.artist}",
            "#LANGUAGE:Russian", "#GENRE:Pop", "#YEAR:2026",
            "#CREATOR:Singer (tools/make_demo_songs.py)",
            f"#MP3:{audio_name}", "#COVER:cover.png",
            f"#BPM:{song.bpm:g}", f"#GAP:{gap:g}"]
    body = []
    for li, line in enumerate(song.lines):
        beat = li * 32
        if li:
            body.append(f"- {beat - 2}")
        for syl, dur, midi, golden in line:
            kind = "*" if golden else ":"
            body.append(f"{kind} {beat} {dur - 1 if dur > 2 else dur} {midi - 60} {syl}")
            beat += dur
    return "\n".join(head + body + ["E", ""])


def lyrics_text(song: Song) -> str:
    return "\n".join("".join(s for s, *_ in line).strip() for line in song.lines) + "\n"


# ---- audio -----------------------------------------------------------------------

NOTE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def chord_notes(name: str) -> list[int]:
    root = NOTE[name[0]]
    minor = name.endswith("m")
    third = 3 if minor else 4
    return [48 + root, 48 + root + third + 12, 48 + root + 7 + 12, 48 + root + 12]


def hz(midi: float) -> float:
    return 440.0 * 2.0 ** ((midi - 69.0) / 12.0)


def _env(n: int, a: float, r: float) -> np.ndarray:
    t = np.arange(n) / SR
    e = np.minimum(1.0, t / max(a, 1e-4))
    tail = int(min(n, r * SR))
    if tail:
        e[-tail:] *= np.linspace(1.0, 0.0, tail)
    return e


def _lowpass(x: np.ndarray, cutoff: float) -> np.ndarray:
    a = np.exp(-2.0 * np.pi * cutoff / SR)
    y = np.empty_like(x)
    acc = 0.0
    for i, v in enumerate(x):           # short buffers only (one note)
        acc = (1 - a) * v + a * acc
        y[i] = acc
    return y


def _saw(f: float, n: int, harmonics: int = 12) -> np.ndarray:
    t = np.arange(n) / SR
    out = np.zeros(n)
    for k in range(1, harmonics + 1):
        if f * k > SR / 2.2:
            break
        out += np.sin(2 * np.pi * f * k * t) / k
    return out


def render(song: Song, with_voice: bool, seed: int = 7, backing: bool = True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    bms = beat_ms(song) / 1000.0
    bar = 16 * bms
    n_bars = song.intro_bars + 2 * len(song.lines) + song.outro_bars
    total = int((n_bars * bar + 1.5) * SR)
    mix = np.zeros((total, 2))

    def add(sig, t0, pan=0.0, gain=1.0):
        i = int(t0 * SR)
        j = min(total, i + len(sig))
        if j <= i:
            return
        s = sig[: j - i] * gain
        mix[i:j, 0] += s * (1 - pan) / 2 * 2 ** 0.5
        mix[i:j, 1] += s * (1 + pan) / 2 * 2 ** 0.5

    intro = (["C"] * (song.intro_bars - 1) + ["G"])[: song.intro_bars]
    bar_chords = intro + [c for pair in song.chords for c in pair]
    bar_chords += ["C"] * (n_bars - len(bar_chords))

    kick = np.sin(2 * np.pi * np.cumsum(np.linspace(140, 45, int(0.18 * SR))) / SR) \
        * _env(int(0.18 * SR), 0.002, 0.15)
    snare_n = int(0.16 * SR)
    hat_n = int(0.05 * SR)

    for b, name in enumerate(bar_chords if backing else []):
        t_bar = b * bar
        notes = chord_notes(name)
        # pad: soft filtered saw chord, whole bar
        n = int(bar * SR)
        pad = sum(_saw(hz(m), n, 6) for m in notes[1:]) / 3.0
        pad = pad * _env(n, 0.25, 0.3)
        add(pad, t_bar, pan=0.0, gain=0.10)
        # bass: root on eighths
        for k in range(8):
            m = notes[0] - 12 + (12 if k % 4 == 3 else 0)
            nb = int(2 * bms * SR * 0.9)
            s = _saw(hz(m), nb, 5) * _env(nb, 0.005, 0.08)
            add(s, t_bar + k * 2 * bms, pan=0.0, gain=0.16)
        if b >= n_bars - song.outro_bars + 1:
            continue
        # drums
        for q in range(4):
            tq = t_bar + q * 4 * bms
            if q in (0, 2):
                add(kick, tq, gain=0.55)
            else:
                sn = rng.standard_normal(snare_n) * _env(snare_n, 0.001, 0.14)
                sn += 0.4 * np.sin(2 * np.pi * 190 * np.arange(snare_n) / SR) * _env(snare_n, 0.001, 0.1)
                add(sn, tq, pan=0.1, gain=0.16)
            for h in range(2):
                hh = rng.standard_normal(hat_n)
                hh = (hh - _lowpass(hh, 6000)) * _env(hat_n, 0.001, 0.045)
                add(hh, tq + h * 2 * bms, pan=-0.3, gain=0.12)

    if with_voice:
        t0 = song.intro_bars * bar
        for li, line in enumerate(song.lines):
            beat = li * 32
            for syl, dur, midi, _g in line:
                start = t0 + beat * bms
                length = (dur - 1 if dur > 2 else dur) * bms
                n = int(length * SR)
                t = np.arange(n) / SR
                vib = 0.25 * np.sin(2 * np.pi * 5.5 * t) * np.minimum(1.0, t / 0.35)
                phase = 2 * np.pi * np.cumsum(hz(midi) * 2 ** (vib / 12.0)) / SR
                voice = sum(np.sin(k * phase) * (0.9 ** k) / k for k in range(1, 9))
                voice *= _env(n, 0.03, 0.06)
                add(voice, start, pan=0.0, gain=0.30)
                beat += dur

    peak = np.max(np.abs(mix)) or 1.0
    return (mix / peak * 0.85).astype(np.float32)


# ---- cover -----------------------------------------------------------------------

def draw_cover(song: Song, path: Path, size: int = 512) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QLinearGradient, QPainter, QPen

    _app = QGuiApplication.instance() or QGuiApplication([])
    img = QImage(size, size, QImage.Format.Format_ARGB32)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    g = QLinearGradient(0, 0, size, size)
    g.setColorAt(0.0, QColor.fromHsv(song.hue, 200, 90))
    g.setColorAt(1.0, QColor.fromHsv((song.hue + 40) % 360, 230, 30))
    p.fillRect(0, 0, size, size, g)
    # a few neon "notes" like the piano roll
    rng = np.random.default_rng(song.hue)
    for i in range(7):
        y = size * (0.25 + 0.5 * rng.random())
        x = size * (0.08 + 0.12 * i)
        w = size * (0.08 + 0.1 * rng.random())
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor.fromHsv((song.hue + 170) % 360, 160, 255, 210))
        p.drawRoundedRect(QRectF(x, y, w, size * 0.035), size * 0.018, size * 0.018)
    pen = QPen(QColor(255, 255, 255, 230))
    p.setPen(pen)
    f = QFont("Inter")
    f.setPixelSize(int(size * 0.085))
    f.setWeight(QFont.Weight.Bold)
    p.setFont(f)
    p.drawText(QRectF(size * 0.07, size * 0.70, size * 0.86, size * 0.12),
               int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), song.title)
    f.setPixelSize(int(size * 0.05))
    f.setWeight(QFont.Weight.Normal)
    p.setFont(f)
    p.setPen(QColor(255, 255, 255, 170))
    p.drawText(QPointF(size * 0.07, size * 0.88), song.artist)
    p.end()
    img.save(str(path))


# ---- writing ---------------------------------------------------------------------

def write_ogg(path: Path, audio: np.ndarray, block: int = 4096) -> None:
    """OGG Vorbis in small blocks: libsndfile 1.2 crashes (segfault) when a
    long Vorbis buffer is written in one call."""
    import soundfile as sf

    with sf.SoundFile(path, "w", SR, audio.shape[1], format="OGG", subtype="VORBIS") as f:
        for i in range(0, len(audio), block):
            f.write(audio[i:i + block])


def write_song(song: Song, root: Path, lyrics_root: Path | None = None,
               with_plus: bool = True) -> Path:
    folder = root / song.folder
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    minus = f"{song.folder} [minus].ogg"
    write_ogg(folder / minus, render(song, with_voice=False))
    (folder / f"{song.folder}.txt").write_text(chart_text(song, minus), encoding="utf-8")
    if with_plus:
        plus = f"{song.folder} [vocal].ogg"
        write_ogg(folder / plus, render(song, with_voice=True))
        (folder / f"{song.folder} (плюс).txt").write_text(
            chart_text(song, plus, " (плюс)"), encoding="utf-8")
    draw_cover(song, folder / "cover.png")
    lyr_dir = lyrics_root if lyrics_root is not None else root / "lyrics"
    lyr_dir.mkdir(parents=True, exist_ok=True)
    (lyr_dir / f"{song.folder}.txt").write_text(lyrics_text(song), encoding="utf-8")
    return folder


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Сгенерировать демо-песни Singer")
    ap.add_argument("--out", type=Path, default=DEMO_DIR,
                    help="куда положить встроенную демо-песню (по умолчанию singer/assets/demo)")
    ap.add_argument("--gallery", type=Path, default=None,
                    help="ещё и библиотека из нескольких песен для скриншотов")
    args = ap.parse_args(argv)
    folder = write_song(FIRST_SONG, args.out)
    print(f"demo: {folder}")
    if args.gallery is not None:
        write_song(FIRST_SONG, args.gallery)
        for i, (artist, title, bpm, hue) in enumerate(GALLERY):
            song = gallery_song(artist, title, bpm, hue, seed=11 + i)
            print(f"gallery: {write_song(song, args.gallery, with_plus=i % 2 == 0)}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(REPO))
    raise SystemExit(main())
