"""Small, safe edits of an UltraStar chart file (2026-09-27).

The song screen's line editor fixes what the automatic chart got wrong:
a word, a note an octave off, a line placed early or late.  Edits touch
only the note lines they change — headers, comments and everything else
in the file stay byte for byte — and the same edit goes to the song's
other variant (minus <-> плюс: identical notes, different audio).  The
first save keeps "<name>.edit.bak", the chart before any manual edit.

Qt-free.  Line and note numbers are the parser's (chart.phrases order).
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path

NOTE_TYPES = (":", "*", "F", "R", "G")


@dataclass
class NoteLine:
    line_no: int        # index into ChartFile.lines
    kind: str
    start_beat: int
    length: int
    pitch: int
    text: str

    def render(self) -> str:
        return f"{self.kind} {self.start_beat} {self.length} {self.pitch} {self.text}"


@dataclass
class BreakLine:
    line_no: int
    beat: int


class ChartFile:
    """A chart file as lines, with its notes grouped into phrases."""

    def __init__(self, path: Path):
        self.path = Path(path)
        raw = self.path.read_bytes()
        self.bom = raw.startswith(b"\xef\xbb\xbf")
        text = raw.decode("utf-8-sig")
        self.newline = "\r\n" if "\r\n" in text else "\n"
        self.lines = text.split(self.newline)
        self.bpm = 0.0
        self.gap = 0.0
        self.phrases: list[list[NoteLine]] = [[]]
        self.breaks: list[BreakLine] = []
        for i, line in enumerate(self.lines):
            if line.startswith("#"):
                key, _, val = line[1:].partition(":")
                key = key.strip().upper()
                if key == "BPM":
                    self.bpm = float(val.strip().replace(",", "."))
                elif key == "GAP":
                    self.gap = float(val.strip().replace(",", "."))
            elif line[:1] in NOTE_TYPES and len(line) > 2 and line[1] == " ":
                parts = line.split(" ", 4)
                if len(parts) >= 4:
                    self.phrases[-1].append(NoteLine(
                        i, parts[0], int(parts[1]), int(parts[2]), int(parts[3]),
                        parts[4] if len(parts) > 4 else ""))
            elif line.startswith("-"):
                nums = re.findall(r"-?\d+", line[1:])
                self.breaks.append(BreakLine(i, int(nums[0]) if nums else 0))
                if self.phrases[-1]:
                    self.phrases.append([])
        if not self.phrases[-1]:
            self.phrases.pop()
        if self.bpm <= 0:
            raise ValueError(f"{self.path.name}: no #BPM")

    @property
    def beat_ms(self) -> float:
        return 60000.0 / (self.bpm * 4.0)

    def note_ms(self, n: NoteLine) -> tuple[float, float]:
        a = self.gap + n.start_beat * self.beat_ms
        return a, a + n.length * self.beat_ms

    # ---- edits (in memory) ------------------------------------------------

    def _put(self, n: NoteLine) -> None:
        self.lines[n.line_no] = n.render()

    def set_text(self, phrase: int, note: int, text: str) -> None:
        n = self.phrases[phrase][note]
        n.text = text
        self._put(n)

    def set_pitch(self, phrase: int, note: int, pitch: int) -> None:
        n = self.phrases[phrase][note]
        n.pitch = int(pitch)
        self._put(n)

    def transpose_line(self, phrase: int, semitones: int) -> None:
        for n in self.phrases[phrase]:
            n.pitch += int(semitones)
            self._put(n)

    def shift_line(self, phrase: int, ms: float) -> int:
        """Move a whole line in time; returns the shift in beats (rounded,
        never across the previous/next line)."""
        notes = self.phrases[phrase]
        beats = int(round(ms / self.beat_ms))
        if beats < 0 and phrase > 0:
            prev_end = max(n.start_beat + n.length for n in self.phrases[phrase - 1])
            beats = max(beats, prev_end - notes[0].start_beat)
        if beats > 0 and phrase + 1 < len(self.phrases):
            next_start = self.phrases[phrase + 1][0].start_beat
            beats = min(beats, next_start - max(n.start_beat + n.length for n in notes))
        beats = max(beats, -notes[0].start_beat)
        for n in notes:
            n.start_beat += beats
            self._put(n)
        # line breaks ("- beat") around it stay between the lines
        first, last = notes[0], notes[-1]
        end = max(n.start_beat + n.length for n in notes)
        for br in self.breaks:
            if br.line_no < first.line_no and (
                    phrase == 0 or br.line_no > self.phrases[phrase - 1][-1].line_no):
                br.beat = min(br.beat, first.start_beat)
            elif br.line_no > last.line_no and (
                    phrase + 1 == len(self.phrases)
                    or br.line_no < self.phrases[phrase + 1][0].line_no):
                nxt = (self.phrases[phrase + 1][0].start_beat
                       if phrase + 1 < len(self.phrases) else br.beat)
                br.beat = min(max(br.beat, end), nxt)
            else:
                continue
            self.lines[br.line_no] = f"- {br.beat}"
        return beats

    def edits_signature(self) -> list[tuple[int, str]]:
        return [(n.line_no, n.render()) for p in self.phrases for n in p]

    def save(self, keep_backup: bool = True) -> None:
        if keep_backup:
            bak = self.path.with_suffix(".edit.bak")
            if not bak.exists():
                shutil.copy2(self.path, bak)
        data = self.newline.join(self.lines).encode("utf-8")
        if self.bom:
            data = b"\xef\xbb\xbf" + data
        self.path.write_bytes(data)


def sibling_variant(path: Path) -> Path | None:
    """The other variant of the same song: "X.txt" <-> "X (плюс).txt"."""
    p = Path(path)
    if p.stem.endswith(" (плюс)"):
        other = p.with_name(p.stem[: -len(" (плюс)")] + p.suffix)
    else:
        other = p.with_name(f"{p.stem} (плюс){p.suffix}")
    return other if other.is_file() else None


def save_with_variant(edited: ChartFile) -> list[Path]:
    """Save ``edited`` and replay its note lines on the other variant when
    that one has the same notes (same count per line).  Returns the paths
    written."""
    written = []
    other_path = sibling_variant(edited.path)
    other = None
    if other_path is not None:
        o = ChartFile(other_path)
        if [len(p) for p in o.phrases] == [len(p) for p in edited.phrases]:
            other = o
    edited.save()
    written.append(edited.path)
    if other is not None:
        for pe, po in zip(edited.phrases, other.phrases):
            for ne, no in zip(pe, po):
                no.kind, no.start_beat, no.length, no.pitch, no.text = (
                    ne.kind, ne.start_beat, ne.length, ne.pitch, ne.text)
                other._put(no)
        for be, bo in zip(edited.breaks, other.breaks):
            bo.beat = be.beat
            other.lines[bo.line_no] = edited.lines[be.line_no]
        other.save()
        written.append(other.path)
    return written
