"""Where the music comes out — headphones or speakers — and what that means.

Measured on the user's own voice (tasks.md, 2026-09-24, part 6): with the
backing track playing from the speakers the microphone hears mostly the
music (flat -40 dBFS, the pitch tracker locked onto a C6 line of the
arrangement), and octave errors were 87-91 % for BOTH trackers.  In a quiet
room they were 2.8 %.  No pitch algorithm separates the singer from that
signal, so the app asks how the user listens and says what to expect:

* headphones — nothing leaks, plus and minus score the same;
* speakers + a track WITH the original vocal ("плюс") — the mic hears the
  original singer singing the right notes; the score can be inflated with
  somebody else's singing.  Strong warning, offer the minus;
* speakers + minus — the instruments still leak; ball and score are less
  reliable.  Mild warning.

Qt-free (tested without a window).  Settings live in ~/.singer/settings.json
next to the take database, not in the repo config.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

HEADPHONES = "headphones"
SPEAKERS = "speakers"
MODES = (HEADPHONES, SPEAKERS)

MINUS, PLUS, UNKNOWN = "minus", "plus", "unknown"

DEFAULT_SETTINGS_PATH = Path.home() / ".singer" / "settings.json"

# Order matters: "текст минус" (the bundled pack's instrumental) is a minus
# even though "текст" alone marks the pack's with-vocal version.
_MINUS_MARKERS = ("минус", "minus", "karaoke", "instrumental", "no_vocals")
_PLUS_MARKERS = ("плюс", "с вокалом", "vocal", "текст")
_PLUS_SUFFIX = re.compile(r"\s*\(плюс\)\s*$", re.IGNORECASE)


def classify_track(name: str | None) -> str:
    """'minus' / 'plus' / 'unknown' from an audio or chart file name."""
    if not name:
        return UNKNOWN
    low = name.lower()
    if any(m in low for m in _MINUS_MARKERS):
        return MINUS
    if any(m in low for m in _PLUS_MARKERS):
        return PLUS
    return UNKNOWN


def minus_sibling(chart_path: Path | None) -> Path | None:
    """For 'X (плюс).txt' the 'X.txt' next to it (tools/make_chart.py pairs)."""
    if chart_path is None:
        return None
    stem = chart_path.stem
    if not _PLUS_SUFFIX.search(stem):
        return None
    cand = chart_path.with_name(_PLUS_SUFFIX.sub("", stem) + chart_path.suffix)
    return cand if cand.exists() else None


def speakers_warning(mode: str | None, track_kind: str) -> str | None:
    """Text for the pre-take dialog, or None when nothing needs saying."""
    if mode != SPEAKERS:
        return None
    if track_kind == PLUS:
        return (
            "Через колонки играет версия С ГОЛОСОМ исполнителя.\n\n"
            "Микрофон слышит этот голос, а он поёт правильные ноты — программа "
            "может засчитать его пение как ваше. Оценка получится завышенной "
            "и недостоверной, шар будет показывать не вас.\n\n"
            "Для честной оценки: наденьте наушники или выберите минус."
        )
    if track_kind == MINUS:
        return (
            "Минус через колонки: музыка тоже попадает в микрофон.\n\n"
            "Singer вычитает музыку из сигнала микрофона (эхоподавление), "
            "но полностью убрать её нельзя — шар и оценка будут чуть менее "
            "точными. Точнее всего — в наушниках; если колонки, то тише, "
            "а микрофон ближе ко рту."
        )
    return (
        "Не удалось понять по имени файла, есть ли в этой версии голос "
        "исполнителя.\n\nЧерез колонки музыка (и голос, если он есть) попадает "
        "в микрофон: оценка может быть неточной или завышенной. Для честной "
        "оценки — наушники или минус."
    )


def result_note(mode: str | None, track_kind: str) -> str | None:
    """One line for the result dialog when the take was sung on speakers."""
    if mode != SPEAKERS:
        return None
    if track_kind == PLUS:
        return "Вывод: колонки, версия с голосом — оценка недостоверна."
    return "Вывод: колонки — оценка приблизительная."


def load_settings(path: Path = DEFAULT_SETTINGS_PATH) -> dict:
    """Saved UI settings; {} if missing or unreadable (never raises)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_settings(settings: dict, path: Path = DEFAULT_SETTINGS_PATH) -> None:
    """Write settings atomically enough for a single-user desktop app."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


def output_mode(settings: dict) -> str | None:
    mode = settings.get("output_mode")
    return mode if mode in MODES else None
