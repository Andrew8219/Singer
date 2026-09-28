"""Difficulty levels (2026-09-27, user): Любитель / Хорошо пою / Профессионал.

The base config (config/default.yaml, everything outside ``levels:``) is
the Professional level — the original strict rules, untouched.  A level
lays its own values over it, section by section (``alignment``,
``window``, ``scoring``; ``critique`` only words the results page).  The
engine scores with the effective config and stores the level with the
take; records are kept per level.

Qt-free; the one place that knows how a level becomes a config.
"""

from __future__ import annotations

import copy
from typing import Any

PRO = "pro"
GOOD = "good"
AMATEUR = "amateur"
#: Built-in order and titles; the config may retitle, never reorder the ids.
LEVELS: tuple[str, ...] = (AMATEUR, GOOD, PRO)
_TITLES = {AMATEUR: "Любитель", GOOD: "Хорошо пою", PRO: "Профессионал"}
#: Sections a level may override (anything else in a level entry is ignored
#: by scoring: title, critique).
SCORING_SECTIONS: tuple[str, ...] = ("alignment", "window", "scoring")


def normalize(level: str | None, cfg: dict[str, Any] | None = None) -> str:
    """A known level id: the given one, else the config default, else amateur."""
    if level in LEVELS:
        return str(level)
    default = ((cfg or {}).get("levels") or {}).get("default")
    return default if default in LEVELS else AMATEUR


def title(level: str | None, cfg: dict[str, Any] | None = None) -> str:
    lv = normalize(level, cfg)
    entry = ((cfg or {}).get("levels") or {}).get(lv) or {}
    return str(entry.get("title") or _TITLES[lv])


def apply(cfg: dict[str, Any], level: str | None) -> dict[str, Any]:
    """Effective config for ``level``: a deep copy of ``cfg`` with the
    level's sections laid over it key by key.  ``pro`` (or a level with no
    overrides) returns an equal copy, so its provenance hash is unchanged.
    ``None`` means Professional — offline tools and tests keep the old
    rules unless they ask for a level."""
    out = copy.deepcopy(cfg)
    if level is None:
        return out
    entry = (cfg.get("levels") or {}).get(normalize(level, cfg)) or {}
    for section in SCORING_SECTIONS:
        over = entry.get(section)
        if isinstance(over, dict):
            base = out.get(section)
            merged = dict(base) if isinstance(base, dict) else {}
            merged.update(copy.deepcopy(over))
            out[section] = merged
    return out


def critique_params(cfg: dict[str, Any], level: str | None) -> dict[str, float]:
    """Wording thresholds of the results page for ``level`` (None: pro,
    like :func:`apply`)."""
    lv = PRO if level is None else normalize(level, cfg)
    entry = (cfg.get("levels") or {}).get(lv) or {}
    crit = entry.get("critique") or {}
    return {k: float(v) for k, v in crit.items() if isinstance(v, (int, float))}


def display_bands(cfg: dict[str, Any], level: str | None) -> tuple[float, float, float]:
    """(green, yellow, ball-hit) cents for the piano roll of ``level``
    (display only).  Missing values: the original 20 / 50 / 20."""
    lv = PRO if level is None else normalize(level, cfg)
    d = (((cfg.get("levels") or {}).get(lv) or {}).get("display") or {})
    return (float(d.get("green_cents", 20.0)), float(d.get("yellow_cents", 50.0)),
            float(d.get("ball_cents", 20.0)))
