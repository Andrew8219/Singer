"""Module-level helpers of the main window: config readers, clocks, smoothing.

Split out of main_window.py (2026-09-27) so the window's parts
(singer/ui/window/*) share them without importing the window itself.
"""

from __future__ import annotations

import logging
from pathlib import Path


from singer.config.store import ConfigStore
from singer.ui.results import TILE_DEFS

from singer.paths import app_root, config_path

logger = logging.getLogger("singer.ui.main_window")

REFRESH_HZ = 60


#: EMA time constant for the live number, in seconds.
#: (TILE_DEFS lives in singer.ui.results, shared by live tiles and the
#: results screen; imported at the top so existing references keep working.)
LIVE_SCORE_TAU_S = 0.5


def _ema_value(
    old: float | None, new: float | None, alpha: float
) -> float | None:
    """One exponential-smoothing step that survives missing values."""
    if new is None:
        return old
    if old is None:
        return new
    return old + alpha * (new - old)


def _live_cursor_ms(
    player_pos_ms: float,
    player_playing: bool,
    live_active: bool,
    live_now_ms: float | None,
) -> float:
    """Song time the cursor (and the roll window) follows.

    With a backing track playing, that is the player position.  Singing
    a cappella the player never advances, so the cursor follows the take
    clock instead — otherwise the window freezes near zero while the
    frames sail past it (``in_window=0`` with a healthy ``arrived``).
    """
    if live_active and not player_playing and live_now_ms is not None:
        return live_now_ms
    return player_pos_ms


def _smooth_live_numbers(
    shown: dict[str, float | None], perf_score, alpha: float
) -> dict[str, float | None]:
    """Fold a fresh live score into the displayed numbers (Qt-free).

    ``perf_score`` is a ``PerformanceScore``; only its ``score`` and
    ``dimension_means`` fields are read.
    """
    out = dict(shown)
    out["total"] = _ema_value(shown.get("total"), perf_score.score, alpha)
    dims = perf_score.dimension_means or {}
    for key, _caption in TILE_DEFS:
        out[key] = _ema_value(shown.get(key), dims.get(key), alpha)
    return out


def _project_root() -> Path:
    return app_root()


def _load_config_store() -> ConfigStore:
    from singer.paths import devices_path

    return ConfigStore(_project_root() / "config" / "default.yaml", devices_path())


def _mmss(ms: float) -> str:
    seconds = int(ms // 1000)
    return f"{seconds // 60}:{seconds % 60:02d}"


def _take_db_path() -> Path | None:
    """Where takes are stored (config storage.db_path), for best scores."""
    try:
        raw = _load_config_store().get("storage.db_path")
    except Exception:
        raw = None
    return Path(str(raw or "~/.singer/performances.db")).expanduser()


def _load_audio_params() -> tuple[int, int, str | float]:
    """(sample_rate, blocksize, output_latency) from config."""
    try:
        import yaml
        path = config_path()
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        audio = data.get("audio") or {}
        sr = int(audio.get("sample_rate", 48000))
        bs = int(audio.get("blocksize", 256))
        lat = audio.get("output_latency", "low")
        return sr, bs, lat
    except Exception:
        return 48000, 256, "low"


def _load_output_latency() -> str | float:
    return _load_audio_params()[2]


def _load_display_offset() -> float:
    """Read ui.display_offset_ms from config, tolerating its absence."""
    try:
        import yaml
        path = config_path()
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return float((data.get("ui") or {}).get("display_offset_ms", 0.0))
    except Exception:
        return 0.0


def _load_display_fold() -> tuple[bool, float]:
    """ui.display_octave_fold / ui.display_fold_hysteresis_semitones (21B).

    Tolerates their absence like the other ui.* loaders; the defaults
    match config/default.yaml.
    """
    try:
        import yaml
        path = config_path()
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        ui = data.get("ui") or {}
        return (
            bool(ui.get("display_octave_fold", True)),
            float(ui.get("display_fold_hysteresis_semitones", 2.5)),
        )
    except Exception:
        return True, 1.0


def _load_live_gap_hops() -> int:
    """Read ui.live_gap_hops from config, tolerating its absence.

    Frames, not ms: the piano roll multiplies by the backend hop,
    so the pause rule survives a backend change (yin 10 ms vs
    swiftf0_onnx 16 ms).
    """
    try:
        import yaml
        path = config_path()
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return int((data.get("ui") or {}).get("live_gap_hops", 3))
    except Exception:
        return 3

