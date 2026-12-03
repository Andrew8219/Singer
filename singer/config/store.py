"""Configuration management."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml


def _repo_root() -> Path:
    """The project folder (or the packaged app's folder): singer.paths."""
    from singer.paths import app_root

    return app_root()


class ConfigStore:
    """Central configuration store with provenance tracking.

    Default settings travel with the app. A new user profile starts with
    no device calibration until the calibration wizard saves it.
    """

    def __init__(
        self,
        default_path: Path | str | None = None,
        devices_path: Path | str | None = None,
    ) -> None:
        root = _repo_root()
        self.default_path = Path(default_path) if default_path is not None \
            else root / "config" / "default.yaml"
        if devices_path is None:
            from singer.paths import devices_path as _devices_path
            devices_path = _devices_path()
        self.devices_path = Path(devices_path)

        # encoding is explicit: default.yaml carries Russian comments and
        # Windows would otherwise decode it as cp1251.
        with self.default_path.open("r", encoding="utf-8") as f:
            self.default = yaml.safe_load(f) or {}

        try:
            with self.devices_path.open("r", encoding="utf-8") as f:
                self.devices = yaml.safe_load(f) or {}
        except FileNotFoundError:
            self.devices = {}

        self.hash = self._compute_hash()

    @staticmethod
    def hash_of(mapping: dict[str, Any]) -> str:
        """Provenance hash of a config mapping.

        Single implementation on purpose: a benchmark report and the store
        must produce the same hash for the same values, otherwise the hash
        proves nothing.
        """
        content = yaml.dump(mapping, sort_keys=True, allow_unicode=True)
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]

    def _compute_hash(self) -> str:
        """Hash all config values for provenance."""
        return self.hash_of(self.default)

    def get(self, key: str, default: Any = None) -> Any:
        """Get config value by dot-separated key."""
        keys = key.split('.')
        value = self.default
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default
        return value
