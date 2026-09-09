"""Configuration package.

``ConfigStore`` is re-exported here on purpose: the rest of the code base
imports it as ``from singer.config import ConfigStore``. Without this
re-export that import raises ImportError, and the tempting "fix" is to
hand-roll ``yaml.safe_load(default.yaml)`` at every call site — which
duplicates the config layer, loses the provenance hash, and lets the
copies drift apart from ``config/default.yaml``. Don't. Import it here.
"""

from .store import ConfigStore

__all__ = ["ConfigStore"]
