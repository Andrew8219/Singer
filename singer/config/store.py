"""Configuration management."""
from pathlib import Path
import yaml
import hashlib
from typing import Any


class ConfigStore:
    """Central configuration store with provenance tracking."""
    
    def __init__(self, default_path: Path, devices_path: Path):
        """Load configuration files."""
        with open(default_path) as f:
            self.default = yaml.safe_load(f)
        
        with open(devices_path) as f:
            self.devices = yaml.safe_load(f)
        
        self.hash = self._compute_hash()
    
    def _compute_hash(self) -> str:
        """Hash all config values for provenance."""
        content = yaml.dump(self.default, sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()[:16]
    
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
