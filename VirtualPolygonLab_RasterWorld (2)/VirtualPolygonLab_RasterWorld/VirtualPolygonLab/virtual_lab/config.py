"""Load lab settings and presets from config/*.json (nothing is hard-coded in code)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"


class Config:
    """Dot-access view over a nested dict: cfg.lab.workbench.width"""

    def __init__(self, data: dict, path: str = ""):
        self._data = data
        self._path = path

    def __getattr__(self, key: str) -> Any:
        if key.startswith("_"):
            raise AttributeError(key)
        try:
            value = self._data[key]
        except KeyError:
            raise AttributeError(f"missing config key '{self._path}{key}'") from None
        return Config(value, f"{self._path}{key}.") if isinstance(value, dict) else value

    def __getitem__(self, key: str) -> Any:
        return self.__getattr__(key)

    def get(self, key: str, default: Any = None) -> Any:
        v = self._data.get(key, default)
        return Config(v, f"{self._path}{key}.") if isinstance(v, dict) else v

    def raw(self) -> dict:
        return self._data


def load_settings(path: str | Path | None = None) -> Config:
    p = Path(path) if path else CONFIG_DIR / "settings.json"
    return Config(json.loads(p.read_text()))


def load_presets(settings: Config, path: str | Path | None = None) -> list[dict]:
    p = Path(path) if path else CONFIG_DIR / settings.presets_file
    data = json.loads(p.read_text())
    presets = data["presets"] if isinstance(data, dict) else data
    names = [s.get("name") for s in presets]
    if len(set(names)) != len(names):
        raise ValueError("preset names must be unique")
    return presets
