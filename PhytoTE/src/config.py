"""Minimal YAML config loader with dotted-key override support."""
from __future__ import annotations

from typing import Any, Dict
import yaml


class DotDict(dict):
    """dict with attribute access, recursively wrapped."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:  # pragma: no cover
            raise AttributeError(key) from exc

    def __setattr__(self, key, value):
        self[key] = value


def _wrap(obj: Any) -> Any:
    if isinstance(obj, dict):
        return DotDict({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj


def load_config(path: str) -> DotDict:
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return _wrap(raw)


def set_by_dotted(cfg: DotDict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node: Dict[str, Any] = cfg
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value


def to_plain(obj: Any) -> Any:
    """Convert DotDict back to plain dict/list for JSON serialisation."""
    if isinstance(obj, dict):
        return {k: to_plain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_plain(v) for v in obj]
    return obj
