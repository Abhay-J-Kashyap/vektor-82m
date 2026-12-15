"""YAML config loading with `extends` inheritance and `--set` overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path) -> dict:
    """Load a YAML config. A top-level `extends: other.yaml` (relative to this file) is merged first."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    parent = cfg.pop("extends", None)
    if parent is not None:
        cfg = _deep_merge(load_config(path.parent / parent), cfg)
    return cfg


def apply_overrides(cfg: dict, sets: list[str]) -> dict:
    """Apply `dotted.key=value` overrides; values are parsed as YAML."""
    out = copy.deepcopy(cfg)
    for item in sets:
        if "=" not in item:
            raise ValueError(f"override must look like key=value, got {item!r}")
        dotted, raw = item.split("=", 1)
        keys = dotted.strip().split(".")
        node: dict[str, Any] = out
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = yaml.safe_load(raw)
    return out
