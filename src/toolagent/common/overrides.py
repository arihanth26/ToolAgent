"""``--set key.sub=value`` overrides for config-driven entry points (values parsed as YAML)."""

from __future__ import annotations

from typing import Any

import yaml


def apply_overrides(cfg: dict[str, Any], sets: list[str]) -> dict[str, Any]:
    for s in sets:
        if "=" not in s:
            raise ValueError(f"override must be key=value, got {s!r}")
        key, val = s.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return cfg
