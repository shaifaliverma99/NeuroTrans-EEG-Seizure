"""Tiny YAML config loader with dotted command-line overrides."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml


class AttrDict(dict):
    """dict with attribute access (recursively)."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return v

    def __setattr__(self, k, v):
        self[k] = v


def _wrap(d):
    if isinstance(d, dict):
        return AttrDict({k: _wrap(v) for k, v in d.items()})
    return d


def _merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = v
    return a


def _read(path):
    path = Path(path)
    with open(path, "r") as f:
        raw = yaml.safe_load(f) or {}
    base = raw.pop("_base_", None)
    if base:                                   # config inheritance: _base_: default.yaml
        raw = _merge(_read(path.parent / base), raw)
    return raw


def load_config(path: str | Path, overrides: list[str] | None = None) -> AttrDict:
    raw = _read(path)
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"override must look like a.b=value, got: {ov}")
        key, val = ov.split("=", 1)
        parts = key.strip().split(".")
        node = raw
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return _wrap(copy.deepcopy(raw))


def to_plain(cfg):
    if isinstance(cfg, dict):
        return {k: to_plain(v) for k, v in cfg.items()}
    return cfg
