"""Load an experiment's settings from a YAML file, with optional command-line overrides."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]  # the deepworld/ project folder


class Config(dict):
    """A dict whose keys can also be read as attributes, e.g. cfg.train.lr."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(key) from e

    def __setattr__(self, key, value):
        self[key] = value


def _wrap(value):
    if isinstance(value, dict):
        return Config({k: _wrap(v) for k, v in value.items()})
    return value


def to_dict(value):
    """Convert a Config back to plain dicts (for saving)."""
    if isinstance(value, dict):
        return {k: to_dict(v) for k, v in value.items()}
    return value


def load_config(path, overrides=()):
    """Read a YAML file. Each override looks like 'train.lr=0.0005' (dots go into sub-sections)."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"Override must look like key=value, got: {item}")
        node = raw
        *parents, last = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[last] = yaml.safe_load(value)
    return _wrap(raw)


def resolve_path(path):
    """Paths in configs are relative to the deepworld/ folder unless absolute."""
    p = Path(path)
    return p if p.is_absolute() else (ROOT / p).resolve()
