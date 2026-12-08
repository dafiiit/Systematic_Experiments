"""Config normalization, overrides and hashing."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

SEED_KEYS = {"seed", "random_seed", "rng_seed"}
# keys that say *where/how* something runs, not *what* the experiment is; runs that
# differ only in these are repetitions of the same experiment (extend per benchmark
# with `ignore_keys`)
PLACEMENT_KEYS = {"device", "accelerator", "num_workers", "workers", "verbose", "log_every", "log_interval", "eval",
                  "output_dir", "out_dir", "save_dir", "data_dir", "compile", "profile"}


class Config(dict):
    """A dict with attribute access (``cfg.optimizer.lr``)."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(key) from e

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    @classmethod
    def wrap(cls, value: Any) -> Any:
        if isinstance(value, Mapping) and not isinstance(value, Config):
            return cls({k: cls.wrap(v) for k, v in value.items()})
        if isinstance(value, list):
            return [cls.wrap(v) for v in value]
        return value

    def to_dict(self) -> dict:
        return json.loads(json.dumps(self, default=str))


def normalize(config: Any) -> dict:
    """Accept dict, argparse.Namespace, dataclass, OmegaConf, YAML/JSON path or None."""
    if config is None:
        return {}
    if isinstance(config, (str, Path)):
        p = Path(config)
        text = p.read_text(encoding="utf-8")
        if p.suffix in (".yaml", ".yml"):
            import yaml

            return yaml.safe_load(text) or {}
        return json.loads(text)
    if dataclasses.is_dataclass(config) and not isinstance(config, type):
        return dataclasses.asdict(config)
    if hasattr(config, "__dict__") and type(config).__name__ == "Namespace":
        return dict(vars(config))
    try:  # OmegaConf
        from omegaconf import OmegaConf  # type: ignore

        if OmegaConf.is_config(config):
            return OmegaConf.to_container(config, resolve=True)  # type: ignore[return-value]
    except ImportError:
        pass
    if isinstance(config, Mapping):
        return json.loads(json.dumps(dict(config), default=str))
    raise TypeError(f"unsupported config type: {type(config).__name__}")


def set_dotted(d: dict, key: str, value: Any) -> None:
    parts = key.split(".")
    cur = d
    for p in parts[:-1]:
        if not isinstance(cur.get(p), dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value


def apply_overrides(config: dict, overrides: Mapping[str, Any] | None) -> dict:
    out = json.loads(json.dumps(config, default=str))
    for k, v in (overrides or {}).items():
        set_dotted(out, k, v)
    return out


def env_overrides() -> dict:
    raw = os.environ.get("SX_CONFIG_OVERRIDES")
    return json.loads(raw) if raw else {}


def parse_cli_value(v: str) -> Any:
    """``--set lr=1e-3`` → float; ``bs=64`` → int; ``x=[1,2]`` → list; else str."""
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        try:
            return float(v)
        except ValueError:
            return v


def flatten(d: Mapping[str, Any], prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, Mapping) and v:
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def config_hash(config: Mapping[str, Any], drop_seed: bool = True, ignore: set[str] | None = None) -> str:
    flat = flatten(config)
    drop = (SEED_KEYS if drop_seed else set()) | PLACEMENT_KEYS | set(ignore or ())
    flat = {k: v for k, v in flat.items() if k.split(".")[-1] not in drop and k not in drop}
    blob = json.dumps(flat, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def group_key(config: Mapping[str, Any], benchmark: str | None, data_hashes: list[str], ignore: set[str] | None = None) -> str:
    """Runs that only differ in seed/device share a group: they are repetitions
    of the same experiment, which is what L2 aggregates over."""
    blob = json.dumps([config_hash(config, ignore=ignore), benchmark, sorted(h for h in data_hashes if h)], default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]
