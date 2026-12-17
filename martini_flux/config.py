"""YAML config loading with deep-merge overrides and ${env:VAR,default} expansion."""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any, Iterable

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
_ENV_RE = re.compile(r"\$\{env:([A-Za-z_][A-Za-z0-9_]*)(?:,([^}]*))?\}")


class Config(dict):
    """dict with attribute access (read-only convenience)."""

    def __getattr__(self, item: str) -> Any:
        try:
            value = self[item]
        except KeyError as exc:  # pragma: no cover - error path
            raise AttributeError(item) from exc
        return Config(value) if isinstance(value, dict) and not isinstance(value, Config) else value

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        def repl(m: re.Match) -> str:
            return os.environ.get(m.group(1), m.group(2) if m.group(2) is not None else "")
        out = _ENV_RE.sub(repl, value)
        return os.path.expanduser(out) if out.startswith("~") else out
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _parse_cli_override(item: str) -> dict:
    """'a.b.c=3' -> {'a': {'b': {'c': 3}}} (value parsed as YAML)."""
    key, _, raw = item.partition("=")
    if not _:
        raise ValueError(f"Bad override '{item}', expected key=value")
    node: dict = {}
    cur = node
    parts = key.strip().split(".")
    for p in parts[:-1]:
        cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = yaml.safe_load(raw)
    return node


def load_config(path: str | Path = REPO_ROOT / "configs" / "default.yaml",
                overrides: Iterable[str | Path] = (),
                sets: Iterable[str] = ()) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    for ov in overrides:
        with open(ov, "r", encoding="utf-8") as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    for s in sets:
        cfg = deep_merge(cfg, _parse_cli_override(s))
    cfg = _expand_env(cfg)
    return Config(cfg)


def resolve(cfg: Config, rel: str | Path) -> Path:
    """Resolve a project-relative path against the repo root."""
    p = Path(rel)
    if p.is_absolute():
        return p
    root = Path(cfg.get_path("project.root", "."))
    if not root.is_absolute():
        root = REPO_ROOT / root
    return (root / p).resolve()


def data_path(cfg: Config, *parts: str) -> Path:
    return resolve(cfg, Path(cfg.get_path("project.data_dir", "data"), *parts))


def results_path(cfg: Config, *parts: str) -> Path:
    return resolve(cfg, Path(cfg.get_path("project.results_dir", "results"), *parts))


def ckpt_path(cfg: Config, *parts: str) -> Path:
    return resolve(cfg, Path(cfg.get_path("project.ckpt_dir", "checkpoints"), *parts))


def samples_path(cfg: Config, *parts: str) -> Path:
    return resolve(cfg, Path(cfg.get_path("project.samples_dir", "samples"), *parts))


def run_dir(cfg: Config, step: str) -> Path:
    import datetime as _dt
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return resolve(cfg, Path(cfg.get_path("project.runs_dir", "runs"), f"{step}_{stamp}"))


def add_config_args(parser) -> None:
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "default.yaml"))
    parser.add_argument("--override", action="append", default=[],
                        help="extra YAML merged on top (e.g. configs/pilot.yaml)")
    parser.add_argument("--set", dest="sets", action="append", default=[],
                        help="dotted override, e.g. --set fmrg.primary_mode=euc")


def config_from_args(args) -> Config:
    return load_config(args.config, args.override, args.sets)
