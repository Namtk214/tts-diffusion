"""Small I/O, hashing, seeding and run-manifest helpers."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .config import REPO_ROOT


# ----------------------------------------------------------------------------- io
def read_jsonl(path: str | Path) -> list[dict]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=_json_default) + "\n")


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    if path.suffix == ".jsonl":
        return pd.DataFrame(read_jsonl(path))
    raise ValueError(f"Unsupported table format: {path}")


def write_table(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    elif path.suffix == ".csv":
        df.to_csv(path, index=False)
    elif path.suffix == ".jsonl":
        write_jsonl(path, df.to_dict(orient="records"))
    else:
        raise ValueError(f"Unsupported table format: {path}")


def append_table(df: pd.DataFrame, path: str | Path, key: list[str] | None = None) -> pd.DataFrame:
    """Append rows (dedup on `key`, newest wins) and rewrite."""
    path = Path(path)
    if path.exists():
        old = read_table(path)
        df = pd.concat([old, df], ignore_index=True)
        if key:
            df = df.drop_duplicates(subset=key, keep="last")
    write_table(df, path)
    return df


# ----------------------------------------------------------------------------- hashing
def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def stable_int_hash(*parts: Any, mod: int = 2**31 - 1) -> int:
    return int(sha256_text("|".join(map(str, parts)))[:15], 16) % mod


# ----------------------------------------------------------------------------- seeding
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass


# ----------------------------------------------------------------------------- manifest
def git_commit(path: str | Path = REPO_ROOT) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def git_dirty(path: str | Path = REPO_ROOT) -> bool | None:
    try:
        out = subprocess.run(["git", "-C", str(path), "status", "--porcelain"],
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            return bool(out.stdout.strip())
    except Exception:
        pass
    return None


def run_manifest(cfg: dict, extra: dict | None = None) -> dict:
    m = {
        "time_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "argv": sys.argv,
        "python": sys.version,
        "platform": platform.platform(),
        "code_commit": git_commit(),
        "code_dirty": git_dirty(),
        "hostname": platform.node(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    try:
        import torch
        m["torch"] = torch.__version__
        m["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            m["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:  # pragma: no cover
        pass
    fmrg_root = cfg.get("generator", {}).get("fmrg_root") if isinstance(cfg, dict) else None
    if fmrg_root:
        root = Path(fmrg_root)
        if not root.is_absolute():
            root = REPO_ROOT / root
        m["fmrg_commit"] = git_commit(root)
    if extra:
        m.update(extra)
    return m


def save_run_record(run_dir: str | Path, cfg: dict, extra: dict | None = None) -> Path:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    import yaml
    with open(run_dir / "config_resolved.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(json.loads(json.dumps(cfg, default=_json_default)), f, sort_keys=False,
                       allow_unicode=True)
    write_json(run_dir / "manifest.json", run_manifest(cfg, extra))
    return run_dir


def timestamp() -> str:
    return _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
