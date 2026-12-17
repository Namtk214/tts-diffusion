"""Score cache (surrogate scores of unguided images) and oracle label store.

Layout
------
data/score_cache.parquet           one row per generated unguided image
    image_id, prompt_id, split, kind(pool|reference), seed, image_path, latent_path,
    generator_id, flowmap_id, fmrg_commit, sampler_hash, surrogate_hash, r_hps, r_ir, r_clip, r_pick
data/oracle/labels_<role>.parquet  oracle scores, physically separated by role
    roles: fit (train prompts), val (val prompts), eval (test prompts, E1 only),
           reference (E4 reference pools), guided (oracle scoring of guided samples, E3)

The trainer may ONLY read roles {fit, val}; `load_training_labels` enforces this
and checks every prompt belongs to the matching split.  Test oracle labels never
enter a file the trainer reads.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from .. import SCORE_COLUMNS
from ..utils import append_table, read_table, write_table

ORACLE_ROLES = ("fit", "val", "eval", "reference", "guided")
TRAINING_ROLES = ("fit", "val")
ROLE_SPLIT = {"fit": "train", "val": "val", "eval": "test"}


def image_id_for(prompt_id: str, seed: int, kind: str = "pool") -> str:
    tag = "" if kind == "pool" else f"{kind}_"
    return f"{prompt_id}__{tag}s{int(seed):06d}"


def score_cache_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / "score_cache.parquet"


def oracle_label_path(data_dir: str | Path, role: str) -> Path:
    if role not in ORACLE_ROLES:
        raise ValueError(f"unknown oracle role {role}")
    return Path(data_dir) / "oracle" / f"labels_{role}.parquet"


def load_score_cache(data_dir: str | Path, kinds: Iterable[str] = ("pool",)) -> pd.DataFrame:
    df = read_table(score_cache_path(data_dir))
    kinds = set(kinds)
    df = df[df["kind"].isin(kinds)].reset_index(drop=True)
    missing = [c for c in SCORE_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"score cache missing columns {missing}")
    return df


def upsert_score_cache(data_dir: str | Path, rows: pd.DataFrame) -> pd.DataFrame:
    return append_table(rows, score_cache_path(data_dir), key=["image_id"])


def write_oracle_labels(data_dir: str | Path, role: str, rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.copy()
    rows["role"] = role
    need = {"image_id", "prompt_id", "oracle_score", "oracle_hash"}
    if not need <= set(rows.columns):
        raise KeyError(f"oracle rows need {need}")
    return append_table(rows, oracle_label_path(data_dir, role), key=["image_id"])


def load_oracle_labels(data_dir: str | Path, role: str) -> pd.DataFrame:
    path = oracle_label_path(data_dir, role)
    if not path.exists():
        return pd.DataFrame(columns=["image_id", "prompt_id", "oracle_score", "oracle_hash", "role"])
    return read_table(path)


def _check_single_oracle(df: pd.DataFrame) -> None:
    hashes = df["oracle_hash"].dropna().unique()
    if len(hashes) > 1:
        raise RuntimeError(f"mixed oracle configurations in labels: {hashes}. "
                           f"Oracle prompt / extraction must stay fixed.")


def load_training_labels(data_dir: str | Path, prompt_split: dict[str, str]) -> pd.DataFrame:
    """Oracle labels the mixer trainer is allowed to see (roles fit + val)."""
    parts = []
    for role in TRAINING_ROLES:
        df = load_oracle_labels(data_dir, role)
        if len(df):
            bad = df[df["prompt_id"].map(prompt_split) != ROLE_SPLIT[role]]
            if len(bad):
                raise RuntimeError(f"{len(bad)} '{role}' labels belong to prompts outside split "
                                   f"'{ROLE_SPLIT[role]}' -> refusing (leakage guard)")
        parts.append(df)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(out):
        _check_single_oracle(out)
    return out


def load_eval_labels(data_dir: str | Path, prompt_split: dict[str, str]) -> pd.DataFrame:
    """Held-out oracle labels on TEST prompts; for evaluation code only."""
    df = load_oracle_labels(data_dir, "eval")
    if len(df):
        bad = df[df["prompt_id"].map(prompt_split) != "test"]
        if len(bad):
            raise RuntimeError("eval labels must come from test prompts only")
        _check_single_oracle(df)
    return df


def join_scores_labels(cache: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    cols = ["image_id", "oracle_score", "role"]
    return cache.merge(labels[cols], on="image_id", how="inner")


def save_cache_snapshot(df: pd.DataFrame, path: str | Path) -> None:
    write_table(df, path)
