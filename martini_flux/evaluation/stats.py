"""Correlation helpers and PROMPT-level bootstrap (images of one prompt are correlated)."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats


def pearson(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(stats.pearsonr(a, b)[0])


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3:
        return float("nan")
    return float(stats.spearmanr(a, b)[0])


def prompt_bootstrap(df: pd.DataFrame, stat: Callable[[pd.DataFrame], float],
                     prompt_col: str = "prompt_id", reps: int = 2000, seed: int = 0,
                     alpha: float = 0.05) -> dict:
    """Resample PROMPTS with replacement (all images of a drawn prompt come along)."""
    groups = {p: g for p, g in df.groupby(prompt_col)}
    keys = np.array(list(groups))
    point = stat(df)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        draw = rng.choice(keys, size=len(keys), replace=True)
        boot = pd.concat([groups[k] for k in draw], ignore_index=True)
        v = stat(boot)
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return {"point": point, "lo": float("nan"), "hi": float("nan"), "n_prompts": len(keys)}
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return {"point": float(point), "lo": float(lo), "hi": float(hi), "se": float(np.std(vals)),
            "n_prompts": int(len(keys))}


def per_prompt_mean_bootstrap(values: pd.Series, prompt_ids: pd.Series, reps: int = 2000,
                              seed: int = 0) -> dict:
    df = pd.DataFrame({"v": values.values, "prompt_id": prompt_ids.values})
    return prompt_bootstrap(df, lambda d: d.groupby("prompt_id")["v"].mean().mean(), reps=reps, seed=seed)


def paired_prompt_bootstrap(a: pd.Series, b: pd.Series, reps: int = 2000, seed: int = 0) -> dict:
    """a, b: per-prompt means indexed by prompt_id (matched prompts / seeds). CI of mean(a-b)."""
    common = a.index.intersection(b.index)
    d = (a.loc[common] - b.loc[common]).to_numpy()
    rng = np.random.default_rng(seed)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(reps)]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "n_prompts": int(len(d)),
            "p_le_0": float(np.mean(np.asarray(boots) <= 0))}
