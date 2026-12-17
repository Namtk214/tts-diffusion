"""E1/E2 reward recovery on held-out images of HELD-OUT prompts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ..data.datasets import PrefData, ValueData
from ..mixers.base import RewardMixer
from ..training.losses import pairwise_accuracy, plackett_luce_nll
from .stats import pearson, prompt_bootstrap, spearman


@torch.no_grad()
def predict_value(mixer: RewardMixer, data: ValueData) -> np.ndarray:
    return mixer(data.R, data.E if mixer.uses_prompt else None).numpy()


def within_prompt_pairwise_acc(df: pd.DataFrame, pred_col: str = "pred", true_col: str = "y") -> float:
    accs, weights = [], []
    for _, g in df.groupby("prompt_id"):
        if len(g) < 2:
            continue
        p, y = g[pred_col].to_numpy(), g[true_col].to_numpy()
        i, j = np.triu_indices(len(g), 1)
        keep = y[i] != y[j]
        if not keep.any():
            continue
        s = np.sign(p[i] - p[j])[keep] * np.sign(y[i] - y[j])[keep]
        accs.append(((s > 0) + 0.5 * (s == 0)).mean())
        weights.append(keep.sum())
    return float(np.average(accs, weights=weights)) if accs else float("nan")


def value_metrics(df: pd.DataFrame, oracle_std: float | None = None) -> dict:
    """df columns: prompt_id, pred (z units), y (oracle z)."""
    err = df["pred"] - df["y"]
    out = {"mse_z": float((err ** 2).mean()), "pcc": pearson(df["pred"], df["y"]),
           "spearman": spearman(df["pred"], df["y"]),
           "pairwise_acc_within_prompt": within_prompt_pairwise_acc(df),
           "pcc_within_prompt_mean": float(np.nanmean([pearson(g["pred"], g["y"])
                                                       for _, g in df.groupby("prompt_id") if len(g) >= 3]))
           if df.groupby("prompt_id").size().max() >= 3 else float("nan"),
           "n_images": int(len(df)), "n_prompts": int(df["prompt_id"].nunique())}
    if oracle_std is not None:
        out["mse_raw"] = out["mse_z"] * oracle_std ** 2
    return out


def value_metrics_with_ci(df: pd.DataFrame, reps: int, seed: int, oracle_std: float | None = None) -> dict:
    out = value_metrics(df, oracle_std)
    for name, fn in {"mse_z": lambda d: float(((d["pred"] - d["y"]) ** 2).mean()),
                     "pcc": lambda d: pearson(d["pred"], d["y"]),
                     "pairwise_acc_within_prompt": within_prompt_pairwise_acc}.items():
        ci = prompt_bootstrap(df, fn, reps=reps, seed=seed)
        out[f"{name}_lo"], out[f"{name}_hi"] = ci["lo"], ci["hi"]
    return out


@torch.no_grad()
def preference_metrics(mixer: RewardMixer, data: PrefData, sigma: float) -> dict:
    """PL NLL at the ranking noise level: utilities u = g / sigma (g in oracle z-units)."""
    g = mixer(data.R, data.E if mixer.uses_prompt else None)
    return {"pl_nll": float(plackett_luce_nll(g / sigma)),
            "ranking_pairwise_acc": float(pairwise_accuracy(g)), "n_rankings": len(data)}


def per_tag(df: pd.DataFrame, tags: dict[str, list[str]], oracle_std: float | None = None) -> pd.DataFrame:
    rows = []
    for tag in sorted({t for ts in tags.values() for t in ts}):
        sub = df[df["prompt_id"].map(lambda p: tag in tags.get(p, []))]
        if sub["prompt_id"].nunique() >= 2:
            rows.append({"tag": tag, **value_metrics(sub, oracle_std)})
    return pd.DataFrame(rows)
