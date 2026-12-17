"""Oracle feedback budgets: labeling plans, value sets and Plackett-Luce rankings.

Budgets count *unique oracle-scored images*.  Each regime has a fixed, nested
ordering so the subset at budget B is a prefix of the subset at a larger budget:

* value       : blocks of ``k_value`` images per prompt, prompts in a fixed random
                order, then a second block per prompt, ... (many prompts, few images each)
* preference  : groups of ``ranking_size`` images of the SAME prompt, same scheme.
                Each group yields ``rankings_per_group`` rankings sampled as
                argsort(z(R*) + sigma * Gumbel)  (== PL with utilities z/sigma).

Value MSE and preference PL-NLL are separate regimes and are never mixed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..utils import stable_int_hash


def _block_order(df: pd.DataFrame, block: int, seed: int, max_items: int | None = None
                 ) -> list[tuple[int, str, list[str]]]:
    """Return [(block_rank, prompt_id, [image_ids])] in nested order."""
    rng = np.random.default_rng(seed)
    prompts = sorted(df["prompt_id"].unique())
    rng.shuffle(prompts)
    per_prompt: dict[str, list[str]] = {}
    for pid, g in df.groupby("prompt_id"):
        ids = sorted(g["image_id"].tolist())
        sub = np.random.default_rng(stable_int_hash(seed, pid)).permutation(len(ids))
        per_prompt[pid] = [ids[i] for i in sub]
    out = []
    total = 0
    rnd = 0
    while True:
        added = False
        for pid in prompts:
            ids = per_prompt[pid][rnd * block:(rnd + 1) * block]
            if len(ids) < block:
                continue
            out.append((len(out), pid, ids))
            total += len(ids)
            added = True
            if max_items is not None and total >= max_items:
                return out
        if not added:
            return out
        rnd += 1


def value_order(pool: pd.DataFrame, k_value: int, seed: int, max_budget: int) -> pd.DataFrame:
    rows = []
    for brank, pid, ids in _block_order(pool, k_value, seed, max_budget):
        for iid in ids:
            rows.append({"image_id": iid, "prompt_id": pid, "block": brank})
    df = pd.DataFrame(rows)
    df["order_index"] = np.arange(len(df))
    return df


def preference_groups(pool: pd.DataFrame, ranking_size: int, seed: int,
                      max_budget: int) -> pd.DataFrame:
    rows = []
    for brank, pid, ids in _block_order(pool, ranking_size, seed + 1, max_budget):
        rows.append({"group_id": f"g{brank:06d}", "group_order": brank, "prompt_id": pid,
                     "image_ids": ids})
    return pd.DataFrame(rows)


def plan_fit_labels(train_pool: pd.DataFrame, budgets: list[int], k_value: int,
                    ranking_size: int, seed: int) -> pd.DataFrame:
    """Union of the max-budget value and preference sets = images to send to the oracle."""
    bmax = max(budgets)
    n_avail = len(train_pool)
    if bmax > n_avail:
        raise ValueError(f"max budget {bmax} > available train-pool images {n_avail}; "
                         f"increase data.pool_seeds_per_prompt for train")
    v = value_order(train_pool, k_value, seed, bmax)
    p = preference_groups(train_pool, ranking_size, seed, bmax)
    ids = set(v["image_id"]) | {i for lst in p["image_ids"] for i in lst}
    return train_pool[train_pool["image_id"].isin(ids)][["image_id", "prompt_id"]].reset_index(drop=True)


def plan_per_prompt_labels(pool: pd.DataFrame, images_per_prompt: int, seed: int) -> pd.DataFrame:
    rows = []
    for pid, g in pool.groupby("prompt_id"):
        ids = sorted(g["image_id"].tolist())
        perm = np.random.default_rng(stable_int_hash(seed, "pp", pid)).permutation(len(ids))
        for i in perm[:images_per_prompt]:
            rows.append({"image_id": ids[i], "prompt_id": pid})
    return pd.DataFrame(rows)


def gumbel_rankings(groups: pd.DataFrame, oracle_z: dict[str, float], sigma: float,
                    rankings_per_group: int, seed: int) -> pd.DataFrame:
    """Rankings (best -> worst) from oracle z-scores + Gumbel(0, sigma) noise."""
    rows = []
    for _, g in groups.iterrows():
        ids = list(g["image_ids"])
        z = np.array([oracle_z[i] for i in ids])
        for d in range(rankings_per_group):
            rng = np.random.default_rng(stable_int_hash(seed, g["group_id"], d))
            noisy = z + sigma * rng.gumbel(size=len(z))
            order = np.argsort(-noisy, kind="stable")
            rows.append({"ranking_id": f"{g['group_id']}_d{d}", "group_id": g["group_id"],
                         "group_order": int(g["group_order"]), "draw": d,
                         "prompt_id": g["prompt_id"], "ranked_image_ids": [ids[i] for i in order],
                         "source": f"oracle+gumbel(sigma={sigma})"})
    return pd.DataFrame(rows)


@dataclass
class BudgetStats:
    regime: str
    budget: int
    n_unique_images: int
    n_prompts: int
    n_queries: int
    images_per_query: float
    reuse_factor: float  # (sum over queries of images shown) / unique images

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def value_subset(value_df: pd.DataFrame, budget: int) -> tuple[pd.DataFrame, BudgetStats]:
    sub = value_df[value_df["order_index"] < budget]
    st = BudgetStats("value", budget, sub["image_id"].nunique(), sub["prompt_id"].nunique(),
                     len(sub), 1.0, 1.0)
    return sub, st


def preference_subset(rank_df: pd.DataFrame, budget: int, ranking_size: int
                      ) -> tuple[pd.DataFrame, BudgetStats]:
    n_groups = budget // ranking_size
    sub = rank_df[rank_df["group_order"] < n_groups]
    uniq = {i for lst in sub["ranked_image_ids"] for i in lst}
    shown = sum(len(x) for x in sub["ranked_image_ids"])
    st = BudgetStats("preference", budget, len(uniq), sub["prompt_id"].nunique(), len(sub),
                     float(ranking_size), shown / max(len(uniq), 1))
    return sub, st


def load_external_rankings(rows: list[dict]) -> pd.DataFrame:
    """Rankings from real annotators: rows {ranking_id, prompt_id, ranked_image_ids}.
    Report as a DIFFERENT dataset than oracle+Gumbel rankings."""
    df = pd.DataFrame(rows)
    need = {"ranking_id", "prompt_id", "ranked_image_ids"}
    if not need <= set(df.columns):
        raise KeyError(f"external rankings need {need}")
    if "group_order" not in df.columns:
        df["group_order"] = np.arange(len(df))
    df["source"] = df.get("source", "external")
    return df
