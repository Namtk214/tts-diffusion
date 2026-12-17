"""Step 04 - fit the oracle z-normalization on TRAIN labels and build feedback sets.

    python scripts/04_build_feedback.py --override configs/pilot.yaml

Writes data/feedback_value.jsonl, data/feedback_preference.jsonl (train prompts, nested
budgets), data/feedback_val_{value,preference}.jsonl (val prompts) and
results/feedback_budgets.csv (unique images / prompts / queries / reuse per budget).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from martini_flux.config import add_config_args, config_from_args, run_dir
from martini_flux.data.cache import load_oracle_labels
from martini_flux.data.datasets import rankings_from_scores
from martini_flux.data.feedback import (gumbel_rankings, preference_groups, preference_subset, value_order,
                                        value_subset)
from martini_flux.data.normalization import Normalization, OracleNormalizer, normalization_path
from martini_flux.pipeline import Ctx
from martini_flux.utils import save_run_record, write_jsonl, write_table


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = config_from_args(args)
    ctx = Ctx(cfg)
    fb = cfg["feedback"]
    seed = int(cfg["data"]["split_seed"])
    budgets = [int(b) for b in fb["budgets"]]
    labels = ctx.training_labels()       # leakage-guarded: fit + val roles only
    fit = labels[labels["role"] == "fit"]
    val = labels[labels["role"] == "val"]
    if not len(fit) or not len(val):
        raise SystemExit("need both 'fit' and 'val' oracle labels (03_score_oracle.py)")

    # ---- oracle normalization from TRAIN labels only ----
    npath = normalization_path(ctx.data_dir)
    norm = Normalization.load(npath)
    on = OracleNormalizer.fit(fit["oracle_score"].to_numpy(), fit_on=f"fit_labels(n={len(fit)})",
                              oracle_hash=str(fit["oracle_hash"].iloc[0]))
    if norm.oracle is not None and not args.force:
        if not (np.isclose(norm.oracle.mean, on.mean) and np.isclose(norm.oracle.std, on.std)):
            raise SystemExit("oracle normalization exists and differs; use --force (then retrain mixers)")
    norm.oracle = on
    norm.save(npath)
    ctx.__dict__.pop("norm", None)
    oz = ctx.oracle_z(labels)
    print(f"oracle z: mean={on.mean:.4f} std={on.std:.4f} (n={on.n})")

    cache = ctx.score_cache()
    train_pool = cache[cache["split"] == "train"]
    labeled = set(fit["image_id"])

    # ---- value regime ----
    vorder = value_order(train_pool, int(fb["value"]["images_per_prompt"]), seed, max(budgets))
    if not set(vorder["image_id"]) <= labeled:
        raise SystemExit("value order contains unlabeled images; labeling plan and budgets disagree")
    vorder["oracle_score"] = vorder["image_id"].map(fit.set_index("image_id")["oracle_score"])
    vorder["oracle_z"] = vorder["image_id"].map(oz)
    write_jsonl(ctx.data_dir / "feedback_value.jsonl", vorder.to_dict(orient="records"))

    # ---- preference regime ----
    pc = fb["preference"]
    rs = int(pc["ranking_size"])
    groups = preference_groups(train_pool, rs, seed, max(budgets))
    if not {i for lst in groups["image_ids"] for i in lst} <= labeled:
        raise SystemExit("preference groups contain unlabeled images")
    ranks = gumbel_rankings(groups, oz, float(pc["gumbel_sigma"]), int(pc["rankings_per_group"]), seed)
    write_jsonl(ctx.data_dir / "feedback_preference.jsonl", ranks.to_dict(orient="records"))

    # ---- validation sets (val prompts) ----
    vv = val[["image_id", "prompt_id"]].assign(oracle_z=val["image_id"].map(oz))
    write_jsonl(ctx.data_dir / "feedback_val_value.jsonl", vv.to_dict(orient="records"))
    vr = rankings_from_scores(val, oz, rs, float(pc["gumbel_sigma"]), seed + 3)
    write_jsonl(ctx.data_dir / "feedback_val_preference.jsonl", vr.to_dict(orient="records"))

    # ---- budget accounting ----
    rows = []
    for b in budgets:
        rows.append(value_subset(vorder, b)[1].as_dict())
        rows.append(preference_subset(ranks, b, rs)[1].as_dict())
    rows.append({"regime": "val_value", "budget": len(vv), "n_unique_images": len(vv),
                 "n_prompts": vv["prompt_id"].nunique(), "n_queries": len(vv)})
    rows.append({"regime": "val_preference", "budget": len(vr) * rs, "n_unique_images": len(vr) * rs,
                 "n_prompts": vr["prompt_id"].nunique(), "n_queries": len(vr)})
    bdf = pd.DataFrame(rows)
    write_table(bdf, ctx.results("feedback_budgets.csv"))
    print(bdf.to_string(index=False))
    save_run_record(run_dir(cfg, "04_feedback"), cfg, {"oracle_norm": on.__dict__})


if __name__ == "__main__":
    main()
