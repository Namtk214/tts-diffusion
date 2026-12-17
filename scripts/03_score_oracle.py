"""Step 03 - oracle labels R*(x,c), physically separated by role.

    python scripts/03_score_oracle.py --role fit        # train prompts, max-budget union (value + preference)
    python scripts/03_score_oracle.py --role val        # val prompts (selection / early stopping)
    python scripts/03_score_oracle.py --role eval       # test prompts (E1 evaluation ONLY)
    python scripts/03_score_oracle.py --role reference [--split test]   # E4 reference pools
    python scripts/03_score_oracle.py --role guided     # guided samples (E3 evaluation)

Oracle cost is logged per role in results/oracle_cost.csv (unique images scored).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from PIL import Image

from martini_flux.config import add_config_args, config_from_args, resolve, run_dir
from martini_flux.data.cache import load_oracle_labels, write_oracle_labels
from martini_flux.data.feedback import plan_fit_labels, plan_per_prompt_labels
from martini_flux.models.oracle import build_oracle, oracle_hash
from martini_flux.pipeline import Ctx
from martini_flux.utils import append_table, read_table, save_run_record, write_table


def label_plan(ctx: Ctx, role: str, split: str | None) -> pd.DataFrame:
    cfg = ctx.cfg
    fb = cfg["feedback"]
    seed = int(cfg["data"]["split_seed"])
    if role == "guided":
        g = read_table(ctx.results("guided_samples.csv"))
        g = g.assign(abs_path=g["image_path"].map(lambda p: str(resolve(cfg, p))))
        return g[["image_id", "prompt_id", "method", "abs_path"]]
    kind = "reference" if role == "reference" else "pool"
    cache = ctx.score_cache(kinds=(kind,))
    if role == "fit":
        pool = cache[cache["split"] == "train"]
        plan = plan_fit_labels(pool, [int(b) for b in fb["budgets"]], int(fb["value"]["images_per_prompt"]),
                               int(fb["preference"]["ranking_size"]), seed)
    elif role == "val":
        plan = plan_per_prompt_labels(cache[cache["split"] == "val"], int(fb["val"]["images_per_prompt"]), seed)
    elif role == "eval":
        plan = plan_per_prompt_labels(cache[cache["split"] == "test"], int(fb["eval"]["images_per_prompt"]), seed + 1)
    elif role == "reference":
        plan = cache[cache["split"] == (split or "test")][["image_id", "prompt_id"]]
    else:
        raise ValueError(role)
    paths = cache.set_index("image_id")["image_path"]
    plan = plan.copy()
    plan["abs_path"] = plan["image_id"].map(lambda i: str(ctx.data_dir / paths[i]))
    return plan


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--role", required=True, choices=["fit", "val", "eval", "reference", "guided"])
    ap.add_argument("--split", default=None, help="for --role reference: val or test")
    ap.add_argument("--dry_run", action="store_true", help="only write the plan and its size")
    args = ap.parse_args()
    cfg = config_from_args(args)
    ctx = Ctx(cfg)
    ocfg = cfg["oracle"]
    ohash = oracle_hash(ocfg)

    plan = label_plan(ctx, args.role, args.split)
    have = load_oracle_labels(ctx.data_dir, args.role)
    if len(have) and (have["oracle_hash"] != ohash).any():
        raise SystemExit(f"existing '{args.role}' labels used a different oracle config; refusing to mix")
    todo = plan[~plan["image_id"].isin(set(have["image_id"]))].reset_index(drop=True)
    write_table(plan.drop(columns=["abs_path"]), ctx.data_dir / "oracle" / f"plan_{args.role}.csv")
    print(f"role={args.role}: plan {len(plan)} images ({plan['prompt_id'].nunique()} prompts), "
          f"{len(todo)} to score")
    if args.dry_run or not len(todo):
        return

    oracle = build_oracle(ocfg, "cuda")
    bs = int(ocfg.get("batch_size", 8))
    t0 = time.perf_counter()
    for s in range(0, len(todo), bs):
        chunk = todo.iloc[s:s + bs]
        imgs = [Image.open(p) for p in chunk["abs_path"]]
        prompts = [ctx.prompt_text[p] for p in chunk["prompt_id"]]
        scores = oracle.score(imgs, prompts)
        rows = chunk.drop(columns=["abs_path"]).assign(oracle_score=scores, oracle_hash=ohash,
                                                       oracle_model=ocfg["model_id"])
        write_oracle_labels(ctx.data_dir, args.role, rows)
        print(f"  {min(s + bs, len(todo))}/{len(todo)}")
    secs = time.perf_counter() - t0
    append_table(pd.DataFrame([{"role": args.role, "split": args.split, "n_scored_now": len(todo),
                                "n_unique_total": len(plan), "seconds": round(secs, 1),
                                "oracle_hash": ohash}]), ctx.results("oracle_cost.csv"))
    save_run_record(run_dir(cfg, f"03_oracle_{args.role}"), cfg, {"oracle_hash": ohash, "n": len(todo)})


if __name__ == "__main__":
    main()
