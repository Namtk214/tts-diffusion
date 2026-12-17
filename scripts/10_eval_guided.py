"""Step 10 - E3 evaluation of guided samples (oracle used for EVALUATION only).

    python scripts/03_score_oracle.py --role guided --override configs/pilot.yaml
    python scripts/10_eval_guided.py --override configs/pilot.yaml [--export_geneval]

Per method on matched test prompts/seeds: oracle reward (z units, prompt-bootstrap CI),
paired differences vs B0 and B4, surrogate scores, within-prompt DINOv2 diversity, cost.
`--export_geneval` writes the GenEval folder layout for prompts with GenEval metadata.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from martini_flux import SCORE_COLUMNS
from martini_flux.config import add_config_args, config_from_args, resolve, run_dir
from martini_flux.data.cache import load_oracle_labels
from martini_flux.evaluation.distribution import diversity
from martini_flux.evaluation.feature_cache import FeatureCache
from martini_flux.evaluation.stats import paired_prompt_bootstrap, per_prompt_mean_bootstrap
from martini_flux.pipeline import Ctx
from martini_flux.utils import read_table, save_run_record, write_jsonl, write_table

COST_COLS = ["seconds", "peak_vram_gb", "transformer_fwd", "transformer_fwd_with_grad", "vae_decode",
             "reward_eval", "reward_backward_graph"]


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--include_tilt", action="store_true", help="also use the E4 guided sets")
    ap.add_argument("--no_dino", action="store_true")
    ap.add_argument("--export_geneval", action="store_true")
    args = ap.parse_args()
    cfg = config_from_args(args)
    ctx = Ctx(cfg)
    ev = cfg["evaluation"]
    reps, bseed = int(ev["bootstrap_reps"]), int(ev["bootstrap_seed"])

    g = read_table(ctx.results("guided_samples.csv"))
    if not args.include_tilt and "tilt_set" in g:
        g = g[~g["tilt_set"].astype(bool)]
    lab = load_oracle_labels(ctx.data_dir, "guided")
    if len(lab):
        g = g.merge(lab[["image_id", "oracle_score"]], on="image_id", how="left")
        g["oracle_z"] = ctx.norm.oracle.z(g["oracle_score"].to_numpy())
    else:
        print("WARNING: no guided oracle labels yet (03_score_oracle.py --role guided)")
        g["oracle_z"] = np.nan
    # matched design: keep (prompt, seed) pairs present for every method
    n_methods = g["method"].nunique()
    full = g.groupby(["prompt_id", "seed"])["method"].nunique()
    keep = full[full == n_methods].index
    g = g.set_index(["prompt_id", "seed"]).loc[keep].reset_index()
    print(f"{n_methods} methods x {len(keep)} matched (prompt, seed) pairs")

    if not args.no_dino:
        from martini_flux.models.dino import DinoFeatures
        fc = FeatureCache(ctx.data_dir / "features" / "dino_guided.npz",
                          DinoFeatures(ev["dino_model_id"], "cuda"))
        F = fc.get(g["image_id"].tolist(), [resolve(cfg, p) for p in g["image_path"]])
        g["_fi"] = np.arange(len(g))

    rows, by_tag, paired = [], [], []
    per_prompt = {}
    for m, gm in g.groupby("method"):
        row = {"method": m, "n_images": len(gm), "n_prompts": gm["prompt_id"].nunique(),
               "strength": float(gm["strength"].iloc[0]), "strength_protocol": gm["strength_protocol"].iloc[0]}
        if gm["oracle_z"].notna().all():
            ci = per_prompt_mean_bootstrap(gm["oracle_z"], gm["prompt_id"], reps, bseed)
            row.update({"oracle_z": ci["point"], "oracle_z_lo": ci["lo"], "oracle_z_hi": ci["hi"]})
            per_prompt[m] = gm.groupby("prompt_id")["oracle_z"].mean()
        for c in SCORE_COLUMNS:
            row[c] = float(gm[c].mean())
        if not args.no_dino:
            div = [diversity(F[gp["_fi"].to_numpy()])["mean_pairwise_dist"] for _, gp in gm.groupby("prompt_id")]
            row["diversity_dino"] = float(np.nanmean(div))
        for c in COST_COLS:
            if c in gm:
                row[f"{c}_mean"] = float(gm[c].mean())
        rows.append(row)
        for tag in sorted({t for p in gm["prompt_id"] for t in ctx.prompt_tags[p]}):
            sub = gm[gm["prompt_id"].map(lambda p: tag in ctx.prompt_tags[p])]
            if sub["oracle_z"].notna().all() and sub["prompt_id"].nunique() >= 2:
                by_tag.append({"method": m, "tag": tag, "oracle_z": float(sub["oracle_z"].mean()),
                               "n_prompts": sub["prompt_id"].nunique()})
    for ref in ("B0", "B4"):
        if ref in per_prompt:
            for m, s in per_prompt.items():
                if m != ref:
                    paired.append({"method": m, "vs": ref, **paired_prompt_bootstrap(s, per_prompt[ref], reps, bseed)})

    out = pd.DataFrame(rows)
    if "diversity_dino" in out and "B0" in set(out["method"]):
        out["diversity_vs_B0"] = out["diversity_dino"] / float(out.loc[out["method"] == "B0", "diversity_dino"].iloc[0])
    write_table(out, ctx.results("guided_eval.csv"))
    write_table(pd.DataFrame(by_tag), ctx.results("guided_eval_by_tag.csv"))
    write_table(pd.DataFrame(paired), ctx.results("guided_paired.csv"))
    print(out.to_string(index=False))
    if paired:
        print(pd.DataFrame(paired).to_string(index=False))

    if args.export_geneval:
        lut = {r["prompt_id"]: r for r in ctx.prompts("test")}
        for m, gm in g.groupby("method"):
            meta = []
            for k, (pid, gp) in enumerate(sorted(gm.groupby("prompt_id"), key=lambda x: x[0])):
                md = lut[pid].get("metadata", {})
                if "include" not in md:
                    continue
                d = ctx.results("geneval", m, f"{len(meta):05d}", "samples")
                d.mkdir(parents=True, exist_ok=True)
                for _, r in gp.iterrows():
                    shutil.copy2(resolve(cfg, r["image_path"]), d / f"{int(r['seed']):04d}.png")
                entry = {**md, "prompt": lut[pid]["prompt"]}
                write_jsonl(d.parent / "metadata.jsonl", [entry])
                meta.append(entry)
            print(f"GenEval export {m}: {len(meta)} prompts -> {ctx.results('geneval', m)}")
    save_run_record(run_dir(cfg, "10_eval_guided"), cfg, {})


if __name__ == "__main__":
    main()
