"""Step 11 - E4 oracle-tilt fidelity on the fixed subset of test prompts.

Prerequisites
    01_generate_pool.py --kind reference --tilt_prompts --n_seeds 512   (then 02)
    03_score_oracle.py  --role reference --split test                   (evaluation-only labels)
    09_generate_guided.py --tilt_prompts --n_seeds 64 ; 03 --role guided

Outputs
    results/reference_ess.csv          ESS, ESS/N per prompt and pool size
    results/ideal_tilt_kl.csv          KL(q*||q_g) on the unguided pool (mixer quality; B0 -> KL(q*||p))
    results/distribution_fidelity.csv  guided vs oracle-tilted reference: energy, sliced W1, reward marginal
    results/distribution_summary.csv   means over prompts for EVERY ESS cutoff (never post-hoc)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from martini_flux import SCORE_COLUMNS
from martini_flux.config import add_config_args, config_from_args, resolve, run_dir
from martini_flux.data.cache import load_oracle_labels
from martini_flux.evaluation.distribution import diversity, energy_distance, reward_marginal, sliced_w1
from martini_flux.evaluation.feature_cache import FeatureCache
from martini_flux.evaluation.tilt import ess, ess_curve, sn_weights, tilt_kl_bootstrap
from martini_flux.mixers.base import load_mixer
from martini_flux.pipeline import Ctx, tilt_prompt_ids
from martini_flux.utils import read_table, save_run_record, write_table


@torch.no_grad()
def g_scores(mixer, df, ctx) -> np.ndarray:
    if mixer is None:
        return np.zeros(len(df))
    R = torch.tensor(df[list(SCORE_COLUMNS)].to_numpy(np.float32))
    E = torch.from_numpy(ctx.embeddings.get(df["prompt_id"].tolist())) if mixer.uses_prompt else None
    return mixer(R, E).numpy()


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--no_dino", action="store_true")
    args = ap.parse_args()
    cfg = config_from_args(args)
    ctx = Ctx(cfg)
    ev, beta = cfg["evaluation"], float(cfg["normalization"]["beta"])
    tcfg = ev["tilt"]
    pids = tilt_prompt_ids(ctx)

    ref = ctx.score_cache(("reference",))
    ref = ref[(ref["split"] == "test") & ref["prompt_id"].isin(pids)]
    lab = load_oracle_labels(ctx.data_dir, "reference")
    ref = ref.merge(lab[["image_id", "oracle_score"]], on="image_id", how="inner")
    ref["z_star"] = ctx.norm.oracle.z(ref["oracle_score"].to_numpy())
    print(f"reference: {len(ref)} oracle-labelled unguided images over {ref['prompt_id'].nunique()} prompts")

    # ---- ESS ----
    ess_rows = []
    for p, gp in ref.groupby("prompt_id"):
        for r in ess_curve(gp["z_star"].to_numpy(), beta, sorted(set(tcfg["pool_sizes"]) | {len(gp)})):
            ess_rows.append({"prompt_id": p, **r})
    ess_df = pd.DataFrame(ess_rows)
    write_table(ess_df, ctx.results("reference_ess.csv"))
    full_ess = ess_df.sort_values("pool_size").groupby("prompt_id").last()["ess_frac"]

    # ---- ideal tilt KL per method (unguided pool, importance weights) ----
    methods = list(cfg["guided"]["methods"])
    kl_rows = []
    mixers = {}
    for m in methods:
        path = ctx.guidance_ckpt(m)
        mixers[m] = load_mixer(path)[0] if path is not None else None
        for p, gp in ref.groupby("prompt_id"):
            r = tilt_kl_bootstrap(gp["z_star"].to_numpy(), g_scores(mixers[m], gp, ctx), beta,
                                  reps=min(500, int(ev["bootstrap_reps"])), seed=int(ev["bootstrap_seed"]))
            kl_rows.append({"method": m, "prompt_id": p, **r})
    kl = pd.DataFrame(kl_rows)
    write_table(kl, ctx.results("ideal_tilt_kl.csv"))

    # ---- realized sampler fidelity (guided vs oracle-tilted reference) ----
    fid_rows = []
    gpath = ctx.results("guided_samples.csv")
    if gpath.exists() and not args.no_dino:
        from martini_flux.models.dino import DinoFeatures
        g = read_table(gpath)
        g = g[g["tilt_set"].astype(bool) & g["prompt_id"].isin(pids)]
        glab = load_oracle_labels(ctx.data_dir, "guided")
        g = g.merge(glab[["image_id", "oracle_score"]], on="image_id", how="left")
        g["z_star"] = ctx.norm.oracle.z(g["oracle_score"].to_numpy())
        dino = DinoFeatures(ev["dino_model_id"], "cuda")
        fr = FeatureCache(ctx.data_dir / "features" / "dino_unguided.npz", dino)
        fg = FeatureCache(ctx.data_dir / "features" / "dino_guided.npz", dino)
        for p, rp in ref.groupby("prompt_id"):
            Fr = fr.get(rp["image_id"].tolist(), [ctx.data_dir / x for x in rp["image_path"]])
            w = sn_weights(beta * rp["z_star"].to_numpy())
            ref_div = diversity(Fr[np.random.default_rng(0).choice(len(Fr), size=min(64, len(Fr)), replace=False)])
            for m, gm in g[g["prompt_id"] == p].groupby("method"):
                Fg = fg.get(gm["image_id"].tolist(), [resolve(cfg, x) for x in gm["image_path"]])
                row = {"method": m, "prompt_id": p, "n_guided": len(gm), "ref_n": len(rp), "ref_ess": ess(w),
                       "ref_ess_frac": ess(w) / len(rp),
                       "energy_to_tilt": energy_distance(Fg, Fr, None, w),
                       "energy_to_unguided": energy_distance(Fg, Fr),
                       "sliced_w1_to_tilt": sliced_w1(Fg, Fr, None, w, int(ev["sliced_w1_projections"])),
                       "diversity_guided": diversity(Fg)["mean_pairwise_dist"],
                       "diversity_unguided": ref_div["mean_pairwise_dist"]}
                if gm["z_star"].notna().all():
                    row.update(reward_marginal(gm["z_star"].to_numpy(), rp["z_star"].to_numpy(), w))
                fid_rows.append(row)
    fid = pd.DataFrame(fid_rows)
    write_table(fid, ctx.results("distribution_fidelity.csv"))

    # ---- summaries for every pre-declared ESS cutoff ----
    summ = []
    for cut in tcfg["ess_cutoffs"]:
        ok = set(full_ess[full_ess >= float(cut)].index)
        k = kl[kl["prompt_id"].isin(ok)].groupby("method")[["kl_star_g", "kl_g_star"]].mean()
        row_base = {"ess_frac_cutoff": cut, "n_prompts_kept": len(ok), "n_prompts_dropped": len(pids) - len(ok)}
        for m in k.index:
            r = {**row_base, "method": m, **k.loc[m].to_dict()}
            if len(fid):
                f = fid[(fid["method"] == m) & fid["prompt_id"].isin(ok)]
                for c in ("energy_to_tilt", "sliced_w1_to_tilt", "mean_gap", "marginal_kl_target_guided",
                          "diversity_guided"):
                    if c in f:
                        r[c] = float(f[c].mean())
            summ.append(r)
    sdf = pd.DataFrame(summ)
    write_table(sdf, ctx.results("distribution_summary.csv"))
    print(sdf.to_string(index=False))
    save_run_record(run_dir(cfg, "11_tilt"), cfg, {"prompts": pids})


if __name__ == "__main__":
    main()
