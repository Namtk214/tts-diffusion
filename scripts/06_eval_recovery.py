"""Step 06 - E1/E2 reward recovery on held-out images of HELD-OUT (test) prompts + controls.

    python scripts/06_eval_recovery.py --override configs/pilot.yaml

Outputs
  results/reward_recovery.csv         one row per checkpoint (+ test-shuffle rows)
  results/reward_recovery_by_tag.csv  per prompt-category breakdown
  results/sample_efficiency.csv       mean / sd over mixer-training seeds per budget
  results/per_prompt_control.csv      per-prompt linear (needs labels of the prompt) vs global g
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from martini_flux import SCORE_COLUMNS
from martini_flux.config import add_config_args, ckpt_path, config_from_args, run_dir
from martini_flux.evaluation.recovery import (per_tag, predict_value, preference_metrics, value_metrics,
                                              value_metrics_with_ci)
from martini_flux.mixers.base import load_mixer
from martini_flux.pipeline import Ctx
from martini_flux.training.trainer import PerPromptLinear
from martini_flux.utils import save_run_record, stable_int_hash, write_table


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--regimes", nargs="*", default=["value", "preference"])
    args = ap.parse_args()
    cfg = config_from_args(args)
    ctx = Ctx(cfg)
    ev = cfg["evaluation"]
    reps, bseed = int(ev["bootstrap_reps"]), int(ev["bootstrap_seed"])
    sigma = float(cfg["feedback"]["preference"]["gumbel_sigma"])
    ostd = ctx.norm.oracle.std
    seed0 = int(cfg["data"]["split_seed"])

    sets = {m: ctx.eval_value_set(emb_mode=m, emb_seed=seed0 + 5)[0] for m in ("normal", "shuffle", "drop")}
    psets = {m: ctx.eval_pref_set(emb_mode=m, emb_seed=seed0 + 5) for m in ("normal", "shuffle", "drop")}
    base_df = pd.DataFrame({"prompt_id": sets["normal"].prompt_ids, "image_id": sets["normal"].image_ids,
                            "y": sets["normal"].y.numpy()})

    rows, tag_rows = [], []
    ckpts = sorted(p for r in args.regimes for p in ckpt_path(cfg, r).glob("b*/*.pt"))
    for path in ckpts:
        mixer, meta = load_mixer(path)
        regime, budget, seed = meta.get("regime"), meta.get("budget"), meta.get("seed")
        method, variant = meta.get("method"), meta.get("variant", "")
        first = len(rows)
        modes = [meta.get("eval_emb_mode", "normal")]
        if mixer.uses_prompt and not variant and cfg.get("controls", {}).get("test_shuffle", True):
            modes.append("shuffle")
        for mode in modes:
            var = variant or ("testshuffle" if mode == "shuffle" else "")
            df = base_df.assign(pred=predict_value(mixer, sets[mode]))
            row = {"method": method, "variant": var, "regime": regime, "budget": budget, "seed": seed,
                   "family": mixer.family, "emb_mode": mode, "ckpt": str(path.name),
                   **value_metrics_with_ci(df, reps, bseed, ostd),
                   **preference_metrics(mixer, psets[mode], sigma)}
            rows.append(row)
            if not var:
                t = per_tag(df, ctx.prompt_tags, ostd)
                if len(t):
                    tag_rows.append(t.assign(method=method, regime=regime, budget=budget, seed=seed))
        msg = "  ".join(f"[{r['emb_mode']}] pcc={r['pcc']:.3f} mse_z={r['mse_z']:.3f}" for r in rows[first:])
        print(f"{path.parent.parent.name}/{path.parent.name}/{path.name}: {msg}")

    rec = pd.DataFrame(rows)
    write_table(rec, ctx.results("reward_recovery.csv"))
    if tag_rows:
        write_table(pd.concat(tag_rows, ignore_index=True), ctx.results("reward_recovery_by_tag.csv"))
    metrics = ["mse_z", "pcc", "spearman", "pairwise_acc_within_prompt", "pl_nll"]
    eff = rec.groupby(["regime", "method", "variant", "budget"])[metrics].agg(["mean", "std", "count"])
    eff.columns = ["_".join(c) for c in eff.columns]
    write_table(eff.reset_index(), ctx.results("sample_efficiency.csv"))

    # ---- per-prompt linear control (labels of the evaluated prompt are required) ----
    vs = sets["normal"]
    R = vs.R.numpy().astype(np.float64)
    halfB = np.array([stable_int_hash(seed0, "half", i) % 2 == 1 for i in vs.image_ids])
    mean, std = ctx.score_mean_std()
    pp = PerPromptLinear(mean, std, alpha=1e-1).fit(R[~halfB], vs.y.numpy()[~halfB],
                                                   [p for p, h in zip(vs.prompt_ids, halfB) if not h])
    sub = base_df[halfB].copy()
    ctrl = [{"method": "per_prompt_linear", "note": "needs labels for each test prompt; NOT zero-shot",
             **value_metrics(sub.assign(pred=pp.predict(R[halfB], sub["prompt_id"].tolist())), ostd)}]
    g = cfg["guided"]
    for m in ("B4", "B5", "O1", "O2"):
        p = ctx.ckpt(g["regime"], int(g["budget"]), m, int(g["mixer_seed"]))
        if p.exists():
            mx, _ = load_mixer(p)
            ctrl.append({"method": m, "note": "global (zero-shot on test prompts), same half",
                         **value_metrics(sub.assign(pred=predict_value(mx, vs)[halfB]), ostd)})
    write_table(pd.DataFrame(ctrl), ctx.results("per_prompt_control.csv"))
    save_run_record(run_dir(cfg, "06_recovery"), cfg, {"n_ckpts": len(ckpts)})
    print(pd.DataFrame(ctrl)[["method", "mse_z", "pcc", "pairwise_acc_within_prompt"]].to_string(index=False))


if __name__ == "__main__":
    main()
