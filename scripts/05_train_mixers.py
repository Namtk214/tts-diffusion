"""Step 05 - fit reward mixers g on cached scores (value and preference = separate runs).

    python scripts/05_train_mixers.py --override configs/pilot.yaml --regime both

For each (regime, budget, training seed): B1 single, B2 calibrated single, B3 uniform,
B4 global linear, B5 global MLP, MSEL (MARTINI family selection B4/B5 on val),
O1 prompt gate (warm-started from B4), O2 gate + residual (warm-started from O1),
and the O1/O2 prompt controls (train-time shuffled / dropped embeddings).
All selection uses VALIDATION prompts only.  FLUX is not touched.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from martini_flux.config import add_config_args, ckpt_path, config_from_args, run_dir
from martini_flux.mixers.base import save_mixer
from martini_flux.pipeline import Ctx
from martini_flux.training.trainer import calibrate_preference_scale, fit_family, linear_init_from, ridge_fit
from martini_flux.utils import append_table, save_run_record, sha256_file

ORDER = ["B1", "B2", "B3", "B4", "B5", "O1", "O2"]
FMRG_DEFAULT_RAW_W = {"r_hps": 5.0, "r_ir": 1.0, "r_clip": 0.01, "r_pick": 0.05}


def fmrg_default_mixer(ctx: Ctx, train, val):
    """Reference: FMRG's hand-tuned ensemble weights (raw units), unit-calibrated only."""
    from martini_flux.mixers.base import build_mixer
    from martini_flux.training.trainer import FitResult, eval_loss
    mean, std = ctx.score_mean_std()
    m = build_mixer("linear", score_mean=mean, score_std=std)
    d = np.array([FMRG_DEFAULT_RAW_W[c] for c in ctx.norm.scores.columns]) * np.array(std)
    proj = (m.normalize(train.R).numpy() @ d)[:, None]
    a, b = ridge_fit(proj, train.y.numpy(), 0.0)
    m.set_weights(a[0] * d, b)
    return FitResult(m, eval_loss(m, val, "value"), eval_loss(m, train, "value"), {"fixed_direction": "fmrg_default"})


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--regime", default="both", choices=["value", "preference", "both"])
    ap.add_argument("--budgets", nargs="*", type=int, default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--methods", nargs="*", default=ORDER)
    ap.add_argument("--no_controls", action="store_true")
    ap.add_argument("--with_fmrg_default", action="store_true")
    args = ap.parse_args()
    cfg = config_from_args(args)
    ctx = Ctx(cfg)
    mcfg = cfg["mixers"]
    regimes = ["value", "preference"] if args.regime == "both" else [args.regime]
    budgets = args.budgets or [int(b) for b in cfg["feedback"]["budgets"]]
    seeds = args.seeds if args.seeds is not None else [int(s) for s in mcfg["training_seeds"]]
    mean, std = ctx.score_mean_std()
    emb_dim = ctx.embeddings.dim
    sigma = float(cfg["feedback"]["preference"]["gumbel_sigma"])
    calib_mode = cfg["feedback"]["preference"].get("calibration", "gumbel_sigma")
    ctl = cfg.get("controls", {})
    norm_hash = sha256_file(ctx.data_dir / "normalization.json")[:16]
    rd = save_run_record(run_dir(cfg, "05_train"), cfg, {"args": vars(args)})
    log_rows = []

    for regime in regimes:
        for budget in budgets:
            for seed in seeds:
                getter = ctx.value_sets if regime == "value" else ctx.preference_sets
                train, val, bstats = getter(budget)
                results = {}

                def record(method, res, variant="", eval_emb_mode="normal"):
                    meta = {"method": method, "variant": variant, "eval_emb_mode": eval_emb_mode,
                            "regime": regime, "budget": budget,
                            "seed": seed, "val_loss": res.val_loss, "train_loss": res.train_loss,
                            "hparams": res.hparams, "selection": res.selection, "budget_stats": bstats.as_dict(),
                            "normalization_sha": norm_hash, "text_embedding": ctx.embeddings.kind,
                            "family": res.mixer.family}
                    if regime == "preference" and res.mixer.family != "none":
                        meta["calibration"] = calibrate_preference_scale(res.mixer, calib_mode, sigma)
                    save_mixer(res.mixer, ctx.ckpt(regime, budget, method, seed, variant), meta)
                    log_rows.append({k: v for k, v in meta.items() if k not in ("selection", "budget_stats")}
                                    | {"n_unique_images": bstats.n_unique_images, "n_queries": bstats.n_queries,
                                       "n_params": res.mixer.describe()["n_params"]})
                    print(f"  [{regime} b={budget} s={seed}] {method}{('/' + variant) if variant else ''}: "
                          f"val={res.val_loss:.4f} train={res.train_loss:.4f} {res.hparams}")

                for method in [m for m in ORDER if m in args.methods]:
                    fam = ctx.method_family(method)
                    kw = {}
                    if fam in ("prompt_gate", "prompt_residual"):
                        if "B4" not in results:
                            results["B4"] = fit_family("linear", regime, train, val, mean, std, mcfg, seed)
                        kw["init_linear"] = linear_init_from(results["B4"])
                        kw["emb_dim"] = emb_dim
                    if fam == "prompt_residual":
                        if "O1" not in results:
                            results["O1"] = fit_family("prompt_gate", regime, train, val, mean, std, mcfg,
                                                       seed, **kw)
                        kw["init_gate"] = results["O1"].mixer
                    res = fit_family(fam, regime, train, val, mean, std, mcfg, seed, **kw)
                    results[method] = res
                    record(method, res)

                # MARTINI-style family selection between linear and MLP on val
                if "B4" in results and "B5" in results:
                    best = min(("B4", "B5"), key=lambda k: results[k].val_loss)
                    sel = results[best]
                    sel.hparams = {**sel.hparams, "selected_family": best}
                    save_mixer(sel.mixer, ctx.ckpt(regime, budget, "MSEL", seed),
                               {"method": "MSEL", "selected": best, "regime": regime, "budget": budget,
                                "seed": seed, "val_loss": sel.val_loss})

                if args.with_fmrg_default and regime == "value":
                    record("RFMRG", fmrg_default_mixer(ctx, train, val))

                # prompt-conditioning controls
                if not args.no_controls:
                    for method in [m for m in ("O1", "O2") if m in args.methods]:
                        fam = ctx.method_family(method)
                        for variant, mode, flag in (("trainshuffle", "shuffle", "train_shuffle"),
                                                    ("drop", "drop", "train_drop")):
                            if not ctl.get(flag, True):
                                continue
                            # trainshuffle: wrong-prompt embeddings in train, TRUE embeddings at val/test
                            # drop: constant (zero) embedding at train, val AND test
                            val_mode = "drop" if mode == "drop" else "normal"
                            tr_c, val_c, _ = getter(budget, emb_mode=mode, emb_seed=seed + 101,
                                                    val_emb_mode=val_mode)
                            kw = {"emb_dim": emb_dim, "init_linear": linear_init_from(results["B4"])}
                            if fam == "prompt_residual":
                                kw["init_gate"] = fit_family("prompt_gate", regime, tr_c, val_c, mean, std,
                                                             mcfg, seed, **kw).mixer
                            res = fit_family(fam, regime, tr_c, val_c, mean, std, mcfg, seed, **kw)
                            record(method, res, variant, eval_emb_mode=val_mode)

    df = pd.DataFrame(log_rows)
    df["hparams"] = df["hparams"].astype(str)
    if "calibration" in df:
        df["calibration"] = df["calibration"].astype(str)
    append_table(df, ctx.results("train_log.csv"), key=["method", "variant", "regime", "budget", "seed"])

    # canonical aliases for the guidance configuration
    g = cfg["guided"]
    alias = {"B4": "g_linear.pt", "B5": "g_mlp.pt", "O1": "g_prompt_gate.pt", "O2": "g_prompt_residual.pt"}
    for m, name in alias.items():
        src = ctx.ckpt(g["regime"], int(g["budget"]), m, int(g["mixer_seed"]))
        if src.exists():
            shutil.copy2(src, ckpt_path(cfg, name))
    print(f"done; run record {rd}")


if __name__ == "__main__":
    main()
