"""Step 08 - select the FMRG strength lambda on VALIDATION prompts (rule fixed in advance), lock it.

    python scripts/08_select_strength.py --override configs/pilot.yaml --methods B1 B2 B3 B4 B5 O1 O2

Reference = unguided val pool of the SAME sampler (prefer kind=reference, split=val, generated
by `01_generate_pool.py --kind reference --split val --n_seeds 64`; else the val pool).
  deployable       weights ∝ exp(beta g(x))      (oracle-free, primary)
  oracle_assisted  weights ∝ exp(beta z(R*(x)))  (needs reference/val oracle labels; upper bound)
Both criteria are computed from the same guided images; the configured protocol is locked
into results/locked_strengths.json (no silent overwrite).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from torchvision.transforms.functional import to_pil_image
from torchvision.utils import save_image

from martini_flux import SCORE_COLUMNS
from martini_flux.config import add_config_args, config_from_args, run_dir
from martini_flux.data.cache import load_oracle_labels
from martini_flux.evaluation.feature_cache import FeatureCache
from martini_flux.guidance.fmrg_bridge import MixerRewardModel, build_sampler, guided_sample, to_01
from martini_flux.guidance.strength import select_strength, strength_criterion
from martini_flux.guidance.surrogates import build_surrogates
from martini_flux.mixers.base import load_mixer
from martini_flux.models.dino import DinoFeatures
from martini_flux.pipeline import Ctx, eval_seeds, strength_val_prompt_ids, strengths_lock_path
from martini_flux.utils import append_table, read_json, save_run_record, write_json


@torch.no_grad()
def g_on_cache(mixer, df: pd.DataFrame, ctx: Ctx) -> np.ndarray:
    dev = mixer.score_mean.device
    R = torch.tensor(df[list(SCORE_COLUMNS)].to_numpy(np.float32), device=dev)
    E = torch.from_numpy(ctx.embeddings.get(df["prompt_id"].tolist())).to(dev) if mixer.uses_prompt else None
    return mixer(R, E).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--force", action="store_true", help="overwrite an existing lock")
    ap.add_argument("--save_images", action="store_true")
    args = ap.parse_args()
    cfg = config_from_args(args)
    ctx = Ctx(cfg)
    fcfg, gcfg = cfg["fmrg"], cfg["guided"]
    beta = float(cfg["normalization"]["beta"])
    methods = [m for m in (args.methods or gcfg["methods"]) if ctx.method_family(m) != "none"]
    lock_path = strengths_lock_path(ctx)
    lock = read_json(lock_path) if lock_path.exists() else {}
    if not args.force and any(m in lock for m in methods):
        raise SystemExit(f"strengths already locked for {[m for m in methods if m in lock]} (use --force)")

    pids = strength_val_prompt_ids(ctx)
    try:
        ref = ctx.score_cache(("reference",))
        ref = ref[(ref["split"] == "val") & ref["prompt_id"].isin(pids)]
    except Exception:
        ref = pd.DataFrame()
    ref_kind = "reference" if len(ref) else "pool"
    if not len(ref):
        ref = ctx.score_cache(("pool",))
        ref = ref[(ref["split"] == "val") & ref["prompt_id"].isin(pids)]
    olab = load_oracle_labels(ctx.data_dir, "reference" if ref_kind == "reference" else "val")
    oz = ctx.oracle_z(olab) if len(olab) else {}
    print(f"lambda selection on {len(pids)} val prompts; reference={ref_kind} ({len(ref)} images); "
          f"oracle reference labels: {sum(i in oz for i in ref['image_id'])}")

    dino = DinoFeatures(cfg["evaluation"]["dino_model_id"], "cuda")
    fc = FeatureCache(ctx.data_dir / "features" / "dino_unguided.npz", dino)
    ref_feats = {p: fc.get(g["image_id"].tolist(), [ctx.data_dir / x for x in g["image_path"]])
                 for p, g in ref.groupby("prompt_id")}
    sampler = build_sampler(cfg, [ctx.prompt_text[p] for p in pids], "cuda")
    bank = build_surrogates(cfg, "cuda")
    embs = {ctx.prompt_text[p]: torch.from_numpy(e) for p, e in zip(pids, ctx.embeddings.get(pids))}
    seeds = eval_seeds(cfg)

    all_rows = []
    for method in methods:
        mixer, _ = load_mixer(ctx.guidance_ckpt(method))
        rm = MixerRewardModel(bank, mixer, embs, device="cuda")
        g_ref = dict(zip(ref["image_id"], g_on_cache(mixer, ref, ctx)))
        for lam in [float(x) for x in fcfg["strength_grid"]]:
            for p in pids:
                imgs = [guided_sample(sampler, rm, ctx.prompt_text[p], s, lam, cfg) for s in seeds]
                x01 = to_01(torch.cat(imgs)).cpu()
                if args.save_images:
                    out = ctx.samples("_strength_val", p, method, f"lam{lam}.png")
                    out.parent.mkdir(parents=True, exist_ok=True)
                    save_image(x01, out, nrow=len(seeds))
                feats = dino([to_pil_image(x) for x in x01])
                rp = ref[ref["prompt_id"] == p]
                row = {"method": method, "strength": lam, "prompt_id": p}
                c = strength_criterion(feats, ref_feats[p], np.array([g_ref[i] for i in rp["image_id"]]), beta)
                row.update({"energy_deployable": c["energy"], "ref_ess_g": c["ref_ess"]})
                if all(i in oz for i in rp["image_id"]):
                    c2 = strength_criterion(feats, ref_feats[p], np.array([oz[i] for i in rp["image_id"]]), beta)
                    row.update({"energy_oracle": c2["energy"], "ref_ess_oracle": c2["ref_ess"]})
                all_rows.append(row)
            print(f"{method} lambda={lam}: done")
        df = pd.DataFrame([r for r in all_rows if r["method"] == method])
        entry = {"protocol": fcfg["strength_selection"], "reference_kind": ref_kind, "val_prompts": pids,
                 "deployable": select_strength(df, "energy_deployable")}
        if "energy_oracle" in df and df["energy_oracle"].notna().all():
            entry["oracle_assisted"] = select_strength(df, "energy_oracle")
        primary = entry["deployable"] if fcfg["strength_selection"] == "deployable" else entry.get("oracle_assisted")
        if primary is None:
            raise SystemExit("oracle_assisted protocol requested but no oracle reference labels")
        entry["strength"] = primary["strength"]
        lock[method] = entry
        write_json(lock_path, lock)
        print(f"LOCKED {method}: lambda={entry['strength']} ({entry['protocol']})")
    append_table(pd.DataFrame(all_rows), ctx.results("strength_selection.csv"),
                 key=["method", "strength", "prompt_id"])
    save_run_record(run_dir(cfg, "08_strength"), cfg, {"methods": methods})


if __name__ == "__main__":
    main()
