"""Step 09 - E3 guided FLUX generation for every method from MATCHED noise seeds.

    python scripts/09_generate_guided.py --override configs/pilot.yaml                 # test prompts
    python scripts/09_generate_guided.py --tilt_prompts --n_seeds 64                   # E4 guided sets
    python scripts/09_generate_guided.py --merge_only

Strength = the lambda LOCKED by 08 (B0 uses 0).  Same sampler, resolution, FLUX guidance,
seeds and transitions for every method; per-sample cost (transformer forwards, decodes,
reward evaluations, seconds, peak VRAM) is recorded.
Images: samples/{prompt_id}/{method}/{seed}.png ; rows: results/guided_parts/*.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch
from torchvision.utils import save_image

from martini_flux import SCORE_COLUMNS
from martini_flux.config import REPO_ROOT, add_config_args, config_from_args, run_dir
from martini_flux.guidance.cost import CostMeter
from martini_flux.guidance.fmrg_bridge import (MixerRewardModel, build_sampler, guided_sample,
                                               instrument_sampler, to_01)
from martini_flux.guidance.surrogates import build_surrogates
from martini_flux.mixers.base import load_mixer
from martini_flux.pipeline import Ctx, eval_seeds, strengths_lock_path, tilt_prompt_ids
from martini_flux.utils import append_table, read_json, save_run_record, write_table


def merge_parts(ctx: Ctx) -> pd.DataFrame:
    parts = sorted(ctx.results("guided_parts").glob("*.csv")) if ctx.results("guided_parts").exists() else []
    if not parts:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).drop_duplicates("image_id", keep="last")
    write_table(df, ctx.results("guided_samples.csv"))
    return df


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--tilt_prompts", action="store_true")
    ap.add_argument("--n_seeds", type=int, default=None)
    ap.add_argument("--grad_mode", default=None, choices=[None, "jac", "euc"],
                    help="override primary mode -> reported as a separate ablation")
    ap.add_argument("--unlocked_strength", type=float, default=None,
                    help="debug only: ignore the lock (rows flagged strength_protocol=unlocked)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--merge_only", action="store_true")
    args = ap.parse_args()
    cfg = config_from_args(args)
    ctx = Ctx(cfg)
    if args.merge_only:
        print(f"merged {len(merge_parts(ctx))} rows")
        return
    gcfg = cfg["guided"]
    methods = args.methods or list(gcfg["methods"])
    lock = read_json(strengths_lock_path(ctx)) if strengths_lock_path(ctx).exists() else {}
    strengths = {}
    for m in methods:
        if ctx.method_family(m) == "none":
            strengths[m] = (0.0, "none")
        elif args.unlocked_strength is not None:
            strengths[m] = (args.unlocked_strength, "unlocked")
        elif m in lock:
            strengths[m] = (float(lock[m]["strength"]), lock[m]["protocol"])
        else:
            raise SystemExit(f"no locked strength for {m}; run 08_select_strength.py first")

    rows = ctx.prompts(args.split)
    if args.tilt_prompts:
        tp = set(tilt_prompt_ids(ctx))
        rows = [r for r in ctx.prompts("test") if r["prompt_id"] in tp]
    seeds = eval_seeds(cfg) if args.n_seeds is None else \
        list(range(int(cfg["data"]["eval_seed_offset"]), int(cfg["data"]["eval_seed_offset"]) + args.n_seeds))
    jobs = [(r, s) for r in rows for s in seeds][args.shard::args.num_shards]
    grad_mode = args.grad_mode or cfg["fmrg"]["primary_mode"]
    tag = "" if grad_mode == cfg["fmrg"]["primary_mode"] else f"_{grad_mode}"

    sampler = build_sampler(cfg, sorted({r["prompt"] for r, _ in jobs}), "cuda")
    bank = build_surrogates(cfg, "cuda")
    meter = CostMeter()
    instrument_sampler(sampler, meter)
    pids = sorted({r["prompt_id"] for r, _ in jobs})
    embs = {ctx.prompt_text[p]: torch.from_numpy(e) for p, e in zip(pids, ctx.embeddings.get(pids))}
    part = ctx.results("guided_parts", f"{args.split}{'_tilt' if args.tilt_prompts else ''}{tag}_"
                                      f"{args.shard}of{args.num_shards}.csv")
    done = set(pd.read_csv(part)["image_id"]) if part.exists() else set()
    rd = save_run_record(run_dir(cfg, "09_guided"), cfg, {"args": vars(args), "strengths": strengths})

    for method in methods:
        lam, protocol = strengths[method]
        path = ctx.guidance_ckpt(method)
        mixer = load_mixer(path)[0] if path is not None else None
        rm = MixerRewardModel(bank, mixer, embs, meter=meter, device="cuda") if mixer is not None else None
        mname = method + tag
        new = []
        for prow, seed in jobs:
            pid, prompt = prow["prompt_id"], prow["prompt"]
            iid = f"{pid}__{mname}__s{seed:06d}"
            if iid in done:
                continue
            meter.reset()
            with meter.track():
                img = guided_sample(sampler, rm, prompt, seed, lam, cfg, grad_mode)
            x01 = to_01(img)
            with torch.no_grad():
                R = bank(x01, prompt).float().cpu()[0]
                gval = float(rm.mixer(R[None].cuda(), rm.embedding(prompt, 1))) if rm is not None else float("nan")
            out = ctx.samples(pid, mname, f"{seed:06d}.png")
            out.parent.mkdir(parents=True, exist_ok=True)
            save_image(x01, out)
            new.append({"image_id": iid, "prompt_id": pid, "split": "test" if args.tilt_prompts else args.split,
                        "method": mname, "seed": seed, "strength": lam, "strength_protocol": protocol,
                        "grad_mode": grad_mode, "mixer_ckpt": str(path) if path else "",
                        "image_path": str(out.relative_to(REPO_ROOT)).replace("\\", "/")
                        if out.is_relative_to(REPO_ROOT) else str(out),
                        "tilt_set": bool(args.tilt_prompts), "g_self": gval,
                        **{c: float(R[i]) for i, c in enumerate(SCORE_COLUMNS)}, **meter.snapshot()})
            if len(new) % 20 == 0:
                append_table(pd.DataFrame(new), part, key=["image_id"])
                done.update(r["image_id"] for r in new)
                new = []
        if new:
            append_table(pd.DataFrame(new), part, key=["image_id"])
            done.update(r["image_id"] for r in new)
        print(f"{mname}: lambda={lam} ({protocol}) done")
    print(f"merged {len(merge_parts(ctx))} rows; run record {rd}")


if __name__ == "__main__":
    main()
