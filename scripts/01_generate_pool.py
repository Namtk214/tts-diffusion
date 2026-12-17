"""Step 01 - unguided FLUX Flow Map pool (p_FM) + surrogate scores.

    python scripts/01_generate_pool.py --override configs/pilot.yaml --split all
    python scripts/01_generate_pool.py --kind reference --tilt_prompts --n_seeds 512   # E4
    python scripts/01_generate_pool.py --kind reference --split val --n_seeds 64       # lambda selection

Uses EXACTLY the sampler settings of every guided run with strength 0 (batched replica of
FMRG's step_size=0 path; parity is verified by 07_sanity.py, or pass --exact_fmrg_path).
Surrogates are scored on the float decoded image (same tensor path as guidance).
Each shard writes data/cache_parts/<kind>_<split>_<shard>.parquet; 02 merges them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch
from torchvision.utils import save_image

from martini_flux import SCORE_COLUMNS
from martini_flux.config import add_config_args, config_from_args, run_dir
from martini_flux.data.cache import image_id_for
from martini_flux.guidance.cost import CostMeter
from martini_flux.guidance.fmrg_bridge import (batch_noise, build_sampler, exact_unguided, fmrg_root,
                                               lora_dir, to_01, unguided_batch)
from martini_flux.guidance.surrogates import build_surrogates, surrogate_hash
from martini_flux.pipeline import Ctx, pool_seeds, strength_val_prompt_ids, tilt_prompt_ids
from martini_flux.utils import append_table, git_commit, save_run_record, sha256_file, sha256_text


def sampler_hash(cfg) -> str:
    return sha256_text(json.dumps({"generator": cfg["generator"], "sampler": cfg["sampler"]},
                                  sort_keys=True, default=str))[:16]


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--split", default="all", choices=["train", "val", "test", "all"])
    ap.add_argument("--kind", default="pool", choices=["pool", "reference"])
    ap.add_argument("--n_seeds", type=int, default=None, help="override seeds per prompt")
    ap.add_argument("--tilt_prompts", action="store_true", help="only the fixed E4 test subset")
    ap.add_argument("--strength_val_prompts", action="store_true", help="only the fixed val subset for lambda selection")
    ap.add_argument("--max_prompts", type=int, default=None)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--exact_fmrg_path", action="store_true", help="use FMRG sample_reward_guided(step=0), B=1")
    ap.add_argument("--save_latents", action="store_true")
    ap.add_argument("--no_score", action="store_true")
    args = ap.parse_args()
    cfg = config_from_args(args)
    ctx = Ctx(cfg)
    dcfg = cfg["data"]

    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    jobs = []   # (split, prompt row, seeds)
    tilt = set(tilt_prompt_ids(ctx)) if args.tilt_prompts else None
    sval = set(strength_val_prompt_ids(ctx)) if args.strength_val_prompts else None
    for s in splits:
        rows = ctx.prompts(s)
        if tilt is not None:
            rows = [r for r in rows if r["prompt_id"] in tilt]
        if sval is not None:
            rows = [r for r in rows if r["prompt_id"] in sval]
        if args.max_prompts:
            rows = rows[:args.max_prompts]
        if args.kind == "pool":
            seeds = pool_seeds(cfg, s) if args.n_seeds is None else list(range(args.n_seeds))
        else:
            off = int(dcfg["reference_seed_offset"])
            seeds = list(range(off, off + int(args.n_seeds or max(cfg["evaluation"]["tilt"]["pool_sizes"]))))
        jobs += [(s, r, seeds) for r in rows]
    jobs = jobs[args.shard::args.num_shards]
    if not jobs:
        raise SystemExit("nothing to do")

    device = "cuda"
    sampler = build_sampler(cfg, [r["prompt"] for _, r, _ in jobs], device)
    bank = None if args.no_score else build_surrogates(cfg, device)
    res, gs = int(cfg["generator"]["resolution"]), float(cfg["generator"]["flux_guidance_scale"])
    lora_file = lora_dir(cfg) / "pytorch_lora_weights.safetensors"
    meta = {"generator_id": f"{cfg['generator']['base_model_id']}@{cfg['generator'].get('base_model_revision')}",
            "flowmap_id": f"{cfg['generator']['flowmap_hf_repo']}:{sha256_file(lora_file)[:16]}",
            "fmrg_commit": git_commit(fmrg_root(cfg)), "sampler_hash": sampler_hash(cfg),
            "surrogate_hash": None if bank is None else surrogate_hash(cfg)}
    part = ctx.data_dir / "cache_parts" / f"{args.kind}_{args.split}_{args.shard}of{args.num_shards}.parquet"
    done = set(pd.read_parquet(part)["image_id"]) if part.exists() else set()
    meter = CostMeter()
    rd = save_run_record(run_dir(cfg, f"01_{args.kind}"), cfg, {"args": vars(args), **meta})

    for j, (split, prow, seeds) in enumerate(jobs):
        pid, prompt = prow["prompt_id"], prow["prompt"]
        todo = [s for s in seeds if image_id_for(pid, s, args.kind) not in done]
        rows = []
        for b in range(0, len(todo), args.batch if not args.exact_fmrg_path else 1):
            bs = todo[b:b + (args.batch if not args.exact_fmrg_path else 1)]
            z = batch_noise(bs, sampler, res)
            with meter.track():
                if args.exact_fmrg_path:
                    img = exact_unguided(sampler, prompt, z, cfg["sampler"], res, gs)
                else:
                    img = unguided_batch(sampler, prompt, z, cfg["sampler"], res, gs, meter)
                x01 = to_01(img)
                if bank is not None:
                    with torch.no_grad():
                        R = bank(x01, prompt).float().cpu().numpy()
            for k, seed in enumerate(bs):
                iid = image_id_for(pid, seed, args.kind)
                rel = Path(args.kind) / pid / f"{seed:06d}.png"
                out = ctx.data_dir / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                save_image(x01[k:k + 1], out)
                lat_rel = None
                if args.save_latents:
                    lat_rel = Path(args.kind) / pid / f"{seed:06d}_noise.pt"
                    torch.save(z[k].cpu(), ctx.data_dir / lat_rel)
                row = {"image_id": iid, "prompt_id": pid, "split": split, "kind": args.kind, "seed": seed,
                       "image_path": str(rel).replace("\\", "/"),
                       "latent_path": None if lat_rel is None else str(lat_rel).replace("\\", "/"),
                       "score_source": "float_decode", **meta}
                if bank is not None:
                    row.update({c: float(R[k, i]) for i, c in enumerate(SCORE_COLUMNS)})
                rows.append(row)
        if rows:
            append_table(pd.DataFrame(rows), part, key=["image_id"])
            done.update(r["image_id"] for r in rows)
        print(f"[{j + 1}/{len(jobs)}] {pid} +{len(rows)} images  ({meter.seconds:.0f}s total)")

    cost = {"step": f"pool_generation_{args.kind}", "split": args.split, "shard": args.shard,
            "n_images": len(done), **meter.snapshot()}
    append_table(pd.DataFrame([cost]), ctx.results("cost.csv"))
    print(json.dumps(cost, indent=2))
    print(f"run record: {rd}")


if __name__ == "__main__":
    main()
