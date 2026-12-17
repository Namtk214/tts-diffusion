"""Step 07 - P0 checks: sampler parity, unguided validity, gradient sanity, single-reward FMRG.

    python scripts/07_sanity.py --override configs/pilot.yaml [--methods B1 B4 O1]

1. parity  : batched p_FM replica == FMRG sample_reward_guided(step_size=0) (same noise)
2. validity: unguided images finite / non-degenerate, latency per image
3. gradient: grad_{z_t} g finite, non-zero, ascent direction (per mixer)
4. FMRG with ONE surrogate: reward increases with moderate strength, image stays valid
Writes results/sanity.json, results/sanity/*.png, cost rows in results/cost.csv.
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

from martini_flux.config import add_config_args, config_from_args, run_dir
from martini_flux.guidance.cost import CostMeter
from martini_flux.guidance.fmrg_bridge import (MixerRewardModel, batch_noise, build_sampler, exact_unguided,
                                               guided_sample, instrument_sampler, to_01, unguided_batch)
from martini_flux.guidance.sanity import gradient_sanity
from martini_flux.guidance.surrogates import build_surrogates
from martini_flux.mixers.base import build_mixer, load_mixer
from martini_flux.pipeline import Ctx
from martini_flux.utils import append_table, save_run_record, write_json


def emb_dict(ctx: Ctx, prompt_ids: list[str]) -> dict[str, torch.Tensor]:
    E = ctx.embeddings.get(prompt_ids)
    return {ctx.prompt_text[p]: torch.from_numpy(E[i]) for i, p in enumerate(prompt_ids)}


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--n_prompts", type=int, default=3)
    ap.add_argument("--methods", nargs="*", default=[])
    ap.add_argument("--single_index", type=int, default=0, help="surrogate for the P0 single-reward run")
    ap.add_argument("--strengths", nargs="*", type=float, default=[0.0, 1.0, 3.0])
    args = ap.parse_args()
    cfg = config_from_args(args)
    ctx = Ctx(cfg)
    out_dir = ctx.results("sanity")
    out_dir.mkdir(parents=True, exist_ok=True)
    pids = [r["prompt_id"] for r in ctx.prompts("val")[:args.n_prompts]]
    prompts = [ctx.prompt_text[p] for p in pids]
    res, gs = int(cfg["generator"]["resolution"]), float(cfg["generator"]["flux_guidance_scale"])
    sampler = build_sampler(cfg, prompts, "cuda")
    report: dict = {"prompts": prompts}

    # 1-2. parity + validity
    par = []
    for p in prompts:
        z = batch_noise([0, 1], sampler, res)
        m = CostMeter()
        with m.track():
            batched = unguided_batch(sampler, p, z, cfg["sampler"], res, gs, m).float()
        ref = torch.cat([exact_unguided(sampler, p, z[i:i + 1], cfg["sampler"], res, gs).float()
                         for i in range(2)])
        single = unguided_batch(sampler, p, z[:1], cfg["sampler"], res, gs).float()
        par.append({"prompt": p, "max_abs_diff_vs_fmrg": float((batched - ref).abs().max()),
                    "max_abs_diff_batch_vs_single": float((batched[:1] - single).abs().max()),
                    "finite": bool(torch.isfinite(batched).all()), "pixel_std": float(batched.std()),
                    "sec_per_image": m.seconds / 2, **m.snapshot("unguided_")})
        save_image(to_01(torch.cat([batched, ref])), out_dir / f"parity_{len(par)}.png", nrow=2)
    report["parity"] = par
    print(json.dumps(par, indent=2))

    # 3. gradient sanity
    bank = build_surrogates(cfg, "cuda")
    mean, std = ctx.score_mean_std()
    mixers = {f"single_{args.single_index}": build_mixer("single", index=args.single_index,
                                                          score_mean=mean, score_std=std)}
    for m in args.methods:
        path = ctx.guidance_ckpt(m)
        if path is not None and path.exists():
            mixers[m] = load_mixer(path)[0]
    embs = emb_dict(ctx, pids)
    grads = []
    for name, mx in mixers.items():
        rm = MixerRewardModel(bank, mx, embs, device="cuda")
        for p in prompts[:2]:
            r = gradient_sanity(sampler, rm, p, seed=0, cfg=cfg)
            r["mixer"] = name
            grads.append(r)
            print(f"grad sanity {name}: passed={r['passed']} |g|={r['grad_norm']:.3e} "
                  f"t={r['step_seconds']:.2f}s vram={r['peak_vram_gb']:.1f}GB")
    report["gradient"] = grads

    # 4. single-surrogate FMRG strength sweep
    meter = CostMeter()
    instrument_sampler(sampler, meter)
    rm = MixerRewardModel(bank, mixers[f"single_{args.single_index}"], embs, meter=meter, device="cuda")
    sweep = []
    for p in prompts:
        imgs = []
        for lam in args.strengths:
            meter.reset()
            with meter.track():
                img = guided_sample(sampler, rm if lam > 0 else None, p, seed=0, strength=lam, cfg=cfg)
            with torch.no_grad():
                g, R = rm.score(to_01(img), p)
            imgs.append(img.float())
            sweep.append({"prompt": p, "strength": lam, "g": float(g), "finite": bool(torch.isfinite(img).all()),
                          **{f"R_{i}": float(v) for i, v in enumerate(R[0])}, **meter.snapshot()})
        save_image(to_01(torch.cat(imgs)), out_dir / f"single_sweep_{len(sweep)}.png", nrow=len(imgs))
    report["single_reward_sweep"] = sweep
    print(pd.DataFrame(sweep)[["prompt", "strength", "g", "seconds", "peak_vram_gb"]].to_string(index=False))

    write_json(ctx.results("sanity.json"), report)
    append_table(pd.DataFrame([{"step": "sanity_guided", **s} for s in sweep]).drop(columns=["prompt"]),
                 ctx.results("cost.csv"))
    passed = all(g["passed"] for g in grads) and all(p["finite"] for p in par)
    print(f"P0 gradient/validity checks passed: {passed}")
    save_run_record(run_dir(cfg, "07_sanity"), cfg, {"passed": passed})


if __name__ == "__main__":
    main()
