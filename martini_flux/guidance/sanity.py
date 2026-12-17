"""Gradient sanity check for FMRG-J with a mixer reward (plan section 4.3).

For a fixed prompt/latent at an intermediate time t:
  z_t --flow-map look-ahead--> z_hat_1 --VAE decode--> x_hat --surrogates--> R --g--> r
checks: grad wrt z_t finite & non-zero; no NaN in decode / preprocessing; a small step
along +grad increases r (first-order agreement with the directional derivative);
reports wall time and peak VRAM of one forward+backward guidance step.
"""

from __future__ import annotations

import math

import torch

from .cost import CostMeter
from .fmrg_bridge import fmrg_time_schedule, initial_noise, latent_shape, to_01


def gradient_sanity(sampler, reward_model, prompt: str, seed: int, cfg, step_index: int = 1,
                    eps_list=(0.01, 0.03, 0.1)) -> dict:
    """eps is RELATIVE to ||z_t|| (latents are bf16: tiny absolute steps would round away)."""
    scfg, gen = cfg["sampler"], cfg["generator"]
    res, gs = int(gen["resolution"]), float(gen["flux_guidance_scale"])
    sampler.set_prompt_embeddings(prompt)
    pe, pp = sampler.cached_prompt_embeds, sampler.cached_pooled_prompt_embeds
    ts, actual = fmrg_time_schedule(sampler, int(scfg["num_steps"]), int(scfg["early_stop"]), res)
    step_index = min(step_index, actual - 1)
    z = initial_noise(seed, latent_shape(sampler, res), sampler.device, sampler.dtype)
    with torch.no_grad():
        for i in range(step_index):                      # unguided steps up to t_{step_index}
            tc, tn = ts[i], ts[i + 1]
            u = sampler.predict_vector(z, tc.item(), prompt_embeds=pe, pooled_prompt_embeds=pp,
                                       guidance_scale=gs, t_next=0.0)
            z = (z - (tc - tn) * u).to(sampler.dtype)
    t = ts[step_index].item()

    def reward_at(zz: torch.Tensor, need_grad: bool):
        with torch.set_grad_enabled(need_grad):
            u = sampler.predict_vector(zz, t, prompt_embeds=pe, pooled_prompt_embeds=pp,
                                       guidance_scale=gs, t_next=0.0)
            img = sampler.decode(zz - t * u)
            g, R = reward_model.score(to_01(img), prompt)
            return g.sum(), R, img

    meter = CostMeter()
    if cfg["fmrg"].get("grad_checkpointing", True):
        sampler.pipeline.transformer.enable_gradient_checkpointing()
    zt = z.detach().clone().requires_grad_(True)
    with meter.track():
        r0, R0, img0 = reward_at(zt, True)
        r0.backward()
        grad = zt.grad.detach().float()
    if cfg["fmrg"].get("grad_checkpointing", True):
        sampler.pipeline.transformer.disable_gradient_checkpointing()
    gnorm = float(grad.norm())
    out = {"prompt": prompt, "seed": seed, "t": t, "r0": float(r0),
           "R0": [float(x) for x in R0[0]], "grad_norm": gnorm,
           "grad_finite": bool(torch.isfinite(grad).all()),
           "image_finite": bool(torch.isfinite(img0).all()),
           "scores_finite": bool(torch.isfinite(R0).all()),
           "step_seconds": meter.seconds, "peak_vram_gb": meter.peak_vram_gb}
    direction = grad / (gnorm + 1e-12)
    znorm = float(zt.detach().float().norm())
    checks = []
    for eps_rel in eps_list:
        eps = eps_rel * znorm
        z_plus = (zt.detach().float() + eps * direction).to(sampler.dtype)
        z_minus = (zt.detach().float() - eps * direction).to(sampler.dtype)
        eps_eff = float((z_plus.float() - z_minus.float()).norm()) / 2   # after bf16 rounding
        rp = float(reward_at(z_plus, False)[0])
        rm = float(reward_at(z_minus, False)[0])
        fd = (rp - rm) / (2 * eps_eff) if eps_eff > 0 else math.nan
        checks.append({"eps_rel": eps_rel, "eps_effective": eps_eff, "r_plus": rp, "r_minus": rm, "increase": rp > float(r0),
                       "fd_directional": fd, "grad_norm": gnorm,
                       "fd_over_grad": fd / gnorm if gnorm > 0 else math.nan})
    out["directional_checks"] = checks
    out["passed"] = bool(out["grad_finite"] and out["image_finite"] and out["scores_finite"]
                         and gnorm > 0 and any(c["increase"] for c in checks))
    return out
