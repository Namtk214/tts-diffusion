"""Bridge to the official FMRG code (github.com/jrrhuang/fmrg), used UNMODIFIED.

* ``import_fmrg``         adds the FMRG clone to sys.path, applies its ImageReward shim
* ``build_sampler``       FluxFlowMapSampler (FLUX.1-dev + FlowMap LoRA, frozen)
* ``MixerRewardModel``    drop-in replacement of FMRG ``RewardEnsemble``:
                          __call__(image_01, prompt) -> (loss = -g(R(x,c), e(c)), info)
* ``initial_noise``       device-independent matched noise for every method
* ``unguided_batch``      batched replica of FMRG's step_size=0 path (p_FM), parity-checked
                          against ``sample_reward_guided(step_size=0)`` by scripts/07
* ``guided_sample``       one FMRG trajectory with the configured (primary) mode
"""

from __future__ import annotations

import importlib
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..config import REPO_ROOT, Config
from ..utils import git_commit
from .cost import CostMeter

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def fmrg_root(cfg: Config) -> Path:
    root = Path(cfg["generator"]["fmrg_root"])
    return root if root.is_absolute() else (REPO_ROOT / root)


def import_fmrg(cfg: Config):
    """Import FMRG's reward sampler module (after the ImageReward compat shim)."""
    root = fmrg_root(cfg)
    if not (root / "fluxfm_sampler_reward.py").exists():
        raise FileNotFoundError(f"FMRG clone not found at {root}. Run scripts/setup_server.sh "
                                f"or set FMRG_ROOT.")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    commit = git_commit(root)
    expected = cfg["generator"].get("fmrg_commit_expected")
    if expected and commit and commit != expected:
        warnings.warn(f"FMRG commit {commit} != expected {expected}; record it and re-validate "
                      f"sampler parity / gradients before collecting data.")
    importlib.import_module("imagereward_compat")
    return importlib.import_module("fluxfm_sampler_reward")


def lora_dir(cfg: Config) -> Path:
    p = Path(cfg["generator"]["flowmap_lora_dir"])
    return p if p.is_absolute() else (REPO_ROOT / p)


def build_sampler(cfg: Config, prompts: list[str], device: str = "cuda"):
    mod = import_fmrg(cfg)
    ld = lora_dir(cfg)
    if not (ld / "pytorch_lora_weights.safetensors").exists():
        raise FileNotFoundError(f"FlowMap LoRA not found in {ld} (run FMRG checkpoints_download.sh)")
    if int(cfg["generator"]["resolution"]) == 512 and "512" not in ld.name:
        warnings.warn("resolution 512 but LoRA dir name lacks '512' -- FMRG uses the 512-res "
                      "LoRA for reward guidance; double-check the checkpoint.")
    gen = cfg["generator"]
    sampler = mod.FluxFlowMapSampler(
        model_id=gen["base_model_id"], lora_path=str(ld), device=device,
        dtype=_DTYPES[gen.get("dtype", "bfloat16")],
        prompt=prompts[0], additional_prompts=prompts[1:] if len(prompts) > 1 else None)
    return sampler


# ----------------------------------------------------------------------------- noise
def latent_shape(sampler, resolution: int, batch: int = 1) -> tuple[int, ...]:
    vsf = sampler.vae_scale_factor
    return (batch, 16, resolution // vsf, resolution // vsf)


def initial_noise(seed: int, shape: tuple[int, ...], device, dtype) -> torch.Tensor:
    """Matched initial noise: drawn on CPU in fp32 from `seed`, identical on any GPU."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn(shape, generator=g, dtype=torch.float32).to(device=device, dtype=dtype)


def batch_noise(seeds: list[int], sampler, resolution: int) -> torch.Tensor:
    shp = latent_shape(sampler, resolution, 1)
    return torch.cat([initial_noise(s, shp, sampler.device, sampler.dtype) for s in seeds], 0)


# ----------------------------------------------------------------------------- schedule
def fmrg_time_schedule(sampler, num_steps: int, early_stop: int, resolution: int):
    """Exact copy of the schedule in FluxFlowMapSampler.sample_reward_guided."""
    mod = sys.modules["fluxfm_sampler_reward"]
    calculate_shift, retrieve_timesteps = mod.calculate_shift, mod.retrieve_timesteps
    vsf = sampler.vae_scale_factor
    lh = 2 * (int(resolution) // (vsf * 2))
    seq = (lh // 2) * (lh // 2)
    sc = sampler.pipeline.scheduler.config
    mu = calculate_shift(seq, sc.get("base_image_seq_len", 256), sc.get("max_image_seq_len", 4096),
                         sc.get("base_shift", 0.5), sc.get("max_shift", 1.15))
    sigmas = np.linspace(1.0, 1 / num_steps, num_steps)
    timesteps, _ = retrieve_timesteps(sampler.pipeline.scheduler, num_steps, sampler.device,
                                      sigmas=sigmas, mu=mu)
    ts = torch.cat([timesteps / 1000.0, torch.zeros(1, device=sampler.device)])
    n_keep = early_stop if (0 < early_stop < num_steps) else num_steps
    if n_keep < num_steps:
        ts = torch.cat([ts[:n_keep], torch.tensor([0.0], device=sampler.device)])
    return ts, n_keep


@torch.no_grad()
def unguided_batch(sampler, prompt: str, latents: torch.Tensor, scfg: dict, resolution: int,
                   guidance_scale: float, meter: CostMeter | None = None) -> torch.Tensor:
    """Batched replica of sample_reward_guided(step_size=0); returns images in [-1, 1]."""
    sampler.set_prompt_embeddings(prompt)
    B = latents.shape[0]
    pe = sampler.cached_prompt_embeds.expand(B, -1, -1)
    pp = sampler.cached_pooled_prompt_embeds.expand(B, -1)
    num_steps, early_stop = int(scfg["num_steps"]), int(scfg["early_stop"])
    unguided_steps, mode = int(scfg["unguided_steps"]), scfg["sample_mode"]
    ts, actual = fmrg_time_schedule(sampler, num_steps, early_stop, resolution)

    def pv(z, tc, tn):
        if meter:
            meter.count("transformer_fwd", B)
        return sampler.predict_vector(z, tc, prompt_embeds=pe, pooled_prompt_embeds=pp,
                                      guidance_scale=guidance_scale, t_next=tn)

    z = latents.to(sampler.dtype)
    z_before_last, t_before_last, t_next = None, None, ts[0]
    for i in range(actual):
        t_cur, t_next = ts[i], ts[i + 1]
        dt = t_cur - t_next
        if unguided_steps > 1 and i == actual - 1:
            z_before_last, t_before_last = z.clone(), t_cur.item()
            break
        tn = 0.0 if mode == "flow_map1" else (t_next.item() if mode == "flow_map2" else t_cur.item())
        u = pv(z, t_cur.item(), tn)
        z = (z - dt * u).to(sampler.dtype)
    if early_stop > 0:
        if unguided_steps > 1 and z_before_last is not None:
            z = z_before_last
            dt_ug = t_before_last / unguided_steps
            for k in range(unguided_steps - 1):
                tc = t_before_last - k * dt_ug
                z = z - dt_ug * pv(z, tc, tc - dt_ug)
            t_remain = dt_ug
        else:
            t_remain = t_next.item()
        z0 = z - t_remain * pv(z, t_remain, 0.0)
    else:
        z0 = z
    if meter:
        meter.count("vae_decode", B)
    return sampler.decode(z0)


def exact_unguided(sampler, prompt: str, latent: torch.Tensor, scfg: dict, resolution: int,
                   guidance_scale: float) -> torch.Tensor:
    """The reference p_FM path: FMRG's own sampler with step_size = 0."""
    sampler.set_prompt_embeddings(prompt)
    return sampler.sample_reward_guided(
        reward_model=None, num_steps=int(scfg["num_steps"]), guidance_scale=guidance_scale,
        step_size=0.0, img_shape=(resolution, resolution), latent=latent.clone(),
        grad_mode="euc", sample_mode=scfg["sample_mode"], early_stop=int(scfg["early_stop"]),
        noise_mode=scfg.get("noise_mode", "deterministic"), enable_callback=False,
        warmup_steps=0, warmup_particles=1, unguided_steps=int(scfg["unguided_steps"]))


# ----------------------------------------------------------------------------- reward adapter
class MixerRewardModel:
    """FMRG-compatible reward: loss = -g(R(x, c), e(c)) (lower = better, as in FMRG)."""

    def __init__(self, surrogates, mixer, prompt_embeddings: dict[str, torch.Tensor] | None,
                 meter: CostMeter | None = None, device: str | torch.device = "cuda"):
        self.surrogates = surrogates
        self.mixer = mixer.to(device).eval()
        for p in self.mixer.parameters():
            p.requires_grad_(False)
        self.emb = prompt_embeddings or {}
        self.meter = meter
        self.device = device
        self.last_info: dict[str, Any] = {}

    def embedding(self, prompt: str, batch: int) -> torch.Tensor | None:
        if not self.mixer.uses_prompt:
            return None
        if prompt not in self.emb:
            raise KeyError(f"no frozen prompt embedding for prompt '{prompt[:60]}'")
        return self.emb[prompt].to(self.device, torch.float32).view(1, -1).expand(batch, -1)

    def score(self, image_01: torch.Tensor, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        R = self.surrogates(image_01, [prompt] * image_01.shape[0])
        g = self.mixer(R, self.embedding(prompt, image_01.shape[0]))
        return g, R

    def __call__(self, image_01: torch.Tensor, prompt: str):
        if self.meter:
            self.meter.count("reward_eval", image_01.shape[0])
            if torch.is_grad_enabled():
                self.meter.count("reward_backward_graph", image_01.shape[0])
        g, R = self.score(image_01.float(), prompt)
        loss = -g.mean()
        info = {n: float(R[:, i].detach().mean()) for i, n in enumerate(self.surrogates.names)}
        info["g"] = float(g.detach().mean())
        info["total"] = float(loss.detach())
        self.last_info = info
        return loss, info


def instrument_sampler(sampler, meter: CostMeter) -> None:
    """Count transformer forwards / VAE decodes made inside FMRG (instance-level wrap)."""
    if getattr(sampler, "_martini_instrumented", False):
        sampler._martini_meter = meter
        return
    sampler._martini_meter = meter
    pv, dec = sampler.predict_vector, sampler.decode

    def predict_vector(z, *a, **k):
        m = sampler._martini_meter
        m.count("transformer_fwd", z.shape[0])
        if torch.is_grad_enabled() and z.requires_grad:
            m.count("transformer_fwd_with_grad", z.shape[0])
        return pv(z, *a, **k)

    def decode(z):
        m = sampler._martini_meter
        m.count("vae_decode", z.shape[0])
        return dec(z)

    sampler.predict_vector = predict_vector
    sampler.decode = decode
    sampler._martini_instrumented = True


def guided_sample(sampler, reward_model: MixerRewardModel | None, prompt: str, seed: int,
                  strength: float, cfg: Config, grad_mode: str | None = None) -> torch.Tensor:
    """One FMRG trajectory from matched noise.  strength == 0 -> unguided p_FM path."""
    scfg, fcfg, gen = cfg["sampler"], cfg["fmrg"], cfg["generator"]
    res = int(gen["resolution"])
    sampler.set_prompt_embeddings(prompt)
    latent = initial_noise(seed, latent_shape(sampler, res), sampler.device, sampler.dtype)
    if strength > 0 and reward_model is None:
        raise ValueError("strength > 0 requires a reward model")
    return sampler.sample_reward_guided(
        reward_model=reward_model, num_steps=int(scfg["num_steps"]),
        guidance_scale=float(gen["flux_guidance_scale"]), step_size=float(strength),
        img_shape=(res, res), latent=latent, grad_mode=grad_mode or fcfg["primary_mode"],
        sample_mode=scfg["sample_mode"], seed=int(seed),
        num_optim_iters=int(fcfg["num_optim_iters"]), lmbda=float(fcfg["lmbda_text_reg"]),
        use_adam=bool(fcfg["use_adam"]), early_stop=int(scfg["early_stop"]),
        noise_mode=scfg.get("noise_mode", "deterministic"),
        grad_norm_mode=fcfg.get("grad_norm_mode", "none"), enable_callback=False,
        grad_checkpointing=bool(fcfg.get("grad_checkpointing", True)),
        warmup_steps=int(scfg.get("warmup_steps", 0)),
        warmup_particles=int(scfg.get("warmup_particles", 1)),
        unguided_steps=int(scfg["unguided_steps"]))


def to_01(img_pm1: torch.Tensor) -> torch.Tensor:
    return ((img_pm1.float() + 1) / 2).clamp(0, 1)
