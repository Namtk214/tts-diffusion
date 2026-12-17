"""Mixer implementations (B1-B5, O1, O2) + registry and (de)serialization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

N_SURR = 4
_ACT = {"tanh": nn.Tanh, "silu": nn.SiLU, "relu": nn.ReLU, "gelu": nn.GELU}


def _mlp(d_in: int, hidden: list[int], act: str, d_out: int = 1) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = d_in
    for h in hidden:
        layers += [nn.Linear(d, h), _ACT[act]()]
        d = h
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


class RewardMixer(nn.Module):
    family = "base"
    uses_prompt = False

    def __init__(self, score_mean=None, score_std=None, **kwargs: Any):
        super().__init__()
        mean = torch.zeros(N_SURR) if score_mean is None else torch.as_tensor(score_mean, dtype=torch.float32)
        std = torch.ones(N_SURR) if score_std is None else torch.as_tensor(score_std, dtype=torch.float32)
        self.register_buffer("score_mean", mean.clone())
        self.register_buffer("score_std", std.clone())
        self.register_buffer("score_scale", torch.ones(()))   # output calibration (preference runs)
        self.register_buffer("score_shift", torch.zeros(()))
        self.hparams: dict[str, Any] = dict(kwargs)

    # -- interface ---------------------------------------------------------
    def normalize(self, r_raw: torch.Tensor) -> torch.Tensor:
        return (r_raw - self.score_mean) / self.score_std

    def core(self, z: torch.Tensor, e: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (g [...], penalty scalar)."""
        raise NotImplementedError

    def forward(self, r_raw: torch.Tensor, e: torch.Tensor | None = None) -> torch.Tensor:
        g, _ = self.core(self.normalize(r_raw), e)
        return g * self.score_scale + self.score_shift

    def forward_with_penalty(self, r_raw: torch.Tensor, e: torch.Tensor | None = None):
        g, pen = self.core(self.normalize(r_raw), e)
        return g * self.score_scale + self.score_shift, pen

    def describe(self) -> dict:
        return {"family": self.family, "uses_prompt": self.uses_prompt,
                "n_params": sum(p.numel() for p in self.parameters() if p.requires_grad),
                **self.hparams}


def _zero_pen(z: torch.Tensor) -> torch.Tensor:
    return z.new_zeros(())


class NoneMixer(RewardMixer):
    """B0: no reward (FMRG strength forced to 0)."""
    family = "none"

    def core(self, z, e):
        return z.new_zeros(z.shape[:-1]), _zero_pen(z)


class LinearMixer(RewardMixer):
    """B4 (and B1 with a one-hot mask): w^T z(R) + b."""
    family = "linear"

    def __init__(self, mask=None, **kw):
        super().__init__(mask=None if mask is None else list(map(float, mask)), **kw)
        m = torch.ones(N_SURR) if mask is None else torch.as_tensor(mask, dtype=torch.float32)
        self.register_buffer("mask", m)
        self.w = nn.Parameter(m.clone() / m.sum())
        self.b = nn.Parameter(torch.zeros(()))

    def core(self, z, e):
        return (z * (self.w * self.mask)).sum(-1) + self.b, _zero_pen(z)

    def set_weights(self, w, b: float = 0.0) -> None:
        with torch.no_grad():
            self.w.copy_(torch.as_tensor(w, dtype=torch.float32))
            self.b.fill_(float(b))


class SingleMixer(LinearMixer):
    """B1: one surrogate (index chosen on validation) with affine unit calibration."""
    family = "single"

    def __init__(self, index: int = 0, **kw):
        mask = [1.0 if i == index else 0.0 for i in range(N_SURR)]
        super().__init__(mask=mask, **kw)
        self.hparams["index"] = int(index)
        self.hparams.pop("mask", None)


class UniformMixer(RewardMixer):
    """B3: fixed uniform average of normalized scores.  Only a scalar unit calibration
    (scale, bias) may be fitted; the guidance DIRECTION is untrained."""
    family = "uniform"

    def __init__(self, **kw):
        super().__init__(**kw)
        self.scale = nn.Parameter(torch.ones(()))
        self.b = nn.Parameter(torch.zeros(()))

    def core(self, z, e):
        return self.scale * z.mean(-1) + self.b, _zero_pen(z)


class CalibratedSingleMixer(RewardMixer):
    """B2: nonlinear 1-D calibration of a single surrogate (same oracle budget)."""
    family = "calibrated_single"

    def __init__(self, index: int = 0, hidden=(32, 32), activation: str = "tanh", **kw):
        super().__init__(index=int(index), hidden=list(hidden), activation=activation, **kw)
        self.index = int(index)
        self.net = _mlp(1, list(hidden), activation)

    def core(self, z, e):
        return self.net(z[..., self.index:self.index + 1]).squeeze(-1), _zero_pen(z)


class MLPMixer(RewardMixer):
    """B5: MARTINI MLP 4 -> 64 -> 64 -> 1, Tanh."""
    family = "mlp"

    def __init__(self, hidden=(64, 64), activation: str = "tanh", **kw):
        super().__init__(hidden=list(hidden), activation=activation, **kw)
        self.net = _mlp(N_SURR, list(hidden), activation)

    def core(self, z, e):
        return self.net(z).squeeze(-1), _zero_pen(z)


class PromptGateMixer(RewardMixer):
    """O1: w(c) = w0 + A tanh(B h_c),  h_c = P(e(c));  g = w(c)^T z(R) + b0 [+ v^T h_c].

    A is zero-initialised, so at init the mixer equals the global linear model
    (w0, b0) -- typically warm-started from a fitted B4.  Negative weights allowed.
    """
    family = "prompt_gate"
    uses_prompt = True

    def __init__(self, emb_dim: int, d_proj: int = 64, rank: int = 8, prompt_bias: bool = False, **kw):
        super().__init__(emb_dim=int(emb_dim), d_proj=int(d_proj), rank=int(rank),
                         prompt_bias=bool(prompt_bias), **kw)
        self.proj = nn.Sequential(nn.LayerNorm(emb_dim), nn.Linear(emb_dim, d_proj))
        self.B = nn.Linear(d_proj, rank)
        self.A = nn.Parameter(torch.zeros(N_SURR, rank))
        self.w0 = nn.Parameter(torch.full((N_SURR,), 1.0 / N_SURR))
        self.b0 = nn.Parameter(torch.zeros(()))
        self.v = nn.Linear(d_proj, 1, bias=False) if prompt_bias else None
        if self.v is not None:
            nn.init.zeros_(self.v.weight)

    def prompt_features(self, e: torch.Tensor) -> torch.Tensor:
        return self.proj(e)

    def weights(self, h: torch.Tensor) -> torch.Tensor:
        return self.w0 + torch.tanh(self.B(h)) @ self.A.T          # [B, 4]

    def gate(self, z: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        w = self.weights(h)
        if z.dim() == 3:                                              # [M, K, 4] rankings
            w = w.unsqueeze(1)
        g = (w * z).sum(-1) + self.b0
        if self.v is not None:
            bias = self.v(h).squeeze(-1)
            g = g + (bias.unsqueeze(1) if z.dim() == 3 else bias)
        return g

    def core(self, z, e):
        if e is None:
            raise ValueError(f"{self.family} needs prompt embeddings")
        h = self.prompt_features(e)
        return self.gate(z, h), _zero_pen(z)

    def init_from_linear(self, w, b: float) -> None:
        with torch.no_grad():
            self.w0.copy_(torch.as_tensor(w, dtype=torch.float32))
            self.b0.fill_(float(b))


class PromptResidualMixer(PromptGateMixer):
    """O2: g = g_gate(R, c) + alpha * f([z(R); h_c]),  f: (4+d)->128->64->1 SiLU.
    alpha starts near 0; mean((alpha f)^2) is returned as a penalty."""
    family = "prompt_residual"

    def __init__(self, emb_dim: int, d_proj: int = 64, rank: int = 8, prompt_bias: bool = False,
                 hidden=(128, 64), activation: str = "silu", alpha_init: float = 1e-2,
                 residual_l2: float = 1e-2, **kw):
        super().__init__(emb_dim=emb_dim, d_proj=d_proj, rank=rank, prompt_bias=prompt_bias,
                         hidden=list(hidden), activation=activation, alpha_init=float(alpha_init),
                         residual_l2=float(residual_l2), **kw)
        self.f = _mlp(N_SURR + d_proj, list(hidden), activation)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))
        self.residual_l2 = float(residual_l2)

    def core(self, z, e):
        if e is None:
            raise ValueError(f"{self.family} needs prompt embeddings")
        h = self.prompt_features(e)
        g = self.gate(z, h)
        hh = h.unsqueeze(1).expand(*z.shape[:-1], h.shape[-1]) if z.dim() == 3 else h
        res = self.alpha * self.f(torch.cat([z, hh], dim=-1)).squeeze(-1)
        return g + res, self.residual_l2 * (res ** 2).mean()

    def load_gate_state(self, gate: PromptGateMixer) -> None:
        own = self.state_dict()
        for k, v in gate.state_dict().items():
            if k in own and own[k].shape == v.shape:
                own[k] = v.clone()
        self.load_state_dict(own)


MIXER_FAMILIES = {
    "none": NoneMixer,
    "single": SingleMixer,
    "uniform": UniformMixer,
    "calibrated_single": CalibratedSingleMixer,
    "linear": LinearMixer,
    "mlp": MLPMixer,
    "prompt_gate": PromptGateMixer,
    "prompt_residual": PromptResidualMixer,
}


def build_mixer(family: str, score_mean=None, score_std=None, emb_dim: int | None = None,
                **hparams: Any) -> RewardMixer:
    cls = MIXER_FAMILIES[family]
    if cls.uses_prompt:
        if not emb_dim:
            raise ValueError(f"{family} requires emb_dim")
        hparams["emb_dim"] = emb_dim
    return cls(score_mean=score_mean, score_std=score_std, **hparams)


def save_mixer(mixer: RewardMixer, path: str | Path, meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"family": mixer.family, "hparams": mixer.hparams, "state_dict": mixer.state_dict(),
                "meta": meta or {}}, path)


def load_mixer(path: str | Path, map_location: str | torch.device = "cpu") -> tuple[RewardMixer, dict]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    hp = dict(ckpt["hparams"])
    cls = MIXER_FAMILIES[ckpt["family"]]
    hp.pop("mask", None) if cls is not LinearMixer else None
    mixer = cls(**hp)
    mixer.load_state_dict(ckpt["state_dict"])
    mixer.eval()
    return mixer, ckpt.get("meta", {})
