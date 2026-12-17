"""Fitting reward mixers on cached scores (FLUX is never back-propagated here).

* value regime      : ridge (closed form) for linear / single / uniform, full-batch Adam otherwise
* preference regime : full-batch Adam on Plackett-Luce NLL (+ L2 via Adam weight decay)

Hyper-parameters and the surrogate index of B1/B2 are selected on VALIDATION prompts.
"""

from __future__ import annotations

import copy
import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch

from ..data.datasets import PrefData, ValueData
from ..mixers.base import (N_SURR, LinearMixer, PromptGateMixer, PromptResidualMixer, RewardMixer,
                           build_mixer)
from .losses import mse_loss, plackett_luce_nll


@dataclass
class FitResult:
    mixer: RewardMixer
    val_loss: float
    train_loss: float
    hparams: dict
    history: list[dict] = field(default_factory=list)
    selection: list[dict] = field(default_factory=list)   # all candidates tried on val


# ----------------------------------------------------------------------------- losses
def regime_loss(mixer: RewardMixer, data, regime: str, with_penalty: bool = True) -> torch.Tensor:
    E = data.E if mixer.uses_prompt else None
    if regime == "value":
        pred, pen = mixer.forward_with_penalty(data.R, E)
        loss = mse_loss(pred, data.y)
    elif regime == "preference":
        u, pen = mixer.forward_with_penalty(data.R, E)
        loss = plackett_luce_nll(u)
    else:
        raise ValueError(regime)
    return loss + pen if with_penalty else loss


@torch.no_grad()
def eval_loss(mixer: RewardMixer, data, regime: str) -> float:
    mixer.eval()
    return float(regime_loss(mixer, data, regime, with_penalty=False))


# ----------------------------------------------------------------------------- ridge
def ridge_fit(Z: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """min ||Zw + b - y||^2 / n + alpha ||w||^2 ; intercept unpenalized."""
    zm, ym = Z.mean(0), y.mean()
    Zc, yc = Z - zm, y - ym
    n, d = Zc.shape
    A = Zc.T @ Zc / n + alpha * np.eye(d)
    w = np.linalg.solve(A, Zc.T @ yc / n)
    return w, float(ym - zm @ w)


def _fit_linear_value(mixer: LinearMixer, train: ValueData, val: ValueData, alphas: list[float]
                      ) -> FitResult:
    mask = mixer.mask.numpy().astype(bool)
    Ztr = mixer.normalize(train.R).numpy()[:, mask]
    ytr = train.y.numpy()
    sel = []
    best = None
    for a in alphas:
        w_act, b = ridge_fit(Ztr, ytr, a)
        w = np.zeros(N_SURR)
        w[mask] = w_act
        mixer.set_weights(w, b)
        vl, tl = eval_loss(mixer, val, "value"), eval_loss(mixer, train, "value")
        sel.append({"ridge_alpha": a, "val_loss": vl, "train_loss": tl})
        if best is None or vl < best[0]:
            best = (vl, tl, a, w.copy(), b)
    vl, tl, a, w, b = best
    mixer.set_weights(w, b)
    return FitResult(mixer, vl, tl, {"ridge_alpha": a}, selection=sel)


def _fit_uniform_value(mixer, train: ValueData, val: ValueData) -> FitResult:
    m = mixer.normalize(train.R).mean(-1).numpy()[:, None]
    w, b = ridge_fit(m, train.y.numpy(), 0.0)
    with torch.no_grad():
        mixer.scale.fill_(float(w[0]))
        mixer.b.fill_(b)
    return FitResult(mixer, eval_loss(mixer, val, "value"), eval_loss(mixer, train, "value"), {})


# ----------------------------------------------------------------------------- Adam
def train_adam(mixer: RewardMixer, train, val, regime: str, lr: float = 3e-3,
               weight_decay: float = 1e-3, max_epochs: int = 3000, patience: int = 200,
               params: list[torch.nn.Parameter] | None = None, log_every: int = 50) -> FitResult:
    """Full-batch Adam (coupled L2 weight decay as in torch.optim.Adam), early stopping
    on validation loss; the best-val state is restored."""
    params = params if params is not None else [p for p in mixer.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    best_state, best_val, best_ep, best_train = copy.deepcopy(mixer.state_dict()), math.inf, -1, math.inf
    history = []
    for ep in range(max_epochs):
        mixer.train()
        opt.zero_grad(set_to_none=True)
        loss = regime_loss(mixer, train, regime)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite train loss at epoch {ep}")
        loss.backward()
        opt.step()
        vl = eval_loss(mixer, val, regime)
        if vl < best_val - 1e-7:
            best_val, best_ep, best_train = vl, ep, float(loss.detach())
            best_state = copy.deepcopy(mixer.state_dict())
        if ep % log_every == 0:
            history.append({"epoch": ep, "train_loss": float(loss.detach()), "val_loss": vl})
        if ep - best_ep > patience:
            break
    mixer.load_state_dict(best_state)
    mixer.eval()
    return FitResult(mixer, best_val, eval_loss(mixer, train, regime), {"best_epoch": best_ep},
                     history)


# ----------------------------------------------------------------------------- calibration
@torch.no_grad()
def calibrate_preference_scale(mixer: RewardMixer, mode: str, sigma: float | None = None,
                               val_value: ValueData | None = None) -> dict:
    """PL utilities are identified only up to the noise scale.  With oracle+Gumbel(sigma)
    rankings the PL-optimal utilities are z/sigma, so score_scale = sigma maps them back
    to oracle z-units (needed for the beta=1 tilt and oracle-free lambda selection).
    'val_affine' fits a*u+b on VALIDATION oracle scores (real-annotator rankings)."""
    if mode == "none":
        return {"calibration": "none"}
    if mode == "gumbel_sigma":
        mixer.score_scale.fill_(float(sigma))
        return {"calibration": "gumbel_sigma", "score_scale": float(sigma)}
    if mode == "val_affine":
        if val_value is None:
            raise ValueError("val_affine calibration needs numeric validation labels")
        mixer.score_scale.fill_(1.0)
        mixer.score_shift.fill_(0.0)
        u = mixer(val_value.R, val_value.E if mixer.uses_prompt else None).numpy()[:, None]
        w, b = ridge_fit(u, val_value.y.numpy(), 0.0)
        mixer.score_scale.fill_(float(w[0]))
        mixer.score_shift.fill_(b)
        return {"calibration": "val_affine", "score_scale": float(w[0]), "score_shift": b}
    raise ValueError(mode)


# ----------------------------------------------------------------------------- orchestration
def _expand_grid(base: dict, search: dict | None) -> list[dict]:
    if not search:
        return [dict(base)]
    keys = list(search)
    out = []
    for vals in itertools.product(*[search[k] for k in keys]):
        d = dict(base)
        d.update(dict(zip(keys, vals)))
        out.append(d)
    return out


def fit_family(family: str, regime: str, train, val, score_mean, score_std, mcfg: dict,
               seed: int = 0, emb_dim: int | None = None,
               init_linear: tuple[np.ndarray, float] | None = None,
               init_gate: PromptGateMixer | None = None) -> FitResult:
    """Fit one mixer family on one oracle budget; select hparams / index on val."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    lr, wd = float(mcfg["adam_lr"]), float(mcfg["weight_decay"])
    max_ep, pat = int(mcfg["max_epochs"]), int(mcfg["patience"])
    alphas = [float(a) for a in mcfg.get("ridge_alphas", [1e-3])]
    common = dict(score_mean=score_mean, score_std=score_std)

    def adam(m: RewardMixer) -> FitResult:
        return train_adam(m, train, val, regime, lr, wd, max_ep, pat)

    if family == "none":
        m = build_mixer("none", **common)
        return FitResult(m, float("nan"), float("nan"), {})

    if family in ("single", "calibrated_single"):
        sel, best = [], None
        for k in range(N_SURR):
            torch.manual_seed(seed)
            if family == "single":
                m = build_mixer("single", index=k, **common)
                if regime == "value":
                    r = _fit_linear_value(m, train, val, alphas)
                else:
                    r = train_adam(m, train, val, regime, lr, 0.0, max_ep, pat)
            else:
                hp = mcfg.get("calibrated_single", {})
                m = build_mixer("calibrated_single", index=k, hidden=hp.get("hidden", [32, 32]),
                                activation=hp.get("activation", "tanh"), **common)
                r = adam(m)
            sel.append({"index": k, "val_loss": r.val_loss, "train_loss": r.train_loss})
            if best is None or r.val_loss < best.val_loss:
                best = r
        best.selection = sel
        best.hparams = {**best.hparams, "index": best.mixer.hparams["index"]}
        return best

    if family == "uniform":
        m = build_mixer("uniform", **common)
        if regime == "value":
            return _fit_uniform_value(m, train, val)
        with torch.no_grad():
            m.b.requires_grad_(False)
        return train_adam(m, train, val, regime, lr, 0.0, max_ep, pat, params=[m.scale])

    if family == "linear":
        m = build_mixer("linear", **common)
        if regime == "value":
            return _fit_linear_value(m, train, val, alphas)
        return adam(m)

    if family == "mlp":
        hp = mcfg.get("mlp", {})
        m = build_mixer("mlp", hidden=hp.get("hidden", [64, 64]),
                        activation=hp.get("activation", "tanh"), **common)
        return adam(m)

    if family in ("prompt_gate", "prompt_residual"):
        key = family
        hp_cfg = dict(mcfg.get(key, {}))
        search = hp_cfg.pop("search", None)
        gate_cfg = mcfg.get("prompt_gate", {})
        base = {"d_proj": gate_cfg.get("d_proj", 64), "rank": gate_cfg.get("rank", 8),
                "prompt_bias": gate_cfg.get("prompt_bias", False)}
        if family == "prompt_residual":
            base.update({k: hp_cfg[k] for k in ("hidden", "activation", "alpha_init", "residual_l2")
                         if k in hp_cfg})
        else:
            base.update({k: v for k, v in hp_cfg.items() if k in ("d_proj", "rank", "prompt_bias")})
        sel, best = [], None
        for hp in _expand_grid(base, search):
            torch.manual_seed(seed)
            m = build_mixer(family, emb_dim=emb_dim, **hp, **common)
            if init_linear is not None:
                m.init_from_linear(*init_linear)
            if family == "prompt_residual" and init_gate is not None and hp_cfg.get("init_from_gate", True):
                if (init_gate.hparams.get("d_proj"), init_gate.hparams.get("rank")) == (hp["d_proj"], hp["rank"]):
                    m.load_gate_state(init_gate)
            r = adam(m)
            r.hparams = {**r.hparams, **hp}
            sel.append({**hp, "val_loss": r.val_loss, "train_loss": r.train_loss})
            if best is None or r.val_loss < best.val_loss:
                best = r
        best.selection = sel
        return best

    raise ValueError(f"unknown family {family}")


def linear_init_from(result: FitResult) -> tuple[np.ndarray, float]:
    m = result.mixer
    assert isinstance(m, LinearMixer)
    return (m.w * m.mask).detach().numpy().copy(), float(m.b.detach())


# ----------------------------------------------------------------------------- per-prompt
class PerPromptLinear:
    """Reproduction control: a separate ridge fit per prompt (needs labels FOR that prompt,
    hence NOT a zero-shot method).  Evaluated with leave-out images of the same prompt."""

    def __init__(self, score_mean, score_std, alpha: float = 1e-2):
        self.mean = np.asarray(score_mean, dtype=np.float64)
        self.std = np.asarray(score_std, dtype=np.float64)
        self.alpha = alpha
        self.params: dict[str, tuple[np.ndarray, float]] = {}

    def fit(self, R: np.ndarray, y: np.ndarray, prompt_ids: list[str]) -> "PerPromptLinear":
        Z = (R - self.mean) / self.std
        pids = np.asarray(prompt_ids)
        for p in np.unique(pids):
            m = pids == p
            self.params[p] = ridge_fit(Z[m], y[m], self.alpha)
        return self

    def predict(self, R: np.ndarray, prompt_ids: list[str]) -> np.ndarray:
        Z = (R - self.mean) / self.std
        out = np.full(len(Z), np.nan)
        for i, p in enumerate(prompt_ids):
            if p in self.params:
                w, b = self.params[p]
                out[i] = Z[i] @ w + b
        return out
