import numpy as np
import torch

from martini_flux.data.datasets import PrefData, ValueData
from martini_flux.training.losses import plackett_luce_nll
from martini_flux.training.trainer import (PerPromptLinear, calibrate_preference_scale, fit_family,
                                           linear_init_from, ridge_fit)

MCFG = {"adam_lr": 3e-3, "weight_decay": 1e-4, "max_epochs": 1500, "patience": 200,
        "ridge_alphas": [1e-4, 1e-2], "mlp": {"hidden": [16, 16], "activation": "tanh"},
        "calibrated_single": {"hidden": [8, 8]},
        "prompt_gate": {"d_proj": 8, "rank": 4}, "prompt_residual": {"hidden": [16, 8], "alpha_init": 0.01}}
W = np.array([0.8, -0.3, 0.5, 0.2])


def value_data(n, seed, d=6):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 4))
    y = Z @ W + 0.1 + 0.05 * rng.normal(size=n)
    E = rng.normal(size=(n, d)).astype(np.float32)
    return ValueData(torch.tensor(Z, dtype=torch.float32), torch.tensor(E), torch.tensor(y, dtype=torch.float32),
                     [f"p{i % 10}" for i in range(n)], [str(i) for i in range(n)])


def pref_data(m, seed, sigma=0.5, k=8, d=6):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(m, k, 4))
    z = Z @ W
    noisy = z + sigma * rng.gumbel(size=z.shape)
    order = np.argsort(-noisy, axis=1)
    Zs = np.take_along_axis(Z, order[..., None], axis=1)
    return PrefData(torch.tensor(Zs, dtype=torch.float32), torch.tensor(rng.normal(size=(m, d)), dtype=torch.float32),
                    [f"p{i}" for i in range(m)])


def test_ridge_recovers_weights():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(2000, 4))
    w, b = ridge_fit(Z, Z @ W + 0.3, 1e-6)
    assert np.allclose(w, W, atol=1e-4) and abs(b - 0.3) < 1e-4


def test_fit_linear_value_and_families():
    tr, va = value_data(400, 0), value_data(200, 1)
    lin = fit_family("linear", "value", tr, va, [0] * 4, [1] * 4, MCFG)
    w, b = linear_init_from(lin)
    assert np.allclose(w, W, atol=0.02)
    single = fit_family("single", "value", tr, va, [0] * 4, [1] * 4, MCFG)
    assert single.hparams["index"] == 0                    # largest |w|
    assert single.val_loss > lin.val_loss
    gate = fit_family("prompt_gate", "value", tr, va, [0] * 4, [1] * 4, MCFG, emb_dim=6, init_linear=(w, b))
    assert gate.val_loss < 0.05
    res = fit_family("prompt_residual", "value", tr, va, [0] * 4, [1] * 4, MCFG, emb_dim=6,
                     init_linear=(w, b), init_gate=gate.mixer)
    assert np.isfinite(res.val_loss)


def test_fit_linear_preference_recovers_scaled_direction_and_calibration():
    sigma = 0.5
    tr, va = pref_data(600, 0, sigma), pref_data(200, 1, sigma)
    r = fit_family("linear", "preference", tr, va, [0] * 4, [1] * 4, {**MCFG, "weight_decay": 0.0})
    w = (r.mixer.w * r.mixer.mask).detach().numpy()
    cos = w @ W / np.linalg.norm(w) / np.linalg.norm(W)
    assert cos > 0.98
    # PL-optimal utilities = z / sigma  ->  scale ≈ 1/sigma before calibration
    assert abs(np.linalg.norm(w) / np.linalg.norm(W) - 1 / sigma) < 0.35 / sigma
    calibrate_preference_scale(r.mixer, "gumbel_sigma", sigma)
    w_cal = w * float(r.mixer.score_scale)
    assert np.allclose(w_cal, W, atol=0.2)


def test_per_prompt_linear():
    rng = np.random.default_rng(0)
    R = rng.normal(size=(80, 4))
    pids = [f"p{i // 20}" for i in range(80)]
    y = np.array([R[i] @ (W * (1 + int(p[1:]))) for i, p in enumerate(pids)])
    pp = PerPromptLinear([0] * 4, [1] * 4, alpha=1e-6).fit(R, y, pids)
    assert np.allclose(pp.predict(R, pids), y, atol=1e-3)
