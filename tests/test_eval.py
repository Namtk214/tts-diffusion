import numpy as np
import pandas as pd
import torch

from martini_flux.evaluation.distribution import energy_distance, reward_marginal, sliced_w1
from martini_flux.evaluation.recovery import value_metrics, within_prompt_pairwise_acc
from martini_flux.evaluation.stats import paired_prompt_bootstrap, prompt_bootstrap
from martini_flux.evaluation.tilt import ess, sn_weights, tilt_kl
from martini_flux.guidance.strength import select_strength


def test_ess():
    assert abs(ess(np.ones(100)) - 100) < 1e-9
    w = np.zeros(10)
    w[3] = 1
    assert abs(ess(w) - 1) < 1e-9


def test_tilt_kl_zero_iff_same_reward():
    rng = np.random.default_rng(0)
    z = rng.normal(size=5000)
    assert abs(tilt_kl(z, z)["kl_star_g"]) < 1e-12
    assert abs(tilt_kl(z, z + 3.0)["kl_star_g"]) < 1e-9          # constant offsets do not change q_g
    assert tilt_kl(z, -z)["kl_star_g"] > 0.5
    # gaussian check: p=N(0,1), q*=N(1,1)  -> KL(q*||p) = 0.5
    assert abs(tilt_kl(z, np.zeros_like(z))["kl_star_g"] - 0.5) < 0.08


def test_energy_distance_properties():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    assert abs(energy_distance(X, X)) < 1e-9
    Y = X + 2.0
    assert energy_distance(X, Y) > 1.0
    # integer weights == duplication
    w = rng.integers(1, 4, size=len(Y)).astype(float)
    dup = np.repeat(Y, w.astype(int), axis=0)
    assert abs(energy_distance(X, Y, None, w) - energy_distance(X, dup)) < 1e-8


def test_sliced_w1_shift():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 1))
    assert abs(sliced_w1(X, X + 0.7, n_proj=4) - 0.7) < 1e-9


def test_reward_marginal_gap_sign():
    ref = np.linspace(-2, 2, 400)
    w = sn_weights(ref)                         # tilted mean of ref ≈ 1.07
    out = reward_marginal(ref + 2.5, ref, w)    # guided mean 2.5 -> overshoot
    assert out["mean_gap"] > 0.5
    assert reward_marginal(ref, ref, w)["mean_gap"] < -0.5   # unguided undershoots the tilt


def test_value_metrics_and_bootstrap():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"prompt_id": np.repeat([f"p{i}" for i in range(20)], 8), "y": rng.normal(size=160)})
    df["pred"] = df["y"] + 0.1 * rng.normal(size=160)
    m = value_metrics(df)
    assert m["pcc"] > 0.95 and m["pairwise_acc_within_prompt"] > 0.85
    ci = prompt_bootstrap(df, lambda d: float(((d.pred - d.y) ** 2).mean()), reps=200)
    assert ci["lo"] <= ci["point"] <= ci["hi"]
    a = pd.Series(rng.normal(1, 0.1, 30), index=[f"p{i}" for i in range(30)])
    b = pd.Series(rng.normal(0, 0.1, 30), index=a.index)
    pb = paired_prompt_bootstrap(a, b, reps=300)
    assert pb["lo"] > 0.5


def test_strength_selection_rule():
    rec = pd.DataFrame({"strength": [1, 1, 2, 2, 3, 3], "prompt_id": list("abab" + "ab"),
                        "energy": [0.5, 0.5, 0.2, 0.2, 0.2, 0.2]})
    assert select_strength(rec, "energy")["strength"] == 2.0          # tie -> smaller lambda
