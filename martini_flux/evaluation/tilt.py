"""E4 oracle-tilt fidelity: self-normalized importance weights on an UNGUIDED reference pool.

target  q*(x|c)  ∝ p_FM(x|c) exp(beta z(R*(x,c)))
mixer   q_g(x|c) ∝ p_FM(x|c) exp(beta g(x,c))        (g in oracle z-units)

KL(q*||q_g) = E_q*[beta (z* - g)] - log Z* + log Z_g,  Z_f = E_p[exp(beta f)]
estimated with the same pool (x_i ~ p_FM), weights w*_i ∝ exp(beta z*_i).
Estimates are ESS-sensitive: always report ESS, ESS/N and bootstrap spread.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def log_mean_exp(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    return float(logsumexp(x) - np.log(len(x)))


def sn_weights(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, float)
    w = np.exp(logits - logits.max())
    return w / w.sum()


def ess(w: np.ndarray) -> float:
    w = np.asarray(w, float)
    w = w / w.sum()
    return float(1.0 / np.sum(w ** 2))


def tilt_kl(z_star: np.ndarray, g: np.ndarray, beta: float = 1.0) -> dict:
    zs, gg = beta * np.asarray(z_star, float), beta * np.asarray(g, float)
    w_star, w_g = sn_weights(zs), sn_weights(gg)
    lz_star, lz_g = log_mean_exp(zs), log_mean_exp(gg)
    kl_fwd = float(np.sum(w_star * (zs - gg)) - lz_star + lz_g)    # KL(q*||q_g)
    kl_rev = float(np.sum(w_g * (gg - zs)) - lz_g + lz_star)       # KL(q_g||q*)
    return {"kl_star_g": kl_fwd, "kl_g_star": kl_rev,
            "ess_star": ess(w_star), "ess_g": ess(w_g), "n": int(len(zs)),
            "ess_star_frac": ess(w_star) / len(zs), "ess_g_frac": ess(w_g) / len(zs),
            "tilted_mean_z_star": float(np.sum(w_star * np.asarray(z_star))),
            "g_tilted_mean_z_star": float(np.sum(w_g * np.asarray(z_star)))}


def tilt_kl_bootstrap(z_star: np.ndarray, g: np.ndarray, beta: float = 1.0, reps: int = 500,
                      seed: int = 0) -> dict:
    point = tilt_kl(z_star, g, beta)
    rng = np.random.default_rng(seed)
    n = len(z_star)
    vals = np.array([tilt_kl(z_star[idx], g[idx], beta)["kl_star_g"]
                     for idx in (rng.integers(0, n, n) for _ in range(reps))])
    point["kl_star_g_lo"], point["kl_star_g_hi"] = (float(x) for x in np.quantile(vals, [0.025, 0.975]))
    point["kl_star_g_boot_sd"] = float(vals.std())
    return point


def ess_curve(z_star: np.ndarray, beta: float, sizes: list[int], seed: int = 0) -> list[dict]:
    """ESS as a function of pool size (nested prefixes of a fixed permutation)."""
    perm = np.random.default_rng(seed).permutation(len(z_star))
    out = []
    for n in sizes:
        if n <= len(z_star):
            w = sn_weights(beta * np.asarray(z_star)[perm[:n]])
            out.append({"pool_size": n, "ess": ess(w), "ess_frac": ess(w) / n})
    return out
