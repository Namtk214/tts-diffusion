"""Distribution distances between guided samples and a (weighted) reference.

* weighted energy distance (DINOv2 features)
* weighted sliced Wasserstein-1
* oracle-reward marginal gap and histogram KL
* within-prompt diversity (mean pairwise distance, covariance trace)

Reference weights are the self-normalized tilt weights (oracle-tilted for evaluation,
g-tilted for oracle-free strength selection); guided samples get uniform weights.
"""

from __future__ import annotations

import numpy as np


def _wmean_pdist(X: np.ndarray, a: np.ndarray, Y: np.ndarray, b: np.ndarray, chunk: int = 2048) -> float:
    """sum_ij a_i b_j ||x_i - y_j||  (chunked, float64 accumulation)."""
    tot = 0.0
    Y2 = (Y ** 2).sum(1)
    for s in range(0, len(X), chunk):
        x = X[s:s + chunk]
        d2 = (x ** 2).sum(1)[:, None] + Y2[None, :] - 2 * x @ Y.T
        d = np.sqrt(np.maximum(d2, 0.0))
        tot += float(a[s:s + chunk] @ d @ b)
    return tot


def energy_distance(X: np.ndarray, Y: np.ndarray, wx: np.ndarray | None = None,
                    wy: np.ndarray | None = None) -> float:
    X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
    a = np.full(len(X), 1 / len(X)) if wx is None else np.asarray(wx, float) / np.sum(wx)
    b = np.full(len(Y), 1 / len(Y)) if wy is None else np.asarray(wy, float) / np.sum(wy)
    return float(2 * _wmean_pdist(X, a, Y, b) - _wmean_pdist(X, a, X, a) - _wmean_pdist(Y, b, Y, b))


def _w1_1d(x: np.ndarray, a: np.ndarray, y: np.ndarray, b: np.ndarray) -> float:
    """1-D W1 = ∫ |F_x(t) - F_y(t)| dt for weighted empirical measures."""
    pts = np.concatenate([x, y])
    w = np.concatenate([a, -b])
    order = np.argsort(pts, kind="stable")
    pts, w = pts[order], w[order]
    cdf_diff = np.cumsum(w)[:-1]
    return float(np.sum(np.abs(cdf_diff) * np.diff(pts)))


def sliced_w1(X: np.ndarray, Y: np.ndarray, wx=None, wy=None, n_proj: int = 256, seed: int = 0) -> float:
    X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
    a = np.full(len(X), 1 / len(X)) if wx is None else np.asarray(wx, float) / np.sum(wx)
    b = np.full(len(Y), 1 / len(Y)) if wy is None else np.asarray(wy, float) / np.sum(wy)
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(n_proj, X.shape[1]))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    px, py = X @ dirs.T, Y @ dirs.T
    return float(np.mean([_w1_1d(px[:, k], a, py[:, k], b) for k in range(n_proj)]))


def reward_marginal(guided_z: np.ndarray, ref_z: np.ndarray, ref_w: np.ndarray,
                    n_bins: int = 30, eps: float = 1e-3) -> dict:
    """Gap between guided oracle-z marginal and the tilted reference marginal.
    gap > 0 means the guided samples OVERSHOOT the target reward (possible hacking)."""
    guided_z, ref_z = np.asarray(guided_z, float), np.asarray(ref_z, float)
    ref_w = np.asarray(ref_w, float) / np.sum(ref_w)
    lo, hi = min(guided_z.min(), ref_z.min()), max(guided_z.max(), ref_z.max())
    bins = np.linspace(lo, hi + 1e-9, n_bins + 1)
    p, _ = np.histogram(ref_z, bins=bins, weights=ref_w)
    q, _ = np.histogram(guided_z, bins=bins)
    p = (p + eps) / (p + eps).sum()
    q = (q + eps) / (q + eps).sum()
    return {"target_mean_z": float(ref_w @ ref_z), "guided_mean_z": float(guided_z.mean()),
            "mean_gap": float(guided_z.mean() - ref_w @ ref_z),
            "marginal_kl_target_guided": float(np.sum(p * np.log(p / q))),
            "w1_marginal": _w1_1d(guided_z, np.full(len(guided_z), 1 / len(guided_z)), ref_z, ref_w)}


def diversity(F: np.ndarray) -> dict:
    """Within-ONE-prompt diversity of a set of feature vectors."""
    F = np.asarray(F, np.float64)
    if len(F) < 2:
        return {"mean_pairwise_dist": float("nan"), "cov_trace": float("nan"), "n": len(F)}
    i, j = np.triu_indices(len(F), 1)
    d = np.linalg.norm(F[i] - F[j], axis=1)
    return {"mean_pairwise_dist": float(d.mean()), "cov_trace": float(np.trace(np.cov(F.T))),
            "n": int(len(F))}
