"""Value (MSE) and preference (Plackett-Luce) objectives -- two SEPARATE regimes."""

from __future__ import annotations

import torch


def mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return ((pred - target) ** 2).mean()


def plackett_luce_nll(u: torch.Tensor) -> torch.Tensor:
    """u: [M, K] utilities of items ordered best -> worst (pi_1 ... pi_K).

    L = -(1/M) sum_j sum_{k=1}^{K-1} [ u_{j,pi_k} - log sum_{l>=k} exp(u_{j,pi_l}) ]
    """
    # reverse cumulative logsumexp: lse[k] = log sum_{l>=k} exp(u_l)
    rev = torch.flip(u, dims=[-1])
    lse = torch.flip(torch.logcumsumexp(rev, dim=-1), dims=[-1])
    terms = u - lse
    return -(terms[..., :-1].sum(-1)).mean()


def pairwise_accuracy(u: torch.Tensor) -> torch.Tensor:
    """Fraction of ordered pairs (k < l in the true ranking) with u_k > u_l (ties = 0.5)."""
    K = u.shape[-1]
    iu = torch.triu_indices(K, K, offset=1)
    diff = u[..., iu[0]] - u[..., iu[1]]
    return ((diff > 0).float() + 0.5 * (diff == 0).float()).mean()
