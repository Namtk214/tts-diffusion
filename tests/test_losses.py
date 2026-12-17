import itertools
import math

import numpy as np
import torch

from martini_flux.training.losses import pairwise_accuracy, plackett_luce_nll


def brute_pl(u):
    tot = 0.0
    for row in u:
        for k in range(len(row) - 1):
            tot -= row[k] - math.log(sum(math.exp(x) for x in row[k:]))
    return tot / len(u)


def test_pl_matches_bruteforce():
    torch.manual_seed(0)
    u = torch.randn(5, 8, dtype=torch.float64)
    assert abs(float(plackett_luce_nll(u)) - brute_pl(u.tolist())) < 1e-9


def test_pl_shift_invariant_and_prefers_correct_order():
    u = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
    assert torch.allclose(plackett_luce_nll(u), plackett_luce_nll(u + 5.0))
    assert plackett_luce_nll(u) < plackett_luce_nll(torch.flip(u, [-1]))


def test_pl_probabilities_sum_to_one():
    # exp(-NLL) over all permutations of a single ranking set must sum to 1
    u = torch.tensor([0.3, -1.0, 2.0, 0.5])
    total = sum(math.exp(-float(plackett_luce_nll(u[list(p)][None]))) for p in itertools.permutations(range(4)))
    assert abs(total - 1.0) < 1e-6


def test_pairwise_accuracy():
    assert float(pairwise_accuracy(torch.tensor([[3.0, 2.0, 1.0]]))) == 1.0
    assert float(pairwise_accuracy(torch.tensor([[1.0, 2.0, 3.0]]))) == 0.0
