"""MixerRewardModel (the FMRG drop-in) with a toy differentiable 'surrogate bank'."""

import torch
import torch.nn as nn

from martini_flux.guidance.cost import CostMeter
from martini_flux.guidance.fmrg_bridge import MixerRewardModel, initial_noise
from martini_flux.mixers.base import build_mixer


class ToyBank(nn.Module):
    names = ("hps", "ir", "clip", "pick")

    def forward(self, image_01, prompts):
        m = image_01.mean(dim=(2, 3))                               # [B, 3]
        return torch.stack([m[:, 0], m[:, 1], m[:, 2], (image_01 ** 2).mean(dim=(1, 2, 3))], -1)


def test_adapter_loss_is_negative_g_and_gradient_ascends():
    torch.manual_seed(0)
    mixer = build_mixer("prompt_gate", score_mean=[0.5] * 4, score_std=[0.1] * 4, emb_dim=8)
    mixer.init_from_linear([1.0, -0.5, 0.2, 0.3], 0.0)
    with torch.no_grad():
        mixer.A.normal_()
    meter = CostMeter()
    rm = MixerRewardModel(ToyBank(), mixer, {"a cat": torch.randn(8)}, meter=meter, device="cpu")
    x = torch.rand(1, 3, 16, 16, requires_grad=True)
    loss, info = rm(x, "a cat")
    assert abs(float(loss.detach()) + info["g"]) < 1e-6
    (grad,) = torch.autograd.grad(loss, x)
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    x2 = (x - 1e-2 * grad / grad.norm()).detach()                   # descend loss == ascend g
    assert rm.score(x2, "a cat")[0].item() > info["g"]
    assert meter.counts["reward_eval"] == 1
    for p in mixer.parameters():
        assert not p.requires_grad                                  # mixer frozen during guidance


def test_initial_noise_is_deterministic():
    a = initial_noise(7, (1, 16, 8, 8), "cpu", torch.bfloat16)
    b = initial_noise(7, (1, 16, 8, 8), "cpu", torch.bfloat16)
    c = initial_noise(8, (1, 16, 8, 8), "cpu", torch.bfloat16)
    assert torch.equal(a, b) and not torch.equal(a, c)
