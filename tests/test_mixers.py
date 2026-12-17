import numpy as np
import pytest
import torch

from martini_flux.mixers.base import MIXER_FAMILIES, build_mixer, load_mixer, save_mixer

MEAN = [0.25, 0.1, 30.0, 21.0]
STD = [0.02, 1.0, 3.0, 1.0]
D = 16


def make(family, **kw):
    if family == "single":
        kw.setdefault("index", 2)
    if family == "calibrated_single":
        kw.setdefault("index", 1)
    return build_mixer(family, score_mean=MEAN, score_std=STD, emb_dim=D, **kw)


def raw(n, *lead):
    return torch.tensor(MEAN) + torch.tensor(STD) * torch.randn(*lead, n, 4) if lead else \
        torch.tensor(MEAN) + torch.tensor(STD) * torch.randn(n, 4)


@pytest.mark.parametrize("family", list(MIXER_FAMILIES))
def test_shapes_value_and_ranking(family):
    torch.manual_seed(0)
    m = make(family)
    R, E = raw(10), torch.randn(10, D)
    assert m(R, E).shape == (10,)
    Rk, Ek = torch.tensor(MEAN) + torch.randn(6, 8, 4), torch.randn(6, D)
    assert m(Rk, Ek).shape == (6, 8)


@pytest.mark.parametrize("family", [f for f in MIXER_FAMILIES if f != "none"])
def test_differentiable_wrt_raw_scores(family):
    torch.manual_seed(0)
    m = make(family)
    R = raw(4).requires_grad_(True)
    m(R, torch.randn(4, D)).sum().backward()
    assert torch.isfinite(R.grad).all() and R.grad.abs().sum() > 0


@pytest.mark.parametrize("family", list(MIXER_FAMILIES))
def test_save_load_roundtrip(tmp_path, family):
    torch.manual_seed(1)
    m = make(family)
    m.score_scale.fill_(0.5)
    R, E = raw(7), torch.randn(7, D)
    save_mixer(m, tmp_path / "m.pt", {"x": 1})
    m2, meta = load_mixer(tmp_path / "m.pt")
    assert meta == {"x": 1}
    assert torch.allclose(m(R, E), m2(R, E), atol=1e-6)


def test_gate_initialises_to_global_linear():
    torch.manual_seed(0)
    lin = make("linear")
    lin.set_weights([0.5, -0.2, 0.1, 0.3], 0.7)
    gate = make("prompt_gate")
    gate.init_from_linear([0.5, -0.2, 0.1, 0.3], 0.7)
    R, E = raw(20), torch.randn(20, D)
    assert torch.allclose(lin(R), gate(R, E), atol=1e-6)


def test_residual_from_gate_with_zero_alpha_equals_gate():
    torch.manual_seed(0)
    gate = make("prompt_gate")
    with torch.no_grad():
        gate.A.normal_()
    res = make("prompt_residual", alpha_init=0.0)
    res.load_gate_state(gate)
    R, E = raw(20), torch.randn(20, D)
    assert torch.allclose(gate(R, E), res(R, E), atol=1e-6)


def test_single_mixer_uses_only_its_surrogate():
    m = make("single", index=2)
    R = raw(5)
    R2 = R.clone()
    R2[:, [0, 1, 3]] += 10.0
    assert torch.allclose(m(R), m(R2))
