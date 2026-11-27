# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""GaussianBernoulliDistribution: the discrete gripper decision (internal note known_issues, B3). Pure torch, no simulator."""

import os
import sys

import pytest
import torch
from torch.distributions import Bernoulli, Normal

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source", "hsrlab"))

from hsrlab.learning.distributions import GaussianBernoulliDistribution  # noqa: E402


def _dist(n_arm=5, std=0.3):
    d = GaussianBernoulliDistribution(n_arm + 1, init_std=std)
    return d


def test_sampled_gripper_is_exactly_open_or_close_at_the_logit_rate():
    torch.manual_seed(0)
    d = _dist()
    out = torch.zeros(20000, 6)
    out[:, -1] = 1.0  # p_open = sigmoid(1) = 0.731
    d.update(out)
    a = d.sample()
    grip = a[:, -1]
    assert set(grip.unique().tolist()) <= {-1.0, 1.0}
    assert abs(float((grip > 0).float().mean()) - float(torch.sigmoid(torch.tensor(1.0)))) < 0.02


def test_log_prob_and_entropy_match_torch():
    torch.manual_seed(1)
    d = _dist(std=0.4)
    out = torch.randn(64, 6)
    d.update(out)
    a = d.sample()
    expected = Normal(out[:, :-1], 0.4).log_prob(a[:, :-1]).sum(-1) + Bernoulli(logits=out[:, -1]).log_prob((a[:, -1] > 0).float())
    assert torch.allclose(d.log_prob(a), expected, atol=1e-5)
    expected_h = Normal(out[:, :-1], 0.4).entropy().sum(-1) + Bernoulli(logits=out[:, -1]).entropy()
    assert torch.allclose(d.entropy, expected_h, atol=1e-5)


def test_deterministic_output_opens_only_for_a_positive_logit():
    d = _dist()
    out = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5, 2.0], [0.1, 0.2, 0.3, 0.4, 0.5, -0.5]])
    det = d.deterministic_output(out)
    assert torch.equal(det[:, :-1], out[:, :-1])
    assert det[:, -1].tolist() == [1.0, -1.0]
    assert torch.equal(d.as_deterministic_output_module()(out), det)


def test_kl_is_zero_for_identical_params_and_positive_otherwise():
    d = _dist()
    d.update(torch.randn(8, 6))
    p = d.params
    assert torch.allclose(d.kl_divergence(p, p), torch.zeros(8), atol=1e-6)
    q = (p[0] + 0.5, p[1], p[2] + 1.0)
    assert (d.kl_divergence(p, q) > 0).all()


def test_std_param_covers_only_the_continuous_actions():
    d = _dist(n_arm=5)
    assert d.std_param.shape == (5,)
    d.update(torch.zeros(3, 6))
    assert d.std.shape == (3, 6) and d.mean.shape == (3, 6)
    assert torch.allclose(d.std[:, -1], torch.ones(3))  # p_open 0.5: |open - close| * 0.5


def test_rsl_rl_resolves_the_class_by_qualified_name():
    from rsl_rl.utils.utils import resolve_callable
    assert resolve_callable("hsrlab.learning.distributions:GaussianBernoulliDistribution") is GaussianBernoulliDistribution
