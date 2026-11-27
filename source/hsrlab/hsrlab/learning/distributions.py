# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Action distributions for rsl-rl (>= 5.0) that HSRLab tasks need and rsl-rl does not ship.

:class:`GaussianBernoulliDistribution` gives the gripper its own discrete open/close decision.

Why (internal note known_issues, B3): ten PickPlace arms learned grasp and transport and never learned to release.
With rsl-rl's :class:`~rsl_rl.modules.distribution.GaussianDistribution` the gripper is the sign of one Gaussian
dimension whose standard deviation is a single learnable parameter shared by every state. Keeping the hand closed
during the carry shrinks that std, and the same small std then makes opening on the target almost never sampled
(measured P(open) 1e-6 to 1e-4 per step there). No reward, critic or start-state change moved it. A Bernoulli
gripper samples open with probability ``sigmoid(logit)``, and the logit is an output of the network, so the open
probability can be near zero during the carry and high on the target at the same time.

The environment interface is unchanged: sampled and deterministic gripper values are exactly ``+1`` (open) or
``-1`` (close), the values ``BinaryJointPositionAction`` already thresholds at zero, so a deployed policy sends
the HSR the same command it always did.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Bernoulli, Normal

from rsl_rl.modules.distribution import Distribution


class GaussianBernoulliDistribution(Distribution):
    """Diagonal Gaussian over the first ``output_dim - 1`` actions, Bernoulli over the last (the gripper).

    The MLP outputs ``output_dim`` values: the Gaussian means, then the gripper logit. The Gaussian's std is
    state-independent, as in rsl-rl's ``GaussianDistribution``; the Bernoulli's spread is set per state by the logit.
    """

    def __init__(self, output_dim: int, init_std: float = 1.0, std_type: str = "scalar",
                 open_value: float = 1.0, close_value: float = -1.0) -> None:
        super().__init__(output_dim)
        if output_dim < 2:
            raise ValueError("GaussianBernoulliDistribution needs at least one continuous action and the gripper.")
        self.std_type = std_type
        self.open_value, self.close_value = float(open_value), float(close_value)
        n = output_dim - 1
        if std_type == "scalar":
            self.std_param = nn.Parameter(init_std * torch.ones(n))
        elif std_type == "log":
            self.log_std_param = nn.Parameter(torch.log(init_std * torch.ones(n)))
        else:
            raise ValueError(f"Unknown standard deviation type: {std_type}. Should be 'scalar' or 'log'.")
        self._normal: Normal | None = None
        self._bernoulli: Bernoulli | None = None
        self._logit: torch.Tensor | None = None
        Normal.set_default_validate_args(False)
        Bernoulli.set_default_validate_args(False)

    # ------------------------------------------------------------------ helpers
    def _arm_std(self, like: torch.Tensor) -> torch.Tensor:
        std = self.std_param if self.std_type == "scalar" else torch.exp(self.log_std_param)
        return std.expand_as(like)

    def _to_command(self, is_open: torch.Tensor) -> torch.Tensor:
        return torch.where(is_open, torch.full_like(is_open, self.open_value, dtype=torch.float32),
                           torch.full_like(is_open, self.close_value, dtype=torch.float32))

    # ------------------------------------------------------------------ Distribution API
    def update(self, mlp_output: torch.Tensor) -> None:
        mean, logit = mlp_output[..., :-1], mlp_output[..., -1]
        self._normal = Normal(mean, self._arm_std(mean))
        self._bernoulli = Bernoulli(logits=logit)
        self._logit = logit

    def sample(self) -> torch.Tensor:
        arm = self._normal.sample()  # type: ignore[union-attr]
        grip = self._to_command(self._bernoulli.sample() > 0.5).to(arm.dtype)  # type: ignore[union-attr]
        return torch.cat([arm, grip.unsqueeze(-1)], dim=-1)

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        grip = self._to_command(mlp_output[..., -1] > 0.0).to(mlp_output.dtype)
        return torch.cat([mlp_output[..., :-1], grip.unsqueeze(-1)], dim=-1)

    def as_deterministic_output_module(self) -> nn.Module:
        return _GaussianBernoulliDeterministicOutput(self.open_value, self.close_value)

    @property
    def input_dim(self) -> int:
        return self.output_dim

    @property
    def mean(self) -> torch.Tensor:
        """Arm means, then the gripper's expected command ``p_open * open + (1 - p_open) * close``."""
        p = torch.sigmoid(self._logit)  # type: ignore[arg-type]
        grip = p * self.open_value + (1.0 - p) * self.close_value
        return torch.cat([self._normal.mean, grip.unsqueeze(-1)], dim=-1)  # type: ignore[union-attr]

    @property
    def std(self) -> torch.Tensor:
        """Arm stds, then the gripper command's standard deviation ``|open - close| * sqrt(p (1 - p))``."""
        p = torch.sigmoid(self._logit)  # type: ignore[arg-type]
        grip = abs(self.open_value - self.close_value) * torch.sqrt(p * (1.0 - p))
        return torch.cat([self._normal.stddev, grip.unsqueeze(-1)], dim=-1)  # type: ignore[union-attr]

    @property
    def entropy(self) -> torch.Tensor:
        return self._normal.entropy().sum(dim=-1) + self._bernoulli.entropy()  # type: ignore[union-attr]

    @property
    def params(self) -> tuple[torch.Tensor, ...]:
        return (self._normal.mean, self._normal.stddev, self._logit.unsqueeze(-1))  # type: ignore[union-attr]

    def log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
        midpoint = 0.5 * (self.open_value + self.close_value)
        is_open = (outputs[..., -1] > midpoint).to(outputs.dtype)
        return (self._normal.log_prob(outputs[..., :-1]).sum(dim=-1)  # type: ignore[union-attr]
                + self._bernoulli.log_prob(is_open))  # type: ignore[union-attr]

    def kl_divergence(self, old_params: tuple[torch.Tensor, ...], new_params: tuple[torch.Tensor, ...]) -> torch.Tensor:
        old_mean, old_std, old_logit = old_params
        new_mean, new_std, new_logit = new_params
        kl_arm = torch.distributions.kl_divergence(Normal(old_mean, old_std), Normal(new_mean, new_std)).sum(dim=-1)
        kl_grip = torch.distributions.kl_divergence(Bernoulli(logits=old_logit[..., 0]), Bernoulli(logits=new_logit[..., 0]))
        return kl_arm + kl_grip


class _GaussianBernoulliDeterministicOutput(nn.Module):
    """Export-friendly deterministic output: arm means, gripper ``open`` where the logit is positive."""

    def __init__(self, open_value: float, close_value: float) -> None:
        super().__init__()
        self.open_value, self.close_value = open_value, close_value

    def forward(self, mlp_output: torch.Tensor) -> torch.Tensor:
        grip = torch.where(mlp_output[..., -1:] > 0.0, torch.full_like(mlp_output[..., -1:], self.open_value),
                           torch.full_like(mlp_output[..., -1:], self.close_value))
        return torch.cat([mlp_output[..., :-1], grip], dim=-1)
