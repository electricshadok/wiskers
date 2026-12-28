"""
Policies for InvertedPendulum environment.
"""

import torch
import torch.nn as nn
from tensordict import TensorDict
from torch.distributions import Normal

from wiskers.controllers.policy import ContinuousPolicy
from wiskers.envs.action_spec import BoundedActionSpec


class InvertedPendulumPolicy(ContinuousPolicy):
    """Base policy for InvertedPendulum. Continuous 1D action space (cart force in [-3.0, 3.0] N)."""

    def __init__(self) -> None:
        super().__init__(
            BoundedActionSpec(
                low=torch.tensor([-3.0], dtype=torch.float32),
                high=torch.tensor([3.0], dtype=torch.float32),
            )
        )


class InvertedPendulumNeuralPolicy(InvertedPendulumPolicy):
    """
    State-based diagonal Gaussian policy for InvertedPendulum:
    concatenated ``[state:qpos, state:qvel]`` (4D) → Tanh MLP → ``Normal(mean, std)``.

    Samples in train mode and returns the mean in eval mode, clamped to ``[-3.0, 3.0]``.

    Args:
        hidden_size: MLP hidden layer width. Defaults to ``64``.
        num_layers: Number of hidden ``Linear -> Tanh`` layers. Defaults to ``2``.
    """

    def __init__(
        self,
        hidden_size: int = 64,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}.")
        if num_layers < 0:
            raise ValueError(f"num_layers must be non-negative, got {num_layers}.")

        layers: list[nn.Module] = []
        in_dim = 4
        for _ in range(num_layers):
            layers += [nn.Linear(in_dim, hidden_size), nn.Tanh()]
            in_dim = hidden_size

        self.trunk = nn.Sequential(*layers)
        self.mean_head = nn.Linear(in_dim, self.action_spec.action_dim)
        self.log_std = nn.Parameter(torch.zeros(self.action_spec.action_dim))

    @staticmethod
    def _extract_features(obs: TensorDict) -> torch.Tensor:
        return torch.cat([obs["state:qpos"], obs["state:qvel"]], dim=-1)

    def dist(self, obs: TensorDict) -> Normal:
        """Return the diagonal Gaussian action distribution for ``obs``."""
        hidden = self.trunk(self._extract_features(obs))
        mean = self.mean_head(hidden)
        std = self.log_std.clamp(-5.0, 2.0).exp().expand_as(mean)
        return Normal(mean, std)

    def evaluate(self, obs: TensorDict, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(log_prob, entropy)`` for ``action`` under ``obs``, each shaped ``(..., 1)``."""
        d = self.dist(obs)
        log_prob = d.log_prob(action).sum(dim=-1, keepdim=True)
        entropy = d.entropy().sum(dim=-1, keepdim=True)
        return log_prob, entropy

    def forward(self, obs: TensorDict, step: int = 0) -> torch.Tensor:
        d = self.dist(obs)
        action = d.rsample() if self.training else d.mean
        low = self.action_spec.low.to(device=action.device, dtype=action.dtype)
        high = self.action_spec.high.to(device=action.device, dtype=action.dtype)
        return action.clamp(low, high)
