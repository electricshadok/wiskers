"""
Environment protocol for PyTorch-native single-environment rollouts.
"""

from typing import Any, Protocol, runtime_checkable

import torch
from tensordict import TensorDict

from wiskers.envs.action_spec import ActionSpec


@runtime_checkable
class Env(Protocol):
    """
    Protocol for single-environment backends producing PyTorch ``TensorDict``
    observations and accepting PyTorch action tensors (e.g., ``GymEnv``, ``MujocoEnv``).
    """

    @property
    def action_spec(self) -> ActionSpec:
        """Specification of the actions accepted by this environment."""
        ...

    def reset(
        self,
        seed: int,
        options: dict[str, Any] | None = None,
    ) -> tuple[TensorDict, dict[str, Any]]:
        """Reset the environment and return ``(obs, info)``."""
        ...

    def step(
        self,
        action: torch.Tensor,
    ) -> tuple[TensorDict, float, bool, bool, dict[str, Any]]:
        """Step the environment with ``action`` and return ``(obs, reward, terminated, truncated, info)``."""
        ...

    def close(self) -> None:
        """Release any resources held by the environment."""
        ...

