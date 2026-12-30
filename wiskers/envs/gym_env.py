"""
PyTorch wrapper around Gymnasium environments.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Self

import gymnasium as gym
import numpy as np
import torch
from tensordict import TensorDict

from wiskers.envs.action_spec import ActionSpec, BoundedActionSpec, DiscreteActionSpec


ObsTransform = Callable[[torch.Tensor], torch.Tensor]


class GymEnv(ABC):
    """
    Base adapter between Gymnasium and PyTorch.

    Translates PyTorch Tensor actions to Gymnasium environment inputs and wraps
    observations into TensorDicts. Subclasses implement ``available_obs_keys``,
    ``action_spec``, and ``_process_obs`` to define their observation/action contract
    and environment-specific observation fields.

    Args:
        env (gym.Env): The underlying Gymnasium environment.
        obs_keys (Sequence[str]): Non-empty subset of ``available_obs_keys`` to emit.
        obs_transforms (Mapping[str, ObsTransform | None] | None): Optional mapping from
            observation key (in ``available_obs_keys``) to a pre-buffer transform callable
            (or ``None`` to keep unchanged). Transforms for keys excluded by ``obs_keys``
            are ignored.
    """

    def __init__(
        self,
        env: gym.Env,
        obs_keys: Sequence[str],
        obs_transforms: Mapping[str, ObsTransform | None] | None = None,
    ) -> None:
        self._gym_env = env
        self.obs_keys: tuple[str, ...] = self._resolve_obs_keys(obs_keys)
        self._obs_transforms: dict[str, ObsTransform] = {}
        if obs_transforms is not None:
            for key, fn in obs_transforms.items():
                if key not in self.available_obs_keys:
                    raise KeyError(
                        f"Requested obs_transforms key '{key}' not found. "
                        f"Available keys: {list(self.available_obs_keys)}."
                    )
                if fn is not None and key in self.obs_keys:
                    self._obs_transforms[key] = fn

    @property
    @abstractmethod
    def available_obs_keys(self) -> tuple[str, ...]:
        """All observation keys this environment can emit."""
        ...

    @property
    @abstractmethod
    def action_spec(self) -> ActionSpec:
        """
        PyTorch specification of the actions accepted by this environment.

        Subclasses declare this explicitly. Unless ``_to_gym_action`` remaps or rescales actions,
        it should match ``action_spec_from_gym(self._gym_env.action_space)`` (verified in env tests).
        """
        ...

    @property
    def render_enabled(self) -> bool:
        """Whether RGB camera rendering (``"render"``) is included in ``obs_keys``."""
        return "render" in self.obs_keys

    def reset(
        self,
        seed: int,
        options: dict[str, Any] | None = None,
    ) -> tuple[TensorDict, dict[str, Any]]:
        raw_obs, info = self._gym_env.reset(seed=seed, options=options)
        return self._finalize_obs(self._process_obs(raw_obs)), info

    def step(
        self,
        action: torch.Tensor,
    ) -> tuple[TensorDict, float, bool, bool, dict[str, Any]]:
        gym_action = self._to_gym_action(action)
        raw_obs, reward, terminated, truncated, info = self._gym_env.step(gym_action)
        return self._finalize_obs(self._process_obs(raw_obs)), float(reward), terminated, truncated, info

    def close(self) -> None:
        self._gym_env.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @abstractmethod
    def _process_obs(self, raw_obs: Any) -> dict[str, torch.Tensor]:
        """Convert a raw Gymnasium observation into a flat dict of tensors."""
        ...

    def _resolve_obs_keys(self, obs_keys: Sequence[str]) -> tuple[str, ...]:
        """Validate and deduplicate requested ``obs_keys`` against ``self.available_obs_keys``."""
        if isinstance(obs_keys, str):
            raise TypeError("obs_keys must be a sequence of key names, not a str.")
        if len(obs_keys) == 0:
            raise ValueError("obs_keys must contain at least one key.")
        for key in obs_keys:
            if key not in self.available_obs_keys:
                raise KeyError(
                    f"Requested obs key '{key}' not found. Available keys: {list(self.available_obs_keys)}."
                )
        return tuple(dict.fromkeys(obs_keys))

    def _finalize_obs(self, obs: dict[str, torch.Tensor]) -> TensorDict:
        """Filter ``obs`` to ``self.obs_keys`` and apply any configured per-field transforms."""
        data = {
            key: (fn(obs[key]) if (fn := self._obs_transforms.get(key)) is not None else obs[key])
            for key in self.obs_keys
        }
        return TensorDict(data, batch_size=[])

    def _to_gym_action(self, action: torch.Tensor) -> int | np.ndarray:
        action_cpu = action.detach().cpu()
        if isinstance(self.action_spec, DiscreteActionSpec):
            return int(action_cpu.item())
        if isinstance(self.action_spec, BoundedActionSpec):
            return action_cpu.to(dtype=self.action_spec.dtype).numpy()
        raise ValueError(f"Unsupported action spec: {type(self.action_spec)}")


def action_spec_from_gym(space: gym.Space[Any]) -> ActionSpec:
    """Translate a Gymnasium ``action_space`` into a PyTorch ``ActionSpec``."""
    if isinstance(space, gym.spaces.Discrete):
        return DiscreteActionSpec(n=int(space.n))
    if isinstance(space, gym.spaces.Box):
        if not np.issubdtype(space.dtype, np.floating):
            raise ValueError(f"Unsupported Box action dtype: {space.dtype}")
        low = torch.as_tensor(space.low, dtype=torch.float32)
        high = torch.as_tensor(space.high, dtype=torch.float32)
        return BoundedActionSpec(low=low, high=high)
    raise ValueError(f"Unsupported action space: {type(space)}")
