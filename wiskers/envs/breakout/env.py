"""
ALE/Breakout environment.
"""

from collections.abc import Mapping, Sequence
from functools import cached_property

import ale_py
import gymnasium as gym
import numpy as np
import torch

from wiskers.envs.action_spec import DiscreteActionSpec
from wiskers.envs.gym_env import GymEnv, ObsTransform


OBS_KEYS: tuple[str, ...] = ("render", "ram")


class BreakoutEnv(GymEnv):
    """
    ALE/Breakout-v5 environment emitting multi-modal TensorDict observations.

    Action space:
        Discrete(4) (int64[1]) — 0=NOOP, 1=FIRE, 2=RIGHT, 3=LEFT.

    Observation keys (batch_size=[]):
        - ``"render"`` (uint8[H, W, 3]): RGB camera frame.
        - ``"ram"`` (uint8[128]): Atari 2600 console RAM state.

    Reference:
        https://ale.farama.org/environments/breakout/

    Args:
        obs_keys: Non-empty subset of ``available_obs_keys`` to emit.
        obs_transforms: Optional mapping from observation key to pre-buffer transform
            callable (or ``None`` to keep unchanged). Defaults to ``None``.
    """

    def __init__(
        self,
        obs_keys: Sequence[str],
        obs_transforms: Mapping[str, ObsTransform | None] | None = None,
    ) -> None:
        gym.register_envs(ale_py)
        resolved_keys = self._resolve_obs_keys(obs_keys)
        env = gym.make("ALE/Breakout-v5", render_mode="rgb_array" if "render" in resolved_keys else None)
        super().__init__(env, obs_keys=resolved_keys, obs_transforms=obs_transforms)

    @property
    def available_obs_keys(self) -> tuple[str, ...]:
        return OBS_KEYS

    @cached_property
    def action_spec(self) -> DiscreteActionSpec:
        return DiscreteActionSpec(n=4)

    def _process_obs(self, raw_obs: np.ndarray) -> dict[str, torch.Tensor]:
        data: dict[str, torch.Tensor] = {}
        if "render" in self.obs_keys:
            data["render"] = torch.from_numpy(np.ascontiguousarray(raw_obs, dtype=np.uint8))
        if "ram" in self.obs_keys:
            ram = self._gym_env.unwrapped.ale.getRAM()
            data["ram"] = torch.from_numpy(np.ascontiguousarray(ram, dtype=np.uint8))
        return data
