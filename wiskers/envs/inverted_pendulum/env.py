"""
InvertedPendulum-v5 MuJoCo environment with visual camera observations.
"""

from collections.abc import Mapping, Sequence
from functools import cached_property

import gymnasium as gym
import numpy as np
import torch

from wiskers.envs.action_spec import BoundedActionSpec
from wiskers.envs.gym_env import ObsTransform
from wiskers.envs.mujoco_env import MujocoEnv, MujocoPhysics


OBS_KEYS: tuple[str, ...] = ("render", "state:qpos", "state:qvel")


class InvertedPendulumEnv(MujocoEnv):
    """
    InvertedPendulum-v5 environment emitting multi-modal TensorDict observations.

    Action space:
        Continuous 1D cart force in [-3.0, 3.0] N (float32[1]).

    Observation keys (batch_size=[]):
        - ``"render"`` (uint8[H, W, 3]): RGB camera frame (when ``"render"`` is in ``obs_keys``).
        - ``"state:qpos"`` (float32[2]): ``[cart_pos (m), pole_angle (rad)]``.
        - ``"state:qvel"`` (float32[2]): ``[cart_vel (m/s), pole_angular_vel (rad/s)]``.

    Reference:
        https://gymnasium.farama.org/environments/mujoco/inverted_pendulum/

    Args:
        obs_keys: Non-empty subset of ``available_obs_keys`` to emit.
        reset_noise_scale: Scale of uniform random perturbations added to initial
            positions and velocities on reset. Must be non-negative. Defaults to ``0.01``.
        physics: Optional :class:`MujocoPhysics` configuration override. Defaults to ``None``.
        obs_transforms: Optional mapping from observation key to pre-buffer transform
            callable (or ``None`` to keep unchanged). Defaults to ``None``.
    """

    def __init__(
        self,
        obs_keys: Sequence[str],
        reset_noise_scale: float = 0.01,
        physics: MujocoPhysics | None = None,
        obs_transforms: Mapping[str, ObsTransform | None] | None = None,
    ) -> None:
        if reset_noise_scale < 0:
            raise ValueError(f"reset_noise_scale must be non-negative, got {reset_noise_scale}.")

        self.reset_noise_scale = reset_noise_scale
        resolved_keys = self._resolve_obs_keys(obs_keys)
        env = gym.make(
            "InvertedPendulum-v5",
            render_mode="rgb_array" if "render" in resolved_keys else None,
            reset_noise_scale=reset_noise_scale,
        )
        super().__init__(env, obs_keys=resolved_keys, physics=physics, obs_transforms=obs_transforms)

    @property
    def available_obs_keys(self) -> tuple[str, ...]:
        return OBS_KEYS

    @cached_property
    def action_spec(self) -> BoundedActionSpec:
        return BoundedActionSpec.from_range(low=-3.0, high=3.0, dim=1)

    def _process_obs(self, raw_obs: np.ndarray) -> dict[str, torch.Tensor]:
        state = torch.from_numpy(np.ascontiguousarray(raw_obs, dtype=np.float32))
        data = {
            "state:qpos": state[0:2],
            "state:qvel": state[2:4],
        }
        if self.render_enabled:
            data["render"] = self._render_frame()
        return data
