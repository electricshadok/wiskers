"""
AdroitHand-v1 environment with visual camera observations.
"""

from collections.abc import Mapping, Sequence
from functools import cached_property

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch

from wiskers.envs.action_spec import BoundedActionSpec
from wiskers.envs.gym_env import ObsTransform
from wiskers.envs.mujoco_env import MujocoEnv, MujocoPhysics


AVAILABLE_TASKS: dict[str, str] = {
    "door": "AdroitHandDoor-v1",
    "hammer": "AdroitHandHammer-v1",
    "pen": "AdroitHandPen-v1",
    "relocate": "AdroitHandRelocate-v1",
}

HAND_DIM: dict[str, int] = {
    "door": 27,
    "hammer": 26,
    "pen": 24,
    "relocate": 30,
}

ACTION_DIM: dict[str, int] = {
    "door": 28,
    "hammer": 26,
    "pen": 24,
    "relocate": 30,
}

OBS_KEYS: tuple[str, ...] = ("render", "state:hand", "state:obj")


class AdroitHandEnv(MujocoEnv):
    """
    AdroitHand-v1 environment emitting multi-modal TensorDict observations.

    Action space:
        Continuous N-D joint targets in [-1.0, 1.0] (float32[N])
        (``N=28`` door, ``26`` hammer, ``24`` pen, ``30`` relocate).

    Observation keys (batch_size=[]):
        - ``"render"`` (uint8[H, W, 3]): RGB camera frame (when ``"render"`` is in ``obs_keys``).
        - ``"state:hand"`` (float32[N]): Arm, wrist, and finger joint angles
          (``N=27`` door, ``26`` hammer, ``24`` pen, ``30`` relocate).
        - ``"state:obj"`` (float32[M]): Object/target state and velocities
          (``M=12`` door, ``20`` hammer, ``21`` pen, ``9`` relocate).

    Reference:
        https://robotics.farama.org/envs/adroit_hand/

    Args:
        obs_keys: Non-empty subset of ``available_obs_keys`` to emit.
        task: Manipulation task ('door', 'hammer', 'pen', 'relocate'). Defaults to 'door'.
        physics: Optional :class:`MujocoPhysics` configuration override. Defaults to ``None``.
        obs_transforms: Optional mapping from observation key to pre-buffer transform
            callable (or ``None`` to keep unchanged). Defaults to ``None``.
    """

    def __init__(
        self,
        obs_keys: Sequence[str],
        task: str = "door",
        physics: MujocoPhysics | None = None,
        obs_transforms: Mapping[str, ObsTransform | None] | None = None,
    ) -> None:
        gym.register_envs(gymnasium_robotics)

        task_key = task.lower().strip()
        if task_key not in AVAILABLE_TASKS:
            raise ValueError(f"Unknown task '{task}'. Available tasks: {list(AVAILABLE_TASKS.keys())}")

        self.task = task_key
        self._hand_dim = HAND_DIM[task_key]

        resolved_keys = self._resolve_obs_keys(obs_keys)
        env = gym.make(
            AVAILABLE_TASKS[task_key],
            render_mode="rgb_array" if "render" in resolved_keys else None,
        )
        super().__init__(env, obs_keys=resolved_keys, physics=physics, obs_transforms=obs_transforms)

    @property
    def available_obs_keys(self) -> tuple[str, ...]:
        return OBS_KEYS

    @cached_property
    def action_spec(self) -> BoundedActionSpec:
        return BoundedActionSpec.from_range(low=-1.0, high=1.0, dim=ACTION_DIM[self.task])

    def _process_obs(self, raw_obs: np.ndarray) -> dict[str, torch.Tensor]:
        state = torch.from_numpy(np.ascontiguousarray(raw_obs, dtype=np.float32))
        n = self._hand_dim
        data = {
            "state:hand": state[:n],
            "state:obj": state[n:],
        }
        if self.render_enabled:
            data["render"] = self._render_frame()
        return data
