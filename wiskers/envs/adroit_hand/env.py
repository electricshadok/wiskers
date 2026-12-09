"""
AdroitHand-v1 environment with visual camera observations.
"""

from collections.abc import Mapping

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch

from wiskers.envs.gym_env import ObsFieldTransform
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


class AdroitHandEnv(MujocoEnv):
    """
    AdroitHand-v1 environment emitting multi-modal TensorDict observations.

    Observation keys (batch_size=[]):
        - ``"render"`` (uint8[H, W, 3]): RGB camera frame (when ``render=True``).
        - ``"state:hand"`` (float32[N]): Arm, wrist, and finger joint angles
          (``N=27`` door, ``26`` hammer, ``24`` pen, ``30`` relocate).
        - ``"state:obj"`` (float32[M]): Object/target state and velocities
          (``M=12`` door, ``20`` hammer, ``21`` pen, ``9`` relocate).

    Reference:
        https://robotics.farama.org/envs/adroit_hand/

    Args:
        task: Manipulation task ('door', 'hammer', 'pen', 'relocate'). Defaults to 'door'.
        physics: Optional :class:`MujocoPhysics` configuration override. Defaults to ``None``.
        obs_fields: Optional mapping from observation field name to per-field transform
            callable (or ``None`` to keep unchanged). Defaults to ``None``.
        render: Whether to enable camera rendering and emit ``"render"`` observations.
            Defaults to ``True``.
    """

    obs_keys: tuple[str, ...] = ("render", "state:hand", "state:obj")

    def __init__(
        self,
        task: str = "door",
        physics: MujocoPhysics | None = None,
        obs_fields: Mapping[str, ObsFieldTransform | None] | None = None,
        render: bool = True,
    ) -> None:
        gym.register_envs(gymnasium_robotics)

        task_key = task.lower().strip()
        if task_key not in AVAILABLE_TASKS:
            raise ValueError(f"Unknown task '{task}'. Available tasks: {list(AVAILABLE_TASKS.keys())}")

        self.task = task_key
        self._hand_dim = HAND_DIM[task_key]

        env = gym.make(
            AVAILABLE_TASKS[task_key],
            render_mode="rgb_array" if render else None,
        )
        super().__init__(env, physics=physics, obs_fields=obs_fields, render=render)

    def _state_obs(self, raw_obs: np.ndarray) -> dict[str, torch.Tensor]:
        state = torch.from_numpy(np.ascontiguousarray(raw_obs, dtype=np.float32))
        n = self._hand_dim
        return {
            "state:hand": state[:n],
            "state:obj": state[n:],
        }
