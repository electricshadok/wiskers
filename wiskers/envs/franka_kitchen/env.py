"""
FrankaKitchen-v1 environment with visual camera observations.
"""

from collections.abc import Mapping, Sequence
from functools import cached_property
from typing import Any

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch

from wiskers.envs.action_spec import BoundedActionSpec
from wiskers.envs.gym_env import ObsTransform
from wiskers.envs.mujoco_env import MujocoEnv, MujocoPhysics
from wiskers.envs.utils import patch_mujoco_joint_eq


AVAILABLE_TASKS: tuple[str, ...] = (
    "bottom burner",
    "top burner",
    "light switch",
    "slide cabinet",
    "hinge cabinet",
    "microwave",
    "kettle",
)

OBS_KEYS: tuple[str, ...] = (
    "render",
    "state:robot_qpos",
    "state:robot_qvel",
    "state:obj_qpos",
    "state:obj_qvel",
)


class FrankaKitchenEnv(MujocoEnv):
    """
    FrankaKitchen-v1 environment emitting multi-modal TensorDict observations.

    Action space:
        Continuous 9D joint velocities in [-1.0, 1.0] (float32[9]) — 7 arm joints + 2 gripper joints.

    Observation keys (batch_size=[]):
        - ``"render"`` (uint8[H, W, 3]): RGB camera frame (when ``"render"`` is in ``obs_keys``).
        - ``"state:robot_qpos"`` (float32[9]): ``observation[0:9]`` — 7 Panda arm joint
          angles (rad) + 2 gripper finger translations (m).
        - ``"state:robot_qvel"`` (float32[9]): ``observation[9:18]`` — 7 Panda arm joint
          angular velocities (rad/s) + 2 gripper finger linear velocities (m/s).
        - ``"state:obj_qpos"`` (float32[21]): ``observation[18:39]`` — kitchen object
          positions/orientations (4 burners [8], light switch [2], slide cabinet [1],
          2 hinge cabinets [2], microwave door [1], kettle (x, y, z) [3] +
          quaternion (qx, qy, qz, qw) [4]).
        - ``"state:obj_qvel"`` (float32[20]): ``observation[39:59]`` — kitchen object
          velocities (4 burners [8], light switch [2], slide cabinet [1],
          2 hinge cabinets [2], microwave door [1], kettle linear [3] + angular [3]
          velocity).

    Reference:
        https://robotics.farama.org/envs/franka_kitchen/franka_kitchen/

    Args:
        obs_keys: Non-empty subset of ``available_obs_keys`` to emit.
        tasks_to_complete: Subtasks for the robot to complete. Defaults to ``('microwave',)``.
        physics: Optional :class:`MujocoPhysics` configuration override. Defaults to ``None``.
        obs_transforms: Optional mapping from observation key to pre-buffer transform
            callable (or ``None`` to keep unchanged). Defaults to ``None``.
    """

    def __init__(
        self,
        obs_keys: Sequence[str],
        tasks_to_complete: Sequence[str] | None = ("microwave",),
        physics: MujocoPhysics | None = None,
        obs_transforms: Mapping[str, ObsTransform | None] | None = None,
    ) -> None:
        patch_mujoco_joint_eq()
        gym.register_envs(gymnasium_robotics)

        tasks = list(tasks_to_complete) if tasks_to_complete is not None else ["microwave"]
        for task in tasks:
            if task not in AVAILABLE_TASKS:
                raise ValueError(f"Unknown task '{task}'. Available tasks: {list(AVAILABLE_TASKS)}")

        resolved_keys = self._resolve_obs_keys(obs_keys)
        env = gym.make(
            "FrankaKitchen-v1",
            tasks_to_complete=tasks,
            render_mode="rgb_array" if "render" in resolved_keys else None,
        )
        super().__init__(env, obs_keys=resolved_keys, physics=physics, obs_transforms=obs_transforms)

    @property
    def available_obs_keys(self) -> tuple[str, ...]:
        return OBS_KEYS

    @cached_property
    def action_spec(self) -> BoundedActionSpec:
        return BoundedActionSpec.from_range(low=-1.0, high=1.0, dim=9)

    def _process_obs(self, raw_obs: dict[str, Any]) -> dict[str, torch.Tensor]:
        state = torch.from_numpy(np.ascontiguousarray(raw_obs["observation"], dtype=np.float32))
        data = {
            "state:robot_qpos": state[0:9],
            "state:robot_qvel": state[9:18],
            "state:obj_qpos": state[18:39],
            "state:obj_qvel": state[39:59],
        }
        if self.render_enabled:
            data["render"] = self._render_frame()
        return data
