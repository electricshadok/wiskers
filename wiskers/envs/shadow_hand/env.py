"""
Shadow Dexterous Hand environments with visual camera observations.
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


AVAILABLE_TASKS: dict[str, str] = {
    "reach": "HandReach-v3",
    "block": "HandManipulateBlock-v1",
    "egg": "HandManipulateEgg-v1",
    "pen": "HandManipulatePen-v1",
}

_REACH_OBS_KEYS: tuple[str, ...] = (
    "render",
    "state:hand_qpos",
    "state:hand_qvel",
    "state:achieved_goal",
    "state:desired_goal",
)
_MANIPULATE_OBS_KEYS: tuple[str, ...] = (
    "render",
    "state:hand_qpos",
    "state:hand_qvel",
    "state:obj_qvel",
    "state:achieved_goal",
    "state:desired_goal",
)
TASK_OBS_KEYS: dict[str, tuple[str, ...]] = {
    "reach": _REACH_OBS_KEYS,
    "block": _MANIPULATE_OBS_KEYS,
    "egg": _MANIPULATE_OBS_KEYS,
    "pen": _MANIPULATE_OBS_KEYS,
}


class ShadowHandEnv(MujocoEnv):
    """
    Shadow Dexterous Hand environment emitting multi-modal TensorDict observations.

    Action space:
        Continuous 20D joint targets in [-1.0, 1.0] (float32[20]).

    Observation keys (batch_size=[]):
        - ``"render"`` (uint8[H, W, 3]): RGB camera frame (when ``"render"`` is in ``obs_keys``).
        - ``"state:hand_qpos"`` (float32[24]): Hand and wrist joint angles.
        - ``"state:hand_qvel"`` (float32[24]): Hand and wrist joint velocities.
        - ``"state:obj_qvel"`` (float32[6]): Object linear/angular velocity (manipulation tasks only).
        - ``"state:achieved_goal"`` (float32[G]): Current object pose (``G=7``) or fingertip positions (``G=15``).
        - ``"state:desired_goal"`` (float32[G]): Target object pose (``G=7``) or fingertip positions (``G=15``).

    Reference:
        https://robotics.farama.org/envs/shadow_dexterous_hand/

    Args:
        obs_keys: Non-empty subset of ``available_obs_keys`` to emit.
        task: Shadow Hand task ('reach', 'block', 'egg', 'pen'). Defaults to 'block'.
        show_target: Whether to render the translucent goal/target overlay in camera frames.
            Defaults to ``False``.
        physics: Optional :class:`MujocoPhysics` configuration override. Defaults to ``None``.
        obs_transforms: Optional mapping from observation key to pre-buffer transform
            callable (or ``None`` to keep unchanged). Defaults to ``None``.
    """

    def __init__(
        self,
        obs_keys: Sequence[str],
        task: str = "block",
        show_target: bool = False,
        physics: MujocoPhysics | None = None,
        obs_transforms: Mapping[str, ObsTransform | None] | None = None,
    ) -> None:
        patch_mujoco_joint_eq()
        gym.register_envs(gymnasium_robotics)

        task_key = task.lower().strip()
        if task_key not in AVAILABLE_TASKS:
            raise ValueError(f"Unknown task '{task}'. Available tasks: {list(AVAILABLE_TASKS.keys())}")

        self.task = task_key
        self.show_target = show_target

        resolved_keys = self._resolve_obs_keys(obs_keys)
        env = gym.make(
            AVAILABLE_TASKS[task_key],
            render_mode="rgb_array" if "render" in resolved_keys else None,
        )
        super().__init__(env, obs_keys=resolved_keys, physics=physics, obs_transforms=obs_transforms)

        if self.render_enabled and not show_target:
            self._hide_target_visuals()

    @property
    def available_obs_keys(self) -> tuple[str, ...]:
        return TASK_OBS_KEYS[self.task]

    @cached_property
    def action_spec(self) -> BoundedActionSpec:
        return BoundedActionSpec.from_range(low=-1.0, high=1.0, dim=20)

    def _hide_target_visuals(self) -> None:
        """Set alpha=0 on target geoms, materials, and sites so goal markers are hidden in renders."""
        model = self.model
        for i in range(model.ngeom):
            if "target" in model.geom(i).name:
                model.geom_rgba[i, 3] = 0.0
        for i in range(model.nmat):
            if "target" in model.mat(i).name:
                model.mat_rgba[i, 3] = 0.0
        for i in range(model.nsite):
            if "target" in model.site(i).name:
                model.site_rgba[i, 3] = 0.0

    def _process_obs(self, raw_obs: dict[str, Any]) -> dict[str, torch.Tensor]:
        obs_vec = torch.from_numpy(np.ascontiguousarray(raw_obs["observation"], dtype=np.float32))
        achieved = torch.from_numpy(np.ascontiguousarray(raw_obs["achieved_goal"], dtype=np.float32))
        desired = torch.from_numpy(np.ascontiguousarray(raw_obs["desired_goal"], dtype=np.float32))

        data: dict[str, torch.Tensor] = {
            "state:hand_qpos": obs_vec[0:24],
            "state:hand_qvel": obs_vec[24:48],
            "state:achieved_goal": achieved,
            "state:desired_goal": desired,
        }
        if self.task != "reach":
            data["state:obj_qvel"] = obs_vec[48:54]
        if self.render_enabled:
            data["render"] = self._render_frame()

        return data
