"""
Shared base wrapper for MuJoCo Gymnasium environments.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self

import gymnasium as gym
import mujoco
import numpy as np
import torch

from wiskers.envs.gym_env import GymEnv, ObsTransform


@dataclass(frozen=True)
class _NominalPhysics:
    """Snapshot of an environment's untouched nominal MuJoCo XML physics values."""

    gravity: np.ndarray
    timestep: float
    geom_friction: np.ndarray
    body_mass: np.ndarray
    body_inertia: np.ndarray
    dof_damping: np.ndarray

    @classmethod
    def from_model(cls, model: Any) -> Self:
        return cls(
            gravity=model.opt.gravity.copy(),
            timestep=float(model.opt.timestep),
            geom_friction=model.geom_friction.copy(),
            body_mass=model.body_mass.copy(),
            body_inertia=model.body_inertia.copy(),
            dof_damping=model.dof_damping.copy(),
        )


@dataclass(frozen=True)
class MujocoPhysics:
    """
    Deterministic MuJoCo physics overrides applied relative to nominal XML values.

    Any field left as ``None`` keeps the environment's nominal XML value (or restores it
    when passed to ``MujocoEnv.apply_physics``).

    Args:
        gravity: Optional 3-element ``(gx, gy, gz)`` gravity vector in m/s² written to
            ``model.opt.gravity``.
        timestep: Optional simulation timestep in seconds (> 0) written to ``model.opt.timestep``.
        friction_scale: Optional non-negative multiplier applied to nominal ``model.geom_friction``.
        mass_scale: Optional positive multiplier applied to nominal ``model.body_mass`` and
            ``model.body_inertia``.
        damping_scale: Optional non-negative multiplier applied to nominal ``model.dof_damping``.
    """

    gravity: Sequence[float] | None = None
    timestep: float | None = None
    friction_scale: float | None = None
    mass_scale: float | None = None
    damping_scale: float | None = None

    def __post_init__(self) -> None:
        if self.gravity is not None and len(self.gravity) != 3:
            raise ValueError(f"gravity must have length 3, got {len(self.gravity)}.")
        if self.timestep is not None and self.timestep <= 0:
            raise ValueError(f"timestep must be positive, got {self.timestep}.")
        if self.friction_scale is not None and self.friction_scale < 0:
            raise ValueError(f"friction_scale must be non-negative, got {self.friction_scale}.")
        if self.mass_scale is not None and self.mass_scale <= 0:
            raise ValueError(f"mass_scale must be positive, got {self.mass_scale}.")
        if self.damping_scale is not None and self.damping_scale < 0:
            raise ValueError(f"damping_scale must be non-negative, got {self.damping_scale}.")

    def apply(self, model: Any, data: Any, nominal: _NominalPhysics) -> None:
        """Apply these overrides onto ``model``/``data`` relative to ``nominal`` XML values."""
        model.opt.gravity[:] = self.gravity if self.gravity is not None else nominal.gravity
        model.opt.timestep = self.timestep if self.timestep is not None else nominal.timestep
        model.geom_friction[:] = nominal.geom_friction * (
            self.friction_scale if self.friction_scale is not None else 1.0
        )
        mass_scale = self.mass_scale if self.mass_scale is not None else 1.0
        model.body_mass[:] = nominal.body_mass * mass_scale
        model.body_inertia[:] = nominal.body_inertia * mass_scale
        model.dof_damping[:] = nominal.dof_damping * (self.damping_scale if self.damping_scale is not None else 1.0)
        mujoco.mj_setConst(model, data)


class MujocoEnv(GymEnv):
    """
    Base adapter for MuJoCo-backed Gymnasium environments.

    Centralizes visual frame rendering via ``_render_frame()`` and exposes
    deterministic YAML-configurable physics overrides via :class:`MujocoPhysics`.

    Args:
        env: Underlying MuJoCo Gymnasium environment.
        obs_keys: Non-empty subset of ``available_obs_keys`` to emit. Including ``"render"``
            enables MuJoCo camera rendering; omitting it skips OpenGL renderer setup.
        physics: Optional :class:`MujocoPhysics` configuration applied on top of
            the environment's nominal XML physics. Defaults to ``None``.
        obs_transforms: Optional mapping from observation key to pre-buffer transform
            callable (or ``None`` to keep unchanged). Defaults to ``None``.
    """

    def __init__(
        self,
        env: gym.Env,
        obs_keys: Sequence[str],
        physics: MujocoPhysics | None = None,
        obs_transforms: Mapping[str, ObsTransform | None] | None = None,
    ) -> None:
        super().__init__(env, obs_keys=obs_keys, obs_transforms=obs_transforms)

        self._nominal_physics: _NominalPhysics = _NominalPhysics.from_model(self.model)
        self._physics: MujocoPhysics = MujocoPhysics()
        if physics is not None:
            self.apply_physics(physics)

    @property
    def model(self) -> Any:
        """Return the underlying MuJoCo ``MjModel``."""
        mj_model = getattr(self._gym_env.unwrapped, "model", None)
        if mj_model is None:
            raise RuntimeError(f"{type(self).__name__} underlying env has no MuJoCo model.")
        return mj_model

    @property
    def data(self) -> Any:
        """Return the underlying MuJoCo ``MjData``."""
        mj_data = getattr(self._gym_env.unwrapped, "data", None)
        if mj_data is None:
            raise RuntimeError(f"{type(self).__name__} underlying env has no MuJoCo data.")
        return mj_data

    @property
    def physics(self) -> MujocoPhysics:
        """Return the active :class:`MujocoPhysics` configuration."""
        return self._physics

    @property
    def gravity(self) -> tuple[float, float, float]:
        """Return the current ``(gx, gy, gz)`` gravity vector in m/s²."""
        g = self.model.opt.gravity
        return (float(g[0]), float(g[1]), float(g[2]))

    @property
    def timestep(self) -> float:
        """Return the current simulation timestep in seconds."""
        return float(self.model.opt.timestep)

    def apply_physics(self, physics: MujocoPhysics) -> None:
        """Apply ``physics`` overrides relative to the snapshotted nominal XML values."""
        physics.apply(self.model, self.data, self._nominal_physics)
        self._physics = physics

    def _render_frame(self) -> torch.Tensor:
        """Render an RGB frame from the underlying MuJoCo env as a ``uint8`` tensor."""
        frame = self._gym_env.render()
        if frame is None:
            raise RuntimeError(f"{type(self).__name__} render() returned None. Ensure render_mode='rgb_array'.")
        return torch.from_numpy(np.ascontiguousarray(frame, dtype=np.uint8))
