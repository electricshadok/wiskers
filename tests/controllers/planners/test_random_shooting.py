from functools import cached_property

import gymnasium as gym
import numpy as np
import pytest
import torch
from tensordict import TensorDict

from wiskers.controllers.planners.random_shooting import RandomShootingPlanner
from wiskers.controllers.protocol import Controller
from wiskers.data.collector import Collector
from wiskers.data.transforms import EpisodeToTensor
from wiskers.envs.action_spec import ActionSpec, BoundedActionSpec, DiscreteActionSpec
from wiskers.envs.gym_env import GymEnv, action_spec_from_gym


class TargetDynamicsModel:
    """Toy dynamics model whose imagined return peaks at a target action."""

    def __init__(self, target: torch.Tensor) -> None:
        self.target = target

    def encode_step(
        self,
        obs: TensorDict,
        prev_action: torch.Tensor | None = None,
        state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return torch.zeros(1)

    def imagine_returns(self, state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return -((actions - self.target) ** 2).sum(dim=(-1, -2))


class _DummyBoxEnv(gym.Env):
    def __init__(self, action_dim: int = 2) -> None:
        super().__init__()
        self.observation_space = gym.spaces.Box(0, 255, (8, 8, 3), dtype=np.uint8)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(action_dim,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros((8, 8, 3), dtype=np.uint8), {}

    def step(self, action):
        return np.zeros((8, 8, 3), dtype=np.uint8), 1.0, False, False, {}


def test_random_shooting_conforms_to_controller():
    spec = BoundedActionSpec(low=torch.full((2,), -1.0), high=torch.full((2,), 1.0))
    planner = RandomShootingPlanner(
        model=TargetDynamicsModel(torch.zeros(2)),
        action_spec=spec,
        horizon=4,
        num_samples=32,
    )
    assert isinstance(planner, Controller)
    assert planner.action_spec == spec


def test_random_shooting_action_shape_dtype_and_bounds():
    low = torch.tensor([-2.0, 0.0, -0.5], dtype=torch.float32)
    high = torch.tensor([0.5, 1.0, 0.25], dtype=torch.float32)
    spec = BoundedActionSpec(low=low, high=high)
    planner = RandomShootingPlanner(
        model=TargetDynamicsModel(torch.tensor([-1.0, 0.5, 0.0])),
        action_spec=spec,
        horizon=5,
        num_samples=64,
    )
    obs = TensorDict({"render": torch.zeros(3, 8, 8)}, batch_size=[])
    action = planner(obs, step=0)

    assert action.shape == (3,)
    assert action.dtype == torch.float32
    assert torch.all(action >= low) and torch.all(action <= high)


def test_random_shooting_selects_high_return_action():
    torch.manual_seed(0)
    target = torch.tensor([0.8, -0.7])
    spec = BoundedActionSpec(low=torch.full((2,), -1.0), high=torch.full((2,), 1.0))
    planner = RandomShootingPlanner(
        model=TargetDynamicsModel(target),
        action_spec=spec,
        horizon=3,
        num_samples=512,
    )
    obs = TensorDict({"render": torch.zeros(3, 8, 8)}, batch_size=[])
    action = planner(obs, step=0)

    assert torch.linalg.norm(action - target) < 0.35


def test_random_shooting_invalid_action_spec():
    model = TargetDynamicsModel(torch.zeros(2))
    with pytest.raises(TypeError, match="BoundedActionSpec"):
        RandomShootingPlanner(model=model, action_spec=DiscreteActionSpec(n=4))  # type: ignore[arg-type]


def test_random_shooting_collector_integration():
    class _WrapEnv(GymEnv):
        @property
        def available_obs_keys(self) -> tuple[str, ...]:
            return ("render",)

        @cached_property
        def action_spec(self) -> ActionSpec:
            return action_spec_from_gym(self._gym_env.action_space)

        def _process_obs(self, raw_obs: np.ndarray) -> dict[str, torch.Tensor]:
            return {"render": torch.from_numpy(np.ascontiguousarray(raw_obs))}

    torch.manual_seed(0)
    env = _WrapEnv(_DummyBoxEnv(action_dim=2), obs_keys=["render"])
    assert isinstance(env.action_spec, BoundedActionSpec)
    planner = RandomShootingPlanner(
        model=TargetDynamicsModel(torch.tensor([0.5, -0.5])),
        action_spec=env.action_spec,
        horizon=4,
        num_samples=64,
    )
    transform = EpisodeToTensor(render_shape=(3, 8, 8), render_range=(0.0, 1.0))

    collector = Collector(env=env, controller=planner, transform=transform, num_episodes=1, max_steps=6, verbose=False)
    ep = collector.collect_one_episode()

    assert ep.action.shape == (6, 2)
    assert ep.action.dtype == torch.float32
    assert torch.all(ep.action >= -1.0) and torch.all(ep.action <= 1.0)
