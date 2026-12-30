from functools import cached_property

import gymnasium as gym
import numpy as np
import pytest
import torch
from tensordict import TensorDict

from wiskers.controllers.planners.base import DynamicsModel, Planner
from wiskers.controllers.protocol import Controller
from wiskers.data.collector import Collector
from wiskers.data.transforms import EpisodeToTensor
from wiskers.envs.action_spec import ActionSpec, BoundedActionSpec
from wiskers.envs.gym_env import GymEnv, action_spec_from_gym


def _box_spec(dim: int) -> BoundedActionSpec:
    return BoundedActionSpec(
        low=torch.full((dim,), -1.0, dtype=torch.float32),
        high=torch.full((dim,), 1.0, dtype=torch.float32),
    )


class DummyDynamicsModel:
    """Minimal toy dynamics model recording encode_step calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[torch.Tensor | None, int | None]] = []

    def encode_step(
        self,
        obs: TensorDict,
        prev_action: torch.Tensor | None = None,
        state: int | None = None,
    ) -> int:
        self.calls.append((prev_action, state))
        return 1 if state is None else state + 1

    def imagine_returns(self, state: int, actions: torch.Tensor) -> torch.Tensor:
        return -(actions**2).sum(dim=(-1, -2))


class ZeroPlanner(Planner):
    """Concrete minimal Planner returning zeros."""

    def plan(self, state: int) -> torch.Tensor:
        return torch.zeros(self.action_spec.shape, dtype=self.action_spec.dtype)


class _DummyBoxEnv(gym.Env):
    def __init__(self, action_dim: int = 2) -> None:
        super().__init__()
        self.observation_space = gym.spaces.Box(0, 255, (8, 8, 3), dtype=np.uint8)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(action_dim,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros((8, 8, 3), dtype=np.uint8), {}

    def step(self, action):
        return np.zeros((8, 8, 3), dtype=np.uint8), 0.0, False, False, {}


def test_planner_is_abstract():
    model = DummyDynamicsModel()
    assert isinstance(model, DynamicsModel)
    with pytest.raises(TypeError):
        Planner(model=model, action_spec=_box_spec(2))  # type: ignore[abstract]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"horizon": 0},
        {"num_samples": 0},
    ],
)
def test_planner_invalid_args(kwargs):
    with pytest.raises(ValueError):
        ZeroPlanner(model=DummyDynamicsModel(), action_spec=_box_spec(2), **kwargs)


def test_planner_conforms_to_controller_and_tracks_state():
    model = DummyDynamicsModel()
    spec = _box_spec(3)
    planner = ZeroPlanner(model=model, action_spec=spec, horizon=5, num_samples=16)

    assert isinstance(planner, Controller)
    assert planner.action_spec == spec
    assert planner.action_spec.action_dim == 3

    obs = TensorDict({"render": torch.zeros(3, 8, 8)}, batch_size=[])
    a0 = planner(obs, step=0)
    assert a0.shape == (3,)
    assert model.calls[-1] == (None, None)

    a1 = planner(obs, step=1)
    assert a1.shape == (3,)
    assert model.calls[-1][1] == 1
    assert torch.equal(model.calls[-1][0], a0)

    # Calling with step=0 resets episodic state automatically
    planner(obs, step=0)
    assert model.calls[-1] == (None, None)


def test_planner_works_with_collector():
    class _WrapEnv(GymEnv):
        @property
        def available_obs_keys(self) -> tuple[str, ...]:
            return ("render",)

        @cached_property
        def action_spec(self) -> ActionSpec:
            return action_spec_from_gym(self._gym_env.action_space)

        def _process_obs(self, raw_obs: np.ndarray) -> dict[str, torch.Tensor]:
            return {"render": torch.from_numpy(np.ascontiguousarray(raw_obs))}

    env = _WrapEnv(_DummyBoxEnv(action_dim=2), obs_keys=["render"])
    assert isinstance(env.action_spec, BoundedActionSpec)
    planner = ZeroPlanner(model=DummyDynamicsModel(), action_spec=env.action_spec, horizon=4, num_samples=8)
    transform = EpisodeToTensor(render_shape=(3, 8, 8), render_range=(0.0, 1.0))

    collector = Collector(env=env, controller=planner, transform=transform, num_episodes=1, max_steps=5, verbose=False)
    ep = collector.collect_one_episode()
    assert ep.action.shape == (5, 2)
