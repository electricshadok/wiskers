from functools import cached_property, partial

import gymnasium as gym
import numpy as np
import pytest
import torch
from tensordict import TensorDict

from wiskers.controllers.policy import ContinuousPolicy, DiscretePolicy, Policy, RandomPolicy
from wiskers.controllers.protocol import Controller, validate_controller
from wiskers.data.collector import Collector
from wiskers.data.transforms import EpisodeToTensor
from wiskers.envs.action_spec import ActionSpec, BoundedActionSpec, DiscreteActionSpec
from wiskers.envs.adroit_hand.policies import AdroitHandNeuralPolicy
from wiskers.envs.breakout.policies import BreakoutRandomPolicy
from wiskers.envs.car_racing.policies import CarRacingHeuristicPolicy
from wiskers.envs.franka_kitchen.policies import FrankaKitchenNeuralPolicy
from wiskers.envs.gym_env import GymEnv, action_spec_from_gym
from wiskers.envs.inverted_pendulum.policies import InvertedPendulumNeuralPolicy
from wiskers.envs.shadow_hand.policies import ShadowHandNeuralPolicy


class _DummyEnv(gym.Env):
    def __init__(self, action_space: gym.Space):
        super().__init__()
        self.action_space = action_space
        self.observation_space = gym.spaces.Box(0, 255, (64, 64, 3), dtype=int)

    def reset(self, *, seed=None, options=None):
        return self.observation_space.sample(), {}

    def step(self, action):
        return self.observation_space.sample(), 1.0, False, False, {}


class _ConcretePolicy(Policy):
    def forward(self, obs: TensorDict, step: int = 0) -> torch.Tensor:
        return torch.zeros(self.action_spec.shape, dtype=self.action_spec.dtype)


def test_policy_interface():
    spec = BoundedActionSpec(low=torch.full((2,), -1.0), high=torch.full((2,), 1.0))
    pol = _ConcretePolicy(spec)
    assert pol.action_spec == spec
    assert pol.action_spec.action_dim == 2
    assert not pol.training
    pol.train()
    pol.reset()
    assert pol.training
    pol.eval()
    pol.reset()
    assert not pol.training
    act = pol(TensorDict({"render": torch.zeros(3, 64, 64)}, batch_size=[]))
    assert act.shape == (2,)

    class IncompletePolicy(Policy):
        pass

    with pytest.raises(NotImplementedError):
        IncompletePolicy(DiscreteActionSpec(n=4))(TensorDict({"render": torch.zeros(3, 64, 64)}, batch_size=[]))

    with pytest.raises(TypeError, match="DiscretePolicy requires DiscreteActionSpec"):
        DiscretePolicy(spec)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="ContinuousPolicy requires BoundedActionSpec"):
        ContinuousPolicy(DiscreteActionSpec(n=4))  # type: ignore[arg-type]


def test_random_policy_discrete():
    pol = RandomPolicy(DiscreteActionSpec(n=4))
    assert pol.action_spec.action_dim == 1
    act = pol(TensorDict({"render": torch.zeros(3, 64, 64)}, batch_size=[]))
    assert isinstance(act, torch.Tensor)
    assert act.shape == (1,) and act.dtype == torch.int64
    assert 0 <= act.item() < 4


def test_random_policy_bounded():
    pol = RandomPolicy(
        BoundedActionSpec(
            low=torch.full((5,), -1.0),
            high=torch.full((5,), 1.0),
        )
    )
    assert pol.action_spec.action_dim == 5
    act = pol(TensorDict({"render": torch.zeros(3, 64, 64)}, batch_size=[]))
    assert isinstance(act, torch.Tensor)
    assert act.shape == (5,)
    assert act.dtype == torch.float32


def test_env_policies_inherit_from_policy():
    breakout_pol = BreakoutRandomPolicy(DiscreteActionSpec(n=4))
    car_pol = CarRacingHeuristicPolicy(BoundedActionSpec.from_bounds((-1.0, 0.0, 0.0), (1.0, 1.0, 1.0)))
    adroit_pol = AdroitHandNeuralPolicy(BoundedActionSpec.from_range(-1.0, 1.0, dim=28), image_size=(3, 64, 64))
    franka_pol = FrankaKitchenNeuralPolicy(BoundedActionSpec.from_range(-1.0, 1.0, dim=9), image_size=(3, 64, 64))
    pendulum_pol = InvertedPendulumNeuralPolicy(BoundedActionSpec.from_range(-3.0, 3.0, dim=1))
    shadow_pol = ShadowHandNeuralPolicy(BoundedActionSpec.from_range(-1.0, 1.0, dim=20), image_size=(3, 64, 64))

    assert isinstance(breakout_pol, DiscretePolicy)
    for pol in (car_pol, adroit_pol, franka_pol, pendulum_pol, shadow_pol):
        assert isinstance(pol, ContinuousPolicy)

    for pol in (breakout_pol, car_pol, adroit_pol, franka_pol, pendulum_pol, shadow_pol):
        assert isinstance(pol, Policy)
        pol.reset()

    dummy_obs = TensorDict(
        {
            "render": torch.zeros((3, 64, 64), dtype=torch.float32),
            "state:qpos": torch.zeros(2, dtype=torch.float32),
            "state:qvel": torch.zeros(2, dtype=torch.float32),
        },
        batch_size=[],
    )
    b_act = breakout_pol(dummy_obs, step=0)
    assert isinstance(b_act, torch.Tensor)
    assert b_act.shape == (1,) and b_act.dtype == torch.long
    assert car_pol(dummy_obs, step=0).shape == (3,)
    assert adroit_pol(dummy_obs, step=0).shape == (28,)
    assert franka_pol(dummy_obs, step=0).shape == (9,)
    assert pendulum_pol(dummy_obs, step=0).shape == (1,)
    assert shadow_pol(dummy_obs, step=0).shape == (20,)


class _WrapEnv(GymEnv):
    @property
    def available_obs_keys(self) -> tuple[str, ...]:
        return ("render",)

    @cached_property
    def action_spec(self) -> ActionSpec:
        return action_spec_from_gym(self._gym_env.action_space)

    def _process_obs(self, raw_obs: np.ndarray) -> dict[str, torch.Tensor]:
        return {"render": torch.from_numpy(np.ascontiguousarray(raw_obs))}


def test_collector_policy_env_validation():
    transform = EpisodeToTensor(render_shape=(3, 64, 64), render_range=(0.0, 1.0))

    discrete_env = _WrapEnv(_DummyEnv(gym.spaces.Discrete(4)), obs_keys=["render"])
    discrete_5_env = _WrapEnv(_DummyEnv(gym.spaces.Discrete(5)), obs_keys=["render"])
    car_racing_box_env = _WrapEnv(
        _DummyEnv(
            gym.spaces.Box(
                low=np.array([-1.0, 0.0, 0.0], dtype=np.float32),
                high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            )
        ),
        obs_keys=["render"],
    )
    symmetric_box_env = _WrapEnv(
        _DummyEnv(gym.spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)),
        obs_keys=["render"],
    )

    car_racing_spec = BoundedActionSpec.from_bounds((-1.0, 0.0, 0.0), (1.0, 1.0, 1.0))

    # Discrete env with Continuous policy -> ValueError
    with pytest.raises(ValueError, match="does not match environment action_spec"):
        Collector(env=discrete_env, controller=RandomPolicy(car_racing_spec), transform=transform)

    # Discrete env with wrong discrete cardinality -> ValueError
    with pytest.raises(ValueError, match="does not match environment action_spec"):
        Collector(env=discrete_5_env, controller=BreakoutRandomPolicy(DiscreteActionSpec(n=4)), transform=transform)

    # Bounded env with wrong action_dim -> ValueError
    with pytest.raises(ValueError, match="does not match environment action_spec"):
        Collector(
            env=car_racing_box_env,
            controller=RandomPolicy(BoundedActionSpec.from_range(-1.0, 1.0, dim=9)),
            transform=transform,
        )

    # Bounded env with matching dim (3,) but mismatched bounds -> ValueError
    with pytest.raises(ValueError, match="does not match environment action_spec"):
        Collector(env=symmetric_box_env, controller=RandomPolicy(car_racing_spec), transform=transform)

    # Direct validate_controller calls succeed when specs match exactly
    validate_controller(BreakoutRandomPolicy(discrete_env.action_spec), discrete_env.action_spec)
    validate_controller(CarRacingHeuristicPolicy(car_racing_box_env.action_spec), car_racing_box_env.action_spec)

    # Collector resolves a partial factory by injecting env.action_spec
    factory_collector = Collector(
        env=symmetric_box_env,
        controller=partial(FrankaKitchenNeuralPolicy, image_size=(3, 64, 64)),
        transform=transform,
    )
    assert isinstance(factory_collector.controller, FrankaKitchenNeuralPolicy)
    assert factory_collector.controller.action_spec == symmetric_box_env.action_spec


def test_controller_protocol_supports_policy_and_custom_planner():
    class DummyPlanner:
        def __init__(self, action_spec: BoundedActionSpec) -> None:
            self.action_spec = action_spec
            self.resets = 0

        def reset(self) -> None:
            self.resets += 1

        def __call__(self, obs: TensorDict, step: int = 0) -> torch.Tensor:
            return torch.zeros(self.action_spec.shape, dtype=self.action_spec.dtype)

    spec = BoundedActionSpec(low=torch.full((3,), -1.0), high=torch.full((3,), 1.0))
    planner = DummyPlanner(spec)
    assert isinstance(planner, Controller)
    car_racing_spec = BoundedActionSpec.from_bounds((-1.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    assert isinstance(CarRacingHeuristicPolicy(car_racing_spec), Controller)

    transform = EpisodeToTensor(render_shape=(3, 64, 64), render_range=(0.0, 1.0))
    env = _WrapEnv(_DummyEnv(gym.spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)), obs_keys=["render"])
    collector = Collector(env=env, controller=planner, transform=transform, num_episodes=1, max_steps=3, verbose=False)
    ep = collector.collect_one_episode()

    assert planner.resets == 1
    assert ep.action.shape == (3, 3)
