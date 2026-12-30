from functools import cached_property

import gymnasium as gym
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from tensordict import TensorDict

from wiskers.controllers.policy import ContinuousPolicy, DiscretePolicy
from wiskers.data.buffer import ReplayBuffer
from wiskers.data.collector import Collector
from wiskers.data.storage import ListStorage
from wiskers.data.transforms import EpisodeToTensor
from wiskers.envs.action_spec import ActionSpec, BoundedActionSpec, DiscreteActionSpec
from wiskers.envs.gym_env import GymEnv, action_spec_from_gym


class DummyPolicy(DiscretePolicy):
    def __init__(self) -> None:
        super().__init__(DiscreteActionSpec(n=4))

    def forward(self, obs: TensorDict, step: int = 0) -> torch.Tensor:
        assert isinstance(obs, TensorDict)
        return torch.tensor([0], dtype=torch.long)


class DummyContinuousPolicy(ContinuousPolicy):
    def __init__(self) -> None:
        super().__init__(
            BoundedActionSpec(
                low=torch.full((2,), -1.0, dtype=torch.float32),
                high=torch.full((2,), 1.0, dtype=torch.float32),
            )
        )

    def forward(self, obs: TensorDict, step: int = 0) -> torch.Tensor:
        assert isinstance(obs, TensorDict)
        return torch.tensor([0.25, -0.75], dtype=torch.float32)


class DummyDiscreteEnv(gym.Env):
    def __init__(self, step_limit: int = 10):
        super().__init__()
        self.action_space = gym.spaces.Discrete(4)
        self.observation_space = gym.spaces.Box(0, 255, (16, 16, 3), dtype=np.uint8)
        self.step_limit = step_limit
        self.current_step = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        return np.zeros((16, 16, 3), dtype=np.uint8), {}

    def step(self, action):
        self.current_step += 1
        obs = np.full((16, 16, 3), self.current_step, dtype=np.uint8)
        reward = 1.0
        terminated = self.current_step >= self.step_limit
        truncated = False
        return obs, reward, terminated, truncated, {}


class DummyContinuousEnv(gym.Env):
    def __init__(self, step_limit: int = 15):
        super().__init__()
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(0, 255, (16, 16, 3), dtype=np.uint8)
        self.step_limit = step_limit
        self.current_step = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        return np.ones((16, 16, 3), dtype=np.uint8), {}

    def step(self, action):
        self.current_step += 1
        obs = np.ones((16, 16, 3), dtype=np.uint8)
        reward = 0.5
        terminated = self.current_step >= self.step_limit
        truncated = False
        return obs, reward, terminated, truncated, {}


class DummyGymWrapper(GymEnv):
    @property
    def available_obs_keys(self) -> tuple[str, ...]:
        return ("render",)

    @cached_property
    def action_spec(self) -> ActionSpec:
        return action_spec_from_gym(self._gym_env.action_space)

    def _process_obs(self, raw_obs: np.ndarray) -> dict[str, torch.Tensor]:
        return {"render": torch.from_numpy(np.ascontiguousarray(raw_obs))}


def test_collector_collect_one_episode_no_args():
    """collect_one_episode takes no parameters and uses self.env, self.policy, self.max_steps."""
    env = DummyGymWrapper(DummyDiscreteEnv(step_limit=8), obs_keys=["render"])
    transform = EpisodeToTensor(render_shape=(3, 16, 16), render_range=(0.0, 1.0))
    collector = Collector(env=env, controller=DummyPolicy(), transform=transform, max_steps=20, verbose=False)
    episode = collector.collect_one_episode()

    assert len(episode) == 8
    assert episode.is_valid()
    assert episode.obs.batch_size == torch.Size([8])
    assert episode["next", "obs"].batch_size == torch.Size([8])
    assert episode.action.shape == (8, 1)
    assert episode.action.dtype == torch.int64
    assert episode.reward.shape == (8, 1)
    assert episode.done.shape == (8, 1)
    assert episode.terminated.shape == (8, 1)
    assert episode.truncated.shape == (8, 1)
    assert episode.terminated[-1].item() is True
    assert episode.terminated[:-1].any().item() is False
    assert episode.truncated.any().item() is False
    assert torch.equal(episode.done, episode.terminated | episode.truncated)


def test_collector_terminated_and_truncated_distinction():
    """Verify that Gymnasium terminated and truncated flags flow accurately into Episode."""

    class TruncatedEnv(gym.Env):
        metadata = {}

        def __init__(self):
            super().__init__()
            self.observation_space = gym.spaces.Box(0, 255, shape=(16, 16, 3), dtype=np.uint8)
            self.action_space = gym.spaces.Discrete(4)
            self.step_count = 0

        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            self.step_count = 0
            return np.zeros((16, 16, 3), dtype=np.uint8), {}

        def step(self, action):
            self.step_count += 1
            terminated = False
            truncated = self.step_count >= 5
            return np.ones((16, 16, 3), dtype=np.uint8), 1.0, terminated, truncated, {}

    env = DummyGymWrapper(TruncatedEnv(), obs_keys=["render"])
    transform = EpisodeToTensor(render_shape=(3, 16, 16), render_range=(0.0, 1.0))
    collector = Collector(env=env, controller=DummyPolicy(), transform=transform, max_steps=20, verbose=False)
    episode = collector.collect_one_episode()

    assert len(episode) == 5
    assert episode.terminated.any().item() is False
    assert episode.truncated[-1].item() is True
    assert episode.truncated[:-1].any().item() is False
    assert episode.done[-1].item() is True
    assert torch.equal(episode.done, episode.terminated | episode.truncated)


def test_collector_max_steps_clamping():
    """Collector clamps rollouts at max_steps if environment does not terminate earlier."""
    env = DummyGymWrapper(DummyDiscreteEnv(step_limit=50), obs_keys=["render"])
    transform = EpisodeToTensor(render_shape=(3, 16, 16), render_range=(0.0, 1.0))
    collector = Collector(env=env, controller=DummyPolicy(), transform=transform, max_steps=12, verbose=False)
    episode = collector.collect_one_episode()

    assert len(episode) == 12


def test_collector_min_steps_filtering():
    """Episodes shorter than min_steps are discarded until num_episodes valid ones are collected."""

    class FlakyEnv(DummyDiscreteEnv):
        def __init__(self):
            super().__init__()
            self.resets = 0

        def reset(self, seed=None, options=None):
            self.resets += 1
            # Every other episode terminates early at 3 steps, valid episodes terminate at 15 steps
            self.step_limit = 3 if self.resets % 2 == 1 else 15
            return super().reset(seed=seed)

    env = DummyGymWrapper(FlakyEnv(), obs_keys=["render"])
    buffer = ReplayBuffer(storage=ListStorage(max_size=10))
    transform = EpisodeToTensor(render_shape=(3, 16, 16), render_range=(0.0, 1.0))
    collector = Collector(
        env=env,
        controller=DummyPolicy(),
        transform=transform,
        num_episodes=3,
        min_steps=10,  # Must reject 3-step episodes
        max_steps=50,
        verbose=False,
    )
    total_steps = collector.collect(buffer)

    assert buffer.num_episodes == 3
    assert total_steps == 45  # 3 * 15
    for ep in buffer.episodes:
        assert len(ep) >= 10


def test_collector_continuous_actions():
    """Collector properly formats continuous array actions."""
    env = DummyGymWrapper(DummyContinuousEnv(step_limit=6), obs_keys=["render"])
    buffer = ReplayBuffer(storage=ListStorage(max_size=5))
    transform = EpisodeToTensor(render_shape=(3, 16, 16), render_range=(0.0, 1.0))
    collector = Collector(
        env=env,
        controller=DummyContinuousPolicy(),
        transform=transform,
        num_episodes=2,
        verbose=False,
    )
    total_steps = collector.collect(buffer)

    assert total_steps == 12
    assert buffer.num_episodes == 2
    assert buffer[0].action.shape == (6, 2)
    assert buffer[0].action.dtype == torch.float32


def test_collector_collect_one_episode_with_idx():
    """collect_one_episode accepts an explicit episode_idx parameter."""
    env = DummyGymWrapper(DummyDiscreteEnv(step_limit=4), obs_keys=["render"])
    transform = EpisodeToTensor(render_shape=(3, 16, 16), render_range=(0.0, 1.0))
    collector = Collector(env=env, controller=DummyPolicy(), transform=transform, seed=10, max_steps=20, verbose=False)
    ep0 = collector.collect_one_episode(episode_idx=0)
    ep5 = collector.collect_one_episode(episode_idx=5)
    assert len(ep0) == 4
    assert len(ep5) == 4


def test_collector_hydra_instantiation():
    """Collector can be instantiated via Hydra configuration with _target_."""
    cfg = OmegaConf.create(
        {
            "_target_": "wiskers.data.collector.Collector",
            "env": {
                "_target_": "tests.data.test_collector.DummyGymWrapper",
                "obs_keys": ["render"],
                "env": {
                    "_target_": "tests.data.test_collector.DummyDiscreteEnv",
                    "step_limit": 20,
                },
            },
            "controller": {
                "_target_": "tests.data.test_collector.DummyPolicy",
            },
            "transform": {
                "_target_": "wiskers.data.transforms.EpisodeToTensor",
                "render_shape": [3, 16, 16],
                "render_range": [0.0, 1.0],
            },
            "num_episodes": 25,
            "min_steps": 50,
            "max_steps": 500,
        }
    )
    collector = instantiate(cfg)
    assert isinstance(collector, Collector)
    assert isinstance(collector.env, GymEnv)
    assert collector.num_episodes == 25
    assert collector.min_steps == 50
    assert collector.max_steps == 500


def test_collector_hydra_partial_controller():
    """Collector resolves a Hydra _partial_: true controller factory by injecting env.action_spec."""
    import pytest

    cfg = OmegaConf.create(
        {
            "_target_": "wiskers.data.collector.Collector",
            "env": {
                "_target_": "tests.data.test_collector.DummyGymWrapper",
                "obs_keys": ["render"],
                "env": {
                    "_target_": "tests.data.test_collector.DummyDiscreteEnv",
                    "step_limit": 20,
                },
            },
            "controller": {
                "_target_": "wiskers.controllers.policy.RandomPolicy",
                "_partial_": True,
            },
            "transform": {
                "_target_": "wiskers.data.transforms.EpisodeToTensor",
                "render_shape": [3, 16, 16],
                "render_range": [0.0, 1.0],
            },
            "num_episodes": 2,
            "min_steps": 1,
            "max_steps": 10,
        }
    )
    collector = instantiate(cfg)
    assert isinstance(collector, Collector)
    assert collector.controller.action_spec == collector.env.action_spec

    with pytest.raises(TypeError, match="controller must be a Controller or callable"):
        Collector(
            env=collector.env,
            controller="not_a_controller",  # type: ignore[arg-type]
            transform=collector.transform,
        )


def test_collector_with_transform(monkeypatch):
    """Collector passes transformed TensorDict obs to controller while storing uint8 tensor in Episode."""
    seen_obs: list[TensorDict] = []

    class InspectingPolicy(DiscretePolicy):
        def forward(self, obs: TensorDict, step: int = 0) -> torch.Tensor:
            seen_obs.append(obs)
            return torch.tensor([0], dtype=torch.long)

    env = DummyGymWrapper(DummyDiscreteEnv(step_limit=4), obs_keys=["render"])
    transform = EpisodeToTensor(render_shape=(3, 8, 8), render_range=(-1.0, 1.0))
    collector = Collector(
        env=env,
        controller=InspectingPolicy(DiscreteActionSpec(n=4)),
        transform=transform,
        max_steps=10,
        verbose=False,
    )
    ep = collector.collect_one_episode()

    assert len(seen_obs) == 4
    assert isinstance(seen_obs[0], TensorDict)
    assert seen_obs[0]["render"].shape == (3, 8, 8)
    assert seen_obs[0]["render"].dtype == torch.float32
    assert torch.allclose(seen_obs[0]["render"], torch.full((3, 8, 8), -1.0))
    # Episode stores raw uint8 transitions [T, H, W, C]
    assert ep.obs["render"].dtype == torch.uint8
    assert ep.obs["render"].shape == (4, 16, 16, 3)
    assert ep["next", "obs", "render"].shape == (4, 16, 16, 3)
