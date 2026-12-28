from functools import partial

import numpy as np
import pytest
import torch
from gymnasium.envs.mujoco.mujoco_rendering import MujocoRenderer
from tensordict import TensorDict

from wiskers.controllers.policy import ContinuousPolicy, RandomPolicy
from wiskers.data.buffer import ReplayBuffer
from wiskers.data.collector import Collector
from wiskers.data.storage import ListStorage
from wiskers.data.transforms import EpisodeToTensor
from wiskers.envs.action_spec import BoundedActionSpec
from wiskers.envs.adroit_hand.env import AVAILABLE_TASKS, AdroitHandEnv
from wiskers.envs.adroit_hand.policies import (
    AdroitHandNeuralPolicy,
)
from wiskers.envs.gym_env import action_spec_from_gym
from wiskers.envs.utils import ResizeUint8


@pytest.fixture(autouse=True)
def mock_mujoco_renderer(monkeypatch):
    """Bypass OpenGL/GLFW window creation during unit tests while keeping real MuJoCo physics."""
    monkeypatch.setattr(
        MujocoRenderer,
        "render",
        lambda self, *args, **kwargs: np.zeros((self.height, self.width, 3), dtype=np.uint8),
    )


@pytest.fixture
def adroit_env():
    env = AdroitHandEnv(
        obs_keys=AdroitHandEnv.available_obs_keys,
        task="door",
        obs_transforms={"render": ResizeUint8((64, 64))},
    )
    yield env
    env.close()


def test_adroit_hand_env_observation_shape():
    env = AdroitHandEnv(obs_keys=AdroitHandEnv.available_obs_keys, task="door")
    obs, info = env.reset(seed=42)
    assert isinstance(obs, TensorDict)
    assert obs.batch_size == torch.Size([])
    assert obs["render"].shape == (480, 480, 3)
    assert obs["render"].dtype == torch.uint8
    assert obs["state:hand"].shape == (27,)
    assert obs["state:hand"].dtype == torch.float32
    assert obs["state:obj"].shape == (12,)
    assert obs["state:obj"].dtype == torch.float32

    action = env.action_spec.sample()
    assert action.shape == (28,)
    next_obs, reward, terminated, truncated, info = env.step(action)
    assert isinstance(next_obs, TensorDict)
    assert next_obs.batch_size == torch.Size([])
    assert next_obs["render"].shape == (480, 480, 3)
    assert next_obs["render"].dtype == torch.uint8
    assert next_obs["state:hand"].shape == (27,)
    assert next_obs["state:hand"].dtype == torch.float32
    assert next_obs["state:obj"].shape == (12,)
    assert next_obs["state:obj"].dtype == torch.float32
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    env.close()


@pytest.mark.parametrize(
    "task,raw_dim,hand_dim,obj_dim,action_dim",
    [
        ("door", 39, 27, 12, 28),
        ("hammer", 46, 26, 20, 26),
        ("pen", 45, 24, 21, 24),
        ("relocate", 39, 30, 9, 30),
    ],
)
def test_adroit_hand_state_dimensions_match_farama_spec(
    task: str,
    raw_dim: int,
    hand_dim: int,
    obj_dim: int,
    action_dim: int,
):
    env = AdroitHandEnv(obs_keys=AdroitHandEnv.available_obs_keys, task=task)
    try:
        assert env._gym_env.observation_space.shape == (raw_dim,)
        assert env.action_spec == action_spec_from_gym(env._gym_env.action_space)

        raw_obs, _ = env._gym_env.reset(seed=42)
        expected_raw = torch.from_numpy(np.ascontiguousarray(raw_obs, dtype=np.float32))

        obs, _ = env.reset(seed=42)
        assert [k for k in obs.keys() if k.startswith("state:")] == ["state:hand", "state:obj"]
        assert obs["state:hand"].shape == (hand_dim,)
        assert obs["state:hand"].dtype == torch.float32
        assert obs["state:obj"].shape == (obj_dim,)
        assert obs["state:obj"].dtype == torch.float32
        assert hand_dim + obj_dim == raw_dim
        assert torch.equal(torch.cat([obs["state:hand"], obs["state:obj"]], dim=-1), expected_raw)
        assert env.action_spec.sample().shape == (action_dim,)
    finally:
        env.close()


def test_adroit_hand_env_invalid_task():
    with pytest.raises(ValueError, match="Unknown task"):
        AdroitHandEnv(obs_keys=AdroitHandEnv.available_obs_keys, task="non_existent_task")


def test_adroit_hand_available_tasks():
    assert "door" in AVAILABLE_TASKS
    assert "hammer" in AVAILABLE_TASKS
    assert "pen" in AVAILABLE_TASKS
    assert "relocate" in AVAILABLE_TASKS


def test_adroit_random_policy(adroit_env):
    policy = RandomPolicy(adroit_env.action_spec)
    obs, _ = adroit_env.reset(seed=42)
    action = policy(obs, step=0)
    assert isinstance(action, torch.Tensor)
    assert action.shape == (28,)
    assert action.dtype == torch.float32
    assert torch.all(action >= -1.0) and torch.all(action <= 1.0)


def test_adroit_hand_collector_integration(adroit_env):
    policy = RandomPolicy(adroit_env.action_spec)
    transform = EpisodeToTensor(render_shape=(3, 64, 64), render_range=(0.0, 1.0))
    collector = Collector(
        env=adroit_env,
        controller=policy,
        transform=transform,
        num_episodes=1,
        min_steps=5,
        max_steps=10,
        verbose=False,
    )
    buffer = ReplayBuffer(storage=ListStorage(max_size=5))
    collected_steps = collector.collect(buffer)

    assert collected_steps == 10
    assert buffer.num_episodes == 1
    assert buffer.num_steps == 10
    assert buffer[0].obs["render"].shape == (10, 64, 64, 3)
    assert buffer[0].obs["render"].dtype == torch.uint8
    assert buffer[0].obs["state:hand"].shape == (10, 27)
    assert buffer[0].obs["state:hand"].dtype == torch.float32
    assert buffer[0].obs["state:obj"].shape == (10, 12)
    assert buffer[0].obs["state:obj"].dtype == torch.float32
    assert buffer[0].action.shape == (10, 28)
    assert buffer[0].action.dtype == torch.float32


def test_adroit_hand_collector_partial_adapts_to_task_dim():
    with AdroitHandEnv(
        obs_keys=AdroitHandEnv.available_obs_keys,
        task="hammer",
        obs_transforms={"render": ResizeUint8((64, 64))},
    ) as hammer_env:
        collector = Collector(
            env=hammer_env,
            controller=partial(AdroitHandNeuralPolicy, image_size=(3, 64, 64)),
            transform=EpisodeToTensor(render_shape=(3, 64, 64), render_range=(0.0, 1.0)),
        )
        assert collector.controller.action_spec.action_dim == 26


def test_adroit_neural_policy():
    image_size = (3, 64, 64)
    action_spec = BoundedActionSpec.from_range(-1.0, 1.0, dim=28)
    policy = AdroitHandNeuralPolicy(action_spec, image_size=image_size, hidden_size=32, num_layers=2)
    assert isinstance(policy, ContinuousPolicy)

    params = list(policy.parameters())
    assert params and all(p.requires_grad for p in params)

    obs = TensorDict({"render": torch.rand(image_size)}, batch_size=[])
    action = policy(obs, step=0)
    assert isinstance(action, torch.Tensor)
    assert action.shape == (28,)
    assert action.dtype == torch.float32
    assert torch.all(action >= -1.0) and torch.all(action <= 1.0)

    # Backward gradient flow
    feat = obs["render"].flatten()
    out = policy.actor(feat)[0]
    out.sum().backward()
    assert all(p.grad is not None for p in params)

    # Eval mode is deterministic
    policy.eval()
    assert torch.equal(policy(obs), policy(obs))


def test_adroit_policies_share_action_contract(adroit_env):
    ref_action = adroit_env.action_spec.sample()
    obs = TensorDict({"render": torch.rand(3, 64, 64)}, batch_size=[])

    spec = adroit_env.action_spec
    assert isinstance(spec, BoundedActionSpec)
    policies = [
        RandomPolicy(spec),
        AdroitHandNeuralPolicy(spec, image_size=(3, 64, 64)),
    ]
    for policy in policies:
        assert policy.action_spec == spec, type(policy).__name__
        policy.reset()
        for step in range(3):
            action = policy(obs, step=step)
            name = type(policy).__name__
            assert isinstance(action, torch.Tensor), name
            assert action.shape == ref_action.shape, f"{name}: {action.shape} != {ref_action.shape}"
            assert action.dtype == ref_action.dtype, f"{name}: {action.dtype} != {ref_action.dtype}"
            assert torch.all(action >= spec.low) and torch.all(action <= spec.high), name
