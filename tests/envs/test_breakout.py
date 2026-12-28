import pytest
import torch
from tensordict import TensorDict

from wiskers.controllers.policy import DiscretePolicy
from wiskers.data.buffer import ReplayBuffer
from wiskers.data.collector import Collector
from wiskers.data.datamodule import TrajectoryDataModule
from wiskers.data.sampler import UniformChunkSampler
from wiskers.data.storage import ListStorage
from wiskers.data.transforms import EpisodeToTensor
from wiskers.envs.action_spec import DiscreteActionSpec
from wiskers.envs.breakout.env import BreakoutEnv
from wiskers.envs.breakout.policies import (
    BreakoutHeuristicPolicy,
    BreakoutNeuralPolicy,
    BreakoutRandomPolicy,
)
from wiskers.envs.gym_env import action_spec_from_gym


def test_breakout_env_observation_shape_and_ram():
    env = BreakoutEnv(obs_keys=BreakoutEnv.available_obs_keys)
    try:
        assert env._gym_env.unwrapped.ale.getRAMSize() == 128
        assert env.action_spec == action_spec_from_gym(env._gym_env.action_space)

        obs, _ = env.reset(seed=42)
        assert isinstance(obs, TensorDict)
        assert obs.batch_size == torch.Size([])
        assert obs["render"].shape == (210, 160, 3)
        assert obs["render"].dtype == torch.uint8
        assert obs["ram"].shape == (128,)
        assert obs["ram"].dtype == torch.uint8
        assert torch.equal(obs["ram"], torch.from_numpy(env._gym_env.unwrapped.ale.getRAM()))

        action = env.action_spec.sample()
        assert action.shape == (1,)
        assert action.dtype == torch.int64
        next_obs, reward, terminated, truncated, _ = env.step(action)
        assert isinstance(next_obs, TensorDict)
        assert next_obs.batch_size == torch.Size([])
        assert next_obs["render"].shape == (210, 160, 3)
        assert next_obs["render"].dtype == torch.uint8
        assert next_obs["ram"].shape == (128,)
        assert next_obs["ram"].dtype == torch.uint8
        assert torch.equal(next_obs["ram"], torch.from_numpy(env._gym_env.unwrapped.ale.getRAM()))
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
    finally:
        env.close()


def test_breakout_datamodule_init():
    env = BreakoutEnv(obs_keys=BreakoutEnv.available_obs_keys)
    policy = BreakoutHeuristicPolicy(env.action_spec)
    replay_buffer = ReplayBuffer(storage=ListStorage(max_size=100), sampler=UniformChunkSampler(num_steps=20))
    transform = EpisodeToTensor(render_shape=(3, 64, 64), render_range=(0.0, 1.0))
    collector = Collector(env=env, controller=policy, transform=transform, num_episodes=0, min_steps=20)
    dm = TrajectoryDataModule(
        buffer=replay_buffer,
        collector=collector,
        transform=transform,
        batch_size=4,
    )
    assert isinstance(dm.buffer, ReplayBuffer)
    assert dm.buffer.storage.max_size == 100
    assert dm.num_steps == 20
    assert dm.collector.min_steps == 20
    assert dm.buffer.is_empty
    assert dm.controller is policy


def test_breakout_datamodule_validation():
    env = BreakoutEnv(obs_keys=BreakoutEnv.available_obs_keys)
    policy = BreakoutHeuristicPolicy(env.action_spec)
    replay_buffer = ReplayBuffer(storage=ListStorage(max_size=10), sampler=UniformChunkSampler(num_steps=50))
    transform = EpisodeToTensor(render_shape=(3, 64, 64), render_range=(0.0, 1.0))

    # buffer.sampler.num_steps > collector.max_steps raises ValueError
    with pytest.raises(ValueError, match="buffer.sampler.num_steps .* cannot be greater than collector.max_steps"):
        TrajectoryDataModule(
            buffer=replay_buffer,
            collector=Collector(
                env=env, controller=policy, transform=transform, num_episodes=1, min_steps=40, max_steps=40
            ),
            transform=transform,
        )

    # collector.min_steps < buffer.sampler.num_steps raises ValueError (no silent mutations)
    with pytest.raises(ValueError, match="collector.min_steps .* cannot be less than buffer.sampler.num_steps"):
        TrajectoryDataModule(
            buffer=replay_buffer,
            collector=Collector(
                env=env, controller=policy, transform=transform, num_episodes=1, min_steps=20, max_steps=100
            ),
            transform=transform,
        )

    # default min_steps=0 when sampler.num_steps=50 also raises ValueError
    with pytest.raises(ValueError, match="collector.min_steps .* cannot be less than buffer.sampler.num_steps"):
        TrajectoryDataModule(
            buffer=replay_buffer,
            collector=Collector(env=env, controller=policy, transform=transform, num_episodes=1, max_steps=100),
            transform=transform,
        )


def test_breakout_datamodule_setup_and_dataloader():
    env = BreakoutEnv(obs_keys=BreakoutEnv.available_obs_keys)
    policy = BreakoutHeuristicPolicy(env.action_spec, epsilon=0.0)
    replay_buffer = ReplayBuffer(storage=ListStorage(max_size=10), sampler=UniformChunkSampler(num_steps=5))
    transform = EpisodeToTensor(render_shape=(3, 64, 64), render_range=(0.0, 1.0))
    collector = Collector(
        env=env, controller=policy, transform=transform, num_episodes=1, min_steps=5, max_steps=10, verbose=False
    )
    dm = TrajectoryDataModule(
        buffer=replay_buffer,
        collector=collector,
        transform=transform,
        batch_size=2,
    )
    dm.setup()
    assert not dm.buffer.is_empty
    assert dm.buffer.num_episodes == 1
    assert dm.buffer[0].obs["ram"].shape[1:] == (128,)
    assert dm.buffer[0].obs["ram"].dtype == torch.uint8

    loader = dm.train_dataloader()
    batch = next(iter(loader))

    assert set(batch.keys()) == {"obs", "action", "reward", "done", "terminated", "truncated"}
    assert isinstance(batch["obs"], TensorDict)
    assert batch["obs"]["render"].shape == (2, 6, 3, 64, 64)
    assert batch["action"].shape == (2, 5, 1)
    assert batch["reward"].shape == (2, 5, 1)
    assert batch["done"].shape == (2, 5, 1)
    assert batch["terminated"].shape == (2, 5, 1)
    assert batch["truncated"].shape == (2, 5, 1)
    assert batch["obs"]["render"].dtype == torch.float32
    assert batch["obs"]["render"].min() >= 0.0
    assert batch["obs"]["render"].max() <= 1.0


def test_breakout_datamodule_custom_policy():
    class ConstantFirePolicy(DiscretePolicy):
        def forward(self, obs: TensorDict, step: int = 0) -> torch.Tensor:
            return torch.tensor([1], dtype=torch.long)

    env = BreakoutEnv(obs_keys=BreakoutEnv.available_obs_keys)
    policy = ConstantFirePolicy(env.action_spec)
    replay_buffer = ReplayBuffer(storage=ListStorage(max_size=10), sampler=UniformChunkSampler(num_steps=5))
    transform = EpisodeToTensor(render_shape=(3, 64, 64), render_range=(0.0, 1.0))
    collector = Collector(
        env=env, controller=policy, transform=transform, num_episodes=1, min_steps=5, max_steps=6, verbose=False
    )
    dm = TrajectoryDataModule(
        buffer=replay_buffer,
        collector=collector,
        transform=transform,
        batch_size=2,
    )
    dm.setup()
    assert dm.buffer.num_episodes == 1


def test_breakout_random_policy():
    env = BreakoutEnv(obs_keys=BreakoutEnv.available_obs_keys)
    policy = BreakoutRandomPolicy(env.action_spec, fire_frequency=5)
    obs, _ = env.reset(seed=42)
    assert policy.action_spec.action_dim == 1
    assert int(policy(obs, step=0).item()) == 1
    assert int(policy(obs, step=1).item()) in {0, 1, 2, 3}
    env.close()


def test_breakout_datamodule_with_sampler():
    env = BreakoutEnv(obs_keys=BreakoutEnv.available_obs_keys)
    policy = BreakoutHeuristicPolicy(env.action_spec, epsilon=0.0)
    replay_buffer = ReplayBuffer(storage=ListStorage(max_size=10), sampler=UniformChunkSampler(num_steps=5))
    transform = EpisodeToTensor(render_shape=(3, 64, 64), render_range=(0.0, 1.0))
    collector = Collector(
        env=env, controller=policy, transform=transform, num_episodes=1, min_steps=5, max_steps=10, verbose=False
    )
    dm = TrajectoryDataModule(
        buffer=replay_buffer,
        collector=collector,
        transform=transform,
        batch_size=2,
    )
    assert dm.num_steps == 5
    dm.setup()
    loader = dm.train_dataloader()
    batch = next(iter(loader))
    assert batch["obs"]["render"].shape == (2, 6, 3, 64, 64)


def test_breakout_neural_policy():
    image_size = (3, 64, 64)
    policy = BreakoutNeuralPolicy(DiscreteActionSpec(n=4), image_size=image_size, hidden_size=32, num_layers=2)

    params = list(policy.parameters())
    assert params and all(p.requires_grad for p in params)

    obs = TensorDict({"render": torch.rand(image_size)}, batch_size=[])
    action = policy(obs, step=0)
    assert isinstance(action, torch.Tensor)
    assert action.shape == (1,)
    assert action.dtype == torch.long
    assert int(action.item()) in {0, 1, 2, 3}

    # Backward gradient flow
    feat = obs["render"].flatten()
    logits = policy.actor(feat)
    logits.sum().backward()
    assert all(p.grad is not None for p in params)

    # Eval mode is deterministic
    policy.eval()
    assert torch.equal(policy(obs), policy(obs))


def test_breakout_policies_share_action_contract():
    env = BreakoutEnv(obs_keys=BreakoutEnv.available_obs_keys)
    ref_action = env.action_spec.sample()
    obs = TensorDict({"render": torch.rand(3, 64, 64)}, batch_size=[])

    spec = env.action_spec
    assert isinstance(spec, DiscreteActionSpec)
    policies = [
        BreakoutRandomPolicy(spec),
        BreakoutHeuristicPolicy(spec),
        BreakoutNeuralPolicy(spec, image_size=(3, 64, 64)),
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
            assert 0 <= int(action.item()) < spec.n, name

    env.close()
