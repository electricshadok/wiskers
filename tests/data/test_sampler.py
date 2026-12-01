import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from tensordict import TensorDict

from wiskers.data.buffer import ReplayBuffer, RolloutBuffer
from wiskers.data.datamodule import TrajectoryDataModule
from wiskers.data.episode import Episode
from wiskers.data.sampler import (
    RecencyWeightedSampler,
    UniformChunkSampler,
)
from wiskers.data.transforms import EpisodeToTensor


def _make_episode(T: int = 20, H: int = 8, W: int = 8, C: int = 3, action_dim: int = 4) -> Episode:
    """Build a dummy episode filled with deterministic or pseudo-random data."""
    terminated = torch.zeros(T, 1, dtype=torch.bool)
    truncated = torch.zeros(T, 1, dtype=torch.bool)
    return Episode(
        obs=TensorDict({"render": torch.randint(0, 256, (T + 1, H, W, C), dtype=torch.uint8)}, batch_size=[T + 1]),
        action=torch.randn(T, action_dim, dtype=torch.float32),
        reward=torch.randn(T, 1, dtype=torch.float32),
        terminated=terminated,
        truncated=truncated,
    )


def test_uniform_chunk_sampler():
    sampler = UniformChunkSampler(num_steps=10)
    assert sampler.num_steps == 10

    buffer = ReplayBuffer(capacity_episodes=10, sampler=sampler)
    buffer.add(_make_episode(T=25))
    buffer.add(_make_episode(T=30))

    chunks = sampler.sample(buffer.episodes, batch_size=4)
    assert len(chunks) == 4
    for chunk in chunks:
        assert len(chunk) == 10
        assert chunk.obs.shape[0] == 10
        assert chunk["next", "obs"].shape[0] == 10
        assert chunk.action.shape[0] == 10

    buf_chunks = buffer.sample(batch_size=3)
    assert len(buf_chunks) == 3
    assert all(len(chunk) == 10 for chunk in buf_chunks)


def test_sampler_empty_buffer_raises():
    sampler = UniformChunkSampler(num_steps=10)
    with pytest.raises(RuntimeError, match="empty episode sequence"):
        sampler.sample([], batch_size=1)

    empty_buf = ReplayBuffer(capacity_episodes=10, sampler=sampler)
    with pytest.raises(RuntimeError, match="empty ReplayBuffer"):
        empty_buf.sample(batch_size=1)

    no_sampler_buf = RolloutBuffer()
    no_sampler_buf.add(_make_episode(T=15))
    with pytest.raises(RuntimeError, match="has no sampler configured"):
        no_sampler_buf.sample(batch_size=1)


def test_sampler_no_valid_episodes_raises():
    sampler = UniformChunkSampler(num_steps=50)
    buffer = ReplayBuffer(capacity_episodes=10, sampler=sampler)
    buffer.add(_make_episode(T=20))
    with pytest.raises(RuntimeError, match="no episodes in buffer have length >= 50"):
        buffer.sample(batch_size=1)


def test_recency_weighted_sampler():
    sampler = RecencyWeightedSampler(num_steps=5, recency_factor=2.0)
    assert sampler.num_steps == 5
    assert sampler.recency_factor == 2.0

    buffer = RolloutBuffer(sampler=sampler)
    for _ in range(5):
        buffer.add(_make_episode(T=15))

    chunks = buffer.sample(batch_size=4)
    assert len(chunks) == 4
    for chunk in chunks:
        assert len(chunk) == 5


def test_hydra_buffer_with_sampler_instantiation():
    cfg = OmegaConf.create(
        {
            "_target_": "wiskers.data.buffer.ReplayBuffer",
            "capacity_episodes": 20,
            "sampler": {
                "_target_": "wiskers.data.sampler.UniformChunkSampler",
                "num_steps": 35,
            },
        }
    )
    buffer = instantiate(cfg)
    assert isinstance(buffer, ReplayBuffer)
    assert isinstance(buffer.sampler, UniformChunkSampler)
    assert buffer.sampler.num_steps == 35


def test_datamodule_with_buffer_sampler():
    sampler = UniformChunkSampler(num_steps=8)
    buffer = ReplayBuffer(capacity_episodes=5, sampler=sampler)
    buffer.add(_make_episode(T=20))

    class DummyCollector:
        min_steps = 8
        max_steps = 50
        policy = None

    dm = TrajectoryDataModule(
        buffer=buffer,
        collector=DummyCollector(),
        transform=EpisodeToTensor(render_shape=(3, 8, 8), render_range=(0.0, 1.0)),
        batch_size=2,
    )
    assert dm.num_steps == 8
    dm.setup()
    loader = dm.train_dataloader()
    batch = next(iter(loader))

    assert batch["obs"]["render"].shape == (2, 9, 3, 8, 8)
    assert batch["action"].shape == (2, 8, 4)


def test_replay_buffer_capacity_episodes():
    buf = ReplayBuffer(capacity_episodes=50)
    assert buf.capacity_episodes == 50
