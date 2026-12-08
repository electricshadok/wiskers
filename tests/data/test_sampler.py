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
    SamplerWithoutReplacement,
    UniformChunkSampler,
)
from wiskers.data.storage import ListStorage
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

    buffer = ReplayBuffer(storage=ListStorage(max_size=10), sampler=sampler)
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

    empty_buf = ReplayBuffer(storage=ListStorage(max_size=10), sampler=sampler)
    with pytest.raises(RuntimeError, match="empty ReplayBuffer"):
        empty_buf.sample(batch_size=1)

    no_sampler_buf = RolloutBuffer(storage=ListStorage())
    no_sampler_buf.add(_make_episode(T=15))
    with pytest.raises(RuntimeError, match="has no sampler configured"):
        no_sampler_buf.sample(batch_size=1)


def test_sampler_no_valid_episodes_raises():
    sampler = UniformChunkSampler(num_steps=50)
    buffer = ReplayBuffer(storage=ListStorage(max_size=10), sampler=sampler)
    buffer.add(_make_episode(T=20))
    with pytest.raises(RuntimeError, match="no episodes in buffer have length >= 50"):
        buffer.sample(batch_size=1)


def test_recency_weighted_sampler():
    sampler = RecencyWeightedSampler(num_steps=5, recency_factor=2.0)
    assert sampler.num_steps == 5
    assert sampler.recency_factor == 2.0

    buffer = RolloutBuffer(storage=ListStorage(), sampler=sampler)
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
            "storage": {
                "_target_": "wiskers.data.storage.ListStorage",
                "max_size": 20,
            },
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
    buffer = ReplayBuffer(storage=ListStorage(max_size=5), sampler=sampler)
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


def test_replay_buffer_storage_max_size():
    buf = ReplayBuffer(storage=ListStorage(max_size=50))
    assert buf.storage.max_size == 50


def _make_indexed_episode(start_id: int, T: int) -> Episode:
    """Build an episode whose reward encodes unique transition IDs [start_id, start_id + T)."""
    terminated = torch.zeros(T, 1, dtype=torch.bool)
    truncated = torch.zeros(T, 1, dtype=torch.bool)
    ids = torch.arange(start_id, start_id + T, dtype=torch.float32).unsqueeze(-1)
    return Episode(
        obs=TensorDict({"render": torch.zeros(T + 1, 8, 8, 3, dtype=torch.uint8)}, batch_size=[T + 1]),
        action=torch.zeros(T, 4, dtype=torch.float32),
        reward=ids,
        terminated=terminated,
        truncated=truncated,
    )


def test_sampler_without_replacement_covers_all_transitions_once():
    sampler = SamplerWithoutReplacement(num_steps=1, shuffle=True)
    buffer = RolloutBuffer(storage=ListStorage(), sampler=sampler)
    buffer.add(_make_indexed_episode(start_id=0, T=5))
    buffer.add(_make_indexed_episode(start_id=100, T=3))

    seen: list[int] = []
    while True:
        try:
            chunks = buffer.sample(batch_size=3)
        except StopIteration:
            break
        seen.extend(int(chunk.reward.item()) for chunk in chunks)

    expected = [0, 1, 2, 3, 4, 100, 101, 102]
    assert sorted(seen) == expected
    assert len(seen) == len(expected)

    # Subsequent calls stay exhausted until reset()
    with pytest.raises(StopIteration):
        buffer.sample(batch_size=1)

    sampler.reset()
    second_pass: list[int] = []
    while True:
        try:
            chunks = buffer.sample(batch_size=4)
        except StopIteration:
            break
        second_pass.extend(int(chunk.reward.item()) for chunk in chunks)
    assert sorted(second_pass) == expected


def test_sampler_without_replacement_chunk_stride_and_drop_last():
    # T=9, num_steps=4 -> default non-overlapping stride=4 yields starts [0, 4] (2 chunks)
    sampler = SamplerWithoutReplacement(num_steps=4, shuffle=False)
    assert sampler.stride == 4
    buffer = RolloutBuffer(storage=ListStorage(), sampler=sampler)
    buffer.add(_make_indexed_episode(start_id=0, T=9))

    first = buffer.sample(batch_size=1)
    second = buffer.sample(batch_size=2)
    assert [int(first[0].reward[0].item()), int(second[0].reward[0].item())] == [0, 4]
    with pytest.raises(StopIteration):
        buffer.sample(batch_size=1)

    # Custom stride=2 yields starts [0, 2, 4] (3 chunks); drop_last=True with batch_size=2 drops trailing 1
    strided = SamplerWithoutReplacement(num_steps=4, stride=2, shuffle=False, drop_last=True)
    batches = strided.sample(buffer.episodes, batch_size=2)
    assert [int(c.reward[0].item()) for c in batches] == [0, 2]
    with pytest.raises(StopIteration):
        strided.sample(buffer.episodes, batch_size=2)

    with pytest.raises(ValueError, match="stride must be >= 1"):
        SamplerWithoutReplacement(num_steps=4, stride=0)
    with pytest.raises(ValueError, match="batch_size must be >= 1"):
        strided.sample(buffer.episodes, batch_size=0)
    with pytest.raises(RuntimeError, match="empty episode sequence"):
        SamplerWithoutReplacement(num_steps=1).sample([], batch_size=1)
    with pytest.raises(RuntimeError, match="no episodes in buffer have length >= 20"):
        SamplerWithoutReplacement(num_steps=20).sample(buffer.episodes, batch_size=1)


def test_buffer_reset_resets_sampler():
    sampler = SamplerWithoutReplacement(num_steps=1, shuffle=False)
    buffer = RolloutBuffer(storage=ListStorage(), sampler=sampler)
    buffer.add(_make_indexed_episode(start_id=0, T=5))

    first_batch = buffer.sample(batch_size=2)
    assert [int(c.reward.item()) for c in first_batch] == [0, 1]

    # Reset buffer (clearing old episodes) and refill with shorter rollout; must not keep stale indices
    buffer.reset()
    buffer.add(_make_indexed_episode(start_id=50, T=2))

    seen: list[int] = []
    while True:
        try:
            chunks = buffer.sample(batch_size=2)
        except StopIteration:
            break
        seen.extend(int(c.reward.item()) for c in chunks)
    assert seen == [50, 51]


def test_hydra_rollout_buffer_with_sampler_without_replacement():
    cfg = OmegaConf.create(
        {
            "_target_": "wiskers.data.buffer.RolloutBuffer",
            "storage": {
                "_target_": "wiskers.data.storage.ListStorage",
            },
            "sampler": {
                "_target_": "wiskers.data.sampler.SamplerWithoutReplacement",
                "num_steps": 1,
                "shuffle": False,
            },
        }
    )
    buffer = instantiate(cfg)
    assert isinstance(buffer, RolloutBuffer)
    assert isinstance(buffer.sampler, SamplerWithoutReplacement)
    assert buffer.sampler.num_steps == 1
    assert buffer.sampler.shuffle is False


def test_sampler_seed_reproducibility_and_isolation():
    import random

    # Two seeded SamplerWithoutReplacement instances produce identical shuffle order
    # even when the global random module state changes between calls.
    buf_a = RolloutBuffer(storage=ListStorage(), sampler=SamplerWithoutReplacement(num_steps=1, shuffle=True, seed=123))
    buf_b = RolloutBuffer(storage=ListStorage(), sampler=SamplerWithoutReplacement(num_steps=1, shuffle=True, seed=123))
    for buf in (buf_a, buf_b):
        buf.add(_make_indexed_episode(start_id=0, T=12))

    random.seed(999)
    pass1_a = [int(c.reward.item()) for c in buf_a.sample(batch_size=12)]
    random.seed(42)
    _ = [random.random() for _ in range(50)]
    pass1_b = [int(c.reward.item()) for c in buf_b.sample(batch_size=12)]
    assert pass1_a == pass1_b

    # Resetting produces a deterministic yet distinct second-pass shuffle (not stuck on pass 1).
    assert buf_a.sampler is not None and buf_b.sampler is not None
    buf_a.sampler.reset()
    buf_b.sampler.reset()
    pass2_a = [int(c.reward.item()) for c in buf_a.sample(batch_size=12)]
    pass2_b = [int(c.reward.item()) for c in buf_b.sample(batch_size=12)]
    assert pass2_a == pass2_b
    assert pass2_a != pass1_a

    # Two seeded UniformChunkSampler instances also produce identical sequences isolated from global random.
    rep_a = ReplayBuffer(storage=ListStorage(max_size=5), sampler=UniformChunkSampler(num_steps=4, seed=123))
    rep_b = ReplayBuffer(storage=ListStorage(max_size=5), sampler=UniformChunkSampler(num_steps=4, seed=123))
    ep = _make_indexed_episode(start_id=0, T=20)
    rep_a.add(ep)
    rep_b.add(ep)

    random.seed(111)
    starts_a = [int(c.reward[0].item()) for c in rep_a.sample(batch_size=6)]
    random.seed(222)
    starts_b = [int(c.reward[0].item()) for c in rep_b.sample(batch_size=6)]
    assert starts_a == starts_b


def test_buffer_add_resets_sampler():
    sampler = SamplerWithoutReplacement(num_steps=1, shuffle=False)
    rollout = RolloutBuffer(storage=ListStorage(), sampler=sampler)
    rollout.add(_make_indexed_episode(start_id=0, T=3))

    # Consume 2 of 3 transitions, then add a new episode mid-pass.
    assert [int(c.reward.item()) for c in rollout.sample(batch_size=2)] == [0, 1]
    rollout.add(_make_indexed_episode(start_id=10, T=2))

    seen: list[int] = []
    while True:
        try:
            chunks = rollout.sample(batch_size=2)
        except StopIteration:
            break
        seen.extend(int(c.reward.item()) for c in chunks)
    assert seen == [0, 1, 2, 10, 11]

    # Adding to a full ReplayBuffer evicts the oldest episode (FIFO) and must also reset sampler indices.
    replay = ReplayBuffer(
        storage=ListStorage(max_size=2), sampler=SamplerWithoutReplacement(num_steps=1, shuffle=False)
    )
    replay.add(_make_indexed_episode(start_id=0, T=3))
    replay.add(_make_indexed_episode(start_id=10, T=3))
    assert [int(c.reward.item()) for c in replay.sample(batch_size=2)] == [0, 1]

    # Evicts episode [0, 1, 2] -> remaining episodes are [10, 11, 12] and [20, 21]
    replay.add(_make_indexed_episode(start_id=20, T=2))
    replay_seen: list[int] = []
    while True:
        try:
            chunks = replay.sample(batch_size=3)
        except StopIteration:
            break
        replay_seen.extend(int(c.reward.item()) for c in chunks)
    assert replay_seen == [10, 11, 12, 20, 21]
